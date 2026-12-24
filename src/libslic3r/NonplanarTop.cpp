// UNLAYERED_MOD: nonplanar layers -- curved top shells. See NonplanarTop.hpp for the overview.
//
// Design notes (why it is done this way):
//  * Clipping happens on finished extrusions (after infill and ironing, in the Z contouring step),
//    not on surfaces in prepare_infill. The material to remove is bounded by a curved surface,
//    S(x,y) - T, which differs on every layer, and a layer's surfaces are shared by perimeter, infill
//    and ironing generation; cutting extrusions by a per-layer footprint is local, cannot change
//    anything outside a patch (option off or no patch = untouched entities), and is the approach
//    already proven on prints.
//  * Walls: inside a patch footprint every extrusion in the top T is removed, walls included, and
//    each curved layer carries its own edge loop half a bead inside the footprint. Where the patch
//    reaches the object's outer wall those loops ARE the top of the wall, following the surface, so
//    nothing sticks up through the skin and there is no gap; where the patch ends inside the top
//    (steeper area around it) the loop is the seam against the planar stairs.
//  * The planar layers keep material at (x,y) while their top is at most S - T + h/2, so the first
//    curved layer sits on a gap between h/2 and 3h/2; its flow is metered to that gap.
//  * Shell paths go into the HIGHEST layer that intersects the patch, so nothing printed later is
//    under them; their Z offsets are relative to that layer's print_z.

#include "NonplanarTop.hpp"
#include "NonplanarTopSlice.hpp"

#include "AABBTreeLines.hpp"
#include "ClipperUtils.hpp"
#include "Exception.hpp"
#include "ExtrusionEntity.hpp"
#include "ExtrusionEntityCollection.hpp"
#include "Fill/FillBase.hpp"
#include "Flow.hpp"
#include "Geometry.hpp"
#include "Layer.hpp"
#include "Model.hpp"
#include "Print.hpp"
#include "PrintConfig.hpp"
#include "SLA/IndexedMesh.hpp"
#include "Surface.hpp"
#include "TriangleMeshSlicer.hpp"
#include "libslic3r.h"

#include <boost/log/trivial.hpp>
#include <tbb/parallel_for.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <numeric>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace Slic3r {

void (*nonplanar_top_band_test_hook)() = nullptr;

namespace {

constexpr double kFlatSlopeDeg = 0.5;   // a max angle below this is "planar only"
constexpr double kPieceLen     = 1.5;   // mm, pieces of a curved line that print by height are brought to this length where they can be
constexpr double kResample     = 0.15;  // mm between lifted samples
constexpr double kCollinearTol = 0.005; // mm, collinear merge of lifted samples
constexpr double kFlowStep     = 0.03;  // a new first-layer piece when flow drifts by this much
constexpr double kMinFlow      = 0.5;   // first curved layer flow clamp (x nominal)
constexpr double kMaxFlow      = 1.6;

struct Params
{
    const PrintRegionConfig *region = nullptr; // the first region that enables the feature
    double h          = 0.2;  // nominal layer height
    int    n          = 1;    // curved layers
    double T          = 0.2;  // shell depth = n * h
    double max_angle  = 12.;  // effective, degrees
    double flex_angle = 1.;   // the top's edge may be drawn down to max_angle - flex_angle to run smooth (nonplanar_flex_angle)
    bool   smooth_bounds = true; // the edge along a contour of the locally smoothed slope (nonplanar_smooth_boundaries)
    double max_height = 5.;
    double env_tan    = 1.;   // tan of the head envelope's smallest side angle (45 deg if unknown)
    double env_reach  = 40.;  // envelope radius, mm
    double flow_min   = kMinFlow; // first curved layer gap clamp, x h (also min/max layer height)
    double flow_max   = kMaxFlow;
    double tip_r      = 0.5;  // radius of the nozzle's flat tip face, mm
    bool   hold_back  = false; // nonplanar_hold_back: islands next to a top print after its shell
    // UNLAYERED_MOD -- a tilted slice frame (cut-plane chunk, layer rotation): the upright nozzle is `tilt` degrees off the
    // frame's Z, leaning toward `lean` (unit, frame XY). Slopes are measured against `up`, and every limit that checks a
    // rise in one direction takes it there: limit - tilt * (direction . lean), so it is tighter leaning toward the nozzle's
    // tilt and looser away from it. tilt 0 is the old symmetric behaviour exactly.
    Vec3d  up         = Vec3d::UnitZ();
    Vec2d  lean       = Vec2d::Zero();
    double tilt       = 0.;
    double env_deg    = 45.;  // the head envelope's smallest side angle, degrees
    // tan of `base_deg` for a rise toward (dx, dy) (any length; zero = the plain base)
    double tan_dir(double base_deg, double dx, double dy) const {
        const double len = std::hypot(dx, dy);
        const double a   = len > 0. && tilt > 0. ? base_deg - tilt * (dx * lean.x() + dy * lean.y()) / len : base_deg;
        return std::tan(std::clamp(a, 0.5, 89.) * M_PI / 180.);
    }
};

struct Cell
{
    float s     = 0.f;  // top surface Z, print frame
    float slope = 90.f; // degrees
    bool  hit   = false;
    bool  ok    = false; // eligible: printable curved
    int   patch = -1;
    // Lowest curved layer printed over this cell (0 = the whole shell). Near the edge of a patch
    // the deeper curved layers would put the nozzle tip below the planar material next to it, so
    // there the shell gets thinner and the planar layers reach correspondingly higher: a ramp.
    int   kmin  = 0;
    // kmin for clipping the planar layers: the smallest kmin within one cell (about half a bead),
    // so the outer half of a curved layer's edge bead never overhangs a planar step left higher.
    int   kclip = 0;
    // Why a cell is not curved (debug map): 0 curved, 1 no surface, 2 cut face, 3 too steep, 4 too thin,
    // 5 patch flatter than a layer, 6 deeper than max height, 7 head clearance, 8 foot of a cliff.
    uint8_t why = 1;
    // 0.1.9: a cell is one top surface of one grid column (a node). A column has one node per up-facing surface
    // its down-ray meets (a deck under a roof is the second node of its column), topmost first.
    int     col   = 0;     // column index j * nx + i
    int     level = 0;     // 0 = the topmost surface of the column
    float   bot   = 0.f;   // print frame: bottom of the material span under this top (next down-facing surface)
    int     band  = 0;     // a top taller than the max height is split into height bands; patches never cross bands
    // Curved layers k < kmax are printed with this node's own top; the ones above by the next band (a shingled seam
    // between two height bands, see cov_of in np_build). n everywhere else.
    int     kmax  = 0;
    // Jump-ahead: the layer this node's top prints at instead of its own host (-1: its own host). See np_jump.
    int     jump = -1;
    // np_underfill: a top's surface carried on under a feature standing on it (virt), and that feature's node (on_top)
    bool    virt   = false;
    bool    on_top = false;
};

struct Grid
{
    double x0 = 0, y0 = 0, g = 0.25; // mm, cell centres at x0 + i*g
    int    nx = 0, ny = 0;
    std::vector<Cell> cells;         // nodes, grouped by column, topmost first
    std::vector<int>  head, cnt;     // per column: first node, node count
    double cx(int i) const { return x0 + i * g; }
    double cy(int j) const { return y0 + j * g; }
    int    ncols() const { return nx * ny; }
    int    ci(const Cell &c) const { return c.col % nx; }
    int    cj(const Cell &c) const { return c.col / nx; }
    // Nodes of column (i, j): [first, last)
    int    first(int i, int j) const { return head[size_t(j) * nx + i]; }
    int    last(int i, int j) const { return head[size_t(j) * nx + i] + cnt[size_t(j) * nx + i]; }
    bool   inside(int i, int j) const { return i >= 0 && i < nx && j >= 0 && j < ny; }
};

struct Patch
{
    std::vector<int> cells;      // node indices
    double smin = 0, smax = 0;   // print frame
    int    host = -1;            // layer index the shell is printed in
    int    cut_host = -1;        // the planar part under the top is cut up to this layer (host, or higher for a jump-ahead)
    double host_ref = 0;         // max(host print_z, smax): the highest material when the shell prints
    ExPolygons footprint;        // of the top curved layer
    std::vector<ExPolygons> layer_footprint; // per curved layer k (cells with kmin <= k)
    ExPolygons fp0;              // the footprint before a shingled seam moved layers between bands (the clip's zone)
    ExPolygons outer;            // everything any curved layer of this top covers (walls run along its edge)
    std::vector<ExPolygons> handoff; // per curved layer k: where the neighbouring band prints layer k instead
    double     smin_lift = 0;    // lowest surface under any of its curved paths
    // Run-out past a downhill edge (see "run-out" in np_build): per curved layer its area there, and the whole areas with the
    // height of the top carried on over them.
    std::vector<ExPolygons>                    runout;
    std::vector<std::pair<double, ExPolygons>> runout_cut;
    ExPolygons real;             // the top's real outline (slices of the highest layers under it, near its cells)
};

// Top envelope from above, in mesh coordinates, bounded by a segment's ceilings.
struct Surface3
{
    const sla::IndexedMesh                    &mesh;
    const std::vector<Layer::ContourZCeiling> &ceilings;
    double top;    // ray origin Z, mesh frame
    double ground; // mesh.ground_level()
    double zmin;   // object_print_z_min: print = mesh - ground + zmin

    struct Hit { bool hit = false; bool cut = false; double z = 0; Vec3d n = Vec3d::UnitZ(); double floor = -1e9; };

    Hit down(double x, double y) const
    {
        Hit r;
        sla::IndexedMesh::hit_result h = mesh.query_ray_hit(Vec3d(x, y, top), -Vec3d::UnitZ());
        // A ray exactly on a mesh edge can slip between the two facets; nudge it off the edge.
        if (! h.is_hit())
            h = mesh.query_ray_hit(Vec3d(x + 1.3e-4, y + 0.7e-4, top), -Vec3d::UnitZ());
        if (! h.is_hit())
            return r;
        r.hit = true;
        r.z   = top - h.distance();
        r.n   = h.normal();
        for (const Layer::ContourZCeiling &c : ceilings) {
            if (std::abs(c.normal.z()) < EPSILON)
                continue;
            const double zc = (c.offset - c.normal.x() * x - c.normal.y() * y) / c.normal.z();
            if (c.normal.z() > 0) {
                if (zc < r.z - 1e-4) { r.z = zc; r.n = c.normal; r.cut = true; }
            } else
                r.floor = std::max(r.floor, zc);
        }
        return r;
    }
    double to_print(double z_mesh) const { return z_mesh - ground + zmin; }
};

double slope_deg(const Vec3d &n, const Vec3d &up = Vec3d::UnitZ())
{
    const double len = n.norm();
    if (len < EPSILON)
        return 90.;
    return std::acos(std::clamp(n.dot(up) / len, -1., 1.)) * 180. / M_PI;
}

ExPolygons cells_to_expolygons(const Grid &grid, const std::function<bool(const Cell &)> &pred,
                                int wi0 = 0, int wj0 = 0, int wi1 = -1, int wj1 = -1)
{
    // Row runs as rectangles, then one union. Rectangles are grown by a micron so neighbours merge.
    // A column is in when any of its nodes is. [wi0, wi1] x [wj0, wj1]: only these columns are looked at.
    if (wi1 < 0) wi1 = grid.nx - 1;
    if (wj1 < 0) wj1 = grid.ny - 1;
    wi0 = std::max(0, wi0); wj0 = std::max(0, wj0);
    wi1 = std::min(grid.nx - 1, wi1); wj1 = std::min(grid.ny - 1, wj1);
    Polygons rects;
    const coord_t half = coord_t(scale_(grid.g * 0.5)) + 1000;
    auto col_in = [&](int i, int j) {
        for (int u = grid.first(i, j); u < grid.last(i, j); ++ u)
            if (pred(grid.cells[u])) return true;
        return false;
    };
    for (int j = wj0; j <= wj1; ++ j) {
        int i = wi0;
        while (i <= wi1) {
            if (! col_in(i, j)) { ++ i; continue; }
            int k = i;
            while (k + 1 <= wi1 && col_in(k + 1, j)) ++ k;
            const coord_t xa = coord_t(scale_(grid.cx(i))) - half, xb = coord_t(scale_(grid.cx(k))) + half;
            const coord_t ya = coord_t(scale_(grid.cy(j))) - half, yb = coord_t(scale_(grid.cy(j))) + half;
            rects.emplace_back(Points{ Point(xa, ya), Point(xb, ya), Point(xb, yb), Point(xa, yb) });
            i = k + 1;
        }
    }
    return union_ex(rects);
}

// UNLAYERED_MOD: smooth the edges this file made, keep the model's. Every edge a top cuts into a planar layer (the cut under
// it, a held island's edge) is pieced together on the analysis grid and from sections at several heights: under a ramp
// each band of curved layers cuts the planar layers at its own height, so where a slanted face of the model crosses from
// one band to the next the edge jumps sideways (0.3-1 mm on Benchy's deck front), and the walls trace each jump. Here
// the outline is resampled every 0.1 mm and each point that is not on a `fixed` edge (the layer's own slice, an area
// printed separately) is moved to the Gaussian average (sigma, along the outline) of its neighbours; points on a fixed
// edge stay, so the smoothed edge still meets them. A staircase becomes the line through it; a corner of the cut is
// rounded by about sigma (0.9 mm: the deck front's jumps are up to 1 mm apart).
// `snap`: an edge within 0.12 mm of these lines (the curved tops' outlines) is theirs: it is put on them and stays. Towards
// a point that stays the window shrinks with the distance, the same on both sides: a straight edge is straight to its end
// (it bent round the corner there by up to 0.3 mm: a wall printed into the curved layers' end at one corner of Benchy's rim,
// a gap at the other).
static ExPolygons smooth_free_edges(const ExPolygons &area, const AABBTreeLines::LinesDistancer<Line> &fixed, double sigma,
                                    const AABBTreeLines::LinesDistancer<Line> *snap = nullptr)
{
    if (sigma <= 0 || area.empty()) return area;
    const double step = 0.1, tol = 0.03;
    const int    W    = std::max(1, int(std::ceil(3. * sigma / step)));
    std::vector<double> w(size_t(2 * W + 1));
    for (int d = -W; d <= W; ++ d) w[size_t(d + W)] = std::exp(-0.5 * sqr(d * step / sigma));
    auto run = [&](const Polygon &poly) {
        // resample
        Points pts;
        const size_t n = poly.points.size();
        for (size_t i = 0; i < n; ++ i) {
            const Vec2d a = unscaled(poly.points[i]), b = unscaled(poly.points[(i + 1) % n]);
            const double len = (b - a).norm();
            const int    k   = std::max(1, int(std::ceil(len / step)));
            for (int j = 0; j < k; ++ j) pts.push_back(Point::new_scale(a + (b - a) * (double(j) / k)));
        }
        const size_t m = pts.size();
        if (m < 3) return poly;
        std::vector<char> fx(m);
        bool any_free = false, any_snap = false;
        for (size_t i = 0; i < m; ++ i) {
            fx[i] = fixed.distance_from_lines<false>(pts[i]) < scale_(tol);
            if (! fx[i] && snap != nullptr) {
                const auto [dist, idx, np] = snap->distance_from_lines_extra<false>(pts[i]);
                if (dist < scale_(0.12)) { pts[i] = np.template cast<coord_t>(); fx[i] = 2; any_snap = true; }
            }
            any_free |= ! fx[i];
        }
        if (! any_free && ! any_snap) return poly;
        std::vector<int> half(m, int(m)); // samples to the nearest point that stays
        for (int pass = 0; pass < 2; ++ pass)
            for (size_t i = 0; i < m; ++ i) half[i] = fx[i] ? 0 : std::min(half[i], half[(i + m - 1) % m] + 1);
        for (int pass = 0; pass < 2; ++ pass)
            for (size_t i = m; i -- > 0;) half[i] = fx[i] ? 0 : std::min(half[i], half[(i + 1) % m] + 1);
        // a window longer than the loop would wrap onto itself
        const int Wl = std::min(W, int(m / 2) - 1);
        if (Wl < 1) return poly;
        auto blur = [&](const std::vector<Vec2d> &in) {
            std::vector<Vec2d> o(m);
            for (size_t i = 0; i < m; ++ i) {
                if (fx[i]) { o[i] = in[i]; continue; }
                Vec2d acc = Vec2d::Zero(); double ws = 0;
                const int Wi = std::min(Wl, half[i]);
                for (int d = -Wi; d <= Wi; ++ d) {
                    acc += w[size_t(d + W)] * in[(i + 2 * m + size_t(d)) % m];
                    ws  += w[size_t(d + W)];
                }
                o[i] = acc / ws;
            }
            return o;
        };
        // 2 G - G*G: a Gaussian alone pulls a curve in by about sigma^2 / 2r (0.15 mm on Benchy's chimney, whose ring
        // then had no room for its inner loops); this keeps curves where they are and still flattens a staircase
        std::vector<Vec2d> p0(m);
        for (size_t i = 0; i < m; ++ i) p0[i] = pts[i].cast<double>();
        const std::vector<Vec2d> g1 = blur(p0), g2 = blur(g1);
        Polygon out;
        out.points.reserve(m);
        for (size_t i = 0; i < m; ++ i) out.points.emplace_back((fx[i] ? p0[i] : Vec2d(2. * g1[i] - g2[i])).cast<coord_t>());
        out.douglas_peucker(scale_(0.005));
        return out;
    };
    Polygons pp;
    for (const ExPolygon &e : area) {
        pp.push_back(run(e.contour));
        for (const Polygon &h : e.holes) pp.push_back(run(h));
    }
    return union_ex(pp);
}

// UNLAYERED_MOD: rebuild a sharp corner the grid blunted. A top's outline is traced from surface samples 0.25 mm apart, so
// at a sharp corner (Benchy's bow rail, where its two sides meet in a V) the tip falls between samples: the last half
// millimetre of one side bent toward it, and the wall loops traced that kink as a nub. Where the outline turns more than
// 50 deg within 0.6 mm, the two sides (0.5-1.5 mm before and after the turn) are extended to where they meet and the
// corner put there, if that is within 0.4 mm of the traced one. A planar slicer's cut of the facets gets the V exactly.
// `keep`: corners there are left alone (a seam with another top must stay as traced on both sides).
static Polygon sharpen_corners(const Polygon &poly, const ExPolygons &keep)
{
    const size_t n = poly.points.size();
    if (n < 6) return poly;
    std::vector<Vec2d> v(n);
    for (size_t i = 0; i < n; ++ i) v[i] = Vec2d(unscale<double>(poly.points[i].x()), unscale<double>(poly.points[i].y()));
    // arc length from vertex 0
    std::vector<double> sacc(n + 1, 0.);
    for (size_t i = 0; i < n; ++ i) sacc[i + 1] = sacc[i] + (v[(i + 1) % n] - v[i]).norm();
    const double L = sacc[n];
    if (L < 4.) return poly;
    // the point at arc length t (mod L)
    auto at = [&](double t) {
        t = std::fmod(std::fmod(t, L) + L, L);
        const size_t i = size_t(std::upper_bound(sacc.begin(), sacc.end(), t) - sacc.begin()) - 1;
        const size_t j = (i + 1) % n;
        const double seg = sacc[i + 1] - sacc[i];
        return seg > 1e-12 ? Vec2d(v[i] + (v[j] - v[i]) * ((t - sacc[i]) / seg)) : v[i];
    };
    auto turn = [&](double t) {
        const Vec2d a = at(t) - at(t - 0.3), b = at(t + 0.3) - at(t);
        if (a.norm() < 1e-9 || b.norm() < 1e-9) return 0.;
        return std::acos(std::clamp(a.normalized().dot(b.normalized()), -1., 1.)) * 180. / M_PI;
    };
    // corners: runs of vertices where the outline turns over 50 deg
    std::vector<char> sharp(n, 0);
    bool any = false;
    for (size_t i = 0; i < n; ++ i) if (turn(sacc[i]) > 50.) { sharp[i] = 1; any = true; }
    if (! any) return poly;
    struct Corner { double t0, t1; Vec2d X; };
    std::vector<Corner> corners;
    size_t start = 0;
    while (start < n && sharp[start]) ++ start;
    if (start == n) return poly;
    for (size_t c = 0; c < n; ++ c) {
        const size_t i = (start + c) % n;
        if (! sharp[i] || sharp[(i + n - 1) % n]) continue;
        size_t j = i;
        while (sharp[(j + 1) % n] && (j + 1) % n != i) j = (j + 1) % n;
        double t0 = sacc[i], t1 = sacc[j];
        if (t1 < t0) t1 += L;
        if (t1 - t0 > 0.6) continue; // a bend, not a corner
        const double a0 = t0 - 0.5, a1 = t1 + 0.5;
        const Vec2d p0 = at(a0 - 1.0), p1 = at(a0), q0 = at(a1), q1 = at(a1 + 1.0);
        const Vec2d da = p1 - p0, db = q1 - q0;
        const double den = da.x() * db.y() - da.y() * db.x();
        if (std::abs(den) < 1e-9 * da.norm() * db.norm() + 1e-12) continue;
        // the sides must be straight there (not a curve going into the corner)
        if (turn(a0 - 0.5) > 15. || turn(a1 + 0.5) > 15.) continue;
        const double u = ((q0 - p1).x() * db.y() - (q0 - p1).y() * db.x()) / den;
        const Vec2d  X = p1 + da * u;
        const Vec2d  mid = at(0.5 * (t0 + t1));
        if ((X - mid).norm() > 0.4 || u < 0.) continue;
        if (! keep.empty()) {
            const Point px = Point::new_scale(X.x(), X.y());
            bool kept = false;
            for (const ExPolygon &e : keep) if (e.contains(px)) { kept = true; break; }
            if (kept) continue;
        }
        corners.push_back({ a0, a1, X });
    }
    if (corners.empty()) return poly;
    // rebuild: original vertices outside every [a0, a1], each corner as at(a0), X, at(a1)
    auto inside = [&](double t, const Corner &cr) {
        double tt = t;
        while (tt < cr.t0) tt += L;
        return tt <= cr.t1;
    };
    Points out;
    std::vector<char> done(corners.size(), 0);
    for (size_t i = 0; i < n; ++ i) {
        int in = -1;
        for (size_t k = 0; k < corners.size(); ++ k) if (inside(sacc[i], corners[k])) { in = int(k); break; }
        if (in < 0) { out.push_back(poly.points[i]); continue; }
        if (done[in]) continue;
        done[in] = 1;
        const Corner &cr = corners[in];
        const Vec2d a = at(cr.t0), b = at(cr.t1);
        out.push_back(Point::new_scale(a.x(), a.y()));
        out.push_back(Point::new_scale(cr.X.x(), cr.X.y()));
        out.push_back(Point::new_scale(b.x(), b.y()));
    }
    // a corner whose span holds no vertex of its own start is still added where it begins
    for (size_t k = 0; k < corners.size(); ++ k) if (! done[k]) return poly;
    return out.size() >= 3 ? Polygon(std::move(out)) : poly;
}
static ExPolygons sharpen_corners(const ExPolygons &in, const ExPolygons &keep)
{
    Polygons pp;
    for (const ExPolygon &e : in) {
        pp.push_back(sharpen_corners(e.contour, keep));
        for (const Polygon &h : e.holes) pp.push_back(sharpen_corners(h, keep));
    }
    return union_ex(pp);
}

// UNLAYERED_MOD: the same columns as cells_to_expolygons, but outlined at sub-cell resolution. The square raster's 0.25 mm
// stairs could not be simplified away (a Douglas-Peucker tolerance under the step keeps alternate corners: on a diagonal
// edge a 0.18 mm sawtooth with a 0.35 mm period), and every curved loop and fill edge is an offset of this outline, so
// the edges of the curved layers came out jagged. Here the column mask is blurred by a 3x3 binomial kernel and its 0.5
// iso-line is traced by marching squares between column centres, with linear interpolation:
//  * a straight edge along the grid stays exactly where the square raster had it (the blur is symmetric);
//  * a diagonal staircase becomes a straight line, a shallow one a gentle curve instead of a step;
//  * corners are rounded by less than a cell, single isolated columns disappear (both narrower than a bead);
//  * two tops that share an edge get the same seam (the blur is linear: their two fields add up to the union's).
// [wi0, wi1] x [wj0, wj1]: only the columns of this window are looked at (all columns by default); the caller makes sure
// none outside it is in, plus one column of margin for the blur.
// With `val`: the region where val <= val_iso among the columns `pred` takes in, outlined along the iso-line of val
// itself, averaged over those columns by a 5x5 binomial kernel (normalised convolution). For a stepped field such as
// a top's ramp of curved layers (kmin), whose cell-by-cell boundary is noisy (the clearance limit stepping between
// cells): the outline of the mask "kmin <= k" zigzagged ~0.3 mm with a period of 3 columns even after the 3x3 blur,
// the field's own contour does not. Columns pred leaves out do not count; the caller clips the result to them.
ExPolygons cells_to_expolygons_smooth(const Grid &grid, const std::function<bool(const Cell &)> &pred,
                                      int wi0 = 0, int wj0 = 0, int wi1 = -1, int wj1 = -1,
                                      const std::function<float(const Cell &)> *val = nullptr, float val_iso = 0.f)
{
    if (wi1 < 0) wi1 = grid.nx - 1;
    if (wj1 < 0) wj1 = grid.ny - 1;
    wi0 = std::max(0, wi0); wj0 = std::max(0, wj0);
    wi1 = std::min(grid.nx - 1, wi1); wj1 = std::min(grid.ny - 1, wj1);
    const int nx = wi1 - wi0 + 1, ny = wj1 - wj0 + 1;
    if (nx <= 0 || ny <= 0)
        return {};
    // Mask with a one-column border of zeros, so every contour closes.
    const int W = nx + 2, H = ny + 2;
    std::vector<float> m(size_t(W) * H, 0.f), t(size_t(W) * H, 0.f), f(size_t(W) * H, 0.f);
    auto id = [W](int a, int b) { return size_t(b) * W + a; }; // a = i - wi0 + 1, b = j - wj0 + 1
    bool any = false;
    std::vector<float> vv; // the field's value per column (val mode)
    if (val != nullptr) vv.assign(size_t(W) * H, 0.f);
    for (int j = 0; j < ny; ++ j)
        for (int i = 0; i < nx; ++ i)
            for (int u = grid.first(wi0 + i, wj0 + j); u < grid.last(wi0 + i, wj0 + j); ++ u)
                if (pred(grid.cells[u])) {
                    m[id(i + 1, j + 1)] = 1.f;
                    if (val != nullptr) vv[id(i + 1, j + 1)] = (*val)(grid.cells[u]);
                    any = true;
                    break;
                }
    if (! any)
        return {};
    if (val == nullptr) {
        // Separable [1 2 1] / 4 blur (the border stays zero).
        for (int b = 1; b < H - 1; ++ b)
            for (int a = 1; a < W - 1; ++ a)
                t[id(a, b)] = 0.25f * m[id(a - 1, b)] + 0.5f * m[id(a, b)] + 0.25f * m[id(a + 1, b)];
        for (int b = 1; b < H - 1; ++ b)
            for (int a = 1; a < W - 1; ++ a)
                f[id(a, b)] = 0.25f * t[id(a, b - 1)] + 0.5f * t[id(a, b)] + 0.25f * t[id(a, b + 1)];
    } else {
        // Normalised 5x5 binomial average of the field over the columns in; f = 0.5 + (iso - average), so the 0.5
        // iso-line below is the field's own iso-line, linearly interpolated. Columns with none in reach are out.
        static const float kw[5] = { 1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16 };
        std::vector<float> sw(size_t(W) * H, 0.f), sv(size_t(W) * H, 0.f), tw(size_t(W) * H, 0.f), tv(size_t(W) * H, 0.f);
        for (int b = 1; b < H - 1; ++ b)
            for (int a = 1; a < W - 1; ++ a)
                for (int d = -2; d <= 2; ++ d) {
                    const int aa = a + d;
                    if (aa < 1 || aa > W - 2 || m[id(aa, b)] == 0.f) continue;
                    tw[id(a, b)] += kw[d + 2];
                    tv[id(a, b)] += kw[d + 2] * vv[id(aa, b)];
                }
        for (int b = 1; b < H - 1; ++ b)
            for (int a = 1; a < W - 1; ++ a)
                for (int d = -2; d <= 2; ++ d) {
                    const int bb = b + d;
                    if (bb < 1 || bb > H - 2) continue;
                    sw[id(a, b)] += kw[d + 2] * tw[id(a, bb)];
                    sv[id(a, b)] += kw[d + 2] * tv[id(a, bb)];
                }
        bool any_in = false;
        for (int b = 0; b < H; ++ b)
            for (int a = 0; a < W; ++ a) {
                const size_t q = id(a, b);
                f[q] = sw[q] > 1e-4f ? 0.5f + (val_iso - sv[q] / sw[q]) : -1.f;
                // The mask for what the smoothing must not lose: the columns in whose own value is under the iso.
                m[q] = (m[q] != 0.f && vv[q] <= val_iso) ? 1.f : 0.f;
                any_in |= m[q] != 0.f;
            }
        if (! any_in)
            return {};
    }

    constexpr float iso = 0.5f;
    auto in = [&](int a, int b) { return f[id(a, b)] >= iso; };
    // Lattice node (a, b) is the centre of column (a - 1, b - 1); the border nodes lie one cell outside the grid.
    auto node = [&grid, wi0, wj0](int a, int b) { return Point(coord_t(scale_(grid.cx(wi0 + a - 1))), coord_t(scale_(grid.cy(wj0 + b - 1)))); };
    // The crossing on the lattice edge between two nodes, computed from the lower-indexed node so both squares sharing the
    // edge get the very same point (and the union merges them exactly).
    auto cross = [&](int a0, int b0, int a1, int b1) {
        if (b1 < b0 || (b1 == b0 && a1 < a0)) { std::swap(a0, a1); std::swap(b0, b1); }
        const double v0 = f[id(a0, b0)], v1 = f[id(a1, b1)];
        const double s  = std::clamp((double(iso) - v0) / (v1 - v0), 0., 1.);
        const Vec2d  p0(grid.cx(wi0 + a0 - 1), grid.cy(wj0 + b0 - 1)), p1(grid.cx(wi0 + a1 - 1), grid.cy(wj0 + b1 - 1));
        const Vec2d  p = p0 + (p1 - p0) * s;
        return Point(coord_t(scale_(p.x())), coord_t(scale_(p.y())));
    };

    Polygons polys;
    for (int b = 0; b + 1 < H; ++ b) {
        int a = 0;
        while (a + 1 < W) {
            // Fully inside squares: one rectangle per row run.
            if (in(a, b) && in(a + 1, b) && in(a + 1, b + 1) && in(a, b + 1)) {
                int e = a + 1;
                while (e + 1 < W && in(e + 1, b) && in(e + 1, b + 1)) ++ e;
                const Point p0 = node(a, b), p1 = node(e, b + 1);
                polys.emplace_back(Points{ p0, Point(p1.x(), p0.y()), p1, Point(p0.x(), p1.y()) });
                a = e;
                continue;
            }
            // Corners counter-clockwise (+Y up): (a,b) (a+1,b) (a+1,b+1) (a,b+1).
            const int  ca[4] = { a, a + 1, a + 1, a }, cb[4] = { b, b, b + 1, b + 1 };
            const bool ci[4] = { in(ca[0], cb[0]), in(ca[1], cb[1]), in(ca[2], cb[2]), in(ca[3], cb[3]) };
            const int  nin   = int(ci[0]) + int(ci[1]) + int(ci[2]) + int(ci[3]);
            if (nin > 0) {
                const bool saddle = nin == 2 && ci[0] == ci[2];
                const float centre = 0.25f * (f[id(ca[0], cb[0])] + f[id(ca[1], cb[1])] + f[id(ca[2], cb[2])] + f[id(ca[3], cb[3])]);
                if (saddle && centre < iso) {
                    // Two separate corners.
                    for (int k = 0; k < 4; ++ k)
                        if (ci[k]) {
                            const int kn = (k + 1) % 4, kp = (k + 3) % 4;
                            polys.emplace_back(Points{ node(ca[k], cb[k]), cross(ca[k], cb[k], ca[kn], cb[kn]), cross(ca[kp], cb[kp], ca[k], cb[k]) });
                        }
                } else {
                    // Walk the square: inside corners and the crossings between them.
                    Points pts;
                    for (int k = 0; k < 4; ++ k) {
                        const int kn = (k + 1) % 4;
                        if (ci[k]) pts.push_back(node(ca[k], cb[k]));
                        if (ci[k] != ci[kn]) pts.push_back(cross(ca[k], cb[k], ca[kn], cb[kn]));
                    }
                    if (pts.size() >= 3)
                        polys.emplace_back(std::move(pts));
                }
            }
            ++ a;
        }
    }
    // Pieces share their edges exactly; a micron's closing also fuses any rounding hairline.
    ExPolygons out = closing_ex(polys, 1000.f);
    // The 0.5 iso-line of the blurred mask drops what is under about two columns wide: a strip one column wide peaks
    // at 0.5, a small cluster under it. A thin rim's top is such a strip (Benchy's bow rim, cut into height bands, came
    // out as a row of crumbs). What the blur lost is put back from the square raster: the raster beyond the smooth
    // outline grown by 0.3 g, opened so the stairs' own corners (under 0.2 g out from the smooth edge) do not count.
    {
        Polygons rects;
        const coord_t half = coord_t(scale_(grid.g * 0.5)) + 1000;
        for (int b = 1; b < H - 1; ++ b) {
            int a = 1;
            while (a < W - 1) {
                if (m[id(a, b)] == 0.f) { ++ a; continue; }
                int e = a;
                while (e + 1 < W - 1 && m[id(e + 1, b)] != 0.f) ++ e;
                const Point pa = node(a, b), pe = node(e, b);
                rects.emplace_back(Points{ Point(pa.x() - half, pa.y() - half), Point(pe.x() + half, pa.y() - half),
                                           Point(pe.x() + half, pa.y() + half), Point(pa.x() - half, pa.y() + half) });
                a = e + 1;
            }
        }
        const ExPolygons lost = opening_ex(diff_ex(union_ex(rects), offset_ex(out, float(scale_(0.3 * grid.g)))), float(scale_(0.15 * grid.g)));
        if (! lost.empty())
            out = union_ex(out, intersection_ex(offset_ex(lost, float(scale_(0.3 * grid.g))), union_ex(rects)));
    }
    return out;
}

// Grows `tiles` out to the outline where it is within `reach` of it, so the cell raster does not
// leave a strip of planar material along the wall.
ExPolygons reach_outline(const ExPolygons &tiles, const ExPolygons &outline, double reach)
{
    const float r = float(scale_(reach));
    const ExPolygons band = diff_ex(outline, offset_ex(outline, -r));
    ExPolygons grown = intersection_ex(offset_ex(tiles, r), band);
    append(grown, tiles);
    return intersection_ex(union_ex(grown), outline);
}

void collect_paths(const ExtrusionEntity *e, std::vector<const ExtrusionPath *> &out)
{
    if (const auto *p = dynamic_cast<const ExtrusionPath *>(e))
        out.push_back(p);
    else if (const auto *mp = dynamic_cast<const ExtrusionMultiPath *>(e))
        for (const ExtrusionPath &p : mp->paths) out.push_back(&p);
    else if (const auto *lp = dynamic_cast<const ExtrusionLoop *>(e))
        for (const ExtrusionPath &p : lp->paths) out.push_back(&p);
}

bool is_shell(const ExtrusionEntity *e)
{
    if (const auto *c = dynamic_cast<const ExtrusionEntityCollection *>(e)) {
        if (c->entities.empty())
            return false;
        for (const ExtrusionEntity *x : c->entities)
            if (! is_shell(x)) return false;
        return true;
    }
    std::vector<const ExtrusionPath *> paths;
    collect_paths(e, paths);
    return ! paths.empty() && std::all_of(paths.begin(), paths.end(), [](const ExtrusionPath *p) { return p->nonplanar_shell; });
}

// Removes `cut` (scaled) from every extrusion under `e`, appending the result to `out`.
// Entities that do not touch `cut` are copied unchanged. Returns true if anything was cut.
bool clip_entity(const ExtrusionEntity *e, const ExPolygons &cut, const BoundingBox &cut_bb, ExtrusionEntityCollection &out)
{
    if (const auto *c = dynamic_cast<const ExtrusionEntityCollection *>(e)) {
        auto sub = std::make_unique<ExtrusionEntityCollection>();
        sub->no_sort = c->no_sort;
        bool changed = false;
        for (const ExtrusionEntity *x : c->entities)
            changed |= clip_entity(x, cut, cut_bb, *sub);
        if (! changed)
            out.append(*c);
        else if (! sub->entities.empty())
            out.entities.push_back(sub.release());
        return changed;
    }
    std::vector<const ExtrusionPath *> paths;
    collect_paths(e, paths);
    if (paths.empty()) {
        out.append(*e);
        return false;
    }
    BoundingBox bb;
    for (const ExtrusionPath *p : paths)
        for (const Point3 &pt : p->polyline.points) bb.merge(Point(pt.x(), pt.y()));
    bool touches = bb.defined && bb.overlap(cut_bb);
    if (touches)
        touches = std::any_of(paths.begin(), paths.end(), [&cut](const ExtrusionPath *p) {
            return ! intersection_pl(Polylines{ p->polyline.to_polyline() }, cut).empty();
        });
    if (! touches) {
        out.append(*e);
        return false;
    }
    for (const ExtrusionPath *p : paths) {
        Polylines kept = diff_pl(Polylines{ p->polyline.to_polyline() }, cut);
        for (Polyline &pl : kept) {
            // Slivers left by the cut (shorter than ~2 beads) are not worth printing and would stand in
            // the way of the curved layers printed later over the same spot.
            if (pl.points.size() < 2 || pl.length() < scale_(0.8))
                continue;
            out.entities.push_back(new ExtrusionPath(Polyline3(pl), *p));
        }
    }
    return true;
}

// Largest layer print_z <= z (the planar top under a point), or -1 if none.
double planar_top_below(const std::vector<double> &print_zs, double z)
{
    auto it = std::upper_bound(print_zs.begin(), print_zs.end(), z + 1e-6);
    return it == print_zs.begin() ? -1. : *(it - 1);
}

// Curved shells built at slice time (with the slice-level clip), put into the fills by make_nonplanar_top() after
// infill. Keyed by the PrintObject; valid while its layers are the ones they were built for.
// UNLAYERED_MOD: gradual base. Under a curved band the planar layers bend up toward it instead of stepping up to it: a
// layer at nominal height z is printed at psi(z), a warp of the column's height that is the identity a depth D under the
// band's bottom U and flattens the layers toward U above that. In depth d = U - z: the layers are q(d) = rho + (1 - rho) d / D
// of their height thick (rho at U, a full layer at D), so they lean toward U's slope by 1 - q (most at the top, none at D),
// and the layers that end against U end where their bottom is a hair under it: no steps, no air under the band. Per node of
// the analysis grid (a top's column): U, D, rho; psi between the columns is the weighted mean of their warps (continuous).
struct NpFan
{
    double x0 = 0, y0 = 0, g = 0.25;
    int    nx = 0, ny = 0;
    std::vector<int> head, cnt; // the grid's columns
    struct Node { float U = 0, D = 0, rho = 1, lo = 0, hi = 0, bot = 0, top = 0; bool fan = false, mat = false; };
    std::vector<Node> nodes;    // per grid node
    double h = 0.2, tmin = 0.08;
    static double warp(const Node &n, double z)
    {
        if (! n.fan || n.rho >= 1.f || n.D <= 0.f) return z;
        const double D = n.D, rho = n.rho, d = n.U - z;
        if (d >= D) return z;
        if (d >= 0.) return n.U - D + rho * (D - d) + (1. - rho) * (D * D - d * d) / (2. * D);
        return n.U - (1. - rho) * D / 2. - rho * d;
    }
    // top: the nominal level whose warp reaches U
    static double nominal_top(const Node &n) { return n.fan && n.rho < 1.f ? n.U + (1. - n.rho) * n.D / (2. * n.rho) : n.U; }
    // The height nominal level z prints at, (x, y) in the slice frame; false where no fan node governs it.
    bool psi(double x, double y, double z, double &out, double *U = nullptr) const
    {
        const double fx = (x - x0) / g, fy = (y - y0) / g;
        const int    i0 = int(std::floor(fx)), j0 = int(std::floor(fy));
        double sw = 0., sz = 0., su = 0., swf = 0.;
        for (int dj = 0; dj <= 1; ++ dj)
            for (int di = 0; di <= 1; ++ di) {
                const int i = i0 + di, j = j0 + dj;
                if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
                const double w = (di ? fx - i0 : 1. - (fx - i0)) * (dj ? fy - j0 : 1. - (fy - j0));
                if (w <= 1e-9) continue;
                const int c = j * nx + i;
                const Node *best = nullptr, *mat = nullptr;
                for (int v = head[size_t(c)]; v < head[size_t(c)] + cnt[size_t(c)]; ++ v) {
                    const Node &n = nodes[size_t(v)];
                    if (n.fan && z >= n.lo && z <= n.hi) { best = &n; break; }
                    if (n.mat && z >= n.bot - 1e-6 && z <= n.top + 1e-6) mat = &n;
                }
                if (best != nullptr) { sw += w; swf += w; sz += w * warp(*best, z); su += w * best->U; }
                else if (mat != nullptr) { sw += w; sz += w * z; }
            }
        // A point no corner's node spans at z (the model's edge between columns, under a roof's rim) takes the nodes within two
        // columns, by inverse squared distance: it printed flat beside warped points, a step of 0.4 mm into the band over it.
        if (sw <= 0.) {
            for (int dj = -1; dj <= 2; ++ dj)
                for (int di = -1; di <= 2; ++ di) {
                    const int i = i0 + di, j = j0 + dj;
                    if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
                    const double dd = std::hypot(fx - i, fy - j);
                    if (dd > 2.) continue;
                    const double w = 1. / (dd * dd + 0.05);
                    const int c = j * nx + i;
                    const Node *best = nullptr, *mat = nullptr;
                    for (int v = head[size_t(c)]; v < head[size_t(c)] + cnt[size_t(c)]; ++ v) {
                        const Node &n = nodes[size_t(v)];
                        if (n.fan && z >= n.lo && z <= n.hi) { best = &n; break; }
                        if (n.mat && z >= n.bot - 1e-6 && z <= n.top + 1e-6) mat = &n;
                    }
                    if (best != nullptr) { sw += w; swf += w; sz += w * warp(*best, z); su += w * best->U; }
                    else if (mat != nullptr) { sw += w; sz += w * z; }
                }
        }
        // (any warped corner counts: a cut-off made a point next to warped ones print flat, a step of up to 0.4 mm)
        if (swf <= 0. || sw <= 0.) return false;
        out = sz / sw;
        if (U != nullptr) *U = su / swf;
        return true;
    }
};

struct NpCached
{
    struct Shell { size_t layer; size_t region; std::unique_ptr<ExtrusionEntityCollection> shell; };
    std::vector<Shell>   shells;
    std::vector<const Layer *> layers;
    std::vector<ExPolygons>    cut; // per layer: what the slice-level clip took away (the shells' band)
    std::vector<ExPolygons>    hole; // per layer: the part of cut left in the slices, clipped after the perimeters (see below)
    ExPolygons                 cover; // what the top curved layers cover (their beads, closed)
    std::vector<ExPolygons>    held_under; // per layer: where it stands on a held island printed with a shell (not the clipped layer below)
    std::vector<ExPolygons>    held_above; // per layer: held islands on the layer above (printed later), so not a real top here
    std::shared_ptr<const NonplanarZaaLimits> zaa; // Z contouring limits beside the shells
    std::shared_ptr<const NpFan>              fan; // gradual base (nullptr: off)
};

// Shell material per 0.1 mm cell, already grown by the nozzle's reach: (host layer, highest z) pairs.
class NpZaaMap final : public NonplanarZaaLimits
{
public:
    double x0 = 0, y0 = 0, cell = 0.1;
    int    nx = 0, ny = 0;
    std::vector<std::vector<std::pair<int, float>>> v;
    // Per cell directly under a shell bead (half its width, no nozzle reach): (host layer, lowest bead z). The band's
    // bottom there is that bead's z less one layer: S - T where all n curved layers are printed.
    std::vector<std::vector<std::pair<int, float>>> band;
    // Per cell within the nozzle face's reach of a shell bead (kReachFace past its centre): (host layer, lowest bead z). A planar
    // point printed before that host is never higher than this plus kReachUp (smooth base): the bead's nozzle face passes over it.
    std::vector<std::vector<std::pair<int, float>>> reach;
    static constexpr double kReachFace = 0.45, kReachUp = 0.1;
    double layer_h = 0.2;
    std::vector<double> layer_z; // print_z per layer id
    // A band is the one over a layer only if its bottom is within this of the layer's top: a cell between the beads of the band
    // just over the layer that only had a band far above it (the cabin roof, 25 mm up) left a point of the layer at its height,
    // a spike 0.19 mm into the lowest curved layer printed over it.
    static constexpr double kBandNear = 2.;
    bool band_near(size_t layer_id, float zl) const { return layer_id >= layer_z.size() || double(zl) - layer_h <= layer_z[layer_id] + kBandNear; }
    double band_min = -1.; // smooth base (see band_contour_min)
    double band_contour_min() const override { return band_min; }
    std::shared_ptr<const NpFan> fan;
    bool leaf(size_t, double print_z, double height, double x, double y, double &top, double &bottom, double &u) const override
    {
        if (! fan || ! fan->psi(x, y, print_z, top, &u)) return false;
        if (! fan->psi(x, y, print_z - height, bottom)) bottom = print_z - height;
        return true;
    }
    double leaf_min() const override { return fan ? fan->tmin : 0.; }

    bool band_bottom(size_t layer_id, double x, double y, double &z) const override
    {
        const int i = int(std::floor((x - x0) / cell)), j = int(std::floor((y - y0) / cell));
        if (i < 0 || j < 0 || i >= nx || j >= ny)
            return false;
        bool found = false;
        z = 1e30;
        for (const auto &[l, zl] : band[size_t(j) * nx + i])
            if (size_t(l) >= layer_id && band_near(layer_id, zl)) {
                z     = std::min(z, double(zl) - layer_h);
                found = true;
            }
        // UNLAYERED_MOD: a gap in the band's cells (between lines, at their ends and turns, short of the outline; or only a lower
        // top's band there) takes the band of the nearest cell within 0.4 mm that has one: a planar layer kept there by its bottom
        // stayed at its own height, 0.19 mm up in the lowest curved layer printed over it (smooth base, Z contouring)
        if (found && band_min >= 0. && ! reach.empty()) {
            for (const auto &[l, zl] : reach[size_t(j) * nx + i])
                if (size_t(l) >= layer_id) z = std::min(z, double(zl) + kReachUp);
        }
        if (! found) {
            const int R = 4;
            int bd = 1 << 30;
            for (int dj = -R; dj <= R; ++ dj)
                for (int di = -R; di <= R; ++ di) {
                    const int a = i + di, b = j + dj, d2 = di * di + dj * dj;
                    if (a < 0 || b < 0 || a >= nx || b >= ny || d2 > R * R || d2 > bd) continue;
                    double zz = 1e30; bool f = false;
                    for (const auto &[l, zl] : band[size_t(b) * nx + a])
                        if (size_t(l) >= layer_id && band_near(layer_id, zl)) { zz = std::min(zz, double(zl) - layer_h); f = true; }
                    if (! f) continue;
                    if (d2 < bd) { bd = d2; z = zz; } else z = std::min(z, zz);
                    found = true;
                }
        }
        return found;
    }

    bool query(size_t layer_id, double print_z, double x, double y, double &z_floor, bool &no_raise) const override
    {
        const int i = int(std::floor((x - x0) / cell)), j = int(std::floor((y - y0) / cell));
        if (i < 0 || j < 0 || i >= nx || j >= ny)
            return false;
        const auto &e = v[size_t(j) * nx + i];
        if (e.empty())
            return false;
        z_floor  = -1e30;
        no_raise = false;
        for (const auto &[l, z] : e) {
            if (size_t(l) < layer_id)
                z_floor = std::max(z_floor, double(z));
            else if (double(z) <= print_z + 0.5)
                no_raise = true;
        }
        return true;
    }
};

// UNLAYERED_MOD: gradual base (nonplanar_gradual_base, an object setting)
static bool np_gradual_setting(const PrintObject &object)
{
    return object.config().nonplanar_gradual_base.value;
}
// The warp of the layers under a band (NpFan); NPTOP_FAN=0/1 overrides the setting (testing).
static bool np_gradual_base(const PrintObject &object)
{
    static const char *e = std::getenv("NPTOP_FAN");
    return e != nullptr ? std::atoi(e) != 0 : np_gradual_setting(object);
}

// UNLAYERED_MOD: smooth base (see band_contour_min), part of the gradual base: the thinnest the planar layer under a band is
// kept at (it is contoured down onto the band's bottom), or -1 when off. NPTOP_SMOOTH_BASE=<mm> overrides (< 0: off).
static double np_smooth_base_min(const PrintObject &object)
{
    static const char *e = std::getenv("NPTOP_SMOOTH_BASE");
    return e != nullptr ? std::atof(e) : np_gradual_setting(object) ? 0.06 : -1.;
}

std::shared_ptr<const NonplanarZaaLimits> np_build_zaa(const PrintObject &object, const NpCached &c)
{
    const PrintConfig &pc     = object.print()->config();
    const double       nozzle = pc.nozzle_diameter.values.empty() ? 0.4 : pc.nozzle_diameter.values.front();
    struct S { double x, y, z, r; int l; };
    std::vector<S> samples;
    for (const NpCached::Shell &sh : c.shells) {
        if (sh.layer >= object.layers().size()) continue;
        const double pz = object.layers()[sh.layer]->print_z;
        std::function<void(const ExtrusionEntity *)> visit = [&](const ExtrusionEntity *e) {
            if (const auto *cc = dynamic_cast<const ExtrusionEntityCollection *>(e)) { for (const ExtrusionEntity *x : cc->entities) visit(x); return; }
            std::vector<const ExtrusionPath *> paths;
            collect_paths(e, paths);
            for (const ExtrusionPath *p : paths) {
                // a bead's half width plus the nozzle's reach beyond its centre
                const double r = 0.5 * p->width + nozzle;
                const Points3 &pts = p->polyline.points;
                for (size_t i = 0; i + 1 < pts.size(); ++ i) {
                    const Vec3d a(unscale<double>(pts[i].x()), unscale<double>(pts[i].y()), pz + unscale<double>(pts[i].z()));
                    const Vec3d b(unscale<double>(pts[i + 1].x()), unscale<double>(pts[i + 1].y()), pz + unscale<double>(pts[i + 1].z()));
                    const int   ns = std::max(1, int(std::ceil((b - a).head<2>().norm() / 0.1)));
                    for (int s = 0; s <= ns; ++ s) {
                        const Vec3d q = a + (b - a) * (double(s) / ns);
                        samples.push_back({ q.x(), q.y(), q.z(), r, int(sh.layer) });
                    }
                }
            }
        };
        visit(sh.shell.get());
    }
    if (samples.empty())
        return nullptr;
    auto m = std::make_shared<NpZaaMap>();
    double xa = 1e30, ya = 1e30, xb = -1e30, yb = -1e30, rmax = 0;
    for (const S &s : samples) { xa = std::min(xa, s.x); ya = std::min(ya, s.y); xb = std::max(xb, s.x); yb = std::max(yb, s.y); rmax = std::max(rmax, s.r); }
    m->x0 = xa - rmax - m->cell;
    m->y0 = ya - rmax - m->cell;
    m->nx = int(std::ceil((xb - xa + 2. * rmax) / m->cell)) + 3;
    m->ny = int(std::ceil((yb - ya + 2. * rmax) / m->cell)) + 3;
    m->v.assign(size_t(m->nx) * m->ny, {});
    // (the thinnest the contour may take a planar path to: below the minimum it is kept by, so a point the band dips under more
    // than that fades out rather than stand up into the band's lowest beads)
    m->band_min = np_smooth_base_min(object) >= 0. ? [] { const char *e = std::getenv("NPTOP_SMOOTH_CLAMP"); return e ? std::atof(e) : 0.02; }() : -1.;
    m->band.assign(size_t(m->nx) * m->ny, {});
    if (m->band_min >= 0.) m->reach.assign(size_t(m->nx) * m->ny, {});
    m->layer_h = object.config().layer_height.value;
    for (const Layer *l : object.layers()) m->layer_z.push_back(l->print_z);
    m->fan = c.fan;
    for (const S &s : samples) {
        const int ci = int(std::floor((s.x - m->x0) / m->cell)), cj = int(std::floor((s.y - m->y0) / m->cell));
        const int R  = int(std::ceil(s.r / m->cell));
        for (int dj = -R; dj <= R; ++ dj)
            for (int di = -R; di <= R; ++ di) {
                const int i = ci + di, j = cj + dj;
                if (i < 0 || j < 0 || i >= m->nx || j >= m->ny) continue;
                if (std::hypot(m->x0 + (i + 0.5) * m->cell - s.x, m->y0 + (j + 0.5) * m->cell - s.y) > s.r) continue;
                auto &e  = m->v[size_t(j) * m->nx + i];
                auto  it = std::find_if(e.begin(), e.end(), [&s](const std::pair<int, float> &q) { return q.first == s.l; });
                if (it == e.end()) e.emplace_back(s.l, float(s.z));
                else it->second = std::max(it->second, float(s.z));
            }
        if (! m->reach.empty()) {
            const int Rr = int(std::ceil(NpZaaMap::kReachFace / m->cell));
            for (int dj = -Rr; dj <= Rr; ++ dj)
                for (int di = -Rr; di <= Rr; ++ di) {
                    const int i = ci + di, j = cj + dj;
                    if (i < 0 || j < 0 || i >= m->nx || j >= m->ny) continue;
                    if (std::hypot(m->x0 + (i + 0.5) * m->cell - s.x, m->y0 + (j + 0.5) * m->cell - s.y) > NpZaaMap::kReachFace) continue;
                    auto &e  = m->reach[size_t(j) * m->nx + i];
                    auto  it = std::find_if(e.begin(), e.end(), [&s](const std::pair<int, float> &q) { return q.first == s.l; });
                    if (it == e.end()) e.emplace_back(s.l, float(s.z));
                    else it->second = std::min(it->second, float(s.z));
                }
        }
        // The band table: only under the bead itself.
        const double rb = s.r - nozzle;
        const int    Rb = int(std::ceil(rb / m->cell));
        for (int dj = -Rb; dj <= Rb; ++ dj)
            for (int di = -Rb; di <= Rb; ++ di) {
                const int i = ci + di, j = cj + dj;
                if (i < 0 || j < 0 || i >= m->nx || j >= m->ny) continue;
                if (std::hypot(m->x0 + (i + 0.5) * m->cell - s.x, m->y0 + (j + 0.5) * m->cell - s.y) > rb) continue;
                auto &e  = m->band[size_t(j) * m->nx + i];
                auto  it = std::find_if(e.begin(), e.end(), [&s](const std::pair<int, float> &q) { return q.first == s.l; });
                if (it == e.end()) e.emplace_back(s.l, float(s.z));
                else it->second = std::min(it->second, float(s.z));
            }
    }
    return m;
}
std::mutex                                                          g_np_cache_mutex;
std::unordered_map<const PrintObject *, std::shared_ptr<NpCached>> g_np_cache;

} // namespace

// The planar top shell's layer count (see nonplanar_layer_count).
static int planar_top_layer_count(const PrintRegionConfig &region, double layer_height)
{
    // PrintObject::discover_vertical_shells() keeps a layer solid while a
    // top surface is less than top_shell_layers layers OR less than top_shell_thickness above it, so the
    // count is the larger of the two (0.7 mm at 0.2 mm layers = 4 layers, not 3).
    int n = region.top_shell_layers.value;
    if (n > 0 && region.top_shell_thickness.value > 0. && layer_height > EPSILON)
        n = std::max(n, int(std::ceil(region.top_shell_thickness.value / layer_height - 1e-6)));
    return n;
}

int nonplanar_layer_count(const PrintRegionConfig &region, double layer_height)
{
    if (region.nonplanar_layer_count.value > 0)
        return region.nonplanar_layer_count.value;
    // As many as the planar top shell: PrintObject::discover_vertical_shells() keeps a layer solid while a
    // top surface is less than top_shell_layers layers OR less than top_shell_thickness above it, so the
    // count is the larger of the two (0.7 mm at 0.2 mm layers = 4 layers, not 3).
    int n = region.top_shell_layers.value;
    if (n > 0 && region.top_shell_thickness.value > 0. && layer_height > EPSILON)
        n = std::max(n, int(std::ceil(region.top_shell_thickness.value / layer_height - 1e-6)));
    return std::max(1, n);
}

// Internal solid planar layers directly under a shell: the planar top shell's layer count minus the curved layer count,
// never negative, so solid + curved layers make a normal top shell (0 with the automatic curved layer count). Taken from
// the first region that asks for nonplanar layers, like the shell itself.
static int solid_layers_under_shell(const PrintObject &object)
{
    const double h = object.config().layer_height.value;
    for (size_t r = 0; r < object.num_printing_regions(); ++ r) {
        const PrintRegionConfig &rc = object.printing_region(r).config();
        if (rc.nonplanar_layers.value)
            return h > EPSILON ? std::max(0, planar_top_layer_count(rc, h) - nonplanar_layer_count(rc, h)) : 0;
    }
    return 0;
}

bool nonplanar_top_requested(const PrintObject &object)
{
    for (size_t r = 0; r < object.num_printing_regions(); ++ r)
        if (object.printing_region(r).config().nonplanar_layers.value)
            return true;
    return false;
}

double nonplanar_effective_max_angle(const PrintRegionConfig &region, const ConfigBase &printer)
{
    double a = region.nonplanar_max_angle.value;
    const auto *en = printer.option<ConfigOptionBool>("enable_nonplanar");
    if (en != nullptr && en->value) {
        const HotendEnvelope env = HotendEnvelope::from_config(printer);
        if (env.enabled())
            for (double side : env.angle)
                a = std::min(a, side);
    }
    return std::clamp(a, 0., 89.);
}

// UNLAYERED_MOD -- how far the slice frame is tilted from the world (degrees): a tilted cut-plane chunk or layer rotation.
// object_to_slice() is that frame's rotation times the object's own placement (object.trafo()), divided out here so a
// part merely rotated on the plate counts as 0. On a 3-axis or virtual 5-axis machine the nozzle stays upright in the
// world, i.e. this far off the frame's Z, so the nonplanar angle limits shrink by it (np_build).
static double np_frame_tilt_deg(const PrintObject &object)
{
    // A real rotary machine (AB / BC / AC, not virtual) turns the part or the head so the nozzle follows the chunk's build
    // direction: the clearance cone rotates with the frame, so there is no tilt to allow for (2026-11-02).
    const PrintConfig &pc = object.print()->config();
    if (! pc.virtual_5axis.value && pc.axis_selection.value != AxisSelection::Virtual)
        return 0.;
    const Eigen::Matrix3d frame = object.object_to_slice().linear() * object.trafo().linear().inverse();
    const double          cz    = std::clamp((frame * Vec3d::UnitZ()).normalized().z(), -1., 1.);
    return std::acos(cz) * 180. / M_PI;
}

// Analysis, eligibility, shells and the slice-level clip of one object (see nonplanar_top_clip_slices).
// `its` is the same mesh as `mesh` (slice frame), for slicing it at the shell's floor.
static NonplanarTopStats np_build(PrintObject &object, const sla::IndexedMesh &mesh, const indexed_triangle_set &its,
                                  const std::vector<Layer::ContourZCeiling> &ceilings, NpCached &out, std::string &skip)
{
    NonplanarTopStats stats;
    const auto t_begin = std::chrono::steady_clock::now();
    const LayerPtrs &layers = object.layers();
    if (layers.size() < 2 || ! nonplanar_top_requested(object) || object.print()->config().spiral_mode.value)
        return stats;

    // ---- parameters (object level: the first region that asks for it)
    Params P;
    for (size_t r = 0; r < object.num_printing_regions(); ++ r)
        if (object.printing_region(r).config().nonplanar_layers.value) {
            P.region = &object.printing_region(r).config();
            break;
        }
    const PrintRegionConfig &rc = *P.region;
    const PrintConfig       &pc = object.print()->config();
    P.h = object.config().layer_height.value;
    if (P.h <= EPSILON)
        return stats;
    P.n          = nonplanar_layer_count(rc, P.h);
    P.T          = P.n * P.h;
    // In a tilted frame the upright nozzle is `tilt` off the frame's Z: slopes are measured against it (P.up) and the
    // per-direction limits lean with it (Params::tan_dir).
    {
        // np_frame_tilt_deg() is 0 on a real rotary machine: there the cone follows the frame and nothing is skewed.
        if (np_frame_tilt_deg(object) > 1e-6) {
            const Eigen::Matrix3d frame = object.object_to_slice().linear() * object.trafo().linear().inverse();
            P.up   = (frame * Vec3d::UnitZ()).normalized();
            P.tilt = std::acos(std::clamp(P.up.z(), -1., 1.)) * 180. / M_PI;
            const Vec2d xy(P.up.x(), P.up.y());
            P.lean = xy.norm() > 1e-12 ? Vec2d(xy / xy.norm()) : Vec2d::Zero();
        }
    }
    P.max_angle  = nonplanar_effective_max_angle(rc, pc);
    P.max_height = rc.nonplanar_max_height.value;
    P.flex_angle = std::clamp(object.config().nonplanar_flex_angle.value, 0., 45.);
    P.smooth_bounds = object.config().nonplanar_smooth_boundaries.value;
    P.hold_back  = rc.nonplanar_hold_back.value;
    // A nozzle's flat tip is about 2.5 orifice diameters across. (nonplanar_nozzle_tip_diameter and
    // nonplanar_top_surface_tip_lift are kept as options so presets that carry them still load; they do nothing.)
    if (! pc.nozzle_diameter.values.empty())
        P.tip_r = 1.25 * pc.nozzle_diameter.values.front();
    if (! pc.max_layer_height.values.empty() && pc.max_layer_height.values.front() > EPSILON)
        P.flow_max = std::max(1., std::min(kMaxFlow, pc.max_layer_height.values.front() / P.h));
    if (! pc.min_layer_height.values.empty() && pc.min_layer_height.values.front() > EPSILON)
        P.flow_min = std::min(1., std::max(kMinFlow, pc.min_layer_height.values.front() / P.h));
    {
        const HotendEnvelope env = HotendEnvelope::from_config(pc);
        double a = 45.;
        if (pc.enable_nonplanar.value && env.enabled()) {
            a = *std::min_element(env.angle.begin(), env.angle.end());
            P.env_reach = env.height;
        }
        P.env_deg = std::clamp(a, 1., 89.);
        P.env_tan = std::tan(P.env_deg * M_PI / 180.);
    }
    if (P.max_angle - P.tilt < kFlatSlopeDeg || P.max_height < P.T + P.h)
        return stats;

    const double zmin = object.slicing_parameters().object_print_z_min;
    std::vector<double> print_zs;
    for (const Layer *l : layers) print_zs.push_back(l->print_z);

    // ---- height field: every top surface of every column. The topmost one is cast exactly as in 0.1.8 (cut-plane
    // ceilings included); the ones under it (a deck under a roof, a slope under a shelf) come from all the hits of
    // the same down-ray. Each node knows the bottom of its material span, so the clearance analysis knows what is
    // printed when, and the clip only cuts a top's own material.
    BoundingBox obb;
    for (const Layer *l : layers)
        for (const ExPolygon &ex : l->lslices) obb.merge(get_extents(ex.contour));
    if (! obb.defined)
        return stats;
    const double area = unscale<double>(obb.size().x()) * unscale<double>(obb.size().y());
    Grid G;
    G.g  = std::max(std::getenv("NPTOP_GRID") ? std::atof(std::getenv("NPTOP_GRID")) : 0.25, std::sqrt(area / 4e6));
    G.x0 = unscale<double>(obb.min.x()) + 0.5 * G.g;
    G.y0 = unscale<double>(obb.min.y()) + 0.5 * G.g;
    G.nx = std::max(1, int(std::ceil(unscale<double>(obb.size().x()) / G.g)));
    G.ny = std::max(1, int(std::ceil(unscale<double>(obb.size().y()) / G.g)));

    double mesh_top = -std::numeric_limits<double>::max();
    for (const Vec3f &v : mesh.vertices()) mesh_top = std::max(mesh_top, double(v.z()));
    const Surface3 surf{ mesh, ceilings, mesh_top + 1., mesh.ground_level(), zmin };
    constexpr int kMaxLevels = 4;

    {
        std::vector<std::vector<Cell>> colnodes(size_t(G.ncols()));
        tbb::parallel_for(tbb::blocked_range<int>(0, G.ny), [&](const tbb::blocked_range<int> &range) {
            for (int j = range.begin(); j < range.end(); ++ j)
                for (int i = 0; i < G.nx; ++ i) {
                    std::vector<Cell> &nodes = colnodes[size_t(j) * G.nx + i];
                    const Surface3::Hit h = surf.down(G.cx(i), G.cy(j));
                    if (! h.hit)
                        continue;
                    Cell c;
                    c.col   = j * G.nx + i;
                    c.hit   = true;
                    c.s     = float(surf.to_print(h.z));
                    c.slope = float(slope_deg(h.n, P.up));
                    c.why   = h.cut ? 2 : 3;
                    // The column's material spans, top down, from all hits of the down-ray with a winding count, so
                    // overlapping parts (several volumes of one object) count as their union: a top is where the count
                    // goes 0 -> 1 going down, a bottom where it goes back to 0.
                    struct Span { double top, bot, nz; Vec3d n; };
                    std::vector<Span> spans;
                    {
                        const std::vector<sla::IndexedMesh::hit_result> hits =
                            mesh.query_ray_hits(Vec3d(G.cx(i) + 1.3e-4, G.cy(j) + 0.7e-4, surf.top), -Vec3d::UnitZ());
                        int    depth = 0;
                        double last_t = -1.;
                        int    last_sign = 0;
                        for (const auto &hh : hits) {
                            if (! hh.is_hit()) continue;
                            const double nz   = hh.normal().z() / std::max(1e-12, hh.normal().norm());
                            const int    sign = nz > 1e-6 ? 1 : nz < -1e-6 ? -1 : 0;
                            if (sign == 0) continue;
                            if (sign == last_sign && std::abs(hh.distance() - last_t) < 1e-5) continue; // a shared edge, hit twice
                            last_t = hh.distance(); last_sign = sign;
                            const double z = surf.top - hh.distance();
                            if (sign > 0) {
                                if (depth == 0) spans.push_back({ z, surf.ground, nz, hh.normal().cast<double>() });
                                ++ depth;
                            } else if (depth > 0 && -- depth == 0)
                                spans.back().bot = z;
                        }
                    }
                    // Material under the topmost top: its span, or (no usable spans) the ray continues from just under it.
                    double thick;
                    if (! spans.empty() && std::abs(spans.front().top - h.z) < 1e-3)
                        thick = h.z - spans.front().bot;
                    else {
                        const sla::IndexedMesh::hit_result below = mesh.query_ray_hit(Vec3d(G.cx(i), G.cy(j), h.z - 1e-3), -Vec3d::UnitZ());
                        thick = below.is_hit() ? below.distance() + 1e-3 : h.z - surf.ground;
                    }
                    // Nothing under the bed is printed: a sunk object's top counts only its material above the plate
                    // (surf.ground is the plate in the slice frame), or its curved layers would reach below z 0.
                    const double floor = std::max(h.floor, surf.ground);
                    thick = std::min(thick, h.z - floor);
                    c.bot = float(surf.to_print(h.z - thick));
                    if (! h.cut && h.n.z() > 0. && c.slope <= P.max_angle) {
                        c.ok  = thick >= P.T + P.h - 1e-6;
                        c.why = c.ok ? 0 : 4;
                    }
                    nodes.push_back(c);
                    if (h.cut)
                        continue;
                    // Tops under the topmost one.
                    for (const Span &sp : spans) {
                        if (int(nodes.size()) >= kMaxLevels) break;
                        if (sp.top >= h.z - 0.05) continue;
                        if (sp.top < floor) break;
                        Cell u;
                        u.col   = c.col;
                        u.level = int(nodes.size());
                        u.hit   = true;
                        u.s     = float(surf.to_print(sp.top));
                        u.slope = float(slope_deg(sp.n, P.up));
                        u.bot   = float(surf.to_print(std::max(sp.bot, floor)));
                        u.why   = 3;
                        if (u.slope <= P.max_angle) {
                            u.ok  = sp.top - std::max(sp.bot, floor) >= P.T + P.h - 1e-6;
                            u.why = u.ok ? 0 : 4;
                        }
                        nodes.push_back(u);
                    }
                }
        });
        G.head.assign(size_t(G.ncols()), 0);
        G.cnt.assign(size_t(G.ncols()), 0);
        // (one reserve: append() reserves the exact size on every call, which is quadratic here; the coaster's
        // 130k columns took 74 s)
        size_t total = 0;
        for (const std::vector<Cell> &v : colnodes) total += v.size();
        G.cells.reserve(total);
        for (int c = 0; c < G.ncols(); ++ c) {
            G.head[c] = int(G.cells.size());
            G.cnt[c]  = int(colnodes[c].size());
            G.cells.insert(G.cells.end(), colnodes[c].begin(), colnodes[c].end());
        }
        for (Cell &c : G.cells) c.kmax = P.n;
    }
    // UNLAYERED_MOD (np_underfill): a top carried on under a feature that stands on it. Where a feature rises out of a
    // gentle top (Benchy's chimney out of its roof) the column's topmost surface is the feature's, and the top had a
    // hole around it: its curved layers wrapped the feature, which was printed flat through the top's height range, and
    // the top was two tops on either side of it. A column whose own top is not gentle, but that is surrounded by one
    // gentle surface (top cells in at least 7 of 8 directions within 3 mm, one plane to within half a layer) and is
    // solid through that plane, gets a node on the plane (virt): the top runs on under the feature as one surface, and
    // the feature's node above it (on_top) is printed after it (np_underfill below: the cut, the transition layers from
    // the curved surface up to the feature's first flat layer, the feature's layers held to after the shell). A column
    // not solid there (the chimney's bore) stays a hole in the top. Only with nonplanar_hold_back (the feature is
    // printed after the top). NPTOP_NO_UNDERFILL=1: off.
    std::vector<float> vfield(size_t(G.ncols()), std::numeric_limits<float>::quiet_NaN()); // the top's height near a virt
    std::vector<int>   virt_of(size_t(G.ncols()), -1); // column -> its virt node
    if (P.hold_back && std::getenv("NPTOP_NO_UNDERFILL") == nullptr) {
        // (7 mm: across a feature's bore to the top on its far side, a chimney up to about 12 mm across)
        const double R  = 7.0;
        const int    r  = int(std::ceil(R / G.g));
        struct Add { int col; int after; float s; float slope; };
        std::vector<Add>   adds;
        std::vector<float> fit(size_t(G.ncols()), std::numeric_limits<float>::quiet_NaN());
        size_t n_cover = 0, n_fit = 0, n_solid = 0;
        for (int b = 0; b < G.ny; ++ b)
            for (int a = 0; a < G.nx; ++ a) {
                const int ci = b * G.nx + a;
                // per material span of the column (top down): the top it may stand on lies inside it
                for (int k = 0; k < G.cnt[ci]; ++ k) {
                    const Cell  &w  = G.cells[G.head[ci] + k];
                    const double lo = double(w.bot) + P.T + P.h, hi = double(w.s) - P.h;
                    if (! w.hit || hi <= lo) continue;
                    auto in_span = [&](int q) -> int {
                        int best = -1;
                        for (int v = G.head[q]; v < G.head[q] + G.cnt[q]; ++ v) {
                            const Cell &t = G.cells[v];
                            if (t.ok && double(t.s) >= lo && double(t.s) <= hi && (best < 0 || t.s > G.cells[best].s)) best = v;
                        }
                        return best;
                    };
                    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
                    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
                    int oct = 0;
                    for (int dj = -r; dj <= r; ++ dj)
                        for (int di = -r; di <= r; ++ di) {
                            if (di == 0 && dj == 0) continue;
                            const double dx = di * G.g, dy = dj * G.g, d2 = dx * dx + dy * dy;
                            if (d2 > R * R || ! G.inside(a + di, b + dj)) continue;
                            const int v = in_span((b + dj) * G.nx + a + di);
                            if (v < 0) continue;
                            const double   wt = 1. / d2;
                            const Eigen::Vector3d x(1., dx, dy);
                            M += wt * x * x.transpose();
                            rhs += wt * double(G.cells[v].s) * x;
                            const double ang = std::atan2(dy, dx) + M_PI;
                            oct |= 1 << (int(ang / (M_PI / 4.)) & 7);
                        }
                    int cover = 0;
                    for (int o = 0; o < 8; ++ o) cover += (oct >> o) & 1;
                    if (cover < 7) continue;
                    ++ n_cover;
                    const Eigen::Vector3d c = M.ldlt().solve(rhs);
                    if (! c.allFinite()) continue;
                    double res = 0.;
                    for (int dj = -r; dj <= r; ++ dj)
                        for (int di = -r; di <= r; ++ di) {
                            const double dx = di * G.g, dy = dj * G.g;
                            if ((di == 0 && dj == 0) || dx * dx + dy * dy > R * R || ! G.inside(a + di, b + dj)) continue;
                            const int v = in_span((b + dj) * G.nx + a + di);
                            if (v < 0) continue;
                            res = std::max(res, std::abs(double(G.cells[v].s) - (c[0] + c[1] * dx + c[2] * dy)));
                        }
                    const double slope = std::atan(std::hypot(c[1], c[2])) * 180. / M_PI;
                    if (std::getenv("NPTOP_DEBUG_UF") != nullptr && std::abs(G.cy(b)) < 0.13 && G.cx(a) > -9 && G.cx(a) < -1)
                        std::fprintf(stderr, "np uf col %.2f,%.2f node %d: cover %d fit %.3f res %.3f slope %.1f\n", G.cx(a), G.cy(b), k, cover, c[0], res, slope);
                    if (res > 0.5 * P.h || slope > P.max_angle || c[0] < lo || c[0] > hi) continue;
                    // (a column that has that surface already is the top itself)
                    bool has = false;
                    for (int v = G.head[ci]; v < G.head[ci] + G.cnt[ci]; ++ v) has |= std::abs(double(G.cells[v].s) - c[0]) < P.h;
                    if (has) continue;
                    ++ n_fit;
                    fit[size_t(ci)] = float(c[0]);
                    adds.push_back({ ci, k, float(c[0]), float(slope) });
                    ++ n_solid;
                    break;
                }
            }
        // Small features only (a chimney, a post, a pin): a region of carried-on columns over 40 mm2 or 10 mm across
        // (a cabin's walls on a deck) stays as it was.
        {
            std::vector<int> add_of(size_t(G.ncols()), -1), comp(adds.size(), -1);
            for (size_t k = 0; k < adds.size(); ++ k) add_of[size_t(adds[k].col)] = int(k);
            std::vector<char> drop(adds.size(), 0);
            for (size_t k0 = 0; k0 < adds.size(); ++ k0) {
                if (comp[k0] >= 0) continue;
                std::vector<size_t> members{ k0 }, stack{ k0 };
                comp[k0] = int(k0);
                int a0 = G.nx, a1 = -1, b0 = G.ny, b1 = -1;
                while (! stack.empty()) {
                    const size_t k = stack.back(); stack.pop_back();
                    const int a = adds[k].col % G.nx, b = adds[k].col / G.nx;
                    a0 = std::min(a0, a); a1 = std::max(a1, a); b0 = std::min(b0, b); b1 = std::max(b1, b);
                    const int nb[8][2] = { {1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1} };
                    for (const auto &d : nb) {
                        if (! G.inside(a + d[0], b + d[1])) continue;
                        const int q = add_of[size_t((b + d[1]) * G.nx + a + d[0])];
                        if (q < 0 || comp[size_t(q)] >= 0) continue;
                        comp[size_t(q)] = int(k0);
                        members.push_back(size_t(q));
                        stack.push_back(size_t(q));
                    }
                }
                const double area = double(members.size()) * G.g * G.g;
                const double span = std::max(a1 - a0 + 1, b1 - b0 + 1) * G.g;
                if (area > 40. || span > 10. || area < 2.)
                    for (size_t k : members) drop[k] = 1;
                if (std::getenv("NPTOP_DEBUG") != nullptr && area >= 2.)
                    std::fprintf(stderr, "np underfill region (%.1f,%.1f)-(%.1f,%.1f) %.1f mm2 s %.3f: %s\n", G.cx(a0), G.cy(b0), G.cx(a1), G.cy(b1), area,
                                 adds[k0].s, drop[k0] ? "too big" : "kept");
            }
            std::vector<Add> kept;
            for (size_t k = 0; k < adds.size(); ++ k)
                if (! drop[k]) kept.push_back(adds[k]); else fit[size_t(adds[k].col)] = std::numeric_limits<float>::quiet_NaN();
            n_solid = kept.size();
            adds    = std::move(kept);
        }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np underfill: %zu spans surrounded, %zu on one plane, %zu kept (small features)\n", n_cover, n_fit, n_solid);
        if (! adds.empty()) {
            std::vector<int> add_of(size_t(G.ncols()), -1);
            for (size_t k = 0; k < adds.size(); ++ k) add_of[size_t(adds[k].col)] = int(k);
            std::vector<Cell> cells;
            cells.reserve(G.cells.size() + adds.size());
            std::vector<int> head(size_t(G.ncols())), cnt(size_t(G.ncols()));
            for (int ci = 0; ci < G.ncols(); ++ ci) {
                head[size_t(ci)] = int(cells.size());
                const int ak = add_of[size_t(ci)];
                for (int k = 0; k < G.cnt[ci]; ++ k) {
                    cells.push_back(G.cells[G.head[ci] + k]);
                    if (ak >= 0 && adds[size_t(ak)].after == k) {
                        cells.back().on_top = true;
                        Cell v  = cells.back();
                        v.on_top = false;
                        v.virt   = true;
                        v.hit    = true;
                        v.s      = adds[size_t(ak)].s;
                        v.slope  = adds[size_t(ak)].slope;
                        v.ok     = true;
                        v.why    = 0;
                        v.patch  = -1;
                        v.kmin   = 0;
                        v.kclip  = 0;
                        virt_of[size_t(ci)] = int(cells.size());
                        cells.push_back(v);
                    }
                }
                cnt[size_t(ci)] = int(cells.size()) - head[size_t(ci)];
                for (int k = 0; k < cnt[size_t(ci)]; ++ k) cells[size_t(head[size_t(ci)] + k)].level = k;
            }
            G.cells = std::move(cells);
            G.head  = std::move(head);
            G.cnt   = std::move(cnt);
            // the height field for sampling the carried-on surface: the fit, and the top's own cells next to it
            for (const Add &ad : adds) {
                const int a = ad.col % G.nx, b = ad.col / G.nx;
                for (int dj = -2; dj <= 2; ++ dj)
                    for (int di = -2; di <= 2; ++ di) {
                        if (! G.inside(a + di, b + dj)) continue;
                        const size_t q = size_t((b + dj) * G.nx + a + di);
                        if (! std::isnan(fit[q])) vfield[q] = fit[q];
                        else {
                            // (UNLAYERED_MOD: the column's surface at the plane's height, not its highest one: along the feature's wall
                            // that is somewhere up the feature, and the first rounds of Benchy's chimney stood 0.5 mm over the roof)
                            const double tol = G.g * std::hypot(double(di), double(dj)) * std::tan(P.max_angle * M_PI / 180.) + 0.1;
                            double best = tol;
                            for (int v = G.head[q]; v < G.head[q] + G.cnt[q]; ++ v) {
                                const Cell &t = G.cells[size_t(v)];
                                if (t.ok && ! t.virt && std::abs(double(t.s) - double(ad.s)) < best) { best = std::abs(double(t.s) - double(ad.s)); vfield[q] = t.s; }
                            }
                        }
                    }
            }
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np underfill: %zu columns carry a top on under a feature\n", adds.size());
        }
    }
    // The carried-on surface at a point (bilinear over the columns that have it), NaN off it.
    auto vsample = [&G, &vfield](double x, double y) -> double {
        const double fx = (x - G.x0) / G.g, fy = (y - G.y0) / G.g;
        const int    a  = int(std::floor(fx)), b = int(std::floor(fy));
        double sw = 0., sv = 0.;
        for (int dj = 0; dj <= 1; ++ dj)
            for (int di = 0; di <= 1; ++ di) {
                if (! G.inside(a + di, b + dj)) continue;
                const float v = vfield[size_t((b + dj) * G.nx + a + di)];
                if (std::isnan(v)) continue;
                const double w = (di ? fx - a : 1. - (fx - a)) * (dj ? fy - b : 1. - (fy - b)) + 1e-9;
                sw += w; sv += w * v;
            }
        return sw > 0. ? sv / sw : std::numeric_limits<double>::quiet_NaN();
    };
    const size_t NN = G.cells.size();
    const auto   t_grid = std::chrono::steady_clock::now();
    // Hold-back islands (see the passes around the patch loop): per column, the highest printed point of material that is not a
    // top's while the top that holds it (and earlier ones) prints: (that top's host_ref, the point) per held island.
    // UNLAYERED_MOD: one entry per island. With a single height and host per column, a wall held twice (Benchy's cabin, at
    // 14.5 for the side decks and at 16.5 for the bow deck) counted as held at the lower one until the later top: the bow
    // deck was found clear right beside a cabin wall that stood 1.25 mm over it by then.
    std::vector<std::vector<std::pair<float, float>>> colcaps((size_t(G.ncols())));
    // The pass right after the first one takes a column as held at its lowest point until its last top prints: the first pass
    // holds nothing, so a feature on a top (Benchy's chimney) splits it, and the islands found for the parts would keep it
    // split for good. The later passes, the last one included, are exact.
    bool caps_merged = false;
    auto cap_at = [&colcaps, &caps_merged](size_t ci, double H) {
        double cap = 1e30, last = -1e30;
        for (const auto &[ref, below] : colcaps[ci]) {
            last = std::max(last, double(ref));
            if (caps_merged || H <= double(ref) + 1e-6) cap = std::min(cap, double(below));
        }
        return H <= last + 1e-6 ? cap : 1e30;
    };
    // The node of column (i, j) on the same surface as height s (within tol), or -1.
    auto node_near = [&G](int i, int j, double s, double tol) {
        int best = -1;
        double bd = tol;
        for (int u = G.first(i, j); u < G.last(i, j); ++ u)
            if (std::abs(G.cells[u].s - s) <= bd) { bd = std::abs(G.cells[u].s - s); best = u; }
        return best;
    };

    // A column on the very outline can hit the side wall where it meets the top, and so reads as
    // vertical. It is not a steep spot: if a neighbour inside is eligible, so is it. (Left out, it
    // stays planar, its stair overshoot fails the clearance of the curved cell downhill of it, and the
    // exclusion cascades down the slope along the edge: tt_5 lost four 15 mm triangles that way.)
    // "Outline": the neighbour column has no surface within 1 mm (off the part, or a top far above or below).
    {
        std::vector<char> edge_ok(NN, 0);
        for (size_t u = 0; u < NN; ++ u) {
            const Cell &c = G.cells[u];
            if (! c.hit || c.ok || c.why != 3)
                continue;
            const int i = G.ci(c), j = G.cj(c);
            bool outline = false, inner_ok = false;
            const int nb[4][2] = { {i + 1, j}, {i - 1, j}, {i, j + 1}, {i, j - 1} };
            for (const auto &q : nb) {
                if (! G.inside(q[0], q[1])) { outline = true; continue; }
                const int v = node_near(q[0], q[1], c.s, 1.0);
                if (v < 0) outline = true;
                else if (G.cells[v].ok) inner_ok = true;
            }
            edge_ok[u] = outline && inner_ok;
        }
        for (size_t u = 0; u < NN; ++ u)
            if (edge_ok[u]) { G.cells[u].ok = true; G.cells[u].why = 0; }
    }

    // UNLAYERED_MOD: one steep facet in a gentle surface (a mesh triangle a fraction of a degree over the limit, hit by a
    // single column: Benchy's bow deck, 16.7 deg, has some of 17.0-17.8) is not a steep spot: over the cell's own neighbours
    // the surface rises no more than a gentle one does. Left out it was a hole in the top, and with the cliff test below it
    // broke the deck beside the cabin into crumbs of tops, each with a cut of its own. NPTOP_NO_FACET=1: off.
    const std::vector<Cell> cells_strict = G.cells;
    if (std::getenv("NPTOP_NO_FACET") == nullptr) {
        const double lim = G.g * std::tan(P.max_angle * M_PI / 180.) + 0.015;
        for (int pass_i = 0; pass_i < 2; ++ pass_i) {
            std::vector<size_t> fill;
            for (size_t u = 0; u < NN; ++ u) {
                const Cell &c = G.cells[u];
                if (! c.hit || c.ok || c.why != 3 || double(c.slope) > P.max_angle + 1. || double(c.s) - double(c.bot) < P.T + P.h - 1e-6) continue;
                const int i = G.ci(c), j = G.cj(c);
                const int nb[4][2] = { {i + 1, j}, {i - 1, j}, {i, j + 1}, {i, j - 1} };
                int  n_ok = 0;
                bool gentle = true;
                for (const auto &q : nb) {
                    const int v = G.inside(q[0], q[1]) ? node_near(q[0], q[1], c.s, lim) : -1;
                    if (v < 0) gentle = false; else n_ok += G.cells[v].ok;
                }
                if (gentle && n_ok >= 3) fill.push_back(u);
            }
            for (size_t u : fill) { G.cells[u].ok = true; G.cells[u].why = 0; }
            if (std::getenv("NPTOP_DEBUG") != nullptr) std::fprintf(stderr, "np facet: %zu cells filled\n", fill.size());
            if (fill.empty()) break;
        }
    }

    // ---- patches (iterated: removing cells can change a patch's host and its neighbours)
    // A cliff between two gentle cells (the side of a ramp standing on a gentle base, a tower wall one cell wide)
    // must not lie inside a top: a curved line across it would drop through material printed beside it (angle
    // test: 0.33 mm). Both sides of it stay planar, so the curved tops end there. (A neighbour column with another
    // gentle node on the same surface continues the top: that is not a cliff.)
    const double dz_cliff = G.g * std::tan(P.max_angle * M_PI / 180.) + 0.015;
    auto drop_cliff_feet = [&](bool any_above) {
        std::vector<char> cliff(NN, 0);
        for (size_t u = 0; u < NN; ++ u) {
            const Cell &c = G.cells[u];
            if (! c.ok) continue;
            const int i = G.ci(c), j = G.cj(c);
            const int nb[4][2] = { {i + 1, j}, {i - 1, j}, {i, j + 1}, {i, j - 1} };
            for (const auto &q : nb) {
                if (! G.inside(q[0], q[1])) continue;
                bool cont = false, big = false;
                for (int v = G.first(q[0], q[1]); v < G.last(q[0], q[1]); ++ v) {
                    if (! G.cells[v].ok) continue;
                    // Only the foot of a cliff: the cell on top of it is at its own top's outline (a rim over a deck),
                    // and dropping it took the clearance of the whole narrow top with it (0.1.9).
                    // the rise toward q, or toward this cell when q is lower (P.tan_dir: tilted frames)
                    const double dz  = double(G.cells[v].s) - double(c.s);
                    const double sgn = dz >= 0. ? 1. : -1.;
                    const double lim = P.tilt > 0. ? G.g * P.tan_dir(P.max_angle, sgn * (q[0] - i), sgn * (q[1] - j)) + 0.015 : dz_cliff;
                    if (std::abs(dz) <= lim) cont = true;
                    // UNLAYERED_MOD: only material that stands there (its span reaches down to this surface) is a cliff. A
                    // roof hanging over the deck is none: under it every cell beside one that is not ok counted as a
                    // foot and fell out as well. any_above: those too.
                    else if (G.cells[v].s > c.s && (any_above || double(G.cells[v].bot) <= double(c.s) + P.h)) big = true;
                }
                // UNLAYERED_MOD: a cell with nothing on its far side (the object's outline: no surface within 1 mm of it
                // there) whose rise toward q is only its own steep slope carried on is no foot: the top falls away over a
                // rounded rim into the side wall. Taken out, the rim's outermost cells (Benchy's roof edge, sampled at
                // 43-70 deg) printed flat to their top and held the deeper curved layers 0.5-1 mm back from the edge all
                // along it. A gentle cell under a step (a deck's edge under a wall) is still a foot, and so is a narrow wall's
                // rounded edge (Benchy's bow rim: the surface inward drops away again within 1 mm, the rim wall is printed
                // planar as one piece).
                if (big && ! cont && std::getenv("NPTOP_RIM_CLIFF") == nullptr) {
                    const int oa = i - (q[0] - i), ob = j - (q[1] - j);
                    bool far_side = false;
                    if (G.inside(oa, ob))
                        for (int v = G.first(oa, ob); v < G.last(oa, ob); ++ v) far_side |= std::abs(G.cells[v].s - c.s) < 1.0f;
                    if (! far_side && double(c.slope) > P.max_angle) {
                        // the rise to q's nearest surface over the cell, against the cell's own slope (25 % margin)
                        double rise = 1e30;
                        for (int v = G.first(q[0], q[1]); v < G.last(q[0], q[1]); ++ v)
                            if (G.cells[v].ok && G.cells[v].s > c.s) rise = std::min(rise, double(G.cells[v].s - c.s));
                        bool slab = rise <= 1.25 * G.g * std::tan(std::min(double(c.slope), 80.) * M_PI / 180.) + 0.015;
                        // the surface carries on inward, no lower than this cell, for 1 mm
                        const int di = q[0] - i, dj = q[1] - j;
                        float prev = c.s;
                        for (int st = 1; slab && st <= int(std::ceil(1.0 / G.g)); ++ st) {
                            const int a2 = i + st * di, b2 = j + st * dj;
                            if (! G.inside(a2, b2)) { slab = false; break; }
                            float best = -1e30f;
                            for (int v = G.first(a2, b2); v < G.last(a2, b2); ++ v)
                                if (std::abs(G.cells[v].s - prev) < 1.f && G.cells[v].s > best) best = G.cells[v].s;
                            if (best < c.s - 0.05f) slab = false;
                            prev = best;
                        }
                        if (slab) big = false;
                    }
                }
                if (big && ! cont) cliff[u] = 1;
            }
        }
        for (size_t u = 0; u < NN; ++ u)
            if (cliff[u]) { G.cells[u].ok = false; G.cells[u].why = 8; }
    };
    {
        // UNLAYERED_MOD: what the facet fill and the overhead test bring back mends tops; it makes no small new ones (a
        // window sill under the roof): a connected surface under 8 mm2 keeps the strict tests. NPTOP_CLIFF_ANY=1: all do.
        std::vector<Cell> mended = G.cells;
        G.cells = cells_strict;
        drop_cliff_feet(true);
        if (std::getenv("NPTOP_CLIFF_ANY") == nullptr) {
            std::swap(G.cells, mended); // mended: now the strict result
            drop_cliff_feet(false);
            std::vector<char> seen(NN, 0);
            for (size_t u0 = 0; u0 < NN; ++ u0) {
                if (! G.cells[u0].ok || seen[u0]) continue;
                std::vector<int> comp{ int(u0) };
                seen[u0] = 1;
                for (size_t n = 0; n < comp.size(); ++ n) {
                    const Cell c = G.cells[comp[n]];
                    const int  a = G.ci(c), b = G.cj(c);
                    const int  nb[4][2] = { {a + 1, b}, {a - 1, b}, {a, b + 1}, {a, b - 1} };
                    for (const auto &q : nb)
                        if (G.inside(q[0], q[1]))
                            for (int v = G.first(q[0], q[1]); v < G.last(q[0], q[1]); ++ v)
                                if (G.cells[v].ok && ! seen[v] && std::abs(G.cells[v].s - c.s) <= dz_cliff) { seen[v] = 1; comp.push_back(v); }
                }
                if (double(comp.size()) * G.g * G.g < 8.)
                    for (int u : comp) G.cells[u] = mended[u];
            }
        }
    }

    std::vector<Patch> patches;
    size_t      dropped_cells = 0;   // the largest top left planar, and why (for the message)
    const char *dropped_why   = nullptr;
    int         next_band     = 1;
    // A band's deepest point stays within max height of the band's host: host_ref <= smax + h.
    const double band_h = P.max_height - P.T - P.h;
    // Head clearance, per curved layer. When curved layer k prints over cell p the nozzle tip is
    // at S_p - (n-1-k) h, and everything printed before must stay under the head: the tip face
    // (radius tip_r) and, beyond it, the envelope rising at env_tan. Already printed are planar
    // columns (to S, capped by the host layer), the planar part of shell columns
    // (up to S - (n - kmin) h + h/2) and their curved layers below k, and the whole shell of every top printed
    // earlier (a lower band). Only spans whose bottom is under the host count (a roof over a deck is not printed
    // when the deck's shell is). kmin only grows, so this settles; a cell where even the top curved layer collides
    // leaves the patch.
    //
    // "Everything printed stays under the head" is max_q [top(q) - env_tan * max(0, |pq| - tip_r)] <= tip(p)
    // + allow: a grey-scale dilation of the printed-height field by a flat disk (the tip face) and then a
    // cone. Both are O(N): a small max filter and a two-pass chamfer cone. The (1, sqrt 2, sqrt 5) chamfer
    // distance overestimates Euclidean distance by at most 2.75 %, so the cone slope is divided by
    // that to stay conservative. (UNLAYERED_MOD: was the 3x3 (1, sqrt 2) one, 8.24 %, whose octagonal level sets
    // showed as octagonal ramps around round obstacles.) Up to h/2 (+0.05) of contact is accepted: the first curved layer over
    // a column sits as little as h/2 above its planar top by design, and a stair corner stands up to
    // h/2 above S. Without it a ramp could never step by one layer inside the tip face.
    //
    // Shingled seams between height bands: cov_of[u] is the later top that prints node u's curved layers from its kmax
    // up (u keeps its own top's layers below kmax). For that later top the node is one of its own, starting on the
    // earlier top's layer kmax - 1; for everything else the earlier top stands at S - (n - kmax) h until the later one
    // prints. A handed-over layer that collides goes back to the earlier top (kmax rises), so this settles too.
    std::vector<int> cov_of(NN, -1);
    int probe_node = -1;
    if (const char *pr = std::getenv("NPTOP_PROBE_NODE")) {
        // "x,y[,level]" in the slice frame (mm): the topmost node of that column, or the one at that level
        double px = 0, py = 0; int lv = 0;
        if (std::sscanf(pr, "%lf,%lf,%d", &px, &py, &lv) >= 2) {
            const int a = int(std::lround((px - G.x0) / G.g)), b = int(std::lround((py - G.y0) / G.g));
            if (G.inside(a, b) && G.first(a, b) + lv < G.last(a, b)) probe_node = G.first(a, b) + lv;
        }
    }
    double clr_ms = 0.; size_t clr_calls = 0, clr_passes = 0;
    // UNLAYERED_MOD: (set once the tops and their hosts are settled, see "edge depth") a top's own shoulder counts as cut with it.
    bool own_shoulder = false;
    // UNLAYERED_MOD: full depth (see "print times"): by_height[k][u]: curved layer k of node u prints by its height, not with
    // the rest of its layer. slots: the planar layers after which such pieces print. Empty: off.
    std::vector<std::vector<char>> by_height;
    // may_early[k][u]: a piece of layer k may be lengthened over node u: the layer under it is early a tip's reach all around.
    std::vector<std::vector<char>> may_early;
    std::vector<int>               slots;
    // The slot of a curved line at height z: the last one whose planar layers stand at most the clearance over it.
    auto slot_at = [&](double z) {
        int r = -1;
        for (int l : slots) {
            if (layers[size_t(l)]->print_z > z + 0.5 * P.h + 0.05 + 1e-6) break;
            r = l;
        }
        return r;
    };
    // UNLAYERED_MOD: (staggered tops, see "edge depth") per top and curved layer k, the layer it prints at; empty: all at the host.
    std::vector<std::vector<int>> stagger;
    auto k_layer = [&](int pid, int k) { return stagger.empty() || stagger[size_t(pid)].empty() ? patches[size_t(pid)].host : stagger[size_t(pid)][size_t(k)]; };
    // ... and the planar height then (the top's host_ref for a layer printed at its host).
    auto k_ref = [&](int pid, int k) {
        const int l = k_layer(pid, k);
        return l == patches[size_t(pid)].host ? patches[size_t(pid)].host_ref : double(layers[size_t(l)]->print_z);
    };
    // Height of a column's surface node q that is on no top, at host H under curved layer k, when it is the shoulder of a top
    // printing at H: a column beside that top's cells, at most a hair over them, too steep to be on the top itself (the rounded
    // edge of a rim or a roof). It lies inside the top's footprint and is cut to the depth of the shallowest cell beside it.
    auto shoulder_top = [&](const Cell &q, double H, int k) {
        int kq = -1;
        const int qa = G.ci(q), qb = G.cj(q);
        // (within 0.5 mm, as far as the footprint reaches past the cells to the outline)
        const int rs = std::max(1, int(std::floor(0.5 / G.g + 1e-9)));
        for (int dj = -rs; dj <= rs; ++ dj)
            for (int di = -rs; di <= rs; ++ di) {
                if ((di == 0 && dj == 0) || di * di + dj * dj > std::max(2, rs * rs) || ! G.inside(qa + di, qb + dj)) continue;
                for (int w = G.first(qa + di, qb + dj); w < G.last(qa + di, qb + dj); ++ w) {
                    const Cell &n = G.cells[w];
                    if (n.ok && n.patch >= 0 && n.kmin < P.n && cov_of[w] < 0 && patches[n.patch].host_ref == H &&
                        double(q.s) <= double(n.s) + 0.05 && double(n.s) - double(q.s) < 1.)
                        kq = std::max(kq, n.kmin);
                }
            }
        if (kq < 0) return 1e30;
        const double v = double(q.s) - (P.n - kq) * P.h + 0.5 * P.h;
        return kq <= k - 1 ? std::max(v, double(q.s) - (P.n - k) * P.h) : v;
    };
    // pass[k][node]: curved layer k clears at that node (pass_cov: printed by the top it is handed over to). Kept between
    // calls: a warm call (after the shingle) starts from the settled state and only redoes the hosts near what changed.
    std::vector<std::vector<char>> pass, pass_cov;
    const bool debug_seeds = std::getenv("NPTOP_DEBUG_SEEDS") != nullptr;
    auto clearance = [&](const std::vector<int> *warm_changed, bool look_only = false) {
        bool warm = warm_changed != nullptr;
        const auto    t_clr0   = std::chrono::steady_clock::now();
        ++ clr_calls;
        const float   kNone    = -1e30f;
        const double  allow    = 0.5 * P.h + 0.05;
        // The top curved layer may brush a planar stair corner by up to a layer: a stair stands up to
        // h/2 above S, plus the rise of the surface across one cell (0.12 mm at 25 deg). With only h/2
        // the top layer next to any planar cell fails, and the exclusion cascades downhill.
        const double  allow_top = P.h + 0.05;
        // 5x5 chamfer (steps 1, sqrt 2, sqrt 5): at most 1 / cos(13.28 deg) = 2.75 % over Euclidean (3x3: 8.24 %).
        const double  kChamfer = 1.0275;
        const double  tan_eff  = P.env_tan / kChamfer;
        const float   step1    = float(tan_eff * G.g), step2 = float(tan_eff * G.g * std::sqrt(2.)), step5 = float(tan_eff * G.g * std::sqrt(5.));
        // per neighbour (da, db) = the column the value comes from, i.e. the direction from here toward it
        auto step_to = [&](int da, int db) {
            return P.tilt > 0. ? float(P.tan_dir(P.env_deg, da, db) / kChamfer * G.g * std::hypot(double(da), double(db)))
                               : (da != 0 && db != 0 ? (std::abs(da) + std::abs(db) == 3 ? step5 : step2) : step1);
        };
        const int     flat_r   = int(std::floor(P.tip_r / G.g + 1e-9));
        const size_t  N        = size_t(G.ncols());
        const bool    any_cov  = std::any_of(cov_of.begin(), cov_of.end(), [](int v) { return v >= 0; });
        std::vector<double> hosts;
        for (const Patch &p : patches) hosts.push_back(p.host_ref);
        std::sort(hosts.begin(), hosts.end());
        hosts.erase(std::unique(hosts.begin(), hosts.end()), hosts.end());
        std::vector<float> top(N, kNone), flat(N, kNone), dil(N, kNone), rel(N, kNone), flat_rel(N, kNone);
        // Per host: the nodes it checks and the columns that can reach them. Everything printed when a host prints stands
        // at most at H, and a column farther than the tip face plus (H - lowest tip) / cone slope cannot reach the head.
        struct HostBox { int a0, a1, b0, b1; std::vector<int> nodes; };
        std::vector<HostBox> boxes(hosts.size(), HostBox{ G.nx, -1, G.ny, -1, {} });
        {
            std::vector<double> tip_lo(hosts.size(), 1e30);
            auto host_of = [&](double H) { return size_t(std::lower_bound(hosts.begin(), hosts.end(), H) - hosts.begin()); };
            for (size_t u = 0; u < NN; ++ u) {
                const Cell &c = G.cells[u];
                if (! c.ok || c.patch < 0)
                    continue;
                for (int pass_i = 0; pass_i < 2; ++ pass_i) {
                    const int pp = pass_i == 0 ? c.patch : cov_of[u];
                    if (pp < 0) continue;
                    HostBox &hb = boxes[host_of(patches[pp].host_ref)];
                    hb.nodes.push_back(int(u));
                    hb.a0 = std::min(hb.a0, G.ci(c)); hb.a1 = std::max(hb.a1, G.ci(c));
                    hb.b0 = std::min(hb.b0, G.cj(c)); hb.b1 = std::max(hb.b1, G.cj(c));
                    tip_lo[host_of(patches[pp].host_ref)] = std::min(tip_lo[host_of(patches[pp].host_ref)], double(c.s) - (P.n - 1) * P.h);
                }
            }
            for (size_t hi = 0; hi < hosts.size(); ++ hi) {
                HostBox &hb = boxes[hi];
                if (hb.nodes.empty()) continue;
                const int reach = flat_r + 2 + int(std::ceil(std::max(0., hosts[hi] - tip_lo[hi] + allow_top) / (tan_eff * G.g)));
                hb.a0 = std::max(0, hb.a0 - reach); hb.a1 = std::min(G.nx - 1, hb.a1 + reach);
                hb.b0 = std::max(0, hb.b0 - reach); hb.b1 = std::min(G.ny - 1, hb.b1 + reach);
            }
        }
        // Hosts to (re)do this sweep: all on a cold start; warm, those whose columns hold a node that changed.
        std::vector<char> dirty(hosts.size(), 1);
        if (! warm || pass.size() != size_t(P.n)) {
            warm = false;
            pass.assign(P.n, std::vector<char>(NN, 0));
        }
        if (any_cov && pass_cov.size() != size_t(P.n)) pass_cov.assign(P.n, std::vector<char>(NN, 0));
        auto mark_dirty = [&](const std::vector<int> &changed) {
            for (size_t hi = 0; hi < hosts.size(); ++ hi) {
                const HostBox &bx = boxes[hi];
                dirty[hi] = 0;
                for (int u : changed) {
                    const int a = G.ci(G.cells[u]), b = G.cj(G.cells[u]);
                    if (a >= bx.a0 && a <= bx.a1 && b >= bx.b0 && b <= bx.b1) { dirty[hi] = 1; break; }
                }
            }
        };
        if (warm)
            mark_dirty(*warm_changed);
        for (int sweep = 0; sweep < 4 * P.n + 4; ++ sweep) {
            for (size_t hi = 0; hi < hosts.size(); ++ hi) {
                const double   H  = hosts[hi];
                const HostBox &bx = boxes[hi];
                if (! dirty[hi] || bx.nodes.empty())
                    continue;
                for (int k = 0; k < P.n; ++ k) {
                    ++ clr_passes;
                    // the planar height when this host's tops print layer k (staggered tops: all tops of a host alike)
                    double Hk = H;
                    if (! stagger.empty())
                        for (size_t pid = 0; pid < patches.size(); ++ pid)
                            if (patches[pid].host_ref == H) { Hk = k_ref(int(pid), k); break; }
                    tbb::parallel_for(tbb::blocked_range<int>(bx.b0, bx.b1 + 1), [&](const tbb::blocked_range<int> &rb) {
                        for (int bb = rb.begin(); bb < rb.end(); ++ bb)
                        for (int aa = bx.a0; aa <= bx.a1; ++ aa) {
                            const size_t ci = size_t(bb) * G.nx + aa;
                            float t = kNone, rl = kNone;
                            for (int u = G.head[ci]; u < G.head[ci] + G.cnt[ci]; ++ u) {
                                const Cell &q = G.cells[u];
                                if (! q.hit || double(q.bot) >= Hk - 1e-6)
                                    continue; // nothing of this span is printed yet
                                if (q.on_top && virt_of[ci] >= 0) {
                                    // a feature on a carried-on top: printed after that top (np_underfill)
                                    const Cell &vc = G.cells[size_t(virt_of[ci])];
                                    if (vc.ok && vc.patch >= 0 && H <= patches[vc.patch].host_ref + 1e-6)
                                        continue;
                                }
                                // a held island: printed up to its pause so far
                                const double cap = cap_at(ci, H);
                                if (double(q.bot) >= cap - 1e-6)
                                    continue;
                                if (q.ok && q.patch >= 0 && q.kmin < P.n) {
                                    const double hr = patches[q.patch].host_ref;
                                    const int    cb = cov_of[u];
                                    const double hb = cb >= 0 ? patches[cb].host_ref : 0.;
                                    if (hr == H || (cb >= 0 && hb == H)) {
                                        double v;
                                        if (hr == H) {
                                            v = q.s - (P.n - q.kmin) * P.h + 0.5 * P.h;
                                            if (q.kmin <= k - 1)
                                                v = std::max(v, double(q.s) - (P.n - std::min(k, q.kmax)) * P.h);
                                        } else {
                                            // handed over: the earlier top's curved layers up to kmax - 1, then this top's
                                            v = double(q.s) - (P.n - q.kmax) * P.h;
                                            if (q.kmax <= k - 1)
                                                v = std::max(v, double(q.s) - (P.n - k) * P.h);
                                        }
                                        // Shell columns are measured against the surface plane under the tip
                                        // (rel, exact within the tip face); the cone beyond takes them lowered
                                        // by the surface's own rise across the tip face.
                                        rl = std::max(rl, float(v - q.s));
                                        t  = std::max(t, float(v - P.tip_r * std::tan(std::min(double(q.slope), P.max_angle) * M_PI / 180.)));
                                    } else if (! stagger.empty()) {
                                        // another top, staggered or not: its curved layers printed by now, or its planar part so far
                                        int jt = -1;
                                        for (int j = q.kmin; j < P.n; ++ j) {
                                            const int    pj = j < q.kmax || cb < 0 ? q.patch : cb;
                                            if (j >= q.kmax && cb < 0) break;
                                            const double hj = k_ref(pj, j);
                                            if (hj < Hk - 1e-6 || (std::abs(hj - Hk) <= 1e-6 && patches[size_t(pj)].host_ref < H)) jt = j;
                                        }
                                        t = std::max(t, float(jt >= 0 ? double(q.s) - (P.n - 1 - jt) * P.h :
                                                              std::min({ double(q.s) - (P.n - q.kmin) * P.h + 0.5 * P.h, Hk, cap })));
                                    } else if (hr < H)
                                        // a top printed earlier: its whole shell (less what a later top prints there)
                                        t = std::max(t, float(cb >= 0 && hb < H ? double(q.s) : double(q.s) - (P.n - q.kmax) * P.h));
                                    else
                                        // later: its planar part so far. UNLAYERED_MOD: held back too (a cabin wall that runs up
                                        // into the roof's top counted as standing at H where the wall beside it was held)
                                        t = std::max(t, float(std::min({ double(q.s) - (P.n - q.kmin) * P.h + 0.5 * P.h, H, cap })));
                                } else
                                    t = std::max(t, float(std::min({ double(q.s) + 0.5 * P.h, Hk, cap, own_shoulder && ! q.ok ? shoulder_top(q, H, k) : 1e30 })));
                            }
                            top[ci] = t;
                            rel[ci] = rl;
                        }
                    });
                    // Flat disk max filter (tip face).
                    tbb::parallel_for(tbb::blocked_range<int>(bx.b0, bx.b1 + 1), [&](const tbb::blocked_range<int> &r) {
                        for (int b = r.begin(); b < r.end(); ++ b)
                            for (int a = bx.a0; a <= bx.a1; ++ a) {
                                float m = kNone, mr = kNone;
                                for (int dj = -flat_r; dj <= flat_r; ++ dj)
                                    for (int di = -flat_r; di <= flat_r; ++ di) {
                                        if (di * di + dj * dj > flat_r * flat_r) continue;
                                        const int qa = a + di, qb = b + dj;
                                        if (qa < bx.a0 || qa > bx.a1 || qb < bx.b0 || qb > bx.b1) continue;
                                        m  = std::max(m, top[size_t(qb) * G.nx + qa]);
                                        mr = std::max(mr, rel[size_t(qb) * G.nx + qa]);
                                    }
                                flat[size_t(b) * G.nx + a]    = m;
                                flat_rel[size_t(b) * G.nx + a] = mr;
                            }
                    });
                    // Chamfer cone dilation, forward then backward.
                    auto at = [&](int a, int b) -> float & { return dil[size_t(b) * G.nx + a]; };
                    for (int b = bx.b0; b <= bx.b1; ++ b)
                        std::copy(flat.begin() + size_t(b) * G.nx + bx.a0, flat.begin() + size_t(b) * G.nx + bx.a1 + 1, dil.begin() + size_t(b) * G.nx + bx.a0);
                    // UNLAYERED_MOD: 5x5 chamfer (knight steps too): the 3x3 one's octagonal level sets made the ramps
                    // around a round obstacle (Benchy's chimney) octagons; these are 16-gons, 2.7 % over Euclidean.
                    for (int b = bx.b0; b <= bx.b1; ++ b)
                        for (int a = bx.a0; a <= bx.a1; ++ a) {
                            float &v = at(a, b);
                            if (a > bx.a0)                   v = std::max(v, at(a - 1, b) - step_to(-1, 0));
                            if (b > bx.b0)                   v = std::max(v, at(a, b - 1) - step_to(0, -1));
                            if (a > bx.a0 && b > bx.b0)      v = std::max(v, at(a - 1, b - 1) - step_to(-1, -1));
                            if (a < bx.a1 && b > bx.b0)      v = std::max(v, at(a + 1, b - 1) - step_to(1, -1));
                            if (a > bx.a0 + 1 && b > bx.b0)  v = std::max(v, at(a - 2, b - 1) - step_to(-2, -1));
                            if (a < bx.a1 - 1 && b > bx.b0)  v = std::max(v, at(a + 2, b - 1) - step_to(2, -1));
                            if (a > bx.a0 && b > bx.b0 + 1)  v = std::max(v, at(a - 1, b - 2) - step_to(-1, -2));
                            if (a < bx.a1 && b > bx.b0 + 1)  v = std::max(v, at(a + 1, b - 2) - step_to(1, -2));
                        }
                    for (int b = bx.b1; b >= bx.b0; -- b)
                        for (int a = bx.a1; a >= bx.a0; -- a) {
                            float &v = at(a, b);
                            if (a < bx.a1)                   v = std::max(v, at(a + 1, b) - step_to(1, 0));
                            if (b < bx.b1)                   v = std::max(v, at(a, b + 1) - step_to(0, 1));
                            if (a < bx.a1 && b < bx.b1)      v = std::max(v, at(a + 1, b + 1) - step_to(1, 1));
                            if (a > bx.a0 && b < bx.b1)      v = std::max(v, at(a - 1, b + 1) - step_to(-1, 1));
                            if (a < bx.a1 - 1 && b < bx.b1)  v = std::max(v, at(a + 2, b + 1) - step_to(2, 1));
                            if (a > bx.a0 + 1 && b < bx.b1)  v = std::max(v, at(a - 2, b + 1) - step_to(-2, 1));
                            if (a < bx.a1 && b < bx.b1 - 1)  v = std::max(v, at(a + 1, b + 2) - step_to(1, 2));
                            if (a > bx.a0 && b < bx.b1 - 1)  v = std::max(v, at(a - 1, b + 2) - step_to(-1, 2));
                        }
                    for (int ui : bx.nodes) {
                        const size_t u = size_t(ui);
                        const Cell &c = G.cells[u];
                        if (! c.ok || c.patch < 0)
                            continue;
                        const bool own = patches[c.patch].host_ref == H;
                        const bool cov = cov_of[u] >= 0 && patches[cov_of[u]].host_ref == H;
                        if (! own && ! cov)
                            continue;
                        const double tip = c.s - (P.n - 1 - k) * P.h;
                        const double hi  = std::max(double(dil[c.col]), flat_rel[c.col] > kNone ? c.s + double(flat_rel[c.col]) : -1e30);
                        const bool   ok  = hi - tip <= (k == P.n - 1 ? allow_top : allow);
                        if (own) pass[k][u] = k >= c.kmax || ok; // layers from kmax up are another top's
                        if (cov) pass_cov[k][u] = ok;
                        // NPTOP_DEBUG_SEEDS=1: the cells that lose a curved layer first in the edge depth pass, and to what
                        const bool seed = debug_seeds && own_shoulder && sweep == 0 && own && k < P.n - 1 && ! ok && k < c.kmax;
                        if (seed) std::fprintf(stderr, "np seed top %d x %.3f y %.3f\n", c.patch, G.cx(G.ci(c)), G.cy(G.cj(c)));
                        if (probe_node == int(u) || seed) {
                            std::fprintf(stderr, "np probe node %zu sweep %d H %.3f k %d: s %.3f tip %.3f dil %.3f flat %.3f top %.3f rel %.3f kmin %d kmax %d cov %d -> %d\n", u, sweep, H, k,
                                         c.s, tip, dil[c.col], flat[c.col], top[c.col], flat_rel[c.col], c.kmin, c.kmax, int(cov), int(ok));
                            // the column the cone comes from (Euclidean approximation)
                            float best = kNone; int ba = -1, bb2 = -1;
                            for (int b2 = bx.b0; b2 <= bx.b1; ++ b2)
                                for (int a2 = bx.a0; a2 <= bx.a1; ++ a2) {
                                    const float v = flat[size_t(b2) * G.nx + a2] - float(tan_eff * G.g * std::hypot(double(a2 - G.ci(c)), double(b2 - G.cj(c))));
                                    if (v > best) { best = v; ba = a2; bb2 = b2; }
                                }
                            if (ba >= 0)
                                std::fprintf(stderr, "   cone source col %.2f,%.2f flat %.3f top %.3f dist %.2f tan_eff %.3f\n", G.cx(ba), G.cy(bb2),
                                             flat[size_t(bb2) * G.nx + ba], top[size_t(bb2) * G.nx + ba], G.g * std::hypot(double(ba - G.ci(c)), double(bb2 - G.cj(c))), tan_eff);
                        }
                    }
                }
            }
            if (look_only) break; // pass / pass_cov hold the answer for the cells as they are
            std::vector<int> changed;
            for (size_t u = 0; u < NN; ++ u) {
                Cell &c = G.cells[u];
                if (! c.ok || c.patch < 0 || c.kmin >= P.n)
                    continue;
                int k = c.kmin;
                while (k < P.n && ! pass[k][u]) ++ k;
                if (k != c.kmin) { c.kmin = k; changed.push_back(int(u)); }
            }
            if (any_cov)
                for (size_t u = 0; u < NN; ++ u) {
                    Cell &c = G.cells[u];
                    if (cov_of[u] < 0)
                        continue;
                    int kt = c.kmax;
                    for (int k = P.n - 1; k >= c.kmax; -- k)
                        if (! pass_cov[k][u]) { kt = k + 1; break; }
                    if (kt != c.kmax) {
                        changed.push_back(int(u));
                        c.kmax = std::min(kt, P.n);
                        if (c.kmax >= P.n) cov_of[u] = -1;
                    }
                }
            if (changed.empty())
                break;
            // Only hosts whose columns hold a node that changed can come out differently next sweep.
            mark_dirty(changed);
        }
        clr_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_clr0).count();
    };

    // ---- hold-back islands (0.1.9). A separate island of a layer (one ExPolygon of its slices) that stands next to a top but
    // holds none of a top's own material (Benchy's chimney over the roof, the cabin and the box on the deck) pauses: from the
    // first layer where it is safe to print it after the top's shell (the shells and the planar material printed by then stay
    // under it, nozzle cone included) up to the top's host it is printed after the shell, flat, on its own layer below.
    // Printing it first made the shell clear it: a planar ring all around it. Only the cells the paused island is still too
    // close to stay planar. The tops are found again with the held islands printed only up to their pause (colcaps), until the
    // held set settles; if it does not, nothing is held (the old way).
    struct HeldIsland { int pid; int layer; ExPolygon area; std::vector<int> cols; double host_ref; };
    std::vector<HeldIsland> held_islands;
    // Grid columns inside an ExPolygon.
    auto island_cols = [&G](const ExPolygon &ex) {
        std::vector<int> cols;
        const BoundingBox bb = get_extents(ex.contour);
        const int a0 = std::max(0, int(std::floor((unscale<double>(bb.min.x()) - G.x0) / G.g))), a1 = std::min(G.nx - 1, int(std::ceil((unscale<double>(bb.max.x()) - G.x0) / G.g)));
        const int b0 = std::max(0, int(std::floor((unscale<double>(bb.min.y()) - G.y0) / G.g))), b1 = std::min(G.ny - 1, int(std::ceil((unscale<double>(bb.max.y()) - G.y0) / G.g)));
        for (int b = b0; b <= b1; ++ b)
            for (int a = a0; a <= a1; ++ a)
                if (ex.contains(Point::new_scale(G.cx(a), G.cy(b)))) cols.push_back(b * G.nx + a);
        return cols;
    };
    // Grid columns as area: one cell square per column (grown a micron so neighbours merge, as cells_to_expolygons).
    auto cols_area = [&G](const std::vector<int> &cols) {
        Polygons      rects;
        const coord_t half = coord_t(scale_(G.g * 0.5)) + 1000;
        rects.reserve(cols.size());
        for (int c : cols) {
            const coord_t x = coord_t(scale_(G.cx(c % G.nx))), y = coord_t(scale_(G.cy(c / G.nx)));
            rects.emplace_back(Points{ Point(x - half, y - half), Point(x + half, y - half), Point(x + half, y + half), Point(x - half, y + half) });
        }
        return union_ex(rects);
    };
    // The nozzle around printed material: each column's height spread over the tip face, then down the hotend cone.
    const float  kHoldNone    = -1e30f;
    // 5x5 chamfer, as the clearance analysis's cone (2.75 % over Euclidean at most).
    const double hold_tan_eff = P.env_tan / 1.0275;
    const float  hold_step1   = float(hold_tan_eff * G.g), hold_step2 = float(hold_tan_eff * G.g * std::sqrt(2.)),
                 hold_step5   = float(hold_tan_eff * G.g * std::sqrt(5.));
    auto hold_step_to = [&](int da, int db) {
        return P.tilt > 0. ? float(P.tan_dir(P.env_deg, da, db) / 1.0275 * G.g * std::hypot(double(da), double(db)))
                           : (da != 0 && db != 0 ? (std::abs(da) + std::abs(db) == 3 ? hold_step5 : hold_step2) : hold_step1);
    };
    const int hold_flat_r = int(std::floor(P.tip_r / G.g + 1e-9));
    auto hold_spread = [&](const std::vector<float> &top) {
        const int          flat_r = hold_flat_r;
        std::vector<float> flat(top.size(), kHoldNone);
        for (int b = 0; b < G.ny; ++ b)
            for (int a = 0; a < G.nx; ++ a) {
                float m = kHoldNone;
                for (int db = -flat_r; db <= flat_r; ++ db)
                    for (int da = -flat_r; da <= flat_r; ++ da)
                        if (da * da + db * db <= flat_r * flat_r && G.inside(a + da, b + db)) m = std::max(m, top[size_t(b + db) * G.nx + a + da]);
                flat[size_t(b) * G.nx + a] = m;
            }
        auto at = [&](int a, int b) -> float & { return flat[size_t(b) * G.nx + a]; };
        for (int b = 0; b < G.ny; ++ b)
            for (int a = 0; a < G.nx; ++ a) {
                float &v = at(a, b);
                if (a > 0)                  v = std::max(v, at(a - 1, b) - hold_step_to(-1, 0));
                if (b > 0)                  v = std::max(v, at(a, b - 1) - hold_step_to(0, -1));
                if (a > 0 && b > 0)         v = std::max(v, at(a - 1, b - 1) - hold_step_to(-1, -1));
                if (a < G.nx - 1 && b > 0)  v = std::max(v, at(a + 1, b - 1) - hold_step_to(1, -1));
                if (a > 1 && b > 0)         v = std::max(v, at(a - 2, b - 1) - hold_step_to(-2, -1));
                if (a < G.nx - 2 && b > 0)  v = std::max(v, at(a + 2, b - 1) - hold_step_to(2, -1));
                if (a > 0 && b > 1)         v = std::max(v, at(a - 1, b - 2) - hold_step_to(-1, -2));
                if (a < G.nx - 1 && b > 1)  v = std::max(v, at(a + 1, b - 2) - hold_step_to(1, -2));
            }
        for (int b = G.ny - 1; b >= 0; -- b)
            for (int a = G.nx - 1; a >= 0; -- a) {
                float &v = at(a, b);
                if (a < G.nx - 1)                 v = std::max(v, at(a + 1, b) - hold_step_to(1, 0));
                if (b < G.ny - 1)                 v = std::max(v, at(a, b + 1) - hold_step_to(0, 1));
                if (a < G.nx - 1 && b < G.ny - 1) v = std::max(v, at(a + 1, b + 1) - hold_step_to(1, 1));
                if (a > 0 && b < G.ny - 1)        v = std::max(v, at(a - 1, b + 1) - hold_step_to(-1, 1));
                if (a < G.nx - 2 && b < G.ny - 1) v = std::max(v, at(a + 2, b + 1) - hold_step_to(2, 1));
                if (a > 1 && b < G.ny - 1)        v = std::max(v, at(a - 2, b + 1) - hold_step_to(-2, 1));
                if (a < G.nx - 1 && b < G.ny - 2) v = std::max(v, at(a + 1, b + 2) - hold_step_to(1, 2));
                if (a > 0 && b < G.ny - 2)        v = std::max(v, at(a - 1, b + 2) - hold_step_to(-1, 2));
            }
        return flat;
    };
    // A held layer prints beside finished curved tops: the nozzle may not touch them (the shell's own h + 0.05 brush of a
    // planar stair corner dragged held walls 0.25 mm through tt_5's finished top).
    const double hold_allow_top = 0.05;
    // NPTOP_EDGE_SIGMA=<mm>: smoothing of the edges cut into planar layers (smooth_free_edges); 0 = off
    const double edge_sigma = std::getenv("NPTOP_EDGE_SIGMA") != nullptr ? std::atof(std::getenv("NPTOP_EDGE_SIGMA")) : 0.9;
    // UNLAYERED_MOD: under a top whose depth varies (a ramp: its cut steps from zone to zone) the steps are smoothed harder.
    const double ramp_sigma = std::getenv("NPTOP_RAMP_SIGMA") != nullptr ? std::atof(std::getenv("NPTOP_RAMP_SIGMA")) : edge_sigma > 0 ? std::max(edge_sigma, 1.5) : 0.;
    std::vector<char> ramped(layers.size(), 0);
    // The candidates of the last find_held_islands (layer, columns), in layer order: what of them is not held prints normally.
    std::vector<std::pair<int, std::vector<int>>> hold_cands;
    // A held island goes down after its top's shell, beside everything printed normally up to the host, the candidates'
    // material that is not held included (the rest of a partly held piece, a piece that was not safe). The selection's
    // fields leave all candidates out; here a held island is trimmed where that material (and what islands held for an
    // earlier top left), spread by the tip face and the cone, stands over it. Then held layers must run without a gap up to
    // the host: one with material of its own column printed normally over it would float, so it is printed normally too
    // (from the top down). Both steps only take columns away, so this ends; it repeats until neither changes anything.
    // NPTOP_PARTIAL_HOLD=1: hold the safe part of a piece (cut on the analysis grid; experimental, see find_held_islands)
    const bool partial_hold = std::getenv("NPTOP_PARTIAL_HOLD") != nullptr;
    auto settle_held = [&](std::vector<HeldIsland> &res) {
        const size_t NC = size_t(G.ncols());
        for (int it = 0; it < 256; ++ it) {
            bool changed = false;
            std::map<double, int> hosts; // host_ref -> host layer
            for (const HeldIsland &h : res) hosts.emplace(h.host_ref, patches[h.pid].host);
            for (const auto &[H, hl] : hosts) {
                // per layer: the islands not printed yet when H's held islands go down (held for H or a later top)
                std::map<int, std::vector<const HeldIsland *>> held_at;
                for (const HeldIsland &h : res) if (h.host_ref >= H - 1e-6) held_at[h.layer].push_back(&h);
                std::vector<float> top(NC, kHoldNone);
                std::vector<int>   stamp(NC, -1);
                int  stamped = -1;
                bool any     = false;
                for (const auto &[l, cols] : hold_cands) {
                    if (l > hl) continue;
                    if (l != stamped) {
                        stamped = l;
                        if (auto hit = held_at.find(l); hit != held_at.end())
                            for (const HeldIsland *h : hit->second) for (int c : h->cols) stamp[c] = l;
                    }
                    const float z = float(layers[l]->print_z);
                    for (int c : cols)
                        if (stamp[c] != l && top[c] < z) { top[c] = z; any = true; }
                }
                if (! any) continue;
                const std::vector<float> F = hold_spread(top);
                std::vector<HeldIsland> next;
                for (HeldIsland &h : res) {
                    if (std::abs(h.host_ref - H) > 1e-6) { next.push_back(std::move(h)); continue; }
                    const double     thr = layers[h.layer]->print_z + hold_allow_top;
                    std::vector<int> bad;
                    for (int c : h.cols) if (double(F[c]) > thr) bad.push_back(c);
                    if (bad.empty()) { next.push_back(std::move(h)); continue; }
                    changed = true;
                    // without partial holds an island that is not safe everywhere is not held at all (no grid-cut walls)
                    if (bad.size() == h.cols.size() || ! partial_hold) continue;
                    for (ExPolygon &e : diff_ex(ExPolygons{ h.area }, cols_area(bad))) {
                        if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < 0.5) continue;
                        std::vector<int> cols = island_cols(e);
                        if (! cols.empty()) next.push_back({ h.pid, h.layer, std::move(e), std::move(cols), h.host_ref });
                    }
                }
                res = std::move(next);
            }
            std::sort(res.begin(), res.end(), [](const HeldIsland &x, const HeldIsland &y) { return x.layer > y.layer; });
            std::vector<char> keep(res.size(), 1);
            for (size_t i = 0; i < res.size(); ++ i) {
                const HeldIsland &h = res[i];
                if (h.layer >= patches[h.pid].host) continue;
                // the layer above: held parts of the same top
                ExPolygons above_held;
                for (size_t j = 0; j < res.size(); ++ j)
                    if (keep[j] && std::abs(res[j].host_ref - h.host_ref) < 1e-6 && res[j].layer == h.layer + 1) above_held.push_back(res[j].area);
                if (! intersection_ex(ExPolygons{ h.area }, diff_ex(layers[h.layer + 1]->lslices, above_held)).empty()) { keep[i] = 0; changed = true; }
            }
            std::vector<HeldIsland> kept;
            for (size_t i = 0; i < res.size(); ++ i) if (keep[i]) kept.push_back(std::move(res[i]));
            res = std::move(kept);
            if (! changed) return;
        }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np hold settle: no stable held set after 256 rounds (%zu islands left), holding nothing\n", res.size());
        res.clear(); // did not settle: hold nothing rather than guess
    };
    auto find_held_islands = [&]() {
        std::vector<HeldIsland> res;
        hold_cands.clear();
        if (! P.hold_back)
            return res;
        const int    NC        = G.ncols();
        const double tan_eff   = hold_tan_eff;
        const double allow_top = hold_allow_top;
        const float  kNone     = kHoldNone;
        const int    near_r    = int(std::ceil((P.tip_r + 2.) / G.g));
        if (patches.empty()) return res;
        // in_reach[pid]: columns within reach of the top
        std::vector<std::vector<char>> in_reach(patches.size());
        for (size_t pid = 0; pid < patches.size(); ++ pid) {
            in_reach[pid].assign(size_t(NC), 0);
            for (int u : patches[pid].cells) {
                const Cell &c = G.cells[u];
                if (! c.ok || c.patch != int(pid)) continue;
                const int a = G.ci(c), b = G.cj(c);
                for (int db = -near_r; db <= near_r; ++ db)
                    for (int da = -near_r; da <= near_r; ++ da)
                        if (G.inside(a + da, b + db) && da * da + db * db <= near_r * near_r) in_reach[pid][size_t(b + db) * G.nx + a + da] = 1;
            }
        }
        // Candidate islands: per layer up to the highest host, the islands of what is left of the slice without the tops' own
        // material (columns whose gentle top -- in a top, or left planar by the clearance or the max height, not a flat one --
        // is at or above the layer), near some top. (A chimney touches the planar cells the clearance left beside it on the
        // uphill side: as one island with the roof it was never held, and the cells stayed planar because it was not.)
        struct Cand { int layer; ExPolygon area; std::vector<int> cols; std::vector<int> pids; };
        std::vector<Cand> cands;
        int max_host = -1;
        for (const Patch &p : patches) max_host = std::max(max_host, p.host);
        for (int l = 1; l <= max_host && l < int(layers.size()); ++ l) {
            const double sz = layers[l]->slice_z, pz = layers[l]->print_z;
            // (only surfaces within the max height over the layer: a chimney's rim far above is the chimney's, not a top's)
            const double reach_up = P.max_height;
            // UNLAYERED_MOD: traced at sub-cell resolution: as square cells, every held piece and the rest of the layer
            // beside it were cut along a 0.25 mm staircase, and both walled it (a zigzag on each layer under Benchy's
            // decks with nonplanar_hold_back on, none with it off)
            // The edge where a sloped top crosses the layer is the surface's own iso-line s = slice z, interpolated
            // between columns (the column mask "s >= z" steps 0.5-1 mm across a gentle slope).
            const auto surf = [sz, reach_up](const Cell &c) {
                return ((c.ok && c.patch >= 0) || ((c.why == 6 || c.why == 7 || c.why == 8) && c.hit)) &&
                    double(c.s) <= sz + reach_up && double(c.bot) < sz;
            };
            const std::function<float(const Cell &)> below = [sz](const Cell &c) { return float(sz) - c.s; };
            const ExPolygons topmat = intersection_ex(cells_to_expolygons_smooth(G, surf),
                                                      cells_to_expolygons_smooth(G, surf, 0, 0, -1, -1, &below, 1e-6f));
            const ExPolygons pieces = topmat.empty() ? layers[l]->lslices : diff_ex(layers[l]->lslices, topmat);
            if (const char *pr = std::getenv("NPTOP_DEBUG_HOLD_L")) {
                // "layer,x,y": which slice / top-material / piece holds the point
                int pl = -1; double px = 0, py = 0;
                if (std::sscanf(pr, "%d,%lf,%lf", &pl, &px, &py) == 3 && pl == l) {
                    const Point pp = Point::new_scale(px, py);
                    auto in = [&pp](const ExPolygons &e) { int i = 0; for (const ExPolygon &x : e) { if (x.contains(pp)) return i; ++ i; } return -1; };
                    std::fprintf(stderr, "np hold probe layer %d: slice %d topmat %d piece %d of %zu\n", l, in(layers[l]->lslices), in(topmat), in(pieces), pieces.size());
                    for (const ExPolygon &x : pieces) {
                        const BoundingBox b = get_extents(x.contour);
                        if (b.contains(pp) || (unscale<double>(b.min.x()) < px + 5 && unscale<double>(b.max.x()) > px - 5 && unscale<double>(b.min.y()) < py + 5 && unscale<double>(b.max.y()) > py - 5))
                            std::fprintf(stderr, "   piece area %.2f bbox (%.2f,%.2f)-(%.2f,%.2f) holes %zu\n", std::abs(x.area()) * SCALING_FACTOR * SCALING_FACTOR,
                                         unscale<double>(b.min.x()), unscale<double>(b.min.y()), unscale<double>(b.max.x()), unscale<double>(b.max.y()), x.holes.size());
                    }
                }
            }
            for (const ExPolygon &ex : pieces) {
                if (std::abs(ex.area()) * SCALING_FACTOR * SCALING_FACTOR < 0.5)
                    continue;
                std::vector<int> cols = island_cols(ex);
                if (cols.empty()) continue;
                hold_cands.emplace_back(l, cols);
                // (No "highest top in the column" test: the tops' own material near the layer is already taken out above,
                // and a cabin wall whose column ends in the roof's curved top 20 mm higher is not roof material at the deck.)
                std::vector<int> pids;
                for (size_t pid = 0; pid < patches.size(); ++ pid) {
                    const Patch &p = patches[pid];
                    if (l > p.host || pz <= p.smin - P.T) continue;
                    for (int c : cols) if (in_reach[pid][c]) { pids.push_back(int(pid)); break; }
                }
                if (! pids.empty()) cands.push_back({ l, ex, std::move(cols), std::move(pids) });
            }
        }
        if (cands.empty()) return res;
        std::vector<char> cand_col(size_t(NC), 0);
        // Inside a candidate's outer outline, holes included: a chimney's bore widens under its rim, and the down-ray there reads
        // solid rim-to-roof material that the slices do not have.
        for (const Cand &cd : cands)
            for (int c : island_cols(ExPolygon(cd.area.contour))) cand_col[c] = 1;
        // Per host: everything printed when a held island goes down after that host's shells (shells of tops up to it, planar
        // material up to the host except the candidates), dilated by the tip face and the cone.
        std::map<double, std::vector<float>> printed; // host_ref -> dilated field
        auto field_at = [&](double H) -> const std::vector<float> & {
            auto it = printed.find(H);
            if (it != printed.end()) return it->second;
            std::vector<float> top(size_t(NC), kNone);
            for (const Cell &q : G.cells) {
                if (! q.hit) continue;
                if (q.ok && q.patch >= 0) {
                    if (patches[q.patch].host_ref <= H + 1e-6) top[q.col] = std::max(top[q.col], q.s);
                    else top[q.col] = std::max(top[q.col], float(std::min(double(q.s) - P.T + 0.5 * P.h, H)));
                } else if (! cand_col[q.col] && double(q.bot) < H - 1e-6)
                    top[q.col] = std::max(top[q.col], float(std::min(double(q.s) + 0.5 * P.h, H)));
            }
            std::vector<float> flat = hold_spread(top);
            if (const char *pr = std::getenv("NPTOP_DEBUG_HOLD")) {
                // the source of the field at a probe column: "x,y"
                double px = 0, py = 0;
                if (std::sscanf(pr, "%lf,%lf", &px, &py) == 2) {
                    const int pa = int(std::lround((px - G.x0) / G.g)), pb = int(std::lround((py - G.y0) / G.g));
                    double best = -1e30; int bc = -1;
                    for (int c = 0; c < NC; ++ c) {
                        if (top[c] <= kNone) continue;
                        const double d = G.g * std::hypot(double(c % G.nx - pa), double(c / G.nx - pb));
                        const double v = double(top[c]) - tan_eff * std::max(0., d - P.tip_r);
                        if (v > best) { best = v; bc = c; }
                    }
                    if (bc >= 0) {
                        std::fprintf(stderr, "np hold field H %.3f at (%.2f, %.2f): from (%.2f, %.2f) top %.3f cand %d; nodes:", H, px, py, G.cx(bc % G.nx), G.cy(bc / G.nx),
                                     double(top[bc]), int(cand_col[bc]));
                        for (int u = G.head[bc]; u < G.head[bc] + G.cnt[bc]; ++ u)
                            std::fprintf(stderr, " [s %.3f bot %.3f ok %d patch %d]", double(G.cells[u].s), double(G.cells[u].bot), int(G.cells[u].ok), G.cells[u].patch);
                        std::fprintf(stderr, "\n");
                    }
                }
            }
            return printed.emplace(H, std::move(flat)).first->second;
        };
        // Each candidate goes to the earliest top it is safe to follow. A piece no top is safe for as a whole holds the part that
        // is safe for the earliest top it can follow (Benchy's wheelhouse walls join the hull ring at the deck, and one ring
        // column beside the deck's highest point rejected the walls too); the rest prints normally.
        const bool dbg = std::getenv("NPTOP_DEBUG_HOLD") != nullptr;
        for (Cand &cd : cands) {
            std::sort(cd.pids.begin(), cd.pids.end(), [&](int x, int y) { return patches[x].host_ref < patches[y].host_ref; });
            const double pz = layers[cd.layer]->print_z;
            bool done = false;
            for (int pid : cd.pids) {
                const std::vector<float> &D = field_at(patches[pid].host_ref);
                bool safe = true;
                int  worst = -1;
                for (int c : cd.cols) if (worst < 0 || D[c] > D[worst]) worst = c;
                safe = worst < 0 || double(D[worst]) <= pz + allow_top;
                if (dbg && cd.cols.size() >= 20)
                    std::fprintf(stderr, "np hold cand layer %d z %.3f cols %zu top %d host %d: field max %.3f at (%.2f, %.2f) -> %s\n", cd.layer, pz, cd.cols.size(), pid,
                                 patches[pid].host, worst >= 0 ? double(D[worst]) : -1., worst >= 0 ? G.cx(worst % G.nx) : 0., worst >= 0 ? G.cy(worst / G.nx) : 0.,
                                 safe ? "held" : "not safe");
                if (safe) { res.push_back({ pid, cd.layer, cd.area, cd.cols, patches[pid].host_ref }); done = true; break; }
            }
            if (done) continue;
            // Partial holds cut a piece along the 0.25 mm analysis grid: the walls then follow that staircase and loops are
            // cut mid-wall (jagged, fragmented layers on a Benchy bow, 2026-11-02). Off until the cut follows the part.
            if (! partial_hold) continue;
            for (int pid : cd.pids) {
                const std::vector<float> &D = field_at(patches[pid].host_ref);
                std::vector<int> bad;
                for (int c : cd.cols) if (double(D[c]) > pz + allow_top) bad.push_back(c);
                if (bad.size() == cd.cols.size()) continue;
                // the safe part, without slivers, and only pieces of it within reach of the top
                size_t n_held = 0, n_cols = 0;
                for (ExPolygon &e : diff_ex(ExPolygons{ cd.area }, cols_area(bad))) {
                    if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < 0.5) continue;
                    std::vector<int> cols = island_cols(e);
                    if (cols.empty() || std::none_of(cols.begin(), cols.end(), [&](int c) { return in_reach[pid][c] != 0; })) continue;
                    n_cols += cols.size();
                    ++ n_held;
                    res.push_back({ pid, cd.layer, std::move(e), std::move(cols), patches[pid].host_ref });
                }
                if (dbg && cd.cols.size() >= 20)
                    std::fprintf(stderr, "np hold cand layer %d z %.3f cols %zu top %d host %d: safe part %zu cols in %zu pieces\n", cd.layer, pz, cd.cols.size(), pid,
                                 patches[pid].host, n_cols, n_held);
                if (n_held > 0) break;
            }
        }
        settle_held(res);
        return res;
    };
    auto set_caps = [&](const std::vector<HeldIsland> &hs) {
        for (auto &v : colcaps) v.clear();
        for (const HeldIsland &h : hs) {
            // What stands under the held piece is the highest layer below it that has the column (a chimney's bore widens
            // under its rim: there only the rim is held, over air, and the layer under it does not stand).
            for (int c : h.cols) {
                const Point pt = Point::new_scale(G.cx(c % G.nx), G.cy(c / G.nx));
                int j = h.layer - 1;
                while (j >= 0 && std::none_of(layers[j]->lslices.begin(), layers[j]->lslices.end(), [&pt](const ExPolygon &e) { return e.contains(pt); })) -- j;
                colcaps[size_t(c)].emplace_back(float(patches[h.pid].host_ref), j >= 0 ? float(layers[j]->print_z) : 0.f);
            }
        }
    };
    const std::vector<Cell> cells0 = G.cells;
    size_t held_sig = size_t(-1);
    std::vector<HeldIsland> prev_held, final_set;
    bool final_pass = false;
    // Same island in two passes: same layer, same top (host), about the same columns.
    // (A partly held piece can leave several held parts on one layer: they must share most columns, not only their count.)
    auto same_island = [](const HeldIsland &x, const HeldIsland &y) {
        if (x.layer != y.layer || std::abs(x.host_ref - y.host_ref) >= 1e-6) return false;
        const double n = double(std::max(x.cols.size(), y.cols.size()));
        if (std::abs(double(x.cols.size()) - double(y.cols.size())) > 0.1 * n) return false;
        size_t common = 0; // island_cols lists columns in ascending order
        for (size_t i = 0, j = 0; i < x.cols.size() && j < y.cols.size();) {
            if (x.cols[i] < y.cols[j]) ++ i; else if (y.cols[j] < x.cols[i]) ++ j; else { ++ common; ++ i; ++ j; }
        }
        return double(common) >= 0.8 * n;
    };
    for (int hpass = 0; hpass < 6; ++ hpass) {
    caps_merged = hpass == 1;
    if (hpass > 0) { G.cells = cells0; next_band = 1; dropped_cells = 0; dropped_why = nullptr; }
    for (int iter = 0; iter < 30; ++ iter) {
        for (Cell &c : G.cells) c.patch = -1;
        patches.clear();
        for (size_t u0 = 0; u0 < NN; ++ u0) {
            if (! G.cells[u0].ok || G.cells[u0].patch >= 0)
                continue;
            Patch p;
            const int id = int(patches.size());
            std::vector<int> stack{ int(u0) };
            G.cells[u0].patch = id;
            p.smin = p.smax = G.cells[u0].s;
            while (! stack.empty()) {
                const int u = stack.back();
                stack.pop_back();
                const Cell &cu = G.cells[u];
                p.cells.push_back(u);
                p.smin = std::min(p.smin, double(cu.s));
                p.smax = std::max(p.smax, double(cu.s));
                const int a = G.ci(cu), b = G.cj(cu);
                const int nb[4][2] = { {a + 1, b}, {a - 1, b}, {a, b + 1}, {a, b - 1} };
                for (const auto &q : nb)
                    if (G.inside(q[0], q[1]))
                        for (int v = G.first(q[0], q[1]); v < G.last(q[0], q[1]); ++ v) {
                            Cell &qc = G.cells[v];
                            // A cliff between two gentle cells (a tower wall one cell wide) separates two tops.
                            if (qc.ok && qc.patch < 0 && qc.band == cu.band && std::abs(qc.s - cu.s) <= dz_cliff) { qc.patch = id; stack.push_back(v); }
                        }
            }
            patches.push_back(std::move(p));
        }

        bool changed = false;
        for (Patch &p : patches) {
            auto drop_all = [&] { for (int u : p.cells) { G.cells[u].ok = false; G.cells[u].why = 5; } changed = true; };
            // A patch must span more than about one layer, or it is a flat top: leave it planar.
            if (p.smax - p.smin <= 0.75 * P.h) { drop_all(); continue; }
            // A speck of gentle surface (a fillet facet) is not a top surface of its own.
            if (double(p.cells.size()) * G.g * G.g < 2.) { drop_all(); continue; }
            // Host: the highest layer whose bottom is under the patch top.
            p.host = -1;
            for (int l = int(layers.size()) - 1; l >= 0; -- l)
                if (layers[l]->print_z - layers[l]->height < p.smax - 1e-6) { p.host = l; break; }
            if (p.host < 0) { drop_all(); continue; }
            p.host_ref = std::max(layers[p.host]->print_z, p.smax);
            p.cut_host = p.host;
            {
                // A jump-ahead top prints at an earlier layer: the planar layers under the rest of it are printed first, as
                // a side trip from that layer (see np_jump).
                int jl = -1;
                for (int u : p.cells) if (G.cells[u].jump >= 0) jl = jl < 0 ? G.cells[u].jump : std::min(jl, G.cells[u].jump);
                if (jl >= 0 && jl < p.host) { p.host = jl; p.host_ref = layers[jl]->print_z; }
            }
            // Depth: the nozzle may reach at most max_height under the highest printed material. A taller top is split
            // into height bands, each printed as soon as the planar part under it is done (its own host layer). A band
            // that still does not fit (its host stands higher than its top) is curved where it fits; its low part stays
            // planar like any other stairs.
            {
                const double s_floor = p.host_ref - P.max_height + P.T;
                if (p.smin < s_floor) {
                    if (band_h > 2. * P.h && p.smax - p.smin > band_h + 1e-6) {
                        const int    nb = int(std::ceil((p.smax - p.smin) / band_h - 1e-9));
                        const double bh = (p.smax - p.smin) / nb;
                        for (int u : p.cells)
                            G.cells[u].band = next_band + std::clamp(int((G.cells[u].s - p.smin) / bh), 0, nb - 1);
                        next_band += nb;
                        changed = true;
                        continue;
                    }
                    for (int u : p.cells)
                        if (G.cells[u].s < s_floor) { G.cells[u].ok = false; G.cells[u].why = 6; }
                    if (p.cells.size() > dropped_cells) { dropped_cells = p.cells.size(); dropped_why = "the top rises more than the maximum nonplanar height"; }
                    changed = true;
                    continue;
                }
            }
            // (0.1.9: a top may have the model over it or under it. The clearance analysis decides: material over a top
            // stands higher, so it prints later unless it is already in the way. Thin tops get as many walls as fit.)
        }
        if (changed) {
            if (iter == 29) patches.clear(); // did not settle: stay planar rather than guess
            continue;
        }

        for (Cell &c : G.cells) c.kmin = 0;
        clearance(nullptr);
        // Cells where even the top curved layer collides: when they lie lower than their top's highest point, an earlier
        // host may let them through (the rim beside a cabin, printed before the cabin rises next to it): they become a
        // band of their own, printed as soon as the planar part under them is done. Otherwise they stay planar.
        // UNLAYERED_MOD (np_jump): jump-ahead. Instead of splitting the cells off, the whole top jumps ahead to the layer they
        // can print at: from that layer, the planar layers under the rest of the top are printed first (a side trip), then
        // the whole top in one go, then the layers go on. Only once per top; a cell that still collides then splits off.
        const bool jump_ahead = std::getenv("NPTOP_NO_JUMP") == nullptr;
        for (const Patch &p : patches) {
            if (! jump_ahead) break;
            bool jumped = false;
            for (int u : p.cells) jumped |= G.cells[u].jump >= 0;
            if (jumped) continue;
            double smax_e = -1e30;
            for (int u : p.cells) {
                const Cell &c = G.cells[u];
                if (c.ok && c.kmin >= P.n && double(c.s) < p.smax - 2. * P.h && c.band >= 0) smax_e = std::max(smax_e, double(c.s));
            }
            if (smax_e < -1e29) continue;
            int l_e = -1;
            for (int l = int(layers.size()) - 1; l >= 0; -- l)
                if (layers[l]->print_z - layers[l]->height < smax_e - 1e-6) { l_e = l; break; }
            if (l_e < 0 || l_e >= p.host) continue;
            // A short trip only (default 4 layers): further ahead, the walls beside the top would come along over many
            // layers (Benchy's stern deck: 14 layers, 630 mm2 of hull walls). Such a top splits as before.
            const int jump_max = std::getenv("NPTOP_JUMP_MAX") ? std::atoi(std::getenv("NPTOP_JUMP_MAX")) : 4;
            if (p.host - l_e > jump_max) continue;
            for (int u : p.cells) G.cells[u].jump = l_e;
            for (int u : p.cells) G.cells[u].kmin = 0;
            changed = true;
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np jump: top s %.3f..%.3f host %d -> %d\n", p.smin, p.smax, p.host, l_e);
        }
        if (changed) {
            if (iter == 29) patches.clear();
            continue;
        }
        for (const Patch &p : patches) {
            bool new_band = false;
            for (int u : p.cells) {
                Cell &c = G.cells[u];
                if (! c.ok || c.kmin < P.n)
                    continue;
                changed = true;
                if (double(c.s) < p.smax - 2. * P.h && c.band >= 0) {
                    c.band       = next_band;
                    new_band     = true;
                } else {
                    c.ok  = false;
                    c.why = 7;
                }
            }
            if (new_band)
                ++ next_band;
        }
        if (! changed)
            break;
        if (iter == 29)
            patches.clear();
    }
    if (patches.empty()) { held_islands.clear(); break; }
    if (final_pass) {
        // The tops were found with exactly these caps: keep these islands, each with the top of its host now (an island
        // whose top is gone prints normally; its cap only made that top's clearance stricter).
        for (HeldIsland &h : final_set) {
            h.pid = -1;
            for (size_t pid = 0; pid < patches.size(); ++ pid)
                if (std::abs(patches[pid].host_ref - h.host_ref) < 1e-6 && h.layer <= patches[pid].host) { h.pid = int(pid); break; }
        }
        final_set.erase(std::remove_if(final_set.begin(), final_set.end(), [](const HeldIsland &h) { return h.pid < 0; }), final_set.end());
        held_islands = std::move(final_set);
        break;
    }
    std::vector<HeldIsland> hs = find_held_islands();
    // (order-free: the islands of one layer come in any order)
    size_t sig = hs.size();
    for (const HeldIsland &h : hs) {
        size_t hh = size_t(h.layer) * 131u + h.cols.size() * 1000003u + size_t(patches[h.pid].host_ref * 1000.) * 7919u;
        for (int c : h.cols) hh = hh * 31u + size_t(c);
        sig += hh * 2654435761u;
    }
    if (std::getenv("NPTOP_DEBUG") != nullptr) {
        std::fprintf(stderr, "np hold pass %d: %zu tops, %zu held:", hpass, patches.size(), hs.size());
        for (const HeldIsland &h : hs) std::fprintf(stderr, " L%d/%zu@%.1f", h.layer, h.cols.size(), patches[h.pid].host_ref);
        std::fprintf(stderr, "\n");
    }
    if (hs.empty() && hpass == 0) break;                                            // nothing to hold
    if (hpass > 1 && sig == held_sig) { held_islands = std::move(hs); break; }     // settled: the caps used are these
    // (A partly held piece can reshape the tops a lot -- a rim ring held lets a banded deck become fewer tops -- so the held
    // set gets a few passes to settle before the fallback; pass 5 is then the final one.)
    if (hpass >= 4) {
        // Not settled (fringe pieces move between passes): keep the islands both passes hold, and find the tops once more
        // with exactly their caps.
        final_set.clear();
        for (HeldIsland &h : hs)
            if (std::any_of(prev_held.begin(), prev_held.end(), [&](const HeldIsland &q) { return same_island(h, q); }))
                final_set.push_back(std::move(h));
        // Held layers still run without a gap up to the host (a dropped fringe piece may have sat on one), and a dropped piece
        // prints normally beside the others: settle again.
        settle_held(final_set);
        set_caps(final_set);
        final_pass = true;
        continue;
    }
    prev_held = hs;
    held_sig  = sig;
    set_caps(hs);
    }
    if (std::getenv("NPTOP_DEBUG") != nullptr) {
        std::map<int, int> per_top;
        for (const HeldIsland &h : held_islands) ++ per_top[h.pid];
        std::fprintf(stderr, "np hold-back: %zu held island layers", held_islands.size());
        for (const auto &[pid, n] : per_top) std::fprintf(stderr, ", top %d (host %d): %d", pid, patches[pid].host, n);
        std::fprintf(stderr, "\n");
    }
    if (patches.empty()) {
        skip = dropped_why ? dropped_why : "no top surface is gentle enough";
        return stats;
    }
    // ---- shingled seams. Where two tops at the same height meet (two height bands of one slope), the earlier one hands
    // its upper curved layers over to the later one across a strip: a node at distance d from the later top keeps its
    // layers k < ceil(d / step), the later top prints the rest over it. The layers overlap like roof tiles instead of
    // butting along one line through the whole shell, and the later top's deeper layers no longer ramp away from a
    // full-height shell beside them. A step is the tip face's radius plus a cell: the nozzle printing the later top's
    // layer k at its edge must not have the earlier top's layer k + 1 (one layer higher) under its tip face (with 1.2 mm
    // for 4 layers every handed-over layer collided and went back). The clearance is redone with the strip; a
    // handed-over layer that collides goes back.
    const auto t_patches = std::chrono::steady_clock::now();
    size_t n_shingled = 0;
    std::vector<int> cov_want(NN, -1), kmax_want(NN, P.n); // the strip before the clearance gave layers back (see "print times")
    {
        const double     step   = P.tip_r + G.g;
        const double     kStrip = (P.n - 1) * step;
        const int        R      = int(std::ceil(kStrip / G.g - 1e-9));
        const double     tmax   = std::tan(P.max_angle * M_PI / 180.);
        for (size_t u = 0; u < NN; ++ u) {
            Cell &a = G.cells[u];
            if (! a.ok || a.patch < 0)
                continue;
            const double hra = patches[a.patch].host_ref;
            const int    i = G.ci(a), j = G.cj(a);
            double best = 1e30;
            int    bp   = -1;
            for (int dj = -R; dj <= R; ++ dj)
                for (int di = -R; di <= R; ++ di) {
                    const double d = G.g * std::hypot(double(di), double(dj));
                    if (d > kStrip + 1e-9 || d >= best || ! G.inside(i + di, j + dj))
                        continue;
                    for (int v = G.first(i + di, j + dj); v < G.last(i + di, j + dj); ++ v) {
                        const Cell &b = G.cells[v];
                        // the same surface, continued by a top printed later
                        if (! b.ok || b.patch < 0 || b.patch == a.patch || patches[b.patch].host_ref <= hra + 1e-6 ||
                            std::abs(double(b.s) - double(a.s)) >
                                (P.tilt > 0. ? P.tan_dir(P.max_angle, (b.s >= a.s ? 1. : -1.) * di, (b.s >= a.s ? 1. : -1.) * dj) : tmax) * d + 0.05)
                            continue;
                        best = d;
                        bp   = b.patch;
                    }
                }
            if (bp < 0)
                continue;
            const int kt = std::clamp(int(std::ceil(best / step - 1e-9)), 1, P.n);
            if (kt >= P.n)
                continue;
            cov_of[u] = cov_want[u]  = bp;
            a.kmax    = kmax_want[u] = kt;
            ++ n_shingled;
        }
        if (n_shingled > 0) {
            std::vector<int> kmin0(NN);
            for (size_t u = 0; u < NN; ++ u) kmin0[u] = G.cells[u].kmin;
            // Only the tops on either side of a strip start over (kmin 0); the clearance redoes the hosts whose columns hold
            // one of their nodes and, sweep by sweep, those near what changed (Benchy: 6.4 s -> 1.2 s for all calls).
            {
                std::vector<char> strip_host(patches.size(), 0);
                for (size_t u = 0; u < NN; ++ u)
                    if (cov_of[u] >= 0) { strip_host[size_t(G.cells[u].patch)] = 1; strip_host[size_t(cov_of[u])] = 1; }
                std::vector<int> changed;
                for (size_t u = 0; u < NN; ++ u) {
                    Cell &c = G.cells[u];
                    if (c.ok && c.patch >= 0 && strip_host[size_t(c.patch)]) { c.kmin = 0; changed.push_back(int(u)); }
                }
                clearance(&changed);
            }
            // The strip only ever lowers what stands beside a top, so nothing that cleared before may fail now; if it
            // does anyway, keep the butt seams.
            bool worse = false;
            for (size_t u = 0; u < NN; ++ u) {
                const Cell &c = G.cells[u];
                if (c.ok && c.patch >= 0 && c.kmin >= P.n && kmin0[u] < P.n) worse = true;
            }
            n_shingled = 0;
            for (size_t u = 0; u < NN; ++ u) {
                Cell &c = G.cells[u];
                if (worse) { c.kmin = kmin0[u]; c.kmax = P.n; cov_of[u] = -1; }
                n_shingled += cov_of[u] >= 0;
            }
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np shingle: %zu strip nodes%s\n", n_shingled, worse ? " (reverted: a cell failed)" : "");
        }
    }
    if (std::getenv("NPTOP_DEBUG") != nullptr) {
        size_t n6 = 0; double s6min = 1e9, s6max = -1e9;
        for (const Cell &c : G.cells) if (c.why == 6) { ++ n6; s6min = std::min(s6min, double(c.s)); s6max = std::max(s6max, double(c.s)); }
        std::fprintf(stderr, "np max-height cells %zu s %.3f..%.3f; nodes %zu in %d columns\n", n6, s6min, s6max, NN, G.ncols());
        std::fprintf(stderr, "np analysis ms: grid %.0f patches %.0f shingle %.0f\n", std::chrono::duration<double, std::milli>(t_grid - t_begin).count(),
                     std::chrono::duration<double, std::milli>(t_patches - t_grid).count(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_patches).count());
        std::fprintf(stderr, "np clearance: %zu calls, %zu passes, %.0f ms; grid %d x %d, %zu patches\n", clr_calls, clr_passes, clr_ms, G.nx, G.ny, patches.size());
    }
    // UNLAYERED_MOD: edge depth. The tops and the layers they print at are settled; only how many curved layers each cell takes is
    // looked at again, with every top's own shoulder at the height it is cut to. Taken at full height (as above), it stood in
    // the way of each curved layer under the top one within a tip's reach of the edge: Benchy's rims (1.75 mm across) printed
    // one curved layer over visible planar steps, and the roof's lowest curved layer had no walls round its edge. Done here,
    // not in the search for the tops: there it moved the layers tops print at. A cell never ends up with fewer layers.
    // NPTOP_NO_EDGE_DEPTH=1: off.
    if (P.n > 1 && ! patches.empty() && std::getenv("NPTOP_NO_EDGE_DEPTH") == nullptr) {
        std::vector<int> kmin0(NN), kmax0(NN), cov0 = cov_of, redo;
        for (size_t u = 0; u < NN; ++ u) {
            Cell &c = G.cells[u];
            kmin0[u] = c.kmin;
            kmax0[u] = c.kmax;
            if (c.ok && c.patch >= 0 && c.kmin > 0 && c.kmin < P.n) { c.kmin = 0; redo.push_back(int(u)); }
        }
        own_shoulder = true;
        // UNLAYERED_MOD: staggered tops. The curved layers of a top no longer all print at its host, after the planar layers
        // beside it have reached its highest point: each prints as soon as they reach that layer's own highest point. The wall a
        // rim runs into stood up to a top shell's thickness over the rim's lower layers, which then stopped short of it, one
        // curved layer over planar steps (the ends of Benchy's side rims, the cabin arms against the bow rim). The planar
        // layers that follow always print above the curved layers there already. The top layer stays at the host (held islands
        // and all that follows the top hang on it). Not for a top with a side trip or one carried on under a feature.
        // NPTOP_NO_STAGGER=1: off.
        if (std::getenv("NPTOP_NO_STAGGER") == nullptr) {
            std::vector<char> plain(patches.size(), 1);
            for (size_t pid = 0; pid < patches.size(); ++ pid)
                if (patches[pid].cut_host != patches[pid].host) plain[pid] = 0;
            for (int v : virt_of)
                if (v >= 0 && G.cells[size_t(v)].patch >= 0) plain[size_t(G.cells[size_t(v)].patch)] = 0;
            std::vector<std::vector<int>> st(patches.size());
            bool any_st = false;
            for (size_t pid = 0; pid < patches.size(); ++ pid) {
                // (the tops of one host share one schedule)
                double smax = -1e30;
                bool   ok   = true;
                for (size_t q = 0; q < patches.size(); ++ q)
                    if (patches[q].host_ref == patches[pid].host_ref) { smax = std::max(smax, patches[q].smax); ok = ok && plain[q]; }
                if (! ok) continue;
                std::vector<int> ls(size_t(P.n), patches[pid].host);
                for (int k = P.n - 2; k >= 0; -- k) {
                    const double zk = smax - (P.n - 1 - k) * P.h; // the layer's highest point
                    int l = ls[size_t(k) + 1];
                    // the first layer after which the next planar one passes above it: the walls beside are never ahead of it,
                    // and the planar part under it (up to zk - h / 2) is done
                    while (l > 0 && layers[size_t(l)]->print_z >= zk - 0.01) -- l;
                    ls[size_t(k)] = l;
                }
                any_st = any_st || ls.front() < patches[pid].host;
                st[pid] = std::move(ls);
            }
            if (any_st) stagger = std::move(st);
        }
        // UNLAYERED_MOD: print times. Every cell takes all the curved layers. A curved layer used to print in one go, and wherever a
        // wall beside it stood too high by then (the low part of a slope, for which there is no right moment) the cells took
        // fewer layers, one curved layer over planar steps. Now only the time changes: where curved layer k does not clear when
        // the rest of it prints, its lines print by their height, right after the planar layers that reach them (slots, every
        // other layer). All that is printed then is at most the clearance over them, whatever stands beside them, and the
        // next planar layer passes over them. The lines are those of the whole layer, cut where the time changes.
        // NPTOP_NO_FULL_DEPTH=1: off.
        const bool full_depth = std::getenv("NPTOP_NO_FULL_DEPTH") == nullptr;
        if (full_depth) {
            for (size_t l = 0; l < layers.size(); ++ l)
                if (slots.empty() || l + 1 >= layers.size() || layers[l + 1]->print_z - layers[size_t(slots.back())]->print_z > 2. * P.h + 1e-4)
                    slots.push_back(int(l));
            for (Cell &c : G.cells)
                if (c.ok && c.patch >= 0 && c.kmin < P.n) c.kmin = 0;
            // Pieces of a top's surface that were split off because something beside them stands too high by the time the top
            // prints, and then dropped as too small or too flat for a top of their own (the rim beside Benchy's flag holder, the
            // deck's corners), come back to it: their top curved layer prints by its height as well, before that rises.
            std::vector<char> adopted(NN, 0);
            size_t n_adopted = 0;
            if (std::getenv("NPTOP_NO_ADOPT") == nullptr) {
                const bool adopt7 = std::getenv("NPTOP_NO_ADOPT7") == nullptr; // (what the head would hit later prints before that rises)
                std::vector<int> queue;
                for (size_t u = 0; u < NN; ++ u)
                    if (G.cells[u].ok && G.cells[u].patch >= 0 && G.cells[u].kmin < P.n) queue.push_back(int(u));
                for (size_t at = 0; at < queue.size(); ++ at) {
                    const Cell   c  = G.cells[size_t(queue[at])];
                    Patch       &pa = patches[size_t(c.patch)];
                    const int nb[4][2] = { {1, 0}, {-1, 0}, {0, 1}, {0, -1} };
                    for (const auto &d : nb) {
                        const int a = G.ci(c) + d[0], b = G.cj(c) + d[1];
                        if (! G.inside(a, b)) continue;
                        for (int v = G.first(a, b); v < G.last(a, b); ++ v) {
                            Cell &q = G.cells[size_t(v)];
                            // (a column at the edge with less than the full depth under it, the side leaning out: one column's
                            // width of it, or a narrow ring is left a single column wide and dropped, the flag holder's low side)
                            const bool thin = q.why == 4 && q.s - q.bot >= P.h && ! adopted[size_t(queue[at])];
                            if (! q.hit || q.ok || q.virt || (q.why != 5 && ! thin && ! (adopt7 && q.why == 7)) || double(q.slope) > P.max_angle || virt_of[size_t(q.col)] >= 0 ||
                                std::abs(double(q.s) - double(c.s)) > 1.5 * G.g * std::tan(P.max_angle * M_PI / 180.) + 0.02 ||
                                q.s > pa.smax + 1e-3 || q.s < pa.host_ref - P.max_height + P.T)
                                continue;
                            q.ok = true; q.why = 0; q.patch = c.patch; q.kmin = 0; q.kmax = P.n;
                            pa.cells.push_back(v);
                            pa.smin = std::min(pa.smin, double(q.s));
                            adopted[size_t(v)] = 1;
                            ++ n_adopted;
                            queue.push_back(v);
                        }
                    }
                }
            }
            // A top's part under three columns wide between its edge and another top (the corner a band cuts off along an edge) is
            // narrower than a line and was dropped, a notch in the edge (Benchy's roof beside the chimney): it goes to the top
            // beside it, whose lines print there by their height if they have to.
            size_t n_sliver = 0;
            if (std::getenv("NPTOP_NO_SLIVER") == nullptr) {
                auto near_node = [&](const Cell &c, int di, int dj) -> int {
                    const int a = G.ci(c) + di, b = G.cj(c) + dj;
                    if (! G.inside(a, b)) return -1;
                    for (int v = G.first(a, b); v < G.last(a, b); ++ v) {
                        const Cell &q = G.cells[size_t(v)];
                        if (q.ok && q.patch >= 0 && q.kmin < P.n && std::abs(double(q.s) - double(c.s)) <= G.g * std::hypot(double(di), double(dj)) * std::tan(P.max_angle * M_PI / 180.) * 1.5 + 0.02) return v;
                    }
                    return -1;
                };
                for (int round = 0; round < 4; ++ round) {
                    std::vector<char> wide(NN, 0);
                    for (size_t u = 0; u < NN; ++ u) {
                        const Cell &c = G.cells[u];
                        if (! c.ok || c.patch < 0 || c.kmin >= P.n) continue;
                        int nb9[9], n9 = 0;
                        for (int dj = -1; dj <= 1; ++ dj)
                            for (int di = -1; di <= 1; ++ di) {
                                const int v = di == 0 && dj == 0 ? int(u) : near_node(c, di, dj);
                                if (v >= 0 && G.cells[size_t(v)].patch == c.patch) nb9[n9 ++] = v;
                            }
                        if (n9 == 9) for (int v : nb9) wide[size_t(v)] = 1;
                    }
                    std::vector<std::pair<int, int>> moves;
                    std::set<int> tongues;
                    for (size_t u = 0; u < NN; ++ u) {
                        const Cell &c = G.cells[u];
                        if (! c.ok || c.virt || c.patch < 0 || c.kmin >= P.n || wide[u]) continue;
                        // (only along an edge of the surface: between two tops a thin piece is the seam's own business)
                        bool edge = false;
                        for (int d = 1; d <= 2 && ! edge; ++ d)
                            edge = near_node(c, d, 0) < 0 || near_node(c, -d, 0) < 0 || near_node(c, 0, d) < 0 || near_node(c, 0, -d) < 0;
                        // or a tongue of it between two parts of one other top
                        auto other = [&](int di, int dj) {
                            for (int d = 1; d <= 2; ++ d) {
                                const int v = near_node(c, di * d, dj * d);
                                if (v < 0) return -1;
                                if (G.cells[size_t(v)].patch != c.patch) return G.cells[size_t(v)].patch;
                            }
                            return -1;
                        };
                        auto pinched = [&](int di, int dj) { const int o = other(di, dj); return o >= 0 && o == other(-di, -dj); };
                        const bool tongue = ! edge && (pinched(1, 0) || pinched(0, 1));
                        if (! edge && ! tongue) continue;
                        std::map<int, int> votes;
                        for (int dj = -1; dj <= 1; ++ dj)
                            for (int di = -1; di <= 1; ++ di) {
                                const int v = di == 0 && dj == 0 ? -1 : near_node(c, di, dj);
                                if (v < 0 || ! wide[size_t(v)]) continue;
                                const int q = G.cells[size_t(v)].patch;
                                if (q == c.patch || double(c.s) > patches[size_t(q)].smax + 1e-3 || double(c.s) < patches[size_t(q)].host_ref - P.max_height + P.T) continue;
                                ++ votes[q];
                            }
                        int best = -1, nbest = 1;
                        for (const auto &[q, n] : votes) if (n > nbest) { best = q; nbest = n; }
                        if (best >= 0) { moves.emplace_back(int(u), best); if (tongue) tongues.insert(int(u)); }
                    }
                    // (a tongue of three cells or more: one or two are the steps of a seam)
                    std::set<int> stay, seen;
                    for (int u0 : tongues) {
                        if (seen.count(u0)) continue;
                        std::vector<int> stack{ u0 }, piece;
                        seen.insert(u0);
                        while (! stack.empty()) {
                            const int u = stack.back(); stack.pop_back();
                            piece.push_back(u);
                            static const int nb[4][2] = { {1, 0}, {-1, 0}, {0, 1}, {0, -1} };
                            for (const auto &d : nb)
                                if (const int v = near_node(G.cells[size_t(u)], d[0], d[1]); v >= 0 && tongues.count(v) && seen.insert(v).second) stack.push_back(v);
                        }
                        if (piece.size() < 3) stay.insert(piece.begin(), piece.end());
                    }
                    moves.erase(std::remove_if(moves.begin(), moves.end(), [&stay](const std::pair<int, int> &m) { return stay.count(m.first) > 0; }), moves.end());
                    if (moves.empty()) break;
                    for (const auto &[u, q] : moves) {
                        Cell  &c  = G.cells[size_t(u)];
                        Patch &from = patches[size_t(c.patch)], &to = patches[size_t(q)];
                        from.cells.erase(std::remove(from.cells.begin(), from.cells.end(), u), from.cells.end());
                        to.cells.push_back(u);
                        to.smin = std::min(to.smin, double(c.s));
                        c.patch = q; c.kmin = 0; c.kmax = P.n;
                        cov_want[size_t(u)] = -1; cov_of[size_t(u)] = -1;
                        adopted[size_t(u)] = 1;
                        ++ n_sliver;
                    }
                }
            }
            if (std::getenv("NPTOP_DEBUG") != nullptr) std::fprintf(stderr, "np print times: %zu sliver cells to the top beside them\n", n_sliver);
            // The seams between bands hand over all they were meant to: what went back because a lower layer did not clear clears by
            // its time now. Only where the later top's top layer itself does not clear the node stays with its own top.
            for (size_t u = 0; u < NN; ++ u) {
                Cell &c = G.cells[u];
                if (c.ok && c.patch >= 0 && c.kmin < P.n && cov_want[u] >= 0) { cov_of[u] = cov_want[u]; c.kmax = kmax_want[u]; }
            }
            clearance(nullptr, true);
            bool back = false;
            for (size_t u = 0; u < NN; ++ u)
                if (cov_of[u] >= 0 && ! pass_cov[size_t(P.n) - 1][u]) { cov_of[u] = -1; G.cells[u].kmax = P.n; back = true; }
            if (back) clearance(nullptr, true);
            // and no cell of a top may lose the top layer it had
            bool lost = false;
            for (size_t u = 0; u < NN && ! lost; ++ u) {
                const Cell &c = G.cells[u];
                lost = c.ok && c.patch >= 0 && c.kmin < P.n && cov_of[u] < 0 && ! adopted[u] && ! pass[size_t(P.n) - 1][u];
            }
            if (lost) {
                for (size_t u = 0; u < NN; ++ u) { cov_of[u] = cov0[u]; G.cells[u].kmax = kmax0[u]; }
                clearance(nullptr, true);
            }
            n_shingled = size_t(std::count_if(cov_of.begin(), cov_of.end(), [](int v) { return v >= 0; }));
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np print times: %zu strip nodes%s%s\n", n_shingled, back ? ", some kept by their own top" : "", lost ? " (as before: a top layer would not clear)" : "");
            by_height.assign(size_t(P.n), std::vector<char>(NN, 0));
            // Grown over the cells of the surface within r of one set (up to 45 deg and a bit between the two).
            auto grow = [&](const std::vector<char> &in, double r) {
                std::vector<char> res = in;
                const int R = int(std::floor(r / G.g + 1e-9));
                for (size_t u = 0; u < NN; ++ u) {
                    if (! in[u]) continue;
                    const Cell &c = G.cells[u];
                    for (int dj = -R; dj <= R; ++ dj)
                        for (int di = -R; di <= R; ++ di) {
                            const int a = G.ci(c) + di, b = G.cj(c) + dj;
                            if (di * di + dj * dj > R * R || ! G.inside(a, b)) continue;
                            for (int v = G.first(a, b); v < G.last(a, b); ++ v) {
                                const Cell &q = G.cells[v];
                                if (q.ok && q.patch >= 0 && q.kmin < P.n && std::abs(double(q.s) - double(c.s)) <= G.g * std::hypot(double(di), double(dj)) + 0.1)
                                    res[size_t(v)] = 1;
                            }
                        }
                }
                return res;
            };
            for (size_t u = 0; u < NN; ++ u)
                by_height[size_t(P.n) - 1][u] = adopted[u] && ! pass[size_t(P.n) - 1][u];
            by_height[size_t(P.n) - 1] = grow(by_height[size_t(P.n) - 1], G.g);
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np print times: %zu cells back to their tops, the top layer by height at %zu\n", n_adopted,
                             size_t(std::count(by_height[size_t(P.n) - 1].begin(), by_height[size_t(P.n) - 1].end(), char(1))));
            for (int k = P.n - 2; k >= 0; -- k) {
                std::vector<char> &e = by_height[size_t(k)];
                for (size_t u = 0; u < NN; ++ u) {
                    const Cell &c = G.cells[u];
                    if (! c.ok || c.patch < 0 || c.kmin >= P.n) continue;
                    e[u] = cov_of[u] >= 0 && k >= c.kmax ? ! pass_cov[size_t(k)][u] : ! pass[size_t(k)][u];
                }
                // a cell more all around (the line's own width), and the layer under a piece of layer k + 1 that prints early
                // goes early a tip's reach past it: printed later, it would run into that piece
                e = grow(e, G.g);
                const std::vector<char> over = grow(by_height[size_t(k) + 1], P.tip_r + G.g + kPieceLen);
                for (size_t u = 0; u < NN; ++ u) e[u] |= over[u];
            }
            may_early.assign(size_t(P.n), std::vector<char>(NN, 1));
            for (int k = 1; k < P.n; ++ k) {
                std::vector<char> late(NN, 0);
                for (size_t u = 0; u < NN; ++ u) late[u] = G.cells[u].ok && G.cells[u].patch >= 0 && ! by_height[size_t(k) - 1][u];
                late = grow(late, P.tip_r + G.g);
                for (size_t u = 0; u < NN; ++ u) may_early[size_t(k)][u] = ! late[u];
            }
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                for (int k = 0; k + 1 < P.n; ++ k)
                    std::fprintf(stderr, "np print times: curved layer %d by height at %zu cells\n", k, size_t(std::count(by_height[size_t(k)].begin(), by_height[size_t(k)].end(), char(1))));
        }
        size_t deeper = 0;
        bool   worse  = false;
        if (! redo.empty() && ! full_depth) {
            if (stagger.empty()) clearance(&redo); else clearance(nullptr);
            for (size_t u = 0; u < NN && ! worse; ++ u) {
                const Cell &c = G.cells[u];
                worse = c.ok && c.patch >= 0 && (c.kmin > kmin0[u] || c.kmax > kmax0[u]);
                deeper += c.ok && c.patch >= 0 && c.kmin < kmin0[u];
            }
            if (worse && ! stagger.empty()) {
                // once more with every layer at the host
                stagger.clear();
                for (size_t u = 0; u < NN; ++ u) { G.cells[u].kmin = kmin0[u]; G.cells[u].kmax = kmax0[u]; }
                cov_of = cov0;
                for (int u : redo) G.cells[size_t(u)].kmin = 0;
                clearance(nullptr);
                worse  = false;
                deeper = 0;
                for (size_t u = 0; u < NN && ! worse; ++ u) {
                    const Cell &c = G.cells[u];
                    worse = c.ok && c.patch >= 0 && (c.kmin > kmin0[u] || c.kmax > kmax0[u]);
                    deeper += c.ok && c.patch >= 0 && c.kmin < kmin0[u];
                }
                if (std::getenv("NPTOP_DEBUG") != nullptr) std::fprintf(stderr, "np stagger: off (a cell took fewer)\n");
            }
            if (worse) {
                own_shoulder = false;
                for (size_t u = 0; u < NN; ++ u) { G.cells[u].kmin = kmin0[u]; G.cells[u].kmax = kmax0[u]; }
                cov_of = cov0;
                clearance(nullptr);
            }
        }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            for (size_t pid = 0; pid < stagger.size(); ++ pid)
                if (! stagger[pid].empty()) {
                    std::fprintf(stderr, "np stagger top %zu (host %d): layers", pid, patches[pid].host);
                    for (int l : stagger[pid]) std::fprintf(stderr, " %d", l);
                    std::fprintf(stderr, "\n");
                }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np edge depth: %zu cells take more curved layers%s\n", deeper, worse ? " (reverted: a cell took fewer)" : "");
    }
    // UNLAYERED_MOD: no sliver curved layers. Where only a strip a bead or two wide clears a deeper curved layer (along
    // a rim's inner edge, under the top of a band near its high end), that strip printed as a curved layer of its own:
    // broken loops and gap-fill crumbs (Benchy's bow rim, the layer under the top one). Per top and per layer k below
    // the top one, the cells that print k are opened (radius 0.75 mm: a strip under ~1.5 mm across, too narrow for a
    // loop with room inside, goes; outside the top counts as outside); the strip's cells take one layer fewer and the
    // planar part rises there instead (handed-over seam nodes too, at most up to their kmax). kmin only grows, the
    // clearance is redone for what changed, and if any cell then fails even the top layer, all of it is undone.
    if (P.n > 1 && by_height.empty() && std::getenv("NPTOP_NO_THIN") == nullptr) {
        // Opening radius 0.75 mm (width under ~1.5 mm goes: at 0.5 mm, 1-1.5 mm strips still printed as one loop and
        // gap fill) and minimum island 20 mm2 (UNLAYERED_MOD: was 6: a 1.5 mm x 6 mm piece of a deeper layer where a narrow
        // side deck widens printed as a lone sub-layer, walls and one fill line, under the top layer there and nowhere
        // else along it; Benchy's stern kept one of two mirrored such pieces at 12); NPTOP_THIN_R / NPTOP_THIN_A override
        // them for testing.
        const double thin_r = std::getenv("NPTOP_THIN_R") ? std::atof(std::getenv("NPTOP_THIN_R")) : 0.75;
        const double thin_a = std::getenv("NPTOP_THIN_A") ? std::atof(std::getenv("NPTOP_THIN_A")) : 20.;
        const int r = std::max(1, int(std::ceil(thin_r / G.g - 1e-9)));
        std::vector<int> kmin_before(NN);
        for (size_t u = 0; u < NN; ++ u) kmin_before[u] = G.cells[u].kmin;
        std::vector<int> thin_changed;
        for (size_t pid = 0; pid < patches.size(); ++ pid) {
            const Patch &p = patches[pid];
            int a0 = G.nx, a1 = -1, b0 = G.ny, b1 = -1;
            for (int u : p.cells) {
                const Cell &c = G.cells[u];
                if (! c.ok || c.patch != int(pid)) continue;
                a0 = std::min(a0, G.ci(c)); a1 = std::max(a1, G.ci(c)); b0 = std::min(b0, G.cj(c)); b1 = std::max(b1, G.cj(c));
            }
            if (a1 < a0) continue;
            const int bw = a1 - a0 + 1, bh = b1 - b0 + 1;
            std::vector<int> node(size_t(bw) * bh, -1);
            for (int u : p.cells) {
                const Cell &c = G.cells[u];
                if (! c.ok || c.patch != int(pid)) continue;
                node[size_t(G.cj(c) - b0) * bw + (G.ci(c) - a0)] = u;
            }
            std::vector<char> ero(node.size(), 0);
            for (int k = 0; k + 1 < P.n; ++ k) {
                // layer k is this top's own at a node from kmin up to below kmax (above that a later top prints it)
                auto own_k = [k](const Cell &c) { return c.kmin <= k && k < c.kmax; };
                auto out_k = [&](int x, int y) { // not a cell of this top that clears layer k (off the top counts too)
                    if (x < 0 || y < 0 || x >= bw || y >= bh) return true;
                    const int u = node[size_t(y) * bw + x];
                    return u < 0 || ! own_k(G.cells[u]);
                };
                bool any_in = false;
                for (int y = 0; y < bh; ++ y)
                    for (int x = 0; x < bw; ++ x) {
                        const int u = node[size_t(y) * bw + x];
                        char e = u >= 0 && own_k(G.cells[u]);
                        any_in |= e != 0;
                        for (int dy = -r; e && dy <= r; ++ dy)
                            for (int dx = -r; dx <= r; ++ dx)
                                if (dx * dx + dy * dy <= r * r && out_k(x + dx, y + dy)) { e = 0; break; }
                        ero[size_t(y) * bw + x] = e;
                    }
                if (! any_in) continue;
                // keep: the opening (eroded, grown back).
                std::vector<char> keep(node.size(), 0);
                for (int y = 0; y < bh; ++ y)
                    for (int x = 0; x < bw; ++ x) {
                        const int u = node[size_t(y) * bw + x];
                        if (u < 0 || ! own_k(G.cells[u])) continue;
                        bool kept = false;
                        for (int dy = -r; ! kept && dy <= r; ++ dy)
                            for (int dx = -r; dx <= r; ++ dx) {
                                const int xx = x + dx, yy = y + dy;
                                if (dx * dx + dy * dy <= r * r && xx >= 0 && yy >= 0 && xx < bw && yy < bh && ero[size_t(yy) * bw + xx]) { kept = true; break; }
                            }
                        keep[size_t(y) * bw + x] = kept;
                    }
                // UNLAYERED_MOD: a top that is itself a narrow strip keeps a deeper layer that clears over most of it: there is no
                // wider part for that layer to be a sliver of, and dropping it left one curved layer over planar steps.
                if (std::find(keep.begin(), keep.end(), char(1)) == keep.end()) {
                    size_t n_top = 0, n_k = 0;
                    for (int u : node) if (u >= 0) { ++ n_top; n_k += own_k(G.cells[u]); }
                    if (5 * n_k >= 3 * n_top)
                        for (size_t q = 0; q < node.size(); ++ q) keep[q] = node[q] >= 0 && own_k(G.cells[node[q]]);
                }
                // UNLAYERED_MOD: what the opening only shaved off a piece that stays (its corners: scraps under 0.6 mm2 touching it)
                // stays as well. Without them a deeper layer lost the corners of a roof and ended ragged across a rim.
                // NPTOP_THIN_SCRAP=<mm2>, 0: off.
                {
                    static const double scrap_a = std::getenv("NPTOP_THIN_SCRAP") ? std::atof(std::getenv("NPTOP_THIN_SCRAP")) : 0.6;
                    const size_t max_cells = size_t(std::floor(scrap_a / (G.g * G.g)));
                    std::vector<char> seen(node.size(), 0);
                    std::vector<int>  comp, stack, restore;
                    for (size_t s0 = 0; s0 < node.size(); ++ s0) {
                        if (seen[s0] || keep[s0] || node[s0] < 0 || ! own_k(G.cells[node[s0]])) continue;
                        comp.clear(); stack.assign(1, int(s0)); seen[s0] = 1;
                        bool touches = false;
                        while (! stack.empty()) {
                            const int q = stack.back(); stack.pop_back();
                            comp.push_back(q);
                            const int qx = q % bw, qy = q / bw;
                            const int nb[4][2] = { {qx + 1, qy}, {qx - 1, qy}, {qx, qy + 1}, {qx, qy - 1} };
                            for (const auto &n2 : nb) {
                                if (n2[0] < 0 || n2[1] < 0 || n2[0] >= bw || n2[1] >= bh) continue;
                                const size_t w = size_t(n2[1]) * bw + n2[0];
                                if (keep[w]) { touches = true; continue; }
                                if (! seen[w] && node[w] >= 0 && own_k(G.cells[node[w]])) { seen[w] = 1; stack.push_back(int(w)); }
                            }
                        }
                        if (touches && comp.size() <= max_cells) append(restore, comp);
                    }
                    for (int q : restore) keep[size_t(q)] = 1;
                }
                // UNLAYERED_MOD: along the top's outer rim (cells beside a column with no top surface near theirs), runs of
                // rim cells that print layer k shorter than ~1.5 mm drop it (an opening of the rim run, radius 0.75 mm): a
                // deeper layer reaches the outline along a stretch or not at all. A top's edge at a small angle to the grid crosses its rounded rim one column deeper every
                // few mm (Benchy's roof: every 4 mm), the rim cells cleared a deep layer in alternate runs of 2-3, and the
                // layer reached the outline in 1 mm tongues, each with a short edge loop. NPTOP_NO_RIM_RUNS=1: off.
                if (std::getenv("NPTOP_NO_RIM_RUNS") == nullptr) {
                    auto is_rim = [&](int x, int y) {
                        const int u = node[size_t(y) * bw + x];
                        if (u < 0) return false;
                        const Cell &c  = G.cells[u];
                        const int   ci = G.ci(c), cj = G.cj(c);
                        const int nb[4][2] = { {1, 0}, {-1, 0}, {0, 1}, {0, -1} };
                        for (const auto &d : nb) {
                            const int qa = ci + d[0], qb = cj + d[1];
                            if (! G.inside(qa, qb)) return true;
                            bool near = false;
                            for (int v = G.first(qa, qb); v < G.last(qa, qb) && ! near; ++ v)
                                near = G.cells[v].ok && std::abs(G.cells[v].s - c.s) < 1.f;
                            if (! near) return true;
                        }
                        return false;
                    };
                    std::vector<char> rim(node.size(), 0);
                    for (int y = 0; y < bh; ++ y)
                        for (int x = 0; x < bw; ++ x) rim[size_t(y) * bw + x] = is_rim(x, y);
                    const int rr = std::max(1, int(std::ceil(0.75 / G.g - 1e-9)));
                    auto disk = [&](int x, int y, const std::function<bool(size_t)> &f) { // f over the rim cells within rr
                        for (int dy = -rr; dy <= rr; ++ dy)
                            for (int dx = -rr; dx <= rr; ++ dx) {
                                const int xx = x + dx, yy = y + dy;
                                if (dx * dx + dy * dy > rr * rr || xx < 0 || yy < 0 || xx >= bw || yy >= bh) continue;
                                const size_t w = size_t(yy) * bw + xx;
                                if (rim[w] && ! f(w)) return false;
                            }
                        return true;
                    };
                    // rim cells whose whole rim neighbourhood prints k (eroded), then grown back along the rim
                    std::vector<char> rim_ero(node.size(), 0);
                    for (int y = 0; y < bh; ++ y)
                        for (int x = 0; x < bw; ++ x) {
                            const size_t q = size_t(y) * bw + x;
                            if (rim[q] && own_k(G.cells[node[q]]))
                                rim_ero[q] = disk(x, y, [&](size_t w) { return own_k(G.cells[node[w]]); });
                        }
                    for (int y = 0; y < bh; ++ y)
                        for (int x = 0; x < bw; ++ x) {
                            const size_t q = size_t(y) * bw + x;
                            if (! keep[q] || ! rim[q]) continue;
                            keep[q] = ! disk(x, y, [&](size_t w) { return ! rim_ero[w]; });
                        }
                }
                // Pieces left under the minimum go too: an island a few beads across printed as crumbs all the same.
                {
                    // (UNLAYERED_MOD: or a third of the top, if that is less: a small top is not left with one curved layer over planar
                    // steps because all of it is under the minimum, Benchy's cabin arms, 20 mm2)
                    const size_t n_top     = size_t(std::count_if(node.begin(), node.end(), [](int u) { return u >= 0; }));
                    const size_t min_cells = std::min(size_t(std::ceil(thin_a / (G.g * G.g))), n_top / 3);
                    std::vector<char> seen(node.size(), 0);
                    std::vector<int>  comp, stack;
                    for (size_t s0 = 0; s0 < node.size(); ++ s0) {
                        if (! keep[s0] || seen[s0]) continue;
                        comp.clear(); stack.assign(1, int(s0)); seen[s0] = 1;
                        while (! stack.empty()) {
                            const int q = stack.back(); stack.pop_back();
                            comp.push_back(q);
                            const int qx = q % bw, qy = q / bw;
                            const int nb[4][2] = { {qx + 1, qy}, {qx - 1, qy}, {qx, qy + 1}, {qx, qy - 1} };
                            for (const auto &n2 : nb) {
                                if (n2[0] < 0 || n2[1] < 0 || n2[0] >= bw || n2[1] >= bh) continue;
                                const size_t w = size_t(n2[1]) * bw + n2[0];
                                if (keep[w] && ! seen[w]) { seen[w] = 1; stack.push_back(int(w)); }
                            }
                        }
                        if (comp.size() < min_cells)
                            for (int q : comp) keep[size_t(q)] = 0;
                    }
                }
                for (size_t q = 0; q < node.size(); ++ q) {
                    const int u = node[q];
                    // k + 1 <= kmax: on a handed-over node the planar part then rises at most to where the later
                    // top's first layer there starts.
                    if (u < 0 || ! own_k(G.cells[u]) || keep[q]) continue;
                    G.cells[u].kmin = k + 1;
                    thin_changed.push_back(u);
                }
            }
        }
        if (! thin_changed.empty()) {
            sort_remove_duplicates(thin_changed);
            clearance(&thin_changed);
            bool worse = false;
            for (size_t u = 0; u < NN && ! worse; ++ u) {
                const Cell &c = G.cells[u];
                worse = c.ok && c.patch >= 0 && c.kmin >= P.n && kmin_before[u] < P.n;
            }
            if (worse)
                for (size_t u = 0; u < NN; ++ u) G.cells[u].kmin = kmin_before[u];
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np thin layers: %zu cells take fewer curved layers%s\n", thin_changed.size(), worse ? " (reverted: a cell failed)" : "");
        }
    }
    if (const char *kp = std::getenv("NPTOP_DEBUG_KMIN")) {
        // One line per curved node: x y s kmin patch cov_of (slice frame, mm).
        if (FILE *f = std::fopen(kp, "w")) {
            for (size_t u = 0; u < NN; ++ u) {
                const Cell &c = G.cells[u];
                if (c.ok && c.patch >= 0)
                    std::fprintf(f, "%.3f %.3f %.3f %d %d %d\n", G.cx(G.ci(c)), G.cy(G.cj(c)), c.s, c.kmin, c.patch, cov_of[u]);
            }
            std::fclose(f);
        }
    }
    for (Cell &c : G.cells) {
        c.kclip = c.kmin;
        if (! c.ok)
            continue;
        const int a = G.ci(c), b = G.cj(c);
        for (int dj = -1; dj <= 1; ++ dj)
            for (int di = -1; di <= 1; ++ di) {
                if (! G.inside(a + di, b + dj))
                    continue;
                for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                    const Cell &q = G.cells[v];
                    if (q.ok && q.patch == c.patch)
                        c.kclip = std::min(c.kclip, q.kmin);
                }
            }
    }
    // A patch whose surface has another top over it somewhere (a deck under a roof): its shell lifts to its own surface,
    // not to the topmost one.
    std::vector<char> patch_lower(patches.size(), 0);
    for (const Patch &p : patches)
        for (int u : p.cells)
            if (G.cells[u].level > 0) { patch_lower[&p - patches.data()] = 1; break; }

    // ---- footprints
    // UNLAYERED_MOD: (nonplanar_smooth_boundaries) the slope of a locally smoothed surface per node: the mean of the nodes of
    // the same surface (within 0.5 mm in Z) over a 7x7 window (about 1.5 mm), binomial weights. A coarse mesh's facets
    // step in slope from one to the next, and the raster samples them per cell: the limit traced on the raw slopes zigzags.
    std::vector<float> slope_sm;
    if (P.smooth_bounds) {
        static const float kw7[7] = { 1.f, 6.f, 15.f, 20.f, 15.f, 6.f, 1.f };
        slope_sm.assign(G.cells.size(), 90.f);
        for (int j = 0; j < G.ny; ++ j)
            for (int i = 0; i < G.nx; ++ i)
                for (int u = G.first(i, j); u < G.last(i, j); ++ u) {
                    const Cell &c = G.cells[u];
                    if (! c.hit) continue;
                    double sw = 0, sv = 0;
                    for (int dj = -3; dj <= 3; ++ dj)
                        for (int di = -3; di <= 3; ++ di) {
                            if (! G.inside(i + di, j + dj)) continue;
                            int best = -1;
                            float bd = 0.5f;
                            for (int v = G.first(i + di, j + dj); v < G.last(i + di, j + dj); ++ v)
                                if (G.cells[v].hit && std::abs(G.cells[v].s - c.s) < bd) { bd = std::abs(G.cells[v].s - c.s); best = v; }
                            if (best < 0) continue;
                            const double w = double(kw7[di + 3]) * kw7[dj + 3];
                            sw += w;
                            sv += w * G.cells[best].slope;
                        }
                    slope_sm[u] = sw > 0 ? float(sv / sw) : c.slope;
                }
    }
    std::vector<double> slice_zs;
    for (const Layer *l : layers) slice_zs.push_back(l->slice_z);
    for (Patch &p : patches) {
        const int pid = int(&p - patches.data());
        // The outline under the patch: the lslices of the lowest layer the patch touches.
        const double zbot = p.smin - P.T + 0.5 * P.h;
        int lb = 0;
        while (lb < int(layers.size()) - 1 && layers[lb]->print_z <= zbot) ++ lb;
        // The cell raster is a staircase; its 0.25 mm steps showed as jogs in every wall loop (reported: "the loops
        // step at the seam", where the flattest point of a loop is such a step). Simplified to straight edges,
        // and pinholes left by the raster are closed.
        // UNLAYERED_MOD: the cell outlines are now traced at sub-cell resolution (cells_to_expolygons_smooth), so this only
        // drops near-collinear vertices; the old 0.6 g tolerance, under the raster step, turned diagonal stairs into a sawtooth.
        auto smooth = [&G](const ExPolygons &in) {
            ExPolygons out = expolygons_simplify(in, scale_(std::min(0.03, 0.12 * G.g)));
            for (ExPolygon &ex : out)
                ex.holes.erase(std::remove_if(ex.holes.begin(), ex.holes.end(),
                                              [&G](const Polygon &h) { return std::abs(h.area()) < sqr(scale_(2. * G.g)); }),
                               ex.holes.end());
            return out;
        };
        const ExPolygons tiles = smooth(cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; }));
        // The real outline of the top (0.1.9, thin tops): a column under a top is solid from its span's bottom up to S,
        // so near its edge the top lies inside the slice of the highest layer under S there. The lowest layer's
        // outline alone let a top that narrows upward (a bow tip) overhang its own wall.
        ExPolygons real;
        // The outline the cell raster grows out to: the slices of those same layers. The lowest layer's (lb) is narrower
        // than the top where the side flares out (a bow): the footprint stopped 0.25 mm short of the rim there, and the
        // planar top under the gap showed 0.2-0.4 mm low.
        ExPolygons outline;
        ExPolygons allow_ok; // where the slope is within max_angle (within the slices): a notch may be filled there
        ExPolygons core_ok;  // where it is within max_angle - flex_angle: the smoothing may not leave that planar
        ExPolygons iso_ok;   // the facets within max_angle, projected (nonplanar_smooth_boundaries)
        {
            std::vector<int> lay(G.cells.size(), -1);
            std::vector<int> used;
            for (int u : p.cells) {
                const int L = int(std::upper_bound(slice_zs.begin(), slice_zs.end(), double(G.cells[u].s) - 1e-3) - slice_zs.begin()) - 1;
                lay[u] = std::max(0, L);
                used.push_back(lay[u]);
            }
            sort_remove_duplicates(used);
            // UNLAYERED_MOD: the real outline from the mesh cut at fine levels (a quarter layer), not from the layers' slices.
            // Each cell took the slice of the highest layer under its S, so along a rim that rises or falls through the
            // layers the outline jumped by a layer's worth of flare at every hand-over (Benchy's bow: the flared hull moved
            // it 0.1-0.3 mm), and the hand-over line itself followed the cell squares: the rim's loops came out jagged.
            // Each cell now takes the cut just under its own S, the zones are traced at sub-cell resolution, and the
            // cuts are kept within the layers' slices (cut planes, and what the planar layers really print).
            // (the layer over each one too: a cut a quarter layer under S on a flared side is wider than the layer under it,
            // and growing the cells only out to that layer brought the step back at the top of the rim)
            ExPolygons clip_ol;
            for (int L : used) {
                append(clip_ol, layers[L]->lslices);
                if (L + 1 < int(layers.size())) append(clip_ol, layers[L + 1]->lslices);
            }
            // UNLAYERED_MOD: next to a lower top of the same surface, that one's lowest layer as well: the edge they share runs on
            // (cut at its own layers only, a band higher up stopped 0.2 mm short of the rounded edge its neighbours reached:
            // a step in the edge of Benchy's roof at either end of it)
            if (! by_height.empty() && ! used.empty()) {
                int Lmin = int(layers.size());
                for (int L : used) Lmin = std::min(Lmin, int(L));
                bool lower = false;
                for (int u : p.cells) {
                    const Cell &c = G.cells[size_t(u)];
                    const int a = G.ci(c), b = G.cj(c);
                    static const int nb[4][2] = { {1, 0}, {-1, 0}, {0, 1}, {0, -1} };
                    for (const auto &d : nb) {
                        if (lower || ! G.inside(a + d[0], b + d[1])) continue;
                        for (int v = G.first(a + d[0], b + d[1]); v < G.last(a + d[0], b + d[1]); ++ v) {
                            const Cell &q = G.cells[size_t(v)];
                            lower |= q.ok && q.patch >= 0 && q.patch != pid && std::abs(q.s - c.s) < 0.2f && patches[size_t(q.patch)].smin < p.smin - 0.02;
                        }
                    }
                    if (lower) break;
                }
                if (lower && Lmin > 0) append(clip_ol, layers[size_t(Lmin - 1)]->lslices);
            }
            clip_ol = union_ex(clip_ol);
            outline = clip_ol;
            // UNLAYERED_MOD: the real outline is the top surface itself: the mesh's facets that are gentle enough for a
            // curved layer, at this top's height, projected onto the plate. No grid and no cut levels: a union of cuts at
            // fine levels (each taking over 0.5 mm along a rising rim) left a scallop at every hand-over, the rim's loops
            // a smoothed zigzag instead of an arc; the cells' edge against the steep side stepped with the raster.
            // The cells (grown 2 g) only say which part of the projection is this top's.
            const double to_prt = zmin - surf.ground; // mesh (slice) frame -> print frame
            BoundingBox  pbb;
            for (int u : p.cells) {
                const Cell &c = G.cells[u];
                pbb.merge(Point::new_scale(G.cx(G.ci(c)), G.cy(G.cj(c))));
            }
            pbb.offset(coord_t(scale_(3. * G.g)));
            Polygons tris, tris_allow, tris_core, tris_iso;
            for (const auto &f : its.indices) {
                const Vec3f &a = its.vertices[f(0)], &b = its.vertices[f(1)], &c = its.vertices[f(2)];
                const Vec3d  n = (b - a).cross(c - a).cast<double>();
                // Up to 60 deg, not the max angle: the projection is only the edge against the sides (walls stand at 70-90 deg).
                // At the max angle a coarse mesh's big facets just over it punched triangular holes into a deck and cut a
                // bow tip off its rim; which part is a curved top stays the cells' call (the zone below).
                if (n.z() <= 0. || slope_deg(n, P.up) > std::max(60., P.max_angle))
                    continue;
                const double zlo = std::min({ a.z(), b.z(), c.z() }) + to_prt, zhi = std::max({ a.z(), b.z(), c.z() }) + to_prt;
                if (zhi < p.smin - 0.5 || zlo > p.smax + 0.5)
                    continue;
                Polygon t{ Point::new_scale(a.x(), a.y()), Point::new_scale(b.x(), b.y()), Point::new_scale(c.x(), c.y()) };
                const BoundingBox tb = get_extents(t);
                if (! pbb.overlap(tb) || t.area() <= 0.)
                    continue;
                // the facets within the max angle, exactly: where the slope ends a top, its edge runs along the mesh's own
                // edges (a fillet's facet rows), not along the cells that sampled them
                if (P.smooth_bounds && slope_deg(n, P.up) <= P.max_angle) tris_iso.push_back(t);
                if (! P.smooth_bounds) {
                    const double sl = slope_deg(n, P.up);
                    if (sl <= P.max_angle) tris_allow.push_back(t);
                    if (sl <= P.max_angle - P.flex_angle) tris_core.push_back(t);
                }
                tris.emplace_back(std::move(t));
            }
            // (closed at 0.3 mm: a sliver facet a touch steeper, long and thin in a fan of facets, is no edge; the cells never
            // even sampled it)
            if (! tris_iso.empty())
                iso_ok = intersection_ex(closing_ex(tris_iso, float(scale_(0.3))), clip_ol);
            if (P.smooth_bounds) {
                // the contours of the smoothed slope, among the nodes at this top's height
                const double lo = p.smin - 1., hi = p.smax + 1.;
                const auto near_top = [lo, hi](const Cell &c) { return c.hit && c.s >= lo && c.s <= hi; };
                const std::function<float(const Cell &)> sv = [&slope_sm, &G](const Cell &c) { return slope_sm[size_t(&c - G.cells.data())]; };
                allow_ok = intersection_ex(cells_to_expolygons_smooth(G, near_top, 0, 0, -1, -1, &sv, float(P.max_angle)), clip_ol);
                core_ok  = P.flex_angle > 0. ?
                    intersection_ex(cells_to_expolygons_smooth(G, near_top, 0, 0, -1, -1, &sv, float(P.max_angle - P.flex_angle)), clip_ol) : allow_ok;
            } else {
                if (! tris_allow.empty()) allow_ok = intersection_ex(closing_ex(tris_allow, 1000.f), clip_ol);
                core_ok = P.flex_angle > 0. ? (tris_core.empty() ? ExPolygons() : intersection_ex(closing_ex(tris_core, 1000.f), clip_ol)) : allow_ok;
            }
            if (! tris.empty()) {
                // A micron's closing fuses the shared edges of neighbouring facets.
                ExPolygons top_proj = closing_ex(tris, 1000.f);
                // np_underfill: the top carried on under a feature has no facets of its own there (the mesh has the
                // feature's): its carried-on columns are top surface too
                {
                    const ExPolygons va = cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.virt && c.ok && c.patch == pid; });
                    if (! va.empty()) top_proj = union_ex(top_proj, offset_ex(va, float(scale_(G.g))));
                }
                const ExPolygons zone     = offset_ex(cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; }),
                                                      float(scale_(2. * G.g)));
                real = intersection_ex(intersection_ex(zone, top_proj), clip_ol);
                // Grow the cells out to the top's true edge, never into the parts of the projection this top does not own.
                outline = intersection_ex(top_proj, clip_ol);
            }
            // A cut that failed (an open mesh) must not cost the top its outline: the old per-layer outline then.
            if (real.empty())
                for (int L : used) {
                    const ExPolygons tl = cells_to_expolygons(G, [&](const Cell &c) { return c.patch == pid && c.ok && lay[&c - G.cells.data()] == L; });
                    append(real, intersection_ex(offset_ex(tl, float(scale_(2. * G.g))), layers[L]->lslices));
                }
            real = union_ex(real);
        }
        p.real      = real;
        static const int fp_dbg = std::getenv("NPTOP_DEBUG_FP_STEPS") ? std::atoi(std::getenv("NPTOP_DEBUG_FP_STEPS")) : -1;
        auto fpa = [](const ExPolygons &e) { double a = 0; for (const ExPolygon &x : e) a += x.area(); return a * SCALING_FACTOR * SCALING_FACTOR; };
        if (pid == fp_dbg)
            std::fprintf(stderr, "npfp %d: tiles %.2f outline %.2f real %.2f reach %.2f\n", pid, fpa(tiles), fpa(outline), fpa(real), fpa(intersection_ex(reach_outline(tiles, outline, 1.5 * G.g), real)));
        p.footprint = smooth(opening_ex(intersection_ex(reach_outline(tiles, outline, 1.5 * G.g), real), float(scale_(0.5 * G.g))));
        if (pid == fp_dbg) std::fprintf(stderr, "npfp %d: after open %.2f\n", pid, fpa(p.footprint));
        // Never over the cells of another top at about the same height (the next height band along a rim): growing to
        // the outline ran 0.4 mm along the rim's edges into the band printed before, 0.22 mm into it (0.1.9).
        {
            const double lo = p.smin - 1., hi = p.smax + 1.;
            const ExPolygons others = cells_to_expolygons_smooth(G, [pid, lo, hi](const Cell &c) { return c.ok && c.patch >= 0 && c.patch != pid && c.s >= lo && c.s <= hi; });
            if (! others.empty())
                p.footprint = diff_ex(p.footprint, others);
        if (pid == fp_dbg) std::fprintf(stderr, "npfp %d: after others %.2f\n", pid, fpa(p.footprint));
            // UNLAYERED_MOD: the edge between the curved top and the planar layers as one smooth line (nonplanar_flex_angle,
            // nonplanar_smooth_boundaries). The cells are a 0.25 mm raster with its defects: a pinhole where one facet was a
            // touch too steep, a notch where a few columns fell to a speck of a top too small to keep, a spur along a
            // staircase. Every wall loop around the top and every planar wall against it traced them (Benchy's bow deck:
            // notches 0.5-1 mm deep along the hull, a solid infill squiggle at its tip). Closed at a bead and a half where
            // the slope is within the max angle (never another top's cells nor a cell the head cannot reach), then opened
            // at about a bead, but only where the slope is over max - flex: what is gentler stays curved. The edge is never
            // steeper than the max angle. The curved paths take their Z from the mesh, so a filled notch prints on the real
            // surface. NPTOP_FP_CLOSE / NPTOP_FP_OPEN (mm) override the radii.
            const double r_close = std::getenv("NPTOP_FP_CLOSE") ? std::atof(std::getenv("NPTOP_FP_CLOSE")) : 0.75;
            const double r_open  = std::getenv("NPTOP_FP_OPEN") ? std::atof(std::getenv("NPTOP_FP_OPEN")) : 0.5;
            if ((P.smooth_bounds || P.flex_angle > 0.) && ! allow_ok.empty()) {
                const ExPolygons blocked = union_ex(others, cells_to_expolygons_smooth(G, [](const Cell &c) { return c.why == 7; }));
                ExPolygons fp = p.footprint;
                if (P.smooth_bounds && ! iso_ok.empty()) {
                    // UNLAYERED_MOD: where the slope ends the top (a fillet rising into a wall, Benchy's deck against the hull),
                    // the edge is the edge of the facets within the max angle: grown out to it (up to 1 mm, never into another
                    // top or a cell the head cannot reach). Deck loops 0.031 -> 0.019 mm. Tested cell by cell, the edge followed the
                    // facets through the 0.25 mm grid and wobbled 0.03-0.05 mm (a finer grid did not help: 0.036 -> 0.033 mm).
                    const double r_grow = std::getenv("NPTOP_FP_GROW") ? std::atof(std::getenv("NPTOP_FP_GROW")) : 1.0;
                    // (a lone cell the head would hit, one sample on a straight edge, does not hold it back: only a run of them)
                    // Only into what the slope alone kept out: never another top (at any height), nor a cell out for another
                    // reason (a cut face, too thin, too deep, the foot of a cliff); grown there, the cabin front's strip ran
                    // spurs past its ends and the planar layers under it got walled islands.
                    ExPolygons blocked_grow = others;
                    append(blocked_grow, cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch >= 0 && c.patch != pid; }));
                    append(blocked_grow, cells_to_expolygons_smooth(G, [](const Cell &c) { return ! c.ok && (c.why == 2 || c.why == 4 || c.why == 6 || c.why == 8); }));
                    append(blocked_grow, opening_ex(cells_to_expolygons_smooth(G, [](const Cell &c) { return c.why == 7; }), float(scale_(0.2))));
                    blocked_grow = union_ex(blocked_grow);
                    // (what grows must be a bead wide: a wedge along the facets past a top's end was a tail of specks)
                    if (r_grow > 0.)
                        fp = union_ex(fp, opening_ex(union_ex(fp, diff_ex(intersection_ex(intersection_ex(offset_ex(fp, float(scale_(r_grow))), iso_ok), outline), blocked_grow)),
                                                     float(scale_(0.4))));
                    // (not trimmed back to it: on a smoothly curving top the slope crosses the limit across many facets, and the
                    // facets' edges made a sawtooth there, Benchy's roof 0.016 -> 0.025 mm; grown only, 0.011 mm)
                    if (std::getenv("NPTOP_ISO_TRIM") != nullptr)
                        fp = intersection_ex(fp, iso_ok);
                }
                if (r_close > 0.)
                    fp = union_ex(fp, diff_ex(intersection_ex(closing_ex(fp, float(scale_(r_close))), allow_ok), blocked));
                if (r_open > 0.)
                    fp = union_ex(opening_ex(fp, float(scale_(r_open))), intersection_ex(fp, core_ok));
                fp = smooth(fp);
                // (a top too thin to survive the opening keeps its own outline)
                // UNLAYERED_MOD: and so does each part of it the opening would take to under half its area: a narrow ring (Benchy's
                // stern tube, a rim 0.5-0.75 mm wide) went from 6 mm2 to a 0.1 mm2 speck in one orientation of the model, and its
                // curved top was lost, while the same ring turned 90 degrees kept all of it.
                if (! fp.empty() && std::getenv("NPTOP_NO_FP_KEEP") == nullptr) {
                    ExPolygons keep_parts;
                    for (const ExPolygon &part : p.footprint) {
                        const double a0 = std::abs(part.area());
                        double a1 = 0.;
                        for (const ExPolygon &x : intersection_ex(fp, ExPolygons{ part })) a1 += std::abs(x.area());
                        if (a1 < 0.5 * a0) keep_parts.push_back(part);
                    }
                    if (! keep_parts.empty())
                        fp = union_ex(diff_ex(fp, offset_ex(keep_parts, float(scale_(0.01)))), keep_parts);
                }
                if (! fp.empty()) p.footprint = std::move(fp);
            }
        }
        if (pid == fp_dbg) std::fprintf(stderr, "npfp %d: after flex %.2f\n", pid, fpa(p.footprint));
        if (P.smooth_bounds && std::getenv("NPTOP_NO_SHARPEN") == nullptr) {
            const ExPolygons keep = offset_ex(cells_to_expolygons(G, [pid](const Cell &c) { return c.ok && c.patch >= 0 && c.patch != pid; }), float(scale_(1.)));
            ExPolygons sh = sharpen_corners(p.footprint, keep);
            if (! sh.empty()) p.footprint = std::move(sh);
        }
        if (pid == fp_dbg) std::fprintf(stderr, "npfp %d: after sharpen %.2f\n", pid, fpa(p.footprint));
        // UNLAYERED_MOD: full depth: where the top ends at cells the head cannot reach (beside something taller), its edge followed
        // their 0.25 mm squares; smoothed there, the outline along the model's side stays.
        if (! by_height.empty() && std::getenv("NPTOP_NO_BLOCK_SMOOTH") == nullptr && ! p.footprint.empty()) {
            const ExPolygons out_of_reach = cells_to_expolygons_smooth(G, [&p](const Cell &c) { return ! c.ok && c.why == 7 && c.s > p.smin - 1. && c.s < p.smax + 1.; });
            if (! out_of_reach.empty()) {
                const ExPolygons near = offset_ex(out_of_reach, float(scale_(0.6)));
                if (! intersection_ex(near, p.footprint).empty()) {
                    const AABBTreeLines::LinesDistancer<Line> fd(to_lines(outline));
                    const ExPolygons sm = intersection_ex(smooth_free_edges(p.footprint, fd, 0.5), union_ex(outline, p.footprint));
                    ExPolygons mix = diff_ex(p.footprint, near);
                    append(mix, intersection_ex(sm, near));
                    mix = smooth(opening_ex(closing_ex(mix, float(scale_(0.02))), float(scale_(0.2))));
                    if (! mix.empty()) p.footprint = std::move(mix);
                }
            }
        }
        p.layer_footprint.assign(P.n, ExPolygons());
        for (int k = 0; k < P.n; ++ k) {
            // The ramp's steps outlined along the kmin field's own contour (k + 0.5), not the zigzag edge of the cell mask.
            // UNLAYERED_MOD: a steep rim cell (on the top only because it is on the outline: the rounded edge into the side
            // wall) takes the depth the planar cut gives it (kclip, the shallowest of its neighbours): its own kmin flickered
            // 0-2 from cell to cell along Benchy's roof edge, every curved layer under the top one stopped 0.5-1 mm short of
            // the edge in a scalloped line, and its wall loops came out as a row of bumps. NPTOP_RIM_KMIN=1: kmin as is.
            static const bool rim_kmin = std::getenv("NPTOP_RIM_KMIN") != nullptr;
            const std::function<float(const Cell &)> kval = [&P](const Cell &c) {
                return float(! rim_kmin && double(c.slope) > P.max_angle ? std::min(c.kmin, c.kclip) : c.kmin);
            };
            const ExPolygons tk = smooth(intersection_ex(
                cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; }, 0, 0, -1, -1, &kval, float(k) + 0.5f),
                offset_ex(tiles, float(scale_(0.5 * G.g)))));
            // (full depth: every curved layer covers what the top one covers, also where that one grew past its cells; the layers
            // under it stopped at the cells there and the top one bridged an empty pocket, beside Benchy's flag holder)
            p.layer_footprint[k] = k == P.n - 1 || ! by_height.empty() ? p.footprint :
                smooth(opening_ex(intersection_ex(reach_outline(tk, outline, 1.5 * G.g), p.footprint), float(scale_(0.5 * G.g))));
        }
        if (const char *probe = std::getenv("NPTOP_PROBE")) {
            double px = 0, py = 0;
            if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
                const Point pp = Point::new_scale(px, py);
                auto in = [&pp](const ExPolygons &e) { for (const ExPolygon &x : e) if (x.contains(pp)) return 1; return 0; };
                auto dist = [&pp](const ExPolygons &e) {
                    double d = 1e9;
                    for (const ExPolygon &x : e) for (const Line &l : x.lines()) d = std::min(d, l.distance_to(pp));
                    return unscale<double>(d);
                };
                if (dist(tiles) < 2.)
                    std::fprintf(stderr, "np probe fp patch %d: tiles %d (%.3f) real %d (%.3f) lslices[lb %d] %d (%.3f) footprint %d (%.3f)\n", pid,
                                 in(tiles), dist(tiles), in(real), dist(real), lb, in(layers[lb]->lslices), dist(layers[lb]->lslices), in(p.footprint), dist(p.footprint));
            }
        }
        if (const char *dp = std::getenv("NPTOP_DEBUG_FP")) {
            static std::mutex fmx;
            std::lock_guard<std::mutex> lk(fmx);
            if (FILE *f = std::fopen(dp, "a")) {
                auto dump = [&](const char *kind, const ExPolygons &ee) {
                    for (const ExPolygon &e : ee) {
                        std::fprintf(f, "%s %d", kind, pid);
                        for (const Point &pt : e.contour.points) std::fprintf(f, " %.4f,%.4f", unscale<double>(pt.x()), unscale<double>(pt.y()));
                        std::fprintf(f, "\n");
                    }
                };
                dump("tiles", tiles); dump("real", real); dump("outline", outline); dump("footprint", p.footprint); dump("iso", iso_ok);
                std::fclose(f);
            }
        }
        p.fp0       = p.footprint;
        // UNLAYERED_MOD: run-out. Where the surface turns down too steeply for a curved layer, the top ended at once, a full T
        // high, and what the planar layers had left outside it up to the model's side was a strip narrower than a wall: dropped
        // (a groove across Benchy's cabin arms where they level off) or walled on both sides of nothing. Now every curved
        // layer carries on past the edge, at the top's own slope, until it meets the model's side (within half a layer, like
        // any step): the lower the layer the farther. The planar layers there are cut to the same depth as under the top.
        // NPTOP_NO_RUNOUT=1: off.
        if (P.n > 1 && std::getenv("NPTOP_NO_RUNOUT") == nullptr) {
            const double tmax = std::tan(P.max_angle * M_PI / 180.), dmax = 1.25;
            const int    R    = int(std::ceil(dmax / G.g));
            static const double run_cos = std::getenv("NPTOP_RUNOUT_COS") ? std::atof(std::getenv("NPTOP_RUNOUT_COS")) : 0.9; // (about 25 deg to either side of straight down)
            std::vector<float> plane(NN, 1e30f); // the top carried on over the columns beside it
            std::vector<Vec2f> down; // and which way is down there
            for (int u : p.cells) {
                const Cell &c = G.cells[size_t(u)];
                if (! c.ok || c.patch != pid) continue;
                plane[size_t(u)] = c.s;
            }
            {
                std::vector<float> dist(NN, 1e30f);
                down.assign(NN, Vec2f::Zero());
                for (int u : p.cells) {
                    const Cell &c = G.cells[size_t(u)];
                    if (! c.ok || c.patch != pid) continue;
                    const int a = G.ci(c), b = G.cj(c);
                    // Which way the top falls here. Along a side that climbs with the top, the top's own outline is the edge: it
                    // runs out downhill only (a corner of Benchy's deck took its climbing side along and was dropped for it).
                    // (a plane through the gentle cells around it: at a corner they lie to one side, and a cell on the rounded edge
                    // itself says which way the side falls, not the top)
                    double gx = 0., gy = 0.;
                    {
                        double n = 0., mx = 0., my = 0., ms = 0., xx = 0., yy = 0., xy = 0., xs = 0., ys = 0.;
                        for (int dj = -3; dj <= 3; ++ dj)
                            for (int di = -3; di <= 3; ++ di) {
                                if (! G.inside(a + di, b + dj)) continue;
                                for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                                    const Cell &q = G.cells[size_t(v)];
                                    if (! q.ok || q.patch < 0 || double(q.slope) > P.max_angle + 1. || std::abs(q.s - c.s) > 1.) continue;
                                    const double h = double(q.s - c.s) / G.g;
                                    n += 1.; mx += di; my += dj; ms += h; xx += di * di; yy += dj * dj; xy += di * dj; xs += di * h; ys += dj * h;
                                }
                            }
                        if (n >= 3.) {
                            xx -= mx * mx / n; yy -= my * my / n; xy -= mx * my / n; xs -= mx * ms / n; ys -= my * ms / n;
                            if (const double det = xx * yy - xy * xy; det > 1e-3) {
                                gx = (xs * yy - ys * xy) / det; gy = (ys * xx - xs * xy) / det;
                            }
                        }
                    }
                    const double gl = std::hypot(gx, gy);
                    for (int dj = -R; dj <= R; ++ dj)
                        for (int di = -R; di <= R; ++ di) {
                            const double d = G.g * std::hypot(double(di), double(dj));
                            const bool up = gl > 0.03 && ((gx * di + gy * dj) * G.g > -run_cos * gl * d || // (or more than a column to the side)
                                                          std::abs(gx * dj - gy * di) * G.g > 0.2 * gl);
                            if (d > dmax || ! G.inside(a + di, b + dj)) continue;
                            for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                                const Cell &q = G.cells[size_t(v)];
                                if (! q.hit || q.ok || q.why != 3 || q.s > c.s || c.s - q.s > 2. || d >= dist[size_t(v)]) continue;
                                dist[size_t(v)] = float(d);
                                plane[size_t(v)] = up ? 1e30f : float(c.s - tmax * d);
                                down[size_t(v)]  = gl > 0.03 ? Vec2f(float(-gx / gl), float(-gy / gl)) : Vec2f(float(G.g * di / d), float(G.g * dj / d));
                            }
                        }
                }
            }
            // what is nearer to another top is that one's to run out over
            std::vector<char> shared(NN, 0);
            for (size_t v = 0; v < NN; ++ v) {
                if (plane[v] > 1e29f || G.cells[v].ok) continue;
                const int a = G.ci(G.cells[v]), b = G.cj(G.cells[v]);
                double mine = 1e30, other = 1e30;
                for (int dj = -R; dj <= R; ++ dj)
                    for (int di = -R; di <= R; ++ di) {
                        if (! G.inside(a + di, b + dj)) continue;
                        for (int w = G.first(a + di, b + dj); w < G.last(a + di, b + dj); ++ w) {
                            const Cell &q = G.cells[size_t(w)];
                            if (! q.ok || q.patch < 0 || std::abs(q.s - G.cells[v].s) > 2.) continue;
                            double &m = q.patch == pid ? mine : other;
                            m = std::min(m, std::hypot(double(di), double(dj)) + (q.patch < pid ? -1e-3 : 0.));
                        }
                    }
                if (other < mine) { plane[v] = 1e30f; shared[v] = 1; }
            }
            auto idx = [&G](const Cell &c) { return size_t(&c - G.cells.data()); };
            const auto dom = [&](const Cell &c) { return plane[idx(c)] < 1e29f; };
            const std::function<float(const Cell &)> over = [&](const Cell &c) { return plane[idx(c)] - c.s; };
            const ExPolygons dom_area = cells_to_expolygons_smooth(G, dom);
            const ExPolygons not_mine = cells_to_expolygons_smooth(G, [pid, &p](const Cell &c) { return c.ok && c.patch >= 0 && c.patch != pid && c.s > p.smin - 2. && c.s < p.smax + 2.; }); // (not a roof far over it)
            auto reach_k = [&](int k) {
                return diff_ex(diff_ex(intersection_ex(cells_to_expolygons_smooth(G, dom, 0, 0, -1, -1, &over, float((P.n - 1 - k) * P.h + 0.5 * P.h)), dom_area), p.fp0), not_mine);
            };
            // It grows on to the model's side, and the cut under it past that, downhill only: to the sides it ate 0.6 mm into the
            // walls beside it (the hull beside the corners of Benchy's deck).
            ExPolygons lane;
            {
                Polygons sq;
                const double hg = 0.5 * G.g + 0.02;
                for (size_t v = 0; v < NN; ++ v)
                    if (plane[v] < 1e29f && ! G.cells[v].ok)
                        for (int t = -2; t <= 3; ++ t) {
                            const double x = G.cx(G.ci(G.cells[v])) + 0.5 * t * G.g * down[v].x(), y = G.cy(G.cj(G.cells[v])) + 0.5 * t * G.g * down[v].y();
                            sq.emplace_back(Points{ Point::new_scale(x - hg, y - hg), Point::new_scale(x + hg, y - hg), Point::new_scale(x + hg, y + hg), Point::new_scale(x - hg, y + hg) });
                        }
                lane = opening_ex(closing_ex(union_ex(sq), float(scale_(0.15))), float(scale_(0.05)));
                // (to the sides as well where nothing stands: out to the model's side past the last column)
                if (! lane.empty()) {
                    Polygons beside;
                    for (size_t v = 0; v < NN; ++ v) {
                        const Cell &q = G.cells[v];
                        if (! q.hit || q.ok || plane[v] < 1e29f || q.s < p.smin - 2. || q.bot > p.smax) continue;
                        // (a side that falls away from the run-out is the model's side itself)
                        double near_d = 1e30, near_s = -1e30;
                        for (int dj = -2; dj <= 2; ++ dj)
                            for (int di = -2; di <= 2; ++ di) {
                                const int a = G.ci(q) + di, b = G.cj(q) + dj;
                                if (! G.inside(a, b)) continue;
                                for (int w = G.first(a, b); w < G.last(a, b); ++ w)
                                    if (plane[size_t(w)] < 1e29f && ! G.cells[size_t(w)].ok && std::hypot(double(di), double(dj)) < near_d) {
                                        near_d = std::hypot(double(di), double(dj)); near_s = G.cells[size_t(w)].s;
                                    }
                            }
                        if (near_d > 1e29 || q.s < near_s - 0.15) continue;
                        const double x = G.cx(G.ci(q)), y = G.cy(G.cj(q)), h2 = 0.5 * G.g + 0.01;
                        beside.emplace_back(Points{ Point::new_scale(x - h2, y - h2), Point::new_scale(x + h2, y - h2), Point::new_scale(x + h2, y + h2), Point::new_scale(x - h2, y + h2) });
                    }
                    append(lane, diff_ex(offset_ex(lane, float(scale_(1.5 * G.g))), union_ex(beside)));
                    lane = union_ex(lane);
                }
            }
            std::vector<ExPolygons> raw(static_cast<size_t>(P.n));
            for (int k = 0; k < P.n; ++ k) raw[size_t(k)] = reach_k(k);
            p.runout.assign(size_t(P.n), ExPolygons());
            size_t n_run = 0;
            if (std::getenv("NPTOP_DEBUG") != nullptr) {
                size_t nd = 0, ns = 0;
                for (size_t v = 0; v < NN; ++ v) { nd += plane[v] < 1e29f && ! G.cells[v].ok; ns += shared[v]; }
                auto ar = [](const ExPolygons &e) { double t = 0.; for (const ExPolygon &x : e) t += std::abs(x.area()); return t * SCALING_FACTOR * SCALING_FACTOR; };
                if (const char *rp = std::getenv("NPTOP_DEBUG_RUNOUT"); rp != nullptr && std::atoi(rp) == pid)
                    for (size_t v = 0; v < NN; ++ v)
                        if (plane[v] < 1e29f && ! G.cells[v].ok)
                            std::fprintf(stderr, "np ro %.2f %.2f s %.2f plane %.2f lvl %d\n", G.cx(G.ci(G.cells[v])), G.cy(G.cj(G.cells[v])), G.cells[v].s, plane[v], int(G.cells[v].level));
                std::fprintf(stderr, "np run-out? top %d: %zu columns beside it, %zu another's, areas %.2f %.2f %.2f dom %.2f\n", pid, nd, ns, ar(raw.front()), ar(raw[raw.size() / 2]), ar(raw.back()), ar(dom_area));
            }
            for (const ExPolygon &e : opening_ex(raw.front(), float(scale_(0.15)))) {
                // (under 1 mm2 it is a corner of an edge, no edge; unless another top takes the rest of it)
                double least = 1.;
                {
                    const ExPolygons beside = offset_ex(e, float(scale_(1.5 * G.g)));
                    for (size_t v = 0; v < NN && least == 1.; ++ v)
                        if (shared[v] && G.cells[v].s > p.smin - 2. && G.cells[v].s < p.smax) {
                            const Point q = Point::new_scale(G.cx(G.ci(G.cells[v])), G.cy(G.cj(G.cells[v])));
                            for (const ExPolygon &x : beside) if (x.contains(q)) { least = 0.4; break; }
                        }
                }
                if (std::getenv("NPTOP_DEBUG") != nullptr && std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR > 0.2)
                    std::fprintf(stderr, "np run-out? top %d: %.2f mm2 (least %.1f) at %.1f,%.1f\n", pid, std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR, least,
                                 unscale<double>(get_extents(e).center().x()), unscale<double>(get_extents(e).center().y()));
                if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < least) continue;
                // level edges only: along a side that climbs with the top, the top's own outline is the edge
                double lo = 1e30, hi = -1e30, sum = 0.; int n = 0;
                const BoundingBox eb = get_extents(e);
                const int a0 = std::max(0, int((unscale<double>(eb.min.x()) - G.x0) / G.g)), a1 = std::min(G.nx - 1, int((unscale<double>(eb.max.x()) - G.x0) / G.g) + 1);
                const int b0 = std::max(0, int((unscale<double>(eb.min.y()) - G.y0) / G.g)), b1 = std::min(G.ny - 1, int((unscale<double>(eb.max.y()) - G.y0) / G.g) + 1);
                for (int b = b0; b <= b1; ++ b)
                    for (int a = a0; a <= a1; ++ a) {
                        if (! e.contains(Point::new_scale(G.cx(a), G.cy(b)))) continue;
                        for (int v = G.first(a, b); v < G.last(a, b); ++ v)
                            if (plane[size_t(v)] < 1e29f && ! G.cells[size_t(v)].ok) {
                                const double q = plane[size_t(v)];
                                lo = std::min(lo, q); hi = std::max(hi, q); sum += q; ++ n;
                            }
                    }
                if (std::getenv("NPTOP_DEBUG") != nullptr) std::fprintf(stderr, "np run-out?   %d columns, plane %.2f..%.2f\n", n, lo, hi);
                if (n < 4 || hi - lo > std::max(2. * P.h, 0.5)) continue;
                const double m = sum / n;
                ExPolygons whole;
                for (int k = 0; k < P.n; ++ k) {
                    ExPolygons a = intersection_ex(raw[size_t(k)], offset_ex(e, float(scale_(0.05))));
                    if (a.empty()) continue;
                    // its edge is the model's section at the height where the step ends
                    const double zs = m - (P.n - 1 - k) * P.h - 0.5 * P.h;
                    size_t L = 0;
                    for (size_t l = 1; l < layers.size(); ++ l)
                        if (std::abs(layers[l]->slice_z - zs) < std::abs(layers[L]->slice_z - zs)) L = l;
                    a = diff_ex(diff_ex(intersection_ex(reach_outline(a, layers[L]->lslices, 1.5 * G.g), lane), p.fp0), not_mine);
                    // only what hangs together with the layer
                    a = opening_ex(a, float(scale_(0.04)));
                    const ExPolygons at = offset_ex(p.layer_footprint[size_t(k)], float(scale_(0.06)));
                    a.erase(std::remove_if(a.begin(), a.end(), [&](const ExPolygon &x) { return intersection_ex(ExPolygons{ x }, at).empty(); }), a.end());
                    if (a.empty()) continue;
                    append(p.runout[size_t(k)], a);
                    append(whole, a);
                }
                if (whole.empty()) continue;
                whole = union_ex(whole);
                p.runout_cut.emplace_back(m, diff_ex(union_ex(whole, intersection_ex(offset_ex(whole, float(scale_(0.25))), lane)), p.fp0));
                ++ n_run;
                if (std::getenv("NPTOP_DEBUG") != nullptr)
                    std::fprintf(stderr, "np run-out top %d: %.1f mm2 at %.1f,%.1f, height %.2f\n", pid, std::accumulate(p.runout_cut.back().second.begin(), p.runout_cut.back().second.end(), 0., [](double t, const ExPolygon &x) { return t + std::abs(x.area()); }) * SCALING_FACTOR * SCALING_FACTOR,
                                 unscale<double>(eb.center().x()), unscale<double>(eb.center().y()), m);
            }
            if (n_run == 0) p.runout.clear();
            else
                for (int k = 0; k < P.n; ++ k)
                    if (! p.runout[size_t(k)].empty()) {
                        append(p.layer_footprint[size_t(k)], p.runout[size_t(k)]);
                        p.layer_footprint[size_t(k)] = smooth(closing_ex(p.layer_footprint[size_t(k)], float(scale_(0.07))));
                    }
            p.footprint = p.layer_footprint[size_t(P.n) - 1];
        }
        p.outer     = p.fp0;
        p.smin_lift = p.smin;
        p.handoff.assign(P.n, ExPolygons());
    }
    // Shingled seams: the strip's layers from kmax up move from the earlier top's footprints to the later one's (the
    // "others" subtraction does not apply to them; they stay inside the earlier top's real outline). The clip keeps the
    // footprints from before: the band removed under the strip is the same [S - T, S] whichever top prints over it.
    if (n_shingled > 0) {
        const float fuse = float(scale_(0.02));
        // UNLAYERED_MOD: the strips are outlined along the kmax field's own contour (k + 0.5), averaged over the earlier
        // tops' columns (kmax = n where nothing is handed over), not along the cell squares: a seam across a gentle slope
        // (Benchy's bow deck, two height bands) zigzagged 0.25 mm with the raster. Each strip is computed once and both
        // sides of the seam use the same polygons, so the later top's gain is exactly the earlier top's loss.
        std::vector<std::vector<ExPolygons>> strips(patches.size());
        std::vector<std::vector<char>>       srcs(patches.size());
        for (Patch &pb : patches) {
            const int pid = int(&pb - patches.data());
            ExPolygons from; // the earlier tops' outlines
            std::vector<char> &src = srcs[pid];
            src.assign(patches.size(), 0);
            for (size_t u = 0; u < NN; ++ u)
                if (cov_of[u] == pid && ! src[G.cells[u].patch]) {
                    src[G.cells[u].patch] = 1;
                    append(from, patches[G.cells[u].patch].fp0);
                    pb.smin_lift = std::min(pb.smin_lift, patches[G.cells[u].patch].smin);
                }
            if (from.empty())
                continue;
            from = offset_ex(union_ex(from), fuse);
            const ExPolygons raw_all = cells_to_expolygons(G, [&](const Cell &c) { return cov_of[size_t(&c - G.cells.data())] == pid; });
            const std::function<float(const Cell &)> kmx = [&](const Cell &c) {
                return cov_of[size_t(&c - G.cells.data())] == pid ? float(c.kmax) : float(P.n);
            };
            const auto dom = [&](const Cell &c) {
                const size_t u = size_t(&c - G.cells.data());
                return cov_of[u] == pid || (c.ok && c.patch >= 0 && src[c.patch]);
            };
            auto strip = [&](int k) {
                return intersection_ex(intersection_ex(
                    cells_to_expolygons_smooth(G, dom, 0, 0, -1, -1, &kmx, float(k) + 0.5f),
                    offset_ex(raw_all, float(scale_(G.g)))), from);
            };
            std::vector<ExPolygons> &sv = strips[pid];
            sv.assign(P.n, ExPolygons());
            for (int k = 0; k < P.n; ++ k) sv[k] = strip(k);
            const ExPolygons &all = sv[P.n - 1];
            for (int k = 0; k < P.n; ++ k) {
                ExPolygons sk = sv[k];
                // UNLAYERED_MOD: a strip piece under 2 mm2 that touches none of this top's own layer k printed as a
                // crumb of a curved layer by itself (Benchy's bow rim, at the ends of a band). Nobody prints that layer
                // there: the earlier top still hands it over, and the layer above covers the dot.
                if (k + 1 < P.n && ! sk.empty()) {
                    const ExPolygons &own = pb.layer_footprint[k];
                    sk.erase(std::remove_if(sk.begin(), sk.end(), [&](const ExPolygon &e) {
                        return std::abs(e.area()) < scale_(1.) * scale_(1.) * 2. &&
                               (own.empty() || intersection_ex(ExPolygons{ e }, offset_ex(own, float(scale_(0.05)))).empty());
                    }), sk.end());
                }
                if (! sk.empty())
                    pb.layer_footprint[k] = union_ex(pb.layer_footprint[k], sk);
                pb.handoff[k] = diff_ex(all, sv[k]); // the earlier top prints layer k there
            }
            pb.footprint = pb.layer_footprint[P.n - 1];
            pb.outer     = union_ex(pb.outer, all);
        }
        for (Patch &pa : patches) {
            const int pid = int(&pa - patches.data());
            for (int k = 0; k < P.n; ++ k) {
                ExPolygons sk;
                for (size_t b = 0; b < patches.size(); ++ b)
                    if (! strips[b].empty() && srcs[b][pid])
                        append(sk, strips[b][k]);
                if (sk.empty())
                    continue;
                sk = union_ex(sk);
                pa.layer_footprint[k] = opening_ex(diff_ex(pa.layer_footprint[k], sk), float(scale_(0.5 * G.g)));
                pa.handoff[k]         = intersection_ex(sk, pa.fp0); // the later top prints layer k there
            }
            pa.footprint = pa.layer_footprint[P.n - 1];
        }
    }

    if (const char *cp = std::getenv("NPTOP_DEBUG_CELLS")) {
        // every node: x y (slice frame) level s bot slope why ok patch kmin
        if (FILE *f = std::fopen(cp, "w")) {
            for (int b = 0; b < G.ny; ++ b)
                for (int a = 0; a < G.nx; ++ a)
                    for (int u = G.first(a, b); u < G.last(a, b); ++ u) {
                        const Cell &c = G.cells[u];
                        std::fprintf(f, "%.3f %.3f %d %.3f %.3f %.1f %d %d %d %d\n", G.cx(a), G.cy(b), c.level, c.s, c.bot, c.slope, int(c.why), int(c.ok), c.patch, c.kmin);
                    }
            std::fclose(f);
        }
    }
    if (const char *map_path = std::getenv("NPTOP_DEBUG_MAP")) {
        // Binary PPM, one pixel per column (its topmost node), +Y up: reason colour; curved cells shaded by kmin.
        static const unsigned char col[9][3] = { {40, 200, 60}, {0, 0, 0}, {120, 120, 255}, {230, 60, 60},
                                                 {240, 200, 40}, {150, 150, 150}, {200, 80, 220}, {255, 140, 0}, {0, 200, 200} };
        if (FILE *f = std::fopen(map_path, "wb")) {
            std::fprintf(f, "P6 %d %d 255 ", G.nx, G.ny);
            for (int b = G.ny - 1; b >= 0; -- b)
                for (int a = 0; a < G.nx; ++ a) {
                    unsigned char px[3] = { col[1][0], col[1][1], col[1][2] };
                    if (G.first(a, b) < G.last(a, b)) {
                        const Cell &c = G.cells[G.first(a, b)];
                        px[0] = col[c.why][0]; px[1] = col[c.why][1]; px[2] = col[c.why][2];
                        if (c.why == 0 && c.ok) px[1] = (unsigned char)std::max(60, 200 - 40 * c.kmin);
                    }
                    std::fwrite(px, 1, 3, f);
                }
            std::fclose(f);
        }
    }

    if (std::getenv("NPTOP_DEBUG") != nullptr)
        for (const Patch &p : patches) {
            const int pid = int(&p - patches.data());
            std::vector<size_t> kh(P.n + 1, 0);
            size_t ncells = 0, nlow = 0;
            for (const Cell &c : G.cells)
                if (c.ok && c.patch == pid) { ++ ncells; ++ kh[std::min(c.kmin, P.n)]; nlow += c.level > 0; }
            double a = 0;
            for (const ExPolygon &ex : p.footprint) a += ex.area();
            std::fprintf(stderr, "np patch %d: cells %zu (under another top %zu) s %.3f..%.3f host %d ref %.3f area %.1f grid %dx%d g %.3f kmin:",
                         pid, ncells, nlow, p.smin, p.smax, p.host, p.host_ref, a * SCALING_FACTOR * SCALING_FACTOR, G.nx, G.ny, G.g);
            for (size_t v : kh) std::fprintf(stderr, " %zu", v);
            std::fprintf(stderr, "\n");
        }

    const auto t_shell = std::chrono::steady_clock::now();

    // ---- curved shells. Built BEFORE the clipping: planar material is removed only where the top
    // curved layer really covers it (its beads, not just the footprint), so no clipped area is ever
    // left open even if a fill fails or a footprint sliver is too thin to fill.
    // The patch's own surface at p: the topmost hit if it lies within [lo, hi]; for a top under another one, the highest
    // up-facing hit within [lo, hi]. NaN if none.
    auto surface_in = [&surf, &mesh, &vsample](const Vec2d &p, double lo, double hi, bool lower) -> double {
        // a top carried on under a feature: its fitted plane (the mesh has the feature there)
        if (const double v = vsample(p.x(), p.y()); ! std::isnan(v) && v >= lo && v <= hi) {
            const Surface3::Hit h0 = surf.down(p.x(), p.y());
            if (! h0.hit || surf.to_print(h0.z) > v + 1e-3) return v;
        }
        const Surface3::Hit h = surf.down(p.x(), p.y());
        if (h.hit) {
            const double s = surf.to_print(h.z);
            if (s >= lo && s <= hi) return s;
        }
        if (lower)
            for (const auto &hh : mesh.query_ray_hits(Vec3d(p.x() + 1.3e-4, p.y() + 0.7e-4, surf.top), -Vec3d::UnitZ())) {
                if (! hh.is_hit() || hh.normal().z() <= 1e-6 * hh.normal().norm()) continue;
                const double s = surf.to_print(surf.top - hh.distance());
                if (s >= lo && s <= hi) return s;
            }
        return std::numeric_limits<double>::quiet_NaN();
    };

    // mm3 / width / height > 0 override the flow (ironing).
    // melt0 / melt1: mm at the start / end that run on over a top printed earlier, at melt flow (see "melt" below).
    struct Job { Points pts; int k; ExtrusionRole role; const Flow *flow; double flow_scale; bool closed; double mm3 = 0.; float width = 0.f; float height = 0.f; bool gap = false;
                 double melt0 = 0.; double melt1 = 0.; };
    std::vector<std::pair<LayerRegion *, std::unique_ptr<ExtrusionEntityCollection>>> shells;
    std::vector<int> shell_pid; // the top of each entry in shells
    struct Piece { int l; size_t region; int k; double host_z; std::unique_ptr<ExtrusionPath> path; };
    std::vector<std::pair<LayerRegion *, std::unique_ptr<ExtrusionEntityCollection>>> with_top; // pieces that print with another top
    std::vector<Piece> pieces; // lines of curved layers that print by their height (see "print times")
    std::vector<std::pair<LayerRegion *, std::unique_ptr<ExtrusionEntityCollection>>> early; // curved layers printed before their top's host (staggered)
    std::vector<ExPolygons> patch_cover(patches.size()); // per top: what its top curved layer covers

    // UNLAYERED_MOD: joins. Where two tops meet at the same height (one surface cut in two because they print at different
    // times), neither puts walls along the cut: walls and fill are laid out over both as one surface and cut there, so the
    // lines of the earlier top run up to the cut and the later top carries them on. join_near[pid]: the other tops' columns
    // beside this top's, at its surface height (within half a layer). Walls stay where the two surfaces are not one.
    // NPTOP_NO_JOIN=1: every top closes its own walls, as before.
    static const bool no_join = std::getenv("NPTOP_NO_JOIN") != nullptr;
    std::vector<ExPolygons> join_near(patches.size());
    if (! no_join) {
        std::vector<std::vector<char>> jn(patches.size());
        const double tol = 0.5 * P.h + 0.05;
        for (int b = 0; b < G.ny; ++ b)
            for (int a = 0; a < G.nx; ++ a)
                for (int u = G.first(a, b); u < G.last(a, b); ++ u) {
                    const Cell &c = G.cells[u];
                    if (! c.ok || c.patch < 0) continue;
                    // a node of a shingled seam is printed by two tops: its own (layers under kmax) and the later one
                    const int own[2] = { c.patch, cov_of[size_t(u)] };
                    for (int oa : own) {
                        if (oa < 0 || patches[size_t(oa)].outer.empty()) continue;
                        auto mark = [&](int v) {
                            std::vector<char> &m = jn[size_t(oa)];
                            if (m.empty()) m.assign(G.cells.size(), 0);
                            m[size_t(v)] = 1;
                        };
                        if (own[1] >= 0 && own[0] != own[1]) mark(u);
                        for (int db = -1; db <= 1; ++ db)
                            for (int da = -1; da <= 1; ++ da) {
                                if ((da == 0 && db == 0) || ! G.inside(a + da, b + db)) continue;
                                for (int v = G.first(a + da, b + db); v < G.last(a + da, b + db); ++ v) {
                                    const Cell &d = G.cells[v];
                                    if (! d.ok || d.patch < 0 || std::abs(d.s - c.s) > tol) continue;
                                    if (d.patch != oa || (cov_of[size_t(v)] >= 0 && cov_of[size_t(v)] != oa)) mark(v);
                                }
                            }
                    }
                }
        for (size_t q = 0; q < patches.size(); ++ q)
            if (! jn[q].empty())
                join_near[q] = cells_to_expolygons(G, [&](const Cell &c) { return jn[q][size_t(&c - G.cells.data())] != 0; });
    }

    for (const Patch &p : patches) {
        if (p.outer.empty())
            continue;
        const int    pid    = int(&p - patches.data());
        Layer       *host   = layers[p.host];
        LayerRegion *layerm = nullptr;
        for (LayerRegion *lr : host->regions())
            if (lr->region().config().nonplanar_layers.value) { layerm = lr; break; }
        if (layerm == nullptr && ! host->regions().empty())
            layerm = host->regions().front();
        if (layerm == nullptr)
            continue;
        const PrintRegionConfig &cfg = layerm->region().config();
        const double hz = host->print_z;

        const Flow ext_flow   = layerm->flow(frExternalPerimeter, P.h);
        const Flow perim_flow = layerm->flow(frPerimeter, P.h);
        const Flow solid_flow = layerm->flow(frSolidInfill, P.h);
        const Flow top_flow   = layerm->flow(frTopSolidInfill, P.h);

        // Every curved layer is built like a planar top-shell layer: wall_loops loops along its footprint
        // (outer wall + inner walls, so a patch that reaches the object's side carries the same walls as
        // the planar layers under it, lifted onto the surface) and solid lines inside them.
        const int n_loops = std::max(1, cfg.wall_loops.value);
        std::vector<double> loop_offset; // centreline inset from the footprint edge, scaled
        {
            double d = 0.5 * ext_flow.scaled_width();
            loop_offset.push_back(d);
            for (int i = 1; i < n_loops; ++ i) {
                d += i == 1 ? 0.5 * (ext_flow.scaled_spacing() + perim_flow.scaled_spacing()) : perim_flow.scaled_spacing();
                loop_offset.push_back(d);
            }
        }
        const Flow &last_loop_flow = n_loops == 1 ? ext_flow : perim_flow;
        // Fill bead edge overlaps the last loop's bead edge by 15 % of a solid line.
        // UNLAYERED_MOD: the fill keeps its lines' turns half a spacing inside the area it is given, as it does for a planar
        // layer, so the area ends at the last loop's bead edge (less a 10 % overlap). Half a line had been taken off here as
        // well: a 0.17 mm gap between walls and fill all around every curved layer, a groove where two tops meet.
        // NPTOP_FILL_GAP=1: as before.
        static const bool fill_gap = std::getenv("NPTOP_FILL_GAP") != nullptr;
        auto fill_inset_for = [&](const Flow &fill) {
            if (! fill_gap)
                return float(loop_offset.back() + 0.5 * last_loop_flow.scaled_width() - 0.1 * fill.scaled_width());
            return float(loop_offset.back() + 0.5 * last_loop_flow.scaled_width() + 0.5 * fill.scaled_width() - 0.15 * fill.scaled_width());
        };

        double top_angle = cfg.top_layer_direction.value >= 0. ? cfg.top_layer_direction.value : cfg.solid_infill_direction.value;
        if (cfg.nonplanar_top_surface_direction_enable.value)
            top_angle = cfg.nonplanar_top_surface_direction.value;
        auto line_pattern = [](InfillPattern p) {
            return (p == ipMonotonic || p == ipMonotonicLine || p == ipRectilinear || p == ipAlignedRectilinear || p == ipConcentric) ? p : ipMonotonic;
        };
        const InfillPattern top_pattern   = line_pattern(cfg.top_surface_pattern.value);
        const InfillPattern solid_pattern = line_pattern(cfg.internal_solid_infill_pattern.value);
        double top_flow_scale = 1.;
        if (cfg.nonplanar_top_surface_flow_ratio_enable.value && cfg.top_solid_infill_flow_ratio.get_at(0) > EPSILON)
            top_flow_scale = cfg.nonplanar_top_surface_flow_ratio.value / cfg.top_solid_infill_flow_ratio.get_at(0);

        // 2D toolpaths of every curved layer, in print order. Only the outermost curved layer is the top
        // surface (top pattern, speed and flow); the ones under it are internal solid infill, alternating
        // direction, exactly like the planar top shell they replace.
        std::vector<Job> jobs;
        Polylines        top_fill_lines, top_loop_lines;
        // Walls only along the patch's outer edge (the object's side or the seam against the planar stairs).
        // A deeper curved layer ends early where the kmin ramp starts; that edge runs across the inside of the
        // surface, and loops along it showed through the top layer as a diagonal band of inner wall.
        std::vector<ExPolygons> outers(size_t(P.n), p.outer), wall_bands;
        // Joins (see join_near): per curved layer, the strip of the other tops' same layer just across a cut (joined), this
        // layer laid out with it (whole), and where this top's lines end (clip: its own footprint, a little past the cut).
        std::vector<ExPolygons> joined(size_t(P.n)), whole(size_t(P.n)), clip(size_t(P.n)), joined_earlier(size_t(P.n));
        static const double join_ov = [] { const char *e = std::getenv("NPTOP_JOIN_OV"); return e ? std::atof(e) : 0.04; }();
        if (! join_near[size_t(pid)].empty()) {
            const ExPolygons near = offset_ex(join_near[size_t(pid)], float(scale_(2.)));
            for (int k = 0; k < P.n; ++ k) {
                const ExPolygons &own = p.layer_footprint[size_t(k)];
                if (own.empty()) continue;
                ExPolygons j, je;
                for (const Patch &q : patches)
                    if (&q != &p && ! q.outer.empty() && size_t(k) < q.layer_footprint.size()) {
                        ExPolygons qa = intersection_ex(q.layer_footprint[size_t(k)], near);
                        if (q.host_ref < p.host_ref - 1e-6) append(je, qa);
                        append(j, std::move(qa));
                    }
                if (j.empty()) continue;
                j = diff_ex(union_ex(j), own);
                const ExPolygons touch = offset_ex(own, float(scale_(0.06)));
                j.erase(std::remove_if(j.begin(), j.end(), [&](const ExPolygon &e) { return intersection_ex(ExPolygons{ e }, touch).empty(); }), j.end());
                j = opening_ex(j, float(scale_(0.3))); // narrower than about a line and a half: no surface to carry lines on into
                // a crumb of another top (under 1 mm2) is no surface to carry lines on into
                j.erase(std::remove_if(j.begin(), j.end(), [](const ExPolygon &e) { return std::abs(e.area()) < scale_(1.) * scale_(1.); }), j.end());
                if (j.empty()) continue;
                joined[size_t(k)] = j;
                if (const char *dj = std::getenv("NPTOP_DEBUG_JOIN")) {
                    double qx = 0, qy = 0;
                    if (std::sscanf(dj, "%lf,%lf", &qx, &qy) == 2) {
                        const BoundingBox qb(Point::new_scale(qx - 1.5, qy - 1.5), Point::new_scale(qx + 1.5, qy + 1.5));
                        auto dump = [&](const char *nm, const ExPolygons &es) {
                            for (const ExPolygon &e : es) {
                                if (! get_extents(e).overlap(qb)) continue;
                                std::fprintf(stderr, "npj top %d k %d %s:", pid, k, nm);
                                for (const Point &pt : e.contour.points) std::fprintf(stderr, " %.2f,%.2f", unscale<double>(pt.x()), unscale<double>(pt.y()));
                                for (const Polygon &h : e.holes) { std::fprintf(stderr, " |"); for (const Point &pt : h.points) std::fprintf(stderr, " %.2f,%.2f", unscale<double>(pt.x()), unscale<double>(pt.y())); }
                                std::fprintf(stderr, "\n");
                            }
                        };
                        dump("own", own); dump("joined", j);
                        for (const Patch &q : patches) if (&q != &p && size_t(k) < q.layer_footprint.size()) { char nm[32]; std::snprintf(nm, 32, "fp%d", int(&q - patches.data())); dump(nm, q.layer_footprint[size_t(k)]); }
                    }
                }
                if (! je.empty()) joined_earlier[size_t(k)] = intersection_ex(union_ex(je), j);
                if (std::getenv("NPTOP_DEBUG") != nullptr)
                    for (const ExPolygon &e : j) {
                        const BoundingBox eb = get_extents(e);
                        std::fprintf(stderr, "np join top %d layer %d: %.2f mm2 at %.1f,%.1f..%.1f,%.1f\n", pid, k, std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR,
                                     unscale<double>(eb.min.x()), unscale<double>(eb.min.y()), unscale<double>(eb.max.x()), unscale<double>(eb.max.y()));
                    }
                whole[size_t(k)]  = closing_ex(union_ex(own, j), float(scale_(0.07)));
                // a pinhole where the two outlines miss each other (a 0.2 mm bite at the end of a shingled strip) is no hole: its
                // walls, inset, made a 2 mm loop in the middle of the surface
                for (ExPolygon &e : whole[size_t(k)])
                    e.holes.erase(std::remove_if(e.holes.begin(), e.holes.end(), [](const Polygon &h) { return std::abs(h.area()) < scale_(1.) * scale_(1.) * 0.5; }), e.holes.end());
                clip[size_t(k)]   = union_ex(own, intersection_ex(offset_ex(own, float(scale_(join_ov))), offset_ex(j, float(scale_(0.02)))));
            }
        }
        for (int k = 0; k < P.n; ++ k) {
            if (! p.runout.empty() && ! p.runout[size_t(k)].empty()) {
                append(outers[size_t(k)], p.runout[size_t(k)]);
                outers[size_t(k)] = closing_ex(outers[size_t(k)], float(scale_(0.07)));
            }
            if (! joined[size_t(k)].empty())
                outers[size_t(k)] = closing_ex(union_ex(outers[size_t(k)], joined[size_t(k)]), float(scale_(0.07)));
            wall_bands.push_back(diff_ex(offset_ex(outers[size_t(k)], float(scale_(0.05))),
                                         offset_ex(outers[size_t(k)], -float(loop_offset.back() + 0.75 * perim_flow.scaled_spacing()))));
        }
        // The fills of a band can throw instead of coming back empty: a sliver of a curved layer's footprint reaches
        // the Voronoi code's resolution limit and the gap fill's medial axis gives up (Slic3r::OutOfRange out of
        // VoronoiUtils). That must cost this top its curved band, never the slice: the band is dropped here and the
        // planar top surface it would have replaced stays, exactly as for a top that was never eligible.
        // CriticalException is the common base of InfillFailedException (a RuntimeError) and of the Voronoi
        // OutOfRange / InvalidArgument (LogicErrors), so one catch covers every failure these fills can raise. Do NOT
        // widen it to std::exception: CanceledException (PrintBase.hpp) and SlicingError are not CriticalException,
        // and both must keep propagating -- a cancel and a deliberate slicing error are not ours to swallow.
        // The whole band goes, not just the layer that failed: the planar part is clipped by what the TOP curved layer
        // covers (patch_cover below), so a band missing a layer would either print its deeper curved layers into uncut
        // planar material or leave a void under its top one.
        bool band_failed = false;
        try {
            for (int k = 0; k < P.n; ++ k) {
                const bool top = k == P.n - 1;
                const bool       join = ! joined[size_t(k)].empty();
                const ExPolygons &lay = join ? whole[size_t(k)] : p.layer_footprint[k];
                for (int li = 0; li < n_loops; ++ li) {
                    const ExPolygons    loops = offset_ex(lay, -float(loop_offset[li]));
                    const ExtrusionRole role  = li == 0 ? erExternalPerimeter : erPerimeter;
                    const Flow         *lf    = li == 0 ? &ext_flow : &perim_flow;
                    auto add_loop = [&](const Polygon &poly) {
                        Polyline closed(poly.points);
                        closed.points.push_back(poly.points.front());
                        if (top && ! join) { jobs.push_back({ poly.points, k, role, lf, 1., true }); top_loop_lines.push_back(closed); return; }
                        Polylines kept = Polylines{ closed };
                        if (join) kept = intersection_pl(kept, clip[size_t(k)]);
                        if (! top) kept = intersection_pl(kept, wall_bands[size_t(k)]);
                        if (top) {
                            if (kept.size() == 1 && std::abs(kept.front().length() - closed.length()) < scale_(0.01)) {
                                jobs.push_back({ poly.points, k, role, lf, 1., true });
                                top_loop_lines.push_back(closed);
                                return;
                            }
                            for (Polyline &pl : kept)
                                if (pl.length() > scale_(0.2)) {
                                    jobs.push_back({ pl.points, k, role, lf, 1., false });
                                    top_loop_lines.push_back(pl);
                                }
                            return;
                        }
                        if (kept.size() == 1 && std::abs(kept.front().length() - closed.length()) < scale_(0.01)) {
                            jobs.push_back({ poly.points, k, role, lf, 1., true });
                            return;
                        }
                        for (Polyline &pl : kept)
                            if (pl.length() > scale_(join ? 0.2 : 0.8))
                                jobs.push_back({ pl.points, k, role, lf, 1., false });
                    };
                    for (const ExPolygon &ex : loops) {
                        add_loop(ex.contour);
                        for (const Polygon &hole : ex.holes)
                            add_loop(hole);
                    }
                }
                const Flow      &flow      = top ? top_flow : solid_flow;
                // Inside the wall band the fill stops at the last loop; at an inner (kmin ramp) edge it runs to the edge.
                // UNLAYERED_MOD: a deeper layer's edge without walls (where it ends early on the kmin ramp, or a cut where another
                // top carries it on) gets open line ends, not the fill's turns: the fill is laid out past that edge and cut back
                // to it (line_clip). The turns stay only at the walls. NPTOP_FILL_TURNS=1: the fill turns at every edge, as before.
                static const bool fill_turns = std::getenv("NPTOP_FILL_TURNS") != nullptr;
                const bool open_ends = ! top && ! fill_turns;
                const ExPolygons fill_area = top ? offset_ex(lay, -fill_inset_for(flow)) :
                    intersection_ex(open_ends ? offset_ex(lay, float(scale_(1.))) : offset_ex(lay, -float(0.5 * flow.scaled_spacing())),
                                    offset_ex(outers[size_t(k)], -fill_inset_for(flow)));
                ExPolygons line_clip;
                if (open_ends) {
                    line_clip = offset_ex(p.layer_footprint[k], -float(0.5 * flow.scaled_spacing()));
                    if (join) line_clip = union_ex(line_clip, intersection_ex(clip[size_t(k)], offset_ex(joined[size_t(k)], float(scale_(1.)))));
                } else if (join)
                    line_clip = clip[size_t(k)];
                const double     angle     = top_angle + (((P.n - 1 - k) % 2) ? 90. : 0.);
                for (const ExPolygon &ex : fill_area) {
                    Polylines lines;
                    // The configured pattern first; a fill that comes back empty or throws falls back to plain monotonic lines.
                    for (InfillPattern pat : { top ? top_pattern : solid_pattern, ipMonotonic, ipRectilinear }) {
                        std::unique_ptr<Fill> f(Fill::new_from_type(pat));
                        f->set_bounding_box(object.bounding_box());
                        f->layer_id        = host->id();
                        f->z               = hz;
                        f->spacing         = flow.spacing();
                        f->angle           = float(Geometry::deg2rad(angle));
                        f->fixed_angle     = true;
                        f->link_max_length = coord_t(scale_(3. * f->spacing));
                        f->overlap         = 0;
                        FillParams fp;
                        fp.density   = 1.f;
                        fp.monotonic = true;
                        Surface s(top ? stTop : stInternalSolid, ex);
                        try { lines = f->fill_surface(&s, fp); } catch (const Slic3r::CriticalException &) { lines.clear(); }
                        if (! lines.empty())
                            break;
                    }
                    if (open_ends || join) {
                        lines = intersection_pl(lines, line_clip);
                        lines.erase(std::remove_if(lines.begin(), lines.end(), [](const Polyline &pl) { return pl.length() < scale_(0.15); }), lines.end());
                    }
                    for (const Polyline &pl : lines) {
                        jobs.push_back({ pl.points, k, top ? erTopSolidInfill : erSolidInfill, &flow, top ? top_flow_scale : 1., false });
                        if (top) top_fill_lines.push_back(pl);
                    }
                }
            }

            // Gap fill: a neck or a small hole of the footprint leaves strips between the loops and the fill lines too
            // narrow for a line, and the planar top under them is cut (tt_5: 20 mm2 of internal solid showing). Medial-axis
            // lines, metered to the strip width, like a planar gap fill. On every curved layer (0.1.9, thin tops: a rim
            // narrower than two walls gets the loops that fit and a centre line where none does).
            for (int k = P.n - 1; k >= 0; -- k) {
                if (nonplanar_top_band_test_hook != nullptr)
                    nonplanar_top_band_test_hook();
                const bool top = k == P.n - 1;
                const Flow &gflow = top ? top_flow : solid_flow;
                Polygons beads;
                if (top) {
                    beads = offset(top_fill_lines, float(0.5 * top_flow.scaled_width()));
                    append(beads, offset(top_loop_lines, float(0.5 * perim_flow.scaled_width())));
                } else
                    for (const Job &job : jobs)
                        if (job.k == k && job.pts.size() >= 2) {
                            Polyline pl(job.pts);
                            if (job.closed) pl.points.push_back(job.pts.front());
                            append(beads, offset(Polylines{ pl }, float(0.5 * job.flow->scaled_width())));
                        }
                ExPolygons gap_area = diff_ex(top ? p.footprint : p.layer_footprint[k], union_(beads));
                if (! joined[size_t(k)].empty())
                    gap_area = diff_ex(gap_area, offset_ex(joined[size_t(k)], float(gflow.scaled_width())));
                // A deeper layer ends early on the clearance ramp, where the planar part stands higher: its gap fill keeps a
                // bead away from that edge (it ran 0.12 mm under Benchy's planar wall there).
                if (! top)
                    gap_area = diff_ex(gap_area, offset_ex(diff_ex(outers[size_t(k)], p.handoff[k].empty() ? p.layer_footprint[k] :
                                                                   union_ex(p.layer_footprint[k], p.handoff[k])), float(gflow.scaled_width())));
                const ExPolygons gaps = opening_ex(gap_area, float(scale_(0.05)));
                for (const ExPolygon &gap : gaps) {
                    ThickPolylines tps;
                    gap.medial_axis(scale_(0.1), scale_(1.2), &tps);
                    for (const ThickPolyline &tp : tps) {
                        if (tp.points.size() < 2 || tp.length() < scale_(0.3))
                            continue;
                        double w = 0.;
                        for (coordf_t v : tp.width) w += v;
                        w = tp.width.empty() ? gflow.scaled_width() : w / tp.width.size();
                        const double scale_w = std::clamp(w / gflow.scaled_width(), 0.25, 1.5);
                        jobs.push_back({ tp.points, k, top ? erTopSolidInfill : erSolidInfill, &gflow, (top ? top_flow_scale : 1.) * scale_w, false });
                        jobs.back().gap = true;
                        if (top) top_fill_lines.push_back(Polyline(tp.points));
                    }
                }
            }
            // UNLAYERED_MOD: melt. Where a line of this top ends at a cut against a top printed earlier, the nozzle runs on over
            // the earlier top's line ends for melt_len at the surface, at a tenth of the flow, and melts the two together (both
            // ends of a line, walls and fill). NPTOP_NO_MELT=1: off; NPTOP_MELT_LEN / NPTOP_MELT_FLOW: length (mm) and flow.
            static const bool   no_melt   = std::getenv("NPTOP_NO_MELT") != nullptr;
            static const double melt_len  = [] { const char *e = std::getenv("NPTOP_MELT_LEN"); return e ? std::atof(e) : 0.4; }();
            if (! no_melt && melt_len > 0.)
                for (Job &job : jobs) {
                    const ExPolygons &je = joined_earlier[size_t(job.k)];
                    if (je.empty() || job.closed || job.gap || job.pts.size() < 2 || job.role == erIroning) continue;
                    const ExPolygons inside = offset_ex(je, float(scale_(0.02)));
                    auto run_on = [&](const Point &end, const Point &prev) -> Point {
                        const Vec2d e = unscale(end), d0 = e - unscale(prev);
                        if (d0.norm() < 1e-4) return end;
                        const Vec2d d = d0.normalized();
                        // the end lies on the cut, and the line carries on into the earlier top
                        for (double L = melt_len; L > 0.15; L -= 0.1) {
                            bool in = true;
                            for (double t : { 0.1, 0.5 * L, L })
                                in = in && std::any_of(inside.begin(), inside.end(), [&](const ExPolygon &x) { return x.contains(Point::new_scale(e + d * t)); });
                            if (in) return Point::new_scale(e + d * L);
                        }
                        return end;
                    };
                    const Point a = run_on(job.pts.front(), job.pts[1]);
                    const Point b = run_on(job.pts.back(), job.pts[job.pts.size() - 2]);
                    if (a != job.pts.front()) { job.melt0 = unscale<double>((a - job.pts.front()).cast<double>().norm()); job.pts.insert(job.pts.begin(), a); }
                    if (b != job.pts.back())  { job.melt1 = unscale<double>((b - job.pts.back()).cast<double>().norm()); job.pts.push_back(b); }
                }
        } catch (const Slic3r::CriticalException &ex) {
            BOOST_LOG_TRIVIAL(error) << "Nonplanar layers: the band of the curved top printed at z " << hz << " failed to fill ("
                                     << ex.what() << "); it is dropped and the planar top surface is kept there.";
            band_failed = true;
        }
        if (band_failed) {
            // Nothing of this top has been committed yet: its shells, its cover and its clip all come below.
            ++ stats.skipped_tops;
            continue;
        }

        // Ironing over the top curved layer, on the surface itself, after it (in its layer). Same parameters as
        // planar ironing (Layer::make_ironing): spacing, inset, flow as a fraction of the layer height, angle.
        if (cfg.ironing_type.value != IroningType::NoIroning) {
            const double nozzle  = pc.nozzle_diameter.values.empty() ? 0.4 : pc.nozzle_diameter.values.front();
            const double spacing = std::max(0.02, cfg.ironing_spacing.value);
            const double ih      = P.h * 0.01 * cfg.ironing_flow.value * spacing / nozzle;
            if (ih > EPSILON) {
                const double inset = cfg.ironing_inset.value == 0. ? 0.5 * nozzle : cfg.ironing_inset.value;
                const double angle = (cfg.ironing_angle_fixed.value ? 0. : top_angle) + cfg.ironing_angle.value;
                for (const ExPolygon &ex : offset_ex(p.footprint, -float(scale_(inset)))) {
                    std::unique_ptr<Fill> f(Fill::new_from_type(line_pattern(cfg.ironing_pattern.value)));
                    f->set_bounding_box(object.bounding_box());
                    f->layer_id    = host->id();
                    f->z           = hz;
                    f->spacing     = spacing;
                    f->angle       = float(Geometry::deg2rad(angle));
                    f->fixed_angle = true;
                    f->link_max_length = coord_t(scale_(3. * spacing));
                    FillParams fp;
                    fp.density   = 1.f;
                    fp.monotonic = true;
                    Surface sf(stTop, ex);
                    Polylines lines;
                    try { lines = f->fill_surface(&sf, fp); } catch (const Slic3r::CriticalException &) { lines.clear(); }
                    for (const Polyline &pl : lines) {
                        Job j{ pl.points, P.n - 1, erIroning, &top_flow, 1., false };
                        j.mm3    = nozzle * ih;
                        j.width  = Flow::rounded_rectangle_extrusion_width_from_spacing(float(nozzle), float(ih));
                        j.height = float(ih);
                        jobs.push_back(std::move(j));
                    }
                }
            }
        }

        // Seams (audit P2): a closed loop starts near the seam of the loop printed before it (aligned / nearest / back), or
        // at its rearmost point for the first one and for "rear"; it ends a seam gap short of its start, like a planar loop.
        {
            const SeamPosition sp     = object.config().seam_position.value;
            const double       nozzle = pc.nozzle_diameter.values.empty() ? 0.4 : pc.nozzle_diameter.values.front();
            const double       gap    = std::max(0., cfg.seam_gap.get_abs_value(nozzle));
            bool  have_prev = false;
            Point prev;
            for (Job &job : jobs) {
                if (! job.closed || job.pts.size() < 3)
                    continue;
                size_t best = 0;
                if (sp == spRear || ! have_prev) {
                    for (size_t i = 1; i < job.pts.size(); ++ i)
                        if (job.pts[i].y() > job.pts[best].y() || (job.pts[i].y() == job.pts[best].y() && job.pts[i].x() < job.pts[best].x())) best = i;
                } else if (sp != spRandom) {
                    double bd = std::numeric_limits<double>::max();
                    for (size_t i = 0; i < job.pts.size(); ++ i) {
                        const double d = (job.pts[i] - prev).cast<double>().squaredNorm();
                        if (d < bd) { bd = d; best = i; }
                    }
                }
                std::rotate(job.pts.begin(), job.pts.begin() + best, job.pts.end());
                prev = job.pts.front(); have_prev = true;
                // Open it: the closing point, minus the seam gap.
                Polyline pl(job.pts);
                pl.points.push_back(job.pts.front());
                if (gap > EPSILON && pl.length() > scale_(4. * gap))
                    pl.clip_end(scale_(gap));
                job.pts    = pl.points;
                job.closed = false;
            }
        }

        // UNLAYERED_MOD: blend (see "blend" in the lift): the top B of the planar layers under this top, on a 0.1 mm raster over its
        // toolpaths, among the nodes of the same ramp step. Followed as it is, a planar step's riser was a jump in the curved layers
        // over it, and the nozzle face of a line on the lower side brushed the line beside it on the higher side by 0.17 mm.
        static const bool   no_blend = std::getenv("NPTOP_NO_BLEND") != nullptr;
        static const double blend_slope = [] { const char *e = std::getenv("NPTOP_BLEND_SLOPE"); return e ? std::atof(e) : 0.; }();
        static const int    blend_mode_env = [] { const char *e = std::getenv("NPTOP_BLEND_MODE"); return e ? std::atoi(e) : -1; }();
        static const double blend_r     = [] { const char *e = std::getenv("NPTOP_BLEND_R"); return e ? std::atof(e) : 0.4; }();
        static const double absorb_lo   = [] { const char *e = std::getenv("NPTOP_ABSORB_LO"); return e ? std::atof(e) : 0.4; }();
        static const double absorb_hi   = [] { const char *e = std::getenv("NPTOP_ABSORB_HI"); return e ? std::atof(e) : 1.6; }();
        // smooth base: the planar part is contoured down onto S - T (see band_contour_min), where it is kept from its bottom
        // up: only the absorb mode goes with it (the curved layers keep their depth)
        const double sb_min_l = np_smooth_base_min(object);
        const double sb_shift = sb_min_l >= 0. ? -0.5 * P.h + std::clamp(sb_min_l, 0., 0.5 * P.h) : 0.;
        // With the gradual base the lowest curved layer takes up what is left between it and the planar top under it (absorb,
        // mode 3); off, nothing changes (the other modes are experiments, NPTOP_BLEND_MODE)
        const int  blend_mode = blend_mode_env >= 0 ? blend_mode_env : sb_min_l >= 0. ? 3 : -1;
        const bool blend = ! no_blend && blend_mode >= 0 && ! (P.region != nullptr && P.region->zaa_enabled.value) && (sb_min_l < 0. || blend_mode == 3);
        struct BRaster { double x0 = 0, y0 = 0, g = 0.1; int nx = 0, ny = 0; std::vector<float> b; std::vector<signed char> c, km; } br;
        if (blend && ! jobs.empty()) {
            BoundingBox bb;
            for (const Job &job : jobs) for (const Point &pt : job.pts) bb.merge(pt);
            br.x0 = unscale<double>(bb.min.x()) - 0.6; br.y0 = unscale<double>(bb.min.y()) - 0.6;
            br.nx = int(std::ceil((unscale<double>(bb.max.x()) + 0.6 - br.x0) / br.g)) + 1;
            br.ny = int(std::ceil((unscale<double>(bb.max.y()) + 0.6 - br.y0) / br.g)) + 1;
            std::vector<float> raw(size_t(br.nx) * br.ny, std::numeric_limits<float>::quiet_NaN());
            br.c.assign(raw.size(), -1);
            br.km.assign(raw.size(), -1);
            const double s_lo = p.smin_lift - P.h, s_hi = p.smax + P.h;
            tbb::parallel_for(tbb::blocked_range<int>(0, br.ny), [&](const tbb::blocked_range<int> &rr) {
                for (int jy = rr.begin(); jy < rr.end(); ++ jy)
                    for (int ix = 0; ix < br.nx; ++ ix) {
                        const Vec2d q(br.x0 + ix * br.g, br.y0 + jy * br.g);
                        const int ci = int(std::lround((q.x() - G.x0) / G.g)), cj = int(std::lround((q.y() - G.y0) / G.g));
                        double bd = 1e30; int c = -1, km = -1;
                        for (int dj = -2; dj <= 2; ++ dj)
                            for (int di = -2; di <= 2; ++ di) {
                                const int qa = ci + di, qb = cj + dj;
                                if (! G.inside(qa, qb)) continue;
                                for (int v = G.first(qa, qb); v < G.last(qa, qb); ++ v) {
                                    const Cell &cl = G.cells[v];
                                    if (! cl.ok || (cl.patch != pid && cov_of[size_t(v)] != pid)) continue;
                                    const double d = std::hypot(G.cx(qa) - q.x(), G.cy(qb) - q.y());
                                    if (d < bd) { bd = d; c = cl.kclip; km = cl.kmin; }
                                }
                            }
                        if (c < 0) continue;
                        const double S = surface_in(q, s_lo, s_hi, patch_lower[pid] != 0);
                        if (std::isnan(S)) continue;
                        const double zc = S - (P.n - c) * P.h; // a planar layer is kept up to slice_z <= zc
                        const int    L  = int(std::upper_bound(slice_zs.begin(), slice_zs.end(), zc - sb_shift + 1e-6) - slice_zs.begin()) - 1;
                        if (L < 0) continue;
                        const size_t id = size_t(jy) * br.nx + ix;
                        // (smooth base: kept from its bottom + the minimum up, and lowered onto zc)
                        raw[id] = float(sb_min_l >= 0. ? std::min(layers[size_t(L)]->print_z, zc) : layers[size_t(L)]->print_z);
                        br.c[id] = (signed char) c;
                        br.km[id] = (signed char) km;
                    }
            });
            br.b.assign(raw.size(), std::numeric_limits<float>::quiet_NaN());
            // A cone over the steps: B(p) = max over q of B(q) - tan(a) |p - q|, a the max angle (NPTOP_BLEND_SLOPE, degrees). The
            // lowest curved layer then rises over the lower step to the corner of the next one at no more than the slope the head
            // is planned for (the layers over it even less), and never dips into a step (it is never under B itself).
            const double ta = std::tan(std::clamp(blend_slope > 0. ? blend_slope : P.max_angle, 1., 60.) * M_PI / 180.);
            const int    R  = std::max(1, int(std::ceil(1.05 * P.h / ta / br.g)));
            const int    Rmean = std::max(1, int(std::lround(blend_r / br.g)));
            tbb::parallel_for(tbb::blocked_range<int>(0, br.ny), [&](const tbb::blocked_range<int> &rr) {
                for (int jy = rr.begin(); jy < rr.end(); ++ jy)
                    for (int ix = 0; ix < br.nx; ++ ix) {
                        const size_t id = size_t(jy) * br.nx + ix;
                        if (std::isnan(raw[id])) continue;
                        float m = raw[id];
                        double sum = 0.; int cnt = 0;
                        const int Rm = blend_mode == 3 ? 0 : blend_mode == 0 ? R : Rmean;
                        for (int dj = -Rm; dj <= Rm; ++ dj)
                            for (int di = -Rm; di <= Rm; ++ di) {
                                const int a = ix + di, b = jy + dj;
                                if (a < 0 || b < 0 || a >= br.nx || b >= br.ny) continue;
                                const size_t q = size_t(b) * br.nx + a;
                                if (std::isnan(raw[q]) || br.c[q] != br.c[id]) continue;
                                if (blend_mode == 0) {
                                    if (raw[q] > m) m = std::max(m, float(raw[q] - ta * br.g * std::sqrt(double(di * di + dj * dj))));
                                } else if (di * di + dj * dj <= Rm * Rm) { sum += raw[q]; ++ cnt; }
                            }
                        if (blend_mode == 3) m = raw[id];
                        else if (blend_mode == 1) m = std::max(raw[id], float(sum / cnt));
                        else if (blend_mode == 2) m = float(sum / cnt);
                        br.b[id] = m;
                    }
            });
        }
        // Lift every toolpath (in parallel): samples and heights first, then one path per toolpath, metered per segment.
        std::vector<std::vector<std::unique_ptr<ExtrusionPath>>> lifted(jobs.size());
        std::vector<std::vector<int>> lifted_slot(jobs.size()); // per path: the layer it prints after by height, -1: with its curved layer
        // The slot of each sample of a line of curved layer k of this top.
        std::atomic<int> n_top_early(0), n_top_late(0);
        bool top_by_height = false;
        if (! by_height.empty())
            for (int u : p.cells) top_by_height |= by_height[size_t(P.n) - 1][size_t(u)] != 0;
        auto sample_slots = [&](int k, bool wall, const std::vector<Vec2d> &xy, const std::vector<double> &z, size_t ra, size_t rb) {
            std::vector<int> t(rb - ra + 1, -1);
            if (by_height.empty()) return t;
            std::vector<int> ends;
            if (k + 1 >= P.n) {
                // The top curved layer prints in one go, but for the ends of its walls that reach past its cells into a corner
                // (its outline goes up to 0.5 mm farther): where they run into what stands beside them by then, they print by
                // their height like the layers under them; where the layers still to come beside them (a top printed ahead of
                // its height) would pass under them, they wait for those.
                if (! wall && ! top_by_height) return t;
                const double zh = host->print_z;
                const double z1 = size_t(p.host) + 1 < layers.size() ? layers[size_t(p.host) + 1]->print_z : 1e30;
                const int    R  = int(std::ceil(0.5 / G.g));
                for (size_t i = ra; wall && i <= rb; ++ i) {
                    const int a = int(std::lround((xy[i].x() - G.x0) / G.g)), b = int(std::lround((xy[i].y() - G.y0) / G.g));
                    bool stands = false, comes = false;
                    for (int dj = -R; dj <= R; ++ dj)
                        for (int di = -R; di <= R; ++ di) {
                            if (! G.inside(a + di, b + dj) || std::hypot(G.cx(a + di) - xy[i].x(), G.cy(b + dj) - xy[i].y()) > 0.5) continue;
                            for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                                const Cell &q = G.cells[size_t(v)];
                                if (! q.hit || q.bot >= zh) continue;
                                const bool on = q.ok && q.patch >= 0 && q.kmin < P.n;
                                if (on && (q.patch == pid || cov_of[size_t(v)] == pid)) continue;
                                const double up = on ? (patches[size_t(q.patch)].host < p.host ? double(q.s) : -1e30) : std::min(double(q.s), zh);
                                stands |= up > z[i] + P.h + 0.1;
                                comes  |= p.cut_host > p.host && ! on && z[i] > z1 + 0.5 * P.h + 0.05 && q.s > z1 - 0.5 * P.h;
                            }
                        }
                    if (stands) {
                        // only over layers that are early there themselves
                        double best = 1e30; int bu = -1;
                        for (int dj = -3; dj <= 3; ++ dj)
                            for (int di = -3; di <= 3; ++ di) {
                                if (! G.inside(a + di, b + dj)) continue;
                                for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                                    const Cell &q = G.cells[size_t(v)];
                                    const double d = std::hypot(G.cx(a + di) - xy[i].x(), G.cy(b + dj) - xy[i].y());
                                    if (q.ok && q.patch == pid && std::abs(q.s - z[i]) < 1. && d < best) { best = d; bu = v; }
                                }
                            }
                        const int l = bu >= 0 && may_early[size_t(k)][size_t(bu)] && virt_of[G.cells[size_t(bu)].col] < 0 ? slot_at(z[i]) : -1;
                        if (l >= 0 && l < p.host) t[i - ra] = l;
                    } else if (comes) {
                        int l = p.host;
                        while (size_t(l) + 1 < layers.size() && layers[size_t(l) + 1]->print_z <= z[i] + 0.5 * P.h + 0.05 + 1e-6) ++ l;
                        if (l > p.host) t[i - ra] = l;
                    }
                }
                // one time per stretch (the lowest height's), and none for a speck
                for (size_t i0 = 0; i0 < t.size();) {
                    size_t i1 = i0;
                    while (i1 + 1 < t.size() && (t[i1 + 1] < 0) == (t[i0] < 0) && (t[i0] < 0 || (t[i1 + 1] > p.host) == (t[i0] > p.host))) ++ i1;
                    if (t[i0] >= 0) {
                        double len = 0.;
                        for (size_t i = i0; i < i1; ++ i) len += (xy[ra + i + 1] - xy[ra + i]).norm();
                        const int l = len < 0.25 ? -1 : *std::min_element(t.begin() + i0, t.begin() + i1 + 1);
                        for (size_t i = i0; i <= i1; ++ i) t[i] = l;
                        if (l >= 0) ++ (l > p.host ? n_top_late : n_top_early);
                    }
                    i0 = i1 + 1;
                }
                if (! top_by_height) return t;
                ends.swap(t);
                t.assign(rb - ra + 1, -1);
            }
            std::vector<char> can(t.size(), 1); // may be lengthened here
            const int due = k_layer(pid, k);
            // (by height on the very layer the rest of its curved layer is due, too: those pieces come first there, under the
            // pieces of the layers above; a top's own host is last, its shells print before any piece)
            auto slot_for = [&](double zz) { const int l = slot_at(zz); return l >= 0 && l <= due && l < p.host ? l : -1; };
            for (size_t i = ra; i <= rb; ++ i) {
                const int a = int(std::lround((xy[i].x() - G.x0) / G.g)), b = int(std::lround((xy[i].y() - G.y0) / G.g));
                double best = 1e30; int bu = -1;
                const int Rq = 6; // (the outline reaches up to 1 mm past the cells, the run-out farther)
                for (int dj = -Rq; dj <= Rq; ++ dj)
                    for (int di = -Rq; di <= Rq; ++ di) {
                        if (! G.inside(a + di, b + dj)) continue;
                        for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                            const Cell &q = G.cells[size_t(v)];
                            if (! q.ok || (q.patch != pid && cov_of[size_t(v)] != pid) || std::abs(q.s - (P.n - 1 - k) * P.h - z[i]) > 1.) continue;
                            const double d = std::hypot(G.cx(a + di) - xy[i].x(), G.cy(b + dj) - xy[i].y());
                            if (d < best) { best = d; bu = v; }
                        }
                    }
                can[i - ra] = bu >= 0 && may_early[size_t(k)][size_t(bu)];
                if (bu < 0 || ! by_height[size_t(k)][size_t(bu)]) continue;
                t[i - ra] = slot_for(z[i]);
                if (t[i - ra] < 0) continue;
                // Another top that is done by then and stands higher within the tip's reach (a band printed ahead of its height):
                // the piece prints with that top instead, under its layers above k. The planar part under it must be there by then.
                const int R = int(std::floor((P.tip_r + G.g + 0.5) / G.g + 1e-9)); // (a top's outline reaches up to 0.5 mm past its cells)
                int with = -1;
                for (int dj = -R; dj <= R; ++ dj)
                    for (int di = -R; di <= R; ++ di) {
                        if (di * di + dj * dj > R * R || ! G.inside(a + di, b + dj)) continue;
                        for (int v = G.first(a + di, b + dj); v < G.last(a + di, b + dj); ++ v) {
                            const Cell &q = G.cells[size_t(v)];
                            if (! q.ok || q.patch < 0 || q.kmin >= P.n || q.patch == pid) continue;
                            const bool   whole = cov_of[size_t(v)] < 0 || patches[size_t(cov_of[size_t(v)])].host <= t[i - ra];
                            const double up    = q.s - (whole ? 0. : (P.n - q.kmax) * P.h);
                            const int    hq    = patches[size_t(q.patch)].host;
                            if (hq <= t[i - ra] && std::abs(up - z[i]) < 1.5 && up > z[i] + 0.5 * P.h + 0.05 && (with < 0 || hq < with)) with = hq;
                        }
                    }
                if (with >= 0 && (size_t(with) + 1 >= layers.size() || layers[size_t(with) + 1]->print_z > z[i] - 0.5 * P.h - 1e-6))
                    t[i - ra] = with + int(layers.size());
            }
            // Runs too short to print well join a neighbour: first a short wait between two early runs goes early as well
            // (always clear), then a run under 0.6 mm takes the earlier of its neighbours' times.
            auto each_run = [&](double min_len, bool waits) {
                for (size_t i0 = 0; i0 < t.size();) {
                    size_t i1 = i0;
                    while (i1 + 1 < t.size() && t[i1 + 1] == t[i0]) ++ i1;
                    double len = 0.;
                    for (size_t i = i0; i <= i1 && i + 1 < t.size(); ++ i) len += (xy[ra + i + 1] - xy[ra + i]).norm();
                    if (len < min_len && (i0 > 0 || i1 + 1 < t.size()) && (t[i0] < 0) == waits) {
                        if (waits) {
                            if (std::all_of(can.begin() + i0, can.begin() + i1 + 1, [](char c) { return c != 0; }))
                                for (size_t i = i0; i <= i1; ++ i) t[i] = slot_for(z[ra + i]);
                        } else {
                            // the neighbour whose time suits its heights better; left alone if neither does
                            double lo = 1e30, hi = -1e30;
                            for (size_t i = i0; i <= std::min(i1 + 1, t.size() - 1); ++ i) { lo = std::min(lo, z[ra + i]); hi = std::max(hi, z[ra + i]); }
                            int to = -1; double bc = len < 0.3 ? 1e30 : 0.08;
                            for (int side = 0; side < 2; ++ side) {
                                if (side == 0 ? i0 == 0 : i1 + 1 >= t.size()) continue;
                                const int tl = side == 0 ? t[i0 - 1] : t[i1 + 1];
                                if (tl < 0) continue;
                                const int l = tl % int(layers.size());
                                const double zl = layers[size_t(l)]->print_z, zn = size_t(l) + 1 < layers.size() ? layers[size_t(l) + 1]->print_z : zl + P.h;
                                const double cost = std::max({ 0., zl - (0.5 * P.h + 0.05) - lo, hi - zn - (0.5 * P.h - 0.05) });
                                if (cost < bc) { bc = cost; to = tl; }
                            }
                            if (to >= 0) for (size_t i = i0; i <= i1; ++ i) t[i] = to;
                        }
                    }
                    i0 = i1 + 1;
                }
            };
            each_run(2., true);
            // A short piece beside the rest of its layer takes more of it, up to kPieceLen, as far as its time suits (a row of
            // dots where the two met). By height always clears; the layer under it is early that much farther (see by_height).
            for (size_t i0 = 0; i0 < t.size();) {
                size_t i1 = i0;
                while (i1 + 1 < t.size() && t[i1 + 1] == t[i0]) ++ i1;
                const size_t next = i1 + 1;
                if (t[i0] >= 0 && t[i0] < int(layers.size())) {
                    double len = 0.;
                    for (size_t i = i0; i < i1; ++ i) len += (xy[ra + i + 1] - xy[ra + i]).norm();
                    for (size_t i = i1 + 1; i < t.size() && t[i] < 0 && can[i] && len < kPieceLen && slot_for(z[ra + i]) == t[i0]; ++ i) {
                        len += (xy[ra + i] - xy[ra + i - 1]).norm(); t[i] = t[i0]; }
                    for (size_t i = i0; i > 0 && t[i - 1] < 0 && can[i - 1] && len < kPieceLen && slot_for(z[ra + i - 1]) == t[i0]; -- i) {
                        len += (xy[ra + i] - xy[ra + i - 1]).norm(); t[i - 1] = t[i0]; }
                }
                i0 = next;
            }
            each_run(2., true);
            each_run(0.6, false);
            // What is early for less than a piece, of whatever slots, beside line that prints with its layer stays with that line:
            // the turns of a fill dip a little lower than its lines and came out as a row of 0.15 mm dots.
            for (size_t i0 = 0; i0 < t.size();) {
                size_t i1 = i0;
                while (i1 + 1 < t.size() && (t[i1 + 1] < 0) == (t[i0] < 0)) ++ i1;
                if (t[i0] >= 0 && (i0 > 0 || i1 + 1 < t.size())) {
                    double len = 0.;
                    for (size_t i = i0; i < i1; ++ i) len += (xy[ra + i + 1] - xy[ra + i]).norm();
                    if (len < 0.4) std::fill(t.begin() + i0, t.begin() + i1 + 1, -1);
                }
                i0 = i1 + 1;
            }
            for (size_t i = 0; i < ends.size(); ++ i)
                if (t[i] < 0) t[i] = ends[i];
            return t;
        };
        std::vector<std::vector<char>>              job_keep(jobs.size()); // empty: every sample is printed
        std::vector<double>                         job_top(jobs.size(), -1e30);
        std::vector<std::vector<Vec2d>>             job_xy(jobs.size());
        std::vector<std::vector<double>>            job_z(jobs.size());
        std::vector<std::vector<float>>             job_t(jobs.size()); // per sample: the curved layers' local thickness / h (empty: h)
        const double tlim_env = std::tan(std::min(89., P.max_angle + 3.) * M_PI / 180.);
        // (after a raise the envelope is a little flatter: a raised run lies on the envelope slope over its whole
        // length, and the G-code rounding of a long chord must not tip it over the limit)
        const double tlim_raise = std::tan(std::min(89., P.max_angle + 2.5) * M_PI / 180.);
        auto upper_envelope = [](const std::vector<Vec2d> &xy, std::vector<double> &z, double tlim) {
            for (size_t i = 1; i < xy.size(); ++ i)
                z[i] = std::max(z[i], z[i - 1] - tlim * (xy[i] - xy[i - 1]).norm());
            for (size_t i = xy.size() - 1; i -- > 0;)
                z[i] = std::max(z[i], z[i + 1] - tlim * (xy[i + 1] - xy[i]).norm());
        };
        tbb::parallel_for(tbb::blocked_range<size_t>(0, jobs.size()), [&](const tbb::blocked_range<size_t> &range) {
            for (size_t j = range.begin(); j < range.end(); ++ j) {
                const Job   &job   = jobs[j];
                const int    k     = job.k;
                const double depth = (P.n - 1 - k) * P.h;
                Points pts = job.pts;
                if (job.closed && ! pts.empty()) pts.push_back(pts.front());
                if (pts.size() < 2)
                    continue;
                std::vector<Vec2d> &xy = job_xy[j];
                for (size_t i = 0; i + 1 < pts.size(); ++ i) {
                    const Vec2d a = unscale(pts[i]), b = unscale(pts[i + 1]);
                    const int   ns = std::max(1, int(std::ceil((b - a).norm() / kResample)));
                    for (int s = 0; s < ns; ++ s) xy.push_back(a + (b - a) * (double(s) / ns));
                }
                xy.push_back(unscale(pts.back()));
                // A point on the very outline can graze the side wall and hit the BOTTOM face (seen on a test part:
                // a loop point at the object's edge read S = 0 and was lifted to z = -0.6). Only a hit within
                // this patch's own surface range counts; a miss or a stray hit takes the nearest good one.
                std::vector<double> &z = job_z[j];
                z.assign(xy.size(), 0.);
                std::vector<char>   good(xy.size(), 0);
                const double        s_lo = p.smin_lift - P.h, s_hi = p.smax + P.h;
                for (size_t i = 0; i < xy.size(); ++ i) {
                    const double s = surface_in(xy[i], s_lo, s_hi, patch_lower[pid] != 0);
                    if (! std::isnan(s) && s >= s_lo && s <= s_hi) { z[i] = s; good[i] = 1; }
                }
                {
                    double last = std::numeric_limits<double>::quiet_NaN();
                    for (size_t i = 0; i < xy.size(); ++ i) {          // forward: carry the last good height
                        if (good[i]) last = z[i]; else z[i] = last;
                    }
                    last = std::numeric_limits<double>::quiet_NaN();
                    for (size_t i = xy.size(); i -- > 0;) {           // backward: fill a bad start
                        if (good[i]) last = z[i]; else if (std::isnan(z[i])) z[i] = last;
                    }
                }
                for (double &v : z)
                    if (std::isnan(v)) v = p.smax;
                const std::vector<double> z_mesh = z; // the surface as sampled (the planar cut is sliced from the mesh)
                const std::vector<char>   z_good = good;
                // Spikes (audit P0: an outline sample hit a higher part of the same top, 0.33-0.40 mm over 0.1 mm): a sample
                // is checked against the top's own cells around it and against its neighbours on the path, and an outlier
                // is re-interpolated from the good samples either side.
                {
                    const double tmax = std::tan(P.max_angle * M_PI / 180.);
                    std::vector<char> bad(xy.size(), 0);
                    const int Rq = p.runout.empty() ? 2 : 6;
                    for (size_t i = 0; i < xy.size(); ++ i) {
                        bool on_runout = false;
                        if (! p.runout.empty())
                            for (const ExPolygon &e : p.runout[size_t(k)]) on_runout |= e.contains(Point::new_scale(xy[i]));
                        const int ci = int(std::lround((xy[i].x() - G.x0) / G.g)), cj = int(std::lround((xy[i].y() - G.y0) / G.g));
                        double best_d = 1e30, ref = 0.;
                        for (int dj = -Rq; dj <= Rq; ++ dj)
                            for (int di = -Rq; di <= Rq; ++ di) {
                                if (! on_runout && (std::abs(di) > 2 || std::abs(dj) > 2)) continue;
                                const int qa = ci + di, qb = cj + dj;
                                if (qa < 0 || qa >= G.nx || qb < 0 || qb >= G.ny) continue;
                                for (int v = G.first(qa, qb); v < G.last(qa, qb); ++ v) {
                                    const Cell &q = G.cells[v];
                                    if (! q.ok || (q.patch != pid && cov_of[size_t(v)] != pid)) continue;
                                    const double d = std::hypot(G.cx(qa) - xy[i].x(), G.cy(qb) - xy[i].y());
                                    if (d < best_d) { best_d = d; ref = q.s; }
                                }
                            }
                        if (on_runout && best_d < 1e29)
                            z[i] = ref - tmax * best_d; // the top carried on
                        else if (best_d < 1e29 && std::abs(z[i] - ref) > 0.5 * P.h + tmax * best_d)
                            bad[i] = 1;
                        // Past the top's edge the surface falls away more steeply than the top; a sample there stays
                        // within the top's slope of its nearest cell (dome: a gap-fill end dipped 0.05 mm under the
                        // neighbouring line).
                        else if (best_d < 1e29 && best_d > 0.5 * G.g)
                            z[i] = std::max(z[i], ref - tmax * best_d);
                    }
                    for (size_t i = 1; i + 1 < xy.size(); ++ i) {
                        if (bad[i]) continue;
                        const double d0 = (xy[i] - xy[i - 1]).norm(), d1 = (xy[i + 1] - xy[i]).norm();
                        const double e0 = z[i] - z[i - 1], e1 = z[i] - z[i + 1];
                        // above (or below) both neighbours by more than the slope allows: a spike
                        if ((e0 > tmax * d0 + 0.1 * P.h && e1 > tmax * d1 + 0.1 * P.h) || (e0 < -(tmax * d0 + 0.1 * P.h) && e1 < -(tmax * d1 + 0.1 * P.h)))
                            bad[i] = 1;
                    }
                    if (std::count(bad.begin(), bad.end(), char(1)) < std::ptrdiff_t(xy.size())) {
                        std::vector<double> s(xy.size(), 0.);
                        for (size_t i = 1; i < xy.size(); ++ i) s[i] = s[i - 1] + (xy[i] - xy[i - 1]).norm();
                        for (size_t i = 0; i < xy.size(); ++ i) {
                            if (! bad[i]) continue;
                            size_t a = i, b = i;
                            while (a > 0 && bad[a]) -- a;
                            while (b + 1 < xy.size() && bad[b]) ++ b;
                            if (bad[a]) z[i] = z[b];
                            else if (bad[b]) z[i] = z[a];
                            else z[i] = z[a] + (z[b] - z[a]) * (s[i] - s[a]) / std::max(1e-9, s[b] - s[a]);
                        }
                    }
                }
                // Steps (audit: Benchy 98 segments at 50-60 deg, +-0.11-0.15 mm over 0.09 mm, where an outline sample reads
                // another part of the surface): no segment may be steeper than the max angle + 3 deg. Only ever raised (the
                // upper envelope), so a step is bridged a little above the surface instead of dipping into material.
                upper_envelope(xy, z, tlim_env);
                // UNLAYERED_MOD: blend. The planar layers under a top stop where the surface is (n - kclip) h above their slice
                // plane: their top B steps by a layer along a slope, up to half a layer above or below S - (n - kclip) h. Curved
                // layers at fixed depths left that as air (or a squeeze) under the lowest one, a sawtooth of wedges under every
                // sloped rim. Instead the height from B to the surface is shared out evenly among the curved layers over it:
                // the lowest one starts exactly on the planar steps, each one above it follows them less and the top one is the
                // surface, every layer (B to S) / (n - kclip) thick, 0.83 to 1.17 h, metered to that. A layer moves at most h/6
                // per layer under the top from where it was, well within the clearance planned for. B is smoothed along the
                // path over a bead (the step's riser). NPTOP_NO_BLEND=1: fixed depths, constant flow, as before.
                std::vector<float> &tt = job_t[j];
                if (blend && ! br.b.empty() && job.role != erIroning) {
                    const size_t ns = xy.size();
                    std::vector<double> Bs(ns, std::numeric_limits<double>::quiet_NaN());
                    std::vector<int>    cc(ns, -1);
                    for (size_t i = 0; i < ns; ++ i) {
                        const int ix = int(std::lround((xy[i].x() - br.x0) / br.g)), jy = int(std::lround((xy[i].y() - br.y0) / br.g));
                        if (ix < 0 || jy < 0 || ix >= br.nx || jy >= br.ny) continue;
                        const size_t id = size_t(jy) * br.nx + ix;
                        if (std::isnan(br.b[id]) || br.c[id] > k) continue;
                        Bs[i] = br.b[id]; cc[i] = br.c[id];
                    }
                    tt.assign(ns, 1.f);
                    if (blend_mode == 3) {
                        // absorb: every layer stays at its depth; the lowest one over a node reaches down to the planar top B
                        // under it, metered to that gap (the planar steps' wedges filled with plastic, no Z moved)
                        for (size_t i = 0; i < ns; ++ i) {
                            z[i] -= depth;
                            const int ix = int(std::lround((xy[i].x() - br.x0) / br.g)), jy = int(std::lround((xy[i].y() - br.y0) / br.g));
                            if (ix < 0 || jy < 0 || ix >= br.nx || jy >= br.ny) continue;
                            const size_t id = size_t(jy) * br.nx + ix;
                            if (std::isnan(br.b[id]) || br.km[id] != k) continue;
                            tt[i] = float(std::clamp((z[i] - double(br.b[id])) / P.h, absorb_lo, absorb_hi));
                        }
                    } else
                    for (size_t i = 0; i < ns; ++ i) {
                        double t = P.h;
                        if (! std::isnan(Bs[i])) {
                            // (clamped, never dropped back to h: a fallback to the fixed depth dropped a layer by a sixth of
                            // a layer where B came close to the surface, under the lines beside it)
                            t = std::clamp((z[i] - Bs[i]) / double(P.n - cc[i]), 0.6 * P.h, 1.4 * P.h);
                        }
                        tt[i] = float(t / P.h);
                        z[i] -= (P.n - 1 - k) * t;
                    }
                } else
                    for (double &v : z)
                        v -= depth;
                // A closed loop starts (and ends) at its flattest point: a seam on a slope shows as a step
                // where the start and the end of the bead meet at different heights in the preview.
                if (job.closed && xy.size() > 3) {
                    const size_t m = xy.size() - 1; // xy.back() == xy.front()
                    size_t best = 0;
                    double best_s = std::numeric_limits<double>::max();
                    for (size_t i = 0; i < m; ++ i) {
                        const double s = std::abs(z[(i + 1) % m] - z[(i + m - 1) % m]);
                        if (s < best_s - 1e-9) { best_s = s; best = i; }
                    }
                    if (best != 0) {
                        std::vector<Vec2d>  xy2;
                        std::vector<double> z2;
                        std::vector<float>  t2;
                        for (size_t i = 0; i <= m; ++ i) {
                            xy2.push_back(xy[(best + i) % m]); z2.push_back(z[(best + i) % m]);
                            if (! tt.empty()) t2.push_back(tt[(best + i) % m]);
                        }
                        xy.swap(xy2);
                        z.swap(z2);
                        if (! tt.empty()) tt.swap(t2);
                    }
                }
            }
        });

        // Within one curved layer, on a slope, a line closer to an earlier bead of that layer than the line spacing lies
        // lower than that bead, and the nozzle face presses into it (Benchy roof and bow, 0.05-0.07 mm). A gap-fill line
        // within 0.75 of its width of an earlier bead (lower by more than a small tolerance) is trimmed there in the top
        // curved layer (the gap beside the bead is narrower than a line) and raised to it in the layers under the top. Any
        // other path whose centre runs over an earlier bead (within half its width) is raised to it (never lowered, by at
        // most half a layer), then the upper slope envelope again.
        tbb::parallel_for(tbb::blocked_range<int>(0, P.n), [&](const tbb::blocked_range<int> &range) {
            constexpr double cg = 0.1; // mm, height map cell
            const double     tol = 0.03, max_raise = 0.5 * P.h;
            for (int k = range.begin(); k < range.end(); ++ k) {
                BoundingBoxf bb;
                for (size_t j = 0; j < jobs.size(); ++ j)
                    if (jobs[j].k == k)
                        for (const Vec2d &q : job_xy[j]) bb.merge(q);
                if (! bb.defined)
                    continue;
                const double ox = bb.min.x() - 1., oy = bb.min.y() - 1.;
                const int    nx = int(std::ceil((bb.max.x() - ox + 1.) / cg)) + 1, ny = int(std::ceil((bb.max.y() - oy + 1.) / cg)) + 1;
                std::vector<float> hm(size_t(nx) * size_t(ny), -std::numeric_limits<float>::max());
                for (size_t j = 0; j < jobs.size(); ++ j) {
                    const Job &job = jobs[j];
                    if (job.k != k || job.role == erIroning || job_xy[j].empty())
                        continue;
                    const std::vector<Vec2d> &xy = job_xy[j];
                    std::vector<double>      &z  = job_z[j];
                    // A short piece (a wall fragment of a speck of footprint, under 2 mm) is trimmed like a gap fill.
                    double len = 0.;
                    for (size_t i = 0; i + 1 < xy.size() && len < 2.; ++ i) len += (xy[i + 1] - xy[i]).norm();
                    // Only the top curved layer is trimmed: under it a trimmed gap fill leaves a void that nothing fills
                    // (a whole layer missing along a shingled band seam), while a raised one is just covered by the
                    // next curved layer.
                    const bool   thin = job.gap || len < 2.;
                    const bool   trim = thin && k == P.n - 1;
                    const double r  = (thin ? 0.75 : 0.5) * (job.width > 0.f ? double(job.width) : job.flow->width());
                    const int    rc = int(std::ceil(r / cg));
                    bool raised = false;
                    std::vector<char> keep;
                    for (size_t i = 0; i < xy.size(); ++ i) {
                        const int ci = int((xy[i].x() - ox) / cg), cj = int((xy[i].y() - oy) / cg);
                        float m = -std::numeric_limits<float>::max();
                        for (int dj = -rc; dj <= rc; ++ dj)
                            for (int di = -rc; di <= rc; ++ di) {
                                const int a = ci + di, b = cj + dj;
                                if (a < 0 || b < 0 || a >= nx || b >= ny) continue;
                                if (std::hypot(ox + (a + 0.5) * cg - xy[i].x(), oy + (b + 0.5) * cg - xy[i].y()) > r) continue;
                                m = std::max(m, hm[size_t(a) * ny + b]);
                            }
                        if (m > -1e30f && z[i] < double(m) - tol) {
                            // (UNLAYERED_MOD: a gap line up to 0.4 layers lower is raised to its neighbour too: dropping it left the gap open,
                            // a 0.25 mm groove along the middle of Benchy's bow rim)
                            if (trim && z[i] < double(m) - 0.4 * P.h) {
                                if (keep.empty()) keep.assign(xy.size(), 1);
                                keep[i] = 0;
                            } else {
                                z[i] = std::max(z[i], std::min(double(m) - tol, z[i] + max_raise));
                                raised = true;
                            }
                        }
                    }
                    if (raised)
                        upper_envelope(xy, z, tlim_raise);
                    job_keep[j] = keep;
                    for (size_t i = 0; i < xy.size(); ++ i) {
                        if (! keep.empty() && ! keep[i])
                            continue;
                        const int ci = std::clamp(int((xy[i].x() - ox) / cg), 0, nx - 1), cj = std::clamp(int((xy[i].y() - oy) / cg), 0, ny - 1);
                        float &h = hm[size_t(ci) * ny + cj];
                        h = std::max(h, float(z[i]));
                    }
                }
            }
        });

        tbb::parallel_for(tbb::blocked_range<size_t>(0, jobs.size()), [&](const tbb::blocked_range<size_t> &range) {
            for (size_t j = range.begin(); j < range.end(); ++ j) {
                const Job                 &job    = jobs[j];
                const std::vector<Vec2d>  &xy_all = job_xy[j];
                const std::vector<double> &z_all  = job_z[j];
                const std::vector<char>   &keep   = job_keep[j];
                // The kept runs of samples (a trimmed gap fill can fall apart; pieces under 0.3 mm are dropped).
                for (size_t i0 = 0; i0 < xy_all.size();) {
                    if (! keep.empty() && ! keep[i0]) { ++ i0; continue; }
                    size_t i1 = i0;
                    while (i1 + 1 < xy_all.size() && (keep.empty() || keep[i1 + 1])) ++ i1;
                    const size_t ra = i0, rb = i1;
                    i0 = i1 + 1;
                    if (rb == ra)
                        continue;
                    if (! keep.empty()) {
                        double len = 0.;
                        for (size_t i = ra; i < rb; ++ i) len += (xy_all[i + 1] - xy_all[i]).norm();
                        if (len < 0.3)
                            continue;
                    }
                    // cut where the print time changes; the pieces share the sample they meet at
                    const std::vector<int> when = sample_slots(job.k, is_perimeter(job.role), xy_all, z_all, ra, rb);
                    for (size_t w0 = 0; w0 < rb - ra;) {
                    size_t w1 = w0 + 1;
                    while (w1 < rb - ra && when[w1] == when[w0]) ++ w1;
                    const int piece_slot = when[w0];
                    const size_t g0 = ra + w0; // the piece's first sample in xy_all
                    const std::vector<Vec2d>  xy(xy_all.begin() + ra + w0, xy_all.begin() + ra + w1 + 1);
                    const std::vector<double> z(z_all.begin() + ra + w0, z_all.begin() + ra + w1 + 1);
                    w0 = w1;
                    // Constant flow (metering the first layer is complicated for very little gain). The planar
                    // part is the model sliced as if its top were T lower, so the gap under the first curved layer is one
                    // layer on average (h/2 .. 3h/2).
                    static const double melt_flow = [] { const char *e = std::getenv("NPTOP_MELT_FLOW"); return e ? std::atof(e) : 0.1; }();
                    std::vector<double> s_all;
                    if (job.melt0 > 0. || job.melt1 > 0.) {
                        s_all.assign(xy_all.size(), 0.);
                        for (size_t i = 1; i < xy_all.size(); ++ i) s_all[i] = s_all[i - 1] + (xy_all[i] - xy_all[i - 1]).norm();
                    }
                    const std::vector<float> &t_all = job_t[j];
                    auto seg_ratio = [&](size_t i) {
                        double r = t_all.empty() ? 1. : 0.5 * (double(t_all[g0 + i]) + double(t_all[g0 + i + 1]));
                        if (s_all.empty()) return r;
                        const double m = 0.5 * (s_all[g0 + i] + s_all[g0 + i + 1]);
                        return (m < job.melt0 || m > s_all.back() - job.melt1) ? melt_flow : r;
                    };
                    // Vertices + per-segment flow; a vertex is dropped only if every sample its chord replaces
                    // stays within kCollinearTol and the flow on both sides agrees within kFlowStep.
                    std::vector<Vec3d> run{ Vec3d(xy[0].x(), xy[0].y(), z[0]) };
                    std::vector<float> flows;
                    std::vector<Vec3d> skipped;
                    for (size_t i = 0; i + 1 < xy.size(); ++ i) {
                        const double r = seg_ratio(i);
                        const Vec3d  q(xy[i + 1].x(), xy[i + 1].y(), z[i + 1]);
                        bool merge = false;
                        if (run.size() >= 2 && skipped.size() < 400 && std::abs(flows.back() - r) <= kFlowStep) {
                            const Vec3d &anchor = run[run.size() - 2];
                            if ((q - anchor).dot(run.back() - anchor) > 0 && (q - anchor).squaredNorm() > 0.) {
                                merge = Linef3::distance_to_infinite_squared(run.back(), anchor, q) < kCollinearTol * kCollinearTol;
                                for (size_t s = 0; merge && s < skipped.size(); ++ s)
                                    merge = Linef3::distance_to_infinite_squared(skipped[s], anchor, q) < kCollinearTol * kCollinearTol;
                            }
                        }
                        if (merge) {
                            skipped.push_back(run.back());
                            run.back() = q;
                        } else {
                            run.push_back(q);
                            flows.push_back(float(r));
                            skipped.clear();
                        }
                    }
                    if (run.size() < 2)
                        continue;
                    const double base_mm3 = job.mm3 > 0. ? job.mm3 : job.flow->mm3_per_mm() * job.flow_scale;
                    auto path = std::make_unique<ExtrusionPath>(job.role, base_mm3, job.width > 0.f ? job.width : float(job.flow->width()),
                                                                job.height > 0.f ? job.height : float(P.h));
                    Polyline3 pl3;
                    double    zt = -1e30;
                    for (const Vec3d &q : run) {
                        pl3.append(Point3(coord_t(scale_(q.x())), coord_t(scale_(q.y())), coord_t(scale_(q.z() - hz))));
                        zt = std::max(zt, q.z());
                    }
                    path->polyline        = std::move(pl3);
                    path->z_contoured     = true;
                    path->nonplanar_shell = true;
                    if (std::any_of(flows.begin(), flows.end(), [](float f) { return std::abs(f - 1.f) > 1e-4f; }))
                        path->np_flow = std::move(flows);
                    lifted[j].push_back(std::move(path));
                    lifted_slot[j].push_back(piece_slot);
                    job_top[j] = std::max(job_top[j], zt);
                    }
                }
            }
        });

        // One child collection per curved layer k, in print order: the G-code writes each as its own layer.
        auto shell = std::make_unique<ExtrusionEntityCollection>();
        shell->no_sort = true;
        for (int k = 0; k < P.n; ++ k) {
            auto layer_k = new ExtrusionEntityCollection();
            layer_k->no_sort = true;
            shell->entities.push_back(layer_k);
        }
        bool any = false;
        if (std::getenv("NPTOP_DEBUG") != nullptr && n_top_early + n_top_late > 0)
            std::fprintf(stderr, "np print times: top %d: %d ends of its top layer's walls early, %d later\n", pid, int(n_top_early), int(n_top_late));
        size_t host_ri = 0;
        while (host_ri < host->regions().size() && host->regions()[host_ri] != layerm) ++ host_ri;
        for (size_t j = 0; j < lifted.size(); ++ j)
            for (size_t ip = 0; ip < lifted[j].size(); ++ ip) {
                std::unique_ptr<ExtrusionPath> &path = lifted[j][ip];
                stats.max_shell_z = std::max(stats.max_shell_z, job_top[j]);
                if (const int t = lifted_slot[j][ip], l = t < 0 ? t : t % int(layers.size()); l >= 0 && host_ri < layers[size_t(l)]->regions().size()) {
                    if (t != l) { // with another top's layers, at its host
                        auto with = std::make_unique<ExtrusionEntityCollection>();
                        with->no_sort = true;
                        for (int k = 0; k < P.n; ++ k) {
                            auto *c = new ExtrusionEntityCollection();
                            c->no_sort = true;
                            with->entities.push_back(c);
                        }
                        const coord_t dz = coord_t(scale_(hz - layers[size_t(l)]->print_z));
                        for (Point3 &pt : path->polyline.points) pt.z() += dz;
                        static_cast<ExtrusionEntityCollection *>(with->entities[size_t(jobs[j].k)])->entities.push_back(path.release());
                        with_top.emplace_back(layers[size_t(l)]->regions()[host_ri], std::move(with));
                        ++ stats.shell_paths;
                        any = true;
                        continue;
                    }
                    pieces.push_back({ l, host_ri, jobs[j].k, hz, std::move(path) });
                    ++ stats.shell_paths;
                    any = true;
                    continue;
                }
                static_cast<ExtrusionEntityCollection *>(shell->entities[jobs[j].k])->entities.push_back(path.release());
                ++ stats.shell_paths;
                any = true;
            }
        if (! any)
            continue;
        {
            // What the top curved layer covers: only there is the planar part "under the shell" (no top of its own).
            Polygons cov = offset(top_fill_lines, float(0.5 * top_flow.scaled_width()));
            append(cov, offset(top_loop_lines, float(0.5 * ext_flow.scaled_width())));
            patch_cover[pid] = closing_ex(cov, float(0.5 * top_flow.scaled_spacing()));
            append(out.cover, patch_cover[pid]);
        }
        // UNLAYERED_MOD: staggered tops: a curved layer due before the host goes to its own layer (same region), heights from there.
        for (int k = 0; k + 1 < P.n; ++ k) {
            const int l = k_layer(pid, k);
            auto     *src = static_cast<ExtrusionEntityCollection *>(shell->entities[size_t(k)]);
            if (l >= p.host || src->entities.empty()) continue;
            size_t ri = 0;
            while (ri < host->regions().size() && host->regions()[ri] != layerm) ++ ri;
            if (ri >= layers[size_t(l)]->regions().size()) continue;
            const coord_t dz = coord_t(scale_(hz - layers[size_t(l)]->print_z));
            auto e = std::make_unique<ExtrusionEntityCollection>();
            e->no_sort = true;
            for (int j = 0; j < P.n; ++ j) {
                auto *c = new ExtrusionEntityCollection();
                c->no_sort = true;
                e->entities.push_back(c);
            }
            for (ExtrusionEntity *x : src->entities)
                for (Point3 &pt : static_cast<ExtrusionPath *>(x)->polyline.points) pt.z() += dz;
            static_cast<ExtrusionEntityCollection *>(e->entities[size_t(k)])->entities.swap(src->entities);
            early.emplace_back(layers[size_t(l)]->regions()[ri], std::move(e));
        }
        shells.emplace_back(layerm, std::move(shell));
        shell_pid.push_back(pid);
        ++ stats.patches;
        stats.curved_layers = std::max<size_t>(stats.curved_layers, size_t(P.n));
    }

    const auto t_clip = std::chrono::steady_clock::now();

    // ---- the planar part: the model as if its top were T lower, clipped at SLICE level (before perimeters and
    // infill, so every planar layer gets its normal closed walls, infill and its own top layers). Requirement: "all the
    // printing before that must be the same as if a thickness were simply taken off the top of the model".
    // Inside the footprint, a layer keeps material where the surface is at least (n - kclip) h above its slice
    // plane: that is the model's cross-section (n - kclip) h higher up, which for one top surface with nothing
    // above it is exactly the slice of the model offset down by T (kclip > 0 only on the clearance ramp).
    std::vector<ExPolygons> cut(layers.size());
    // With Z contouring on, the planar part is Z-contoured down onto the band's bottom (S - T) like a top surface, so
    // a layer keeps material wherever its BOTTOM is under S - T (less the thinnest a contoured layer may get), not only
    // where its top is within h/2 of it: the planar part then always reaches the band, never stops a step short of it,
    // and Z contouring lowers what sticks up (ContourZ.cpp, NonplanarZaaLimits::band_bottom).
    // UNLAYERED_MOD: smooth base: the same with Z contouring off (only the planar layer under a band is contoured, see
    // band_contour_min), never thinner than np_smooth_base_min.
    const double sb_min      = np_smooth_base_min(object);
    const bool   zaa_on      = P.region != nullptr && P.region->zaa_enabled.value;
    const bool   zaa_to_band = zaa_on || sb_min >= 0.;
    const double zc_shift    = zaa_on ? -0.5 * P.h + std::clamp(P.region->zaa_min_z.value, 0., 0.5 * P.h) :
                               zaa_to_band ? -0.5 * P.h + std::clamp(sb_min, 0., 0.5 * P.h) : 0.;
    // UNLAYERED_MOD: gradual base (see NpFan): the warp per node, and per layer where a warped layer is kept under a band
    // (a layer whose bottom prints a hair under the band's bottom U or lower; the rule above is that for the unwarped layer)
    // smooth base without Z contouring: a planar layer is kept by its bottom only where the curved beads are over it (it is
    // contoured down onto them there); past their edge it is cut as without it (kept by its bottom, nothing lowered it there:
    // it stood up to 0.21 mm into the band's lowest beads beside it, which brushed it)
    const bool sb_only = sb_min >= 0. && ! zaa_on && std::getenv("NPTOP_SB_COVER") != nullptr; // (tried: no better)
    std::shared_ptr<NpFan>  fan;
    std::vector<ExPolygons> fan_keep(layers.size());
    if (np_gradual_base(object) && sb_min >= 0. && ! zaa_on) {
        static const double fan_layers = [] { const char *e = std::getenv("NPTOP_FAN_D"); return e ? std::atof(e) : 10.; }();
        static const double fan_rho    = [] { const char *e = std::getenv("NPTOP_FAN_RHO"); return e ? std::atof(e) : 0.4; }();
        static const double fan_lmax   = [] { const char *e = std::getenv("NPTOP_FAN_L"); return e ? std::atof(e) : 2.; }();
        static const double fan_kd     = [] { const char *e = std::getenv("NPTOP_FAN_KD"); return e ? std::atof(e) : 1.0; }();
        static const double fan_floor_max = [] { const char *e = std::getenv("NPTOP_FAN_FLOOR"); return e ? std::atof(e) : 15.; }();
        static const double fan_kl     = [] { const char *e = std::getenv("NPTOP_FAN_KL"); return e ? std::atof(e) : 0.1; }();
        static const bool   fan_ext    = std::getenv("NPTOP_FAN_EXT") != nullptr; // (the curved layers print by their height: rarely room)
        fan = std::make_shared<NpFan>();
        NpFan &F = *fan;
        F.x0 = G.x0; F.y0 = G.y0; F.g = G.g; F.nx = G.nx; F.ny = G.ny; F.head = G.head; F.cnt = G.cnt;
        F.h = P.h; F.tmin = sb_min;
        F.nodes.assign(G.cells.size(), NpFan::Node{});
        const double Dmax = fan_layers * P.h;
        const auto is_top = [&G](const Cell &c) { return c.ok && c.patch >= 0; };
        for (size_t v = 0; v < G.cells.size(); ++ v) {
            const Cell &c = G.cells[v];
            NpFan::Node &n = F.nodes[v];
            n.bot = c.bot; n.top = c.s; n.mat = c.hit;
            if (! is_top(c)) continue;
            n.U = float(c.s - (P.n - c.kclip) * P.h);
            // the floor: the highest level the planar layers under this top go on beside it into material no top's band covers
            // (a deck beside a rim standing on it): the warp is the identity there
            double floor_z = c.bot + 2. * P.h;
            const int ci = G.ci(c), cj = G.cj(c);
            for (int dj = -2; dj <= 2; ++ dj)
                for (int di = -2; di <= 2; ++ di) {
                    if ((di == 0 && dj == 0) || di * di + dj * dj > 5 || ! G.inside(ci + di, cj + dj)) continue;
                    for (int u = G.first(ci + di, cj + dj); u < G.last(ci + di, cj + dj); ++ u) {
                        const Cell &q = G.cells[size_t(u)];
                        if (! q.hit || is_top(q)) continue;
                        const double ov = std::min(double(q.s), double(n.U));
                        if (ov > std::max(double(q.bot), double(c.bot)) + 1e-6) floor_z = std::max(floor_z, ov);
                    }
                }
            // to a floor: every layer of a rim over the deck it stands on; no floor: a depth limit
            const bool has_floor = floor_z > c.bot + 2. * P.h + 1e-6;
            n.D = float(std::clamp(double(n.U) - floor_z, 0., has_floor ? fan_floor_max : Dmax));
            n.fan = true;
        }
        // D may only grow slowly from node to node (a rim's outer side, out of reach of the deck beside its inner side, took the
        // full depth: the layers leaned sideways across the rim)
        const auto neighbours = [&](size_t v, const std::function<void(size_t, double)> &fn) {
            const Cell &c = G.cells[v];
            const int ci = G.ci(c), cj = G.cj(c);
            for (int dj = -1; dj <= 1; ++ dj)
                for (int di = -1; di <= 1; ++ di) {
                    if ((di == 0 && dj == 0) || ! G.inside(ci + di, cj + dj)) continue;
                    for (int u = G.first(ci + di, cj + dj); u < G.last(ci + di, cj + dj); ++ u)
                        if (F.nodes[size_t(u)].fan && std::abs(F.nodes[size_t(u)].U - F.nodes[v].U) < 1.5f)
                            fn(size_t(u), G.g * std::hypot(double(di), double(dj)));
                }
        };
        for (int pass = 0; pass < 60; ++ pass) {
            bool changed = false;
            const bool fwd = pass % 2 == 0;
            for (size_t k = 0; k < G.cells.size(); ++ k) {
                const size_t v = fwd ? k : G.cells.size() - 1 - k;
                if (! F.nodes[v].fan) continue;
                neighbours(v, [&](size_t u, double dist) {
                    const float lim = F.nodes[u].D + float(fan_kd * dist);
                    if (lim < F.nodes[v].D - 1e-4f) { F.nodes[v].D = lim; changed = true; }
                });
            }
            if (! changed) break;
        }
        // rho: as low as the room above U allows (the warped top layer is a nominal layer up to (1 - rho) D / (2 rho) over U,
        // printed before the band: within the slice the model has there, T over U, and before the band's host)
        // (lam: the lowering of the top layer, (1 - rho) D / (2 rho); without more area than the model's slices it stays within
        // the slice T over U)
        std::vector<float> lam(G.cells.size(), 0.f);
        for (size_t v = 0; v < G.cells.size(); ++ v) {
            NpFan::Node &n = F.nodes[v];
            if (! n.fan) continue;
            const Cell &c = G.cells[v];
            double L = fan_ext ? fan_lmax : std::min(fan_lmax, (P.n - c.kclip) * P.h - 0.5 * P.h - 0.02);
            int host = patches[size_t(c.patch)].host;
            if (c.jump >= 0) host = std::min(host, c.jump);
            if (host >= 0 && host < int(layers.size())) L = std::min(L, layers[size_t(host)]->print_z - n.U - P.h);
            if (n.D < 2. * P.h || L <= 0.) continue;
            lam[v] = float(std::min(L, (1. - fan_rho) * double(n.D) / (2. * fan_rho)));
        }
        // The curved material printed so far by each layer, per column within the nozzle's reach: a warped layer is not kept
        // where it would print under it (Z contouring would hold it at its own height, up in a band printed later beside it)
        std::vector<std::vector<std::pair<int, float>>> shell_reach(size_t(G.ncols()));
        {
            const PrintConfig &pc = object.print()->config();
            const double nozzle = pc.nozzle_diameter.values.empty() ? 0.4 : pc.nozzle_diameter.values.front();
            const auto add_coll = [&](const ExtrusionEntity *e, int host, double pz) {
                std::vector<const ExtrusionPath *> paths;
                std::function<void(const ExtrusionEntity *)> visit = [&](const ExtrusionEntity *x) {
                    if (const auto *cc = dynamic_cast<const ExtrusionEntityCollection *>(x)) { for (const ExtrusionEntity *y : cc->entities) visit(y); return; }
                    collect_paths(x, paths);
                };
                visit(e);
                for (const ExtrusionPath *p : paths) {
                    const double r = 0.5 * p->width + nozzle;
                    const int    R = int(std::ceil(r / G.g));
                    for (const Point3 &pt : p->polyline.points) {
                        const double x = unscale<double>(pt.x()), y = unscale<double>(pt.y()), z = pz + unscale<double>(pt.z());
                        const int ci = int(std::lround((x - G.x0) / G.g)), cj = int(std::lround((y - G.y0) / G.g));
                        for (int dj = -R; dj <= R; ++ dj)
                            for (int di = -R; di <= R; ++ di) {
                                if (! G.inside(ci + di, cj + dj) || std::hypot(G.cx(ci + di) - x, G.cy(cj + dj) - y) > r + 0.5 * G.g) continue;
                                auto &e2 = shell_reach[size_t(cj + dj) * G.nx + ci + di];
                                auto  it = std::find_if(e2.begin(), e2.end(), [host](const std::pair<int, float> &q) { return q.first == host; });
                                if (it == e2.end()) e2.emplace_back(host, float(z));
                                else it->second = std::max(it->second, float(z));
                            }
                    }
                }
            };
            for (const auto &[lr, coll] : shells)   if (coll) add_coll(coll.get(), int(lr->layer()->id()), lr->layer()->print_z);
            for (const auto &[lr, coll] : with_top) if (coll) add_coll(coll.get(), int(lr->layer()->id()), lr->layer()->print_z);
            for (const auto &[lr, coll] : early)    if (coll) add_coll(coll.get(), int(lr->layer()->id()), lr->layer()->print_z);
            // (a piece's heights are from its top's host until it goes to its own layer)
            for (const Piece &pc2 : pieces)         if (pc2.path) add_coll(pc2.path.get(), pc2.l, pc2.host_z);
        }
        // No warp where curved material printed while the warped layers are still being printed lies within reach above the
        // warp's bottom (a neighbouring top printed earlier): Z contouring holds a planar point at its height there, and the
        // warped layers beside it went under it (0.37 mm into it, the nozzle pressing into a flat point)
        for (size_t v = 0; v < G.cells.size(); ++ v) {
            NpFan::Node &n = F.nodes[v];
            if (! n.fan || lam[v] <= 0.f) continue;
            n.rho = float(double(n.D) / (double(n.D) + 2. * double(lam[v])));
            const double ztop = NpFan::nominal_top(n);
            const int    ltop = int(std::lower_bound(slice_zs.begin(), slice_zs.end(), ztop) - slice_zs.begin());
            for (const auto &[hl, hz] : shell_reach[size_t(G.cells[v].col)])
                if (hl <= ltop && double(hz) > n.U - n.D) { n.rho = 1.f; lam[v] = 0.f; break; }
        }
        // and the lowering only changes slowly from node to node (its change is a lean of the layers on top of the one toward U)
        for (int pass = 0; pass < 200; ++ pass) {
            bool changed = false;
            const bool fwd = pass % 2 == 0;
            for (size_t k = 0; k < G.cells.size(); ++ k) {
                const size_t v = fwd ? k : G.cells.size() - 1 - k;
                if (! F.nodes[v].fan) continue;
                neighbours(v, [&](size_t u, double dist) {
                    const float lim = lam[u] + float(fan_kl * dist);
                    if (lim < lam[v] - 1e-4f) { lam[v] = std::max(0.f, lim); changed = true; }
                });
            }
            if (! changed) break;
        }
        for (size_t v = 0; v < G.cells.size(); ++ v) {
            NpFan::Node &n = F.nodes[v];
            if (n.fan) n.rho = lam[v] > 1e-4f && n.D > 0.f ? float(double(n.D) / (double(n.D) + 2. * double(lam[v]))) : 1.f;
        }
        size_t nfan = 0;
        for (NpFan::Node &n : F.nodes) {
            if (! n.fan) continue;
            n.lo = n.U - n.D - float(P.h);
            n.hi = float(NpFan::nominal_top(n) + 1.5 * P.h); // (the top of the layer whose bottom is at the nominal top)
            if (n.rho < 1.f) ++ nfan;
        }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np fan: %zu nodes warped\n", nfan);
        if (nfan == 0)
            fan.reset();
        else
            tbb::parallel_for(tbb::blocked_range<int>(1, int(layers.size())), [&](const tbb::blocked_range<int> &rr) {
                for (int l = rr.begin(); l < rr.end(); ++ l) {
                    const double zb = layers[size_t(l) - 1]->print_z; // the layer's nominal bottom
                    const double zt = layers[size_t(l)]->print_z;
                    const auto in = [&](const Cell &c) {
                        const NpFan::Node &n = F.nodes[size_t(&c - G.cells.data())];
                        if (! (n.fan && n.rho < 1.f && zb >= n.U - n.D - 1e-6 && zb <= NpFan::nominal_top(n))) return false;
                        // (not under curved material printed before it within reach)
                        const double top = std::min(NpFan::warp(n, zt), double(n.U));
                        for (const auto &[hl, hz] : shell_reach[size_t(c.col)])
                            if (hl < l && double(hz) > top + 0.02) return false;
                        return true;
                    };
                    bool any = false;
                    for (const Cell &c : G.cells) if (in(c)) { any = true; break; }
                    if (! any) continue;
                    const std::function<float(const Cell &)> val = [&](const Cell &c) {
                        const NpFan::Node &n = F.nodes[size_t(&c - G.cells.data())];
                        return float(NpFan::warp(n, zb) + F.tmin - n.U);
                    };
                    fan_keep[size_t(l)] = cells_to_expolygons_smooth(G, in, 0, 0, -1, -1, &val, 0.f);
                }
            });
        out.fan = fan;
    }
    // np_underfill: per top carried on under a feature, the carried-on area and the feature's transition. The feature's
    // material from the carried-on surface up to layer lb (print_z zb, the first layer at least half a layer over it
    // everywhere) is printed as m transition layers between the curved surface and zb, right after the top's shell;
    // its layers from lb + 1 up to the host are held (printed after the shell), above the host it prints as usual.
    struct Under { int pid; int host; ExPolygons vr; double smin, smax, smean; int lb; double zb; int m; };
    std::vector<Under> unders;
    std::vector<int>   under_of(patches.size(), -1); // the feature whose transition prints after this top's shell
    std::vector<char>  patch_virt(patches.size(), 0);
    std::vector<int>   patch_lb(patches.size(), -1); // the last layer the feature on it is cut as air (its transition's top)
    {
        // one feature: the carried-on columns that touch (8-connected), whichever band of the top they joined; its
        // transition goes after the latest of those bands
        std::vector<int> fcomp(size_t(G.ncols()), -1);
        std::vector<int> vcols;
        for (int ci = 0; ci < G.ncols(); ++ ci)
            if (virt_of[size_t(ci)] >= 0) {
                const Cell &c = G.cells[size_t(virt_of[size_t(ci)])];
                if (c.ok && c.patch >= 0) { vcols.push_back(ci); patch_virt[size_t(c.patch)] = 1; }
            }
        std::vector<char> is_v(size_t(G.ncols()), 0);
        for (int ci : vcols) is_v[size_t(ci)] = 1;
        int nf = 0;
        for (int c0 : vcols) {
            if (fcomp[size_t(c0)] >= 0) continue;
            std::vector<int> stack{ c0 }, members;
            fcomp[size_t(c0)] = nf;
            while (! stack.empty()) {
                const int ci = stack.back(); stack.pop_back();
                members.push_back(ci);
                const int a = ci % G.nx, b = ci / G.nx;
                for (int db = -1; db <= 1; ++ db)
                    for (int da = -1; da <= 1; ++ da) {
                        if (! G.inside(a + da, b + db)) continue;
                        const int q = (b + db) * G.nx + a + da;
                        if (! is_v[size_t(q)] || fcomp[size_t(q)] >= 0) continue;
                        fcomp[size_t(q)] = nf;
                        stack.push_back(q);
                    }
            }
            Under un{ -1, -1, {}, 1e30, -1e30, 0., -1, 0., 1 };
            double ssum = 0.;
            std::vector<int> touched;
            for (int ci : members) {
                touched.push_back(G.cells[size_t(virt_of[size_t(ci)])].patch);
                const Cell &c = G.cells[size_t(virt_of[size_t(ci)])];
                un.smin = std::min(un.smin, double(c.s)); un.smax = std::max(un.smax, double(c.s)); ssum += c.s;
                if (un.pid < 0 || patches[size_t(c.patch)].host_ref > patches[size_t(un.pid)].host_ref) un.pid = c.patch;
            }
            un.smean = ssum / double(members.size());
            un.host  = patches[size_t(un.pid)].host;
            const int fid = nf ++;
            un.vr = cells_to_expolygons_smooth(G, [&fcomp, &virt_of, fid, &G](const Cell &c) {
                return c.virt && virt_of[size_t(c.col)] >= 0 && &c == &G.cells[size_t(virt_of[size_t(c.col)])] && fcomp[size_t(c.col)] == fid;
            });
            for (int l = 0; l < int(layers.size()); ++ l)
                if (layers[l]->print_z >= un.smax + 0.5 * P.h - 1e-6) { un.lb = l; break; }
            if (un.vr.empty() || un.lb < 0 || under_of[size_t(un.pid)] >= 0) continue;
            un.zb = layers[un.lb]->print_z;
            for (int tp : touched) patch_lb[size_t(tp)] = std::max(patch_lb[size_t(tp)], un.lb);
            // no transition layer thicker than 1.2 layers where the surface is lowest
            un.m  = std::max(1, int(std::ceil((un.zb - un.smin) / (1.2 * P.h) - 1e-9)));
            under_of[size_t(un.pid)] = int(unders.size());
            if (std::getenv("NPTOP_DEBUG") != nullptr)
                std::fprintf(stderr, "np underfill feature %d: %zu columns s %.3f..%.3f, after top %d (host %d): %d transition layers up to %.3f (layer %d)\n", fid,
                             members.size(), un.smin, un.smax, un.pid, un.host, un.m, un.zb, un.lb);
            unders.push_back(std::move(un));
        }
    }
    // the carried-on area where its surface is under z, grown a little over the feature's wall (the feature above it
    // is not this top's material: the cut treats it as air)
    auto virt_under = [&](int pid, double z) {
        const std::function<float(const Cell &)> above = [z](const Cell &c) { return c.s - float(z); };
        return offset_ex(cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.virt && c.ok && c.patch == pid; }, 0, 0, -1, -1, &above, 0.f),
                         float(scale_(0.3)));
    };
    // Every top's cut planes, sliced in one go (they mostly coincide: the same layers, the same kclip values).
    std::vector<float> zs_sorted;
    for (const Patch &p : patches) {
        std::vector<int> kv;
        for (int u : p.cells) kv.push_back(G.cells[u].kclip);
        sort_remove_duplicates(kv);
        for (int l = 0; l <= p.cut_host && l < int(layers.size()); ++ l)
            for (int kq : kv) {
                const double zc = layers[l]->slice_z + (P.n - kq) * P.h + zc_shift;
                if (zc > p.smin - 1e-6) zs_sorted.push_back(float(zc));
                // (smooth base: the plain cut's plane too, for outside the curved beads, see below)
                if (sb_only && zc - zc_shift > p.smin - 1e-6) zs_sorted.push_back(float(zc - zc_shift));
            }
    }
    sort_remove_duplicates(zs_sorted);
    MeshSlicingParamsEx sp;
    sp.closing_radius = object.config().slice_closing_radius.value;
    const std::vector<ExPolygons> sec = zs_sorted.empty() ? std::vector<ExPolygons>() : slice_mesh_ex(its, zs_sorted, sp);
    for (const Patch &p : patches) {
        const int    pid = int(&p - patches.data());
        std::vector<int> kvals;
        for (int u : p.cells) kvals.push_back(G.cells[u].kclip);
        sort_remove_duplicates(kvals);
        // The cell raster per kclip; kclip 0 takes the whole footprint (grown past the outline) less the others.
        // Grown past the outline only (nothing to cut there): inside the top the clip never reaches past what the top
        // curved layer covers.
        // Nor past what the top curved layer covers: at a narrow tip the loops end short of the footprint's tip, and the
        // planar layers there are not cut.
        ExPolygons fp_plus = union_ex(p.fp0, diff_ex(offset_ex(p.fp0, float(scale_(0.5 * G.g))), p.real));
        {
            // (where a shingled seam hands layers over, the neighbouring band's top layer covers). The cover's outline,
            // not its holes: a hole in the top layer's beads where a deeper curved layer runs left a planar speck that
            // stood 0.2 mm over that deeper layer (tt_5).
            ExPolygons mask;
            for (const ExPolygon &e : patch_cover[pid]) mask.emplace_back(e.contour);
            for (const ExPolygons &h : p.handoff)
                append(mask, h);
            fp_plus = intersection_ex(fp_plus, offset_ex(union_ex(mask), float(scale_(0.5 * G.g))));
        }
        std::vector<ExPolygons> zone(kvals.size());
        ExPolygons ramp;
        // UNLAYERED_MOD: the zones inside the top are split along the kclip field's own contours (kclip <= v, at v + 0.5),
        // not along the cell squares: the planar layers under a ramp (Benchy's bow deck rising into the bow) were cut
        // in 0.25 mm stairs and their walls traced every step. Only the top's own outer edge stays on the cells.
        {
            // Pinholes in the top's cells (a column or two that failed the slope test, Benchy's bow deck) take the zone
            // around them: as part of no zone they fell to kclip 0, were cut a full T deep and every planar layer under
            // the ramp walled each one (a speckle of squares and loops).
            // UNLAYERED_MOD: the cut under a top is traced at sub-cell resolution like the tops themselves: the square
            // raster put a 0.25-1 mm staircase into the planar walls along it, on every layer under a top
            ExPolygons pcells_r = cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; });
            for (ExPolygon &e : pcells_r)
                e.holes.erase(std::remove_if(e.holes.begin(), e.holes.end(), [](const Polygon &h) { return std::abs(h.area()) < scale_(1.) * scale_(1.) * 1.; }),
                              e.holes.end());
            const std::function<float(const Cell &)> kcv = [](const Cell &c) { return float(c.kclip); };
            ExPolygons le_prev, full_depth;
            for (size_t q = 0; q < kvals.size(); ++ q) {
                const ExPolygons le = q + 1 == kvals.size() ? pcells_r :
                    intersection_ex(cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; }, 0, 0, -1, -1, &kcv,
                                                               float(kvals[q]) + 0.5f), pcells_r);
                if (kvals[q] != 0) {
                    zone[q] = intersection_ex(le_prev.empty() ? le : diff_ex(le, le_prev), fp_plus);
                    append(ramp, zone[q]);
                } else
                    full_depth = le;
                le_prev = le;
            }
            // The footprint's margin past the cells takes the zone of the cells beside it (the highest kclip first): as
            // kclip 0 it was cut a full T deep beside a ramp whose shallower cut stood next to it, a speck of hole in
            // each planar layer there that the walls looped around (Benchy's bow deck).
            ExPolygons margin = diff_ex(fp_plus, pcells_r);
            // UNLAYERED_MOD: in a second round, what is farther out (the outline grows up to 1 mm past the cells along the
            // facets, NPTOP_FP_GROW), unless it lies beside cells cut to full depth. Left to kclip 0 it was a pit a full T deep
            // under a single curved layer, walled in the planar layer (an oval loop at either end of Benchy's bow deck).
            for (const double reach : { 2. * G.g, 1.25 }) {
                if (reach > 2. * G.g && kvals.front() != 0) break; // (no full-depth zone: nothing to fall into)
                if (reach > 2. * G.g && ! margin.empty() && ! full_depth.empty())
                    margin = diff_ex(margin, offset_ex(full_depth, float(scale_(2. * G.g))));
                for (size_t q = kvals.size(); q -- > 0 && ! margin.empty();) {
                    if (kvals[q] == 0 || zone[q].empty()) continue;
                    const ExPolygons part = intersection_ex(margin, offset_ex(zone[q], float(scale_(reach))));
                    if (part.empty()) continue;
                    zone[q] = union_ex(zone[q], part);
                    append(ramp, part);
                    margin = diff_ex(margin, part);
                }
            }
        }
        for (size_t q = 0; q < kvals.size(); ++ q)
            if (kvals[q] == 0) zone[q] = diff_ex(fp_plus, ramp);
        if (! kvals.empty() && kvals.front() > 0) {
            // No kclip-0 cell (a small top where only the upper curved layers clear, Benchy's helm under the roof): the
            // footprint past the cell raster, out to the outline where the edge loop runs, would belong to no zone and
            // its planar layers would stand over the edge loop. It goes to the zone of the cells beside it (the highest
            // kclip first: never cut deeper than the curved layers that print there). Only under the top layer's beads:
            // a planar wall beside the edge loop is not the top's to cut (Benchy's rim lost a layer there, 0.12 mm).
            ExPolygons rest = intersection_ex(diff_ex(fp_plus, ramp), patch_cover[pid]);
            for (size_t q = kvals.size(); q -- > 0 && ! rest.empty();) {
                const int        kq   = kvals[q];
                const ExPolygons part = intersection_ex(rest, offset_ex(cells_to_expolygons_smooth(G, [pid, kq](const Cell &c) { return c.ok && c.patch == pid && c.kclip == kq; }),
                                                                        float(scale_(3. * G.g))));
                if (part.empty()) continue;
                zone[q] = union_ex(zone[q], part);
                rest    = diff_ex(rest, part);
            }
        }
        // Slice planes to cut at.
        std::vector<float>               zs;
        std::vector<std::pair<int, int>> want; // (layer, zone)
        for (int l = 0; l <= p.cut_host && l < int(layers.size()); ++ l)
            for (size_t q = 0; q < kvals.size(); ++ q) {
                const double zc = layers[l]->slice_z + (P.n - kvals[q]) * P.h + zc_shift;
                if (zc <= p.smin - 1e-6 || zone[q].empty()) continue; // the whole footprint is above: nothing to cut
                zs.push_back(float(zc));
                want.emplace_back(l, int(q));
            }
        // A top with a hollow under it (a roof over a cabin, a shelf): below its span's bottom the section T higher can be
        // air while the layer holds other material (the deck), which is not this top's to cut. Columns whose span starts
        // above the layer are left alone there (grown over the footprint's reach past the cells, never into cells that
        // are cut).
        float max_bot = -1e30f;
        for (int u : p.cells) max_bot = std::max(max_bot, G.cells[u].bot);
        const ExPolygons pcells = cells_to_expolygons_smooth(G, [pid](const Cell &c) { return c.ok && c.patch == pid; });
        int excl_layer = -1;
        ExPolygons excl;
        ExPolygons cover_in; // (smooth base: where the curved beads are over the layer, a little in from their edge)
        for (size_t w = 0; w < want.size(); ++ w) {
            const auto [l, q] = want[w];
            const size_t si = size_t(std::lower_bound(zs_sorted.begin(), zs_sorted.end(), zs[w]) - zs_sorted.begin());
            const auto section = [&](float z) -> ExPolygons {
                const size_t k = size_t(std::lower_bound(zs_sorted.begin(), zs_sorted.end(), z) - zs_sorted.begin());
                if (k >= sec.size() || zs_sorted[k] != z) return {};
                return patch_virt[size_t(pid)] && l <= patch_lb[size_t(pid)] ? diff_ex(sec[k], virt_under(pid, z)) : sec[k];
            };
            ExPolygons keep = si < sec.size() && zs_sorted[si] == zs[w] ? section(zs[w]) : ExPolygons();
            if (sb_only) {
                if (cover_in.empty()) cover_in = offset_ex(patch_cover[pid], -float(scale_(0.2)));
                keep = union_ex(intersection_ex(keep, cover_in), section(float(zs[w] - zc_shift)));
            }
            ExPolygons c = diff_ex(zone[q], keep);
            if (! fan_keep[size_t(l)].empty() && ! c.empty())
                c = diff_ex(c, sb_only ? intersection_ex(fan_keep[size_t(l)], cover_in) : fan_keep[size_t(l)]);
            if (double(max_bot) > layers[l]->slice_z - 1e-6 && ! c.empty()) {
                if (excl_layer != l) {
                    excl_layer = l;
                    const double sz = layers[l]->slice_z;
                    const ExPolygons hollow = cells_to_expolygons_smooth(G, [pid, sz](const Cell &cc) { return cc.ok && cc.patch == pid && double(cc.bot) > sz - 1e-6; });
                    excl.clear();
                    if (! hollow.empty()) {
                        excl = diff_ex(offset_ex(hollow, float(scale_(1.5 * G.g))), diff_ex(pcells, hollow));
                        append(excl, hollow);
                        excl = union_ex(excl);
                    }
                }
                if (! excl.empty())
                    c = diff_ex(c, excl);
            }
            if (const char *dp = std::getenv("NPTOP_DEBUG_CUT")) {
                static std::mutex dmx;
                std::lock_guard<std::mutex> lk(dmx);
                if (FILE *f = std::fopen(dp, "a")) {
                    auto dump = [&](const char *kind, const ExPolygons &ee) {
                        for (const ExPolygon &e : ee) {
                            std::fprintf(f, "%s %d %.3f %d", kind, pid, layers[l]->print_z, int(q));
                            for (const Point &pt : e.contour.points) std::fprintf(f, " %.3f,%.3f", unscale<double>(pt.x()), unscale<double>(pt.y()));
                            std::fprintf(f, "\n");
                        }
                    };
                    dump("zone", zone[q]);
                    dump("excl", excl);
                    dump("cut", c);
                    std::fclose(f);
                }
            }
            if (kvals.size() > 1 && ! c.empty()) ramped[l] = 1;
            append(cut[l], std::move(c));
        }
        // under the run-out, as deep as under the top beside it (and past its end: less than a step is left there)
        for (const auto &[m, a] : p.runout_cut)
            for (int l = 0; l <= p.cut_host && l < int(layers.size()); ++ l)
                if (layers[l]->slice_z + P.T > m)
                    append(cut[l], layers[l]->slice_z < m + P.h ? a : ExPolygons());
    }
    // Hold-back: a held island leaves its layer (it is printed after its top's shell, see below). Only for a top that got a
    // shell: otherwise nothing would print it.
    {
        std::vector<char> has_shell(patches.size(), 0);
        for (int pid : shell_pid) has_shell[size_t(pid)] = 1;
        held_islands.erase(std::remove_if(held_islands.begin(), held_islands.end(), [&](const HeldIsland &h) { return ! has_shell[size_t(h.pid)]; }),
                           held_islands.end());
        // UNLAYERED_MOD: the held islands were cut on the analysis grid, before the tops had outlines: along a top they
        // followed the edge of its columns, which steps by whole cells where two tops meet or a top's cells end (0.5-1 mm
        // notches), and both the island and the rest of its layer were walled along that edge: a zigzag on every held
        // layer. Now that the tops have their smoothed footprints, each island's edge along a top is moved onto the
        // footprint: what lies under a top whose surface is above the layer leaves the island (it never was the island's:
        // the shell covers it), and the strip of the island's own columns between their raster edge and the footprint
        // joins it (from the planar rest it would be a sliver walled on both sides). Both by the same rule on every
        // layer, so what leaves an island leaves the ones under it too (a surface above a layer is above the ones under it).
        // NPTOP_NO_HOLD_SNAP=1: the grid edges as before.
        if (! held_islands.empty() && std::getenv("NPTOP_NO_HOLD_SNAP") == nullptr) {
            std::map<int, std::vector<size_t>> by_l;
            for (size_t i = 0; i < held_islands.size(); ++ i) by_l[held_islands[i].layer].push_back(i);
            std::vector<HeldIsland> snapped;
            const auto hit_any = [](const Cell &c) { return c.hit; };
            for (const auto &[l, ids] : by_l) {
                const double sz = layers[l]->slice_z;
                const std::function<float(const Cell &)> below = [sz](const Cell &c) { return float(sz) - c.s; };
                const ExPolygons above = cells_to_expolygons_smooth(G, hit_any, 0, 0, -1, -1, &below, 1e-6f);
                ExPolygons tops;
                for (const Patch &p : patches)
                    if (! p.outer.empty() && p.smin <= sz + P.max_height && p.smax >= sz)
                        append(tops, intersection_ex(union_ex(p.outer, p.fp0), above));
                tops = union_ex(tops);
                ExPolygons held_l;
                for (size_t i : ids) held_l.push_back(held_islands[i].area);
                const ExPolygons free_l = diff_ex(diff_ex(layers[l]->lslices, cut[l]), tops);
                const double grow = 3. * G.g;
                for (size_t i : ids) {
                    const HeldIsland &h = held_islands[i];
                    ExPolygons others;
                    for (size_t k : ids) if (k != i) others.push_back(held_islands[k].area);
                    // grown only into its own columns' strip: within reach of its edge, not where another island is
                    ExPolygons a = union_ex(diff_ex(ExPolygons{ h.area }, tops),
                                            diff_ex(intersection_ex(offset_ex(h.area, float(scale_(grow))), free_l), others));
                    a = opening_ex(a, float(scale_(0.05)));
                    for (ExPolygon &e : a) {
                        if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < 0.3) continue;
                        if (intersection_ex(ExPolygons{ e }, ExPolygons{ h.area }).empty()) continue;
                        snapped.push_back({ h.pid, h.layer, std::move(e), h.cols, h.host_ref });
                    }
                }
            }
            held_islands = std::move(snapped);
        }
        // UNLAYERED_MOD: a held island is its whole slice island. The search cut its pieces from the slice along material
        // under a top (so a feature could be held apart from the top it touches); where that material is a planar top
        // in the middle of a wall (Benchy's hull rim, flat on top just over the bow deck's layer), the wall was held on
        // both sides of it and printed in its layer in between: an island printed in parts at two times, each walled
        // along the cut, a seam across the outside wall. Here each held island takes the rest of its slice island
        // (less what the curved tops cover there: under a shell the seam is inside, and the shell takes over), if that
        // is safe to print after the shells: not under material printed in its layer above it (it would float), and out
        // of reach of the shells' surfaces and of material printed in a layer higher (the tip and the cone, as the search
        // tests). Where it is not, the island is printed whole in its layer, and so is every held island under it in its
        // column. Either way no island is printed in parts. NPTOP_HOLD_SPLIT=1: the islands as the search found them.
        if (! held_islands.empty() && std::getenv("NPTOP_HOLD_SPLIT") == nullptr) {
            const auto area_of = [](const ExPolygons &ee) { double a = 0; for (const ExPolygon &e : ee) a += std::abs(e.area()); return a * SCALING_FACTOR * SCALING_FACTOR; };
            const double tol = 0.1; // mm2
            // what the tops whose shells are printed by then (host up to `host`) cover at a layer: their outlines where the
            // surface is above it (a later top's material is not covered yet: it is the island's like any other)
            std::map<int, ExPolygons> tops_cache;
            const auto tops_at = [&](int l, int host) -> const ExPolygons & {
                const int key = l * 4096 + host;
                auto it = tops_cache.find(key);
                if (it != tops_cache.end()) return it->second;
                const double sz = layers[l]->slice_z;
                const std::function<float(const Cell &)> below = [sz](const Cell &c) { return float(sz) - c.s; };
                const ExPolygons above = cells_to_expolygons_smooth(G, [](const Cell &c) { return c.hit; }, 0, 0, -1, -1, &below, 1e-6f);
                ExPolygons t;
                for (const Patch &p : patches)
                    if (! p.outer.empty() && p.smax >= sz && p.host <= host) append(t, intersection_ex(union_ex(p.outer, p.fp0), above));
                return tops_cache[key] = union_ex(t);
            };
            // the shells' surfaces spread up the cone, per host (shells printed before that host's held islands)
            std::map<int, ExPolygons> shell_hit_cache; // key: layer * 4096 + host
            const auto shell_hit = [&](int l, int host) -> const ExPolygons & {
                const int key = l * 4096 + host;
                auto it = shell_hit_cache.find(key);
                if (it != shell_hit_cache.end()) return it->second;
                std::vector<float> sh(size_t(G.ncols()), kHoldNone);
                for (const Patch &p : patches)
                    if (p.host <= host)
                        for (int u : p.cells) { const Cell &c = G.cells[u]; if (c.ok && c.patch == int(&p - patches.data())) sh[c.col] = std::max(sh[c.col], c.s); }
                const std::vector<float> F  = hold_spread(sh);
                const double             pz = layers[l]->print_z;
                const std::function<float(const Cell &)> fv = [&](const Cell &c) {
                    return F[c.col] <= kHoldNone ? -float(pz) - 10.f : std::max(-F[c.col], -float(pz) - 10.f);
                };
                return shell_hit_cache[key] = cells_to_expolygons_smooth(G, [](const Cell &) { return true; }, 0, 0, -1, -1, &fv, float(-(pz + hold_allow_top)));
            };
            for (int iter = 0, changed = 1; changed && iter < 1000; ++ iter) {
                changed = 0;
                std::map<int, ExPolygons> held_at;
                for (const HeldIsland &h : held_islands) held_at[h.layer].push_back(h.area);
                const auto normal_at = [&](int l, int host) {
                    auto it = held_at.find(l);
                    return diff_ex(diff_ex(diff_ex(layers[l]->lslices, cut[l]), tops_at(l, host)), it == held_at.end() ? ExPolygons() : it->second);
                };
                // from the top down: an island's column above is settled first
                std::vector<size_t> order(held_islands.size());
                for (size_t i = 0; i < order.size(); ++ i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return held_islands[a].layer > held_islands[b].layer; });
                for (size_t i : order) {
                    HeldIsland &h = held_islands[i];
                    const int l = h.layer, host = patches[h.pid].host;
                    ExPolygons island;
                    for (const ExPolygon &e : layers[l]->lslices)
                        if (! intersection_ex(ExPolygons{ e }, ExPolygons{ h.area }).empty()) island.push_back(e);
                    const ExPolygons rest_all = intersection_ex(normal_at(l, host), island);
                    ExPolygons rest = opening_ex(rest_all, float(scale_(0.05)));
                    rest.erase(std::remove_if(rest.begin(), rest.end(), [&](const ExPolygon &e) { return std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR <= tol; }), rest.end());
                    // (held under material its layer above prints first: it would float)
                    const bool floats = l < host && l + 1 < int(layers.size()) && area_of(intersection_ex(ExPolygons{ h.area }, normal_at(l + 1, host))) > tol;
                    if (area_of(rest) <= tol && ! floats) {
                        // specks left inside or against it (too small to test or to print alone) join it: as holes in it they
                        // were walled all around
                        ExPolygons specks;
                        for (const ExPolygon &e : rest_all)
                            if (! intersection_ex(offset_ex(ExPolygons{ e }, float(scale_(0.05))), ExPolygons{ h.area }).empty()) specks.push_back(e);
                        if (specks.empty()) continue;
                        ExPolygons whole = union_ex(offset_ex(union_ex(ExPolygons{ h.area }, specks), float(scale_(0.01))));
                        whole = intersection_ex(whole, island);
                        std::sort(whole.begin(), whole.end(), [](const ExPolygon &a, const ExPolygon &b) { return std::abs(a.area()) > std::abs(b.area()); });
                        if (whole.empty() || std::abs(whole.front().area()) <= std::abs(h.area.area()) + 1.) continue;
                        h.area  = whole.front();
                        changed = 1;
                        break;
                    }
                    bool safe = ! floats;
                    const char *why = floats ? "under its layer above" : "";
                    const double pz = layers[l]->print_z;
                    if (l < host && l + 1 < int(layers.size()) && area_of(intersection_ex(rest, normal_at(l + 1, host))) > tol) { safe = false; why = "under its layer above"; }
                    if (safe && area_of(intersection_ex(rest, shell_hit(l, host))) > tol) { safe = false; why = "within reach of a shell"; }
                    for (int l2 = l + 1; safe && l2 <= host && l2 < int(layers.size()); ++ l2) {
                        const double dz = layers[l2]->print_z - pz;
                        if (dz <= hold_allow_top) continue;
                        if (area_of(intersection_ex(rest, offset_ex(normal_at(l2, host), float(scale_(P.tip_r + dz / hold_tan_eff))))) > tol) { safe = false; why = "within reach of a higher layer"; }
                    }
                    if (std::getenv("NPTOP_DEBUG") != nullptr) {
                        const BoundingBox b = get_extents(rest);
                        std::fprintf(stderr, "np hold: layer %d island rest %.1f mm2 (%.1f,%.1f)-(%.1f,%.1f): %s\n", l, area_of(rest), unscale<double>(b.min.x()),
                                     unscale<double>(b.min.y()), unscale<double>(b.max.x()), unscale<double>(b.max.y()), safe ? "held with it" : why);
                    }
                    if (safe) {
                        ExPolygons whole = intersection_ex(union_ex(offset_ex(union_ex(ExPolygons{ h.area }, rest_all), float(scale_(0.01)))), island);
                        // (one island: the largest piece carries it, the others are their own held islands)
                        std::sort(whole.begin(), whole.end(), [](const ExPolygon &a, const ExPolygon &b) { return std::abs(a.area()) > std::abs(b.area()); });
                        h.area = whole.front();
                        for (size_t k = 1; k < whole.size(); ++ k)
                            if (std::abs(whole[k].area()) * SCALING_FACTOR * SCALING_FACTOR > tol) held_islands.push_back({ h.pid, h.layer, whole[k], h.cols, h.host_ref });
                    } else {
                        // the whole island goes back to its layer, every held piece of it
                        for (HeldIsland &o : held_islands)
                            if (o.layer == l && ! intersection_ex(ExPolygons{ o.area }, island).empty()) o.layer = -1;
                    }
                    changed = 1;
                    break; // the held set changed: start over
                }
                held_islands.erase(std::remove_if(held_islands.begin(), held_islands.end(), [](const HeldIsland &h) { return h.layer < 0; }), held_islands.end());
            }
            // Held islands of one layer that touch are one island: printed apart (for two tops, or cut apart by the search)
            // both were walled along their common edge. It goes down after the later of their tops.
            std::map<int, std::vector<size_t>> at;
            for (size_t i = 0; i < held_islands.size(); ++ i) at[held_islands[i].layer].push_back(i);
            std::vector<HeldIsland> merged;
            for (const auto &[l, ids] : at) {
                ExPolygons all;
                for (size_t i : ids) all.push_back(held_islands[i].area);
                for (ExPolygon &e : union_ex(offset_ex(all, float(scale_(0.01))))) {
                    int best = -1;
                    std::vector<int> cols;
                    for (size_t i : ids) {
                        const HeldIsland &h = held_islands[i];
                        if (intersection_ex(ExPolygons{ h.area }, ExPolygons{ e }).empty()) continue;
                        if (best < 0 || h.host_ref > held_islands[size_t(best)].host_ref) best = int(i);
                        append(cols, h.cols);
                    }
                    if (best < 0) continue;
                    sort_remove_duplicates(cols);
                    const HeldIsland &hb = held_islands[size_t(best)];
                    for (ExPolygon &x : intersection_ex(ExPolygons{ e }, union_ex(all)))
                        merged.push_back({ hb.pid, l, std::move(x), cols, hb.host_ref });
                }
            }
            held_islands = std::move(merged);
        }
        // their edges inside the layer smoothed (the layer's own outline stays)
        if (edge_sigma > 0) {
            std::map<int, std::unique_ptr<AABBTreeLines::LinesDistancer<Line>>> fixed_l;
            std::vector<HeldIsland> sm;
            for (const HeldIsland &h : held_islands) {
                auto &fd = fixed_l[h.layer];
                if (! fd) fd = std::make_unique<AABBTreeLines::LinesDistancer<Line>>(to_lines(layers[h.layer]->lslices));
                for (ExPolygon &e : intersection_ex(smooth_free_edges(ExPolygons{ h.area }, *fd, edge_sigma), layers[h.layer]->lslices))
                    if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR >= 0.3) sm.push_back({ h.pid, h.layer, std::move(e), h.cols, h.host_ref });
            }
            held_islands = std::move(sm);
        }
        // np_underfill: the feature's layers up to lb are the transition's (not held, cut above the carried-on surface);
        // its layers from lb + 1 to the host are held whatever the search found (they stand on the shell).
        for (const Under &un : unders) {
            const ExPolygons vr_g = offset_ex(un.vr, float(scale_(0.5)));
            std::vector<HeldIsland> next;
            for (HeldIsland &h : held_islands) {
                // (only the feature's own height: from the carried-on surface up)
                if (h.layer > un.lb || layers[h.layer]->print_z <= un.smin - 1e-6) { next.push_back(std::move(h)); continue; }
                for (ExPolygon &e : diff_ex(ExPolygons{ h.area }, vr_g))
                    if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR >= 0.3) next.push_back({ h.pid, h.layer, std::move(e), h.cols, h.host_ref });
            }
            held_islands = std::move(next);
            const Patch &pt = patches[size_t(un.pid)];
            for (int l = un.lb + 1; l <= un.host && l < int(layers.size()); ++ l) {
                ExPolygons have;
                for (const HeldIsland &h : held_islands) if (h.layer == l) have.push_back(h.area);
                for (ExPolygon &e : diff_ex(intersection_ex(layers[l]->lslices, vr_g), have))
                    if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR >= 0.3) {
                        std::vector<int> cols = island_cols(e);
                        held_islands.push_back({ un.pid, l, std::move(e), std::move(cols), pt.host_ref });
                    }
            }
            for (int l = 0; l <= un.lb && l < int(layers.size()); ++ l) {
                ExPolygons va;
                for (size_t q = 0; q < patches.size(); ++ q)
                    if (patch_virt[q]) append(va, virt_under(int(q), layers[l]->slice_z));
                append(cut[l], intersection_ex(intersection_ex(layers[l]->lslices, union_ex(va)), vr_g));
            }
        }
        for (const HeldIsland &h : held_islands) {
            append(cut[h.layer], ExPolygons{ h.area });
            // the layer under a held island pauses there: its surface is covered later, so it is not ironed
            if (h.layer > 0) {
                out.held_above.resize(layers.size());
                out.held_above[h.layer - 1].push_back(h.area);
            }
            // the layer over the host stands on the island's last held layer
            const int host = patches[h.pid].host;
            if (h.layer == host && host + 1 < int(layers.size())) {
                out.held_under.resize(layers.size());
                out.held_under[host + 1].push_back(h.area);
            }
        }
    }
    // Right beside a top, a planar stair standing higher than the curved top's edge is trimmed to that edge
    // (+0.04 mm) within the outer half of the edge bead plus its core (~0.4 mm): the nozzle tracing the curved edge
    // would otherwise brush the stair corner (angle test: 0.08 mm). Off the tops, the part is untouched.
    {
        const double nozzle = pc.nozzle_diameter.values.empty() ? 0.4 : pc.nozzle_diameter.values.front();
        const int    R      = std::max(1, int(std::ceil(0.95 * nozzle / G.g)));
        // per column: the lowest top of a patch in it
        const size_t NC = size_t(G.ncols());
        std::vector<float> s_near(NC, 1e30f);
        std::vector<int>   d_near(NC, 1 << 20), p_near(NC, -1);
        std::vector<size_t> frontier;
        for (const Cell &c : G.cells)
            if (c.ok && c.patch >= 0 && c.s < s_near[c.col]) {
                if (d_near[c.col] != 0) frontier.push_back(size_t(c.col));
                s_near[c.col] = c.s; d_near[c.col] = 0; p_near[c.col] = c.patch;
            }
        for (int d = 1; d <= R && ! frontier.empty(); ++ d) {
            std::vector<size_t> next;
            for (size_t i : frontier) {
                const int a = int(i % G.nx), b = int(i / G.nx);
                const int nb[4][2] = { {a + 1, b}, {a - 1, b}, {a, b + 1}, {a, b - 1} };
                for (const auto &q : nb) {
                    if (q[0] < 0 || q[0] >= G.nx || q[1] < 0 || q[1] >= G.ny) continue;
                    const size_t qi = size_t(q[1]) * G.nx + q[0];
                    if (d_near[qi] <= d) { if (d_near[qi] == d && s_near[i] < s_near[qi]) { s_near[qi] = s_near[i]; p_near[qi] = p_near[i]; } continue; }
                    d_near[qi] = d; s_near[qi] = s_near[i]; p_near[qi] = p_near[i]; next.push_back(qi);
                }
            }
            frontier.swap(next);
        }
        // Only within reach of a top curved bead: where no curved bead runs (a thin tip the footprint's opening dropped)
        // the stair is the visible top and stays. A stair less than 0.04 mm over the edge (under the contact tolerance)
        // stays too: Benchy's rim lost a layer standing 0.01 mm over the edge, a 0.25 mm dip.
        // (full depth: what the nozzle clears anywhere else, half a layer and 0.05: trimmed at 0.04 mm, the planar side lost
        // whole steps beside an edge and its walls zigzagged there, 0.2-0.6 mm pits along Benchy's hull)
        const double     stair_tol = by_height.empty() || std::getenv("NPTOP_STAIR_TIGHT") != nullptr ? 0.04 : 0.5 * P.h + 0.05;
        const ExPolygons reach = offset_ex(union_ex(out.cover), float(scale_(0.75 * nozzle)));
        for (int l = 0; l < int(layers.size()); ++ l) {
            const double pz = layers[l]->print_z;
            ExPolygons band = cells_to_expolygons_smooth(G, [&](const Cell &c) {
                const size_t i = size_t(c.col);
                // only material printed before that top's shell (its host layer and below)
                return d_near[i] > 0 && d_near[i] <= R && pz > s_near[i] + stair_tol && l <= patches[p_near[i]].host;
            });
            if (! band.empty())
                band = intersection_ex(band, reach);
            if (! band.empty() && std::getenv("NPTOP_NO_STAIR") == nullptr)
                append(cut[l], band);
        }
    }
    // UNLAYERED_MOD (np_jump): the side trip of a jump-ahead top. Between its print layer (host) and the layer its planar
    // part reaches (cut_host), what is left of those layers inside its footprint is printed flat from the host layer, before
    // the top. So is any planar material outside it that the nozzle would hit, printing those layers afterwards, against the
    // finished top (the surface spread up the hotend cone stands over the layer), and, going down, whatever of the lower
    // layers stands within the tip face plus the cone of what jumps (printed later, it would be hit by it).
    // per top: (layer, areas), ascending; the part under the top is infill only (no walls: it is inside the part)
    std::vector<std::vector<std::pair<int, ExPolygons>>> jump_pieces(patches.size()), jump_under(patches.size());
    for (size_t pid = 0; pid < patches.size(); ++ pid) {
        const Patch &p = patches[pid];
        if (p.cut_host <= p.host) continue;
        std::vector<float> sh(size_t(G.ncols()), kHoldNone);
        for (int u : p.cells) { const Cell &c = G.cells[u]; if (c.ok && c.patch == int(pid)) sh[c.col] = std::max(sh[c.col], c.s); }
        const std::vector<float> F = hold_spread(sh);
        const ExPolygons fpz = offset_ex(union_ex(p.fp0, p.footprint), float(scale_(0.5 * G.g)));
        const auto any_cell = [](const Cell &) { return true; };
        std::vector<std::pair<int, ExPolygons>> pieces, pieces_under;
        std::vector<std::pair<double, ExPolygons>> early; // (print_z, area) of what the trip prints, from the top down
        double area_fp = 0, area_wall = 0;
        // UNLAYERED_MOD: the trip takes infill only: the wall loops of a layer stay whole and print with their layer. Taken
        // along (the deck's edge overlapping the hull wall by a hair, and everything within the tip's reach of that a layer
        // down), Benchy's hull walls were printed in two parts at two times, a mark around the whole layer. A wall joins the
        // trip only if the head could not print it afterwards: the finished top, or what the trip printed above it, standing
        // more than a layer over it within reach (the step the rest of the clearance allows too).
        const double allow_side = P.h + 0.05;
        const int    n_loops    = P.region != nullptr ? std::max(1, P.region->wall_loops.value) : 2;
        const double wall_band  = n_loops * 1.1 * (P.tip_r / 1.25) + 0.1; // wall loops, about a nozzle and a tenth each
        for (int l = std::min(p.cut_host, int(layers.size()) - 1); l > p.host; -- l) {
            const double pz = layers[l]->print_z;
            ExPolygons left = diff_ex(layers[l]->lslices, cut[l]);
            // (a feature standing on a carried-on top is the feature's, printed after the top: np_underfill)
            for (const Under &un : unders)
                if (layers[l]->print_z > un.smin) left = diff_ex(left, offset_ex(un.vr, float(scale_(0.5))));
            const ExPolygons inner_l = offset_ex(layers[l]->lslices, -float(scale_(wall_band)));
            const ExPolygons under = intersection_ex(intersection_ex(left, fpz), inner_l);
            const std::function<float(const Cell &)> fv = [&](const Cell &c) {
                return F[c.col] <= kHoldNone ? -float(pz) - 10.f : std::max(-F[c.col], -float(pz) - 10.f);
            };
            const ExPolygons hit = cells_to_expolygons_smooth(G, any_cell, 0, 0, -1, -1, &fv, float(-(pz + allow_side)));
            ExPolygons need = intersection_ex(left, hit);
            // what the trip printed above, standing more than a layer over this one, within the tip and the cone's reach
            for (const auto &[ez, ea] : early)
                if (ez - pz > allow_side + 1e-6)
                    append(need, intersection_ex(offset_ex(ea, float(scale_(P.tip_r + (ez - pz) / hold_tan_eff))), left));
            need = diff_ex(union_ex(need), inner_l); // (infill in the way is under the top anyway, or prints normally)
            // a wall in the way goes across its whole thickness
            if (! need.empty()) need = intersection_ex(diff_ex(offset_ex(need, float(scale_(1.5))), inner_l), left);
            ExPolygons E = union_ex(under, need);
            E = opening_ex(E, float(scale_(0.1)));
            E.erase(std::remove_if(E.begin(), E.end(), [](const ExPolygon &e) { return std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < 0.3; }), E.end());
            // UNLAYERED_MOD: a speck under the top (< 1 mm2, no room for more than one tiny loop) is left out, not printed
            const auto speck = [&fpz](const ExPolygon &e) {
                if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR >= 1.) return false;
                double out = 0.;
                for (const ExPolygon &o : diff_ex(ExPolygons{ e }, fpz)) out += std::abs(o.area());
                return out <= 0.1 * std::abs(e.area());
            };
            for (const ExPolygon &e : E) if (speck(e)) cut[l].push_back(e);
            E.erase(std::remove_if(E.begin(), E.end(), speck), E.end());
            for (const ExPolygon &e : intersection_ex(E, fpz)) area_fp += std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR;
            for (const ExPolygon &e : diff_ex(E, fpz)) area_wall += std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR;
            if (! E.empty()) {
                append(cut[l], E);
                ExPolygons inner = intersection_ex(E, fpz), outer = diff_ex(E, fpz);
                // pieces of the walls beside the top keep their walls; inside the top's footprint it is infill only
                if (! outer.empty()) {
                    // an outer piece touching the infill is one piece with it, walled where it meets the outside only
                    pieces.emplace_back(l, E);
                } else
                    pieces_under.emplace_back(l, E);
            }
            if (! E.empty()) early.emplace_back(pz, E);
        }
        std::reverse(pieces.begin(), pieces.end());
        std::reverse(pieces_under.begin(), pieces_under.end());
        jump_pieces[pid] = std::move(pieces);
        jump_under[pid]  = std::move(pieces_under);
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np jump top %zu: layers %d..%d printed from layer %d: %.1f mm2 under the top, %.1f mm2 beside it\n", pid, p.host + 1,
                         p.cut_host, p.host, area_fp, area_wall);
    }
    out.cut.assign(layers.size(), ExPolygons());
    out.hole.assign(layers.size(), ExPolygons());
    // the slices as the model has them, before the cuts (a held island's fill tells skin from sparse by them)
    std::vector<ExPolygons> orig_lslices(layers.size());
    for (size_t l = 0; l < layers.size(); ++ l) orig_lslices[l] = layers[l]->lslices;
    // (and per region, for the gradual base's warped layers that print lower than their own slice reaches)
    std::vector<std::vector<ExPolygons>> orig_regions(fan ? layers.size() : 0);
    for (size_t l = 0; l < orig_regions.size(); ++ l)
        for (const LayerRegion *lr : layers[l]->regions()) {
            ExPolygons e;
            for (const Surface &srf : lr->slices.surfaces) e.push_back(srf.expolygon);
            orig_regions[l].push_back(std::move(e));
        }
    if (std::getenv("NPTOP_PROBE") != nullptr && ! layers.empty()) {
        const BoundingBox b0 = get_extents(layers.front()->lslices);
        std::fprintf(stderr, "np probe: layer 0 bbox %.2f,%.2f .. %.2f,%.2f\n", unscale<double>(b0.min.x()), unscale<double>(b0.min.y()), unscale<double>(b0.max.x()), unscale<double>(b0.max.y()));
    }
    // the curved tops' outlines: a planar edge along one lies on it
    std::unique_ptr<AABBTreeLines::LinesDistancer<Line>> top_lines;
    if (std::getenv("NPTOP_NO_SNAP") == nullptr) {
        Lines tl;
        for (const Patch &p : patches) {
            append(tl, to_lines(p.fp0));
        }
        if (! tl.empty()) top_lines = std::make_unique<AABBTreeLines::LinesDistancer<Line>>(std::move(tl));
    }
    {
        std::atomic<size_t> nclipped(0);
        tbb::parallel_for(tbb::blocked_range<int>(0, int(layers.size())), [&](const tbb::blocked_range<int> &range) {
            for (int l = range.begin(); l < range.end(); ++ l) {
                if (cut[l].empty()) continue;
                // Hairline cuts and slivers where the footprint edge and the section nearly coincide are dropped:
                // they would only give walls around nothing.
                const float      eps = float(scale_(0.05));
                // UNLAYERED_MOD: the first opening drops cuts under ~0.3 mm across (was 0.1): a hairline ring where a top's
                // footprint edge and the section T up nearly coincide survived only where it ran a little wider (two
                // corners of a strip's end), and one side of Benchy lost 0.5 mm of its deck end on one layer while the
                // mirrored side kept it. NPTOP_CUT_EPS (mm, radius) overrides it for testing.
                static const double cut_eps_mm = std::getenv("NPTOP_CUT_EPS") ? std::atof(std::getenv("NPTOP_CUT_EPS")) : 0.15;
                ExPolygons       c   = opening_ex(union_ex(cut[l]), float(scale_(cut_eps_mm)));
                if (c.empty()) continue;
                auto dump_stage = [&](const char *kind, const ExPolygons &ee) {
                    const char *dp = std::getenv("NPTOP_DEBUG_CUT");
                    if (dp == nullptr) return;
                    static std::mutex dmx3;
                    std::lock_guard<std::mutex> lk(dmx3);
                    if (FILE *f = std::fopen(dp, "a")) {
                        for (const Polygon &e : to_polygons(ee)) {
                            std::fprintf(f, "%s -1 %.3f 3", kind, layers[l]->print_z);
                            for (const Point &pt : e.points) std::fprintf(f, " %.3f,%.3f", unscale<double>(pt.x()), unscale<double>(pt.y()));
                            std::fprintf(f, "\n");
                        }
                        std::fclose(f);
                    }
                };
                dump_stage("slice", layers[l]->lslices);
                dump_stage("s0open", c);
                // np_underfill: around a feature the top was carried on under, the planar layers under the top keep
                // only what is more than a speck (the cut zones of the top's bands and the feature's walls leave walled
                // slivers there, under the shell)
                for (const Under &un : unders) {
                    // (the top's shell depth around the feature, up to its host)
                    if (l > un.host || layers[l]->print_z < un.smin - P.T - P.h) continue;
                    const ExPolygons near = offset_ex(un.vr, float(scale_(1.5)));
                    for (const ExPolygon &e : diff_ex(layers[l]->lslices, c))
                        if (std::abs(e.area()) * SCALING_FACTOR * SCALING_FACTOR < 2.5 && ! intersection_ex(ExPolygons{ e }, near).empty())
                            c.push_back(e);
                    c = union_ex(c);
                }
                if (edge_sigma > 0) {
                    // the planar rest's edges along the cut smoothed: the layer's outline and the areas printed on their
                    // own (held islands, a jump-ahead's side trip) stay as they are
                    ExPolygons sep;
                    for (const HeldIsland &h : held_islands) if (h.layer == l) sep.push_back(h.area);
                    for (const auto &jp : jump_pieces) for (const auto &[jl, ja] : jp) if (jl == l) append(sep, ja);
                    for (const auto &jp : jump_under)  for (const auto &[jl, ja] : jp) if (jl == l) append(sep, ja);
                    Lines fl = to_lines(layers[l]->lslices);
                    append(fl, to_lines(sep));
                    const AABBTreeLines::LinesDistancer<Line> fd(std::move(fl));
                    const ExPolygons left = smooth_free_edges(diff_ex(layers[l]->lslices, c), fd, ramped[l] ? ramp_sigma : edge_sigma, top_lines.get());
                    c = opening_ex(union_ex(diff_ex(layers[l]->lslices, left), sep), eps);
                    dump_stage("s1smooth", c);
                    if (c.empty()) continue;
                }
                // UNLAYERED_MOD: what the cut leaves narrower than ~0.7 mm (no room for a wall loop) next to it goes too: two cut corners at the end of
                // a strip left the end face between them as a 0.3 mm tab, walled as a stub narrower than the strip
                // (Benchy's side deck, where the hull side starts under it). The model's own thin parts away from the cut
                // stay. NPTOP_NO_CUT_TABS=1: off.
                {
                    // notches in the cut narrower than 2 r (between two tops' cuts) closed, within the layer
                    static const double close_mm = std::getenv("NPTOP_CUT_CLOSE") ? std::atof(std::getenv("NPTOP_CUT_CLOSE")) : 0.6;
                    const float r = ramped[l] ? float(scale_(close_mm)) : 0.f;
                    if (r > 0) c = intersection_ex(closing_ex(c, r), layers[l]->lslices);
                    dump_stage("s2close", c);
                }
                if (std::getenv("NPTOP_NO_CUT_TABS") == nullptr) {
                    static const double tab_mm = std::getenv("NPTOP_CUT_TAB_R") ? std::atof(std::getenv("NPTOP_CUT_TAB_R")) : 0.35;
                    const float      tab_r = float(scale_(tab_mm));
                    const ExPolygons left  = diff_ex(layers[l]->lslices, c);
                    const ExPolygons near  = offset_ex(c, float(scale_(0.1)));
                    bool             grew  = false;
                    for (const ExPolygon &t : diff_ex(left, opening_ex(left, tab_r)))
                        if (! intersection_ex(ExPolygons{ t }, near).empty()) { c.push_back(t); grew = true; }
                    if (grew) c = union_ex(c);
                }
                out.cut[l] = c;
                // UNLAYERED_MOD: a cut piece clear of the layer's outer walls (a hole in the middle of a layer, where a
                // top's ramp starts away from its edge: Benchy's bow deck in front of the cabin) is not cut out of the
                // slices: the perimeters would loop it with walls of their own, under the shell, crowding the walls beside
                // it (a tangle where it ran close to them). It is clipped out of the layer's walls and fill after the
                // perimeters instead (nonplanar_top_retype_surfaces), as an edge of the infill. NPTOP_CUT_WALLS=1: off.
                if (std::getenv("NPTOP_CUT_WALLS") == nullptr) {
                    const ExPolygons band = diff_ex(layers[l]->lslices, offset_ex(layers[l]->lslices, -float(scale_(0.6))));
                    ExPolygons edge, inner;
                    for (const ExPolygon &e : c)
                        (intersection_ex(ExPolygons{ e }, band).empty() ? inner : edge).push_back(e);
                    if (! inner.empty()) {
                        out.hole[l] = inner;
                        c = edge;
                    }
                }
                if (const char *dp = std::getenv("NPTOP_DEBUG_CUT")) {
                    static std::mutex dmx2;
                    std::lock_guard<std::mutex> lk(dmx2);
                    if (FILE *f = std::fopen(dp, "a")) {
                        for (const ExPolygon &e : c) {
                            std::fprintf(f, "final -1 %.3f 3", layers[l]->print_z);
                            for (const Point &pt : e.contour.points) std::fprintf(f, " %.3f,%.3f", unscale<double>(pt.x()), unscale<double>(pt.y()));
                            std::fprintf(f, "\n");
                        }
                        std::fclose(f);
                    }
                }
                bool any = false;
                for (LayerRegion *layerm : layers[l]->regions()) {
                    Surfaces kept;
                    for (const Surface &surf : layerm->slices.surfaces)
                        for (ExPolygon &ex : diff_ex(surf.expolygon, c))
                            // a fragment the cut leaves (less than a bead square) is not printable
                            if (std::abs(ex.area()) * SCALING_FACTOR * SCALING_FACTOR >= 0.1 || intersection_ex(offset_ex(ex, eps), c).empty())
                                kept.emplace_back(surf, std::move(ex));
                    if (kept.size() != layerm->slices.surfaces.size() || true) {
                        layerm->slices.surfaces = std::move(kept);
                        any = true;
                    }
                }
                if (any) {
                    layers[l]->make_slices();
                    ++ nclipped;
                }
                if (const char *probe = std::getenv("NPTOP_PROBE")) {
                    double px = 0, py = 0;
                    if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
                        const Point pp = Point::new_scale(px, py);
                        bool in_cut = false, in_kept = false;
                        for (const ExPolygon &ex : c) in_cut |= ex.contains(pp);
                        for (const ExPolygon &ex : layers[l]->lslices) in_kept |= ex.contains(pp);
                        std::fprintf(stderr, "np probe layer %d z %.2f: cut %d kept %d\n", l, layers[l]->print_z, int(in_cut), int(in_kept));
                    }
                }
            }
        });
        stats.clipped_layers = nclipped;
    }
    // UNLAYERED_MOD: gradual base -- a warped layer prints lower than its own height, by up to the lowering at its top: where it
    // reaches past the model's slice at its own height, it takes the model's slice at the height it prints at (a lower
    // layer's, the layer whose height range holds the warped middle of this one), so it runs on to where it ends under U.
    if (fan && std::getenv("NPTOP_FAN_EXT") != nullptr) {
        const NpFan &F = *fan;
        std::atomic<size_t> next(0);
        tbb::parallel_for(tbb::blocked_range<int>(1, int(layers.size())), [&](const tbb::blocked_range<int> &range) {
            for (int l = range.begin(); l < range.end(); ++ l) {
                if (fan_keep[size_t(l)].empty()) continue;
                ExPolygons need = opening_ex(diff_ex(fan_keep[size_t(l)], orig_lslices[size_t(l)]), float(scale_(0.1)));
                if (need.empty()) continue;
                const double sz = layers[size_t(l)]->slice_z;
                // per node: the layer the warped middle of this one falls in
                std::map<int, std::vector<char>> by_m;
                for (size_t v = 0; v < G.cells.size(); ++ v) {
                    const NpFan::Node &n = F.nodes[v];
                    if (! n.fan || n.rho >= 1.f || sz < n.lo || sz > n.hi) continue;
                    const double wz = NpFan::warp(n, sz);
                    int m = int(std::lower_bound(slice_zs.begin(), slice_zs.end(), wz) - slice_zs.begin());
                    // (the layer whose [bottom, top] holds wz)
                    while (m > 0 && layers[size_t(m) - 1]->print_z >= wz) -- m;
                    m = std::clamp(m, 0, l);
                    if (m >= l) continue;
                    auto &mask = by_m[m];
                    if (mask.empty()) mask.assign(G.cells.size(), 0);
                    mask[v] = 1;
                }
                if (by_m.empty()) continue;
                std::vector<ExPolygons> add(layers[size_t(l)]->regions().size());
                for (const auto &[m, mask] : by_m) {
                    const ExPolygons zone = intersection_ex(cells_to_expolygons_smooth(G, [&](const Cell &c) { return mask[size_t(&c - G.cells.data())] != 0; }), need);
                    if (zone.empty()) continue;
                    for (size_t r = 0; r < add.size() && r < orig_regions[size_t(m)].size(); ++ r)
                        append(add[r], intersection_ex(orig_regions[size_t(m)][r], zone));
                }
                bool any = false;
                for (size_t r = 0; r < add.size(); ++ r) {
                    if (add[r].empty()) continue;
                    LayerRegion *lr = layers[size_t(l)]->regions()[r];
                    ExPolygons cur;
                    bool plain = true;
                    for (const Surface &srf : lr->slices.surfaces) { cur.push_back(srf.expolygon); plain &= srf.surface_type == stInternal; }
                    if (! plain) continue; // (typed already: not this early in the pipeline)
                    ExPolygons merged = union_ex(cur, add[r]);
                    Surfaces out_s;
                    for (ExPolygon &ex : merged) out_s.emplace_back(stInternal, std::move(ex));
                    lr->slices.surfaces = std::move(out_s);
                    any = true;
                }
                if (any) { layers[size_t(l)]->make_slices(); ++ next; }
            }
        });
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np fan: %zu layers carried on past their slice\n", size_t(next));
    }

    // Held islands: after the shell of their top, one more child collection per layer (the G-code writes every child as its own
    // layer), flat at the layer's own print_z, on the island's layer below: walls and solid lines.
    for (size_t si = 0; si < shells.size() && (! held_islands.empty() || ! unders.empty() || std::any_of(jump_pieces.begin(), jump_pieces.end(), [](const auto &v) { return ! v.empty(); })); ++ si) {
        const int    pid    = shell_pid[si];
        LayerRegion *layerm = shells[si].first;
        const double hz     = layerm->layer()->print_z;
        const Flow   ext_flow   = layerm->flow(frExternalPerimeter, P.h);
        const Flow   perim_flow = layerm->flow(frPerimeter, P.h);
        const Flow   solid_flow = layerm->flow(frSolidInfill, P.h);
        const int    n_loops    = std::max(1, layerm->region().config().wall_loops.value);
        std::map<int, ExPolygons> by_layer;
        for (const HeldIsland &h : held_islands)
            if (h.pid == pid) by_layer[h.layer].push_back(h.area);
        // jump-ahead pieces go first (before the top's curved layers, lowest layer first); held islands after
        std::map<int, ExPolygons> jump_layer, jump_infill;
        // (only the first shell of a top carries its side trip)
        if (size_t(pid) < jump_pieces.size() && std::find(shell_pid.begin(), shell_pid.begin() + si, pid) == shell_pid.begin() + si) {
            for (const auto &[l, areas] : jump_pieces[size_t(pid)]) append(jump_layer[l], areas);
            for (const auto &[l, areas] : jump_under[size_t(pid)]) append(jump_infill[l], areas);
        }
        // one map in layer order for the side trip: (walled areas, infill-only areas)
        std::map<int, std::pair<ExPolygons, ExPolygons>> trip;
        for (auto &[l, a] : jump_layer) append(trip[l].first, a);
        for (auto &[l, a] : jump_infill) append(trip[l].second, a);
        std::map<int, ExPolygons> trip_any;
        for (auto &[l, a] : trip) { trip_any[l] = a.first; append(trip_any[l], a.second); }
        std::vector<ExtrusionEntityCollection *> front;
        // np_underfill: the feature's transition layers, right after the top's shell (its first shell only), before the
        // held islands. Layer j of m lies between the carried-on surface s and zb at s + (zb - s) j / m: the first
        // follows the top, the last is flat and the feature's flat layers go on from it. A bead's height is the local
        // thickness (zb - s) / m, its flow with it.
        if (under_of[size_t(pid)] >= 0 && std::find(shell_pid.begin(), shell_pid.begin() + si, pid) == shell_pid.begin() + si) {
            const Under &un = unders[size_t(under_of[size_t(pid)])];
            const ExPolygons sect = intersection_ex(orig_lslices[size_t(un.lb)], offset_ex(un.vr, float(scale_(0.5))));
            for (int j = 1; j <= un.m && ! sect.empty(); ++ j) {
                struct TJob { Polyline pl; ExtrusionRole role; Flow flow; };
                std::vector<TJob> tj;
                double d = 0.5 * ext_flow.scaled_width();
                for (int li = 0; li < n_loops; ++ li) {
                    if (li == 1) d += 0.5 * (ext_flow.scaled_spacing() + perim_flow.scaled_spacing());
                    else if (li > 1) d += perim_flow.scaled_spacing();
                    const ExPolygons loops = offset_ex(sect, -float(d));
                    if (loops.empty()) break;
                    for (const ExPolygon &ex : loops)
                        for (const Polygon &pg : to_polygons(ex))
                            tj.push_back({ pg.split_at_first_point(), li == 0 ? erExternalPerimeter : erPerimeter, li == 0 ? ext_flow : perim_flow });
                }
                const Flow &last_flow = n_loops == 1 ? ext_flow : perim_flow;
                for (const ExPolygon &ex : offset_ex(sect, -float(d + 0.5 * last_flow.scaled_width() + 0.35 * solid_flow.scaled_width()))) {
                    std::unique_ptr<Fill> fl(Fill::new_from_type(ipMonotonic));
                    fl->set_bounding_box(object.bounding_box());
                    fl->layer_id        = un.lb;
                    fl->z               = un.zb;
                    fl->spacing         = solid_flow.spacing();
                    fl->angle           = float(Geometry::deg2rad(45. + 90. * (j % 2)));
                    fl->fixed_angle     = true;
                    fl->link_max_length = coord_t(scale_(3. * fl->spacing));
                    fl->overlap         = 0;
                    FillParams fp;
                    fp.density   = 1.f;
                    fp.monotonic = true;
                    Surface sf(stInternalSolid, ex);
                    Polylines lines;
                    try { lines = fl->fill_surface(&sf, fp); } catch (const Slic3r::CriticalException &) { lines.clear(); }
                    for (Polyline &pl : lines) tj.push_back({ std::move(pl), erSolidInfill, solid_flow });
                }
                auto *coll = new ExtrusionEntityCollection();
                coll->no_sort = true;
                for (const TJob &t : tj) {
                    if (t.pl.points.size() < 2) continue;
                    // resampled, each point at its height; runs of about the same thickness are one path
                    std::vector<Vec2d> xy;
                    for (size_t i = 0; i + 1 < t.pl.points.size(); ++ i) {
                        const Vec2d a = unscale(t.pl.points[i]), b = unscale(t.pl.points[i + 1]);
                        const int   ns = std::max(1, int(std::ceil((b - a).norm() / 0.3)));
                        for (int q = 0; q < ns; ++ q) xy.push_back(a + (b - a) * (double(q) / ns));
                    }
                    xy.push_back(unscale(t.pl.points.back()));
                    std::vector<double> zz(xy.size()), th(xy.size());
                    for (size_t i = 0; i < xy.size(); ++ i) {
                        double sv = vsample(xy[i].x(), xy[i].y());
                        if (std::isnan(sv)) sv = un.smean;
                        sv = std::clamp(sv, un.smin, un.smax);
                        th[i] = std::max(0.04, (un.zb - sv) / un.m);
                        zz[i] = un.zb - (un.m - j) * (un.zb - sv) / un.m;
                    }
                    size_t i0 = 0;
                    while (i0 + 1 < xy.size()) {
                        const double tb = std::round(th[i0] / 0.02) * 0.02;
                        size_t i1 = i0 + 1;
                        while (i1 + 1 < xy.size() && std::abs(std::round(th[i1] / 0.02) * 0.02 - tb) < 1e-9) ++ i1;
                        const double tt = std::max(0.02, tb);
                        const Flow   f  = t.flow.with_height(float(tt));
                        auto *path = new ExtrusionPath(t.role, f.mm3_per_mm(), float(f.width()), float(tt));
                        Polyline3 pl3;
                        for (size_t i = i0; i <= i1; ++ i)
                            pl3.append(Point3(coord_t(scale_(xy[i].x())), coord_t(scale_(xy[i].y())), coord_t(scale_(zz[i] - hz))));
                        path->polyline        = std::move(pl3);
                        path->z_contoured     = true;
                        path->nonplanar_shell = true;
                        coll->entities.push_back(path);
                        ++ stats.shell_paths;
                        i0 = i1;
                    }
                }
                if (coll->entities.empty()) delete coll;
                else shells[si].second->entities.push_back(coll);
            }
        }
        for (int pass_i = 0; pass_i < 2; ++ pass_i)
        for (const auto &[l, areas] : pass_i == 0 ? trip_any : by_layer) {
            const bool walls = pass_i == 1 || ! trip[l].first.empty();
            const ExPolygons &walled = pass_i == 1 ? areas : trip[l].first;
            const double pz = layers[l]->print_z;
            struct HJob { Polyline pl; ExtrusionRole role; const Flow *flow; };
            std::vector<HJob> hj;
            std::deque<Flow> infill_flow_keep; // (stable addresses for the sparse lines' flow)
            double d = 0.5 * ext_flow.scaled_width();
            for (int li = 0; li < n_loops; ++ li) {
                if (li == 1) d += 0.5 * (ext_flow.scaled_spacing() + perim_flow.scaled_spacing());
                else if (li > 1) d += perim_flow.scaled_spacing();
                const ExPolygons loops = walls ? offset_ex(walled, -float(d)) : ExPolygons();
                if (loops.empty()) break;
                for (const ExPolygon &ex : loops)
                    for (const Polygon &pg : to_polygons(ex))
                        hj.push_back({ pg.split_at_first_point(), li == 0 ? erExternalPerimeter : erPerimeter, li == 0 ? &ext_flow : &perim_flow });
            }
            const Flow &last_flow = n_loops == 1 ? ext_flow : perim_flow;
            // walled areas inside their loops; side-trip infill (no walls) right to its edge, less half a line
            ExPolygons fill_area = walls ? offset_ex(walled, -float(d + 0.5 * last_flow.scaled_width() + 0.35 * solid_flow.scaled_width())) : ExPolygons();
            if (pass_i == 0) {
                const ExPolygons bare = walls ? diff_ex(areas, walled) : areas;
                if (! bare.empty()) fill_area = union_ex(fill_area, offset_ex(bare, -float(0.5 * solid_flow.scaled_width())));
            }
            // UNLAYERED_MOD: a held island is filled as its layer would have been: solid within the shell layers of a top or
            // a bottom (the model's own slices that many layers up and down), sparse infill inside. All solid, a held
            // island that is a whole layer's interior (held whole: no seam) would be a solid block.
            ExPolygons sparse_area;
            if (pass_i == 1 && ! fill_area.empty()) {
                const PrintRegionConfig &rc = layerm->region().config();
                ExPolygons skin;
                const int top_n = std::max(1, rc.top_shell_layers.value), bot_n = std::max(1, rc.bottom_shell_layers.value);
                for (int k = 1; k <= top_n; ++ k)
                    append(skin, l + k < int(layers.size()) ? diff_ex(fill_area, orig_lslices[size_t(l + k)]) : fill_area);
                for (int k = 1; k <= bot_n; ++ k)
                    append(skin, l - k >= 0 ? diff_ex(fill_area, orig_lslices[size_t(l - k)]) : fill_area);
                // (a skin narrower than a few lines is solid all across, as the normal layers do)
                skin = intersection_ex(offset_ex(union_ex(skin), float(scale_(1.))), fill_area);
                if (rc.sparse_infill_density.value < 99.99) {
                    sparse_area = opening_ex(diff_ex(fill_area, skin), float(scale_(0.5)));
                    fill_area   = diff_ex(fill_area, sparse_area);
                }
                if (rc.sparse_infill_density.value > 0.01 && ! sparse_area.empty()) {
                    const Flow       infill_flow = layerm->flow(frInfill, P.h);
                    InfillPattern    pat         = rc.sparse_infill_pattern.value;
                    if (is_octree_infill_pattern(pat) || pat == ipLightning) pat = ipGrid; // (no octree or tree here)
                    for (const ExPolygon &ex : offset_ex(sparse_area, float(0.15 * infill_flow.scaled_width()))) {
                        std::unique_ptr<Fill> fl(Fill::new_from_type(pat));
                        fl->set_bounding_box(object.bounding_box());
                        fl->layer_id = l;
                        fl->z        = pz;
                        fl->spacing  = infill_flow.spacing();
                        fl->angle    = float(Geometry::deg2rad(rc.infill_direction.value));
                        FillParams fp;
                        fp.density = float(rc.sparse_infill_density.value / 100.);
                        Surface sf(stInternal, ex);
                        Polylines lines;
                        try { lines = fl->fill_surface(&sf, fp); } catch (const Slic3r::CriticalException &) { lines.clear(); }
                        for (Polyline &pl : lines)
                            hj.push_back({ std::move(pl), erInternalInfill, &infill_flow_keep.emplace_back(infill_flow) });
                    }
                }
            }
            for (const ExPolygon &ex : fill_area) {
                std::unique_ptr<Fill> fl(Fill::new_from_type(ipMonotonic));
                fl->set_bounding_box(object.bounding_box());
                fl->layer_id        = l;
                fl->z               = pz;
                fl->spacing         = solid_flow.spacing();
                fl->angle           = float(Geometry::deg2rad(45. + 90. * (l % 2)));
                fl->fixed_angle     = true;
                fl->link_max_length = coord_t(scale_(3. * fl->spacing));
                fl->overlap         = 0;
                FillParams fp;
                fp.density   = 1.f;
                fp.monotonic = true;
                Surface sf(stInternalSolid, ex);
                Polylines lines;
                try { lines = fl->fill_surface(&sf, fp); } catch (const Slic3r::CriticalException &) { lines.clear(); }
                for (Polyline &pl : lines)
                    hj.push_back({ std::move(pl), erSolidInfill, &solid_flow });
            }
            auto *coll = new ExtrusionEntityCollection();
            coll->no_sort = true;
            for (const HJob &j : hj) {
                if (j.pl.points.size() < 2)
                    continue;
                auto *path = new ExtrusionPath(j.role, j.flow->mm3_per_mm(), float(j.flow->width()), float(P.h));
                Polyline3 pl3;
                for (const Point &q : j.pl.points)
                    pl3.append(Point3(q.x(), q.y(), coord_t(scale_(pz - hz))));
                path->polyline        = std::move(pl3);
                path->z_contoured     = true;
                path->nonplanar_shell = true;
                coll->entities.push_back(path);
                ++ stats.shell_paths;
            }
            if (coll->entities.empty())
                delete coll;
            else if (pass_i == 0)
                front.push_back(coll);
            else
                shells[si].second->entities.push_back(coll);
        }
        if (! front.empty())
            shells[si].second->entities.insert(shells[si].second->entities.begin(), front.begin(), front.end());
    }
    // The layer over a host stands on the held islands too, for its walls' overhang test (LayerRegion uses lslices_with_floor
    // as the layer below when it is set).
    for (Layer *ly : layers) ly->lslices_with_floor.clear();
    if (out.held_under.size() == layers.size())
        for (size_t l = 1; l < layers.size(); ++ l)
            if (! out.held_under[l].empty())
                layers[l]->lslices_with_floor = union_ex(layers[l - 1]->lslices, out.held_under[l]);

    // Shells: the patches of one layer region merge into one shell, layer k of every patch together, so curved
    // layer k is one layer in the G-code. Kept aside; make_nonplanar_top() puts them into the fills after infill.
    // UNLAYERED_MOD: the staggered tops' early layers come last on their layer, after that layer's own tops and the islands held
    // for them: those print flat at its height, under the early layers' highest points.
    for (auto &e : with_top) shells.push_back(std::move(e));
    const size_t n_own = shells.size();
    // The pieces that print by their height: one collection per layer, before the early curved layers there (which lie on
    // them), deepest curved layer first, the nearest piece next, from its nearer end.
    {
        std::map<std::pair<int, size_t>, std::vector<Piece *>> by_layer;
        for (Piece &p : pieces) by_layer[{ p.l, p.region }].push_back(&p);
        decltype(early) first;
        for (auto &[key, ps] : by_layer) {
            auto *c = new ExtrusionEntityCollection();
            c->no_sort = true;
            Point at(0, 0);
            for (int k = 0; k < P.n; ++ k)
                for (;;) {
                    Piece *best = nullptr; double bd = std::numeric_limits<double>::max(); bool rev = false;
                    for (Piece *p : ps) {
                        if (! p->path || p->k != k) continue;
                        const Point3 &a = p->path->polyline.points.front(), &b = p->path->polyline.points.back();
                        const double da = (Point(a.x(), a.y()) - at).cast<double>().squaredNorm(), db = (Point(b.x(), b.y()) - at).cast<double>().squaredNorm();
                        if (da < bd) { bd = da; best = p; rev = false; }
                        if (db < bd && p->path->np_flow.empty()) { bd = db; best = p; rev = true; }
                    }
                    if (best == nullptr) break;
                    Points3 &pts = best->path->polyline.points;
                    if (rev) std::reverse(pts.begin(), pts.end());
                    const coord_t dz = coord_t(scale_(best->host_z - layers[size_t(key.first)]->print_z));
                    for (Point3 &pt : pts) pt.z() += dz;
                    at = Point(pts.back().x(), pts.back().y());
                    c->entities.push_back(best->path.release());
                }
            auto e = std::make_unique<ExtrusionEntityCollection>();
            e->no_sort = true;
            e->entities.push_back(c);
            for (int k = 0; k < P.n; ++ k) {
                auto *sep = new ExtrusionEntityCollection(); // (the early curved layers merge in behind)
                sep->no_sort = true;
                e->entities.push_back(sep);
            }
            first.emplace_back(layers[size_t(key.first)]->regions()[key.second], std::move(e));
        }
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np print times: %zu pieces by height on %zu layers\n", pieces.size(), first.size());
        // (every early shell starts with a place for them)
        for (auto &e : early) {
            auto *sep = new ExtrusionEntityCollection();
            sep->no_sort = true;
            e.second->entities.insert(e.second->entities.begin(), sep);
        }
        for (auto &e : first) shells.push_back(std::move(e));
    }
    for (auto &e : early) shells.push_back(std::move(e));
    std::map<std::pair<size_t, size_t>, size_t> early_at; // layer, region -> index of its first early child
    for (size_t si = 0; si < shells.size(); ++ si) {
        auto &[layerm, shell] = shells[si];
        const size_t li = size_t(layerm->layer()->id());
        size_t ri = 0;
        for (size_t r = 0; r < layerm->layer()->regions().size(); ++ r)
            if (layerm->layer()->regions()[r] == layerm) ri = r;
        auto it = std::find_if(out.shells.begin(), out.shells.end(), [&](const NpCached::Shell &s) { return s.layer == li && s.region == ri; });
        if (it == out.shells.end()) {
            if (si >= n_own) early_at[{ li, ri }] = 0;
            out.shells.push_back({ li, ri, std::move(shell) });
            continue;
        }
        const size_t at = si < n_own ? 0 : early_at.emplace(std::make_pair(li, ri), it->shell->entities.size()).first->second;
        for (size_t k0 = 0; k0 < shell->entities.size(); ++ k0) {
            const size_t k = at + k0;
            // (held islands make shells of one layer region differ in their number of children)
            while (k >= it->shell->entities.size()) {
                auto *add = new ExtrusionEntityCollection();
                add->no_sort = true;
                it->shell->entities.push_back(add);
            }
            auto *src = static_cast<ExtrusionEntityCollection *>(shell->entities[k0]);
            auto *dst = static_cast<ExtrusionEntityCollection *>(it->shell->entities[k]);
            dst->entities.insert(dst->entities.end(), src->entities.begin(), src->entities.end());
            src->entities.clear();
        }
    }
    for (NpCached::Shell &sh : out.shells) {
        auto &ents = sh.shell->entities;
        for (auto it = ents.begin(); it != ents.end();) {
            if (static_cast<ExtrusionEntityCollection *>(*it)->entities.empty()) { delete *it; it = ents.erase(it); }
            else ++ it;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    stats.ms_analysis = ms(t_begin, t_shell);
    stats.ms_shells   = ms(t_shell, t_clip);
    stats.ms_clip     = ms(t_clip, t_end);
    BOOST_LOG_TRIVIAL(info) << "Nonplanar layers: " << stats.patches << " patch(es), " << stats.curved_layers << " curved layers, "
                            << stats.shell_paths << " shell paths, " << stats.clipped_layers << " clipped layers, max shell z "
                            << stats.max_shell_z << ", planar kept (no curved cover) " << stats.kept_planar_mm2 << " mm2; ms: analysis "
                            << stats.ms_analysis << ", shells " << stats.ms_shells << ", clip " << stats.ms_clip;
    if (std::getenv("NPTOP_DEBUG") != nullptr)
        std::fprintf(stderr, "np stats: patches %zu paths %zu clipped %zu kept_planar %.2f mm2 ms analysis %.0f shells %.0f clip %.0f\n",
                     stats.patches, stats.shell_paths, stats.clipped_layers, stats.kept_planar_mm2, stats.ms_analysis, stats.ms_shells, stats.ms_clip);
    return stats;
}

// The mesh the analysis casts rays on and slices, in the slice frame, and the cut-plane ceilings (as in
// PrintObject::contour_z()).
static void np_object_mesh(const PrintObject &object, TriangleMesh &mesh, std::vector<Layer::ContourZCeiling> &ceilings)
{
    for (const ModelVolume *v : object.model_object()->volumes)
        if (v->is_model_part() && (! object.is_segment() || segment_includes_volume(&*object.segment(), *v))) {
            TriangleMesh vol_mesh(v->mesh());
            // UNLAYERED_MOD -- keep a mirrored volume or instance outward-facing: the analysis reads the top
            // from the face normals (log review 11/02: a mirrored part got no curved top, silently)
            vol_mesh.transform(v->get_matrix(), true);
            mesh.merge(vol_mesh);
        }
    const Transform3d &trafo = object.object_to_slice();
    mesh.transform(trafo, true);
    if (object.is_segment()) {
        const Eigen::Matrix3d a_inv_t = trafo.linear().inverse().transpose();
        for (const CutSegmentClip &clip : object.segment()->clips) {
            const Vec3d  n_s = a_inv_t * clip.normal;
            const double len = n_s.norm();
            if (len > EPSILON)
                ceilings.push_back({ n_s / len, (clip.offset + n_s.dot(trafo.translation())) / len });
        }
    }
}

std::string nonplanar_top_clip_slices(PrintObject &object, size_t *skipped_tops)
{
    if (skipped_tops != nullptr)
        *skipped_tops = 0;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        g_np_cache.erase(&object);
    }
    if (! nonplanar_top_requested(object) || object.layers().size() < 2)
        return std::string();
    TriangleMesh                        tmesh;
    std::vector<Layer::ContourZCeiling> ceilings;
    np_object_mesh(object, tmesh, ceilings);
    // UNLAYERED_MOD -- test the slice FRAME, not the part. object_to_slice() is the frame's rotation
    // (layer_rotation_b/c, a cut segment's build normal, a belt) times the object's own placement
    // object.trafo(), so a part that is merely rotated on the plate -- auto-orient, a rotated import --
    // read as "tilted" and lost its nonplanar layers (2026-11-02) although it is sliced in flat,
    // world-horizontal layers. np_object_mesh() already brings the mesh into the slice frame.
    // A tilted frame works with the angle limits reduced by the tilt (np_build); only one tilted past the limit is skipped.
    if (const double tilt = np_frame_tilt_deg(object); tilt > 1e-6) {
        const PrintRegionConfig *rc = nullptr;
        for (size_t r = 0; r < object.num_printing_regions() && rc == nullptr; ++ r)
            if (object.printing_region(r).config().nonplanar_layers.value)
                rc = &object.printing_region(r).config();
        if (rc != nullptr) {
            const double limit = nonplanar_effective_max_angle(*rc, object.print()->config());
            if (limit - tilt < kFlatSlopeDeg)
                return "this chunk is tilted " + std::to_string(int(std::lround(tilt))) + " degrees, more than its nonplanar angle limit of " +
                       std::to_string(int(std::lround(limit))) + " degrees allows";
        }
    }
    if (tmesh.empty())
        return std::string();
    sla::IndexedMesh imesh(tmesh);
    imesh.ground_level_offset(-tmesh.bounding_box().min.z());
    auto        cached = std::make_shared<NpCached>();
    std::string skip;
    const NonplanarTopStats stats = np_build(object, imesh, tmesh.its, ceilings, *cached, skip);
    if (skipped_tops != nullptr)
        *skipped_tops = stats.skipped_tops;
    if (! skip.empty()) {
        BOOST_LOG_TRIVIAL(info) << "Nonplanar layers skipped for " << object.model_object()->name << ": " << skip;
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np skipped for %s: %s\n", object.model_object()->name.c_str(), skip.c_str());
        return skip;
    }
    if (cached->shells.empty())
        return std::string();
    for (const Layer *l : object.layers()) cached->layers.push_back(l);
    cached->zaa = np_build_zaa(object, *cached);
    std::lock_guard<std::mutex> lock(g_np_cache_mutex);
    g_np_cache[&object] = std::move(cached);
    return std::string();
}

ExPolygons nonplanar_held_above(const Layer &layer)
{
    std::shared_ptr<NpCached> cached;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        auto it = g_np_cache.find(layer.object());
        if (it != g_np_cache.end()) cached = it->second;
    }
    if (! cached)
        return ExPolygons();
    const auto it = std::find(cached->layers.begin(), cached->layers.end(), &layer);
    if (it == cached->layers.end())
        return ExPolygons();
    const size_t l = size_t(it - cached->layers.begin());
    ExPolygons out = l < cached->held_above.size() ? cached->held_above[l] : ExPolygons();
    // UNLAYERED_MOD: what the layer above gave up to a curved top is covered too (by the curved layers): no one-wall top on the
    // planar steps under them, which broke the walls up into steps of their own. NPTOP_NO_STEP_WALLS=1: off.
    if (l + 1 < cached->cut.size() && ! cached->cut[l + 1].empty() && std::getenv("NPTOP_NO_STEP_WALLS") == nullptr)
        append(out, intersection_ex(cached->cut[l + 1], cached->cover));
    return out.empty() ? out : union_ex(out);
}

std::shared_ptr<const NonplanarZaaLimits> nonplanar_top_zaa_limits(const PrintObject &object)
{
    std::shared_ptr<NpCached> cached;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        auto it = g_np_cache.find(&object);
        if (it != g_np_cache.end()) cached = it->second;
    }
    const auto layers = object.layers();
    if (! cached || cached->layers.size() != layers.size() || ! std::equal(layers.begin(), layers.end(), cached->layers.begin()))
        return nullptr;
    return cached->zaa;
}

void nonplanar_top_retype_surfaces(PrintObject &object)
{
    std::shared_ptr<NpCached> cached;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        auto it = g_np_cache.find(&object);
        if (it != g_np_cache.end()) cached = it->second;
    }
    const LayerPtrs &layers = object.layers();
    if (! cached || cached->layers.size() != layers.size() || ! std::equal(layers.begin(), layers.end(), cached->layers.begin()) ||
        cached->cut.size() != layers.size()) {
        if (std::getenv("NPTOP_DEBUG") != nullptr)
            std::fprintf(stderr, "np retype: no cache (%d)\n", int(cached != nullptr));
        return;
    }
    if (std::getenv("NPTOP_DEBUG") != nullptr) {
        size_t n = 0; for (const ExPolygons &c : cached->cut) n += ! c.empty();
        std::fprintf(stderr, "np retype: %zu layers with a cut\n", n);
    }
    // The holes left in the slices (see out.hole): clipped out of the walls, gap fill and fill areas now, so the infill
    // simply ends at them.
    if (cached->hole.size() == layers.size())
        tbb::parallel_for(tbb::blocked_range<size_t>(0, layers.size()), [&](const tbb::blocked_range<size_t> &range) {
            for (size_t l = range.begin(); l < range.end(); ++ l) {
                const ExPolygons &hole = cached->hole[l];
                if (hole.empty()) continue;
                const BoundingBox hb = get_extents(hole);
                for (LayerRegion *layerm : layers[l]->regions()) {
                    for (ExtrusionEntityCollection *eec : { &layerm->perimeters, &layerm->thin_fills }) {
                        ExtrusionEntityCollection kept;
                        kept.no_sort = eec->no_sort;
                        bool changed = false;
                        for (const ExtrusionEntity *e : eec->entities) changed |= clip_entity(e, hole, hb, kept);
                        if (changed) *eec = std::move(kept);
                    }
                    for (SurfaceCollection *sc : { &layerm->slices, &layerm->fill_surfaces }) {
                        Surfaces out;
                        for (Surface &srf : sc->surfaces)
                            for (ExPolygon &ex : diff_ex(srf.expolygon, hole)) out.emplace_back(srf, std::move(ex));
                        sc->surfaces = std::move(out);
                    }
                    layerm->fill_expolygons            = diff_ex(layerm->fill_expolygons, hole);
                    layerm->fill_no_overlap_expolygons = diff_ex(layerm->fill_no_overlap_expolygons, hole);
                }
            }
        });
    // "The shell is the top": a planar top that only exists because the layer above was taken away for a shell
    // is not a top surface. It becomes internal: sparse infill runs up to the shell, which sits on it the way a planar
    // top shell sits on infill; no top shells grow down from it and nothing irons it. With little or no infill there
    // would be nothing to carry the first curved layer, so then it is one internal solid layer instead. (Internal
    // solid everywhere was +34 % filament on the coaster: Orca widens solid over sparse by its anchoring margins.)
    // When the curved layers are fewer than the planar top shell's layers, the difference is made up by that many internal
    // solid planar layers directly under the shell (not top surface, not ironed), so the whole top is as thick as a planar
    // top shell. The lowest of them is bridged over sparse infill by the normal bridge-over-infill step.
    const int m = solid_layers_under_shell(object);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, layers.size() > 0 ? layers.size() - 1 : 0), [&](const tbb::blocked_range<size_t> &range) {
        for (size_t l = range.begin(); l < range.end(); ++ l) {
            // The shell's band starts within the next max(1, m) layers up from here.
            ExPolygons above;
            for (int j = 1; j <= std::max(1, m) && l + j < layers.size(); ++ j)
                append(above, cached->cut[l + j]);
            if (above.empty()) continue;
            const ExPolygons under = intersection_ex(offset_ex(union_ex(above), float(scale_(0.1))), cached->cover);
            if (under.empty()) continue;
            for (LayerRegion *layerm : layers[l]->regions()) {
                const SurfaceType st = m > 0 || layerm->region().config().sparse_infill_density.value < 10. ? stInternalSolid : stInternal;
                for (SurfaceCollection *sc : { &layerm->slices, &layerm->fill_surfaces }) {
                    Surfaces out;
                    bool changed = false;
                    for (Surface &s : sc->surfaces) {
                        if (s.surface_type != stTop && (m == 0 || s.surface_type != stInternal)) { out.push_back(std::move(s)); continue; }
                        ExPolygons in = intersection_ex(s.expolygon, under);
                        if (in.empty()) { out.push_back(std::move(s)); continue; }
                        changed = true;
                        for (ExPolygon &ex : diff_ex(s.expolygon, under)) out.emplace_back(s, std::move(ex));
                        for (ExPolygon &ex : in) { out.emplace_back(s, std::move(ex)); out.back().surface_type = st; }
                    }
                    sc->surfaces = std::move(out); // always: every surface was moved into `out`
                }
            }
        }
    });
    // Hold-back: the layer over a host stands on held islands printed with the shell; the clipped layer below has nothing
    // there, so it was classified as a bottom (a bridge over air).
    if (cached->held_under.size() == layers.size())
        for (size_t l = 0; l < layers.size(); ++ l) {
            if (cached->held_under[l].empty()) continue;
            const ExPolygons under = union_ex(cached->held_under[l]);
            for (LayerRegion *layerm : layers[l]->regions())
                for (SurfaceCollection *sc : { &layerm->slices, &layerm->fill_surfaces }) {
                    Surfaces out;
                    for (Surface &s : sc->surfaces) {
                        if (s.surface_type != stBottom && s.surface_type != stBottomBridge) { out.push_back(std::move(s)); continue; }
                        for (ExPolygon &ex : diff_ex(s.expolygon, under)) out.emplace_back(s, std::move(ex));
                        for (ExPolygon &ex : intersection_ex(s.expolygon, under)) { out.emplace_back(s, std::move(ex)); out.back().surface_type = stInternalSolid; }
                    }
                    sc->surfaces = std::move(out);
                }
        }
    // Hold-back, the other end: the layer a held island pauses on has nothing above it until the island resumes, so it
    // was classified as a top. It is covered later, so it is plain sparse infill, as if the island were already above it:
    // the infill grid is fixed per layer, so it runs on unbroken into the island; no top pattern, no solid band, no bridge
    // over it, no ironing (2026-11-02).
    if (cached->held_above.size() == layers.size())
        for (size_t l = 0; l < layers.size(); ++ l) {
            if (cached->held_above[l].empty()) continue;
            const ExPolygons above = union_ex(cached->held_above[l]);
            for (LayerRegion *layerm : layers[l]->regions())
                for (SurfaceCollection *sc : { &layerm->slices, &layerm->fill_surfaces }) {
                    Surfaces out;
                    for (Surface &s : sc->surfaces) {
                        if (s.surface_type != stTop) { out.push_back(std::move(s)); continue; }
                        for (ExPolygon &ex : diff_ex(s.expolygon, above)) out.emplace_back(s, std::move(ex));
                        for (ExPolygon &ex : intersection_ex(s.expolygon, above)) { out.emplace_back(s, std::move(ex)); out.back().surface_type = stInternal; }
                    }
                    sc->surfaces = std::move(out);
                }
        }
}

void nonplanar_top_shell_authority(PrintObject &object)
{
    if (std::getenv("NPTOP_NO_AUTH") != nullptr)
        return;
    std::shared_ptr<NpCached> cached;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        auto it = g_np_cache.find(&object);
        if (it != g_np_cache.end()) cached = it->second;
    }
    const LayerPtrs &layers = object.layers();
    if (! cached || cached->layers.size() != layers.size() || ! std::equal(layers.begin(), layers.end(), cached->layers.begin()) ||
        cached->cut.size() != layers.size())
        return;
    // Orca makes the area under a removed top solid for the top-shell depth (vertical shells, horizontal shells, bridges
    // over infill) as if it were a planar top; under a curved shell that was +34 % filament on the coaster. Within the
    // shadow of a shell (its band in the next top_shell_layers layers up) solid and bridge infill go back to sparse,
    // except where a bottom surface needs its own shells.
    if (const char *probe = std::getenv("NPTOP_PROBE")) {
        double px = 0, py = 0;
        if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
            const Point pp = Point::new_scale(px, py);
            for (const Layer *ly : layers)
                for (const LayerRegion *lr : ly->regions())
                    for (const Surface &s : lr->fill_surfaces.surfaces)
                        if (s.expolygon.contains(pp))
                            std::fprintf(stderr, "np auth-start probe layer %zu: type %d\n", size_t(ly->id()), int(s.surface_type));
        }
    }
    const int solid_under = solid_layers_under_shell(object);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, layers.size()), [&](const tbb::blocked_range<size_t> &range) {
        for (size_t l = range.begin(); l < range.end(); ++ l) {
            for (LayerRegion *layerm : layers[l]->regions()) {
                const PrintRegionConfig &rc = layerm->region().config();
                const int depth  = std::max(1, rc.top_shell_layers.value + 1);
                const int bdepth = std::max(0, rc.bottom_shell_layers.value);
                ExPolygons shadow;
                for (int j = 1; j <= depth && l + j < layers.size(); ++ j)
                    append(shadow, cached->cut[l + j]);
                if (shadow.empty()) continue;
                shadow = intersection_ex(union_ex(shadow), cached->cover);
                // Bottom shells keep their solid layers.
                ExPolygons bottoms;
                for (int j = 0; j <= bdepth && j <= int(l); ++ j)
                    for (const LayerRegion *lr : layers[l - j]->regions())
                        for (const Surface &s : lr->slices.surfaces)
                            if (s.surface_type == stBottom || s.surface_type == stBottomBridge) bottoms.push_back(s.expolygon);
                if (! bottoms.empty())
                    shadow = diff_ex(shadow, offset_ex(union_ex(bottoms), float(scale_(1.))));
                if (shadow.empty()) continue;
                // With little or no infill the layer right under the shell stays solid, to carry it.
                if (const char *probe = std::getenv("NPTOP_PROBE")) {
                    double px = 0, py = 0;
                    if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
                        const Point pp = Point::new_scale(px, py);
                        for (const Surface &s : layerm->fill_surfaces.surfaces)
                            if (s.expolygon.contains(pp))
                                std::fprintf(stderr, "np auth probe layer %zu z %.2f: fill surface type %d\n", l, layers[l]->print_z, int(s.surface_type));
                        bool in_sl = false;
                        for (const ExPolygon &ex : layers[l]->lslices) in_sl |= ex.contains(pp);
                        if (in_sl) std::fprintf(stderr, "np auth probe layer %zu: in lslices\n", l);
                    }
                }
                ExPolygons keep_solid;
                if (rc.sparse_infill_density.value < 10. && l + 1 < layers.size())
                    keep_solid = cached->cut[l + 1];
                // The solid layers under the shell (see nonplanar_top_retype_surfaces) stay solid.
                for (int j = 1; j <= solid_under && l + j < layers.size(); ++ j)
                    append(keep_solid, cached->cut[l + j]);
                if (solid_under > 0 && ! keep_solid.empty())
                    keep_solid = union_ex(keep_solid);
                Surfaces out;
                bool changed = false;
                for (Surface &s : layerm->fill_surfaces.surfaces) {
                    if (s.surface_type != stInternalSolid && s.surface_type != stInternalBridge && s.surface_type != stTop) {
                        out.push_back(std::move(s));
                        continue;
                    }
                    ExPolygons in = intersection_ex(s.expolygon, keep_solid.empty() ? shadow : diff_ex(shadow, keep_solid));
                    if (in.empty()) { out.push_back(std::move(s)); continue; }
                    changed = true;
                    for (ExPolygon &ex : diff_ex(s.expolygon, in)) out.emplace_back(s, std::move(ex));
                    for (ExPolygon &ex : in) {
                        out.emplace_back(s, std::move(ex));
                        out.back().surface_type = stInternal;
                    }
                }
                // (always put them back: the loop above moved every surface into `out`)
                layerm->fill_surfaces.surfaces = std::move(out);
                if (changed) {
                    if (const char *probe = std::getenv("NPTOP_PROBE")) {
                        double px = 0, py = 0;
                        if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
                            const Point pp = Point::new_scale(px, py);
                            for (const Surface &s : layerm->fill_surfaces.surfaces)
                                if (s.expolygon.contains(pp))
                                    std::fprintf(stderr, "np auth probe AFTER layer %zu z %.2f: fill surface type %d\n", l, layers[l]->print_z, int(s.surface_type));
                        }
                    }
                }
            }
        }
    });
}

NonplanarTopStats make_nonplanar_top(PrintObject &object, const sla::IndexedMesh &, const std::vector<Layer::ContourZCeiling> &)
{
    NonplanarTopStats stats;
    const LayerPtrs &layers = object.layers();
    if (const char *probe = std::getenv("NPTOP_PROBE")) {
        double px = 0, py = 0;
        if (std::sscanf(probe, "%lf,%lf", &px, &py) == 2) {
            const Point pp = Point::new_scale(px, py);
            for (const Layer *l : layers) {
                bool fs = false, sl = false;
                for (const LayerRegion *lr : l->regions()) {
                    for (const Surface &s : lr->fill_surfaces.surfaces) fs |= s.expolygon.contains(pp);
                    for (const Surface &s : lr->slices.surfaces) sl |= s.expolygon.contains(pp);
                }
                size_t np_close = 0;
                std::vector<const ExtrusionPath *> paths;
                for (const LayerRegion *lr : l->regions())
                    for (const ExtrusionEntity *e : lr->fills.entities) {
                        std::function<void(const ExtrusionEntity *)> v = [&](const ExtrusionEntity *x) {
                            if (auto *c = dynamic_cast<const ExtrusionEntityCollection *>(x)) { for (auto *y : c->entities) v(y); return; }
                            paths.clear(); collect_paths(x, paths);
                            for (const ExtrusionPath *p : paths)
                                for (const Point3 &q : p->polyline.points)
                                    np_close += (Point(q.x(), q.y()) - pp).cast<double>().norm() < scale_(0.8);
                        };
                        v(e);
                    }
                if (fs || sl || np_close)
                    std::fprintf(stderr, "np fills probe layer %zu z %.2f: fill_surface %d slices %d fill points np_close %zu\n", size_t(l->id()), l->print_z, int(fs), int(sl), np_close);
            }
        }
    }
    // Idempotent: drop shells a previous run left in the fills (ironing can re-run without infill).
    for (Layer *layer : layers)
        for (LayerRegion *layerm : layer->regions()) {
            ExtrusionEntitiesPtr &ents = layerm->fills.entities;
            for (auto it = ents.begin(); it != ents.end();) {
                if (is_shell(*it)) { delete *it; it = ents.erase(it); }
                else ++ it;
            }
        }
    std::shared_ptr<NpCached> cached;
    {
        std::lock_guard<std::mutex> lock(g_np_cache_mutex);
        auto it = g_np_cache.find(&object);
        if (it != g_np_cache.end()) cached = it->second;
    }
    if (! cached || cached->layers.size() != layers.size() || ! std::equal(layers.begin(), layers.end(), cached->layers.begin()))
        return stats;
    for (const NpCached::Shell &sh : cached->shells) {
        if (sh.layer >= layers.size() || sh.region >= layers[sh.layer]->regions().size()) continue;
        layers[sh.layer]->regions()[sh.region]->fills.entities.push_back(sh.shell->clone());
        ++ stats.patches;
        std::vector<const ExtrusionPath *> paths;
        for (const ExtrusionEntity *k : sh.shell->entities)
            for (const ExtrusionEntity *e : static_cast<const ExtrusionEntityCollection *>(k)->entities) { paths.clear(); collect_paths(e, paths); stats.shell_paths += paths.size(); }
    }
    return stats;
}

} // namespace Slic3r
