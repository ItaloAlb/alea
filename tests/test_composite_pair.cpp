// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Contract tests of CompositePairTerm (hamiltonian/composite_pair.h): the
// rigid-charge and point-dipole pair potentials of composite particles.  The
// reference values of the e–h–e trilayer (d = 1, ε = 1) are the closed forms
// of the header and the numbers quoted with the request for the term; the
// periodic checks compare with lattice sums and integrals done here by brute
// force, independently of the term.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "hamiltonian/composite_pair.h"
#include "hamiltonian/inverse_power.h"
#include "population/particle_group.h"
#include "population/simulation_cell.h"
#include "population/walker_set.h"

using alea::CompositePairChannel;
using alea::CompositePairRow;
using alea::CompositePairTerm;
using alea::InversePowerTerm;
using alea::ParticleGroup;
using alea::PointCharge;
using alea::SimulationCell;
using alea::WalkerSet;
using Catch::Approx;

namespace {

ParticleGroup group(const std::string& name, std::size_t first, std::size_t last) {
    ParticleGroup g;
    g.name = name;
    g.charge = 0.0;
    g.first = first;
    g.last = last;
    g.count = last - first;
    return g;
}

SimulationCell cell_2d(double a1x, double a1y, double a2x, double a2y) {
    const std::vector<double> v{a1x, a1y, a2x, a2y};
    return SimulationCell(2, std::span<const double>(v));
}

SimulationCell hexagonal(double L) { return cell_2d(L, 0.0, 0.5 * L, 0.5 * std::sqrt(3.0) * L); }

// The e–h–e trilayer at d = 1: ↑ = (electron at +1, hole at 0),
// ↓ = (hole at 0, electron at −1).
const std::vector<PointCharge> kUp{{-1.0, 1.0}, {1.0, 0.0}};
const std::vector<PointCharge> kDown{{1.0, 0.0}, {-1.0, -1.0}};

// Closed forms of the header (trilayer, d = 1, ε = 1).
double v_up_up(double r) { return 2.0 / r - 2.0 / std::sqrt(r * r + 1.0); }
double v_up_down(double r) {
    return 1.0 / r + 1.0 / std::sqrt(r * r + 4.0) - 2.0 / std::sqrt(r * r + 1.0);
}
// The same in extended precision: at r ~ 10⁴ the 1/r parts cancel to ~1/r³,
// which costs ~r² ε of relative accuracy, too much for a 1e−9 reference.
long double v_up_up_ld(long double r) { return 2.0L / r - 2.0L / std::sqrt(r * r + 1.0L); }
long double v_up_down_ld(long double r) {
    return 1.0L / r + 1.0L / std::sqrt(r * r + 4.0L) - 2.0L / std::sqrt(r * r + 1.0L);
}

// The trilayer term for groups ↑ = rows [0, n_up), ↓ = [n_up, n_up + n_down):
// channels (↑, ↑), (↑, ↓), (↓, ↓), in that order.
CompositePairTerm trilayer(std::size_t n_up, std::size_t n_down, const SimulationCell& cell) {
    const ParticleGroup up = group("up", 0, n_up), down = group("down", n_up, n_up + n_down);
    std::vector<CompositePairChannel> channels;
    channels.push_back(alea::rigid_charge_channel(up, kUp, up, kUp, 1.0, "rigid_charges"));
    channels.push_back(alea::rigid_charge_channel(up, kUp, down, kDown, 1.0, "rigid_charges"));
    channels.push_back(alea::rigid_charge_channel(down, kDown, down, kDown, 1.0, "rigid_charges"));
    return CompositePairTerm("rigid_charges", std::move(channels), cell);
}

using Points = std::vector<std::array<double, 2>>;

// Walker w of ws at the given points; tables rebuilt.
void place(WalkerSet& ws, const Points& pts, std::size_t w) {
    const std::size_t nw = ws.num_walkers();
    for (std::size_t i = 0; i < pts.size(); ++i)
        for (std::size_t d = 0; d < 2; ++d) ws.positions()[i * 2 * nw + d * nw + w] = pts[i][d];
    ws.dist_tables().build_all(ws.positions());
}

template <class Term>
double energy(const Term& term, WalkerSet& ws, std::size_t w = 0) {
    std::vector<double> v(ws.num_walkers(), 0.0);
    term.evaluate_potential(ws, v, w, w + 1);
    return v[w];
}

// n points in [0, L)² with no pair closer than r_min at minimum image of the
// L × L square (in an open cell the true distances are at least these).
Points spread(std::size_t n, double L, double r_min, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, L);
    Points pts;
    while (pts.size() < n) {
        const std::array<double, 2> p{u(rng), u(rng)};
        bool ok = true;
        for (const auto& q : pts) {
            double r2 = 0.0;
            for (std::size_t d = 0; d < 2; ++d) {
                double del = p[d] - q[d];
                del -= L * std::nearbyint(del / L);
                r2 += del * del;
            }
            ok = ok && r2 > r_min * r_min;
        }
        if (ok) pts.push_back(p);
    }
    return pts;
}

// ∫_ρ^∞ v(r) r dr = ρ² ∫_0^1 v(ρ/t) t⁻³ dt by composite Simpson in t; the
// integrand tends to C₃/ρ³ as t → 0 for v ~ C₃/r³.  Independent of the term's
// closed form.
template <class V>
double tail_by_quadrature(V v, double rho, int n = 200000) {
    const long double h = 1.0L / n;
    auto g = [&](long double t) -> long double {
        return static_cast<long double>(v(rho / t)) / (t * t * t);
    };
    long double sum = g(1.0L);
    for (int i = 1; i < n; ++i) sum += (i % 2 ? 4.0L : 2.0L) * g(i * h);
    // g(0) = lim v(ρ/t)/t³ = C₃/ρ³, taken from the next node (an O(h) error at
    // the end node, weighted by h/3: negligible).
    sum += g(h);
    return static_cast<double>(static_cast<long double>(rho) * rho * sum * h / 3.0L);
}

}  // namespace

TEST_CASE("rigid charges of the trilayer reproduce the closed forms and the requested values",
          "[composite_pair]") {
    const CompositePairTerm term = trilayer(2, 2, SimulationCell(2));
    for (const double r : {0.05, 0.5, 1.0, 1.5, 2.0, 3.7, 10.0}) {
        INFO("r = " << r);
        CHECK(term.pair_value(0, r) == Approx(v_up_up(r)).epsilon(1e-14));
        CHECK(term.pair_value(1, r) == Approx(v_up_down(r)).epsilon(1e-13));
        CHECK(term.pair_value(2, r) == Approx(v_up_up(r)).epsilon(1e-14));  // ↓↓ mirrors ↑↑
    }
    // The values quoted with the request (four digits).
    CHECK(term.pair_value(0, 1.0) == Approx(0.5858).margin(5e-5));
    CHECK(term.pair_value(1, 1.0) == Approx(0.0330).margin(5e-5));
    CHECK(term.pair_value(1, 1.5) == Approx(-0.0427).margin(5e-5));
}

TEST_CASE("rigid charges decay as p_a p_b / (eps r^3) with the requested trilayer asymptotes",
          "[composite_pair]") {
    const CompositePairTerm term = trilayer(2, 2, SimulationCell(2));
    // r⁵ (v_↑↑ + v_↑↓) → 9/2 and r³ (v_↑↑ − v_↑↓) → 2, with O(r⁻²) corrections.
    const double r = 200.0;
    CHECK(std::pow(r, 5) * (term.pair_value(0, r) + term.pair_value(1, r)) ==
          Approx(4.5).epsilon(1e-3));
    CHECK(std::pow(r, 3) * (term.pair_value(0, r) - term.pair_value(1, r)) ==
          Approx(2.0).epsilon(1e-3));

    // A generic neutral pair: p = Σ q z, v → p_a p_b / (ε r³).
    const ParticleGroup a = group("a", 0, 1), b = group("b", 1, 2);
    const std::vector<PointCharge> qa{{2.0, 0.3}, {-1.5, -0.4}, {-0.5, 1.1}};
    const std::vector<PointCharge> qb{{-1.0, 0.7}, {1.0, -0.2}};
    double pa = 0.0, pb = 0.0;
    for (const auto& q : qa) pa += q.charge * q.height;
    for (const auto& q : qb) pb += q.charge * q.height;
    const double eps = 2.5;
    const CompositePairTerm generic(
        "rigid_charges", {alea::rigid_charge_channel(a, qa, b, qb, eps, "rigid_charges")},
        SimulationCell(2));
    const double far = 300.0;
    CHECK(std::pow(far, 3) * generic.pair_value(0, far) == Approx(pa * pb / eps).epsilon(1e-4));
    // And the direct charge sum at a short distance.
    const double near = 0.8;
    double direct = 0.0;
    for (const auto& qi : qa)
        for (const auto& qj : qb)
            direct += qi.charge * qj.charge /
                      (eps * std::sqrt(near * near + (qi.height - qj.height) * (qi.height - qj.height)));
    CHECK(generic.pair_value(0, near) == Approx(direct).epsilon(1e-13));
}

TEST_CASE("the quadrilayer pair has no core and a finite value at contact", "[composite_pair]") {
    // e–h–h–e with a gap s = 0.5 between the hole layers: ↓ = (hole at −0.5,
    // electron at −1.5).  v_↑↓(0) = 1/0.5 + 1/2.5 − 2/1.5 = 16/15.
    const ParticleGroup up = group("up", 0, 1), down = group("down", 1, 2);
    const std::vector<PointCharge> quad_down{{1.0, -0.5}, {-1.0, -1.5}};
    const CompositePairTerm term(
        "rigid_charges",
        {alea::rigid_charge_channel(up, kUp, down, quad_down, 1.0, "rigid_charges")},
        SimulationCell(2));
    CHECK(term.pair_value(0, 0.0) == Approx(16.0 / 15.0).epsilon(1e-14));
    CHECK(term.pair_value(0, 0.0) == Approx(1.0667).margin(5e-5));
    CHECK(std::isfinite(term.slope_over_r(0, 0.0)));
    CHECK(term.coulomb_cusp_residue(up, down) == 0.0);
    CHECK(term.power_law_core(up, down).coefficient == 0.0);
}

TEST_CASE("point dipoles in two planes reproduce the requested trilayer values",
          "[composite_pair]") {
    // ↑ at z = +1/2 with p = −1, ↓ at −1/2 with p = +1:
    // v(r) = −(r² − 2)/(r² + 1)^{5/2}, zero at √2, minimum −0.0358 at r = 2.
    const ParticleGroup up = group("up", 0, 1), down = group("down", 1, 2);
    const CompositePairTerm term(
        "point_dipoles",
        {alea::point_dipole_channel(up, -1.0, 0.5, down, 1.0, -0.5, 1.0, "point_dipoles")},
        SimulationCell(2));
    for (const double r : {0.0, 0.3, 1.0, 2.0, 5.0})
        CHECK(term.pair_value(0, r) ==
              Approx(-(r * r - 2.0) / std::pow(r * r + 1.0, 2.5)).epsilon(1e-14));
    CHECK(std::abs(term.pair_value(0, std::sqrt(2.0))) < 1e-15);
    CHECK(term.pair_value(0, 2.0) == Approx(-0.0358).margin(5e-5));
    CHECK(std::abs(term.slope_over_r(0, 2.0)) < 1e-15);  // the minimum
    CHECK(term.coulomb_cusp_residue(up, down) == 0.0);
    CHECK(term.power_law_core(up, down).coefficient == 0.0);
}

TEST_CASE("point dipoles in one plane equal inverse_power with exponent 3, open and periodic",
          "[composite_pair][periodic]") {
    const double p = 1.3, eps = 2.0, C = p * p / eps;
    for (const bool periodic : {false, true}) {
        INFO((periodic ? "periodic" : "open"));
        const SimulationCell cell = periodic ? hexagonal(7.0) : SimulationCell(2);
        const std::size_t np = 6, nw = 3;
        const ParticleGroup g = group("dip", 0, np);
        const CompositePairTerm term(
            "point_dipoles", {alea::point_dipole_channel(g, p, 0.0, g, p, 0.0, eps, "point_dipoles")},
            cell);
        const InversePowerTerm reference(g, g, C, 3.0, cell);
        CHECK(term.tail_energy() == Approx(reference.tail_energy()).epsilon(1e-12));
        WalkerSet ws(nw, np, 2, cell);
        for (std::size_t w = 0; w < nw; ++w) place(ws, spread(np, 7.0, 0.6, 3 + unsigned(w)), w);
        for (std::size_t w = 0; w < nw; ++w)
            CHECK(energy(term, ws, w) == Approx(energy(reference, ws, w)).epsilon(1e-13));
        CHECK(term.power_law_core(g, g).coefficient == Approx(C));
        CHECK(term.power_law_core(g, g).exponent == 3.0);
        CHECK(term.coulomb_cusp_residue(g, g) == 0.0);
    }
}

TEST_CASE("rigid charges report the same-height 1/r pole to the Jastrow", "[composite_pair]") {
    const CompositePairTerm term = trilayer(2, 2, SimulationCell(2));
    const ParticleGroup up = group("up", 0, 2), down = group("down", 2, 4);
    // ↑↑: electrons share +1, holes share 0: 2/r.  ↑↓: the two holes: 1/r.
    CHECK(term.coulomb_cusp_residue(up, up) == 2.0);
    CHECK(term.coulomb_cusp_residue(up, down) == 1.0);
    CHECK(term.coulomb_cusp_residue(down, up) == 1.0);
    CHECK(term.power_law_core(up, down).coefficient == 0.0);
    CHECK(term.coulomb_cusp_residue(up, group("other", 4, 5)) == 0.0);
}

TEST_CASE("slope_over_r agrees with finite differences of pair_value", "[composite_pair]") {
    const ParticleGroup up = group("up", 0, 1), down = group("down", 1, 2);
    const std::vector<PointCharge> quad_down{{1.0, -0.5}, {-1.0, -1.5}};
    const std::vector<CompositePairChannel> channels{
        alea::rigid_charge_channel(up, kUp, up, kUp, 1.0, "rigid_charges"),
        alea::rigid_charge_channel(up, kUp, down, quad_down, 1.7, "rigid_charges")};
    const CompositePairTerm rigid("rigid_charges", channels, SimulationCell(2));
    const CompositePairTerm dipole(
        "point_dipoles",
        {alea::point_dipole_channel(up, -0.8, 0.6, down, 1.1, -0.4, 1.3, "point_dipoles")},
        SimulationCell(2));
    for (const double r : {0.07, 0.4, 1.0, 1.9, 4.0, 11.0}) {
        const double h = 1e-5 * r;
        INFO("r = " << r);
        for (std::size_t c = 0; c < 2; ++c) {
            const double fd = (rigid.pair_value(c, r + h) - rigid.pair_value(c, r - h)) / (2 * h);
            CHECK(rigid.slope_over_r(c, r) * r == Approx(fd).epsilon(1e-7).margin(1e-10));
        }
        const double fd = (dipole.pair_value(0, r + h) - dipole.pair_value(0, r - h)) / (2 * h);
        CHECK(dipole.slope_over_r(0, r) * r == Approx(fd).epsilon(1e-7).margin(1e-10));
    }
}

TEST_CASE("the closed-form radial tail matches a direct quadrature of v(r) r dr",
          "[composite_pair][tail]") {
    const CompositePairTerm rigid = trilayer(2, 2, SimulationCell(2));
    const ParticleGroup up = group("up", 0, 1), down = group("down", 1, 2);
    const CompositePairTerm dipole(
        "point_dipoles",
        {alea::point_dipole_channel(up, -1.0, 0.5, down, 1.0, -0.5, 1.0, "point_dipoles")},
        SimulationCell(2));
    for (const double rho : {0.7, 2.0, 5.5}) {
        INFO("rho = " << rho);
        // Channels (↑↑, ↑↓, ↓↓) against the closed forms in extended precision.
        CHECK(rigid.radial_tail(0, rho) ==
              Approx(tail_by_quadrature([](long double r) { return v_up_up_ld(r); }, rho))
                  .epsilon(1e-9));
        CHECK(rigid.radial_tail(1, rho) ==
              Approx(tail_by_quadrature([](long double r) { return v_up_down_ld(r); }, rho))
                  .epsilon(1e-9));
        CHECK(rigid.radial_tail(2, rho) == rigid.radial_tail(0, rho));
        // No cancellation in the dipole form: the term's own v(r) is accurate.
        CHECK(dipole.radial_tail(0, rho) ==
              Approx(tail_by_quadrature([&](double r) { return dipole.pair_value(0, r); }, rho))
                  .epsilon(1e-9));
    }
    // ρ ≫ d: f → p_a p_b / (ε ρ), the tail of C/r³.
    CHECK(rigid.radial_tail(0, 1e4) * 1e4 == Approx(1.0).epsilon(1e-7));
    CHECK(rigid.radial_tail(1, 1e4) * 1e4 == Approx(-1.0).epsilon(1e-7));
}

TEST_CASE("CompositePairTerm counts each intra-group pair once and every cross pair",
          "[composite_pair]") {
    const SimulationCell open(2);
    const std::size_t n_up = 2, n_down = 2;
    WalkerSet ws(1, n_up + n_down, 2, open);
    const Points pts{{0.0, 0.0}, {1.3, 0.2}, {-0.4, 2.1}, {2.5, -1.0}};
    place(ws, pts, 0);
    auto r = [&](std::size_t i, std::size_t j) {
        return std::hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
    };
    const double expected = v_up_up(r(0, 1)) + v_up_up(r(2, 3)) + v_up_down(r(0, 2)) +
                            v_up_down(r(0, 3)) + v_up_down(r(1, 2)) + v_up_down(r(1, 3));
    const CompositePairTerm term = trilayer(n_up, n_down, open);
    CHECK(energy(term, ws) == Approx(expected).epsilon(1e-13));
    CHECK(term.tail_energy() == 0.0);
}

TEST_CASE("in a periodic cell every pair is at its minimum image plus the continuum tail, "
          "and a crowd split equals the full batch",
          "[composite_pair][periodic]") {
    const SimulationCell cell = hexagonal(6.0);
    const std::size_t n_up = 3, n_down = 3, np = n_up + n_down, nw = 4;
    const CompositePairTerm term = trilayer(n_up, n_down, cell);
    REQUIRE(term.tail_energy() != 0.0);
    WalkerSet ws(nw, np, 2, cell);
    for (std::size_t w = 0; w < nw; ++w) place(ws, spread(np, 6.0, 0.5, 11 + unsigned(w)), w);
    std::vector<double> full(nw, 1.0), split(nw, 1.0);
    term.evaluate_potential(ws, full);
    term.evaluate_potential(ws, split, 0, 1);
    term.evaluate_potential(ws, split, 1, nw);
    const std::size_t stride = nw;
    for (std::size_t w = 0; w < nw; ++w) {
        CHECK(split[w] == full[w]);
        double expected = term.tail_energy();
        for (std::size_t i = 0; i < np; ++i)
            for (std::size_t j = i + 1; j < np; ++j) {
                double delta[2];
                for (std::size_t d = 0; d < 2; ++d)
                    delta[d] = ws.positions()[i * 2 * stride + d * stride + w] -
                               ws.positions()[j * 2 * stride + d * stride + w];
                const double rr = std::sqrt(cell.min_image_dist2(delta));
                const bool up_i = i < n_up, up_j = j < n_up;
                expected += up_i == up_j ? v_up_up(rr) : v_up_down(rr);
            }
        INFO("configuration " << w);
        CHECK(full[w] - 1.0 == Approx(expected).epsilon(1e-12));
    }
}

TEST_CASE("the tail of a uniform continuum is the exterior integral of the closed forms",
          "[composite_pair][tail][periodic]") {
    // T_ab = ∮ dθ f(ρ(θ)), checked against an independent polar midpoint rule
    // over the exterior of the hexagonal Wigner–Seitz cell: ρ(θ) from its six
    // faces, f by quadrature of the closed form v_ab.
    const double L = 5.0;
    const SimulationCell cell = hexagonal(L);
    const std::size_t n_up = 4, n_down = 3;
    const CompositePairTerm term = trilayer(n_up, n_down, cell);
    const double inradius = 0.5 * L;  // the faces are at L/2 from the centre
    // 600 midpoints (a multiple of 12): the corners, at 30° + 60° k, fall on
    // cell edges, so the rule is O(Δθ²) on each smooth arc, ≈ 1e−6 relative.
    auto exterior = [&](auto v) {
        const int n_theta = 600;
        double sum = 0.0;
        for (int k = 0; k < n_theta; ++k) {
            const double theta = (k + 0.5) * 2.0 * std::numbers::pi / n_theta;
            double rho = std::numeric_limits<double>::infinity();
            for (int face = 0; face < 6; ++face) {  // normals along ±a₁, ±a₂, ±(a₂ − a₁): 60° k
                const double c = std::cos(theta - face * std::numbers::pi / 3.0);
                if (c > 0.0) rho = std::min(rho, inradius / c);
            }
            sum += tail_by_quadrature(v, rho, 20000);
        }
        return sum * 2.0 * std::numbers::pi / n_theta;
    };
    const double area = cell.volume();
    const double expected = 0.5 * n_up * n_up / area * exterior(v_up_up) +
                            double(n_up * n_down) / area * exterior(v_up_down) +
                            0.5 * n_down * n_down / area * exterior(v_up_up);
    CHECK(term.tail_energy() == Approx(expected).epsilon(2e-5));
}

TEST_CASE("perfect crystals approach their exact lattice energies", "[composite_pair][periodic]") {
    // E per cell of the static crystal from brute-force lattice sums out to
    // r_max, plus the C₃/r³ continuum beyond it (n 2π C₃ / r_max): independent
    // of the term.  One species (triangular, ↑ only) and two (honeycomb, ↑ on
    // A and ↓ on B, unit spacing of the triangular sublattices).
    const double r_max = 300.0, n_site = 2.0 / std::sqrt(3.0);
    const int m_max = static_cast<int>(1.2 * r_max) + 2;
    const std::array<double, 2> shift{0.5, 0.5 / std::sqrt(3.0)};  // A → B in the honeycomb
    double s_same = 0.0, s_cross = 0.0;
    for (int i = -m_max; i <= m_max; ++i)
        for (int j = -m_max; j <= m_max; ++j) {
            const double x = i + 0.5 * j, y = 0.5 * std::sqrt(3.0) * j;
            const double r = std::hypot(x, y);
            if (r > 0.0 && r < r_max) s_same += v_up_up(r);
            const double rc = std::hypot(x + shift[0], y + shift[1]);
            if (rc < r_max) s_cross += v_up_down(rc);
        }
    s_same += n_site * 2.0 * std::numbers::pi * 1.0 / r_max;    // p_↑² = 1
    s_cross += n_site * 2.0 * std::numbers::pi * -1.0 / r_max;  // p_↑ p_↓ = −1
    const double exact_one = 0.5 * s_same;                   // per ↑
    const double exact_two = 0.5 * s_same * 2.0 + s_cross;   // per (↑, ↓) cell

    double previous_one = std::numeric_limits<double>::infinity();
    double previous_two = std::numeric_limits<double>::infinity();
    for (const int m : {4, 8, 16}) {
        const SimulationCell cell = hexagonal(m);
        const std::size_t N = static_cast<std::size_t>(m * m);
        Points sites, both;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) sites.push_back({i + 0.5 * j, 0.5 * std::sqrt(3.0) * j});
        both = sites;
        for (const auto& s : sites) both.push_back({s[0] + shift[0], s[1] + shift[1]});

        WalkerSet one(1, N, 2, cell);
        place(one, sites, 0);
        const ParticleGroup up = group("up", 0, N);
        const CompositePairTerm term_one(
            "rigid_charges", {alea::rigid_charge_channel(up, kUp, up, kUp, 1.0, "rigid_charges")},
            cell);
        const double rel_one = (energy(term_one, one) / double(N) - exact_one) / exact_one;

        WalkerSet two(1, 2 * N, 2, cell);
        place(two, both, 0);
        const CompositePairTerm term_two = trilayer(N, N, cell);
        const double rel_two = (energy(term_two, two) / double(N) - exact_two) / exact_two;

        INFO("N = " << N << ": relative errors " << rel_one << " (one species), " << rel_two
                    << " (two species)");
        CHECK(std::abs(rel_one) < previous_one);
        CHECK(std::abs(rel_two) < previous_two);
        previous_one = std::abs(rel_one);
        previous_two = std::abs(rel_two);
        if (m == 16) {
            CHECK(std::abs(rel_one) < 3e-4);
            CHECK(std::abs(rel_two) < 3e-4);
        }
    }
}

TEST_CASE("configuration_gradient agrees with central differences of evaluate_potential",
          "[composite_pair][gradient]") {
    for (const bool periodic : {false, true}) {
        INFO((periodic ? "periodic" : "open"));
        const double L = 5.0;
        const SimulationCell cell = periodic ? cell_2d(L, 0.0, 0.0, L + 0.7) : SimulationCell(2);
        const std::size_t n_up = 3, n_down = 3, np = n_up + n_down;
        WalkerSet ws(1, np, 2, cell);
        const Points pts = spread(np, L, 0.6, 5);
        place(ws, pts, 0);
        const CompositePairTerm term = trilayer(n_up, n_down, cell);
        std::vector<double> grad(np * 2, 0.0);
        term.configuration_gradient(ws, 0, CompositePairTerm::npos, np, CompositePairTerm::npos,
                                    grad);
        for (std::size_t i = 0; i < np; ++i)
            for (std::size_t d = 0; d < 2; ++d) {
                const double h = 1e-5;
                Points plus = pts, minus = pts;
                plus[i][d] += h;
                minus[i][d] -= h;
                place(ws, plus, 0);
                const double e_plus = energy(term, ws);
                place(ws, minus, 0);
                const double e_minus = energy(term, ws);
                INFO("particle " << i << ", axis " << d);
                CHECK(grad[i * 2 + d] ==
                      Approx((e_plus - e_minus) / (2.0 * h)).epsilon(1e-6).margin(1e-7));
            }
    }
}

TEST_CASE("bead_gradient is the change of the forces when a bead joins the configuration",
          "[composite_pair][gradient]") {
    const SimulationCell cell = hexagonal(5.5);
    const std::size_t n_up = 3, n_down = 3, np = n_up + n_down;
    WalkerSet ws(1, np, 2, cell);
    const Points pts = spread(np, 5.5, 0.6, 21);
    place(ws, pts, 0);
    const CompositePairTerm term = trilayer(n_up, n_down, cell);
    const auto none = CompositePairTerm::npos;
    for (const std::size_t p : {std::size_t{1}, std::size_t{4}}) {  // an ↑ and a ↓
        INFO("bead " << p);
        std::vector<double> with(np * 2, 0.0), without(np * 2, 0.0), rows(np * 2, 0.0);
        term.configuration_gradient(ws, 0, none, np, none, with);
        term.configuration_gradient(ws, 0, p, np, none, without);
        double self[2] = {0, 0};
        term.bead_gradient(ws, 0, p, std::span<const double>(pts[p].data(), 2), np, none,
                           std::span<double>(self, 2), rows);
        for (std::size_t d = 0; d < 2; ++d) CHECK(self[d] == Approx(with[p * 2 + d]));
        for (std::size_t j = 0; j < np; ++j) {
            if (j == p) continue;
            for (std::size_t d = 0; d < 2; ++d)
                CHECK(rows[j * 2 + d] == Approx(with[j * 2 + d] - without[j * 2 + d]).margin(1e-12));
        }
    }
}

TEST_CASE("evaluate_potential_gradient equals configuration_gradient at every configuration, "
          "and a crowd split equals the full batch",
          "[composite_pair][gradient]") {
    for (const bool periodic : {false, true}) {
        INFO((periodic ? "periodic" : "open"));
        const SimulationCell cell = periodic ? hexagonal(5.5) : SimulationCell(2);
        const std::size_t n_up = 3, n_down = 4, np = n_up + n_down, nw = 3;
        WalkerSet ws(nw, np, 2, cell);
        for (std::size_t w = 0; w < nw; ++w) place(ws, spread(np, 5.5, 0.6, 31 + 7 * unsigned(w)), w);
        const CompositePairTerm term = trilayer(n_up, n_down, cell);
        REQUIRE(term.supports_potential_gradient());
        auto workspace = term.make_potential_gradient_workspace(ws);
        std::vector<double> full(np * 2 * nw, 0.0), split(np * 2 * nw, 0.0);
        term.evaluate_potential_gradient(ws, full, *workspace);
        term.evaluate_potential_gradient(ws, split, *workspace, 0, 1);
        term.evaluate_potential_gradient(ws, split, *workspace, 1, nw);
        CHECK(split == full);
        double largest = 0.0;
        for (std::size_t w = 0; w < nw; ++w) {
            std::vector<double> reference(np * 2, 0.0);
            term.configuration_gradient(ws, w, CompositePairTerm::npos, np, CompositePairTerm::npos,
                                        reference);
            for (std::size_t i = 0; i < np; ++i)
                for (std::size_t d = 0; d < 2; ++d) {
                    INFO("configuration " << w << ", particle " << i << ", axis " << d);
                    CHECK(full[(i * 2 + d) * nw + w] ==
                          Approx(reference[i * 2 + d]).epsilon(1e-14).margin(1e-14));
                    largest = std::max(largest, std::abs(reference[i * 2 + d]));
                }
        }
        CHECK(largest > 0.1);
    }
}

TEST_CASE("the batched gradient of a smooth pair at contact is zero, and the periodic virial "
          "is admitted only in a periodic 2-D cell that holds the groups",
          "[composite_pair][gradient][periodic-virial]") {
    // Quadrilayer ↑↓ (no core): rows 0 and 1 coincide, row 2 is an ↑ partner.
    const SimulationCell cell = hexagonal(6.0);
    const ParticleGroup up = group("up", 0, 1), down = group("down", 1, 2), more = group("up2", 2, 3);
    const std::vector<PointCharge> quad_down{{1.0, -0.5}, {-1.0, -1.5}};
    const CompositePairTerm term(
        "rigid_charges",
        {alea::rigid_charge_channel(up, kUp, down, quad_down, 1.0, "rigid_charges"),
         alea::rigid_charge_channel(more, kUp, down, quad_down, 1.0, "rigid_charges")},
        cell);
    const std::size_t np = 3;
    WalkerSet ws(1, np, 2, cell);
    place(ws, Points{{1.0, 2.0}, {1.0, 2.0}, {3.1, 2.4}}, 0);
    auto workspace = term.make_potential_gradient_workspace(ws);
    std::vector<double> gradient(np * 2, 0.0), reference(np * 2, 0.0);
    term.evaluate_potential_gradient(ws, gradient, *workspace);
    term.configuration_gradient(ws, 0, CompositePairTerm::npos, np, CompositePairTerm::npos,
                                reference);
    for (std::size_t k = 0; k < np * 2; ++k) {
        CHECK(std::isfinite(gradient[k]));
        CHECK(gradient[k] == Approx(reference[k]).margin(1e-15));
    }
    CHECK(gradient[0] == 0.0);  // row 0 meets only row 1, at contact
    CHECK(std::abs(gradient[4]) > 0.0);

    CHECK(term.supports_periodic_virial(cell, np));
    CHECK_FALSE(term.supports_periodic_virial(SimulationCell(2), np));
    CHECK_FALSE(term.supports_periodic_virial(cell, np - 1));
    CHECK_FALSE(term.supports_open_centroid_virial());
    WalkerSet too_few(1, np - 1, 2, cell);
    CHECK_THROWS_AS(term.make_potential_gradient_workspace(too_few), std::invalid_argument);
}

TEST_CASE("bead_energy is V(R + r) - V(R), the continuum tail included, for a bead of either group",
          "[composite_pair][gc]") {
    const double L = 6.0;
    const SimulationCell cell = hexagonal(L);
    const std::size_t n_up = 3, n_down = 3, np = n_up + n_down;
    const Points pts = spread(np, L, 0.6, 41);
    const auto none = CompositePairTerm::npos;

    // A ↓ bead (the last row) joins: compare with the configuration without it.
    WalkerSet all(1, np, 2, cell), fewer(1, np - 1, 2, cell);
    place(all, pts, 0);
    place(fewer, Points(pts.begin(), pts.end() - 1), 0);
    const CompositePairTerm term_all = trilayer(n_up, n_down, cell);
    const CompositePairTerm term_fewer = trilayer(n_up, n_down - 1, cell);
    const double e_down = term_all.bead_energy(all, 0, np - 1,
                                               std::span<const double>(pts.back().data(), 2), np,
                                               none);
    CHECK(e_down == Approx(energy(term_all, all) - energy(term_fewer, fewer)).epsilon(1e-12));

    // An ↑ bead: the ↑ group is first, so reorder the rows as (↓, ↑) groups.
    Points reordered(pts.begin() + n_up, pts.end());
    reordered.insert(reordered.end(), pts.begin(), pts.begin() + n_up);
    auto down_first = [&](std::size_t n_up_rows) {
        const ParticleGroup down = group("down", 0, n_down), up = group("up", n_down, n_down + n_up_rows);
        std::vector<CompositePairChannel> channels;
        channels.push_back(alea::rigid_charge_channel(up, kUp, up, kUp, 1.0, "rigid_charges"));
        channels.push_back(alea::rigid_charge_channel(up, kUp, down, kDown, 1.0, "rigid_charges"));
        channels.push_back(alea::rigid_charge_channel(down, kDown, down, kDown, 1.0, "rigid_charges"));
        return CompositePairTerm("rigid_charges", std::move(channels), cell);
    };
    WalkerSet all_r(1, np, 2, cell), fewer_r(1, np - 1, 2, cell);
    place(all_r, reordered, 0);
    place(fewer_r, Points(reordered.begin(), reordered.end() - 1), 0);
    const CompositePairTerm r_all = down_first(n_up), r_fewer = down_first(n_up - 1);
    const double e_up = r_all.bead_energy(all_r, 0, np - 1,
                                          std::span<const double>(reordered.back().data(), 2), np,
                                          none);
    CHECK(e_up == Approx(energy(r_all, all_r) - energy(r_fewer, fewer_r)).epsilon(1e-12));
}

TEST_CASE("delta_potential_particle is the energy change of a one-bead move of either group",
          "[composite_pair]") {
    const double L = 6.0;
    const SimulationCell cell = hexagonal(L);
    const std::size_t n_up = 3, n_down = 3, np = n_up + n_down;
    const CompositePairTerm term = trilayer(n_up, n_down, cell);
    const Points pts = spread(np, L, 0.6, 51);
    for (const std::size_t p : {std::size_t{0}, std::size_t{5}}) {
        INFO("particle " << p);
        WalkerSet ws(2, np, 2, cell);
        place(ws, pts, 0);
        place(ws, pts, 1);
        const double before = energy(term, ws, 1);
        // Across the cell boundary: the proposal is wrapped like a stored position.
        const std::array<double, 2> proposed{pts[p][0] + 5.9, pts[p][1] - 0.4};
        std::vector<double> scratch(2, 0.0);
        const double delta = term.delta_potential_particle(
            ws, p, 1, std::span<const double>(proposed.data(), 2), scratch);
        Points moved = pts;
        moved[p] = proposed;
        place(ws, moved, 1);
        CHECK(delta == Approx(energy(term, ws, 1) - before).epsilon(1e-11));
    }
}

TEST_CASE("CompositePairTerm refuses inputs with no physical meaning", "[composite_pair]") {
    using Catch::Matchers::ContainsSubstring;
    const SimulationCell open(2);
    const ParticleGroup a = group("a", 0, 2), b = group("b", 2, 4);
    const std::string rc = "rigid_charges", pd = "point_dipoles";

    // A non-neutral composite, an empty one, a non-finite input, eps <= 0.
    const std::vector<PointCharge> charged{{-1.0, 1.0}, {0.5, 0.0}};
    CHECK_THROWS_WITH(alea::rigid_charge_channel(a, charged, b, kDown, 1.0, rc),
                      ContainsSubstring("not neutral"));
    CHECK_THROWS_AS(alea::rigid_charge_channel(a, {}, b, kDown, 1.0, rc), std::invalid_argument);
    const std::vector<PointCharge> nan_height{{-1.0, std::nan("")}, {1.0, 0.0}};
    CHECK_THROWS_AS(alea::rigid_charge_channel(a, nan_height, b, kDown, 1.0, rc),
                    std::invalid_argument);
    CHECK_THROWS_AS(alea::rigid_charge_channel(a, kUp, b, kDown, 0.0, rc), std::invalid_argument);
    CHECK_THROWS_AS(alea::rigid_charge_channel(a, kUp, b, kDown, -2.0, rc), std::invalid_argument);

    // A divergent attractive core: opposite charges of a and b share heights.
    const std::vector<PointCharge> flipped{{1.0, 1.0}, {-1.0, 0.0}};
    CHECK_THROWS_WITH(alea::rigid_charge_channel(a, kUp, b, flipped, 1.0, rc),
                      ContainsSubstring("attractive 1/r core"));
    // A height that differs from another only by rounding is the same height:
    // the attractive core is caught, not turned into a deep finite well.
    const std::vector<PointCharge> almost{{1.0, 1.0 + 1e-15}, {-1.0, 0.0}};
    CHECK_THROWS_WITH(alea::rigid_charge_channel(a, kUp, b, almost, 1.0, rc),
                      ContainsSubstring("attractive 1/r core"));
    // A same-height pair of opposite sign (−1/r at height 1) inside a repulsive
    // net core (+3/r − 1/r = +2/r) cannot collapse: accepted.
    const std::vector<PointCharge> qa{{1.0, 0.0}, {-1.0, 1.0}};
    const std::vector<PointCharge> qb{{3.0, 0.0}, {1.0, 1.0}, {-4.0, 2.0}};
    const CompositePairChannel mixed = alea::rigid_charge_channel(a, qa, b, qb, 1.0, rc);
    CHECK(CompositePairTerm(rc, {mixed}, open).coulomb_cusp_residue(a, b) == 2.0);

    // Antiparallel point dipoles in one plane; a non-finite dipole; eps <= 0.
    CHECK_THROWS_WITH(alea::point_dipole_channel(a, 1.0, 0.0, b, -1.0, 0.0, 1.0, pd),
                      ContainsSubstring("antiparallel"));
    CHECK_NOTHROW(alea::point_dipole_channel(a, 1.0, 0.5, b, -1.0, -0.5, 1.0, pd));
    CHECK_THROWS_AS(alea::point_dipole_channel(a, std::nan(""), 0.0, b, 1.0, 0.0, 1.0, pd),
                    std::invalid_argument);
    CHECK_THROWS_AS(alea::point_dipole_channel(a, 1.0, 0.0, b, 1.0, 0.0, 0.0, pd),
                    std::invalid_argument);

    // The term: a 3-D cell, a repeated pair, an attractive core given directly,
    // and a 1/r tail (Σ a1 ≠ 0) in a periodic cell, accepted when open.
    const CompositePairChannel good = alea::rigid_charge_channel(a, kUp, b, kDown, 1.0, rc);
    CHECK_THROWS_AS(CompositePairTerm(rc, {good}, SimulationCell(3)), std::invalid_argument);
    CompositePairChannel swapped = good;
    std::swap(swapped.a, swapped.b);
    CHECK_THROWS_WITH(CompositePairTerm(rc, {good, swapped}, open), ContainsSubstring("twice"));
    const CompositePairChannel attractive{a, b, {CompositePairRow{0.0, 0.0, -1.0, 0.0}}};
    CHECK_THROWS_WITH(CompositePairTerm(rc, {attractive}, open), ContainsSubstring("attractive"));
    const CompositePairChannel charged_tail{a, b, {CompositePairRow{0.0, 1.0, 0.0, 0.0}}};
    CHECK_NOTHROW(CompositePairTerm(rc, {charged_tail}, open));
    CHECK_THROWS_WITH(CompositePairTerm(rc, {charged_tail}, hexagonal(5.0)),
                      ContainsSubstring("do not cancel"));
}
