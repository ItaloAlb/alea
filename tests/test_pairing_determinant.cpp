// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "numerics/random.h"
#include "population/simulation_cell.h"
#include "population/walker.h"
#include "population/walker_set.h"
#include "wavefunction/orbital_set.h"
#include "wavefunction/pair_orbital.h"
#include "wavefunction/pairing_determinant.h"
#include "wavefunction/slater_determinant.h"
#include "wavefunction/trial_wavefunction.h"

using namespace alea;

// Checks of the pairing determinant ψ = Π_b det φ(r_row − r_column)
// (López Ríos et al., PRL 120, 177701 (2018), Eq. S2–S4) that do not trust
// its own algebra: an exact reduction to products of Slater determinants,
// finite differences, and long accepted-move sequences against fresh
// evaluations.

namespace {

constexpr double kSide = 6.0;   // square cell; Wigner–Seitz inradius 3
constexpr double kTwoPi = 6.283185307179586;

ParticleGroup group(const char* name, std::size_t first, std::size_t last) {
    ParticleGroup g;
    g.name = name;
    g.charge = 0.0;
    g.first = first;
    g.last = last;
    g.count = last - first;
    return g;
}

SimulationCell square_cell() {
    const std::array<double, 4> v{kSide, 0.0, 0.0, kSide};
    return SimulationCell(2, v);
}

// The 9 closed-shell plane waves of the square cell (|n|² ≤ 2): 1, then cos
// and sin at (1,0), (0,1), (1,1), (1,−1), in units of b = 2π/side; plus extra
// cosines at the given extra vectors.
std::unique_ptr<PlaneWaveOrbitalSet> nine_plane_waves(
    std::vector<std::array<int, 2>> extra = {}) {
    const double b = kTwoPi / kSide;
    std::vector<double> k{0.0, 0.0};
    std::vector<char> is_sin{0};
    for (const std::array<int, 2> n : {std::array<int, 2>{1, 0}, {0, 1}, {1, 1}, {1, -1}})
        for (char s : {char(0), char(1)}) {
            k.push_back(b * n[0]);
            k.push_back(b * n[1]);
            is_sin.push_back(s);
        }
    for (const std::array<int, 2> n : extra) {
        k.push_back(b * n[0]);
        k.push_back(b * n[1]);
        is_sin.push_back(0);
    }
    return std::make_unique<PlaneWaveOrbitalSet>(2, std::move(k), std::move(is_sin));
}

std::vector<Parameter> fixed_params(const std::vector<double>& values) {
    std::vector<Parameter> p;
    for (std::size_t i = 0; i < values.size(); ++i)
        p.push_back({"p" + std::to_string(i), values[i], true, false});
    return p;
}

// Walkers with every particle uniform in the cell, or (grid = true) the
// first 9 of each block of 9 particles near the sites of a 3×3 grid: a
// plane-wave matrix of grid points is a discrete Fourier matrix, so the
// Slater factors start well conditioned (random points make F, and the
// pairing matrix F_e W F_hᵀ squares its condition number, ill conditioned).
struct Walkers {
    std::vector<Walker> walkers;
    WalkerSet set;
    Walkers(std::size_t nw, std::size_t np, const SimulationCell& cell, std::uint64_t seed,
            bool grid = false)
        : set(nw, np, 2, cell) {
        numerics::Random rng(seed);
        walkers.reserve(nw);
        for (std::size_t w = 0; w < nw; ++w) {
            std::vector<double> pos(np * 2);
            for (double& x : pos) x = rng.uniform(0.0, kSide);
            if (grid)
                for (std::size_t q = 0; q + 9 <= np; q += 9)
                    for (std::size_t i = 0; i < 9; ++i) {
                        pos[(q + i) * 2]     = 2.0 * (i % 3) + 0.3 * rng.uniform(-1, 1);
                        pos[(q + i) * 2 + 1] = 2.0 * (i / 3) + 0.3 * rng.uniform(-1, 1);
                    }
            walkers.emplace_back(np, 2);
            walkers.back().set_positions(pos);
        }
        for (auto& w : walkers) set.add_walker(w);
        set.load_all();
    }
};

// A fresh WalkerSet holding the positions of `ws` (all walkers).
WalkerSet copy_positions(const WalkerSet& ws, const SimulationCell& cell) {
    WalkerSet fresh(ws.num_walkers(), ws.n_particles(), ws.dim(), cell);
    std::copy(ws.positions().begin(), ws.positions().end(), fresh.positions().begin());
    fresh.dist_tables().build_all(fresh.positions());
    return fresh;
}

void require_close(std::span<const double> a, std::span<const double> b, double tol) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::isfinite(a[i]));
        REQUIRE(a[i] == Catch::Approx(b[i]).epsilon(tol).margin(tol));
    }
}

// Metropolis acceptance of the proposals in `ws` (log_ratios already
// summed): accept when |ψ'/ψ|² > u, u from the test's own seeded generator.
// Sampling with |ψ|² keeps walkers away from the nodes, the regime in which
// every updated inverse must stay accurate.
void metropolis(WalkerSet& ws, numerics::Random& rng) {
    auto accept = ws.accept_mask();
    for (std::size_t w = 0; w < ws.num_walkers(); ++w)
        accept[w] = 2.0 * ws.log_ratios()[w] > std::log(rng.uniform());
}

// Proposes a move of particle p in every walker, runs ratio on both trials,
// accepts by Metropolis on the first trial's ratios, and applies.
void move_both(TrialWavefunction& a, WalkerSet& wa, TrialWavefunction& b, WalkerSet& wb,
               std::size_t p, std::size_t step, double tol, numerics::Random& rng) {
    const std::size_t nw = wa.num_walkers();
    std::vector<double> proposal(2 * nw);
    for (std::size_t d = 0; d < 2; ++d)
        for (std::size_t w = 0; w < nw; ++w)
            proposal[d * nw + w] = wa.positions()[(p * 2 + d) * nw + w]
                                 + 0.2 * std::sin(0.37 * step + 1.3 * d + 2.1 * w);
    wa.propose_move_batch(p, proposal);
    wb.propose_move_batch(p, proposal);
    a.ratio_batch(wa, p);
    b.ratio_batch(wb, p);
    require_close(wa.log_ratios(), wb.log_ratios(), tol);
    require_close(wa.new_grad(), wb.new_grad(), tol);
    require_close(wa.new_lap(), wb.new_lap(), tol);
    for (std::size_t w = 0; w < nw; ++w)
        REQUIRE(std::cos(wa.phase_diffs()[w]) == Catch::Approx(std::cos(wb.phase_diffs()[w])));
    metropolis(wa, rng);
    auto acc_a = wa.accept_mask();
    auto acc_b = wb.accept_mask();
    for (std::size_t w = 0; w < nw; ++w) acc_b[w] = acc_a[w];
    a.apply_move_batch(wa, p, acc_a);
    b.apply_move_batch(wb, p, acc_b);
    wa.apply_move(p, proposal, wa.new_grad(), wa.new_lap(), acc_a);
    wb.apply_move(p, proposal, wb.new_grad(), wb.new_lap(), acc_b);
}

}  // namespace

TEST_CASE("PairOrbital stars hold every vector of one length and k = 0 first",
          "[pairing][orbital]") {
    const SimulationCell cell = square_cell();
    const PairOrbital orb(cell, 4, -1);   // |n|² = 0, 1, 2, 4
    REQUIRE(orb.n_stars() == 4);
    // Half-space vectors: k = 0, then 2 per star of |n|² = 1, 2, 4.
    REQUIRE(orb.n_k() == 7);
    CHECK(orb.multiplicity(0) == 1.0);
    CHECK(orb.multiplicity(1) == 2.0);
    const double b = kTwoPi / kSide;
    CHECK(orb.star_k(1) == Catch::Approx(b));
    CHECK(orb.star_k(2) == Catch::Approx(b * std::sqrt(2.0)));
    CHECK(orb.star_k(3) == Catch::Approx(2.0 * b));
}

TEST_CASE("PairOrbital polynomial is cuspless and its derivatives match finite differences",
          "[pairing][orbital]") {
    const SimulationCell cell(2);   // open: polynomial only
    PairOrbital orb(cell, 0, 4);
    const std::vector<double> c{0.8, 0.2, -0.05, 0.01};   // c0, c2, c3, c4
    orb.set({}, c, 2.5);
    double g, dg, d2g;
    orb.radial(0.0, g, dg, d2g);
    CHECK(g == Catch::Approx(0.8));
    CHECK(dg == Catch::Approx(0.0).margin(1e-14));   // φ′(0) = 0
    orb.radial(2.6, g, dg, d2g);
    CHECK(g == 0.0);
    const double h = 1e-5;
    for (double r : {0.3, 1.1, 2.2}) {
        double gp, dgp, d2gp, gm, dgm, d2gm;
        orb.radial(r, g, dg, d2g);
        orb.radial(r + h, gp, dgp, d2gp);
        orb.radial(r - h, gm, dgm, d2gm);
        CHECK(dg == Catch::Approx((gp - gm) / (2 * h)).epsilon(1e-7));
        CHECK(d2g == Catch::Approx((dgp - dgm) / (2 * h)).epsilon(1e-7));
        // ∂g/∂θ for c0, c2..c4 and L, against changing θ.
        for (std::size_t j = 0; j <= 4; ++j) {
            double hj, dhj, d2hj;
            orb.radial_param(j, r, hj, dhj, d2hj);
            auto shifted = [&](double eps) {
                PairOrbital o2(cell, 0, 4);
                std::vector<double> c2 = c;
                double L = 2.5;
                if (j < 4) c2[j] += eps; else L += eps;
                o2.set({}, c2, L);
                double a, da, d2a;
                o2.radial(r, a, da, d2a);
                return std::array<double, 3>{a, da, d2a};
            };
            const auto up = shifted(h), dn = shifted(-h);
            CHECK(hj == Catch::Approx((up[0] - dn[0]) / (2 * h)).epsilon(1e-6).margin(1e-9));
            CHECK(dhj == Catch::Approx((up[1] - dn[1]) / (2 * h)).epsilon(1e-6).margin(1e-9));
            CHECK(d2hj == Catch::Approx((up[2] - dn[2]) / (2 * h)).epsilon(1e-6).margin(1e-9));
        }
    }
}

TEST_CASE("A pairing determinant over the occupied plane-wave shells is a product of two "
          "Slater determinants", "[pairing][reduction]") {
    // φ(Δ) = Σ_{|n|²≤2} cos(k·Δ) = Σ_m χ_m(r_e) χ_m(r_h) over the 9 real
    // plane waves (weights 1 at k = 0 and 2 for each cos/sin pair), so
    // D = F_e W F_hᵀ and det D = det F_e · det W · det F_h.  log|ψ| then
    // differs from the Slater pair by a constant, and every ratio, gradient
    // and laplacian is identical, through accepted rows and columns.
    const SimulationCell cell = square_cell();
    const std::size_t n = 9, np = 2 * n, nw = 4;
    auto pairing = [&] {
        TrialWavefunction psi;
        std::vector<PairingDeterminant::Block> blocks;
        blocks.push_back({group("e", 0, n), group("h", n, np), nullptr});
        psi.add_component(std::make_unique<PairingDeterminant>(
            PairOrbital(cell, 3, -1), std::move(blocks), fixed_params({1.0, 1.0, 1.0})));
        return psi;
    };
    auto slater = [&] {
        TrialWavefunction psi;
        std::vector<SlaterDeterminant::Block> blocks;
        blocks.push_back({0, n, nine_plane_waves()});
        blocks.push_back({n, np, nine_plane_waves()});
        psi.add_component(std::make_unique<SlaterDeterminant>(std::move(blocks)));
        return psi;
    };
    Walkers a(nw, np, cell, 31, true), b(nw, np, cell, 31, true);
    TrialWavefunction pa = pairing(), pb = slater();
    pa.evaluate_batch(a.set);
    pb.evaluate_batch(b.set);
    const double offset = a.set.log_psi()[0] - b.set.log_psi()[0];
    for (std::size_t w = 0; w < nw; ++w)
        REQUIRE(a.set.log_psi()[w] - b.set.log_psi()[w] == Catch::Approx(offset).margin(1e-9));
    require_close(a.set.gradients(), b.set.gradients(), 1e-9);
    require_close(a.set.laplacians(), b.set.laplacians(), 1e-9);

    // After moves both sides carry their own Sherman-Morrison roundoff, so
    // the updated fields agree to 1e-8; fresh evaluations of the final
    // configuration differ only by the constant det W.
    numerics::Random rng(101);
    for (std::size_t step = 0; step < 200; ++step)
        move_both(pa, a.set, pb, b.set, step % np, step, 1e-8, rng);
    for (std::size_t w = 0; w < nw; ++w)
        REQUIRE(a.set.log_psi()[w] - b.set.log_psi()[w] == Catch::Approx(offset).margin(1e-8));
    require_close(a.set.gradients(), b.set.gradients(), 1e-8);
    require_close(a.set.laplacians(), b.set.laplacians(), 1e-8);
    WalkerSet fa = copy_positions(a.set, cell), fb = copy_positions(b.set, cell);
    TrialWavefunction qa = pairing(), qb = slater();
    qa.evaluate_batch(fa);
    qb.evaluate_batch(fb);
    for (std::size_t w = 0; w < nw; ++w)
        REQUIRE(fa.log_psi()[w] - fb.log_psi()[w] == Catch::Approx(offset).margin(1e-9));
}

TEST_CASE("An unpaired plane wave completes an N+1/2 block as a Slater determinant with "
          "one more orbital", "[pairing][reduction][unpaired]") {
    // Ten electrons, nine holes: D = [F_e W F_hᵀ | χ(r_e)] = [F_e | χ_e] ·
    // diag(W F_hᵀ, 1), so det D ∝ det[F_e | χ_e] · det F_h.  The same with
    // the extra particle among the holes (extra rows of χ(r_h)).
    const SimulationCell cell = square_cell();
    const std::size_t nw = 3;
    for (const bool extra_electron : {true, false}) {
        CAPTURE(extra_electron);
        const std::size_t ne = extra_electron ? 10 : 9, nh = extra_electron ? 9 : 10;
        const std::size_t np = ne + nh;
        const double b = kTwoPi / kSide;
        auto pairing = [&] {
            TrialWavefunction psi;
            std::vector<PairingDeterminant::Block> blocks;
            blocks.push_back({group("e", 0, ne), group("h", ne, np),
                              std::make_unique<PlaneWaveOrbitalSet>(
                                  2, std::vector<double>{2 * b, 0.0}, std::vector<char>{0})});
            psi.add_component(std::make_unique<PairingDeterminant>(
                PairOrbital(cell, 3, -1), std::move(blocks), fixed_params({1.0, 1.0, 1.0})));
            return psi;
        };
        auto slater = [&] {
            TrialWavefunction psi;
            std::vector<SlaterDeterminant::Block> blocks;
            blocks.push_back({0, ne, extra_electron ? nine_plane_waves({{2, 0}}) : nine_plane_waves()});
            blocks.push_back({ne, np, extra_electron ? nine_plane_waves() : nine_plane_waves({{2, 0}})});
            psi.add_component(std::make_unique<SlaterDeterminant>(std::move(blocks)));
            return psi;
        };
        Walkers a(nw, np, cell, 47, true), c(nw, np, cell, 47, true);
        TrialWavefunction pa = pairing(), pc = slater();
        pa.evaluate_batch(a.set);
        pc.evaluate_batch(c.set);
        const double offset = a.set.log_psi()[0] - c.set.log_psi()[0];
        for (std::size_t w = 0; w < nw; ++w)
            REQUIRE(a.set.log_psi()[w] - c.set.log_psi()[w] == Catch::Approx(offset).margin(1e-9));
        require_close(a.set.gradients(), c.set.gradients(), 1e-9);
        numerics::Random rng(202);
        for (std::size_t step = 0; step < 120; ++step)
            move_both(pa, a.set, pc, c.set, (5 * step) % np, step, 1e-8, rng);
        require_close(a.set.gradients(), c.set.gradients(), 1e-8);
        require_close(a.set.laplacians(), c.set.laplacians(), 1e-8);
    }
}

namespace {

// Two blocks (e↑h↓, e↓h↑) of 3 pairs each, cosine shells plus a polynomial,
// in the square cell; c0 fixed, every other coefficient and L free.
const std::vector<double> kParams{0.3, 0.2, 0.1, 1.0, 0.2, -0.05, 0.01, 2.8};
// p0 p1 p2 | c0 c2 c3 c4 | L

TrialWavefunction two_block_psi(const SimulationCell& cell, const std::vector<double>& v) {
    std::vector<Parameter> params;
    const char* names[] = {"p0", "p1", "p2", "c0", "c2", "c3", "c4", "L"};
    for (std::size_t i = 0; i < v.size(); ++i)
        params.push_back({names[i], v[i], /*fixed=*/i == 3, false});
    std::vector<PairingDeterminant::Block> blocks;
    blocks.push_back({group("e_up", 0, 3), group("h_dn", 9, 12), nullptr});
    blocks.push_back({group("e_dn", 3, 6), group("h_up", 6, 9), nullptr});
    TrialWavefunction psi;
    psi.add_component(std::make_unique<PairingDeterminant>(PairOrbital(cell, 3, 4),
                                                           std::move(blocks), std::move(params)));
    return psi;
}

}  // namespace

TEST_CASE("Pairing determinant gradients and laplacians match finite differences of log psi",
          "[pairing][derivatives]") {
    const SimulationCell cell = square_cell();
    const std::size_t np = 12, nw = 3;
    Walkers base(nw, np, cell, 5);
    TrialWavefunction psi = two_block_psi(cell, kParams);
    psi.evaluate_batch(base.set);
    // Central differences extrapolated from h and h/2 (Richardson), so the
    // O(h^2) truncation error near a node does not mask a wrong derivative.
    const double h = 2e-4;
    for (std::size_t p = 0; p < np; ++p)
        for (std::size_t d = 0; d < 2; ++d) {
            auto log_at = [&](double eps) {
                WalkerSet s = copy_positions(base.set, cell);
                for (std::size_t w = 0; w < nw; ++w) s.positions()[(p * 2 + d) * nw + w] += eps;
                s.dist_tables().build_all(s.positions());
                TrialWavefunction q = two_block_psi(cell, kParams);
                q.evaluate_batch(s);
                return std::vector<double>(s.log_psi().begin(), s.log_psi().end());
            };
            const auto up = log_at(h), dn = log_at(-h), up2 = log_at(h / 2), dn2 = log_at(-h / 2);
            for (std::size_t w = 0; w < nw; ++w) {
                const double l0 = base.set.log_psi()[w];
                const std::size_t idx = (p * 2 + d) * nw + w;
                const double g1 = (up[w] - dn[w]) / (2 * h), g2 = (up2[w] - dn2[w]) / h;
                const double l1 = (up[w] - 2 * l0 + dn[w]) / (h * h);
                const double l2 = (up2[w] - 2 * l0 + dn2[w]) / (h * h / 4);
                CHECK(base.set.gradients()[idx] ==
                      Catch::Approx((4 * g2 - g1) / 3).epsilon(1e-7).margin(1e-7));
                CHECK(base.set.laplacians()[idx] ==
                      Catch::Approx((4 * l2 - l1) / 3).epsilon(1e-4).margin(1e-4));
            }
        }
}

TEST_CASE("Pairing determinant parameter derivatives match finite differences",
          "[pairing][derivatives]") {
    const SimulationCell cell = square_cell();
    const std::size_t np = 12, nw = 3;
    Walkers base(nw, np, cell, 9);
    TrialWavefunction psi = two_block_psi(cell, kParams);
    psi.evaluate_batch(base.set);
    const WavefunctionComponent& comp = *psi.components()[0];
    const std::size_t n_opt = comp.num_optimizable_params();
    REQUIRE(n_opt == 7);
    std::vector<double> derivs(n_opt * nw);
    comp.compute_parameter_derivatives(base.set, derivs);
    const std::size_t block = np * 2 * nw;
    std::vector<double> dg(n_opt * block), dl(n_opt * block);
    REQUIRE(comp.compute_parameter_gradient_derivatives(base.set, dg, dl));

    const double h = 1e-6;
    std::size_t k = 0;
    for (std::size_t i = 0; i < kParams.size(); ++i) {
        if (i == 3) continue;   // c0 fixed
        auto eval = [&](double eps) {
            std::vector<double> v = kParams;
            v[i] += eps;
            WalkerSet s = copy_positions(base.set, cell);
            TrialWavefunction q = two_block_psi(cell, v);
            q.evaluate_batch(s);
            return std::array<std::vector<double>, 3>{
                std::vector<double>(s.log_psi().begin(), s.log_psi().end()),
                std::vector<double>(q.components()[0]->grad_c().begin(),
                                    q.components()[0]->grad_c().end()),
                std::vector<double>(q.components()[0]->lap_c().begin(),
                                    q.components()[0]->lap_c().end())};
        };
        const auto up = eval(h), dn = eval(-h);
        for (std::size_t w = 0; w < nw; ++w)
            CHECK(derivs[k * nw + w] ==
                  Catch::Approx((up[0][w] - dn[0][w]) / (2 * h)).epsilon(1e-5).margin(1e-7));
        for (std::size_t j = 0; j < block; ++j) {
            CHECK(dg[k * block + j] ==
                  Catch::Approx((up[1][j] - dn[1][j]) / (2 * h)).epsilon(1e-5).margin(1e-6));
            CHECK(dl[k * block + j] ==
                  Catch::Approx((up[2][j] - dn[2][j]) / (2 * h)).epsilon(1e-4).margin(1e-5));
        }
        ++k;
    }
}

TEST_CASE("Pairing determinant accepted moves, clones and permutations agree with fresh "
          "evaluations", "[pairing][sequence]") {
    // Rows and columns of both blocks move in turn under Metropolis
    // acceptance, over disjoint walker crowds, through LU rebuilds, a clone
    // and a population permutation with duplicates.
    const SimulationCell cell = square_cell();
    const std::size_t np = 12;
    Walkers cur(5, np, cell, 13);
    TrialWavefunction psi = two_block_psi(cell, kParams);
    psi.evaluate_batch(cur.set);
    WalkerSet& ws = cur.set;
    numerics::Random rng(303);
    for (std::size_t step = 0; step < 600; ++step) {
        if (step == 250) {
            const std::vector<std::size_t> src{4, 0, 0, 2, 1, 3};
            ws.apply_permutation(src);
            psi.permute_caches(src);
            psi = psi.clone();
        }
        const std::size_t nw = ws.num_walkers(), p = (7 * step) % np;
        std::vector<double> proposal(2 * nw);
        for (std::size_t d = 0; d < 2; ++d)
            for (std::size_t w = 0; w < nw; ++w)
                proposal[d * nw + w] = ws.positions()[(p * 2 + d) * nw + w]
                                     + 0.5 * std::sin(0.71 * step + d + 3 * w);
        ws.propose_move_batch(p, proposal);
        psi.ratio_batch(ws, p, 0, nw / 2);
        psi.ratio_batch(ws, p, nw / 2, nw);
        metropolis(ws, rng);
        auto accept = ws.accept_mask();
        psi.apply_move_batch(ws, p, accept, 0, nw / 2);
        psi.apply_move_batch(ws, p, accept, nw / 2, nw);
        ws.apply_move(p, proposal, ws.new_grad(), ws.new_lap(), accept);
        if (step % 50 == 49) {
            CAPTURE(step);
            WalkerSet fresh = copy_positions(ws, cell);
            TrialWavefunction ref = two_block_psi(cell, kParams);
            ref.evaluate_batch(fresh);
            require_close(ws.log_psi(), fresh.log_psi(), 1e-9);
            require_close(ws.gradients(), fresh.gradients(), 1e-8);
            require_close(ws.laplacians(), fresh.laplacians(), 1e-7);
            const auto& mine = dynamic_cast<const PairingDeterminant&>(*psi.components()[0]);
            const auto& theirs = dynamic_cast<const PairingDeterminant&>(*ref.components()[0]);
            for (std::size_t b = 0; b < 2; ++b)
                for (std::size_t w = 0; w < ws.num_walkers(); ++w)
                    require_close(mine.inverse(b, w), theirs.inverse(b, w), 1e-7);
        }
    }
}

TEST_CASE("The pairing determinant vanishes when two row (or two column) particles meet",
          "[pairing][antisymmetry]") {
    // Two equal rows (or columns): the ratio of moving particle 0 onto
    // particle 1 is zero, the P-wave node of a same-spin pair.
    const SimulationCell cell = square_cell();
    const std::size_t np = 12, nw = 2;
    for (const std::size_t mover : {std::size_t{0}, std::size_t{9}}) {
        Walkers cur(nw, np, cell, 21);
        TrialWavefunction psi = two_block_psi(cell, kParams);
        psi.evaluate_batch(cur.set);
        const std::size_t target = mover + 1;   // same group
        std::vector<double> proposal(2 * nw);
        for (std::size_t d = 0; d < 2; ++d)
            for (std::size_t w = 0; w < nw; ++w)
                proposal[d * nw + w] = cur.set.positions()[(target * 2 + d) * nw + w];
        cur.set.propose_move_batch(mover, proposal);
        psi.ratio_batch(cur.set, mover);
        for (std::size_t w = 0; w < nw; ++w) CHECK(cur.set.log_ratios()[w] < -20.0);
    }
}

TEST_CASE("Pairing determinant construction refuses inconsistent blocks",
          "[pairing][refusal]") {
    const SimulationCell cell = square_cell();
    auto make = [&](std::vector<PairingDeterminant::Block> blocks, std::size_t n_params) {
        return PairingDeterminant(PairOrbital(cell, 3, -1), std::move(blocks),
                                  fixed_params(std::vector<double>(n_params, 1.0)));
    };
    std::vector<PairingDeterminant::Block> unbalanced;
    unbalanced.push_back({group("e", 0, 4), group("h", 4, 7), nullptr});
    CHECK_THROWS_AS(make(std::move(unbalanced), 3), std::invalid_argument);
    std::vector<PairingDeterminant::Block> twice;
    twice.push_back({group("e", 0, 3), group("h", 3, 6), nullptr});
    twice.push_back({group("e", 0, 3), group("x", 6, 9), nullptr});
    CHECK_THROWS_AS(make(std::move(twice), 3), std::invalid_argument);
    std::vector<PairingDeterminant::Block> ok;
    ok.push_back({group("e", 0, 3), group("h", 3, 6), nullptr});
    CHECK_THROWS_AS(make(std::move(ok), 2), std::invalid_argument);   // 3 shells, 2 params
    CHECK_THROWS_AS(PairOrbital(SimulationCell(2), 2, -1), std::invalid_argument);  // open + cosines
    CHECK_THROWS_AS(PairOrbital(cell, 0, 0), std::invalid_argument);   // poly_order 0
}

TEST_CASE("an optimizer step holds the pair-orbital cutoff within the inradius",
          "[pairing]") {
    // L is the last parameter [p, c, L]; the step is clamped at the bound,
    // and rebuild() still refuses an L set past it by any other route.
    const SimulationCell cell = square_cell();
    TrialWavefunction psi = two_block_psi(cell, kParams);
    auto& pd = static_cast<PairingDeterminant&>(*psi.components().front());
    pd.bound_cutoff(3.0);
    const Parameter& L = pd.parameters().back();
    CHECK(L.upper_bound == 3.0);
    CHECK(pd.parameters().front().upper_bound == std::numeric_limits<double>::infinity());
    CHECK(alea::stepped_value(L, 1.0) == 3.0);
    pd.parameters().back().value = 3.2;
    CHECK_THROWS_WITH(pd.rebuild(), Catch::Matchers::ContainsSubstring("Wigner"));
}

// ── Localized pair orbital Φ(e, h) = φ(e − h) [ε + Σ_I a_I(e) b_I(h)] ──────
//
// A hexagonal cell of side 6 (Wigner–Seitz inradius 3) holding the 9 sites
// of a commensurate triangular lattice (spacing 2).  The tail bound needs
// α ≥ ln(1e6)/9 ≈ 1.54, so the widths below are 2.0 (rows) and 1.7 (columns).

namespace {

constexpr double kHexSide = 6.0;

SimulationCell hex_cell() {
    const std::array<double, 4> v{kHexSide, 0.0, 0.5 * kHexSide, 0.5 * std::sqrt(3.0) * kHexSide};
    return SimulationCell(2, v);
}

// One block of 9 pairs: electrons 0..8 (rows), holes 9..17 (columns).
struct LocalizedSpec {
    int shells = 2;
    int poly_order = 2;
    // [p_0..p_{S-1}, c_0, c_2..c_M, L]
    std::vector<double> orbital{1.0, 0.3, 1.0, -0.05, 2.8};
    std::vector<bool>   orbital_fixed{false, false, true, false, false};
    double alpha_e = 2.0, alpha_h = 1.7, epsilon = 0.3, epsilon_min = 0.0;
    bool   loc_free = true;
    std::size_t n_sites = 9;
};

std::vector<double> hex_sites(const SimulationCell& cell, std::size_t m) {
    return commensurate_triangular_sites(cell, m);
}

std::unique_ptr<PairingDeterminant> localized_component(const SimulationCell& cell,
                                                        const LocalizedSpec& sp,
                                                        bool localized = true) {
    std::vector<Parameter> params;
    for (std::size_t i = 0; i < sp.orbital.size(); ++i)
        params.push_back({"o" + std::to_string(i), sp.orbital[i], sp.orbital_fixed[i], false});
    std::vector<PairingDeterminant::Block> blocks;
    blocks.push_back({group("e", 0, 9), group("h", 9, 18), nullptr});
    if (!localized)
        return std::make_unique<PairingDeterminant>(
            PairOrbital(cell, static_cast<std::size_t>(sp.shells), sp.poly_order),
            std::move(blocks), std::move(params));
    params.push_back({"alpha_e", sp.alpha_e, !sp.loc_free, true});
    params.push_back({"alpha_h", sp.alpha_h, !sp.loc_free, true});
    Parameter eps{"epsilon", sp.epsilon, !sp.loc_free};
    eps.lower_bound = sp.epsilon_min;
    params.push_back(eps);
    PairingDeterminant::Localization loc;
    loc.sites.push_back(hex_sites(cell, sp.n_sites));
    loc.fold_radius = cell.ws_radius();
    return std::make_unique<PairingDeterminant>(
        PairOrbital(cell, static_cast<std::size_t>(sp.shells), sp.poly_order), std::move(blocks),
        std::move(params), std::move(loc));
}

TrialWavefunction localized_psi(const SimulationCell& cell, const LocalizedSpec& sp,
                                bool localized = true) {
    TrialWavefunction psi;
    psi.add_component(localized_component(cell, sp, localized));
    return psi;
}

// Electrons near the sites in order, holes near a permutation of them
// (σ(i) = 4i mod 9), each within `noise` of its site, so the localized
// matrices start well conditioned whatever ε.
struct HexWalkers {
    std::vector<Walker> walkers;
    WalkerSet set;
    HexWalkers(std::size_t nw, const SimulationCell& cell, std::uint64_t seed,
               double noise = 0.35)
        : set(nw, 18, 2, cell) {
        const std::vector<double> sites = hex_sites(cell, 9);
        numerics::Random rng(seed);
        walkers.reserve(nw);
        for (std::size_t w = 0; w < nw; ++w) {
            std::vector<double> pos(36);
            for (std::size_t i = 0; i < 9; ++i) {
                const std::size_t sh = (4 * i) % 9;
                double e[2], h[2];
                for (std::size_t d = 0; d < 2; ++d) {
                    e[d] = sites[i * 2 + d] + noise * rng.uniform(-1, 1);
                    h[d] = sites[sh * 2 + d] + noise * rng.uniform(-1, 1);
                }
                cell.wrap(e);
                cell.wrap(h);
                for (std::size_t d = 0; d < 2; ++d) {
                    pos[i * 2 + d] = e[d];
                    pos[(9 + i) * 2 + d] = h[d];
                }
            }
            walkers.emplace_back(18, 2);
            walkers.back().set_positions(pos);
        }
        for (auto& w : walkers) set.add_walker(w);
        set.load_all();
    }
};

}  // namespace

TEST_CASE("Localized pairing at epsilon = 0 with a constant phi is the crystal of two Gaussian "
          "Slater determinants (Cauchy-Binet)", "[pairing][localized][reduction]") {
    // Φ(e_i, h_j) = Σ_I a_I(e_i) b_I(h_j) = (A Bᵀ)_ij with N = M = 9, so
    // det Φ = det A det B exactly: log|ψ|, ratios, gradients and laplacians
    // equal those of two GaussianOrbitalSet determinants on the same sites,
    // written independently, through accepted moves of rows and columns.
    const SimulationCell cell = hex_cell();
    REQUIRE(cell.ws_radius() == Catch::Approx(3.0));
    LocalizedSpec sp;
    sp.shells = 1;
    sp.poly_order = -1;
    sp.orbital = {1.0};
    sp.orbital_fixed = {true};
    sp.epsilon = 0.0;
    const std::size_t nw = 4;
    auto slater = [&] {
        const std::vector<double> sites = hex_sites(cell, 9);
        std::vector<SlaterDeterminant::Block> blocks;
        blocks.push_back({0, 9, std::make_unique<GaussianOrbitalSet>(
                                    2, sites, std::vector<double>(9, sp.alpha_e), cell)});
        blocks.push_back({9, 18, std::make_unique<GaussianOrbitalSet>(
                                     2, sites, std::vector<double>(9, sp.alpha_h), cell)});
        TrialWavefunction psi;
        psi.add_component(std::make_unique<SlaterDeterminant>(std::move(blocks)));
        return psi;
    };
    HexWalkers a(nw, cell, 61), b(nw, cell, 61);
    TrialWavefunction pa = localized_psi(cell, sp), pb = slater();
    pa.evaluate_batch(a.set);
    pb.evaluate_batch(b.set);
    require_close(a.set.log_psi(), b.set.log_psi(), 1e-10);
    require_close(a.set.gradients(), b.set.gradients(), 1e-9);
    require_close(a.set.laplacians(), b.set.laplacians(), 1e-9);
    numerics::Random rng(611);
    for (std::size_t step = 0; step < 300; ++step)
        move_both(pa, a.set, pb, b.set, (5 * step) % 18, step, 1e-8, rng);
    require_close(a.set.log_psi(), b.set.log_psi(), 1e-8);
    require_close(a.set.gradients(), b.set.gradients(), 1e-8);
    require_close(a.set.laplacians(), b.set.laplacians(), 1e-7);
}

TEST_CASE("Localized pairing approaches the plain pairing determinant as epsilon grows, "
          "as 1/epsilon", "[pairing][localized][limit]") {
    // Φ = ε φ (1 + Σ a b / ε): log|ψ| − N log ε, ∇ and ∇² differ from the
    // plain determinant by O(1/ε), so the difference falls tenfold from
    // ε = 1e7 to 1e8.
    const SimulationCell cell = hex_cell();
    LocalizedSpec sp;
    const std::size_t nw = 3;
    HexWalkers ref(nw, cell, 71, 1.0);
    TrialWavefunction plain = localized_psi(cell, sp, false);
    plain.evaluate_batch(ref.set);
    std::array<double, 2> worst{};
    std::size_t k = 0;
    for (const double eps : {1e7, 1e8}) {
        sp.epsilon = eps;
        HexWalkers s(nw, cell, 71, 1.0);
        TrialWavefunction loc = localized_psi(cell, sp);
        loc.evaluate_batch(s.set);
        double diff = 0.0;
        for (std::size_t w = 0; w < nw; ++w)
            diff = std::max(diff, std::abs(s.set.log_psi()[w] - 9.0 * std::log(eps) -
                                           ref.set.log_psi()[w]));
        for (std::size_t i = 0; i < ref.set.gradients().size(); ++i) {
            diff = std::max(diff, std::abs(s.set.gradients()[i] - ref.set.gradients()[i]));
            diff = std::max(diff, std::abs(s.set.laplacians()[i] - ref.set.laplacians()[i]));
        }
        worst[k++] = diff;
    }
    CAPTURE(worst[0], worst[1]);
    CHECK(worst[0] < 1e-4);
    CHECK(worst[0] > 0.0);
    CHECK(worst[1] < 0.2 * worst[0]);
}

TEST_CASE("Localized pairing is invariant under a site-lattice translation and changes under "
          "a generic one", "[pairing][localized][symmetry]") {
    const SimulationCell cell = hex_cell();
    for (const double eps : {0.0, 0.3}) {
        CAPTURE(eps);
        LocalizedSpec sp;
        sp.epsilon = eps;
        const std::size_t nw = 3;
        HexWalkers base(nw, cell, 81);
        TrialWavefunction psi = localized_psi(cell, sp);
        psi.evaluate_batch(base.set);
        auto shifted = [&](double sx, double sy) {
            WalkerSet s = copy_positions(base.set, cell);
            for (std::size_t p = 0; p < 18; ++p)
                for (std::size_t w = 0; w < nw; ++w) {
                    double r[2] = {s.positions()[(p * 2) * nw + w] + sx,
                                   s.positions()[(p * 2 + 1) * nw + w] + sy};
                    cell.wrap(r);
                    s.positions()[(p * 2) * nw + w] = r[0];
                    s.positions()[(p * 2 + 1) * nw + w] = r[1];
                }
            s.dist_tables().build_all(s.positions());
            TrialWavefunction q = localized_psi(cell, sp);
            q.evaluate_batch(s);
            return std::vector<double>(s.log_psi().begin(), s.log_psi().end());
        };
        // Site-lattice vector: spacing 2 along x (p = 3, q = 0).
        const auto same = shifted(2.0, 0.0);
        require_close(same, std::vector<double>(base.set.log_psi().begin(), base.set.log_psi().end()),
                      1e-10);
        const auto other = shifted(0.61, 0.37);
        for (std::size_t w = 0; w < nw; ++w)
            CHECK(std::abs(other[w] - base.set.log_psi()[w]) > 1e-3);
    }
}

TEST_CASE("Localized pairing gradients and laplacians match finite differences of log psi",
          "[pairing][localized][derivatives]") {
    const SimulationCell cell = hex_cell();
    LocalizedSpec sp;
    const std::size_t nw = 3;
    HexWalkers base(nw, cell, 91, 0.6);
    TrialWavefunction psi = localized_psi(cell, sp);
    psi.evaluate_batch(base.set);
    const double h = 2e-4;
    for (std::size_t p = 0; p < 18; ++p)
        for (std::size_t d = 0; d < 2; ++d) {
            auto log_at = [&](double e) {
                WalkerSet s = copy_positions(base.set, cell);
                for (std::size_t w = 0; w < nw; ++w) s.positions()[(p * 2 + d) * nw + w] += e;
                s.dist_tables().build_all(s.positions());
                TrialWavefunction q = localized_psi(cell, sp);
                q.evaluate_batch(s);
                return std::vector<double>(s.log_psi().begin(), s.log_psi().end());
            };
            const auto up = log_at(h), dn = log_at(-h), up2 = log_at(h / 2), dn2 = log_at(-h / 2);
            for (std::size_t w = 0; w < nw; ++w) {
                CAPTURE(p, d, w);
                const double l0 = base.set.log_psi()[w];
                const std::size_t idx = (p * 2 + d) * nw + w;
                const double g1 = (up[w] - dn[w]) / (2 * h), g2 = (up2[w] - dn2[w]) / h;
                const double l1 = (up[w] - 2 * l0 + dn[w]) / (h * h);
                const double l2 = (up2[w] - 2 * l0 + dn2[w]) / (h * h / 4);
                CHECK(base.set.gradients()[idx] ==
                      Catch::Approx((4 * g2 - g1) / 3).epsilon(1e-7).margin(1e-7));
                CHECK(base.set.laplacians()[idx] ==
                      Catch::Approx((4 * l2 - l1) / 3).epsilon(1e-4).margin(1e-4));
            }
        }
}

TEST_CASE("Localized pairing parameter derivatives and parameter-gradient derivatives match "
          "finite differences", "[pairing][localized][derivatives]") {
    // Every free parameter: p_0, p_1, c_2, L of φ and α_e, α_h, ε of the
    // site factor (c_0 fixed, the scale).
    const SimulationCell cell = hex_cell();
    LocalizedSpec sp;
    const std::size_t nw = 3, np = 18;
    HexWalkers base(nw, cell, 101, 0.6);
    TrialWavefunction psi = localized_psi(cell, sp);
    psi.evaluate_batch(base.set);
    const WavefunctionComponent& comp = *psi.components()[0];
    const std::size_t n_opt = comp.num_optimizable_params();
    REQUIRE(n_opt == 7);
    std::vector<double> derivs(n_opt * nw);
    comp.compute_parameter_derivatives(base.set, derivs);
    const std::size_t block = np * 2 * nw;
    std::vector<double> dg(n_opt * block), dl(n_opt * block);
    REQUIRE(comp.compute_parameter_gradient_derivatives(base.set, dg, dl));

    const double h = 1e-6;
    std::size_t k = 0;
    for (std::size_t i = 0; i < sp.orbital.size() + 3; ++i) {
        if (i < sp.orbital.size() && sp.orbital_fixed[i]) continue;
        CAPTURE(i);
        auto eval = [&](double e) {
            LocalizedSpec v = sp;
            if (i < sp.orbital.size()) v.orbital[i] += e;
            else if (i == sp.orbital.size()) v.alpha_e += e;
            else if (i == sp.orbital.size() + 1) v.alpha_h += e;
            else v.epsilon += e;
            WalkerSet s = copy_positions(base.set, cell);
            TrialWavefunction q = localized_psi(cell, v);
            q.evaluate_batch(s);
            return std::array<std::vector<double>, 3>{
                std::vector<double>(s.log_psi().begin(), s.log_psi().end()),
                std::vector<double>(q.components()[0]->grad_c().begin(),
                                    q.components()[0]->grad_c().end()),
                std::vector<double>(q.components()[0]->lap_c().begin(),
                                    q.components()[0]->lap_c().end())};
        };
        const auto up = eval(h), dn = eval(-h);
        for (std::size_t w = 0; w < nw; ++w)
            CHECK(derivs[k * nw + w] ==
                  Catch::Approx((up[0][w] - dn[0][w]) / (2 * h)).epsilon(1e-5).margin(1e-7));
        for (std::size_t j = 0; j < block; ++j) {
            CHECK(dg[k * block + j] ==
                  Catch::Approx((up[1][j] - dn[1][j]) / (2 * h)).epsilon(1e-5).margin(1e-6));
            CHECK(dl[k * block + j] ==
                  Catch::Approx((up[2][j] - dn[2][j]) / (2 * h)).epsilon(1e-4).margin(1e-5));
        }
        ++k;
    }
}

TEST_CASE("Localized pairing accepted moves, crowds, clones and permutations agree with fresh "
          "evaluations", "[pairing][localized][sequence]") {
    const SimulationCell cell = hex_cell();
    for (const double eps : {0.0, 0.3}) {
        CAPTURE(eps);
        LocalizedSpec sp;
        sp.epsilon = eps;
        HexWalkers cur(5, cell, 111);
        TrialWavefunction psi = localized_psi(cell, sp);
        psi.evaluate_batch(cur.set);
        WalkerSet& ws = cur.set;
        numerics::Random rng(313);
        std::size_t accepted = 0;
        for (std::size_t step = 0; step < 900; ++step) {
            if (step == 400) {
                const std::vector<std::size_t> src{4, 0, 0, 2, 1, 3};
                ws.apply_permutation(src);
                psi.permute_caches(src);
                psi = psi.clone();
            }
            const std::size_t nw = ws.num_walkers(), p = (7 * step) % 18;
            std::vector<double> proposal(2 * nw);
            for (std::size_t d = 0; d < 2; ++d)
                for (std::size_t w = 0; w < nw; ++w)
                    proposal[d * nw + w] = ws.positions()[(p * 2 + d) * nw + w]
                                         + 0.3 * std::sin(0.71 * step + d + 3 * w);
            ws.propose_move_batch(p, proposal);
            psi.ratio_batch(ws, p, 0, nw / 2);
            psi.ratio_batch(ws, p, nw / 2, nw);
            metropolis(ws, rng);
            auto accept = ws.accept_mask();
            for (std::size_t w = 0; w < nw; ++w) accepted += accept[w] ? 1 : 0;
            psi.apply_move_batch(ws, p, accept, 0, nw / 2);
            psi.apply_move_batch(ws, p, accept, nw / 2, nw);
            ws.apply_move(p, proposal, ws.new_grad(), ws.new_lap(), accept);
            if (step % 75 == 74) {
                CAPTURE(step);
                WalkerSet fresh = copy_positions(ws, cell);
                TrialWavefunction ref = localized_psi(cell, sp);
                ref.evaluate_batch(fresh);
                require_close(ws.log_psi(), fresh.log_psi(), 1e-9);
                require_close(ws.gradients(), fresh.gradients(), 1e-8);
                require_close(ws.laplacians(), fresh.laplacians(), 1e-7);
                const auto& mine = dynamic_cast<const PairingDeterminant&>(*psi.components()[0]);
                const auto& theirs = dynamic_cast<const PairingDeterminant&>(*ref.components()[0]);
                for (std::size_t w = 0; w < ws.num_walkers(); ++w) {
                    require_close(mine.matrix(0, w), theirs.matrix(0, w), 1e-10);
                    require_close(mine.inverse(0, w), theirs.inverse(0, w), 1e-7);
                }
            }
        }
        CHECK(accepted > 900);   // of 4500 + 5400 proposals: the moves were exercised
    }
}

TEST_CASE("Localized pairing shifted pair ratios equal fresh evaluations at the shifted "
          "configuration", "[pairing][localized][shifted_pairs]") {
    // The corner Φ(r_r + s, r_c + s) differs from Φ(r_r, r_c) once B is in
    // it, so the rank-2 update needs κ; compare with exp(log|ψ″| − log|ψ|).
    const SimulationCell cell = hex_cell();
    for (const bool localized : {true, false}) {
        for (const double eps : {0.0, 0.3}) {
            if (!localized && eps == 0.0) continue;
            CAPTURE(localized, eps);
            LocalizedSpec sp;
            sp.epsilon = eps;
            const std::size_t nw = 3;
            HexWalkers base(nw, cell, 121, 0.6);
            TrialWavefunction psi = localized_psi(cell, sp, localized);
            psi.evaluate_batch(base.set);
            const std::vector<double> shift{0.4, -0.7, 1.1, 0.25, 0.3, -0.9};   // [d * nw + w]
            const std::size_t a0 = 0, a1 = 4, b0 = 9, b1 = 13;
            const std::size_t na = a1 - a0, nb = b1 - b0;
            std::vector<double> logs(na * nb * nw, 0.0), phases(na * nb * nw, 0.0);
            psi.shifted_pair_ratios_batch(base.set, a0, a1, b0, b1, shift, logs, phases);
            for (std::size_t i = 0; i < na; ++i)
                for (std::size_t j = 0; j < nb; ++j) {
                    WalkerSet s = copy_positions(base.set, cell);
                    for (const std::size_t p : {a0 + i, b0 + j})
                        for (std::size_t w = 0; w < nw; ++w) {
                            double r[2] = {s.positions()[(p * 2) * nw + w] + shift[w],
                                           s.positions()[(p * 2 + 1) * nw + w] + shift[nw + w]};
                            cell.wrap(r);
                            s.positions()[(p * 2) * nw + w] = r[0];
                            s.positions()[(p * 2 + 1) * nw + w] = r[1];
                        }
                    s.dist_tables().build_all(s.positions());
                    TrialWavefunction q = localized_psi(cell, sp, localized);
                    q.evaluate_batch(s);
                    for (std::size_t w = 0; w < nw; ++w) {
                        CAPTURE(i, j, w);
                        const std::size_t k = (i * nb + j) * nw + w;
                        CHECK(logs[k] == Catch::Approx(s.log_psi()[w] - base.set.log_psi()[w])
                                             .epsilon(1e-8).margin(1e-8));
                    }
                }
        }
    }
}

TEST_CASE("Localized pairing refuses ill-posed sites and widths", "[pairing][localized][refusal]") {
    using Catch::Matchers::ContainsSubstring;
    const SimulationCell cell = hex_cell();
    LocalizedSpec sp;
    // The widths get the tail floor −ln(1e-6)/R_ws² as an optimizer bound.
    auto c = localized_component(cell, sp);
    const double floor = -std::log(PairingDeterminant::kMaxSiteTail) / 9.0;
    CHECK(c->parameters()[5].lower_bound == Catch::Approx(floor));
    CHECK(c->parameters()[6].lower_bound == Catch::Approx(floor));
    CHECK(c->parameters()[5].sign_locked);
    CHECK(c->parameters()[7].lower_bound == 0.0);
    CHECK_FALSE(c->parameters()[7].sign_locked);
    CHECK(alea::stepped_value(c->parameters()[5], -5.0) == Catch::Approx(floor));
    // A step clamped exactly onto the floor is accepted (exp(−α R²) of the
    // floor rounds to either side of the tolerance).
    for (std::size_t k : {5u, 6u}) c->parameters()[k].value = alea::stepped_value(c->parameters()[k], -5.0);
    CHECK_NOTHROW(c->rebuild());
    c->parameters()[6].value = sp.alpha_h;
    // A width set below the floor by any other route is refused by rebuild().
    c->parameters()[5].value = 1.0;
    CHECK_THROWS_WITH(c->rebuild(), ContainsSubstring("Wigner-Seitz"));
    c->parameters()[5].value = sp.alpha_e;
    c->parameters()[7].value = -0.1;
    CHECK_THROWS_WITH(c->rebuild(), ContainsSubstring(">= 0"));
    // More pairs than sites: det(A Bᵀ) = 0 at ε = 0, so ε needs a floor > 0.
    LocalizedSpec few = sp;
    few.n_sites = 7;
    CHECK_THROWS_WITH(localized_component(cell, few), ContainsSubstring("epsilon_min"));
    few.epsilon_min = 0.05;
    CHECK_NOTHROW(localized_component(cell, few));
    // Fewer pairs than sites is allowed at ε = 0 (delocalized vacancies).
    LocalizedSpec many = sp;
    many.n_sites = 12;
    many.epsilon = 0.0;
    CHECK_NOTHROW(localized_component(cell, many));
}

TEST_CASE("A localized pairing determinant with two blocks on disjoint slices of one lattice "
          "passes the contract checks", "[pairing][localized][blocks]") {
    // e↑h↓ on sites 0–3 (4 pairs, 4 sites) and e↓h↑ on sites 4–8 (4 pairs,
    // 5 sites: a vacancy), ε = 0.2: finite differences of ∇, ∇² and of every
    // parameter, accepted moves against fresh evaluations, and shifted pairs
    // within one block (rank 2) and across blocks (product of ratios).
    const SimulationCell cell = hex_cell();
    const std::vector<double> all = hex_sites(cell, 9);
    const std::vector<double> base_values{0.2, 1.0, 0.3, 2.8, 2.0, 1.7, 0.2};
    // [p1, c0 (fixed), c2, L, alpha_e, alpha_h, epsilon], p0 fixed at 1.
    auto make = [&](const std::vector<double>& v) {
        std::vector<Parameter> params{{"p0", 1.0, true, false}, {"p1", v[0], false, false},
                                      {"c0", v[1], true, false}, {"c2", v[2], false, false},
                                      {"L", v[3], false, false}, {"alpha_e", v[4], false, true},
                                      {"alpha_h", v[5], false, true}, {"epsilon", v[6], false, false}};
        std::vector<PairingDeterminant::Block> blocks;
        blocks.push_back({group("e_up", 0, 4), group("h_dn", 12, 16), nullptr});
        blocks.push_back({group("e_dn", 4, 8), group("h_up", 8, 12), nullptr});
        PairingDeterminant::Localization loc;
        loc.sites.emplace_back(all.begin(), all.begin() + 8);
        loc.sites.emplace_back(all.begin() + 8, all.end());
        loc.fold_radius = cell.ws_radius();
        TrialWavefunction psi;
        psi.add_component(std::make_unique<PairingDeterminant>(
            PairOrbital(cell, 2, 2), std::move(blocks), std::move(params), std::move(loc)));
        return psi;
    };
    // Each electron near a site of its block, each hole near another site of
    // the same block.
    const std::size_t np = 16, nw = 3;
    std::vector<Walker> walkers;
    WalkerSet set(nw, np, 2, cell);
    numerics::Random rng(131);
    const std::array<std::size_t, 16> site_of{0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8, 1, 2, 3, 0};
    walkers.reserve(nw);
    for (std::size_t w = 0; w < nw; ++w) {
        std::vector<double> pos(np * 2);
        for (std::size_t p = 0; p < np; ++p) {
            double r[2] = {all[site_of[p] * 2] + 0.5 * rng.uniform(-1, 1),
                           all[site_of[p] * 2 + 1] + 0.5 * rng.uniform(-1, 1)};
            cell.wrap(r);
            pos[p * 2] = r[0];
            pos[p * 2 + 1] = r[1];
        }
        walkers.emplace_back(np, 2);
        walkers.back().set_positions(pos);
    }
    for (auto& w : walkers) set.add_walker(w);
    set.load_all();
    TrialWavefunction psi = make(base_values);
    psi.evaluate_batch(set);

    SECTION("gradients and laplacians match finite differences") {
        const double h = 2e-4;
        for (std::size_t p = 0; p < np; ++p)
            for (std::size_t d = 0; d < 2; ++d) {
                auto log_at = [&](double e) {
                    WalkerSet s = copy_positions(set, cell);
                    for (std::size_t w = 0; w < nw; ++w) s.positions()[(p * 2 + d) * nw + w] += e;
                    s.dist_tables().build_all(s.positions());
                    TrialWavefunction q = make(base_values);
                    q.evaluate_batch(s);
                    return std::vector<double>(s.log_psi().begin(), s.log_psi().end());
                };
                const auto up = log_at(h), dn = log_at(-h), up2 = log_at(h / 2), dn2 = log_at(-h / 2);
                for (std::size_t w = 0; w < nw; ++w) {
                    CAPTURE(p, d, w);
                    const double l0 = set.log_psi()[w];
                    const std::size_t idx = (p * 2 + d) * nw + w;
                    const double g1 = (up[w] - dn[w]) / (2 * h), g2 = (up2[w] - dn2[w]) / h;
                    const double l1 = (up[w] - 2 * l0 + dn[w]) / (h * h);
                    const double l2 = (up2[w] - 2 * l0 + dn2[w]) / (h * h / 4);
                    CHECK(set.gradients()[idx] ==
                          Catch::Approx((4 * g2 - g1) / 3).epsilon(1e-7).margin(1e-7));
                    CHECK(set.laplacians()[idx] ==
                          Catch::Approx((4 * l2 - l1) / 3).epsilon(1e-4).margin(1e-4));
                }
            }
    }

    SECTION("parameter derivatives match finite differences") {
        const WavefunctionComponent& comp = *psi.components()[0];
        const std::size_t n_opt = comp.num_optimizable_params();
        REQUIRE(n_opt == 6);
        std::vector<double> derivs(n_opt * nw);
        comp.compute_parameter_derivatives(set, derivs);
        const std::size_t block = np * 2 * nw;
        std::vector<double> dg(n_opt * block), dl(n_opt * block);
        REQUIRE(comp.compute_parameter_gradient_derivatives(set, dg, dl));
        const double h = 1e-6;
        std::size_t k = 0;
        for (std::size_t i = 0; i < base_values.size(); ++i) {
            if (i == 1) continue;   // c0 fixed
            CAPTURE(i);
            auto eval = [&](double e) {
                std::vector<double> v = base_values;
                v[i] += e;
                WalkerSet s = copy_positions(set, cell);
                TrialWavefunction q = make(v);
                q.evaluate_batch(s);
                return std::array<std::vector<double>, 3>{
                    std::vector<double>(s.log_psi().begin(), s.log_psi().end()),
                    std::vector<double>(q.components()[0]->grad_c().begin(),
                                        q.components()[0]->grad_c().end()),
                    std::vector<double>(q.components()[0]->lap_c().begin(),
                                        q.components()[0]->lap_c().end())};
            };
            const auto up = eval(h), dn = eval(-h);
            for (std::size_t w = 0; w < nw; ++w)
                CHECK(derivs[k * nw + w] ==
                      Catch::Approx((up[0][w] - dn[0][w]) / (2 * h)).epsilon(1e-5).margin(1e-7));
            for (std::size_t j = 0; j < block; ++j) {
                CHECK(dg[k * block + j] ==
                      Catch::Approx((up[1][j] - dn[1][j]) / (2 * h)).epsilon(1e-5).margin(1e-6));
                CHECK(dl[k * block + j] ==
                      Catch::Approx((up[2][j] - dn[2][j]) / (2 * h)).epsilon(1e-4).margin(1e-5));
            }
            ++k;
        }
    }

    SECTION("accepted moves agree with fresh evaluations") {
        numerics::Random mrng(331);
        for (std::size_t step = 0; step < 480; ++step) {
            const std::size_t p = (5 * step) % np;
            std::vector<double> proposal(2 * nw);
            for (std::size_t d = 0; d < 2; ++d)
                for (std::size_t w = 0; w < nw; ++w)
                    proposal[d * nw + w] = set.positions()[(p * 2 + d) * nw + w]
                                         + 0.3 * std::sin(0.53 * step + d + 2 * w);
            set.propose_move_batch(p, proposal);
            psi.ratio_batch(set, p);
            metropolis(set, mrng);
            auto accept = set.accept_mask();
            psi.apply_move_batch(set, p, accept);
            set.apply_move(p, proposal, set.new_grad(), set.new_lap(), accept);
        }
        WalkerSet fresh = copy_positions(set, cell);
        TrialWavefunction ref = make(base_values);
        ref.evaluate_batch(fresh);
        require_close(set.log_psi(), fresh.log_psi(), 1e-9);
        require_close(set.gradients(), fresh.gradients(), 1e-8);
        require_close(set.laplacians(), fresh.laplacians(), 1e-7);
    }

    SECTION("shifted pairs within and across blocks equal fresh evaluations") {
        const std::vector<double> shift{0.4, -0.7, 1.1, 0.25, 0.3, -0.9};
        // rows of block 0 with columns of block 0 (rank 2) and of block 1.
        for (const std::array<std::size_t, 4> ch : {std::array<std::size_t, 4>{0, 4, 12, 16},
                                                    std::array<std::size_t, 4>{0, 4, 8, 12}}) {
            const std::size_t na = ch[1] - ch[0], nb = ch[3] - ch[2];
            std::vector<double> logs(na * nb * nw, 0.0), phases(na * nb * nw, 0.0);
            psi.shifted_pair_ratios_batch(set, ch[0], ch[1], ch[2], ch[3], shift, logs, phases);
            for (std::size_t i = 0; i < na; ++i)
                for (std::size_t j = 0; j < nb; ++j) {
                    WalkerSet s = copy_positions(set, cell);
                    for (const std::size_t p : {ch[0] + i, ch[2] + j})
                        for (std::size_t w = 0; w < nw; ++w) {
                            double r[2] = {s.positions()[(p * 2) * nw + w] + shift[w],
                                           s.positions()[(p * 2 + 1) * nw + w] + shift[nw + w]};
                            cell.wrap(r);
                            s.positions()[(p * 2) * nw + w] = r[0];
                            s.positions()[(p * 2 + 1) * nw + w] = r[1];
                        }
                    s.dist_tables().build_all(s.positions());
                    TrialWavefunction q = make(base_values);
                    q.evaluate_batch(s);
                    for (std::size_t w = 0; w < nw; ++w) {
                        CAPTURE(ch[2], i, j, w);
                        CHECK(logs[(i * nb + j) * nw + w] ==
                              Catch::Approx(s.log_psi()[w] - set.log_psi()[w]).epsilon(1e-8).margin(1e-8));
                    }
                }
        }
    }
}

// ── Localized pairing with unpaired orbitals (unbalanced blocks) ───────────
//
// det[Φ(e_i, h_j) | χ_k(e_i)] with K more electrons (rows) than holes
// (columns), or det[Φ; χ_k(h_j)] with K more holes, on the 4 sites of the
// hexagonal cell of side 6 (one site per pair).  χ_k are plane waves at
// reciprocal vectors of the cell; they carry no site factor and no parameter.

namespace {

struct UnbalancedSpec {
    std::size_t ne = 5, nh = 4;                       // rows (e), columns (h)
    std::vector<std::array<int, 2>> k{{1, 0}};        // unpaired k = n1 b1 + n2 b2
    std::vector<char> is_sin{0};
    int shells = 2;
    int poly_order = 2;
    std::vector<double> orbital{1.0, 0.3, 1.0, -0.05, 2.8};   // [p0, p1, c0, c2, L]
    std::vector<bool> orbital_fixed{false, false, true, false, false};
    double alpha_e = 2.0, alpha_h = 1.7, epsilon = 0.3;
    bool localized = true;
};

std::unique_ptr<PlaneWaveOrbitalSet> hex_plane_waves(const SimulationCell& cell,
                                                     const UnbalancedSpec& sp) {
    const std::span<const double> a = cell.vectors();
    // b_i · a_j = 2π δ_ij for the 2-D cell a1 = (a0, a1), a2 = (a2, a3).
    const double det = a[0] * a[3] - a[1] * a[2];
    const double b1[2] = {kTwoPi * a[3] / det, -kTwoPi * a[2] / det};
    const double b2[2] = {-kTwoPi * a[1] / det, kTwoPi * a[0] / det};
    std::vector<double> k;
    for (const auto& n : sp.k) {
        k.push_back(n[0] * b1[0] + n[1] * b2[0]);
        k.push_back(n[0] * b1[1] + n[1] * b2[1]);
    }
    return std::make_unique<PlaneWaveOrbitalSet>(2, std::move(k), sp.is_sin);
}

std::unique_ptr<PairingDeterminant> unbalanced_component(const SimulationCell& cell,
                                                         const UnbalancedSpec& sp) {
    std::vector<Parameter> params;
    for (std::size_t i = 0; i < sp.orbital.size(); ++i)
        params.push_back({"o" + std::to_string(i), sp.orbital[i], sp.orbital_fixed[i], false});
    std::vector<PairingDeterminant::Block> blocks;
    blocks.push_back({group("e", 0, sp.ne), group("h", sp.ne, sp.ne + sp.nh),
                      hex_plane_waves(cell, sp)});
    PairOrbital orbital(cell, static_cast<std::size_t>(sp.shells), sp.poly_order);
    if (!sp.localized)
        return std::make_unique<PairingDeterminant>(std::move(orbital), std::move(blocks),
                                                    std::move(params));
    params.push_back({"alpha_e", sp.alpha_e, false, true});
    params.push_back({"alpha_h", sp.alpha_h, false, true});
    Parameter eps{"epsilon", sp.epsilon, false};
    eps.lower_bound = 0.0;
    params.push_back(eps);
    PairingDeterminant::Localization loc;
    loc.sites.push_back(hex_sites(cell, std::min(sp.ne, sp.nh)));
    loc.fold_radius = cell.ws_radius();
    return std::make_unique<PairingDeterminant>(std::move(orbital), std::move(blocks),
                                                std::move(params), std::move(loc));
}

TrialWavefunction unbalanced_psi(const SimulationCell& cell, const UnbalancedSpec& sp) {
    TrialWavefunction psi;
    psi.add_component(unbalanced_component(cell, sp));
    return psi;
}

// Paired electron i near site i, paired hole j near site (j + 1) mod 4; the
// extra particles uniform in the cell.
struct UnbalancedWalkers {
    std::vector<Walker> walkers;
    WalkerSet set;
    UnbalancedWalkers(std::size_t nw, const SimulationCell& cell, const UnbalancedSpec& sp,
                      std::uint64_t seed, double noise = 0.5)
        : set(nw, sp.ne + sp.nh, 2, cell) {
        const std::vector<double> sites = hex_sites(cell, 4);
        const std::span<const double> a = cell.vectors();
        numerics::Random rng(seed);
        const std::size_t np = sp.ne + sp.nh;
        walkers.reserve(nw);
        for (std::size_t w = 0; w < nw; ++w) {
            std::vector<double> pos(np * 2);
            for (std::size_t p = 0; p < np; ++p) {
                const bool electron = p < sp.ne;
                const std::size_t i = electron ? p : p - sp.ne;
                double r[2];
                if (i < 4) {
                    const std::size_t site = electron ? i : (i + 1) % 4;
                    r[0] = sites[site * 2] + noise * rng.uniform(-1, 1);
                    r[1] = sites[site * 2 + 1] + noise * rng.uniform(-1, 1);
                } else {
                    const double f1 = rng.uniform(0, 1), f2 = rng.uniform(0, 1);
                    r[0] = f1 * a[0] + f2 * a[2];
                    r[1] = f1 * a[1] + f2 * a[3];
                }
                cell.wrap(r);
                pos[p * 2] = r[0];
                pos[p * 2 + 1] = r[1];
            }
            walkers.emplace_back(np, 2);
            walkers.back().set_positions(pos);
        }
        for (auto& w : walkers) set.add_walker(w);
        set.load_all();
    }
};

std::vector<UnbalancedSpec> unbalanced_cases() {
    UnbalancedSpec one;                         // 5 e, 4 h, one cosine
    UnbalancedSpec two;                         // 6 e, 4 h, cos and sin at b1
    two.ne = 6;
    two.k = {{1, 0}, {1, 0}};
    two.is_sin = {0, 1};
    UnbalancedSpec holes;                       // 4 e, 5 h: extra matrix row
    holes.ne = 4;
    holes.nh = 5;
    holes.k = {{0, 1}};
    holes.is_sin = {1};
    return {one, two, holes};
}

}  // namespace

TEST_CASE("Localized pairing with one unpaired orbital equals the Laplace expansion along the "
          "unpaired column", "[pairing][localized][unpaired]") {
    // 5 electrons, 4 holes, 4 sites, φ = 1: the matrix is
    // [Φ(e_i, h_j) | cos(b1·e_i)] with Φ = ε + Σ_I a_I(e) b_I(h), built here
    // from the definition, and det = Σ_i (−1)^(i+4) cos(b1·e_i) det(minor_i).
    const SimulationCell cell = hex_cell();
    UnbalancedSpec sp;
    sp.shells = 1;
    sp.poly_order = -1;
    sp.orbital = {1.0};
    sp.orbital_fixed = {true};
    const std::size_t nw = 4;
    UnbalancedWalkers ws(nw, cell, sp, 141);
    TrialWavefunction psi = unbalanced_psi(cell, sp);
    psi.evaluate_batch(ws.set);

    const std::vector<double> sites = hex_sites(cell, 4);
    const std::span<const double> a = cell.vectors();
    const double det_cell = a[0] * a[3] - a[1] * a[2];
    const double b1[2] = {kTwoPi * a[3] / det_cell, -kTwoPi * a[2] / det_cell};
    auto gauss = [&](const double* r, std::size_t I, double alpha) {
        double d[2] = {r[0] - sites[I * 2], r[1] - sites[I * 2 + 1]};
        cell.min_image(d);
        return std::exp(-alpha * (d[0] * d[0] + d[1] * d[1]));
    };
    for (std::size_t w = 0; w < nw; ++w) {
        auto at = [&](std::size_t p, double* r) {
            r[0] = ws.set.positions()[(p * 2) * nw + w];
            r[1] = ws.set.positions()[(p * 2 + 1) * nw + w];
        };
        Eigen::MatrixXd D(5, 5);
        for (std::size_t i = 0; i < 5; ++i) {
            double e[2];
            at(i, e);
            for (std::size_t j = 0; j < 4; ++j) {
                double h[2];
                at(5 + j, h);
                double B = sp.epsilon;
                for (std::size_t I = 0; I < 4; ++I)
                    B += gauss(e, I, sp.alpha_e) * gauss(h, I, sp.alpha_h);
                D(i, j) = B;
            }
            D(i, 4) = std::cos(b1[0] * e[0] + b1[1] * e[1]);
        }
        double laplace = 0.0;
        for (std::size_t i = 0; i < 5; ++i) {
            Eigen::MatrixXd minor(4, 4);
            for (std::size_t r = 0, rr = 0; r < 5; ++r) {
                if (r == i) continue;
                for (std::size_t c = 0; c < 4; ++c) minor(rr, c) = D(r, c);
                ++rr;
            }
            const double sign = ((i + 4) % 2 == 0) ? 1.0 : -1.0;
            laplace += sign * D(i, 4) * minor.determinant();
        }
        CAPTURE(w);
        CHECK(std::abs(laplace) == Catch::Approx(std::abs(D.determinant())).epsilon(1e-12));
        CHECK(ws.set.log_psi()[w] == Catch::Approx(std::log(std::abs(laplace))).epsilon(1e-12));
    }
}

TEST_CASE("Localized pairing with unpaired orbitals: gradients, laplacians and parameter "
          "derivatives match finite differences", "[pairing][localized][unpaired][derivatives]") {
    const SimulationCell cell = hex_cell();
    for (const UnbalancedSpec& sp : unbalanced_cases()) {
        CAPTURE(sp.ne, sp.nh, sp.k.size());
        const std::size_t nw = 3, np = sp.ne + sp.nh;
        UnbalancedWalkers base(nw, cell, sp, 151);
        TrialWavefunction psi = unbalanced_psi(cell, sp);
        psi.evaluate_batch(base.set);
        const double h = 2e-4;
        for (std::size_t p = 0; p < np; ++p)
            for (std::size_t d = 0; d < 2; ++d) {
                auto log_at = [&](double e) {
                    WalkerSet s = copy_positions(base.set, cell);
                    for (std::size_t w = 0; w < nw; ++w) s.positions()[(p * 2 + d) * nw + w] += e;
                    s.dist_tables().build_all(s.positions());
                    TrialWavefunction q = unbalanced_psi(cell, sp);
                    q.evaluate_batch(s);
                    return std::vector<double>(s.log_psi().begin(), s.log_psi().end());
                };
                const auto up = log_at(h), dn = log_at(-h), up2 = log_at(h / 2), dn2 = log_at(-h / 2);
                for (std::size_t w = 0; w < nw; ++w) {
                    CAPTURE(p, d, w);
                    const double l0 = base.set.log_psi()[w];
                    const std::size_t idx = (p * 2 + d) * nw + w;
                    const double g1 = (up[w] - dn[w]) / (2 * h), g2 = (up2[w] - dn2[w]) / h;
                    const double l1 = (up[w] - 2 * l0 + dn[w]) / (h * h);
                    const double l2 = (up2[w] - 2 * l0 + dn2[w]) / (h * h / 4);
                    CHECK(base.set.gradients()[idx] ==
                          Catch::Approx((4 * g2 - g1) / 3).epsilon(1e-7).margin(1e-7));
                    CHECK(base.set.laplacians()[idx] ==
                          Catch::Approx((4 * l2 - l1) / 3).epsilon(1e-4).margin(1e-4));
                }
            }

        // Parameters: p0, p1, c2, L, alpha_e, alpha_h, epsilon (c0 fixed).
        const WavefunctionComponent& comp = *psi.components()[0];
        const std::size_t n_opt = comp.num_optimizable_params();
        REQUIRE(n_opt == 7);
        std::vector<double> derivs(n_opt * nw);
        comp.compute_parameter_derivatives(base.set, derivs);
        const std::size_t block = np * 2 * nw;
        std::vector<double> dg(n_opt * block), dl(n_opt * block);
        REQUIRE(comp.compute_parameter_gradient_derivatives(base.set, dg, dl));
        const double hp = 1e-6;
        std::size_t k = 0;
        for (std::size_t i = 0; i < sp.orbital.size() + 3; ++i) {
            if (i < sp.orbital.size() && sp.orbital_fixed[i]) continue;
            CAPTURE(i);
            auto eval = [&](double e) {
                UnbalancedSpec v = sp;
                if (i < sp.orbital.size()) v.orbital[i] += e;
                else if (i == sp.orbital.size()) v.alpha_e += e;
                else if (i == sp.orbital.size() + 1) v.alpha_h += e;
                else v.epsilon += e;
                WalkerSet s = copy_positions(base.set, cell);
                TrialWavefunction q = unbalanced_psi(cell, v);
                q.evaluate_batch(s);
                return std::array<std::vector<double>, 3>{
                    std::vector<double>(s.log_psi().begin(), s.log_psi().end()),
                    std::vector<double>(q.components()[0]->grad_c().begin(),
                                        q.components()[0]->grad_c().end()),
                    std::vector<double>(q.components()[0]->lap_c().begin(),
                                        q.components()[0]->lap_c().end())};
            };
            const auto up = eval(hp), dn = eval(-hp);
            for (std::size_t w = 0; w < nw; ++w)
                CHECK(derivs[k * nw + w] ==
                      Catch::Approx((up[0][w] - dn[0][w]) / (2 * hp)).epsilon(1e-5).margin(1e-7));
            for (std::size_t j = 0; j < block; ++j) {
                CHECK(dg[k * block + j] ==
                      Catch::Approx((up[1][j] - dn[1][j]) / (2 * hp)).epsilon(1e-5).margin(1e-6));
                CHECK(dl[k * block + j] ==
                      Catch::Approx((up[2][j] - dn[2][j]) / (2 * hp)).epsilon(1e-4).margin(1e-5));
            }
            ++k;
        }
    }
}

TEST_CASE("Localized pairing with unpaired orbitals approaches the plain pairing determinant "
          "with the same orbitals as 1/epsilon", "[pairing][localized][unpaired][limit]") {
    const SimulationCell cell = hex_cell();
    for (UnbalancedSpec sp : unbalanced_cases()) {
        CAPTURE(sp.ne, sp.nh);
        const std::size_t nw = 3, npairs = std::min(sp.ne, sp.nh);
        UnbalancedSpec plain = sp;
        plain.localized = false;
        UnbalancedWalkers ref(nw, cell, sp, 161, 1.0);
        TrialWavefunction p = unbalanced_psi(cell, plain);
        p.evaluate_batch(ref.set);
        std::array<double, 2> worst{};
        std::size_t k = 0;
        for (const double eps : {1e7, 1e8}) {
            sp.epsilon = eps;
            UnbalancedWalkers s(nw, cell, sp, 161, 1.0);
            TrialWavefunction loc = unbalanced_psi(cell, sp);
            loc.evaluate_batch(s.set);
            double diff = 0.0;
            // Only the paired entries carry the factor ε (the χ_k do not).
            for (std::size_t w = 0; w < nw; ++w)
                diff = std::max(diff, std::abs(s.set.log_psi()[w] -
                                               static_cast<double>(npairs) * std::log(eps) -
                                               ref.set.log_psi()[w]));
            for (std::size_t i = 0; i < ref.set.gradients().size(); ++i) {
                diff = std::max(diff, std::abs(s.set.gradients()[i] - ref.set.gradients()[i]));
                diff = std::max(diff, std::abs(s.set.laplacians()[i] - ref.set.laplacians()[i]));
            }
            worst[k++] = diff;
        }
        CAPTURE(worst[0], worst[1]);
        CHECK(worst[0] < 1e-4);
        CHECK(worst[1] < 0.2 * worst[0]);
    }
}

TEST_CASE("Localized pairing with unpaired orbitals: accepted moves, crowds, clones, "
          "permutations and shifted pairs agree with fresh evaluations",
          "[pairing][localized][unpaired][sequence]") {
    const SimulationCell cell = hex_cell();
    for (const UnbalancedSpec& sp : unbalanced_cases()) {
        CAPTURE(sp.ne, sp.nh);
        const std::size_t np = sp.ne + sp.nh;
        UnbalancedWalkers cur(5, cell, sp, 171);
        TrialWavefunction psi = unbalanced_psi(cell, sp);
        psi.evaluate_batch(cur.set);
        WalkerSet& ws = cur.set;
        numerics::Random rng(373);
        for (std::size_t step = 0; step < 600; ++step) {
            if (step == 250) {
                const std::vector<std::size_t> src{4, 0, 0, 2, 1, 3};
                ws.apply_permutation(src);
                psi.permute_caches(src);
                psi = psi.clone();
            }
            const std::size_t nw = ws.num_walkers(), p = (7 * step) % np;
            std::vector<double> proposal(2 * nw);
            for (std::size_t d = 0; d < 2; ++d)
                for (std::size_t w = 0; w < nw; ++w)
                    proposal[d * nw + w] = ws.positions()[(p * 2 + d) * nw + w]
                                         + 0.3 * std::sin(0.71 * step + d + 3 * w);
            ws.propose_move_batch(p, proposal);
            psi.ratio_batch(ws, p, 0, nw / 2);
            psi.ratio_batch(ws, p, nw / 2, nw);
            metropolis(ws, rng);
            auto accept = ws.accept_mask();
            psi.apply_move_batch(ws, p, accept, 0, nw / 2);
            psi.apply_move_batch(ws, p, accept, nw / 2, nw);
            ws.apply_move(p, proposal, ws.new_grad(), ws.new_lap(), accept);
            if (step % 75 == 74) {
                CAPTURE(step);
                WalkerSet fresh = copy_positions(ws, cell);
                TrialWavefunction ref = unbalanced_psi(cell, sp);
                ref.evaluate_batch(fresh);
                require_close(ws.log_psi(), fresh.log_psi(), 1e-9);
                require_close(ws.gradients(), fresh.gradients(), 1e-8);
                require_close(ws.laplacians(), fresh.laplacians(), 1e-7);
            }
        }

        // Shifted pairs, every row with every column (the extra particles
        // included) against a fresh evaluation at the shifted configuration.
        const std::size_t nw = ws.num_walkers();
        WalkerSet now = copy_positions(ws, cell);
        TrialWavefunction q0 = unbalanced_psi(cell, sp);
        q0.evaluate_batch(now);
        std::vector<double> shift(2 * nw);
        for (std::size_t w = 0; w < nw; ++w) {
            shift[w] = 0.4 + 0.3 * w;
            shift[nw + w] = -0.7 + 0.2 * w;
        }
        std::vector<double> logs(sp.ne * sp.nh * nw, 0.0), phases(sp.ne * sp.nh * nw, 0.0);
        q0.shifted_pair_ratios_batch(now, 0, sp.ne, sp.ne, np, shift, logs, phases);
        for (std::size_t i = 0; i < sp.ne; ++i)
            for (std::size_t j = 0; j < sp.nh; ++j) {
                WalkerSet s = copy_positions(now, cell);
                for (const std::size_t p : {i, sp.ne + j})
                    for (std::size_t w = 0; w < nw; ++w) {
                        double r[2] = {s.positions()[(p * 2) * nw + w] + shift[w],
                                       s.positions()[(p * 2 + 1) * nw + w] + shift[nw + w]};
                        cell.wrap(r);
                        s.positions()[(p * 2) * nw + w] = r[0];
                        s.positions()[(p * 2 + 1) * nw + w] = r[1];
                    }
                s.dist_tables().build_all(s.positions());
                TrialWavefunction q = unbalanced_psi(cell, sp);
                q.evaluate_batch(s);
                for (std::size_t w = 0; w < nw; ++w) {
                    CAPTURE(i, j, w);
                    CHECK(logs[(i * sp.nh + j) * nw + w] ==
                          Catch::Approx(s.log_psi()[w] - now.log_psi()[w]).epsilon(1e-8).margin(1e-8));
                }
            }
    }
}
