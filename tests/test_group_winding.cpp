// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Per-group winding numbers: pimc/winding.h (group_winding_measure) and the
// GroupWinding estimator (estimators/group_winding.h), on paths built by hand
// whose windings are known exactly.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "estimators/group_winding.h"
#include "pimc/path_set.h"
#include "pimc/winding.h"
#include "population/particle_group.h"
#include "population/simulation_cell.h"
#include "qmc/run_result.h"

using alea::GroupWinding;
using alea::ParticleGroup;
using alea::PathSet;
using alea::SimulationCell;
using Catch::Approx;

namespace {

constexpr double L = 4.0;
constexpr std::size_t M = 6;

ParticleGroup group(const std::string& name, std::size_t first, std::size_t last) {
    ParticleGroup g;
    g.name = name;
    g.charge = 0.0;
    g.first = first;
    g.last = last;
    g.count = last - first;
    return g;
}

SimulationCell square() {
    const std::vector<double> v{L, 0.0, 0.0, L};
    return SimulationCell(2, std::span<const double>(v));
}

// Rows 0, 1 (group A) form one 2-cycle that winds by a1 = (L, 0) over its 2M
// links; row 2 (group B) is a ring that winds by w_b.  Every link is shorter
// than L/2, so the loop windings are exact.  winding = false: straight paths.
PathSet three_rows(const SimulationCell& cell, const double (&w_b)[2], bool winding = true) {
    PathSet path(M, 3, 2, 0.1, cell);
    path.set_exchange_classes(std::vector<std::size_t>{0, 0, 1}, std::vector<char>{0, 0, 0});
    if (winding) path.set_permutation(std::vector<std::size_t>{1, 0, 2});
    for (std::size_t k = 0; k < M; ++k) {
        const double s = static_cast<double>(k) / static_cast<double>(M);
        for (std::size_t p = 0; p < 2; ++p) {
            const double t = static_cast<double>(p * M + k) / static_cast<double>(2 * M);
            path.pos(p, 0, k) = 0.1 + (winding ? L * t : 0.0) + 0.3 * static_cast<double>(p);
            path.pos(p, 1, k) = 0.2;
        }
        path.pos(2, 0, k) = 0.7 + (winding ? w_b[0] * s : 0.0);
        path.pos(2, 1, k) = 2.1 + (winding ? w_b[1] * s : 0.0);
    }
    return path;
}

const std::vector<double>* series(const alea::RunResult& r, const std::string& key) {
    for (const auto& [name, values] : r.series)
        if (name == key) return &values;
    return nullptr;
}

double value(const alea::RunResult& r, const std::string& key) {
    const auto* s = series(r, key);
    REQUIRE(s != nullptr);
    REQUIRE(s->size() == 1);
    return s->front();
}

}  // namespace

TEST_CASE("group windings of a cycle and a ring add up to the total winding",
          "[pimc][winding][group_winding]") {
    // W_A = a1 = (4, 0), n_A = (1, 0); W_B = -a1 + a2 = (-4, 4), n_B = (-1, 1);
    // the total W = (0, 4).
    const SimulationCell cell = square();
    const PathSet path = three_rows(cell, {-L, L});
    const std::vector<std::size_t> group_of_row{0, 0, 1};
    std::vector<double> lattice(4), cartesian(4);
    alea::group_winding_measure(path, group_of_row, 2, lattice, cartesian);
    CHECK(lattice == std::vector<double>{1.0, 0.0, -1.0, 1.0});
    CHECK(cartesian[0] == Approx(L));
    CHECK(cartesian[1] == Approx(0.0).margin(1e-12));
    CHECK(cartesian[2] == Approx(-L));
    CHECK(cartesian[3] == Approx(L));

    // Σ_g W_g is the total of winding_measure: T = W W^T / N, winding2 = Σ n² / (N d).
    double total[alea::kMaxWindingTensor];
    const double w2 = alea::winding_measure(path, total);
    CHECK(w2 == Approx(1.0 / 6.0));
    CHECK(total[0] == Approx(0.0).margin(1e-12));   // xx
    CHECK(total[1] == Approx(0.0).margin(1e-12));   // xy
    CHECK(total[2] == Approx(L * L / 3.0));         // yy

    // A row in no measured group is skipped.
    const std::vector<std::size_t> only_a{0, 0, 1};
    std::vector<double> lattice_a(2), cartesian_a(2);
    alea::group_winding_measure(path, only_a, 1, lattice_a, cartesian_a);
    CHECK(lattice_a == std::vector<double>{1.0, 0.0});
}

TEST_CASE("a permutation cycle that mixes groups is refused", "[pimc][winding][group_winding]") {
    const SimulationCell cell = square();
    const PathSet path = three_rows(cell, {-L, L});
    // Rows 0 and 1 are one cycle; put them in different groups.
    const std::vector<std::size_t> split{0, 1, 1};
    std::vector<double> lattice(4), cartesian(4);
    CHECK_THROWS_AS(alea::group_winding_measure(path, split, 2, lattice, cartesian),
                    std::logic_error);
}

TEST_CASE("GroupWinding: tensors, n2 and joint histograms of hand-built paths",
          "[pimc][winding][group_winding]") {
    const SimulationCell cell = square();
    const std::vector<ParticleGroup> groups{group("A", 0, 2), group("B", 2, 3)};
    GroupWinding est(groups, {}, cell, 2);  // every group, |n| <= 2: B = 5 bins
    REQUIRE(est.n_groups() == 2);
    // Tensors 3 + 4 + 3, n2 3, one pair: 3 histograms of 25 bins + overflow.
    CHECK(est.width() == 10 + 3 + 3 * 26);
    est.configure_reblocking(2);

    const PathSet winding = three_rows(cell, {-L, L});
    const PathSet straight = three_rows(cell, {-L, L}, false);
    // Block 1: the winding path; block 2: the winding and the straight path.
    est.start_block();
    est.accumulate_path(winding, 1.0);
    est.stop_block();
    est.start_block();
    est.accumulate_path(winding, 1.0);
    est.accumulate_path(straight, 1.0);
    est.stop_block();
    alea::RunResult r;
    est.finalize(r);

    // Per measurement of the winding path (N = 3), then averaged over the blocks:
    // block means v and v/2, so the result is 3v/4.
    const double f = 0.75, t = L * L / 3.0;
    CHECK(value(r, "group_winding_tensor_A_A_xx") == Approx(f * t));
    CHECK(value(r, "group_winding_tensor_A_A_xy") == Approx(0.0).margin(1e-12));
    CHECK(value(r, "group_winding_tensor_A_A_yy") == Approx(0.0).margin(1e-12));
    CHECK(value(r, "group_winding_tensor_B_B_xx") == Approx(f * t));
    CHECK(value(r, "group_winding_tensor_B_B_xy") == Approx(-f * t));
    CHECK(value(r, "group_winding_tensor_B_B_yy") == Approx(f * t));
    // T^{AB}_{ij} = W_{A,i} W_{B,j} / N: xx = −16/3, xy = 16/3, yx = yy = 0.
    CHECK(value(r, "group_winding_tensor_A_B_xx") == Approx(-f * t));
    CHECK(value(r, "group_winding_tensor_A_B_xy") == Approx(f * t));
    CHECK(value(r, "group_winding_tensor_A_B_yx") == Approx(0.0).margin(1e-12));
    CHECK(value(r, "group_winding_tensor_A_B_yy") == Approx(0.0).margin(1e-12));
    // n2 = n_g . n_h / (N d): 1/6, 1/3 and -1/6; their sum is winding2 = 1/6.
    CHECK(value(r, "group_winding_n2_A_A") == Approx(f / 6.0));
    CHECK(value(r, "group_winding_n2_B_B") == Approx(f / 3.0));
    CHECK(value(r, "group_winding_n2_A_B") == Approx(-f / 6.0));

    // Histograms: row n_A + 2, column n_B + 2.  The winding path puts
    // (n_A, n_B) = (1, -1) along a1 and (0, 1) along a2; the straight one (0, 0)
    // along both.
    const auto* pooled = series(r, "group_winding_histogram_A_B");
    const auto* along1 = series(r, "group_winding_histogram_A_B_a1");
    const auto* along2 = series(r, "group_winding_histogram_A_B_a2");
    REQUIRE(pooled != nullptr);
    REQUIRE(along1 != nullptr);
    REQUIRE(along2 != nullptr);
    REQUIRE(pooled->size() == 25);
    const std::size_t one_minus = 3 * 5 + 1, zero_one = 2 * 5 + 3, zero_zero = 2 * 5 + 2;
    CHECK((*pooled)[one_minus] == Approx((0.5 + 0.25) / 2.0));
    CHECK((*pooled)[zero_one] == Approx((0.5 + 0.25) / 2.0));
    CHECK((*pooled)[zero_zero] == Approx((0.0 + 0.5) / 2.0));
    CHECK((*along1)[one_minus] == Approx((1.0 + 0.5) / 2.0));
    CHECK((*along1)[zero_zero] == Approx((0.0 + 0.5) / 2.0));
    CHECK((*along2)[zero_one] == Approx((1.0 + 0.5) / 2.0));
    for (const auto* h : {pooled, along1, along2}) {
        double sum = 0.0;
        for (double p : *h) sum += p;
        CHECK(sum == Approx(1.0));  // nothing overflowed
    }
    CHECK(value(r, "group_winding_histogram_A_B_overflow") == 0.0);
    const auto* n = series(r, "group_winding_histogram_n");
    REQUIRE(n != nullptr);
    CHECK(*n == std::vector<double>{-2.0, -1.0, 0.0, 1.0, 2.0});
    // Every tensor and n2 element keeps its block series.
    const auto* blocks = series(r, "group_winding_tensor_A_B_xx_blocks");
    REQUIRE(blocks != nullptr);
    CHECK(blocks->size() == 2);
    CHECK((*blocks)[0] == Approx(-t));
    CHECK((*blocks)[1] == Approx(-t / 2.0));
    CHECK(series(r, "group_winding_n2_A_B_blocks") != nullptr);
}

TEST_CASE("GroupWinding counts windings beyond n_max as overflow", "[pimc][winding][group_winding]") {
    const SimulationCell cell = square();
    const std::vector<ParticleGroup> groups{group("A", 0, 2), group("B", 2, 3)};
    GroupWinding est(groups, {}, cell, 1);  // |n| <= 1
    est.configure_reblocking(2);
    const PathSet path = three_rows(cell, {2.0 * L, 0.0});  // n_B = (2, 0)
    for (int b = 0; b < 2; ++b) {  // two equal blocks
        est.start_block();
        est.accumulate_path(path, 1.0);
        est.stop_block();
    }
    alea::RunResult r;
    est.finalize(r);
    // Along a1 (1, 2) overflows; along a2 (0, 0) does not.
    CHECK(value(r, "group_winding_histogram_A_B_a1_overflow") == Approx(1.0));
    CHECK(value(r, "group_winding_histogram_A_B_a2_overflow") == 0.0);
    CHECK(value(r, "group_winding_histogram_A_B_overflow") == Approx(0.5));
    const auto* pooled = series(r, "group_winding_histogram_A_B");
    REQUIRE(pooled != nullptr);
    CHECK((*pooled)[1 * 3 + 1] == Approx(0.5));  // (0, 0) along a2, pooled
}

TEST_CASE("GroupWinding in a signed run is the ratio over closed measurements",
          "[pimc][winding][group_winding]") {
    // A worm run: each block has one closed measurement and one while a worm
    // was open (weight 0).  The ratio <O [closed]>/<[closed]> is the closed value.
    const SimulationCell cell = square();
    const std::vector<ParticleGroup> groups{group("A", 0, 2), group("B", 2, 3)};
    GroupWinding est(groups, {}, cell, 2);
    est.configure_signed_weights();
    est.configure_reblocking(2);
    const PathSet winding = three_rows(cell, {-L, L});
    for (int b = 0; b < 2; ++b) {
        est.start_block();
        est.accumulate_path(winding, 1.0);
        est.skip_measurement(1);
        est.stop_block();
    }
    alea::RunResult r;
    est.finalize(r);
    CHECK(value(r, "group_winding_tensor_A_B_xx") == Approx(-L * L / 3.0));
    CHECK(value(r, "group_winding_n2_B_B") == Approx(1.0 / 3.0));
    const auto* numerator = series(r, "group_winding_tensor_A_B_xx_numerator_blocks");
    const auto* denominator = series(r, "group_winding_denominator_blocks");
    REQUIRE(numerator != nullptr);
    REQUIRE(denominator != nullptr);
    CHECK((*numerator)[0] == Approx(-L * L / 6.0));
    CHECK((*denominator)[0] == Approx(0.5));
    // An unsigned estimator cannot skip.
    GroupWinding plain(groups, {}, cell, 2);
    plain.configure_reblocking(1);
    CHECK_THROWS_AS(plain.skip_measurement(1), std::logic_error);
}

TEST_CASE("GroupWinding with one group is the total winding tensor",
          "[pimc][winding][group_winding]") {
    const SimulationCell cell = square();
    const std::vector<ParticleGroup> one{group("all", 0, 3)};
    GroupWinding est(one, {}, cell, 2);
    est.configure_reblocking(2);
    const PathSet path = three_rows(cell, {-L, L});
    for (int b = 0; b < 2; ++b) {  // two equal blocks
        est.start_block();
        est.accumulate_path(path, 1.0);
        est.stop_block();
    }
    alea::RunResult r;
    est.finalize(r);
    double total[alea::kMaxWindingTensor];
    const double w2 = alea::winding_measure(path, total);
    CHECK(value(r, "group_winding_tensor_all_all_xx") == Approx(total[0]).margin(1e-12));
    CHECK(value(r, "group_winding_tensor_all_all_xy") == Approx(total[1]).margin(1e-12));
    CHECK(value(r, "group_winding_tensor_all_all_yy") == Approx(total[2]).margin(1e-12));
    CHECK(value(r, "group_winding_n2_all_all") == Approx(w2));
    CHECK(series(r, "group_winding_histogram_n") == nullptr);  // no pair, no histogram
}

TEST_CASE("GroupWinding refuses what it cannot measure", "[pimc][winding][group_winding]") {
    using Catch::Matchers::ContainsSubstring;
    const SimulationCell cell = square();
    const std::vector<ParticleGroup> groups{group("A", 0, 2), group("B", 2, 3), group("C", 3, 3)};
    CHECK_THROWS_WITH(GroupWinding(groups, {}, SimulationCell(2), 2),
                      ContainsSubstring("periodic"));
    const std::vector<std::string> unknown{"D"}, twice{"A", "A"}, empty{"C"};
    CHECK_THROWS_WITH(GroupWinding(groups, unknown, cell, 2), ContainsSubstring("unknown group"));
    CHECK_THROWS_WITH(GroupWinding(groups, twice, cell, 2), ContainsSubstring("twice"));
    CHECK_THROWS_WITH(GroupWinding(groups, empty, cell, 2), ContainsSubstring("no particles"));
    CHECK_THROWS_WITH(GroupWinding(groups, {}, cell, 0), ContainsSubstring("n_max"));
    GroupWinding est(groups, {}, cell, 2);
    CHECK(est.measures_paths());
    CHECK(est.n_groups() == 2);  // the empty group C is left out
    const PathSet path = three_rows(cell, {-L, L});
    std::vector<double> weights(M, 1.0);
    CHECK_THROWS_AS(est.accumulate(path, weights), std::logic_error);
}
