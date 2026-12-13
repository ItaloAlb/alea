// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "estimators/estimator.h"
#include "population/particle_group.h"
#include "population/simulation_cell.h"

namespace alea {

// Winding numbers per particle group (PIMC, canonical stages).
//
// The winding of group g is W_g = Σ_{c ∈ g} W_c over the closed loops c of its
// particles (a ring, or a whole permutation cycle), each loop winding an exact
// lattice vector (pimc/winding.h, group_winding_measure).  The total
// W = Σ_g W_g is the one of `winding_tensor_*`, and the superfluid stiffness
// matrix of several species is
//     Υ_gh^{ij} = k_B T ⟨W_{g,i} W_{h,j}⟩ / A
// (Pollock and Ceperley, Phys. Rev. B 36, 8343 (1987), Eqs. (19)–(22), for one
// species; the cross block ⟨W_g W_h⟩, g ≠ h, is the drag between two
// superfluids).  Measured per closed path:
//   - tensor T^{gh}_{ij} = W_{g,i} W_{h,j} / N for g ≤ h, N every particle of the
//     path, in bohr² and Cartesian components as `winding_tensor_*`:
//     g = h gives the symmetric components (xx, xy, yy, ...), g < h all dim²
//     (xx, xy, yx, yy, ...).  T^{hg}_{ij} = T^{gh}_{ji}, so
//     Σ_{g,h} T^{gh} = T exactly on the same paths;
//   - n2_{gh} = Σ_k n_{g,k} n_{h,k} / (N dim), with n_{g,k} the integer
//     components of W_g along the cell vectors a_k: the lattice-basis analogue
//     of `winding2`, Σ_{g,h} n2_{gh} = winding2 to rounding;
//   - for each pair g < h, the joint histogram P(n_g, n_h) of the integer
//     components, |n| ≤ n_max, pooled over the cell directions k and per
//     direction, each normalized to 1 over the measurements, plus the fraction
//     that fell outside the range (overflow).
//
// When: on closed paths only, as the total winding.  A worm run has at most one
// worm open at a time (one per group), and a measurement while one is open is
// a measurement of weight 0 (skip_measurement(1)); each output is then the
// ratio ⟨O [closed]⟩ / ⟨[closed]⟩, the same estimator as `winding_tensor_*`.  A
// signed run weights by the permutation sign, as every PIMC estimator.
//
// Errors: Flyvbjerg–Petersen reblocking of the replica-synchronous block
// history (EstimatorReblocking), every tensor and n2 element with its block
// series for covariances of combinations.  Cost O(N M) per measurement.
class GroupWinding final : public Estimator {
public:
    // `groups`: the system's groups; `measured`: the names of the groups to
    // resolve (empty: every group with particles, in system order).  Throws on
    // an open cell (winding is not defined), an unknown or repeated group, a
    // group with no particles, and n_max outside [1, 1000].
    GroupWinding(std::span<const ParticleGroup> groups, std::span<const std::string> measured,
                 const SimulationCell& cell, int n_max);

    [[nodiscard]] bool measures_paths() const noexcept override { return true; }
    void accumulate_path(const PathSet& path, double weight) override;

    void configure_reblocking(std::size_t blocks) override;
    void configure_signed_weights() override { reblocking_.configure_signed(); }
    [[nodiscard]] std::size_t reblocking_storage_bytes(std::size_t blocks) const override;
    void skip_measurement(std::size_t n) override;
    void start_block() override;
    using Estimator::accumulate;
    // A path estimator: the driver calls accumulate_path, never this.
    void accumulate(const ParticleBatch&, std::span<const double>) override;
    void stop_block() override;
    void collect(const Estimator&) override;
    void finalize(RunResult&) const override;
    [[nodiscard]] std::unique_ptr<Estimator> clone() const override {
        return std::make_unique<GroupWinding>(*this);
    }
    [[nodiscard]] std::string type() const override { return "group_winding"; }
    // group_winding_tensor_<g>_<h>_<ij>, group_winding_n2_<g>_<h>,
    // group_winding_histogram_<g>_<h>[_a<k>][_overflow], group_winding_histogram_n.
    [[nodiscard]] std::vector<std::string> output_namespaces() const override {
        return {"group_winding"};
    }

    // Layout of one block's values, for the tests: the elements of the tensor
    // blocks (g ≤ h, in that order), then n2 (g ≤ h), then per pair g < h the
    // pooled histogram ((2 n_max + 1)² bins, row n_g, column n_h, n from −n_max)
    // and its overflow, then the same for each direction k.
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t n_groups() const noexcept { return names_.size(); }

private:
    [[nodiscard]] std::size_t bins() const noexcept { return 2 * n_max_ + 1; }

    std::vector<std::string> names_;          // [group]
    std::vector<std::size_t> group_of_row_;   // [row] index in names_, or n_groups for none
    std::size_t dim_ = 0;
    std::size_t n_max_ = 0;
    std::size_t n2_offset_ = 0;               // first n2 element
    std::size_t histogram_offset_ = 0;        // first histogram element
    std::size_t width_ = 0;
    std::vector<double> lattice_;             // [group * dim] scratch: n_{g,k}
    std::vector<double> cartesian_;           // [group * dim] scratch: W_g
    std::vector<double> accumulated_;         // [width] Σ weight × value over the block
    std::vector<double> block_values_;        // [width] the block's normalized values
    double weight_ = 0.0, absolute_weight_ = 0.0;
    EstimatorReblocking reblocking_;          // [block, width]
};

}  // namespace alea
