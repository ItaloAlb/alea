// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "hamiltonian_component.h"
#include "../population/particle_group.h"
#include "../population/simulation_cell.h"

namespace alea {

// Pair interactions of neutral composite particles that move in a plane while
// their constituents sit at fixed heights above or below it: interlayer
// excitons treated as point bosons, one group per species.  r is the in-plane
// distance between two composite particles.  Two models build the same term:
//
// ── Rigid charges (`type: rigid_charges`, the finite-dipole model) ──────────
//     v_AB(r) = Σ_{i∈A} Σ_{j∈B} q_i q_j / (ε √(r² + (z_i − z_j)²))
// Each group is a rigid set of point charges q_i at heights z_i; every group
// is neutral, Σ q = 0.  Then v_AB → p_A p_B / (ε r³), p = Σ q z, and v_AB has a
// 1/r core R_AB/r only where charges of A and B share a height,
// R_AB = Σ_{z_i = z_j} q_i q_j / ε.  The model of interlayer excitons of
// Zimmerman et al., arXiv:2512.15848; for the e–h–e trilayer (d = 1, ε = 1)
//     v_↑↑ = 2/r − 2/√(r² + 1),   v_↑↓ = 1/r + 1/√(r² + 4) − 2/√(r² + 1).
//
// ── Point dipoles (`type: point_dipoles`) ───────────────────────────────────
//     v_AB(r) = (p_A p_B / ε) (r² − 2Δz²) / (r² + Δz²)^{5/2},   Δz = z_A − z_B,
// the energy [p_A·p_B − 3 (p_A·n)(p_B·n)] / (ε R³) of two point dipoles along z
// at separation R n = (r, Δz).  At Δz = 0 it is p_A p_B / (ε r³), the dipolar
// gas of `inverse_power` with p = 3.  The model of Belgaonkar et al.,
// Phys. Rev. B 113, 064512 (2026).
//
// ── One form for both ───────────────────────────────────────────────────────
// Each pair of groups (a channel) holds rows k with a height h_k ≥ 0:
//     v(r) = Σ_k R_k⁻¹ (a1_k + a3_k R_k⁻² + a5_k R_k⁻⁴),   R_k = √(r² + h_k²),
//     v'(r)/r = −Σ_k R_k⁻³ (a1_k + 3 a3_k R_k⁻² + 5 a5_k R_k⁻⁴).
// Rigid charges: one row per distinct |z_i − z_j|, a1 = Σ q_i q_j / ε over the
// charge pairs at that height difference, a3 = a5 = 0.  Point dipoles: one row,
// h = |Δz|, a1 = 0, a3 = C, a5 = −3 C h², C = p_A p_B / ε.  A row with h = 0 is
// the core: a 1/r pole (coulomb_cusp_residue, a1) or a 1/r³ core
// (power_law_core, a3); an attractive core is refused (the pair falls to the
// centre).  Rows with h > 0 are smooth at r = 0, so a channel without an h = 0
// row has a finite v(0) and v'(r)/r (the quadrilayer v_↑↓ and the point
// dipoles in different planes).
//
// ── Periodic cells: minimum image plus continuum tail, no Ewald ────────────
// As for InversePowerTerm (inverse_power.h, whose header gives the argument):
// neutral composites decay as r⁻³, faster than r⁻² in the plane, so every pair
// is taken at its minimum image and the images outside the Wigner–Seitz cell
// are a uniform continuum that adds the constant
//     E_tail = Σ_channels pairs_ab T_ab / A,   pairs = ½ N_a²  (a = b),  N_a N_b,
//     T_ab = ∮ dθ f(ρ(θ)),   f(ρ) = ∫_ρ^∞ v(r) r dr.
// In two dimensions f has a closed form (∫ r R⁻ⁿ dr = −R^{2−n}/(n − 2), n ≠ 2):
//     f(ρ) = Σ_k [−a1_k (R_k − ρ) + a3_k / R_k + a5_k / (3 R_k³)],   R_k = √(ρ² + h_k²),
// where the 1/r parts, which diverge row by row, cancel because Σ_k a1_k =
// (Σ q_A)(Σ q_B)/ε = 0; R − ρ = h²/(R + ρ) has no cancellation.  The term
// therefore requires Σ_k a1_k = 0 in a periodic cell.  APPROXIMATION: g(r) = n
// outside the WS cell, an error that vanishes as N → ∞ (inverse_power.h).
//
// Only 2-D cells: r is the in-plane distance and the heights are out of plane.
//
// ── What PIMC gets ──────────────────────────────────────────────────────────
// An O(N) single-bead potential change (worm and every one-bead move, within
// and between groups), a grand-canonical bead energy, the per-configuration
// forces of the Takahashi–Imada action, and the batched gradient of the
// primitive action's `energy: periodic_virial`.  The torus identity needs V
// continuous and periodic: the minimum-image distance is continuous across the
// WS faces (a pair on a face has the same radius to both images), the tail is
// a constant, and a core is repulsive, so exp(−τV) vanishes where V diverges.
// The force jumps on the faces, which adds no flux for a continuous weight.
// The open centroid virial is not admitted (no test of it here).
//
// Exact coincidence of two particles: a channel with a core has V = +∞ there
// (zero weight); one without has v'(0)/0 finite and Δ = 0, so no force.  The
// batched gradient skips r = 0 as HfdTerm does.

// One row of a channel: R⁻¹ (a1 + a3 R⁻² + a5 R⁻⁴), R = √(r² + h²).
struct CompositePairRow {
    double h2 = 0.0;  // h², the squared height difference
    double a1 = 0.0;
    double a3 = 0.0;
    double a5 = 0.0;
};

// The interaction v_ab(r) of one pair of groups (a = b: a group with itself).
struct CompositePairChannel {
    ParticleGroup a;
    ParticleGroup b;
    std::vector<CompositePairRow> rows;
};

// A constituent of a rigid composite: charge q at absolute height z.
struct PointCharge {
    double charge = 0.0;
    double height = 0.0;
};

// The rigid-charge channel of the header between groups a and b: one row per
// distinct |z_i − z_j| (rows merged), a1 = Σ q_i q_j / ε.  Heights closer than
// 1e−12 (1 + max |z|) count as equal, so a rounding residue cannot turn a
// same-height pair into a deep finite well.  Throws on a non-finite input, ε not
// positive, a group with no constituents or not neutral (|Σ q| > 1e−12 Σ |q|),
// and an attractive core: R_ab = Σ_{same height} q_i q_j / ε < 0 (opposite
// charges of a and b at the same height, a rearrangement of carriers rather than
// an interaction between composites).  `label` names the term in the messages.
[[nodiscard]] CompositePairChannel rigid_charge_channel(const ParticleGroup& a,
                                                        std::span<const PointCharge> charges_a,
                                                        const ParticleGroup& b,
                                                        std::span<const PointCharge> charges_b,
                                                        double epsilon, const std::string& label);

// The point-dipole channel of the header: one row h = |z_a − z_b| (snapped to 0
// below 1e−12 (1 + max |z|)), a3 = C, a5 = −3 C h², C = p_a p_b / ε; no row when
// C = 0.  Throws on a non-finite input, ε not positive, and antiparallel dipoles
// in one plane (h = 0, C < 0: an attractive 1/r³ core, no ground state).
[[nodiscard]] CompositePairChannel point_dipole_channel(const ParticleGroup& a, double dipole_a,
                                                        double height_a, const ParticleGroup& b,
                                                        double dipole_b, double height_b,
                                                        double epsilon, const std::string& label);

class CompositePairTerm : public HamiltonianComponent {
public:
    // `name` is the configuration type (rigid_charges, point_dipoles).  Rows of
    // a channel with equal h² are merged and all-zero rows dropped.  Throws on
    // a cell that is not 2-D, two channels for the same pair of groups, a
    // non-finite coefficient or a negative h², an attractive core (the most
    // singular coefficient of the h = 0 row negative), and, in a periodic
    // cell, a channel with Σ_k a1_k ≠ 0 (a 1/r tail whose image sum diverges).
    CompositePairTerm(std::string name, std::vector<CompositePairChannel> channels,
                      const SimulationCell& cell);

    std::string name() const override { return name_; }

    bool is_translation_invariant() const noexcept override { return true; }

    void evaluate_potential(const ParticleBatch& batch, std::span<double> v_out,
                            std::size_t w_begin = 0,
                            std::size_t w_end = npos) const override;

    // O(N): the changed pairs of particle p at configuration k, every channel.
    double delta_potential_particle(ParticleBatch& configs, std::size_t p, std::size_t k,
                                    std::span<const double> proposed,
                                    std::span<double> scratch) const override;

    // a1 of the channel's h = 0 row when that row is a pure 1/r pole, else 0.
    double coulomb_cusp_residue(const ParticleGroup& a,
                                const ParticleGroup& b) const override;

    // {a5, 5} or {a3, 3} of the channel's h = 0 row (the most singular), else {}.
    PowerLawCore power_law_core(const ParticleGroup& a,
                                const ParticleGroup& b) const override;

    [[nodiscard]] std::unique_ptr<HamiltonianComponent> clone() const override {
        return std::make_unique<CompositePairTerm>(*this);
    }

    // The continuum tail E_tail added to every configuration's V (0 when open).
    [[nodiscard]] double tail_energy() const noexcept { return tail_; }

    // The channels after merging, in construction order.
    [[nodiscard]] const std::vector<CompositePairChannel>& channels() const noexcept {
        return channels_;
    }

    // v(r), v'(r)/r and the radial tail f(ρ) of the header for one channel (the
    // tests' handle on the formulas).
    [[nodiscard]] double pair_value(std::size_t channel, double r) const noexcept;
    [[nodiscard]] double slope_over_r(std::size_t channel, double r) const noexcept;
    [[nodiscard]] double radial_tail(std::size_t channel, double rho) const noexcept;

    // Σ_j v(r) over the counted partners of every channel that holds p, plus
    // the tail change: c (n + ½) for a channel of p's group with itself and
    // c n_b against another group, c = T / A, n the counted partners.
    bool supports_bead_energy() const noexcept override { return true; }
    double bead_energy(const ParticleBatch&, std::size_t, std::size_t,
                       std::span<const double>, std::size_t, std::size_t) const override;

    // The tail, a constant of N, has no gradient.
    bool supports_configuration_gradient() const noexcept override { return true; }
    void configuration_gradient(const ParticleBatch&, std::size_t, std::size_t, std::size_t,
                                std::size_t, std::span<double>) const override;
    void bead_gradient(const ParticleBatch&, std::size_t, std::size_t, std::span<const double>,
                       std::size_t, std::size_t, std::span<double>,
                       std::span<double>) const override;

    // Batched over [w_begin, w_end): out[(i*dim + d)*nw + w] += ∂V/∂r_{i,d}.
    // out [np * dim * nw], accumulated.  O(N²) per configuration.
    bool supports_potential_gradient() const noexcept override { return true; }
    bool supports_periodic_virial(const SimulationCell& cell,
                                  std::size_t np) const noexcept override;
    [[nodiscard]] std::unique_ptr<PotentialGradientWorkspace>
    make_potential_gradient_workspace(const ParticleBatch&) const override;
    void evaluate_potential_gradient(const ParticleBatch&, std::span<double>,
                                     PotentialGradientWorkspace&, std::size_t = 0,
                                     std::size_t = npos) const override;

private:
    // The channel coupling (a, b) in either order, or channels_.size().
    [[nodiscard]] std::size_t channel_of(const ParticleGroup& a,
                                         const ParticleGroup& b) const noexcept;
    [[nodiscard]] bool groups_fit(std::size_t np) const noexcept;

    std::string name_;
    std::vector<CompositePairChannel> channels_;
    std::vector<double> tail_pair_density_;  // [channel] c = T / A: E_tail = c × pairs
    double tail_ = 0.0;
};

}  // namespace alea
