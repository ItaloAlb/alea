// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "orbital_set.h"
#include "pair_orbital.h"
#include "wavefunction_component.h"
#include "../population/particle_group.h"

namespace alea {

// Pairing (geminal) determinant: one determinant per block of a row group and
// a column group,
//
//   ψ = Π_b det D_b,   (D_b)_{ac} = φ(r_a − r_c),
//
// with r_a a particle of the block's row group and r_c one of its column
// group (López Ríos, Perali, Needs & Neilson, PRL 120, 177701 (2018), Eq. S2;
// for e–h: rows e↑, columns h↓, and a second block e↓, h↑).  All blocks share
// one pair orbital φ (pair_orbital.h).  det D_b is antisymmetric under the
// exchange of two row particles (two rows) or two column particles (two
// columns), so a fully polarized row or column group needs the P-wave cusp
// from the Jastrow factor; φ itself is cuspless.
//
// A block with more row than column particles (an N+½ system, Eq. S4) is
// completed by single-particle orbitals χ_o of the row particles in extra
// columns, (D)_{a, N_c + o} = χ_o(r_a); with more column particles, extra rows
// χ_o(r_c).  The extra orbitals carry no parameters.
//
// Derivatives, for a move of row particle a (one row of D changes) or column
// particle c (one column changes), with A = D⁻¹ and ∂ log det/∂D_{ac} = A_{ca}:
//   ratio                R = Σ_c A_{ca} v_c            (row)  /  Σ_a A_{ca} u_a  (column)
//   ∂_d log|ψ| (row a)    = Σ_c A_{ca} ∂_d D_{ac}
//   ∂_d log|ψ| (column c) = Σ_a A_{ca} ∂_{c,d} D_{ac},  ∂_{c,d} φ(r_a − r_c) = −∂_d φ
//   ∂²_d log|ψ|           = Σ A ∂²_d D − (∂_d log|ψ|)²
// and the proposal's values use the updated inverse line A′ = A/R.  Accepted
// moves update A by Sherman–Morrison (row: A′ = A − (A e_a) wᵀ/R with
// wᵀ = (v − d_a)ᵀ A; column: A′ = A − z (e_cᵀ A)/R with z = A (u − d^c)),
// rebuilt by LU every 64 updates, on |R| < 1e-5, or on a non-finite ratio.
//
// A move ratio can be negative: its sign goes into batch.phase_diffs() as π,
// and the DMC fixed-node gate rejects the node crossing (is_nodal()).
//
// Storage is walker-major (one contiguous matrix per walker): the work per
// move is dense O(n²) linear algebra on that walker's matrix, as in the large
// blocks of SlaterDeterminant.  Per walker: D, A (n² each), ∂D and ∂²D
// (n²·dim each) per block, and cos/sin(k·r) of every block particle for the
// cosine part of φ.
//
// ── Localized pair orbital (optional) ──────────────────────────────────────
// With a Localization the entry is a two-argument orbital,
//
//   Φ(e, h) = φ(e − h) B(e, h),   B(e, h) = ε + Σ_I a_I(e) b_I(h),
//   a_I(e) = exp(−α_e |e − R_I|²),   b_I(h) = exp(−α_h |h − R_I|²),
//
// over the M_b sites R_I of the block, differences folded to the minimum
// image.  Limits: ε = 0, φ = const, N = M gives det[A Bᵀ] = det A det B
// (Cauchy–Binet), the crystal of two Gaussian Slater determinants on the same
// sites; N < M at ε = 0 is a sum over N-site subsets (delocalized vacancies);
// N > M at ε = 0 puts two pairs on one site: for a constant (or separable) φ
// the matrix has rank ≤ M and vanishes, a general φ keeps full rank, and ε is
// given a floor > 0 there anyway; ε → ∞ gives ε^N det φ, the plain pairing
// determinant.  Completing the square, a_I b_I localizes the pair centre of
// mass (α_e e + α_h h)/(α_e + α_h) on R_I.
//
// Unpaired orbitals combine with the site factor as with φ alone: with K more
// row particles (e.g. electrons) than column particles the block is
// det[Φ(e_i, h_j) | χ_k(e_i)] (extra matrix columns), with K more column
// particles det[Φ; χ_k(h_j)] (extra matrix rows).  The χ_k depend on no
// parameter, so their entries are constants in α_e, α_h, ε and φ; an extra
// matrix row χ_k(h_j) is its column particle's own function, so its
// derivatives sit in gc_/lc_.  The number of pairs, min(N_rows, N_columns),
// is the one compared with M.
//
// Spatial derivatives, per direction d (row e, column h; ∂ of φ is wrt Δ):
//   ∂_e Φ = ∂φ B + φ B_e,          ∂²_e Φ = ∂²φ B + 2 ∂φ B_e + φ B_ee,
//   ∂_h Φ = −∂φ B + φ B_h,         ∂²_h Φ = ∂²φ B − 2 ∂φ B_h + φ B_hh,
//   B_e = Σ ∂a_I b_I,  B_ee = Σ ∂²a_I b_I,  B_h = Σ a_I ∂b_I,  B_hh = Σ a_I ∂²b_I,
//   ∂_d a = −2α x_d a,  ∂²_d a = (4α² x_d² − 2α) a,  x = e − R_I folded.
// Since ∂_h Φ ≠ −∂_e Φ, the column derivatives are stored separately
// (gc_, lc_) instead of the row-owner sign of the plain determinant.
// Parameter derivatives: ∂Φ/∂θ_φ = (∂φ/∂θ_φ) B, ∂Φ/∂ε = φ, and
//   ∂Φ/∂α_e = φ Σ c_I b_I,   c_I = −|x_I|² a_I,
//   ∂_d c = −2 x_d a + 2α |x|² x_d a,
//   ∂²_d c = −2a + 8α x_d² a + |x|² (2α − 4α² x_d²) a,
// (α_h alike with the column), each spread over ∂_e, ∂²_e, ∂_h, ∂²_h by the
// same product rule with B replaced by its derivative.
// The minimum-image fold neglects images down to exp(−α R_ws²) of the peak;
// widths with more than kMaxSiteTail there are refused (an optimizer step is
// clamped there through Parameter::lower_bound), so the condensate limit is
// reached through ε, not α → 0.
class PairingDeterminant final : public WavefunctionComponent {
public:
    struct Block {
        ParticleGroup               rows;
        ParticleGroup               columns;
        std::unique_ptr<OrbitalSet> unpaired;   // |N_rows − N_columns| orbitals, or null
    };

    // Sites of the localized orbital, one list per block.
    struct Localization {
        std::vector<std::vector<double>> sites;   // [block][M_b * dim] site R_I at [I*dim + d]
        double fold_radius = 0.0;                 // R_ws of the periodic cell (0: open)
    };

    // Largest neglected minimum-image tail exp(−α R_ws²) of a site Gaussian,
    // the tolerance of NosanowJastrow::kMaxFoldedTail.
    static constexpr double kMaxSiteTail = 1e-6;

    // params: [p_0 … p_{S−1}, c_0, c_2 … c_M, L] of `orbital`, then
    // [α_e, α_h, ε] with a Localization.  Throws std::invalid_argument when a
    // block is unbalanced without the matching unpaired orbitals, a group
    // appears in two blocks, the parameter count does not match, or a
    // localized block has no sites, or more pairs than sites with ε that may
    // reach 0.
    PairingDeterminant(PairOrbital orbital, std::vector<Block> blocks,
                       std::vector<Parameter> params,
                       std::optional<Localization> localization = std::nullopt);
    PairingDeterminant(const PairingDeterminant& other);
    PairingDeterminant& operator=(const PairingDeterminant&) = delete;

    std::string name() const override { return "pairing_determinant"; }

    void prepare(std::size_t nw, std::size_t np, std::size_t dim) override;
    void permute_caches(std::span<const std::size_t> src) override;

    void evaluate_batch(WalkerSet& batch) override;
    void ratio_batch(WalkerSet& batch, std::size_t p, std::size_t w_begin = 0,
                     std::size_t w_end = npos) override;
    void apply_move_batch(WalkerSet& batch, std::size_t p, std::span<const bool> accept,
                          std::size_t w_begin = 0, std::size_t w_end = npos) override;

    [[nodiscard]] std::unique_ptr<WavefunctionComponent> clone() const override {
        return std::make_unique<PairingDeterminant>(*this);
    }

    [[nodiscard]] bool is_nodal() const override { return true; }

    // A row particle r and a column particle c of one block, shifted by the
    // same s: D changes by a row and a column, D″ = D + e_r xᵀ + y e_cᵀ.  x⁰,
    // y⁰ are the changes of the full row and column when each particle moves
    // alone (corner included, at the other particle's old position), and κ is
    // the true change of the corner, Φ(r_r + s, r_c + s) − D_rc.  Giving the
    // corner to x, x = x⁰ − x̃_c e_c with x̃_c = x⁰_c − κ, and y = y⁰ − y⁰_r e_r.
    // By the matrix determinant lemma, with A = D⁻¹ (A[c][a] = (D⁻¹)_{ca}),
    //   det D″/det D = (1 + xᵀA e_r)(1 + e_cᵀA y) − (xᵀA y)(e_cᵀA e_r),
    //   xᵀA e_r = (R_r − 1) − x̃_c A_cr,   e_cᵀA y = (R_c − 1) − y⁰_r A_cr,
    //   xᵀA y = (x⁰ᵀA)·y⁰ − y⁰_r (R_r − 1) − x̃_c (R_c − 1) + x̃_c y⁰_r A_cr,
    // R the one-particle ratios (Harville, Matrix Algebra From a Statistician's
    // Perspective (1997), Thm. 18.1.1).  For φ(r_r − r_c) the corner does not
    // change (κ = 0, x̃_c = x⁰_c); the site factor B changes it.  O(n²) per
    // particle, O(n) per pair (+ O(M + n_k) for κ when localized).
    // Particles in different blocks (or none) multiply their one-particle
    // ratios; two of the same side of one block are refused.
    [[nodiscard]] bool supports_shifted_pairs() const override { return true; }
    void shifted_pair_ratios_batch(const WalkerSet& batch, std::size_t a_first,
                                   std::size_t a_last, std::size_t b_first, std::size_t b_last,
                                   std::span<const double> shift, std::span<double> log_ratios,
                                   std::span<double> phases) override;

    std::span<Parameter>       parameters() override { return params_; }
    std::span<const Parameter> parameters() const override { return params_; }
    void rebuild() override;

    // Periodic cells: the polynomial cutoff must stay within the Wigner–Seitz
    // inradius, where the minimum image is the exact image sum.  The optimizer
    // clamps L there (Parameter::upper_bound) and rebuild() throws if anything
    // else takes it past (as DrummondJastrow::bound_cutoff).
    void bound_cutoff(double max_cutoff) noexcept {
        max_cutoff_ = max_cutoff;
        // [p, c, L] then [α_e, α_h, ε] when localized: L is the last orbital one.
        if (orbital_.has_polynomial()) params_[n_orbital_params_ - 1].upper_bound = max_cutoff;
    }

    [[nodiscard]] bool is_localized() const noexcept { return localized_; }

    // ∂ log|ψ|/∂θ = Σ_b Tr(A_b ∂D_b/∂θ).
    void compute_parameter_derivatives(const WalkerSet& batch,
                                       std::span<double> derivs) const override;
    [[nodiscard]] bool supports_parameter_gradient_derivatives() const override {
        return true;
    }
    // ∂_θ of the gradient and laplacian above, with ∂A = −A (∂D) A.
    bool compute_parameter_gradient_derivatives(const WalkerSet& batch,
                                                std::span<double> dgrad,
                                                std::span<double> dlap) const override;

    [[nodiscard]] std::size_t walker_state_bytes() const noexcept override;

    [[nodiscard]] const PairOrbital& orbital() const noexcept { return orbital_; }
    // log|det D_b| of walker w as tracked by the updates (tests, diagnostics).
    [[nodiscard]] double block_log(std::size_t b, std::size_t w) const noexcept {
        return log_[b][w];
    }
    // Inverse A_b = D_b⁻¹ of walker w, row-major [n * n] (tests, diagnostics).
    [[nodiscard]] std::span<const double> inverse(std::size_t b, std::size_t w) const noexcept {
        return {a_[b].data() + mat(b, w), shape_[b].n * shape_[b].n};
    }
    // Committed matrix D_b of walker w, row-major [n * n] (tests, diagnostics).
    [[nodiscard]] std::span<const double> matrix(std::size_t b, std::size_t w) const noexcept {
        return {d_[b].data() + mat(b, w), shape_[b].n * shape_[b].n};
    }
    [[nodiscard]] std::size_t n_blocks() const noexcept { return blocks_.size(); }
    [[nodiscard]] const Block& block(std::size_t b) const noexcept { return blocks_[b]; }

private:
    struct Shape {
        std::size_t n_rows = 0, n_columns = 0, n = 0;  // n = max(n_rows, n_columns)
        bool extra_columns = false;   // n_rows > n_columns: χ_o(r_a) in columns
        bool extra_rows    = false;   // n_columns > n_rows: χ_o(r_c) in rows
    };
    struct Location {
        std::size_t block = npos;
        bool        row = true;      // row particle (else column)
        std::size_t line = 0;        // its row (or column) index
    };

    [[nodiscard]] Location locate(std::size_t p) const noexcept;

    // φ at one entry: value, ∂_d φ(Δ) and ∂²_d φ(Δ), Δ = x_row − x_col folded
    // to the minimum image.  cos/sin tables of both particles, [n_k] each.
    void entry(const SimulationCell& cell, const double* x_row, const double* x_col,
               const double* cos_row, const double* sin_row, const double* cos_col,
               const double* sin_col, double& value, double* grad, double* lap) const;

    // cos/sin(k_i·x) for every half-space k_i of the orbital.
    void trig(const double* x, double* c, double* s) const noexcept;

    // ── Localized orbital ──
    // Site sums of one entry: B and its derivatives wrt the row (e) and the
    // column (h) particle, per direction.
    struct SiteSums {
        double b = 0.0;
        double be[3] = {0.0, 0.0, 0.0}, bee[3] = {0.0, 0.0, 0.0};
        double bh[3] = {0.0, 0.0, 0.0}, bhh[3] = {0.0, 0.0, 0.0};
    };
    // Gaussians of one particle at x against the M sites of block b, layout
    // v [M], g and l [dim * M] (direction d at d*M + I).  With cv/cg/cl, also
    // c_I = ∂a_I/∂α = −|x_I|² a_I and its spatial derivatives.  g, l, cv,
    // cg, cl may be null.
    void site_gaussians(const SimulationCell& cell, std::size_t b, const double* x,
                        double alpha, double* v, double* g, double* l, double* cv,
                        double* cg, double* cl) const;
    // Σ over the M sites: B = eps + Σ r_v s_v, B_e = Σ r_g s_v, B_ee = Σ r_l s_v,
    // B_h = Σ r_v s_g, B_hh = Σ r_v s_l (r: row arrays, s: column arrays;
    // null derivative arrays leave their sums at 0).
    [[nodiscard]] SiteSums site_sums(std::size_t M, double eps, const double* r_v,
                                     const double* r_g, const double* r_l, const double* s_v,
                                     const double* s_g, const double* s_l) const noexcept;
    // Φ = f B and its row/column derivatives from f, ∂f, ∂²f (wrt Δ) and B's
    // sums; any output pointer may be null.
    void combine(double f, const double* df, const double* d2f, const SiteSums& s,
                 double* value, double* grad_e, double* lap_e, double* grad_h,
                 double* lap_h) const noexcept;
    // Committed site values of particle `slot` of block b (rows first, then
    // columns), walker w: [M_b].
    [[nodiscard]] double* site_values(std::size_t b, std::size_t w, std::size_t slot) noexcept {
        return site_v_[b].data() + (w * (shape_[b].n_rows + shape_[b].n_columns) + slot) *
                                       n_sites_[b];
    }
    [[nodiscard]] const double* site_values(std::size_t b, std::size_t w,
                                            std::size_t slot) const noexcept {
        return site_v_[b].data() + (w * (shape_[b].n_rows + shape_[b].n_columns) + slot) *
                                       n_sites_[b];
    }
    // Σ_I w_I ∂_d s_I and Σ_I w_I ∂²_d s_I for the Gaussians s_I of a particle
    // at x with width alpha, from its committed values s_v (no exp): the
    // other side of an entry after a move.
    void weighted_site_derivatives(const SimulationCell& cell, std::size_t b, const double* x,
                                   double alpha, const double* s_v, const double* weight,
                                   double* grad, double* lap) const;
    [[nodiscard]] double alpha_e() const noexcept { return params_[n_orbital_params_].value; }
    [[nodiscard]] double alpha_h() const noexcept { return params_[n_orbital_params_ + 1].value; }
    [[nodiscard]] double epsilon() const noexcept { return params_[n_orbital_params_ + 2].value; }

    // Pivoted LU of D_b for walker w into A_b; returns log|det D_b|.
    double rebuild_inverse(std::size_t b, std::size_t w);

    // ∇ and ∂² log|det D_b| of every particle of block b for walker w, into
    // grad_c_/lap_c_; with `totals`, the change also goes into the batch
    // totals of every particle except `moved` (apply_move overwrites its own).
    void block_derivatives(WalkerSet& batch, std::size_t b, std::size_t w, bool totals,
                           std::size_t moved);

    void size_state(std::size_t nw, std::size_t np, std::size_t dim);
    void size_pending();

    // Localized, accepted move of row (or column) particle `line` of block b,
    // walker w: the partners' derivatives of its new line and the committed
    // Gaussians (see the .cpp).
    void localized_line_update(const WalkerSet& batch, std::size_t b, std::size_t w, bool row,
                               std::size_t line);
    // compute_parameter_gradient_derivatives of the localized orbital.
    void localized_parameter_gradient_derivatives(const WalkerSet& batch,
                                                  std::span<double> dgrad,
                                                  std::span<double> dlap) const;

    // Per-walker offsets.
    [[nodiscard]] std::size_t mat(std::size_t b, std::size_t w) const noexcept {
        return w * shape_[b].n * shape_[b].n;
    }

    PairOrbital            orbital_;
    std::vector<Block>     blocks_;
    std::vector<Shape>     shape_;
    std::vector<Parameter> params_;
    std::size_t            n_orbital_params_ = 0;   // [p, c, L]; [α_e, α_h, ε] follow
    double max_cutoff_ = std::numeric_limits<double>::infinity();

    // Localization (all empty when not localized).
    bool                             localized_ = false;
    std::vector<std::vector<double>> sites_;     // [block][M_b * dim]
    std::vector<std::size_t>         n_sites_;   // [block] M_b
    std::size_t                      m_max_ = 0;
    double                           fold_radius_ = 0.0;
    // Smallest width: −ln(kMaxSiteTail)/R_ws² under PBC, 0 in an open cell.
    double                           alpha_floor_ = 0.0;

    std::size_t nw_ = 0, np_ = 0, dim_ = 0, n_max_ = 0, n_k_ = 0, n_slots_ = 0;
    std::vector<std::size_t> slot_;   // [np] cos/sin table slot of particle, or npos

    // Committed state, per block.
    std::vector<std::vector<double>> d_;      // [nw * n * n]        D[a][c]
    std::vector<std::vector<double>> a_;      // [nw * n * n]        A = D⁻¹
    std::vector<std::vector<double>> g_;      // [nw * n * n * dim]  ∂_d D[a][c] (row-owner sign)
    std::vector<std::vector<double>> l_;      // [nw * n * n * dim]  ∂²_d D[a][c]
    std::vector<std::vector<double>> log_;    // [nw]                log|det D_b|
    std::vector<std::vector<int>>    updates_;// [nw]                Sherman–Morrison count
    std::vector<double> cos_, sin_;           // [nw * n_slots * n_k]
    // Localized only, per block:
    std::vector<std::vector<double>> gc_;     // [nw * n * n * dim]  ∂_d D[a][c] wrt column c
    std::vector<std::vector<double>> lc_;     // [nw * n * n * dim]  ∂²_d D[a][c] wrt column c
    std::vector<std::vector<double>> site_v_; // [nw * (n_rows + n_cols) * M]  a_I of rows, b_I of columns

    // Pending proposal (one moving particle), per walker.
    std::vector<double> pend_v_;     // [nw * n_max]        new line values
    std::vector<double> pend_g_;     // [nw * n_max * dim]  ∂ wrt the moving particle
    std::vector<double> pend_l_;     // [nw * n_max * dim]
    std::vector<double> pend_r_;     // [nw]                ratio R
    std::vector<double> pend_scale_; // [nw]                Σ |A_line v|, for the cancellation test
    std::vector<double> pend_cos_, pend_sin_;   // [nw * n_k]
    std::vector<double> work_;       // [nw * n_max]        Sherman–Morrison vector
    std::vector<double> line_;       // [nw * n_max]        copy of the old inverse line

    // Localized proposal, per walker: the moving particle's Gaussians and, per
    // entry of its line, φ, ∂φ, ∂²φ and B (apply_move needs them for the other
    // side's derivatives).
    std::vector<double> pend_site_v_;   // [nw * M_max]
    std::vector<double> pend_site_g_;   // [nw * dim * M_max]
    std::vector<double> pend_site_l_;   // [nw * dim * M_max]
    std::vector<double> pend_phi_;      // [nw * n_max]
    std::vector<double> pend_dphi_;     // [nw * n_max * dim]
    std::vector<double> pend_d2phi_;    // [nw * n_max * dim]
    std::vector<double> pend_b_;        // [nw * n_max]
    // evaluate_batch scratch (one walker at a time): Gaussians and their
    // derivatives of every particle of a block, [(n_rows + n_cols) * (1 + 2 dim) * M_max].
    std::vector<double> eval_site_;

    // Unpaired-orbital scratch at one particle, walker-fastest (OrbitalSet layout).
    std::vector<double> unp_v_, unp_g_, unp_l_;

    // shifted_pair_ratios_batch, per moved particle t (a, then b); they grow
    // to the largest request (an estimator call, not a sweep).
    std::vector<double> shift_pos_;     // [dim * nw]                shifted position
    std::vector<double> shift_delta_;   // [(t * nw + w) * n_max]    new line − old line
    std::vector<double> shift_xa_;      // [(t * nw + w) * n_max]    x⁰ᵀA (row particles)
    std::vector<double> shift_ratio_;   // [t * nw + w]              one-particle ratio R
    std::vector<double> shift_site_;    // [(t * nw + w) * M_max]    Gaussians at r + s (localized)
};

}  // namespace alea
