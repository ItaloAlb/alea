// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "wavefunction/pairing_determinant.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/Dense>

#include "population/simulation_cell.h"
#include "population/walker_set.h"

namespace alea {

namespace {

constexpr double kPi       = 3.14159265358979323846;
constexpr double kDetFloor = 1e-300;   // log(0) guard for a walker on a node
constexpr int    kRebuildEvery = 64;   // Sherman–Morrison updates between LU rebuilds

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

}  // namespace

PairingDeterminant::PairingDeterminant(PairOrbital orbital, std::vector<Block> blocks,
                                       std::vector<Parameter> params,
                                       std::optional<Localization> localization)
    : orbital_(std::move(orbital)), blocks_(std::move(blocks)), params_(std::move(params)) {
    if (blocks_.empty()) throw std::invalid_argument("pairing determinant: no block");
    n_orbital_params_ = orbital_.n_stars() + orbital_.n_poly_params();
    const std::size_t n_par = n_orbital_params_ + (localization ? 3 : 0);
    if (params_.size() != n_par)
        throw std::invalid_argument("pairing determinant: " + std::to_string(params_.size()) +
                                    " parameters for an orbital that has " +
                                    std::to_string(n_par));
    std::vector<const ParticleGroup*> seen;
    for (const Block& blk : blocks_) {
        Shape s;
        s.n_rows = blk.rows.size();
        s.n_columns = blk.columns.size();
        s.n = std::max(s.n_rows, s.n_columns);
        s.extra_columns = s.n_rows > s.n_columns;
        s.extra_rows = s.n_columns > s.n_rows;
        const std::size_t extra = s.n - std::min(s.n_rows, s.n_columns);
        const std::size_t given = blk.unpaired ? blk.unpaired->size() : 0;
        if (given != extra)
            throw std::invalid_argument(
                "pairing determinant: block (" + blk.rows.name + ", " + blk.columns.name +
                ") has " + std::to_string(s.n_rows) + " rows and " +
                std::to_string(s.n_columns) + " columns, so it needs " +
                std::to_string(extra) + " unpaired orbitals, got " + std::to_string(given));
        if (s.n == 0) throw std::invalid_argument("pairing determinant: empty block");
        for (const ParticleGroup* g : {&blk.rows, &blk.columns}) {
            for (const ParticleGroup* o : seen)
                if (g->first < o->last && o->first < g->last)
                    throw std::invalid_argument("pairing determinant: group '" + g->name +
                                                "' appears in two places");
            seen.push_back(g);
        }
        shape_.push_back(s);
    }

    if (localization) {
        const std::size_t dim = orbital_.dim();
        if (localization->sites.size() != blocks_.size())
            throw std::invalid_argument("pairing determinant: " +
                                        std::to_string(localization->sites.size()) +
                                        " site lists for " + std::to_string(blocks_.size()) +
                                        " blocks");
        localized_ = true;
        sites_ = std::move(localization->sites);
        fold_radius_ = localization->fold_radius;
        Parameter& alpha_row = params_[n_orbital_params_];
        Parameter& alpha_col = params_[n_orbital_params_ + 1];
        Parameter& eps = params_[n_orbital_params_ + 2];
        // α > 0 always (multiplicative steps); under PBC the fold is exact up
        // to exp(−α R_ws²) ≤ kMaxSiteTail, so an optimizer step is clamped
        // there.  ε ≥ 0 always: a negative weight would put a node into B.
        if (fold_radius_ > 0.0)
            alpha_floor_ = -std::log(kMaxSiteTail) / (fold_radius_ * fold_radius_);
        for (Parameter* a : {&alpha_row, &alpha_col}) {
            a->sign_locked = true;
            a->lower_bound = std::max(a->lower_bound, alpha_floor_);
        }
        eps.sign_locked = false;
        eps.lower_bound = std::max(eps.lower_bound, 0.0);
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const Block& blk = blocks_[b];
            const std::string label =
                "pairing determinant: localized block (" + blk.rows.name + ", " +
                blk.columns.name + ")";
            if (sites_[b].empty() || sites_[b].size() % dim != 0)
                throw std::invalid_argument(label + " needs a list of sites");
            const std::size_t M = sites_[b].size() / dim;
            n_sites_.push_back(M);
            m_max_ = std::max(m_max_, M);
            // More pairs than sites at ε = 0 puts two pairs on one site.  For a
            // constant (or separable) φ the pair block is A Bᵀ of rank ≤ M and
            // its determinant vanishes identically; a general φ keeps full rank,
            // but ε still gets a floor > 0 so that limit is never reached.
            const std::size_t pairs = std::min(shape_[b].n_rows, shape_[b].n_columns);
            const bool eps_can_vanish = eps.is_fixed ? !(eps.value > 0.0) : !(eps.lower_bound > 0.0);
            if (pairs > M && eps_can_vanish)
                throw std::invalid_argument(
                    label + " has " + std::to_string(pairs) + " pairs on " + std::to_string(M) +
                    " sites; at epsilon = 0 two pairs then share a site, and for a constant "
                    "or separable pair orbital the determinant vanishes identically (rank <= "
                    "number of sites), so epsilon needs a floor > 0 (epsilon_min)");
        }
    }
    rebuild();
}

PairingDeterminant::PairingDeterminant(const PairingDeterminant& o)
    : WavefunctionComponent(o), orbital_(o.orbital_), shape_(o.shape_), params_(o.params_),
      n_orbital_params_(o.n_orbital_params_), max_cutoff_(o.max_cutoff_),
      localized_(o.localized_), sites_(o.sites_), n_sites_(o.n_sites_), m_max_(o.m_max_),
      fold_radius_(o.fold_radius_), alpha_floor_(o.alpha_floor_), nw_(o.nw_), np_(o.np_), dim_(o.dim_), n_max_(o.n_max_),
      n_k_(o.n_k_), n_slots_(o.n_slots_), slot_(o.slot_), d_(o.d_), a_(o.a_), g_(o.g_),
      l_(o.l_), log_(o.log_), updates_(o.updates_), cos_(o.cos_), sin_(o.sin_),
      gc_(o.gc_), lc_(o.lc_), site_v_(o.site_v_),
      pend_v_(o.pend_v_), pend_g_(o.pend_g_), pend_l_(o.pend_l_), pend_r_(o.pend_r_), pend_scale_(o.pend_scale_),
      pend_cos_(o.pend_cos_), pend_sin_(o.pend_sin_), work_(o.work_), line_(o.line_),
      pend_site_v_(o.pend_site_v_), pend_site_g_(o.pend_site_g_), pend_site_l_(o.pend_site_l_),
      pend_phi_(o.pend_phi_), pend_dphi_(o.pend_dphi_), pend_d2phi_(o.pend_d2phi_),
      pend_b_(o.pend_b_), eval_site_(o.eval_site_),
      unp_v_(o.unp_v_), unp_g_(o.unp_g_), unp_l_(o.unp_l_) {
    blocks_.reserve(o.blocks_.size());
    for (const Block& b : o.blocks_)
        blocks_.push_back({b.rows, b.columns, b.unpaired ? b.unpaired->clone() : nullptr});
}

void PairingDeterminant::rebuild() {
    if (localized_) {
        // An optimizer step, not a config error: reported like the cutoff
        // refusal below (the bounds keep the optimizer itself inside).
        for (std::size_t k = 0; k < 2; ++k) {
            const Parameter& a = params_[n_orbital_params_ + k];
            if (!(std::isfinite(a.value) && a.value > 0.0))
                throw std::runtime_error("pairing determinant: " + a.name +
                                         " must be finite and > 0; got " +
                                         std::to_string(a.value));
            // Compared with the floor itself, not with exp(−α R²) > tol: an
            // optimizer step clamped exactly onto the floor must pass, and the
            // exponential of the floor rounds to either side of tol.
            if (a.value < alpha_floor_) {
                const double tail = std::exp(-a.value * fold_radius_ * fold_radius_);
                throw std::runtime_error(
                    "pairing determinant: " + a.name + " = " + std::to_string(a.value) +
                    " leaves exp(-alpha R_WS^2) = " + std::to_string(tail) +
                    " of a site Gaussian at the Wigner-Seitz boundary (R_WS = " +
                    std::to_string(fold_radius_) + "), where its minimum image "
                    "flips; at most " + std::to_string(kMaxSiteTail) + " is accepted.  "
                    "Localize more (larger alpha) or use a larger cell.");
            }
        }
        const Parameter& eps = params_[n_orbital_params_ + 2];
        if (!(std::isfinite(eps.value) && eps.value >= 0.0))
            throw std::runtime_error("pairing determinant: epsilon must be finite and >= 0; got " +
                                     std::to_string(eps.value));
        for (std::size_t b = 0; b < blocks_.size(); ++b)
            if (std::min(shape_[b].n_rows, shape_[b].n_columns) > n_sites_[b] && !(eps.value > 0.0))
                throw std::runtime_error("pairing determinant: epsilon = 0 with more pairs than "
                                         "sites (two pairs on one site) is refused; for a "
                                         "constant or separable pair orbital the determinant "
                                         "vanishes identically there");
    }
    const std::size_t S = orbital_.n_stars();
    std::vector<double> p(S), c;
    for (std::size_t s = 0; s < S; ++s) p[s] = params_[s].value;
    double L = 0.0;
    if (orbital_.has_polynomial()) {
        const std::size_t M = static_cast<std::size_t>(orbital_.poly_order());
        for (std::size_t j = 0; j < M; ++j) c.push_back(params_[S + j].value);
        L = params_[S + M].value;
        if (L > max_cutoff_)
            throw std::runtime_error(
                "pairing determinant: cutoff L = " + std::to_string(L) +
                " exceeds the Wigner-Seitz inradius " + std::to_string(max_cutoff_) +
                "; beyond it the minimum image no longer sums every periodic image.");
    }
    orbital_.set(p, c, L);
}

PairingDeterminant::Location PairingDeterminant::locate(std::size_t p) const noexcept {
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        if (blocks_[b].rows.contains(p)) return {b, true, p - blocks_[b].rows.first};
        if (blocks_[b].columns.contains(p)) return {b, false, p - blocks_[b].columns.first};
    }
    return {};
}

void PairingDeterminant::trig(const double* x, double* c, double* s) const noexcept {
    for (std::size_t i = 0; i < n_k_; ++i) {
        const double* k = orbital_.k(i);
        double phase = 0.0;
        for (std::size_t d = 0; d < dim_; ++d) phase += k[d] * x[d];
        c[i] = std::cos(phase);
        s[i] = std::sin(phase);
    }
}

void PairingDeterminant::site_gaussians(const SimulationCell& cell, std::size_t b,
                                        const double* x, double alpha, double* v, double* g,
                                        double* l, double* cv, double* cg, double* cl) const {
    // a = exp(−α|x|²), x = r − R_I folded:
    //   ∂_d a = −2α x_d a,  ∂²_d a = (4α² x_d² − 2α) a;
    // c = ∂a/∂α = −|x|² a,
    //   ∂_d c = −2 x_d a + 2α |x|² x_d a,
    //   ∂²_d c = −2a + 8α x_d² a + |x|² (2α − 4α² x_d²) a.
    const std::size_t M = n_sites_[b], dim = dim_;
    const double* R = sites_[b].data();
    const bool periodic = cell.is_periodic();
    double del[3] = {0.0, 0.0, 0.0};
    for (std::size_t I = 0; I < M; ++I) {
        for (std::size_t d = 0; d < dim; ++d) del[d] = x[d] - R[I * dim + d];
        if (periodic) cell.min_image(del);
        double r2 = 0.0;
        for (std::size_t d = 0; d < dim; ++d) r2 += del[d] * del[d];
        const double a = std::exp(-alpha * r2);
        v[I] = a;
        if (cv) cv[I] = -r2 * a;
        for (std::size_t d = 0; d < dim; ++d) {
            const double xd = del[d];
            if (g) g[d * M + I] = -2.0 * alpha * xd * a;
            if (l) l[d * M + I] = (4.0 * alpha * alpha * xd * xd - 2.0 * alpha) * a;
            if (cg) cg[d * M + I] = (-2.0 * xd + 2.0 * alpha * r2 * xd) * a;
            if (cl)
                cl[d * M + I] = (-2.0 + 8.0 * alpha * xd * xd +
                                 r2 * (2.0 * alpha - 4.0 * alpha * alpha * xd * xd)) * a;
        }
    }
}

void PairingDeterminant::weighted_site_derivatives(const SimulationCell& cell, std::size_t b,
                                                   const double* x, double alpha,
                                                   const double* s_v, const double* weight,
                                                   double* grad, double* lap) const {
    // Σ_I w_I ∂_d s_I and Σ_I w_I ∂²_d s_I, with ∂_d s = −2α x_d s and
    // ∂²_d s = (4α² x_d² − 2α) s from the stored s_I (no exp).
    const std::size_t M = n_sites_[b], dim = dim_;
    const double* R = sites_[b].data();
    const bool periodic = cell.is_periodic();
    for (std::size_t d = 0; d < dim; ++d) grad[d] = lap[d] = 0.0;
    double del[3] = {0.0, 0.0, 0.0};
    for (std::size_t I = 0; I < M; ++I) {
        const double ws = weight[I] * s_v[I];
        for (std::size_t d = 0; d < dim; ++d) del[d] = x[d] - R[I * dim + d];
        if (periodic) cell.min_image(del);
        for (std::size_t d = 0; d < dim; ++d) {
            grad[d] += -2.0 * alpha * del[d] * ws;
            lap[d]  += (4.0 * alpha * alpha * del[d] * del[d] - 2.0 * alpha) * ws;
        }
    }
}

PairingDeterminant::SiteSums PairingDeterminant::site_sums(
    std::size_t M, double eps, const double* r_v, const double* r_g, const double* r_l,
    const double* s_v, const double* s_g, const double* s_l) const noexcept {
    SiteSums s;
    double b = 0.0;
    for (std::size_t I = 0; I < M; ++I) b += r_v[I] * s_v[I];
    s.b = eps + b;
    for (std::size_t d = 0; d < dim_; ++d) {
        double be = 0.0, bee = 0.0, bh = 0.0, bhh = 0.0;
        if (r_g) for (std::size_t I = 0; I < M; ++I) be  += r_g[d * M + I] * s_v[I];
        if (r_l) for (std::size_t I = 0; I < M; ++I) bee += r_l[d * M + I] * s_v[I];
        if (s_g) for (std::size_t I = 0; I < M; ++I) bh  += r_v[I] * s_g[d * M + I];
        if (s_l) for (std::size_t I = 0; I < M; ++I) bhh += r_v[I] * s_l[d * M + I];
        s.be[d] = be;
        s.bee[d] = bee;
        s.bh[d] = bh;
        s.bhh[d] = bhh;
    }
    return s;
}

void PairingDeterminant::combine(double f, const double* df, const double* d2f,
                                 const SiteSums& s, double* value, double* grad_e,
                                 double* lap_e, double* grad_h, double* lap_h) const noexcept {
    // Φ = f B; f depends on Δ = e − h, so ∂_h f = −∂f and ∂²_h f = ∂²f.
    if (value) *value = f * s.b;
    for (std::size_t d = 0; d < dim_; ++d) {
        if (grad_e) grad_e[d] = df[d] * s.b + f * s.be[d];
        if (lap_e)  lap_e[d]  = d2f[d] * s.b + 2.0 * df[d] * s.be[d] + f * s.bee[d];
        if (grad_h) grad_h[d] = -df[d] * s.b + f * s.bh[d];
        if (lap_h)  lap_h[d]  = d2f[d] * s.b - 2.0 * df[d] * s.bh[d] + f * s.bhh[d];
    }
}

void PairingDeterminant::entry(const SimulationCell& cell, const double* x_row,
                               const double* x_col, const double* cos_row,
                               const double* sin_row, const double* cos_col,
                               const double* sin_col, double& value, double* grad,
                               double* lap) const {
    // Cosine part, factorized: cos(k·Δ) = c_r c_c + s_r s_c, sin(k·Δ) =
    // s_r c_c − c_r s_c.  Reciprocal vectors make it periodic, so Δ need not
    // be folded.  ∂_d cos(k·Δ) = −k_d sin(k·Δ), ∂²_d = −k_d² cos(k·Δ).
    value = 0.0;
    for (std::size_t d = 0; d < dim_; ++d) grad[d] = lap[d] = 0.0;
    for (std::size_t i = 0; i < n_k_; ++i) {
        const double w = orbital_.weight(i);
        const double ck = cos_row[i] * cos_col[i] + sin_row[i] * sin_col[i];
        const double sk = sin_row[i] * cos_col[i] - cos_row[i] * sin_col[i];
        const double* k = orbital_.k(i);
        value += w * ck;
        for (std::size_t d = 0; d < dim_; ++d) {
            grad[d] -= w * k[d] * sk;
            lap[d]  -= w * k[d] * k[d] * ck;
        }
    }
    if (!orbital_.has_polynomial()) return;
    // Polynomial part at the minimum image:
    //   ∂_d g(r) = g′ Δ_d/r,  ∂²_d g = g″ (Δ_d/r)² + (g′/r)(1 − (Δ_d/r)²).
    // At r = 0, g′(0) = 0 (no cusp) and every ∂²_d g = g″(0).
    double del[3] = {0.0, 0.0, 0.0};
    for (std::size_t d = 0; d < dim_; ++d) del[d] = x_row[d] - x_col[d];
    if (cell.is_periodic()) cell.min_image(del);
    double r2 = 0.0;
    for (std::size_t d = 0; d < dim_; ++d) r2 += del[d] * del[d];
    const double r = std::sqrt(r2);
    double g, dg, d2g;
    orbital_.radial(r, g, dg, d2g);
    value += g;
    if (r < 1e-12) {
        for (std::size_t d = 0; d < dim_; ++d) lap[d] += d2g;
        return;
    }
    const double inv_r = 1.0 / r;
    for (std::size_t d = 0; d < dim_; ++d) {
        const double u = del[d] * inv_r;
        grad[d] += dg * u;
        lap[d]  += d2g * u * u + dg * inv_r * (1.0 - u * u);
    }
}

void PairingDeterminant::size_state(std::size_t nw, std::size_t np, std::size_t dim) {
    nw_ = nw;
    np_ = np;
    dim_ = dim;
    n_k_ = orbital_.n_k();
    if (dim > 3) throw std::invalid_argument("pairing determinant: dim > 3");
    n_max_ = 0;
    for (const Shape& s : shape_) n_max_ = std::max(n_max_, s.n);
    slot_.assign(np, npos);
    n_slots_ = 0;
    for (const Block& blk : blocks_)
        for (const ParticleGroup* g : {&blk.rows, &blk.columns}) {
            if (g->last > np)
                throw std::invalid_argument("pairing determinant: group '" + g->name +
                                            "' lies beyond the batch's particles");
            for (std::size_t q = g->first; q < g->last; ++q) slot_[q] = n_slots_++;
        }
    const std::size_t B = blocks_.size();
    d_.resize(B); a_.resize(B); g_.resize(B); l_.resize(B); log_.resize(B); updates_.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
        const std::size_t n2 = shape_[b].n * shape_[b].n;
        d_[b].assign(nw * n2, 0.0);
        a_[b].assign(nw * n2, 0.0);
        g_[b].assign(nw * n2 * dim, 0.0);
        l_[b].assign(nw * n2 * dim, 0.0);
        log_[b].assign(nw, 0.0);
        updates_[b].assign(nw, 0);
    }
    cos_.assign(nw * n_slots_ * n_k_, 0.0);
    sin_.assign(nw * n_slots_ * n_k_, 0.0);
    pend_v_.assign(nw * n_max_, 0.0);
    pend_g_.assign(nw * n_max_ * dim, 0.0);
    pend_l_.assign(nw * n_max_ * dim, 0.0);
    pend_r_.assign(nw, 1.0);
    pend_scale_.assign(nw, 0.0);
    pend_cos_.assign(nw * n_k_, 0.0);
    pend_sin_.assign(nw * n_k_, 0.0);
    work_.assign(nw * n_max_, 0.0);
    line_.assign(nw * n_max_, 0.0);
    std::size_t n_unp = 0;
    for (const Block& blk : blocks_)
        if (blk.unpaired) n_unp = std::max(n_unp, blk.unpaired->size());
    unp_v_.assign(n_unp * nw, 0.0);
    unp_g_.assign(n_unp * dim * nw, 0.0);
    unp_l_.assign(n_unp * dim * nw, 0.0);

    if (localized_) {
        if (sites_.front().size() / n_sites_.front() != dim)
            throw std::invalid_argument("pairing determinant: the sites are " +
                                        std::to_string(sites_.front().size() / n_sites_.front()) +
                                        "-D but the batch is " + std::to_string(dim) + "-D");
        gc_.resize(B);
        lc_.resize(B);
        site_v_.resize(B);
        std::size_t n_line_max = 0;
        for (std::size_t b = 0; b < B; ++b) {
            const std::size_t n2 = shape_[b].n * shape_[b].n;
            const std::size_t n_line = shape_[b].n_rows + shape_[b].n_columns;
            gc_[b].assign(nw * n2 * dim, 0.0);
            lc_[b].assign(nw * n2 * dim, 0.0);
            site_v_[b].assign(nw * n_line * n_sites_[b], 0.0);
            n_line_max = std::max(n_line_max, n_line);
        }
        eval_site_.assign(n_line_max * (1 + 2 * dim) * m_max_, 0.0);
    }
    size_pending();
}

// Proposal scratch of the localized orbital, per walker (not carried by
// permute_caches).
void PairingDeterminant::size_pending() {
    if (!localized_) return;
    pend_site_v_.assign(nw_ * m_max_, 0.0);
    pend_site_g_.assign(nw_ * dim_ * m_max_, 0.0);
    pend_site_l_.assign(nw_ * dim_ * m_max_, 0.0);
    pend_phi_.assign(nw_ * n_max_, 0.0);
    pend_dphi_.assign(nw_ * n_max_ * dim_, 0.0);
    pend_d2phi_.assign(nw_ * n_max_ * dim_, 0.0);
    pend_b_.assign(nw_ * n_max_, 0.0);
}

void PairingDeterminant::prepare(std::size_t nw, std::size_t np, std::size_t dim) {
    resize_caches(nw, np, dim);
    size_state(nw, np, dim);
}

void PairingDeterminant::permute_caches(std::span<const std::size_t> src) {
    WavefunctionComponent::permute_caches(src);
    const std::size_t nw_new = src.size();
    auto permute = [&](auto& v, std::size_t stride) {
        auto out = v;
        out.resize(nw_new * stride);
        for (std::size_t c = 0; c < nw_new; ++c)
            std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(src[c] * stride), stride,
                        out.begin() + static_cast<std::ptrdiff_t>(c * stride));
        v = std::move(out);
    };
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        const std::size_t n2 = shape_[b].n * shape_[b].n;
        permute(d_[b], n2);
        permute(a_[b], n2);
        permute(g_[b], n2 * dim_);
        permute(l_[b], n2 * dim_);
        permute(log_[b], 1);
        permute(updates_[b], 1);
        if (localized_) {
            permute(gc_[b], n2 * dim_);
            permute(lc_[b], n2 * dim_);
            permute(site_v_[b], (shape_[b].n_rows + shape_[b].n_columns) * n_sites_[b]);
        }
    }
    permute(cos_, n_slots_ * n_k_);
    permute(sin_, n_slots_ * n_k_);
    // Proposal scratch is not carried; resize it for the new walker count.
    nw_ = nw_new;
    pend_v_.assign(nw_ * n_max_, 0.0);
    pend_g_.assign(nw_ * n_max_ * dim_, 0.0);
    pend_l_.assign(nw_ * n_max_ * dim_, 0.0);
    pend_r_.assign(nw_, 1.0);
    pend_scale_.assign(nw_, 0.0);
    pend_cos_.assign(nw_ * n_k_, 0.0);
    pend_sin_.assign(nw_ * n_k_, 0.0);
    work_.assign(nw_ * n_max_, 0.0);
    line_.assign(nw_ * n_max_, 0.0);
    std::size_t n_unp = 0;
    for (const Block& blk : blocks_)
        if (blk.unpaired) n_unp = std::max(n_unp, blk.unpaired->size());
    unp_v_.assign(n_unp * nw_, 0.0);
    unp_g_.assign(n_unp * dim_ * nw_, 0.0);
    unp_l_.assign(n_unp * dim_ * nw_, 0.0);
    size_pending();
}

double PairingDeterminant::rebuild_inverse(std::size_t b, std::size_t w) {
    const std::size_t n = shape_[b].n;
    const Eigen::Map<const RowMatrix> D(d_[b].data() + mat(b, w), static_cast<Eigen::Index>(n),
                                        static_cast<Eigen::Index>(n));
    const Eigen::PartialPivLU<RowMatrix> lu(D);
    Eigen::Map<RowMatrix> A(a_[b].data() + mat(b, w), static_cast<Eigen::Index>(n),
                            static_cast<Eigen::Index>(n));
    A = lu.inverse();
    updates_[b][w] = 0;
    return std::log(std::max(std::abs(lu.determinant()), kDetFloor));
}

void PairingDeterminant::block_derivatives(WalkerSet& batch, std::size_t b, std::size_t w,
                                           bool totals, std::size_t moved) {
    const Shape& s = shape_[b];
    const std::size_t n = s.n, nw = nw_, dim = dim_;
    const double* A = a_[b].data() + mat(b, w);
    const double* G = g_[b].data() + mat(b, w) * dim;
    const double* L = l_[b].data() + mat(b, w) * dim;
    std::span<double> b_grad = batch.gradients();
    std::span<double> b_lap  = batch.laplacians();
    auto store = [&](std::size_t particle, std::size_t d, double grad, double lap_raw) {
        const std::size_t idx = (particle * dim + d) * nw + w;
        const double lap = lap_raw - grad * grad;
        if (totals && particle != moved) {
            b_grad[idx] += grad - grad_c_[idx];
            b_lap[idx]  += lap - lap_c_[idx];
        }
        grad_c_[idx] = grad;
        lap_c_[idx]  = lap;
    };
    // Row particle a: Σ_c A[c][a] ∂D[a][c] (its whole row, extra columns included).
    for (std::size_t a = 0; a < s.n_rows; ++a)
        for (std::size_t d = 0; d < dim; ++d) {
            double grad = 0.0, lap = 0.0;
            for (std::size_t c = 0; c < n; ++c) {
                const double inv = A[c * n + a];
                grad += inv * G[(a * n + c) * dim + d];
                lap  += inv * L[(a * n + c) * dim + d];
            }
            store(blocks_[b].rows.first + a, d, grad, lap);
        }
    // Column particle c, localized: its own stored derivatives, Φ entries and
    // the extra rows χ_o(r_c) alike (both kept in gc_/lc_).
    if (localized_) {
        const double* Gc = gc_[b].data() + mat(b, w) * dim;
        const double* Lc = lc_[b].data() + mat(b, w) * dim;
        for (std::size_t c = 0; c < s.n_columns; ++c)
            for (std::size_t d = 0; d < dim; ++d) {
                double grad = 0.0, lap = 0.0;
                for (std::size_t a = 0; a < n; ++a) {
                    const double inv = A[c * n + a];
                    grad += inv * Gc[(a * n + c) * dim + d];
                    lap  += inv * Lc[(a * n + c) * dim + d];
                }
                store(blocks_[b].columns.first + c, d, grad, lap);
            }
        return;
    }
    // Column particle c: φ entries depend on it through −∂φ (G holds the
    // row-owner derivative); extra rows χ_o(r_c) are its own.
    for (std::size_t c = 0; c < s.n_columns; ++c)
        for (std::size_t d = 0; d < dim; ++d) {
            double grad = 0.0, lap = 0.0;
            for (std::size_t a = 0; a < n; ++a) {
                const double inv = A[c * n + a];
                const double sign = a < s.n_rows ? -1.0 : 1.0;
                grad += inv * sign * G[(a * n + c) * dim + d];
                lap  += inv * L[(a * n + c) * dim + d];
            }
            store(blocks_[b].columns.first + c, d, grad, lap);
        }
}

void PairingDeterminant::evaluate_batch(WalkerSet& batch) {
    const std::size_t nw = batch.num_walkers(), np = batch.n_particles(), dim = batch.dim();
    prepare(nw, np, dim);
    const SimulationCell& cell = batch.cell();
    const std::span<const double> pos = batch.positions();
    double x[3] = {0.0, 0.0, 0.0}, y[3] = {0.0, 0.0, 0.0};
    auto position = [&](std::size_t q, std::size_t w, double* out) {
        for (std::size_t d = 0; d < dim; ++d) out[d] = pos[(q * dim + d) * nw + w];
    };

    // cos/sin(k·r) of every block particle.
    if (n_k_ > 0)
        for (std::size_t q = 0; q < np; ++q) {
            if (slot_[q] == npos) continue;
            for (std::size_t w = 0; w < nw; ++w) {
                position(q, w, x);
                const std::size_t off = (w * n_slots_ + slot_[q]) * n_k_;
                trig(x, cos_.data() + off, sin_.data() + off);
            }
        }

    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        const Block& blk = blocks_[b];
        const Shape& s = shape_[b];
        const std::size_t n = s.n;

        // Unpaired orbitals at their owners: extra columns of the row
        // particles, or extra rows of the column particles.
        if (blk.unpaired) {
            const ParticleGroup& owner = s.extra_columns ? blk.rows : blk.columns;
            const std::size_t base = s.extra_columns ? s.n_columns : s.n_rows;
            const std::size_t n_unp = blk.unpaired->size();
            for (std::size_t j = 0; j < owner.size(); ++j) {
                const std::size_t q = owner.first + j;
                blk.unpaired->evaluate(pos.subspan(q * dim * nw, dim * nw), dim, unp_v_,
                                       unp_g_, unp_l_, 0, nw);
                for (std::size_t w = 0; w < nw; ++w)
                    for (std::size_t o = 0; o < n_unp; ++o) {
                        const std::size_t a = s.extra_columns ? j : base + o;
                        const std::size_t c = s.extra_columns ? base + o : j;
                        d_[b][mat(b, w) + a * n + c] = unp_v_[o * nw + w];
                        for (std::size_t d = 0; d < dim; ++d) {
                            const std::size_t e = (mat(b, w) + a * n + c) * dim + d;
                            g_[b][e] = unp_g_[(o * dim + d) * nw + w];
                            l_[b][e] = unp_l_[(o * dim + d) * nw + w];
                            // Localized: an extra row χ_o(r_c) is its column
                            // particle's own function, read from gc_/lc_.
                            if (localized_ && s.extra_rows) {
                                gc_[b][e] = unp_g_[(o * dim + d) * nw + w];
                                lc_[b][e] = unp_l_[(o * dim + d) * nw + w];
                            }
                        }
                    }
            }
        }

        if (localized_) {
            // Φ = φ B: every particle's Gaussians (and derivatives) once per
            // walker, then O(M·dim) per entry.  Rows take α_e, columns α_h.
            const std::size_t M = n_sites_[b], n_line = s.n_rows + s.n_columns;
            const std::size_t stride = (1 + 2 * dim) * M;
            const double ae = alpha_e(), ah = alpha_h(), eps = epsilon();
            double f, df[3], d2f[3];
            for (std::size_t w = 0; w < nw; ++w) {
                for (std::size_t j = 0; j < n_line; ++j) {
                    const bool row = j < s.n_rows;
                    const std::size_t q = row ? blk.rows.first + j : blk.columns.first + (j - s.n_rows);
                    position(q, w, x);
                    double* v = eval_site_.data() + j * stride;
                    site_gaussians(cell, b, x, row ? ae : ah, v, v + M, v + M + dim * M, nullptr,
                                   nullptr, nullptr);
                    std::copy_n(v, M, site_values(b, w, j));
                }
                for (std::size_t a = 0; a < s.n_rows; ++a) {
                    const std::size_t qa = blk.rows.first + a;
                    position(qa, w, x);
                    const double* ca = cos_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* sa = sin_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* rv = eval_site_.data() + a * stride;
                    for (std::size_t c = 0; c < s.n_columns; ++c) {
                        const std::size_t qc = blk.columns.first + c;
                        position(qc, w, y);
                        const double* cc = cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                        const double* sc = sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                        entry(cell, x, y, ca, sa, cc, sc, f, df, d2f);
                        const double* sv = eval_site_.data() + (s.n_rows + c) * stride;
                        const SiteSums sums = site_sums(M, eps, rv, rv + M, rv + M + dim * M, sv,
                                                        sv + M, sv + M + dim * M);
                        const std::size_t e = mat(b, w) + a * n + c;
                        combine(f, df, d2f, sums, &d_[b][e], g_[b].data() + e * dim,
                                l_[b].data() + e * dim, gc_[b].data() + e * dim,
                                lc_[b].data() + e * dim);
                    }
                }
                log_[b][w] = rebuild_inverse(b, w);
                log_psi_c_[w] += log_[b][w];
                block_derivatives(batch, b, w, false, npos);
            }
            continue;
        }

        for (std::size_t w = 0; w < nw; ++w) {
            for (std::size_t a = 0; a < s.n_rows; ++a) {
                const std::size_t qa = blk.rows.first + a;
                position(qa, w, x);
                const double* ca = cos_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                const double* sa = sin_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                for (std::size_t c = 0; c < s.n_columns; ++c) {
                    const std::size_t qc = blk.columns.first + c;
                    position(qc, w, y);
                    const double* cc = cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    const double* sc = sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    const std::size_t e = mat(b, w) + a * n + c;
                    entry(cell, x, y, ca, sa, cc, sc, d_[b][e], g_[b].data() + e * dim,
                          l_[b].data() + e * dim);
                }
            }
            log_[b][w] = rebuild_inverse(b, w);
            log_psi_c_[w] += log_[b][w];
            block_derivatives(batch, b, w, false, npos);
        }
    }

    std::span<double> b_logpsi = batch.log_psi();
    for (std::size_t w = 0; w < nw; ++w) b_logpsi[w] += log_psi_c_[w];
    std::span<double> b_grad = batch.gradients();
    for (std::size_t k = 0; k < b_grad.size(); ++k) b_grad[k] += grad_c_[k];
    std::span<double> b_lap = batch.laplacians();
    for (std::size_t k = 0; k < b_lap.size(); ++k) b_lap[k] += lap_c_[k];
}

void PairingDeterminant::ratio_batch(WalkerSet& batch, std::size_t p, std::size_t w_begin,
                                     std::size_t w_end) {
    const Location loc = locate(p);
    if (loc.block == npos) return;   // not in any block: ψ unchanged
    const std::size_t nw = batch.num_walkers(), dim = batch.dim();
    if (w_end > nw) w_end = nw;
    if (w_begin >= w_end) return;
    const std::size_t b = loc.block;
    const Block& blk = blocks_[b];
    const Shape& s = shape_[b];
    const std::size_t n = s.n;
    const SimulationCell& cell = batch.cell();
    const std::span<const double> pos = batch.positions();
    const std::span<const double> new_pos = batch.new_pos();
    std::span<double> log_ratios = batch.log_ratios();
    std::span<double> phase = batch.phase_diffs();
    std::span<double> new_grad = batch.new_grad();
    std::span<double> new_lap = batch.new_lap();

    // The moving particle's line has extra entries only on the larger side.
    const bool extras = loc.row ? s.extra_columns : s.extra_rows;
    const std::size_t base = loc.row ? s.n_columns : s.n_rows;   // first extra index
    if (extras)
        blk.unpaired->evaluate(new_pos, dim, unp_v_, unp_g_, unp_l_, w_begin, w_end);
    const ParticleGroup& partners = loc.row ? blk.columns : blk.rows;

    double xp[3] = {0.0, 0.0, 0.0}, y[3] = {0.0, 0.0, 0.0}, gtmp[3], ltmp[3];
    for (std::size_t w = w_begin; w < w_end; ++w) {
        for (std::size_t d = 0; d < dim; ++d) xp[d] = new_pos[d * nw + w];
        double* pc = pend_cos_.data() + w * n_k_;
        double* ps = pend_sin_.data() + w * n_k_;
        trig(xp, pc, ps);
        double* v  = pend_v_.data() + w * n_max_;
        double* gm = pend_g_.data() + w * n_max_ * dim;   // ∂ wrt the moving particle
        double* lm = pend_l_.data() + w * n_max_ * dim;
        const double* A = a_[b].data() + mat(b, w);

        // Localized: the moving particle's Gaussians with their derivatives;
        // the partners' come from the committed values (only B needs them).
        double* psv = nullptr;
        double* psg = nullptr;
        double* psl = nullptr;
        std::size_t M = 0;
        if (localized_) {
            M = n_sites_[b];
            psv = pend_site_v_.data() + w * m_max_;
            psg = pend_site_g_.data() + w * dim * m_max_;
            psl = pend_site_l_.data() + w * dim * m_max_;
            site_gaussians(cell, b, xp, loc.row ? alpha_e() : alpha_h(), psv, psg, psl, nullptr,
                           nullptr, nullptr);
        }

        double ratio = 0.0, scale = 0.0;
        for (std::size_t x = 0; x < n; ++x) {
            if (localized_ && x < base) {
                // A partner entry Φ; the extra entries (x ≥ base) are the
                // unpaired orbitals, below, as for the plain orbital.
                const std::size_t q = partners.first + x;
                for (std::size_t d = 0; d < dim; ++d) y[d] = pos[(q * dim + d) * nw + w];
                const double* cq = cos_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                const double* sq = sin_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                const double* sv = site_values(b, w, loc.row ? s.n_rows + x : x);
                double* f = pend_phi_.data() + w * n_max_ + x;
                double* df = pend_dphi_.data() + (w * n_max_ + x) * dim;
                double* d2f = pend_d2phi_.data() + (w * n_max_ + x) * dim;
                if (loc.row) {
                    entry(cell, xp, y, pc, ps, cq, sq, *f, df, d2f);
                    const SiteSums sums =
                        site_sums(M, epsilon(), psv, psg, psl, sv, nullptr, nullptr);
                    combine(*f, df, d2f, sums, &v[x], gm + x * dim, lm + x * dim, nullptr,
                            nullptr);
                    pend_b_[w * n_max_ + x] = sums.b;
                } else {
                    entry(cell, y, xp, cq, sq, pc, ps, *f, df, d2f);
                    const SiteSums sums =
                        site_sums(M, epsilon(), sv, nullptr, nullptr, psv, psg, psl);
                    combine(*f, df, d2f, sums, &v[x], nullptr, nullptr, gm + x * dim,
                            lm + x * dim);
                    pend_b_[w * n_max_ + x] = sums.b;
                }
            } else if (x < base) {
                const std::size_t q = partners.first + x;
                for (std::size_t d = 0; d < dim; ++d) y[d] = pos[(q * dim + d) * nw + w];
                const double* cq = cos_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                const double* sq = sin_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                if (loc.row) {
                    entry(cell, xp, y, pc, ps, cq, sq, v[x], gtmp, ltmp);
                    for (std::size_t d = 0; d < dim; ++d) gm[x * dim + d] = gtmp[d];
                } else {
                    entry(cell, y, xp, cq, sq, pc, ps, v[x], gtmp, ltmp);
                    for (std::size_t d = 0; d < dim; ++d) gm[x * dim + d] = -gtmp[d];
                }
                for (std::size_t d = 0; d < dim; ++d) lm[x * dim + d] = ltmp[d];
            } else {
                const std::size_t o = x - base;
                v[x] = unp_v_[o * nw + w];
                for (std::size_t d = 0; d < dim; ++d) {
                    gm[x * dim + d] = unp_g_[(o * dim + d) * nw + w];
                    lm[x * dim + d] = unp_l_[(o * dim + d) * nw + w];
                }
            }
            // Row a: A[x][a] (column a of A); column c: A[c][x] (row c).
            const double inv = loc.row ? A[x * n + loc.line] : A[loc.line * n + x];
            ratio += inv * v[x];
            scale += std::abs(inv * v[x]);
        }
        pend_r_[w] = ratio;
        pend_scale_[w] = scale;
        log_ratios[w] += std::log(std::max(std::abs(ratio), kDetFloor));
        if (ratio < 0.0) phase[w] += kPi;   // node crossing → the fixed-node gate rejects

        // The new inverse line is the old one over R.
        const double inv_r = ratio != 0.0 ? 1.0 / ratio : 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            double grad = 0.0, lap = 0.0;
            for (std::size_t x = 0; x < n; ++x) {
                const double inv = loc.row ? A[x * n + loc.line] : A[loc.line * n + x];
                grad += inv * gm[x * dim + d];
                lap  += inv * lm[x * dim + d];
            }
            grad *= inv_r;
            const double lap_new = lap * inv_r - grad * grad;
            new_grad[d * nw + w] += grad;
            new_lap[d * nw + w]  += lap_new;
            pending_grad_c_[d * nw + w] = grad;
            pending_lap_c_[d * nw + w]  = lap_new;
        }
    }
}

void PairingDeterminant::shifted_pair_ratios_batch(const WalkerSet& batch, std::size_t a_first,
                                                   std::size_t a_last, std::size_t b_first,
                                                   std::size_t b_last,
                                                   std::span<const double> shift,
                                                   std::span<double> log_ratios,
                                                   std::span<double> phases) {
    const std::size_t nw = batch.num_walkers(), dim = batch.dim();
    if (nw != nw_)
        throw std::logic_error(
            "pairing determinant: shifted pair ratios need the batch it evaluated");
    const std::size_t n_a = a_last - a_first, n_b = b_last - b_first, n_t = n_a + n_b;
    const SimulationCell& cell = batch.cell();
    const std::span<const double> pos = batch.positions();
    shift_pos_.resize(dim * nw);
    if (shift_delta_.size() < n_t * nw * n_max_) {
        shift_delta_.resize(n_t * nw * n_max_);
        shift_xa_.resize(n_t * nw * n_max_);
    }
    if (shift_ratio_.size() < n_t * nw) shift_ratio_.resize(n_t * nw);
    if (localized_ && shift_site_.size() < n_t * nw * m_max_) shift_site_.resize(n_t * nw * m_max_);
    const auto particle = [&](std::size_t t) { return t < n_a ? a_first + t : b_first + t - n_a; };

    // Each moved particle alone: its new line at r + s against the unmoved
    // partners, the change x⁰ (row) or y⁰ (column), its ratio R and, for a
    // row, x⁰ᵀA.
    double xp[3] = {0.0, 0.0, 0.0}, y[3] = {0.0, 0.0, 0.0}, gtmp[3], ltmp[3];
    for (std::size_t t = 0; t < n_t; ++t) {
        const std::size_t x = particle(t);
        const Location loc = locate(x);
        if (loc.block == npos) continue;
        const std::size_t b = loc.block;
        const Block& blk = blocks_[b];
        const Shape& s = shape_[b];
        const std::size_t n = s.n;
        const bool extras = loc.row ? s.extra_columns : s.extra_rows;
        const std::size_t base = loc.row ? s.n_columns : s.n_rows;   // first extra index
        const ParticleGroup& partners = loc.row ? blk.columns : blk.rows;
        // r + s folded into the cell, as an accepted move would leave it.
        for (std::size_t w = 0; w < nw; ++w) {
            double r[3] = {0.0, 0.0, 0.0};
            for (std::size_t d = 0; d < dim; ++d)
                r[d] = pos[(x * dim + d) * nw + w] + shift[d * nw + w];
            cell.wrap(r);
            for (std::size_t d = 0; d < dim; ++d) shift_pos_[d * nw + w] = r[d];
        }
        if (extras) blk.unpaired->evaluate(shift_pos_, dim, unp_v_, unp_g_, unp_l_, 0, nw);
        for (std::size_t w = 0; w < nw; ++w) {
            for (std::size_t d = 0; d < dim; ++d) xp[d] = shift_pos_[d * nw + w];
            double* pc = pend_cos_.data() + w * n_k_;
            double* ps = pend_sin_.data() + w * n_k_;
            trig(xp, pc, ps);
            const double* A = a_[b].data() + mat(b, w);
            const double* D = d_[b].data() + mat(b, w);
            double* delta = shift_delta_.data() + (t * nw + w) * n_max_;
            double* moved_site = nullptr;
            if (localized_) {
                moved_site = shift_site_.data() + (t * nw + w) * m_max_;
                site_gaussians(cell, b, xp, loc.row ? alpha_e() : alpha_h(), moved_site, nullptr,
                               nullptr, nullptr, nullptr, nullptr);
            }
            double ratio = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                double v;
                if (localized_ && k < base) {
                    // Φ = φ B at r + s against the unmoved partner k.
                    const std::size_t q = partners.first + k;
                    for (std::size_t d = 0; d < dim; ++d) y[d] = pos[(q * dim + d) * nw + w];
                    const double* cq = cos_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                    const double* sq = sin_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                    double f;
                    if (loc.row)
                        entry(cell, xp, y, pc, ps, cq, sq, f, gtmp, ltmp);
                    else
                        entry(cell, y, xp, cq, sq, pc, ps, f, gtmp, ltmp);
                    const double* sv = site_values(b, w, loc.row ? s.n_rows + k : k);
                    double bsum = 0.0;
                    for (std::size_t I = 0; I < n_sites_[b]; ++I) bsum += moved_site[I] * sv[I];
                    v = f * (epsilon() + bsum);
                } else if (k < base) {
                    const std::size_t q = partners.first + k;
                    for (std::size_t d = 0; d < dim; ++d) y[d] = pos[(q * dim + d) * nw + w];
                    const double* cq = cos_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                    const double* sq = sin_.data() + (w * n_slots_ + slot_[q]) * n_k_;
                    if (loc.row)
                        entry(cell, xp, y, pc, ps, cq, sq, v, gtmp, ltmp);
                    else
                        entry(cell, y, xp, cq, sq, pc, ps, v, gtmp, ltmp);
                } else {
                    v = unp_v_[(k - base) * nw + w];
                }
                delta[k] = v - (loc.row ? D[loc.line * n + k] : D[k * n + loc.line]);
                ratio += (loc.row ? A[k * n + loc.line] : A[loc.line * n + k]) * v;
            }
            shift_ratio_[t * nw + w] = ratio;
            if (loc.row) {
                double* xa = shift_xa_.data() + (t * nw + w) * n_max_;
                for (std::size_t k = 0; k < n; ++k) {
                    double acc = 0.0;
                    for (std::size_t l = 0; l < n; ++l) acc += delta[l] * A[l * n + k];
                    xa[k] = acc;
                }
            }
        }
    }

    for (std::size_t ii = 0; ii < n_a; ++ii)
        for (std::size_t jj = 0; jj < n_b; ++jj) {
            const std::size_t ti = ii, tj = n_a + jj;
            const Location li = locate(a_first + ii), lj = locate(b_first + jj);
            if (li.block == npos && lj.block == npos) continue;
            const bool rank2 = li.block != npos && li.block == lj.block;
            if (rank2 && li.row == lj.row)
                throw std::logic_error(
                    "pairing determinant: two particles of one side of a block cannot be "
                    "shifted together");
            double* lr = log_ratios.data() + (ii * n_b + jj) * nw;
            double* ph = phases.data() + (ii * n_b + jj) * nw;
            for (std::size_t w = 0; w < nw; ++w) {
                double ratio;
                if (rank2) {
                    const std::size_t tr = li.row ? ti : tj, tc = li.row ? tj : ti;
                    const std::size_t r = li.row ? li.line : lj.line;
                    const std::size_t c = li.row ? lj.line : li.line;
                    const std::size_t b = li.block, n = shape_[b].n;
                    const double* A = a_[b].data() + mat(b, w);
                    const double* x0 = shift_delta_.data() + (tr * nw + w) * n_max_;
                    const double* y0 = shift_delta_.data() + (tc * nw + w) * n_max_;
                    const double* xa = shift_xa_.data() + (tr * nw + w) * n_max_;
                    const double rr1 = shift_ratio_[tr * nw + w] - 1.0;   // x⁰ᵀA e_r
                    const double rc1 = shift_ratio_[tc * nw + w] - 1.0;   // e_cᵀA y⁰
                    const double acr = A[c * n + r];
                    // κ: the corner's own change.  φ(r_r − r_c) is shift
                    // invariant, so κ = φ_rc (B(r_r + s, r_c + s) − B_rc)
                    // = φ_rc B″ − D_rc; 0 for the plain orbital.
                    double kappa = 0.0;
                    if (localized_) {
                        const std::size_t qr = blocks_[b].rows.first + r;
                        const std::size_t qc = blocks_[b].columns.first + c;
                        double er[3] = {0.0, 0.0, 0.0}, hc[3] = {0.0, 0.0, 0.0}, gt[3], lt[3];
                        for (std::size_t d = 0; d < dim; ++d) {
                            er[d] = pos[(qr * dim + d) * nw + w];
                            hc[d] = pos[(qc * dim + d) * nw + w];
                        }
                        double f;
                        entry(cell, er, hc, cos_.data() + (w * n_slots_ + slot_[qr]) * n_k_,
                              sin_.data() + (w * n_slots_ + slot_[qr]) * n_k_,
                              cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_,
                              sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_, f, gt, lt);
                        const double* sr = shift_site_.data() + (tr * nw + w) * m_max_;
                        const double* sc = shift_site_.data() + (tc * nw + w) * m_max_;
                        double bsum = 0.0;
                        for (std::size_t I = 0; I < n_sites_[b]; ++I) bsum += sr[I] * sc[I];
                        kappa = f * (epsilon() + bsum) - d_[b][mat(b, w) + r * n + c];
                    }
                    const double x0c = x0[c] - kappa, y0r = y0[r];
                    double xay = 0.0;
                    for (std::size_t k = 0; k < n; ++k) xay += xa[k] * y0[k];
                    const double alpha = rr1 - x0c * acr;
                    const double gamma = rc1 - y0r * acr;
                    const double beta = xay - y0r * rr1 - x0c * rc1 + x0c * y0r * acr;
                    ratio = (1.0 + alpha) * (1.0 + gamma) - beta * acr;
                } else {
                    ratio = (li.block != npos ? shift_ratio_[ti * nw + w] : 1.0) *
                            (lj.block != npos ? shift_ratio_[tj * nw + w] : 1.0);
                }
                lr[w] += std::log(std::max(std::abs(ratio), kDetFloor));
                if (ratio < 0.0) ph[w] += kPi;
            }
        }
}

void PairingDeterminant::apply_move_batch(WalkerSet& batch, std::size_t p,
                                          std::span<const bool> accept, std::size_t w_begin,
                                          std::size_t w_end) {
    const Location loc = locate(p);
    if (loc.block == npos) return;
    const std::size_t nw = batch.num_walkers(), dim = batch.dim();
    if (w_end > nw) w_end = nw;
    const std::size_t b = loc.block;
    const Shape& s = shape_[b];
    const std::size_t n = s.n, line = loc.line;
    std::span<double> b_logpsi = batch.log_psi();

    for (std::size_t w = w_begin; w < w_end; ++w) {
        if (!accept[w]) continue;
        const double R = pend_r_[w];
        double* D = d_[b].data() + mat(b, w);
        double* A = a_[b].data() + mat(b, w);
        double* G = g_[b].data() + mat(b, w) * dim;
        double* L = l_[b].data() + mat(b, w) * dim;
        const double* v  = pend_v_.data() + w * n_max_;
        const double* gm = pend_g_.data() + w * n_max_ * dim;
        const double* lm = pend_l_.data() + w * n_max_ * dim;
        double* work = work_.data() + w * n_max_;
        double* old  = line_.data() + w * n_max_;

        // Rebuild instead of updating when the update would lose accuracy: a
        // tiny R (near a node) or one that cancels to roundoff, as in
        // SlaterDeterminant.
        bool rebuild = ++updates_[b][w] >= kRebuildEvery || !std::isfinite(R) ||
                       std::abs(R) < 1e-5 ||
                       std::abs(R) <= 1e4 * std::numeric_limits<double>::epsilon() *
                                          pend_scale_[w];
        if (loc.row) {
            // wᵀ = (v − d_a)ᵀ A;  A′ = A − (A e_a) wᵀ / R.
            if (!rebuild) {
                std::fill_n(work, n, 0.0);
                for (std::size_t x = 0; x < n; ++x) {
                    const double dv = v[x] - D[line * n + x];
                    for (std::size_t c = 0; c < n; ++c) work[c] += dv * A[x * n + c];
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const double f = A[i * n + line] / R;
                    for (std::size_t c = 0; c < n; ++c) A[i * n + c] -= f * work[c];
                }
            }
            for (std::size_t x = 0; x < n; ++x) {
                D[line * n + x] = v[x];
                for (std::size_t d = 0; d < dim; ++d) {
                    G[(line * n + x) * dim + d] = gm[x * dim + d];
                    L[(line * n + x) * dim + d] = lm[x * dim + d];
                }
            }
            if (localized_) localized_line_update(batch, b, w, true, line);
        } else if (localized_) {
            if (!rebuild) {
                for (std::size_t j = 0; j < n; ++j) old[j] = A[line * n + j];
                for (std::size_t i = 0; i < n; ++i) {
                    double z = 0.0;
                    for (std::size_t x = 0; x < n; ++x) z += A[i * n + x] * (v[x] - D[x * n + line]);
                    work[i] = z / R;
                }
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j) A[i * n + j] -= work[i] * old[j];
            }
            // The column particle's own derivatives go to gc_/lc_; the rows'
            // derivatives of the new column follow from the committed a_I.
            double* Gc = gc_[b].data() + mat(b, w) * dim;
            double* Lc = lc_[b].data() + mat(b, w) * dim;
            for (std::size_t x = 0; x < n; ++x) {
                D[x * n + line] = v[x];
                for (std::size_t d = 0; d < dim; ++d) {
                    Gc[(x * n + line) * dim + d] = gm[x * dim + d];
                    Lc[(x * n + line) * dim + d] = lm[x * dim + d];
                }
            }
            localized_line_update(batch, b, w, false, line);
        } else {
            // z = A (u − d^c);  A′ = A − z (e_cᵀ A) / R.
            if (!rebuild) {
                for (std::size_t j = 0; j < n; ++j) old[j] = A[line * n + j];
                for (std::size_t i = 0; i < n; ++i) {
                    double z = 0.0;
                    for (std::size_t x = 0; x < n; ++x) z += A[i * n + x] * (v[x] - D[x * n + line]);
                    work[i] = z / R;
                }
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j) A[i * n + j] -= work[i] * old[j];
            }
            // G keeps the row-owner derivative: −(∂ wrt the column particle)
            // for φ entries, the column particle's own ∂χ for extra rows.
            for (std::size_t x = 0; x < n; ++x) {
                D[x * n + line] = v[x];
                const double sign = x < s.n_rows ? -1.0 : 1.0;
                for (std::size_t d = 0; d < dim; ++d) {
                    G[(x * n + line) * dim + d] = sign * gm[x * dim + d];
                    L[(x * n + line) * dim + d] = lm[x * dim + d];
                }
            }
        }

        // Accuracy monitor.  Repeated Sherman–Morrison updates amplify the
        // inverse's error by roughly ‖A‖‖v − d‖/|R| each, which compounds
        // geometrically when ‖A‖ is large and small ratios are accepted.  The
        // updated line must give D′A′ = 1 there (row a: Σ_x D′_ax A′_xj = δ_aj;
        // column c: Σ_x A′_ix D′_xc = δ_ic), so its residual measures the error
        // at O(n²), the cost of the update itself; every line is checked when
        // its particle moves.  ‖D‖∞ ‖A‖∞ > 1e8 (ill-conditioned) also rebuilds.
        if (!rebuild) {
            double residual = 0.0, norm_d = 0.0, norm_a = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                double s = 0.0;
                if (loc.row)
                    for (std::size_t x = 0; x < n; ++x) s += D[line * n + x] * A[x * n + j];
                else
                    for (std::size_t x = 0; x < n; ++x) s += A[j * n + x] * D[x * n + line];
                residual = std::max(residual, std::abs(s - (j == line ? 1.0 : 0.0)));
            }
            for (std::size_t i = 0; i < n; ++i) {
                double row_d = 0.0, row_a = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    row_d += std::abs(D[i * n + j]);
                    row_a += std::abs(A[i * n + j]);
                }
                norm_d = std::max(norm_d, row_d);
                norm_a = std::max(norm_a, row_a);
            }
            const double cond = norm_d * norm_a;
            rebuild = !(residual <= 1e-9) || !std::isfinite(cond) || cond > 1e8;
        }
        const double old_log = log_[b][w];
        log_[b][w] = rebuild ? rebuild_inverse(b, w) : old_log + std::log(std::abs(R));
        const double dlog = log_[b][w] - old_log;
        log_psi_c_[w] += dlog;
        b_logpsi[w] += dlog;

        if (n_k_ > 0) {
            const std::size_t off = (w * n_slots_ + slot_[p]) * n_k_;
            std::copy_n(pend_cos_.data() + w * n_k_, n_k_, cos_.data() + off);
            std::copy_n(pend_sin_.data() + w * n_k_, n_k_, sin_.data() + off);
        }
        block_derivatives(batch, b, w, true, p);
    }
}

void PairingDeterminant::localized_line_update(const WalkerSet& batch, std::size_t b,
                                               std::size_t w, bool row, std::size_t line) {
    // After an accepted move of row particle `line` (or column particle
    // `line`), the partners' derivatives of the changed entries:
    //   row move:    ∂_h Φ = −∂φ B + φ Σ a′_I ∂b_I(h),  ∂²_h Φ = ∂²φ B − 2∂φ B_h + φ B_hh,
    //   column move: ∂_e Φ = ∂φ B + φ Σ ∂a_I(e) b′_I,   ∂²_e Φ = ∂²φ B + 2∂φ B_e + φ B_ee,
    // with φ, ∂φ, ∂²φ and B of the proposal and the partner's Gaussians
    // differentiated from their committed values.  Then the moved particle's
    // Gaussians are committed.  O(n·M·dim), on acceptance only.  Only the
    // partner entries: an unpaired entry χ_o of the moved particle has no
    // particle on the other side (its own derivatives came with the line).
    const Shape& s = shape_[b];
    const Block& blk = blocks_[b];
    const std::size_t n = s.n, nw = nw_, dim = dim_;
    const std::size_t n_partners = row ? s.n_columns : s.n_rows;
    const SimulationCell& cell = batch.cell();
    const std::span<const double> pos = batch.positions();
    const double* moved_v = pend_site_v_.data() + w * m_max_;
    double* G = (row ? gc_[b] : g_[b]).data() + mat(b, w) * dim;
    double* L = (row ? lc_[b] : l_[b]).data() + mat(b, w) * dim;
    double y[3] = {0.0, 0.0, 0.0}, grad[3], lap[3];
    for (std::size_t x = 0; x < n_partners; ++x) {
        const std::size_t q = (row ? blk.columns.first : blk.rows.first) + x;
        for (std::size_t d = 0; d < dim; ++d) y[d] = pos[(q * dim + d) * nw + w];
        weighted_site_derivatives(cell, b, y, row ? alpha_h() : alpha_e(),
                                  site_values(b, w, row ? s.n_rows + x : x), moved_v, grad, lap);
        SiteSums sums;
        sums.b = pend_b_[w * n_max_ + x];
        for (std::size_t d = 0; d < dim; ++d) {
            (row ? sums.bh : sums.be)[d] = grad[d];
            (row ? sums.bhh : sums.bee)[d] = lap[d];
        }
        const std::size_t e = (row ? line * n + x : x * n + line) * dim;
        const double* df = pend_dphi_.data() + (w * n_max_ + x) * dim;
        const double* d2f = pend_d2phi_.data() + (w * n_max_ + x) * dim;
        const double f = pend_phi_[w * n_max_ + x];
        if (row)
            combine(f, df, d2f, sums, nullptr, nullptr, nullptr, G + e, L + e);
        else
            combine(f, df, d2f, sums, nullptr, G + e, L + e, nullptr, nullptr);
    }
    std::copy_n(moved_v, n_sites_[b], site_values(b, w, row ? line : s.n_rows + line));
}

std::size_t PairingDeterminant::walker_state_bytes() const noexcept {
    std::size_t per_walker = WavefunctionComponent::walker_state_bytes() / sizeof(double);
    for (const Shape& s : shape_) per_walker += s.n * s.n * (2 + 2 * dim_) + 2;
    per_walker += 2 * n_slots_ * n_k_;
    // n = max(N_rows, N_columns): the unpaired lines are part of every matrix.
    if (localized_)
        for (std::size_t b = 0; b < shape_.size(); ++b)
            per_walker += shape_[b].n * shape_[b].n * 2 * dim_ +
                          (shape_[b].n_rows + shape_[b].n_columns) * n_sites_[b];
    return per_walker * sizeof(double);
}

namespace {

// ∂D/∂θ, ∂(∂_d D)/∂θ and ∂(∂²_d D)/∂θ of one φ entry for every optimizable
// parameter θ (its column k in [0, n_opt)), at the minimum-image Δ.
struct EntryDerivs {
    std::vector<double> value, grad, lap;   // [n_opt], [n_opt * dim], [n_opt * dim]
};

}  // namespace

void PairingDeterminant::compute_parameter_derivatives(const WalkerSet& batch,
                                                       std::span<double> derivs) const {
    std::fill(derivs.begin(), derivs.end(), 0.0);
    const std::size_t n_opt = num_optimizable_params();
    if (n_opt == 0) return;
    const std::size_t nw = batch.num_walkers(), dim = batch.dim();
    const std::span<const double> pos = batch.positions();
    const SimulationCell& cell = batch.cell();
    const std::size_t S = orbital_.n_stars();

    // Column of each optimizable parameter, npos for fixed ones.
    std::vector<std::size_t> col(params_.size(), npos);
    for (std::size_t k = 0, j = 0; k < params_.size(); ++k)
        if (!params_[k].is_fixed) col[k] = j++;

    std::vector<double> star_cos(S);
    double x[3] = {0.0, 0.0, 0.0};
    // Localized: Φ = φ B, so ∂Φ/∂θ_φ = (∂φ/∂θ_φ) B, ∂Φ/∂ε = φ,
    // ∂Φ/∂α_e = φ Σ c_I(e) b_I(h), ∂Φ/∂α_h = φ Σ a_I(e) c_I(h),
    // c_I = ∂(Gaussian)/∂α.  Per walker, each particle's Gaussians and c_I:
    // [n_line][2][M] (value, then c).
    const std::size_t i_ae = n_orbital_params_, i_ah = i_ae + 1, i_eps = i_ae + 2;
    std::vector<double> gauss;
    if (localized_) {
        std::size_t need = 0;
        for (std::size_t b = 0; b < blocks_.size(); ++b)
            need = std::max(need, (shape_[b].n_rows + shape_[b].n_columns) * 2 * n_sites_[b]);
        gauss.resize(need);
    }
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        const Block& blk = blocks_[b];
        const Shape& s = shape_[b];
        const std::size_t n = s.n;
        const std::size_t M = localized_ ? n_sites_[b] : 0;
        for (std::size_t w = 0; w < nw; ++w) {
            const double* A = a_[b].data() + mat(b, w);
            if (localized_)
                for (std::size_t j = 0; j < s.n_rows + s.n_columns; ++j) {
                    const bool row = j < s.n_rows;
                    const std::size_t q = row ? blk.rows.first + j : blk.columns.first + (j - s.n_rows);
                    for (std::size_t d = 0; d < dim; ++d) x[d] = pos[(q * dim + d) * nw + w];
                    double* v = gauss.data() + j * 2 * M;
                    site_gaussians(cell, b, x, row ? alpha_e() : alpha_h(), v, nullptr, nullptr,
                                   v + M, nullptr, nullptr);
                }
            for (std::size_t a = 0; a < s.n_rows; ++a)
                for (std::size_t c = 0; c < s.n_columns; ++c) {
                    const std::size_t qa = blk.rows.first + a, qc = blk.columns.first + c;
                    const double inv = A[c * n + a];
                    const double* ca = cos_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* sa = sin_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* cc = cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    const double* sc = sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    double bfac = 1.0;   // B of the entry (1 for the plain orbital)
                    if (localized_) {
                        const double* ga = gauss.data() + a * 2 * M;
                        const double* gc = gauss.data() + (s.n_rows + c) * 2 * M;
                        double ab = 0.0, cb = 0.0, ac = 0.0;
                        for (std::size_t I = 0; I < M; ++I) {
                            ab += ga[I] * gc[I];
                            cb += ga[M + I] * gc[I];
                            ac += ga[I] * gc[M + I];
                        }
                        bfac = epsilon() + ab;
                        double ea[3] = {0.0, 0.0, 0.0}, eh[3] = {0.0, 0.0, 0.0}, gt[3], lt[3];
                        for (std::size_t d = 0; d < dim; ++d) {
                            ea[d] = pos[(qa * dim + d) * nw + w];
                            eh[d] = pos[(qc * dim + d) * nw + w];
                        }
                        double f;
                        entry(cell, ea, eh, ca, sa, cc, sc, f, gt, lt);
                        if (col[i_ae] != npos) derivs[col[i_ae] * nw + w] += inv * f * cb;
                        if (col[i_ah] != npos) derivs[col[i_ah] * nw + w] += inv * f * ac;
                        if (col[i_eps] != npos) derivs[col[i_eps] * nw + w] += inv * f;
                    }
                    // ∂φ/∂p_s = Σ_{k ∈ star s} cos(k·Δ).
                    std::fill(star_cos.begin(), star_cos.end(), 0.0);
                    for (std::size_t i = 0; i < n_k_; ++i)
                        star_cos[orbital_.star(i)] +=
                            orbital_.multiplicity(i) * (ca[i] * cc[i] + sa[i] * sc[i]);
                    for (std::size_t st = 0; st < S; ++st)
                        if (col[st] != npos) derivs[col[st] * nw + w] += inv * star_cos[st] * bfac;
                    if (!orbital_.has_polynomial()) continue;
                    for (std::size_t d = 0; d < dim; ++d)
                        x[d] = pos[(qa * dim + d) * nw + w] - pos[(qc * dim + d) * nw + w];
                    if (cell.is_periodic()) cell.min_image(x);
                    double r2 = 0.0;
                    for (std::size_t d = 0; d < dim; ++d) r2 += x[d] * x[d];
                    const double r = std::sqrt(r2);
                    for (std::size_t j = 0; j < orbital_.n_poly_params(); ++j) {
                        if (col[S + j] == npos) continue;
                        double h, dh, d2h;
                        orbital_.radial_param(j, r, h, dh, d2h);
                        derivs[col[S + j] * nw + w] += inv * h * bfac;
                    }
                }
        }
    }
}

bool PairingDeterminant::compute_parameter_gradient_derivatives(const WalkerSet& batch,
                                                                std::span<double> dgrad,
                                                                std::span<double> dlap) const {
    std::fill(dgrad.begin(), dgrad.end(), 0.0);
    std::fill(dlap.begin(), dlap.end(), 0.0);
    const std::size_t n_opt = num_optimizable_params();
    if (n_opt == 0) return true;
    if (localized_) {
        localized_parameter_gradient_derivatives(batch, dgrad, dlap);
        return true;
    }
    const std::size_t nw = batch.num_walkers(), np = batch.n_particles(), dim = batch.dim();
    const std::span<const double> pos = batch.positions();
    const SimulationCell& cell = batch.cell();
    const std::size_t S = orbital_.n_stars();
    const std::size_t stride = np * dim * nw;

    std::vector<std::size_t> opt;   // parameter index of each optimizable column
    for (std::size_t k = 0; k < params_.size(); ++k)
        if (!params_[k].is_fixed) opt.push_back(k);

    double del[3] = {0.0, 0.0, 0.0};
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        const Block& blk = blocks_[b];
        const Shape& s = shape_[b];
        const std::size_t n = s.n;
        // Per walker: ∂D, ∂(∂D), ∂(∂²D) of every optimizable parameter
        // ([k][a][c] and [k][a][c][d]); the extra orbitals have none.
        std::vector<double> dD(n_opt * n * n), dG(n_opt * n * n * dim), dL(n_opt * n * n * dim);
        RowMatrix Am(n, n), dDm(n, n), dAm(n, n);
        for (std::size_t w = 0; w < nw; ++w) {
            std::fill(dD.begin(), dD.end(), 0.0);
            std::fill(dG.begin(), dG.end(), 0.0);
            std::fill(dL.begin(), dL.end(), 0.0);
            for (std::size_t a = 0; a < s.n_rows; ++a)
                for (std::size_t c = 0; c < s.n_columns; ++c) {
                    const std::size_t qa = blk.rows.first + a, qc = blk.columns.first + c;
                    const double* ca = cos_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* sa = sin_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* cc = cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    const double* sc = sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    double r = 0.0;
                    if (orbital_.has_polynomial()) {
                        for (std::size_t d = 0; d < dim; ++d)
                            del[d] = pos[(qa * dim + d) * nw + w] - pos[(qc * dim + d) * nw + w];
                        if (cell.is_periodic()) cell.min_image(del);
                        double r2 = 0.0;
                        for (std::size_t d = 0; d < dim; ++d) r2 += del[d] * del[d];
                        r = std::sqrt(r2);
                    }
                    for (std::size_t k = 0; k < n_opt; ++k) {
                        const std::size_t pk = opt[k];
                        const std::size_t e = (k * n + a) * n + c;
                        if (pk < S) {
                            for (std::size_t i = 0; i < n_k_; ++i) {
                                if (orbital_.star(i) != pk) continue;
                                const double m = orbital_.multiplicity(i);
                                const double ck = ca[i] * cc[i] + sa[i] * sc[i];
                                const double sk = sa[i] * cc[i] - ca[i] * sc[i];
                                const double* kv = orbital_.k(i);
                                dD[e] += m * ck;
                                for (std::size_t d = 0; d < dim; ++d) {
                                    dG[e * dim + d] -= m * kv[d] * sk;
                                    dL[e * dim + d] -= m * kv[d] * kv[d] * ck;
                                }
                            }
                        } else {
                            double h, dh, d2h;
                            orbital_.radial_param(pk - S, r, h, dh, d2h);
                            dD[e] += h;
                            if (r < 1e-12) {
                                for (std::size_t d = 0; d < dim; ++d) dL[e * dim + d] += d2h;
                            } else {
                                for (std::size_t d = 0; d < dim; ++d) {
                                    const double u = del[d] / r;
                                    dG[e * dim + d] += dh * u;
                                    dL[e * dim + d] += d2h * u * u + dh / r * (1.0 - u * u);
                                }
                            }
                        }
                    }
                }

            const double* A = a_[b].data() + mat(b, w);
            const double* G = g_[b].data() + mat(b, w) * dim;
            const double* L = l_[b].data() + mat(b, w) * dim;
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) Am(i, j) = A[i * n + j];
            for (std::size_t k = 0; k < n_opt; ++k) {
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j) dDm(i, j) = dD[(k * n + i) * n + j];
                dAm.noalias() = -Am * dDm * Am;   // ∂A = −A (∂D) A
                double* og = dgrad.data() + k * stride;
                double* ol = dlap.data() + k * stride;
                // L = Lraw − G², so ∂L = ∂Lraw − 2 G ∂G.
                auto store = [&](std::size_t particle, std::size_t d, double dg_, double dl_) {
                    const std::size_t idx = (particle * dim + d) * nw + w;
                    og[idx] = dg_;
                    ol[idx] = dl_ - 2.0 * grad_c_[idx] * dg_;
                };
                for (std::size_t a = 0; a < s.n_rows; ++a)
                    for (std::size_t d = 0; d < dim; ++d) {
                        double dg_ = 0.0, dl_ = 0.0;
                        for (std::size_t c = 0; c < n; ++c) {
                            const std::size_t e = (a * n + c) * dim + d;
                            const std::size_t ek = ((k * n + a) * n + c) * dim + d;
                            dg_ += dAm(c, a) * G[e] + Am(c, a) * dG[ek];
                            dl_ += dAm(c, a) * L[e] + Am(c, a) * dL[ek];
                        }
                        store(blk.rows.first + a, d, dg_, dl_);
                    }
                for (std::size_t c = 0; c < s.n_columns; ++c)
                    for (std::size_t d = 0; d < dim; ++d) {
                        double dg_ = 0.0, dl_ = 0.0;
                        for (std::size_t a = 0; a < n; ++a) {
                            const double sign = a < s.n_rows ? -1.0 : 1.0;
                            const std::size_t e = (a * n + c) * dim + d;
                            const std::size_t ek = ((k * n + a) * n + c) * dim + d;
                            dg_ += sign * (dAm(c, a) * G[e] + Am(c, a) * dG[ek]);
                            dl_ += dAm(c, a) * L[e] + Am(c, a) * dL[ek];
                        }
                        store(blk.columns.first + c, d, dg_, dl_);
                    }
            }
        }
    }
    return true;
}

void PairingDeterminant::localized_parameter_gradient_derivatives(const WalkerSet& batch,
                                                                  std::span<double> dgrad,
                                                                  std::span<double> dlap) const {
    // ∂_θ of ∇ and ∇² of log|ψ| for Φ = φ B.  Per entry the θ-derivative of
    // (Φ, ∂_e Φ, ∂²_e Φ, ∂_h Φ, ∂²_h Φ) is the product rule of `combine` with
    //   θ_φ: (f, ∂f, ∂²f) → (∂φ/∂θ, ∂∂φ/∂θ, ∂∂²φ/∂θ), B unchanged;
    //   ε:   B → 1 (its derivatives 0);
    //   α_e: B → Σ c_I(e) b_I(h), with ∂_e, ∂²_e acting on c_I;
    //   α_h: B → Σ a_I(e) c_I(h), with ∂_h, ∂²_h acting on c_I;
    // then ∂A = −A (∂D) A as in the plain determinant, with the columns'
    // derivatives from gc_/lc_.
    const std::size_t n_opt = num_optimizable_params();
    const std::size_t nw = batch.num_walkers(), np = batch.n_particles(), dim = batch.dim();
    const std::span<const double> pos = batch.positions();
    const SimulationCell& cell = batch.cell();
    const std::size_t S = orbital_.n_stars();
    const std::size_t stride = np * dim * nw;
    const std::size_t i_ae = n_orbital_params_, i_ah = i_ae + 1, i_eps = i_ae + 2;

    std::vector<std::size_t> opt;   // parameter index of each optimizable column
    for (std::size_t k = 0; k < params_.size(); ++k)
        if (!params_[k].is_fixed) opt.push_back(k);

    double del[3] = {0.0, 0.0, 0.0}, x[3] = {0.0, 0.0, 0.0}, y[3] = {0.0, 0.0, 0.0};
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        const Block& blk = blocks_[b];
        const Shape& s = shape_[b];
        const std::size_t n = s.n, M = n_sites_[b], n_line = s.n_rows + s.n_columns;
        // Per particle: v, g, l, c, ∂c, ∂²c of its Gaussians, [(2 + 4 dim) M].
        const std::size_t gstride = (2 + 4 * dim) * M;
        std::vector<double> gauss(n_line * gstride);
        auto gv = [&](std::size_t j) { return gauss.data() + j * gstride; };
        auto gg = [&](std::size_t j) { return gv(j) + M; };
        auto gl = [&](std::size_t j) { return gv(j) + M + dim * M; };
        auto cv = [&](std::size_t j) { return gv(j) + M + 2 * dim * M; };
        auto cg = [&](std::size_t j) { return gv(j) + 2 * M + 2 * dim * M; };
        auto cl = [&](std::size_t j) { return gv(j) + 2 * M + 3 * dim * M; };
        std::vector<double> dD(n_opt * n * n), dG(n_opt * n * n * dim), dL(n_opt * n * n * dim),
            dGc(n_opt * n * n * dim), dLc(n_opt * n * n * dim);
        RowMatrix Am(n, n), dDm(n, n), dAm(n, n);
        for (std::size_t w = 0; w < nw; ++w) {
            for (std::size_t j = 0; j < n_line; ++j) {
                const bool row = j < s.n_rows;
                const std::size_t q = row ? blk.rows.first + j : blk.columns.first + (j - s.n_rows);
                for (std::size_t d = 0; d < dim; ++d) x[d] = pos[(q * dim + d) * nw + w];
                site_gaussians(cell, b, x, row ? alpha_e() : alpha_h(), gv(j), gg(j), gl(j), cv(j),
                               cg(j), cl(j));
            }
            for (std::size_t a = 0; a < s.n_rows; ++a)
                for (std::size_t c = 0; c < s.n_columns; ++c) {
                    const std::size_t qa = blk.rows.first + a, qc = blk.columns.first + c;
                    const std::size_t jc = s.n_rows + c;
                    const double* ca = cos_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* sa = sin_.data() + (w * n_slots_ + slot_[qa]) * n_k_;
                    const double* cc = cos_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    const double* sc = sin_.data() + (w * n_slots_ + slot_[qc]) * n_k_;
                    for (std::size_t d = 0; d < dim; ++d) {
                        x[d] = pos[(qa * dim + d) * nw + w];
                        y[d] = pos[(qc * dim + d) * nw + w];
                    }
                    double f, df[3], d2f[3];
                    entry(cell, x, y, ca, sa, cc, sc, f, df, d2f);
                    const SiteSums full =
                        site_sums(M, epsilon(), gv(a), gg(a), gl(a), gv(jc), gg(jc), gl(jc));
                    double r = 0.0;
                    if (orbital_.has_polynomial()) {
                        for (std::size_t d = 0; d < dim; ++d) del[d] = x[d] - y[d];
                        if (cell.is_periodic()) cell.min_image(del);
                        double r2 = 0.0;
                        for (std::size_t d = 0; d < dim; ++d) r2 += del[d] * del[d];
                        r = std::sqrt(r2);
                    }
                    for (std::size_t k = 0; k < n_opt; ++k) {
                        const std::size_t pk = opt[k];
                        const std::size_t e = (k * n + a) * n + c;
                        double* out_v = &dD[e];
                        double* out_ge = &dG[e * dim];
                        double* out_le = &dL[e * dim];
                        double* out_gh = &dGc[e * dim];
                        double* out_lh = &dLc[e * dim];
                        if (pk == i_eps) {
                            SiteSums unit;
                            unit.b = 1.0;
                            combine(f, df, d2f, unit, out_v, out_ge, out_le, out_gh, out_lh);
                        } else if (pk == i_ae) {
                            const SiteSums sa_ =
                                site_sums(M, 0.0, cv(a), cg(a), cl(a), gv(jc), gg(jc), gl(jc));
                            combine(f, df, d2f, sa_, out_v, out_ge, out_le, out_gh, out_lh);
                        } else if (pk == i_ah) {
                            const SiteSums sh_ =
                                site_sums(M, 0.0, gv(a), gg(a), gl(a), cv(jc), cg(jc), cl(jc));
                            combine(f, df, d2f, sh_, out_v, out_ge, out_le, out_gh, out_lh);
                        } else {
                            // ∂φ/∂θ and its Δ-derivatives, as in the plain determinant.
                            double h = 0.0, hg[3] = {0.0, 0.0, 0.0}, hl[3] = {0.0, 0.0, 0.0};
                            if (pk < S) {
                                for (std::size_t i = 0; i < n_k_; ++i) {
                                    if (orbital_.star(i) != pk) continue;
                                    const double m = orbital_.multiplicity(i);
                                    const double ck = ca[i] * cc[i] + sa[i] * sc[i];
                                    const double sk = sa[i] * cc[i] - ca[i] * sc[i];
                                    const double* kv = orbital_.k(i);
                                    h += m * ck;
                                    for (std::size_t d = 0; d < dim; ++d) {
                                        hg[d] -= m * kv[d] * sk;
                                        hl[d] -= m * kv[d] * kv[d] * ck;
                                    }
                                }
                            } else {
                                double dh, d2h;
                                orbital_.radial_param(pk - S, r, h, dh, d2h);
                                if (r < 1e-12) {
                                    for (std::size_t d = 0; d < dim; ++d) hl[d] = d2h;
                                } else {
                                    for (std::size_t d = 0; d < dim; ++d) {
                                        const double u = del[d] / r;
                                        hg[d] = dh * u;
                                        hl[d] = d2h * u * u + dh / r * (1.0 - u * u);
                                    }
                                }
                            }
                            combine(h, hg, hl, full, out_v, out_ge, out_le, out_gh, out_lh);
                        }
                    }
                }

            const double* A = a_[b].data() + mat(b, w);
            const double* G = g_[b].data() + mat(b, w) * dim;
            const double* L = l_[b].data() + mat(b, w) * dim;
            const double* Gc = gc_[b].data() + mat(b, w) * dim;
            const double* Lc = lc_[b].data() + mat(b, w) * dim;
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) Am(i, j) = A[i * n + j];
            for (std::size_t k = 0; k < n_opt; ++k) {
                for (std::size_t i = 0; i < n; ++i)
                    for (std::size_t j = 0; j < n; ++j) dDm(i, j) = dD[(k * n + i) * n + j];
                dAm.noalias() = -Am * dDm * Am;   // ∂A = −A (∂D) A
                double* og = dgrad.data() + k * stride;
                double* ol = dlap.data() + k * stride;
                // L = Lraw − G², so ∂L = ∂Lraw − 2 G ∂G.
                auto store = [&](std::size_t particle, std::size_t d, double dg_, double dl_) {
                    const std::size_t idx = (particle * dim + d) * nw + w;
                    og[idx] = dg_;
                    ol[idx] = dl_ - 2.0 * grad_c_[idx] * dg_;
                };
                for (std::size_t a = 0; a < s.n_rows; ++a)
                    for (std::size_t d = 0; d < dim; ++d) {
                        double dg_ = 0.0, dl_ = 0.0;
                        for (std::size_t c = 0; c < n; ++c) {
                            const std::size_t e = (a * n + c) * dim + d;
                            const std::size_t ek = ((k * n + a) * n + c) * dim + d;
                            dg_ += dAm(c, a) * G[e] + Am(c, a) * dG[ek];
                            dl_ += dAm(c, a) * L[e] + Am(c, a) * dL[ek];
                        }
                        store(blk.rows.first + a, d, dg_, dl_);
                    }
                for (std::size_t c = 0; c < s.n_columns; ++c)
                    for (std::size_t d = 0; d < dim; ++d) {
                        double dg_ = 0.0, dl_ = 0.0;
                        for (std::size_t a = 0; a < n; ++a) {
                            const std::size_t e = (a * n + c) * dim + d;
                            const std::size_t ek = ((k * n + a) * n + c) * dim + d;
                            dg_ += dAm(c, a) * Gc[e] + Am(c, a) * dGc[ek];
                            dl_ += dAm(c, a) * Lc[e] + Am(c, a) * dLc[ek];
                        }
                        store(blk.columns.first + c, d, dg_, dl_);
                    }
            }
        }
    }
}

}  // namespace alea
