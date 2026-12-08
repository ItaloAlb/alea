// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "hamiltonian/composite_pair.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "population/particle_batch.h"
#include "population/wigner_seitz_exterior.h"

namespace alea {

namespace {

std::string pair_label(const std::string& label, const ParticleGroup& a, const ParticleGroup& b) {
    return label + " [" + a.name + ", " + b.name + "]";
}

void require_epsilon(double epsilon, const std::string& where) {
    if (!std::isfinite(epsilon) || epsilon <= 0.0)
        throw std::invalid_argument(where + ": epsilon must be finite and positive, got " +
                                    std::to_string(epsilon));
}

// Heights closer than this are one height (composite_pair.h).
double height_tolerance(double largest_height) noexcept {
    return 1e-12 * (1.0 + largest_height);
}

// Σ_k R_k⁻¹ (a1 + a3 R_k⁻² + a5 R_k⁻⁴) at r² (header).
inline double rows_value(const CompositePairRow* rows, std::size_t n_rows, double r2) noexcept {
    double v = 0.0;
    for (std::size_t k = 0; k < n_rows; ++k) {
        const CompositePairRow& row = rows[k];
        const double inv = 1.0 / std::sqrt(r2 + row.h2);
        const double inv2 = inv * inv;
        v += inv * (row.a1 + inv2 * (row.a3 + inv2 * row.a5));
    }
    return v;
}

}  // namespace

CompositePairChannel rigid_charge_channel(const ParticleGroup& a,
                                          std::span<const PointCharge> charges_a,
                                          const ParticleGroup& b,
                                          std::span<const PointCharge> charges_b,
                                          double epsilon, const std::string& label) {
    const std::string where = pair_label(label, a, b);
    require_epsilon(epsilon, where);
    double largest_height = 0.0;
    auto check_group = [&](const ParticleGroup& g, std::span<const PointCharge> charges) {
        if (charges.empty())
            throw std::invalid_argument(label + ": group " + g.name + " has no constituents");
        double total = 0.0, magnitude = 0.0;
        for (const PointCharge& c : charges) {
            if (!std::isfinite(c.charge) || !std::isfinite(c.height))
                throw std::invalid_argument(label + ": group " + g.name +
                                            " has a non-finite charge or height");
            total += c.charge;
            magnitude += std::abs(c.charge);
            largest_height = std::max(largest_height, std::abs(c.height));
        }
        // A charged composite has a 1/r tail: that is the Coulomb family's
        // (Ewald under PBC), not this term's.
        if (std::abs(total) > 1e-12 * magnitude)
            throw std::invalid_argument(label + ": group " + g.name +
                                        " is not neutral (total charge " +
                                        std::to_string(total) + "); every composite must "
                                        "have zero total charge");
    };
    check_group(a, charges_a);
    check_group(b, charges_b);

    const double tolerance = height_tolerance(largest_height);
    CompositePairChannel channel{a, b, {}};
    for (const PointCharge& qa : charges_a)
        for (const PointCharge& qb : charges_b) {
            double h = std::abs(qa.height - qb.height);
            if (h <= tolerance) h = 0.0;
            const double a1 = qa.charge * qb.charge / epsilon;
            const double h2 = h * h;
            auto row = std::find_if(channel.rows.begin(), channel.rows.end(),
                                    [h2](const CompositePairRow& k) { return k.h2 == h2; });
            if (row == channel.rows.end())
                channel.rows.push_back({h2, a1, 0.0, 0.0});
            else
                row->a1 += a1;
        }

    // The 1/r core R_ab = Σ_{same height} q_i q_j / ε (header).
    double residue = 0.0;
    for (const CompositePairRow& k : channel.rows)
        if (k.h2 == 0.0) residue += k.a1;
    if (residue < 0.0)
        throw std::invalid_argument(
            where + ": opposite charges of the two groups at the same height give an "
            "attractive 1/r core (" + std::to_string(residue) + "/r): the pair falls to the "
            "centre and has no ground state.  Constituents of opposite sign sharing a plane "
            "describe a rearrangement of carriers, not an interaction between composites.");
    return channel;
}

CompositePairChannel point_dipole_channel(const ParticleGroup& a, double dipole_a,
                                          double height_a, const ParticleGroup& b,
                                          double dipole_b, double height_b, double epsilon,
                                          const std::string& label) {
    const std::string where = pair_label(label, a, b);
    require_epsilon(epsilon, where);
    if (!std::isfinite(dipole_a) || !std::isfinite(dipole_b) || !std::isfinite(height_a) ||
        !std::isfinite(height_b))
        throw std::invalid_argument(where + ": dipoles and heights must be finite");
    double h = std::abs(height_a - height_b);
    if (h <= height_tolerance(std::max(std::abs(height_a), std::abs(height_b)))) h = 0.0;
    const double c = dipole_a * dipole_b / epsilon;
    CompositePairChannel channel{a, b, {}};
    if (c == 0.0) return channel;
    if (h == 0.0 && c < 0.0)
        throw std::invalid_argument(
            where + ": antiparallel point dipoles in one plane attract as " +
            std::to_string(c) + "/r^3: the pair falls to the centre and has no ground "
            "state.  Put the groups in different planes (`z`), or use rigid_charges.");
    const double h2 = h * h;
    channel.rows.push_back({h2, 0.0, c, -3.0 * c * h2});
    return channel;
}

CompositePairTerm::CompositePairTerm(std::string name, std::vector<CompositePairChannel> channels,
                                     const SimulationCell& cell)
    : name_(std::move(name)), channels_(std::move(channels)) {
    if (cell.dim() != 2)
        throw std::invalid_argument(name_ + ": composite particles move in a plane, so the term "
                                    "needs a 2-D cell (got " + std::to_string(cell.dim()) +
                                    "-D)");
    for (std::size_t c = 0; c < channels_.size(); ++c) {
        CompositePairChannel& channel = channels_[c];
        const std::string where = pair_label(name_, channel.a, channel.b);
        for (std::size_t other = 0; other < c; ++other) {
            const CompositePairChannel& seen = channels_[other];
            if ((seen.a == channel.a && seen.b == channel.b) ||
                (seen.a == channel.b && seen.b == channel.a))
                throw std::invalid_argument(where + ": the pair of groups appears twice");
        }
        // Merge rows of equal height, drop empty ones, and order by h² so that
        // the core (h = 0), if any, is the first row.
        std::vector<CompositePairRow> merged;
        for (const CompositePairRow& row : channel.rows) {
            if (!std::isfinite(row.h2) || !std::isfinite(row.a1) || !std::isfinite(row.a3) ||
                !std::isfinite(row.a5) || row.h2 < 0.0)
                throw std::invalid_argument(where + ": a row has a non-finite coefficient or a "
                                            "negative squared height");
            auto same = std::find_if(merged.begin(), merged.end(),
                                     [&](const CompositePairRow& k) { return k.h2 == row.h2; });
            if (same == merged.end()) {
                merged.push_back(row);
            } else {
                same->a1 += row.a1;
                same->a3 += row.a3;
                same->a5 += row.a5;
            }
        }
        std::erase_if(merged, [](const CompositePairRow& k) {
            return k.a1 == 0.0 && k.a3 == 0.0 && k.a5 == 0.0;
        });
        std::sort(merged.begin(), merged.end(),
                  [](const CompositePairRow& x, const CompositePairRow& y) { return x.h2 < y.h2; });
        // The most singular power of the core sets its sign as r → 0.
        if (!merged.empty() && merged.front().h2 == 0.0) {
            const CompositePairRow& core = merged.front();
            const double leading = core.a5 != 0.0 ? core.a5 : (core.a3 != 0.0 ? core.a3 : core.a1);
            if (leading < 0.0)
                throw std::invalid_argument(where + ": attractive core at r -> 0; the pair falls "
                                            "to the centre and has no ground state");
        }
        channel.rows = std::move(merged);
    }

    tail_pair_density_.assign(channels_.size(), 0.0);
    if (!cell.is_periodic()) return;
    for (std::size_t c = 0; c < channels_.size(); ++c) {
        const CompositePairChannel& channel = channels_[c];
        double sum_a1 = 0.0, magnitude = 0.0;
        for (const CompositePairRow& k : channel.rows) {
            sum_a1 += k.a1;
            magnitude += std::abs(k.a1);
        }
        if (std::abs(sum_a1) > 1e-12 * magnitude)
            throw std::invalid_argument(
                pair_label(name_, channel.a, channel.b) + ": the 1/r parts do not cancel "
                "(sum " + std::to_string(sum_a1) + "), so v decays as 1/r and its sum over "
                "periodic images diverges; a periodic cell needs neutral composites");
        const double outside = wigner_seitz_exterior_integral(
            cell, [&](double rho) { return radial_tail(c, rho); });
        const auto n_a = static_cast<double>(channel.a.size());
        const auto n_b = static_cast<double>(channel.b.size());
        const double pairs = channel.a == channel.b ? 0.5 * n_a * n_a : n_a * n_b;
        tail_ += pairs / cell.volume() * outside;
        tail_pair_density_[c] = outside / cell.volume();
    }
}

double CompositePairTerm::pair_value(std::size_t channel, double r) const noexcept {
    const auto& rows = channels_[channel].rows;
    return rows_value(rows.data(), rows.size(), r * r);
}

double CompositePairTerm::slope_over_r(std::size_t channel, double r) const noexcept {
    const double r2 = r * r;
    double slope = 0.0;
    for (const CompositePairRow& k : channels_[channel].rows) {
        const double inv = 1.0 / std::sqrt(r2 + k.h2);
        const double inv2 = inv * inv;
        slope -= inv * inv2 * (k.a1 + inv2 * (3.0 * k.a3 + inv2 * 5.0 * k.a5));
    }
    return slope;
}

double CompositePairTerm::radial_tail(std::size_t channel, double rho) const noexcept {
    double f = 0.0;
    for (const CompositePairRow& k : channels_[channel].rows) {
        const double big_r = std::sqrt(rho * rho + k.h2);
        // −a1 (R − ρ) with R − ρ = h²/(R + ρ); Σ a1 = 0 removed the −a1 ρ parts.
        f += -k.a1 * k.h2 / (big_r + rho) + k.a3 / big_r + k.a5 / (3.0 * big_r * big_r * big_r);
    }
    return f;
}

void CompositePairTerm::evaluate_potential(const ParticleBatch& batch, std::span<double> v_out,
                                           std::size_t w_begin, std::size_t w_end) const {
    const std::size_t nw = batch.num_walkers();  // global stride
    if (w_end > nw) w_end = nw;
    const BatchedDistanceTable& dt = batch.dist_tables();
    double* __restrict v = v_out.data();
    for (const CompositePairChannel& channel : channels_) {
        const CompositePairRow* rows = channel.rows.data();
        const std::size_t n_rows = channel.rows.size();
        if (n_rows == 0) continue;
        // v(r) over the contiguous walker row of pair (i, j), each pair's rows
        // summed before it is added (their 1/r parts cancel); r is the
        // minimum-image distance in a periodic cell.
        auto add_pair = [&](std::size_t i, std::size_t j) {
            const double* __restrict r = dt.row(i, j).data();
#pragma omp simd
            for (std::size_t w = w_begin; w < w_end; ++w)
                v[w] += rows_value(rows, n_rows, r[w] * r[w]);
        };
        if (channel.a == channel.b) {
            for (std::size_t i = channel.a.first; i < channel.a.last; ++i)
                for (std::size_t j = i + 1; j < channel.a.last; ++j) add_pair(i, j);
        } else {
            for (std::size_t i = channel.a.first; i < channel.a.last; ++i)
                for (std::size_t j = channel.b.first; j < channel.b.last; ++j) add_pair(i, j);
        }
    }
    if (tail_ != 0.0)
        for (std::size_t w = w_begin; w < w_end; ++w) v[w] += tail_;
}

double CompositePairTerm::delta_potential_particle(ParticleBatch& configs, std::size_t p,
                                                   std::size_t k,
                                                   std::span<const double> proposed,
                                                   std::span<double>) const {
    double delta = 0.0;
    for (std::size_t c = 0; c < channels_.size(); ++c)
        delta += radial_particle_delta(configs, p, k, proposed, channels_[c].a, channels_[c].b,
                                       [this, c](double r) { return pair_value(c, r); });
    return delta;
}

double CompositePairTerm::bead_energy(const ParticleBatch& configs, std::size_t w, std::size_t p,
                                      std::span<const double> position, std::size_t n_rows,
                                      std::size_t skip) const {
    double energy = 0.0;
    for (std::size_t c = 0; c < channels_.size(); ++c) {
        const CompositePairChannel& channel = channels_[c];
        const ParticleGroup* partners = nullptr;
        if (channel.a.contains(p)) partners = &channel.b;
        else if (channel.b.contains(p)) partners = &channel.a;
        if (partners == nullptr) continue;
        std::size_t counted = 0;
        energy += radial_bead_energy(configs, w, p, position, n_rows, skip, *partners,
                                     [this, c](double r) { return pair_value(c, r); }, counted);
        // E_tail(a, a) = c N²/2 gains c (n + ½); E_tail(a, b) = c N_a N_b gains c n_b.
        const double added = channel.a == channel.b ? static_cast<double>(counted) + 0.5
                                                    : static_cast<double>(counted);
        energy += tail_pair_density_[c] * added;
    }
    return energy;
}

void CompositePairTerm::configuration_gradient(const ParticleBatch& configs, std::size_t w,
                                               std::size_t p, std::size_t n_rows,
                                               std::size_t skip, std::span<double> out) const {
    for (std::size_t c = 0; c < channels_.size(); ++c)
        radial_configuration_gradient(configs, w, p, n_rows, skip, channels_[c].a, channels_[c].b,
                                      [this, c](double r) { return slope_over_r(c, r); }, out);
}

void CompositePairTerm::bead_gradient(const ParticleBatch& configs, std::size_t w, std::size_t p,
                                      std::span<const double> position, std::size_t n_rows,
                                      std::size_t skip, std::span<double> self,
                                      std::span<double> rows) const {
    for (std::size_t c = 0; c < channels_.size(); ++c)
        radial_bead_gradient(configs, w, p, position, n_rows, skip, channels_[c].a, channels_[c].b,
                             [this, c](double r) { return slope_over_r(c, r); }, self, rows);
}

std::size_t CompositePairTerm::channel_of(const ParticleGroup& a,
                                          const ParticleGroup& b) const noexcept {
    for (std::size_t c = 0; c < channels_.size(); ++c) {
        const CompositePairChannel& channel = channels_[c];
        if ((channel.a == a && channel.b == b) || (channel.a == b && channel.b == a)) return c;
    }
    return channels_.size();
}

double CompositePairTerm::coulomb_cusp_residue(const ParticleGroup& a,
                                               const ParticleGroup& b) const {
    const std::size_t c = channel_of(a, b);
    if (c == channels_.size() || channels_[c].rows.empty()) return 0.0;
    const CompositePairRow& core = channels_[c].rows.front();
    if (core.h2 != 0.0 || core.a3 != 0.0 || core.a5 != 0.0) return 0.0;
    return core.a1;
}

PowerLawCore CompositePairTerm::power_law_core(const ParticleGroup& a,
                                               const ParticleGroup& b) const {
    const std::size_t c = channel_of(a, b);
    if (c == channels_.size() || channels_[c].rows.empty()) return {};
    const CompositePairRow& core = channels_[c].rows.front();
    if (core.h2 != 0.0) return {};
    if (core.a5 != 0.0) return {core.a5, 5.0};
    if (core.a3 != 0.0) return {core.a3, 3.0};
    return {};
}

bool CompositePairTerm::groups_fit(std::size_t np) const noexcept {
    for (const CompositePairChannel& channel : channels_)
        if (channel.a.first > channel.a.last || channel.b.first > channel.b.last ||
            channel.a.last > np || channel.b.last > np)
            return false;
    return true;
}

// The conditions of the torus identity are in the header (What PIMC gets);
// what depends on the run is only that the cell is periodic and the groups
// are rows of it.
bool CompositePairTerm::supports_periodic_virial(const SimulationCell& cell,
                                                 std::size_t np) const noexcept {
    return cell.is_periodic() && cell.dim() == 2 && groups_fit(np);
}

std::unique_ptr<PotentialGradientWorkspace>
CompositePairTerm::make_potential_gradient_workspace(const ParticleBatch& batch) const {
    if (!groups_fit(batch.n_particles()))
        throw std::invalid_argument(name_ + ": the potential gradient groups do not fit the batch");
    return HamiltonianComponent::make_potential_gradient_workspace(batch);
}

void CompositePairTerm::evaluate_potential_gradient(const ParticleBatch& batch,
                                                    std::span<double> out,
                                                    PotentialGradientWorkspace& workspace,
                                                    std::size_t w_begin, std::size_t w_end) const {
    w_end = workspace.checked_end(batch, *this, out, w_begin, w_end);
    const std::size_t nw = batch.num_walkers(), dim = batch.dim();
    const auto positions = batch.positions();  // [np * dim * nw]
    const SimulationCell& cell = batch.cell();
    for (std::size_t c = 0; c < channels_.size(); ++c) {
        const CompositePairChannel& channel = channels_[c];
        auto add_pair = [&](std::size_t i, std::size_t j) {
            for (std::size_t w = w_begin; w < w_end; ++w) {
                double delta[SimulationCell::kMaxDim];  // [dim] Δ = r_i − r_j, minimum image
                for (std::size_t d = 0; d < dim; ++d)
                    delta[d] = positions[(i * dim + d) * nw + w] - positions[(j * dim + d) * nw + w];
                const double r2 = cell.min_image_dist2(delta);
                if (r2 == 0.0) continue;  // coincidence: no force, or V = +∞ (header)
                const double g = slope_over_r(c, std::sqrt(r2));
                for (std::size_t d = 0; d < dim; ++d) {
                    out[(i * dim + d) * nw + w] += g * delta[d];
                    out[(j * dim + d) * nw + w] -= g * delta[d];
                }
            }
        };
        if (channel.a == channel.b) {
            for (std::size_t i = channel.a.first; i < channel.a.last; ++i)
                for (std::size_t j = i + 1; j < channel.a.last; ++j) add_pair(i, j);
        } else {
            for (std::size_t i = channel.a.first; i < channel.a.last; ++i)
                for (std::size_t j = channel.b.first; j < channel.b.last; ++j) add_pair(i, j);
        }
    }
}

}  // namespace alea
