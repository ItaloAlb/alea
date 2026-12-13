// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "estimators/group_winding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "pimc/winding.h"

namespace alea {

namespace {

constexpr char kAxes[] = "xyz";

// Cartesian label of component (a, b): "xy", "yx", ...
std::string axis_pair(std::size_t a, std::size_t b) {
    return std::string(1, kAxes[a]) + kAxes[b];
}

}  // namespace

GroupWinding::GroupWinding(std::span<const ParticleGroup> groups,
                           std::span<const std::string> measured, const SimulationCell& cell,
                           int n_max)
    : dim_(cell.dim()) {
    if (!cell.is_periodic())
        throw std::runtime_error("group_winding: winding numbers need a periodic cell");
    if (n_max < 1 || n_max > 1000)
        throw std::runtime_error("group_winding: n_max must lie in [1, 1000]");
    n_max_ = static_cast<std::size_t>(n_max);

    std::size_t n_rows = 0;
    for (const ParticleGroup& g : groups) n_rows = std::max(n_rows, g.last);
    std::vector<const ParticleGroup*> chosen;
    if (measured.empty()) {
        for (const ParticleGroup& g : groups)
            if (g.last > g.first) chosen.push_back(&g);
    } else {
        for (const std::string& name : measured) {
            const auto it = std::find_if(groups.begin(), groups.end(),
                                         [&](const ParticleGroup& g) { return g.name == name; });
            if (it == groups.end())
                throw std::runtime_error("group_winding: unknown group '" + name + "'");
            if (it->last <= it->first)
                throw std::runtime_error("group_winding: group '" + name + "' has no particles");
            if (std::find(chosen.begin(), chosen.end(), &*it) != chosen.end())
                throw std::runtime_error("group_winding: group '" + name + "' is listed twice");
            chosen.push_back(&*it);
        }
    }
    if (chosen.empty()) throw std::runtime_error("group_winding: no group with particles");

    const std::size_t n_groups = chosen.size();
    group_of_row_.assign(n_rows, n_groups);
    for (std::size_t g = 0; g < n_groups; ++g) {
        names_.push_back(chosen[g]->name);
        for (std::size_t row = chosen[g]->first; row < chosen[g]->last; ++row) group_of_row_[row] = g;
    }

    // Tensor blocks g ≤ h, then n2 (g ≤ h), then the histograms of g < h.
    std::size_t tensor = 0;
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g; h < n_groups; ++h)
            tensor += g == h ? winding_tensor_size(dim_) : dim_ * dim_;
    const std::size_t pairs = n_groups * (n_groups + 1) / 2;
    const std::size_t histogram_pairs = n_groups * (n_groups - 1) / 2;
    n2_offset_ = tensor;
    histogram_offset_ = tensor + pairs;
    width_ = histogram_offset_ + histogram_pairs * (dim_ + 1) * (bins() * bins() + 1);

    lattice_.assign(n_groups * dim_, 0.0);
    cartesian_.assign(n_groups * dim_, 0.0);
    accumulated_.assign(width_, 0.0);
    block_values_.assign(width_, 0.0);
}

void GroupWinding::configure_reblocking(std::size_t blocks) {
    if (reblocking_storage_bytes(blocks) > EstimatorReblocking::kMaxHistoryBytes)
        throw std::runtime_error("group_winding: history including signs exceeds 64 MiB per "
                                 "replica; lower n_max or the number of blocks");
    reblocking_.configure(blocks, width_);
}

std::size_t GroupWinding::reblocking_storage_bytes(std::size_t blocks) const {
    // The sign history of a possible signed run included, as the other estimators.
    return EstimatorReblocking::storage_bytes(blocks, width_ + 1);
}

void GroupWinding::skip_measurement(std::size_t n) {
    if (!reblocking_.signed_mode())
        throw std::logic_error("group_winding: skip_measurement needs signed weights");
    absolute_weight_ += static_cast<double>(n);
}

void GroupWinding::start_block() {
    std::fill(accumulated_.begin(), accumulated_.end(), 0.0);
    weight_ = absolute_weight_ = 0.0;
}

void GroupWinding::accumulate(const ParticleBatch&, std::span<const double>) {
    throw std::logic_error("group_winding measures whole paths (accumulate_path)");
}

void GroupWinding::accumulate_path(const PathSet& path, double weight) {
    if (!std::isfinite(weight) || (weight < 0.0 && !reblocking_.signed_mode()))
        throw std::runtime_error("group_winding: weights must be finite and nonnegative");
    if (path.dim() != dim_ || path.active_particles() > group_of_row_.size())
        throw std::runtime_error("group_winding: path does not match the system");
    const std::size_t n_groups = names_.size();
    group_winding_measure(path, group_of_row_, n_groups, lattice_, cartesian_);
    const std::size_t n = path.active_particles();
    const double inv_n = n == 0 ? 0.0 : 1.0 / static_cast<double>(n);  // per particle
    const double* W = cartesian_.data();  // [group * dim]
    const double* L = lattice_.data();    // [group * dim]

    std::size_t at = 0;
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g; h < n_groups; ++h) {
            if (g == h) {
                for (std::size_t c = 0; c < winding_tensor_size(dim_); ++c) {
                    std::size_t a = 0, b = 0;
                    winding_tensor_indices(c, a, b);
                    accumulated_[at++] += weight * W[g * dim_ + a] * W[g * dim_ + b] * inv_n;
                }
            } else {
                for (std::size_t a = 0; a < dim_; ++a)
                    for (std::size_t b = 0; b < dim_; ++b)
                        accumulated_[at++] += weight * W[g * dim_ + a] * W[h * dim_ + b] * inv_n;
            }
        }
    const double inv_nd = inv_n / static_cast<double>(dim_);
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g; h < n_groups; ++h) {
            double dot = 0.0;
            for (std::size_t k = 0; k < dim_; ++k) dot += L[g * dim_ + k] * L[h * dim_ + k];
            accumulated_[at++] += weight * dot * inv_nd;
        }
    // Histograms: one count per direction in the pooled one (normalized by dim
    // in stop_block) and one in that direction's own.
    const std::size_t B = bins(), stride = B * B + 1;
    const auto in_range = [&](double v) { return std::abs(v) <= static_cast<double>(n_max_); };
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g + 1; h < n_groups; ++h) {
            for (std::size_t k = 0; k < dim_; ++k) {
                const double ng = L[g * dim_ + k], nh = L[h * dim_ + k];
                std::size_t bin = B * B;  // the overflow slot
                if (in_range(ng) && in_range(nh))
                    bin = static_cast<std::size_t>(ng + static_cast<double>(n_max_)) * B +
                          static_cast<std::size_t>(nh + static_cast<double>(n_max_));
                accumulated_[at + bin] += weight;                     // pooled
                accumulated_[at + (k + 1) * stride + bin] += weight;  // direction k
            }
            at += (dim_ + 1) * stride;
        }
    weight_ += weight;
    absolute_weight_ += 1.0;
}

void GroupWinding::stop_block() {
    if (!reblocking_.enabled())
        throw std::logic_error("group_winding: a PIMC estimator, configure_reblocking first");
    // Signed: Σ w O / Σ|w| over every measurement (skipped ones included), with
    // the block's mean sign; unsigned: Σ O / n.
    const double normalization = reblocking_.signed_mode() ? absolute_weight_ : weight_;
    std::fill(block_values_.begin(), block_values_.end(), 0.0);
    if (normalization > 0.0) {
        for (std::size_t i = 0; i < width_; ++i) block_values_[i] = accumulated_[i] / normalization;
        const std::size_t stride = bins() * bins() + 1;
        for (std::size_t at = histogram_offset_; at < width_; at += (dim_ + 1) * stride)
            for (std::size_t i = 0; i < stride; ++i)
                block_values_[at + i] /= static_cast<double>(dim_);  // pooled: dim counts each
    }
    reblocking_.append(block_values_, reblocking_.signed_mode() && absolute_weight_ > 0.0
                                          ? weight_ / absolute_weight_
                                          : 1.0);
}

void GroupWinding::collect(const Estimator& other) {
    const auto* source = dynamic_cast<const GroupWinding*>(&other);
    if (!source) throw std::runtime_error("group_winding: estimator type mismatch");
    if (names_ != source->names_ || group_of_row_ != source->group_of_row_ ||
        dim_ != source->dim_ || n_max_ != source->n_max_)
        throw std::runtime_error("group_winding: cannot collect different groups or ranges");
    reblocking_.collect(source->reblocking_);
}

void GroupWinding::finalize(RunResult& out) const {
    const std::size_t n_groups = names_.size();
    bool first_history = true;
    const auto element = [&](const std::string& name, std::size_t offset) {
        reblocking_.emit(out, name, offset, 1);
        if (reblocking_.signed_mode()) {
            reblocking_.emit_ratio_history(out, name, offset, 1.0,
                                           first_history ? "group_winding_denominator_blocks" : "");
            first_history = false;
        } else {
            reblocking_.emit_unsigned_history(out, name + "_blocks", offset);
        }
    };
    std::size_t at = 0;
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g; h < n_groups; ++h) {
            const std::string pair = names_[g] + "_" + names_[h];
            if (g == h) {
                for (std::size_t c = 0; c < winding_tensor_size(dim_); ++c)
                    element("group_winding_tensor_" + pair + "_" + winding_tensor_label(c), at++);
            } else {
                for (std::size_t a = 0; a < dim_; ++a)
                    for (std::size_t b = 0; b < dim_; ++b)
                        element("group_winding_tensor_" + pair + "_" + axis_pair(a, b), at++);
            }
        }
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g; h < n_groups; ++h)
            element("group_winding_n2_" + names_[g] + "_" + names_[h], at++);

    const std::size_t B = bins(), stride = B * B + 1;
    for (std::size_t g = 0; g < n_groups; ++g)
        for (std::size_t h = g + 1; h < n_groups; ++h) {
            const std::string name = "group_winding_histogram_" + names_[g] + "_" + names_[h];
            for (std::size_t k = 0; k <= dim_; ++k) {
                const std::string which = k == 0 ? name : name + "_a" + std::to_string(k);
                reblocking_.emit(out, which, at + k * stride, B * B);
                reblocking_.emit(out, which + "_overflow", at + k * stride + B * B, 1);
            }
            at += (dim_ + 1) * stride;
        }
    if (n_groups > 1) {
        std::vector<double> n(B);
        for (std::size_t i = 0; i < B; ++i)
            n[i] = static_cast<double>(i) - static_cast<double>(n_max_);
        out.add_series("group_winding_histogram_n", std::move(n));
        out.add_metadata("group_winding_histogram_layout",
                         "row-major (2 n_max + 1)^2: row = first group's n, column = second "
                         "group's n, both from -n_max (group_winding_histogram_n); pooled over "
                         "the cell directions, _a<k> along cell vector a_k");
    }
}

}  // namespace alea
