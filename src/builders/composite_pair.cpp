// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

// `type: rigid_charges` and `type: point_dipoles` → one CompositePairTerm per
// spec, with a channel for every pair of the listed groups (a group with
// itself included).  Heights follow the convention of the layered pair terms
// (coulomb, rytova_keldysh): a group's plane is its particles' `z`.  A rigid
// charge sits at that `z` plus its own height; a point dipole sits at `z`.
// The terms carry their own periodic form (minimum image plus a continuum
// tail outside the Wigner–Seitz cell) and are never part of the Ewald sum.
#include "builders/hamiltonian_builders.h"

#include <sstream>
#include <string>
#include <vector>

#include "hamiltonian/composite_pair.h"
#include "io/logger.h"

namespace alea {

namespace {

void log_periodic_tail(const std::string& type, const CompositePairTerm& term,
                       const HamiltonianContext& ctx) {
    if (!ctx.cell.is_periodic()) return;
    io::Logger::info(type + ": pairs at their minimum image; continuum tail outside the "
                     "Wigner-Seitz cell E_tail = " + std::to_string(term.tail_energy()) +
                     " per cell, included in the local energy.");
}

}  // namespace

std::unique_ptr<HamiltonianComponent> build_component(const io::RigidChargesSpec& s,
                                                      const HamiltonianContext& ctx) {
    const std::string type = "rigid_charges";
    std::vector<const ParticleGroup*> groups;
    std::vector<std::vector<PointCharge>> charges;  // [group] absolute heights
    std::ostringstream dipoles;
    for (const auto& [name, constituents] : s.groups) {
        groups.push_back(&find_group(ctx.groups, name));
        const double plane = group_height(ctx.cfg, name);
        std::vector<PointCharge> absolute;
        double p = 0.0;  // Σ q z: the composite's dipole, origin-free when neutral
        for (const io::RigidChargesSpec::Constituent& c : constituents) {
            absolute.push_back({c.charge, plane + c.height});
            p += c.charge * c.height;
        }
        charges.push_back(std::move(absolute));
        dipoles << (dipoles.tellp() > 0 ? ", " : "") << name << " p = " << p;
    }
    std::vector<CompositePairChannel> channels;
    for (std::size_t a = 0; a < groups.size(); ++a)
        for (std::size_t b = a; b < groups.size(); ++b)
            channels.push_back(rigid_charge_channel(*groups[a], charges[a], *groups[b],
                                                    charges[b], s.epsilon, type));
    auto term = std::make_unique<CompositePairTerm>(type, std::move(channels), ctx.cell);
    io::Logger::info(type + ": composite dipoles " + dipoles.str() + "; at large r every pair "
                     "decays as p_a p_b / (epsilon r^3), epsilon = " + std::to_string(s.epsilon) +
                     ".");
    log_periodic_tail(type, *term, ctx);
    return term;
}

std::unique_ptr<HamiltonianComponent> build_component(const io::PointDipolesSpec& s,
                                                      const HamiltonianContext& ctx) {
    const std::string type = "point_dipoles";
    std::vector<CompositePairChannel> channels;
    for (std::size_t a = 0; a < s.groups.size(); ++a)
        for (std::size_t b = a; b < s.groups.size(); ++b) {
            const auto& [name_a, p_a] = s.groups[a];
            const auto& [name_b, p_b] = s.groups[b];
            channels.push_back(point_dipole_channel(
                find_group(ctx.groups, name_a), p_a, group_height(ctx.cfg, name_a),
                find_group(ctx.groups, name_b), p_b, group_height(ctx.cfg, name_b), s.epsilon,
                type));
        }
    auto term = std::make_unique<CompositePairTerm>(type, std::move(channels), ctx.cell);
    log_periodic_tail(type, *term, ctx);
    return term;
}

}  // namespace alea
