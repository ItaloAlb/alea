// SPDX-FileCopyrightText: 2026 The Alea Authors
//
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdint>

#include "../numerics/random.h"

namespace alea {

// Seeds of the stages of one run.  A stage's samplers hash all of their streams
// from its stage seed (numerics::stream_seed(stage seed, stream kind, index),
// random.h); the stage seed is itself hashed from the project seed:
//
//     sampling stage o (VMC, DMC or PIMC, o-th in the config's order of
//     sampling stages, optimizers not counted):
//         stream_seed(project seed, kSamplingStageStream, o)
//     optimizer stage i (i-th optimizer of the config):
//         stream_seed(project seed, kOptimizerStageStream, i)
//
// So no two stages of one run, and no stages of two runs with different
// project seeds, share a stream (up to a 64-bit hash collision).  The former
// rule, project seed + o + 1, gave stage o + 1 of seed s exactly the streams of
// stage o of seed s + 1, so runs with neighbouring seeds were not independent;
// and every optimizer stage used the project seed itself, so two optimizer
// stages of one config drew the same random numbers.  Counting sampling stages
// without the optimizers keeps a replay's sampling streams unchanged when the
// snapshot drops its optimizer stages.

inline constexpr std::uint64_t kSamplingStageStream = 0x736d702d73746765ULL;   // "smp-stge"
inline constexpr std::uint64_t kOptimizerStageStream = 0x6f70742d73746765ULL;  // "opt-stge"

[[nodiscard]] constexpr std::uint64_t sampling_stage_seed(std::uint64_t project_seed,
                                                          std::uint64_t ordinal) noexcept {
    return numerics::stream_seed(project_seed, kSamplingStageStream, ordinal);
}

[[nodiscard]] constexpr std::uint64_t optimizer_stage_seed(std::uint64_t project_seed,
                                                           std::uint64_t index) noexcept {
    return numerics::stream_seed(project_seed, kOptimizerStageStream, index);
}

}  // namespace alea
