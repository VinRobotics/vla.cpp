// Copyright 2026 VinRobotics
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Real-Time Chunking (Black et al., 2025) prefix guidance for the flow-matching
// heads, as LeRobot's RTCProcessor.denoise_step computes it. LeRobot evaluates
// v_t before x_t requires grad, so its autograd "VJP" is the identity and the
// correction is the weighted error itself; that makes the guidance three
// elementwise ops per Euler step, which run inside the cached graph:
//
//   x1  = x_t + c_s * v_t               (the step's estimate of the clean chunk)
//   v'  = v_t + gw_s * (prev - x1)
//
// c_s and the sign of gw_s depend on which end of the flow is noise: the pi
// family integrates t from 1 (noise) to 0 with x1 = x_t - t v_t; GR00T, VLA-JEPA,
// MolmoAct2 and Evo1 from 0 to 1 with x1 = x_t + (1 - t) v_t. gw_s = +-g(tau_s) * w,
// where w is the prefix weight of each chunk row and g the clipped guidance
// weight at tau_s, the fraction of the flow already integrated.
//
// A graph built with the guidance computes the plain velocity exactly when gw
// is all zeros (v + 0 == v), so an arch keeps the guided graph once it has one
// and feeds zeros to requests without a previous chunk. That holds bit for bit
// on CPU and CUDA; Hexagon (qf32) and OpenVINO (compiling the guided graph
// separately) can round it on their own.

#pragma once

#include "model.h"

#include "ggml.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace vla {

/// Which end of the flow the noise sits at.
enum class FlowDir {
    NOISE_AT_ONE,   ///< pi0, pi0.5, SmolVLA: t = 1 -> 0, x <- x + dt v with dt < 0.
    NOISE_AT_ZERO,  ///< GR00T, VLA-JEPA, MolmoAct2, Evo1: t = 0 -> 1, x <- x + dt v with dt > 0.
};

/// LeRobot RTCProcessor.get_prefix_weights(start, end, total).
std::vector<float> rtc_prefix_weights(RtcSchedule s, int start, int end, int total);

/// Guidance weight at tau in [0, 1) (0 = pure noise), clipped to max_w.
float rtc_guidance_weight(double tau, float max_w);

/// Host side of one request's guidance, in model (normalised, padded) space.
struct RtcPlan {
    bool               active = false;  ///< The request carries a previous chunk.
    std::vector<float> prev;            ///< [chunk, ad]
    std::vector<float> gw;              ///< [steps, chunk, ad], signed for v' = v + gw (prev - x1)
};

/// Maps output-space value @p a of action column @p j back to model space.
using RtcToModel = std::function<float(int64_t j, float a)>;

/// Validates @p p and fills @p out. Columns at or past @p real_ad are zero in
/// prev, as LeRobot pads the unpadded leftover. Returns false (after printing
/// why) on a malformed request. A null @p p, or one with no rows, leaves the
/// plan inactive.
bool rtc_plan(const char * arch, const RtcParams * p, int64_t chunk, int64_t ad, int64_t real_ad, int steps,
              FlowDir dir, const RtcToModel & to_model, RtcPlan & out);

/// Whether this request needs a guided graph (it carries a previous chunk).
inline bool rtc_requested(const Inputs & in) {
    return in.rtc && in.rtc->prev_chunk && in.rtc->n_prev > 0;
}

/// Graph inputs of the guidance.
struct RtcIO {
    ggml_tensor * prev = nullptr;  ///< [ad, chunk]
    ggml_tensor * gw   = nullptr;  ///< [ad, chunk, steps]
};

RtcIO rtc_inputs(ggml_context * C, int64_t ad, int64_t chunk, int steps);

/// Guided velocity of @p step: v + gw_s * (prev - (x + x1_coef * v)). x and v are
/// F32 [ad, chunk].
ggml_tensor * rtc_guide(ggml_context * C, const RtcIO & io, int step, ggml_tensor * x, ggml_tensor * v,
                        float x1_coef);

/// Uploads @p plan, or zeros when it is inactive. No-op when the graph has no
/// guidance inputs.
void rtc_upload(const RtcIO & io, const RtcPlan & plan);

}
