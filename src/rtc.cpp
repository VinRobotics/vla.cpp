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

#include "rtc.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace vla {

namespace {

constexpr int   kDefaultHorizon = 10;
constexpr float kDefaultMaxW    = 10.0f;

}

std::vector<float> rtc_prefix_weights(RtcSchedule s, int start, int end, int total) {
    total = std::max(total, 0);
    start = std::min(start, end);
    std::vector<float> w;
    if (s == RtcSchedule::ZEROS) {
        w.assign((size_t) total, 0.0f);
        for (int i=0; i<std::min(std::max(start, 0), total); ++i) w[(size_t) i] = 1.0f;
        return w;
    }
    if (s == RtcSchedule::ONES) {
        w.assign((size_t) total, 1.0f);
        for (int i=std::max(end, 0); i<total; ++i) w[(size_t) i] = 0.0f;
        return w;
    }
    // LINEAR / EXP: leading ones, the interior of linspace(1, 0, n + 2), trailing zeros.
    const int n = total - std::max(total - end, 0) - start;
    std::vector<float> ramp;
    if (end > start && n > 0)
        for (int i=1; i<=n; ++i) {
            const double v = 1.0 - (double) i / (double) (n + 1);
            ramp.push_back(s == RtcSchedule::EXP ? (float) (v * std::expm1(v) / (std::exp(1.0) - 1.0)) : (float) v);
        }
    const int lead = std::min(start, total);
    if (lead > 0) w.assign((size_t) lead, 1.0f);
    w.insert(w.end(), ramp.begin(), ramp.end());
    if (total - end > 0) w.insert(w.end(), (size_t) (total - end), 0.0f);
    w.resize((size_t) total, 0.0f);
    return w;
}

float rtc_guidance_weight(double tau, float max_w) {
    // LeRobot: c = (1 - tau) / tau with +inf -> max_w, inv_r2 = ((1 - tau)^2 + tau^2) / (1 - tau)^2,
    // g = nan_to_num(c * inv_r2, posinf=max_w) clipped to max_w.
    const double c   = tau == 0.0 ? (double) max_w : (1.0 - tau) / tau;
    const double omt = (1.0 - tau) * (1.0 - tau);
    const double inv = (omt + tau * tau) / omt;
    double g = c * inv;
    if (std::isnan(g)) g = 0.0;
    if (std::isinf(g)) g = g > 0 ? (double) max_w : std::numeric_limits<double>::lowest();
    return (float) std::min(g, (double) max_w);
}

bool rtc_plan(const char * arch, const RtcParams * p, int64_t chunk, int64_t ad, int64_t real_ad, int steps,
              FlowDir dir, const RtcToModel & to_model, RtcPlan & out) {
    out = RtcPlan{};
    if (!p || !p->prev_chunk || p->n_prev <= 0)
        return true;
    if (p->n_prev > chunk) {
        std::fprintf(stderr, "vla(%s): rtc n_prev %d exceeds the chunk of %lld rows\n", arch, p->n_prev,
                     (long long) chunk);
        return false;
    }
    if (p->inference_delay < 0) {
        std::fprintf(stderr, "vla(%s): rtc inference_delay %d is negative\n", arch, p->inference_delay);
        return false;
    }
    if (p->schedule != RtcSchedule::LINEAR && p->schedule != RtcSchedule::EXP && p->schedule != RtcSchedule::ONES &&
        p->schedule != RtcSchedule::ZEROS) {
        std::fprintf(stderr, "vla(%s): rtc schedule %d is not one of LINEAR/EXP/ONES/ZEROS\n", arch, (int) p->schedule);
        return false;
    }
    if (!std::isfinite(p->max_guidance_weight)) {
        std::fprintf(stderr, "vla(%s): rtc max_guidance_weight is not finite\n", arch);
        return false;
    }
    const int   horizon = std::min(p->execution_horizon > 0 ? p->execution_horizon : kDefaultHorizon, p->n_prev);
    const float max_w   = p->max_guidance_weight > 0.0f ? p->max_guidance_weight : kDefaultMaxW;

    out.prev.assign((size_t) (chunk * ad), 0.0f);
    for (int64_t r=0; r<p->n_prev; ++r)
        for (int64_t j=0; j<std::min(real_ad, ad); ++j) {
            const float a = p->prev_chunk[r * ad + j];
            if (!std::isfinite(a)) {
                std::fprintf(stderr, "vla(%s): rtc prev_chunk[%lld][%lld] = %g is not finite\n", arch, (long long) r,
                             (long long) j, a);
                return false;
            }
            out.prev[(size_t) (r * ad + j)] = to_model(j, a);
        }

    const std::vector<float> w = rtc_prefix_weights(p->schedule, p->inference_delay, horizon, (int) chunk);
    out.gw.assign((size_t) steps * (size_t) (chunk * ad), 0.0f);
    for (int s=0; s<steps; ++s) {
        // The fraction of the flow integrated before step s, computed the way each
        // family's loop computes its time.
        double tau, sign;
        if (dir == FlowDir::NOISE_AT_ONE) {
            const double time = 1.0 + (double) s * (-1.0 / (double) steps);
            tau  = 1.0 - time;
            sign = -1.0;
        } else {
            tau  = (double) s / (double) steps;
            sign = 1.0;
        }
        const float g = (float) (sign * (double) rtc_guidance_weight(tau, max_w));
        float * dst = out.gw.data() + (size_t) s * (size_t) (chunk * ad);
        for (int64_t r=0; r<chunk; ++r)
            for (int64_t j=0; j<ad; ++j)
                dst[r * ad + j] = g * w[(size_t) r];
    }
    out.active = true;
    return true;
}

RtcIO rtc_inputs(ggml_context * C, int64_t ad, int64_t chunk, int steps) {
    RtcIO io;
    io.prev = ggml_new_tensor_2d(C, GGML_TYPE_F32, ad, chunk);
    io.gw   = ggml_new_tensor_3d(C, GGML_TYPE_F32, ad, chunk, steps);
    // Named: ggml-openvino keys parameters on names, and an unnamed leaf gets
    // "leaf_<i>", which a persistent tensor may already carry from another graph.
    ggml_set_name(io.prev, "rtc_prev");
    ggml_set_name(io.gw, "rtc_gw");
    ggml_set_input(io.prev);
    ggml_set_input(io.gw);
    return io;
}

ggml_tensor * rtc_guide(ggml_context * C, const RtcIO & io, int step, ggml_tensor * x, ggml_tensor * v,
                        float x1_coef) {
    ggml_tensor * gw_s = ggml_view_2d(C, io.gw, io.gw->ne[0], io.gw->ne[1], io.gw->nb[1], (size_t) step * io.gw->nb[2]);
    ggml_tensor * x1   = ggml_add(C, x, ggml_scale(C, v, x1_coef));
    ggml_tensor * err  = ggml_sub(C, io.prev, x1);
    return ggml_add(C, v, ggml_mul(C, err, gw_s));
}

void rtc_upload(const RtcIO & io, const RtcPlan & plan) {
    if (!io.prev)
        return;
    if (!plan.active) {
        // Not ggml_backend_tensor_memset: Hexagon buffers do not implement it.
        const std::vector<uint8_t> zeros(std::max(ggml_nbytes(io.prev), ggml_nbytes(io.gw)), 0);
        ggml_backend_tensor_set(io.prev, zeros.data(), 0, ggml_nbytes(io.prev));
        ggml_backend_tensor_set(io.gw,   zeros.data(), 0, ggml_nbytes(io.gw));
        return;
    }
    GGML_ASSERT(plan.prev.size() * sizeof(float) == ggml_nbytes(io.prev));
    GGML_ASSERT(plan.gw.size()   * sizeof(float) == ggml_nbytes(io.gw));
    ggml_backend_tensor_set(io.prev, plan.prev.data(), 0, ggml_nbytes(io.prev));
    ggml_backend_tensor_set(io.gw,   plan.gw.data(),   0, ggml_nbytes(io.gw));
}

}
