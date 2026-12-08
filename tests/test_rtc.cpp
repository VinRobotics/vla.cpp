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

// Real-Time Chunking helpers (src/rtc.h). The golden weights are LeRobot's
// RTCProcessor.get_prefix_weights and guidance weight, printed from
// lerobot/policies/rtc/modeling_rtc.py.

#include "rtc.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

static bool near(const std::vector<float> & a, const std::vector<float> & b, float tol) {
    if (a.size() != b.size()) return false;
    for (size_t i=0; i<a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > tol) return false;
    return true;
}

static void test_prefix_weights() {
    using vla::RtcSchedule;
    struct Case { RtcSchedule s; int start, end, total; std::vector<float> w; };
    const std::vector<Case> cases = {
        { RtcSchedule::LINEAR, 3, 10, 16, {1,1,1,0.875f,0.75f,0.625f,0.5f,0.375f,0.25f,0.125f,0,0,0,0,0,0} },
        { RtcSchedule::LINEAR, 0, 10, 16, {0.909090877f,0.818181813f,0.727272749f,0.636363626f,0.545454502f,
                                           0.454545468f,0.363636374f,0.272727281f,0.181818187f,0.0909090936f,0,0,0,0,0,0} },
        { RtcSchedule::LINEAR, 4, 4, 8,   {1,1,1,1,0,0,0,0} },
        { RtcSchedule::LINEAR, 12, 10, 16, {1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0} },
        { RtcSchedule::LINEAR, 2, 20, 16, {1,1,0.933333337f,0.866666675f,0.800000012f,0.733333349f,0.666666627f,
                                           0.599999964f,0.533333302f,0.466666698f,0.400000036f,0.333333343f,
                                           0.266666681f,0.200000018f,0.13333334f,0.0666666701f} },
        { RtcSchedule::EXP, 3, 10, 16,    {1,1,1,0.7123487f,0.487550974f,0.315811813f,0.188770339f,0.099297896f,
                                           0.0413240455f,0.00968616176f,0,0,0,0,0,0} },
        { RtcSchedule::EXP, 0, 10, 16,    {0.784115672f,0.60300082f,0.452642024f,0.329461247f,0.230269864f,
                                           0.15222846f,0.0928096399f,0.0497656725f,0.0210988894f,0.00503512705f,0,0,0,0,0,0} },
        { RtcSchedule::EXP, 2, 20, 16,    {1,1,0.838108659f,0.6955235f,0.570589006f,0.461782992f,0.367706031f,
                                           0.287072361f,0.218700558f,0.161505863f,0.114492223f,0.0767457485f,
                                           0.0474280305f,0.0257702544f,0.011067709f,0.00267473049f} },
        { RtcSchedule::ONES, 3, 10, 16,   {1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0} },
        { RtcSchedule::ONES, 2, 20, 16,   {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1} },
        { RtcSchedule::ZEROS, 3, 10, 16,  {1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0} },
        { RtcSchedule::ZEROS, 0, 10, 16,  {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0} },
        { RtcSchedule::ZEROS, 12, 10, 16, {1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0} },
    };
    for (const Case & c : cases) {
        const std::vector<float> w = vla::rtc_prefix_weights(c.s, c.start, c.end, c.total);
        char what[96];
        std::snprintf(what, sizeof(what), "prefix weights schedule %d (%d, %d, %d)", (int) c.s, c.start, c.end, c.total);
        check(near(w, c.w, 1e-6f), what);
    }
}

static void test_guidance_weight() {
    const double tau[] = { 0.0, 0.1, 0.25, 0.5, 0.7, 0.9 };
    const float  g[]   = { 10.0f, 9.11111069f, 3.33333349f, 2.0f, 2.76190495f, 9.11110878f };
    for (int i=0; i<6; ++i)
        check(std::fabs(vla::rtc_guidance_weight(tau[i], 10.0f) - g[i]) < 1e-5f * g[i], "guidance weight");
    check(vla::rtc_guidance_weight(0.0, 3.0f) == 3.0f, "guidance weight clips to max at tau = 0");
}

static void test_plan() {
    const int64_t chunk = 6, ad = 4, real_ad = 3;
    const int steps = 4;
    std::vector<float> prev((size_t) (4 * ad));
    for (size_t i=0; i<prev.size(); ++i) prev[i] = (float) i;
    vla::RtcParams p;
    p.prev_chunk = prev.data();
    p.n_prev = 4;
    p.inference_delay = 1;
    p.execution_horizon = 0;  // default 10, clamped to n_prev
    auto to_model = [](int64_t j, float a) { return a * 2.0f + (float) j; };

    vla::RtcPlan plan;
    check(vla::rtc_plan("test", nullptr, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ONE, to_model, plan) &&
          !plan.active, "no params leaves the plan inactive");

    check(vla::rtc_plan("test", &p, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ONE, to_model, plan) &&
          plan.active, "plan builds");
    check(plan.prev.size() == (size_t) (chunk * ad) && plan.gw.size() == (size_t) (steps * chunk * ad), "plan sizes");
    bool prev_ok = true;
    for (int64_t r=0; r<chunk; ++r)
        for (int64_t j=0; j<ad; ++j) {
            const float want = (r < 4 && j < real_ad) ? to_model(j, prev[(size_t) (r * ad + j)]) : 0.0f;
            prev_ok = prev_ok && plan.prev[(size_t) (r * ad + j)] == want;
        }
    check(prev_ok, "prev is mapped to model space, padded columns and rows zero");
    // Horizon min(10, n_prev = 4), delay 1: weights 1, .75, .5, .25, 0, 0.
    const std::vector<float> w = vla::rtc_prefix_weights(vla::RtcSchedule::LINEAR, 1, 4, (int) chunk);
    bool gw_ok = true;
    for (int s=0; s<steps; ++s) {
        const float g = vla::rtc_guidance_weight(1.0 - (1.0 + s * (-1.0 / steps)), 10.0f);
        for (int64_t r=0; r<chunk; ++r)
            for (int64_t j=0; j<ad; ++j)
                gw_ok = gw_ok && std::fabs(plan.gw[(size_t) ((s * chunk + r) * ad + j)] + g * w[(size_t) r]) < 1e-6f;
    }
    check(gw_ok, "pi-family gw is -g(tau) * w");
    check(w[0] == 1.0f && w[1] == 0.75f && w[3] == 0.25f && w[4] == 0.0f, "horizon clamps to n_prev");

    check(vla::rtc_plan("test", &p, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ZERO, to_model, plan) &&
          plan.gw[0] > 0.0f, "GR00T-family gw is positive");

    p.n_prev = (int) chunk + 1;
    check(!vla::rtc_plan("test", &p, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ONE, to_model, plan),
          "n_prev > chunk is rejected");
    p.n_prev = 4;
    p.inference_delay = -1;
    check(!vla::rtc_plan("test", &p, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ONE, to_model, plan),
          "negative delay is rejected");
    p.inference_delay = 1;
    prev[1] = NAN;
    check(!vla::rtc_plan("test", &p, chunk, ad, real_ad, steps, vla::FlowDir::NOISE_AT_ONE, to_model, plan),
          "non-finite prev is rejected");
}

// rtc_guide on the CPU backend against v + gw * (prev - (x + c * v)) on the host,
// and zero gw leaving v bit-identical.
static void test_graph() {
    const int64_t ad = 5, chunk = 7;
    const int steps = 3, step = 1;
    const float coef = -0.6f;

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * C = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(C, GGML_TYPE_F32, ad, chunk); ggml_set_input(x);
    ggml_tensor * v = ggml_new_tensor_2d(C, GGML_TYPE_F32, ad, chunk); ggml_set_input(v);
    const vla::RtcIO io = vla::rtc_inputs(C, ad, chunk, steps);
    ggml_tensor * out = vla::rtc_guide(C, io, step, x, v, coef);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(C);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    check(ggml_gallocr_alloc_graph(ga, gf), "alloc guide graph");

    const size_t n = (size_t) (ad * chunk);
    std::vector<float> xh(n), vh(n), prev(n), gw((size_t) steps * n);
    for (size_t i=0; i<n; ++i) {
        xh[i]   = std::sin(0.3f * (float) i);
        vh[i]   = std::cos(0.7f * (float) i);
        prev[i] = 0.1f * (float) i - 1.0f;
    }
    for (size_t i=0; i<gw.size(); ++i) gw[i] = -0.01f * (float) i;
    ggml_backend_tensor_set(x, xh.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(v, vh.data(), 0, ggml_nbytes(v));

    vla::RtcPlan plan;
    plan.active = true;
    plan.prev = prev;
    plan.gw = gw;
    vla::rtc_upload(io, plan);
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "guide graph computes");
    std::vector<float> got(n);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    bool ok = true;
    for (size_t i=0; i<n; ++i) {
        const float want = vh[i] + gw[(size_t) step * n + i] * (prev[i] - (xh[i] + coef * vh[i]));
        ok = ok && std::fabs(got[i] - want) < 1e-5f;
    }
    check(ok, "guide graph matches the host formula");

    // Every input again: gallocr may run the last reader of an input in place.
    ggml_backend_tensor_set(x, xh.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(v, vh.data(), 0, ggml_nbytes(v));
    vla::rtc_upload(io, vla::RtcPlan{});
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "guide graph computes with zeros");
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    bool same = true;
    for (size_t i=0; i<n; ++i) same = same && got[i] == vh[i];
    check(same, "zero guidance leaves v bit-identical");

    ggml_gallocr_free(ga);
    ggml_free(C);
    ggml_backend_free(backend);
}

int main() {
    test_prefix_weights();
    test_guidance_weight();
    test_plan();
    test_graph();
    if (failures) {
        std::printf("rtc: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("rtc: ok\n");
    return 0;
}
