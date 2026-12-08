/* Copyright 2026 VinRobotics
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* Compiled as C, not C++, so it fails if the header ever stops being C-clean.
 * Argument checks run with no model. Set VLA_TEST_GGUF to also run a real
 * predict and compare against vla-cli on the same inputs. */

#include "vla.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char * what) {
    if (!cond) { printf("FAIL: %s\n", what); failures++; }
}

int main(void) {
    check(vla_abi_version() == VLA_ABI_VERSION, "abi version matches header");

    /* Null handling must not crash. */
    vla_model_free(NULL);
    vla_free_actions(NULL);
    check(vla_model_load(NULL, NULL, NULL) == NULL, "load(NULL) returns NULL");

    vla_config cfg;
    check(vla_model_config(NULL, &cfg) == VLA_ERR_ARG, "config(NULL) is ERR_ARG");
    vla_stats st;
    check(vla_last_stats(NULL, &st) == VLA_ERR_ARG, "stats(NULL) is ERR_ARG");

    float * act = NULL;
    int64_t n = 0;
    vla_inputs in;
    memset(&in, 0, sizeof(in));
    check(vla_predict(NULL, &in, &act, &n) == VLA_ERR_ARG, "predict(NULL) is ERR_ARG");
    vla_rtc rtc;
    memset(&rtc, 0, sizeof(rtc));
    check(vla_predict_rtc(NULL, &in, &rtc, &act, &n) == VLA_ERR_ARG, "predict_rtc(NULL) is ERR_ARG");
    check(vla_supports_rtc(NULL) == 0, "supports_rtc(NULL) is 0");

    const char * gguf = getenv("VLA_TEST_GGUF");
    if (!gguf) {
        printf("c api: ok (argument checks only; set VLA_TEST_GGUF for a real run)\n");
        return failures ? 1 : 0;
    }

    check(vla_model_load(getenv("VLA_TEST_MMPROJ"), gguf, "/nonexistent/config.json") == NULL,
          "load rejects a missing config");

    vla_model * m = vla_model_load(getenv("VLA_TEST_MMPROJ"), gguf, NULL);
    check(m != NULL, "load real checkpoint");
    if (!m) return 1;

    check(vla_model_config(m, &cfg) == VLA_OK, "config on a loaded model");
    printf("c api: max_action_dim=%lld n_suffix=%lld denormalized=%d\n",
           (long long) cfg.max_action_dim, (long long) cfg.n_suffix, cfg.denormalized);

    /* Same synthetic inputs predict_check uses, so the numbers are comparable. */
    int side = getenv("VLA_IMG_SIZE") ? atoi(getenv("VLA_IMG_SIZE")) : 224;
    unsigned char * px = (unsigned char *) malloc((size_t) 3 * side * side);
    check(px != NULL, "pixel buffer");
    if (!px) return 1;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            for (int c = 0; c < 3; ++c)
                px[((size_t) y * side + x) * 3 + c] = (unsigned char) ((x + 2 * y + 40 * c) & 0xFF);

    vla_image img;
    img.data = px; img.w = side; img.h = side; img.format = VLA_PIXEL_U8;

    /* VLA_EXTRA_TOKEN / VLA_EXTRA_COUNT append a token the prompt needs, as in
     * vla_predict_check (VLA-JEPA: 32 <|embodied_action|>, id 151697). */
    const int n_extra = getenv("VLA_EXTRA_TOKEN") ? (getenv("VLA_EXTRA_COUNT") ? atoi(getenv("VLA_EXTRA_COUNT")) : 1) : 0;
    int32_t * lang = (int32_t *) malloc((size_t) (6 + (n_extra > 0 ? n_extra : 0)) * sizeof(int32_t));
    check(lang != NULL, "token buffer");
    if (!lang) return 1;
    const int32_t base[6] = { 1, 100, 200, 300, 400, 2 };
    int n_lang = 6;
    memcpy(lang, base, sizeof(base));
    for (int i = 0; i < n_extra; ++i) lang[n_lang++] = (int32_t) atoi(getenv("VLA_EXTRA_TOKEN"));
    float * state = (float *) calloc((size_t) (cfg.max_state_dim > 0 ? cfg.max_state_dim : 1), sizeof(float));
    for (int i = 0; i < (int) cfg.real_state_dim; ++i) state[i] = 0.01f * (float) (i + 1);

    size_t noise_n = (size_t) cfg.max_action_dim * (size_t) cfg.n_suffix;
    float * noise = noise_n ? (float *) malloc(noise_n * sizeof(float)) : NULL;
    for (size_t i = 0; i < noise_n; ++i)
        noise[i] = 0.001f * (float) ((i * 2654435761u) % 1000) - 0.5f;

    memset(&in, 0, sizeof(in));
    in.images = &img;
    in.n_images = 1;
    in.lang_tokens = lang;
    in.n_lang = n_lang;
    in.state = state;
    in.noise = noise;

    int32_t rc = vla_predict(m, &in, &act, &n);
    check(rc == VLA_OK, "predict returns OK");
    check(act != NULL && n > 0, "predict returns a buffer");
    float * plain = NULL;
    int64_t plain_n = 0;
    if (rc == VLA_OK) {
        printf("action_len=%lld\n", (long long) n);
        for (int64_t i = 0; i < n; ++i) printf("%.9g\n", (double) act[i]);
        plain = (float *) malloc((size_t) n * sizeof(float));
        if (plain) { memcpy(plain, act, (size_t) n * sizeof(float)); plain_n = n; }
        vla_free_actions(act);
    }

    check(vla_last_stats(m, &st) == VLA_OK, "stats after predict");
    check(st.ms_total > 0.0f, "total time is positive");

    /* RTC: the plain chunk, 5 rows executed (2 for short chunks) and offset by 0.05 (so it is not a
     * chunk the model would produce anyway), is the previous chunk. Its frozen
     * rows must pull the new chunk toward it, and once the guided graph exists a
     * request without a previous chunk must still match plain predict exactly. */
    float * prev = plain ? (float *) malloc((size_t) plain_n * sizeof(float)) : NULL;
    if (plain && vla_supports_rtc(m) && cfg.n_suffix >= 4) {
        const int64_t ad = cfg.max_action_dim, shift = cfg.n_suffix > 8 ? 5 : 2, delay = cfg.n_suffix > 8 ? 3 : 2;
        check(prev != NULL, "previous-chunk buffer");
        if (!prev) return 1;
        for (int64_t i = 0; i < plain_n - shift * ad; ++i)
            prev[i] = plain[shift * ad + i] + ((i % ad) < cfg.real_action_dim ? 0.05f : 0.0f);
        memset(&rtc, 0, sizeof(rtc));
        rtc.prev_chunk = prev;
        rtc.n_prev = (int32_t) (cfg.n_suffix - shift);
        rtc.inference_delay = (int32_t) delay;
        float * guided = NULL;
        int64_t gn = 0;
        rc = vla_predict_rtc(m, &in, &rtc, &guided, &gn);
        check(rc == VLA_OK && gn == plain_n, "predict_rtc returns a chunk");
        if (rc == VLA_OK && gn == plain_n) {
            double d_plain = 0.0, d_guided = 0.0;
            for (int64_t r = 0; r < delay; ++r)
                for (int64_t j = 0; j < cfg.real_action_dim; ++j) {
                    const double p = rtc.prev_chunk[r * ad + j];
                    d_plain  += fabs((double) plain[r * ad + j] - p);
                    d_guided += fabs((double) guided[r * ad + j] - p);
                }
            printf("c api: rtc frozen-row L1 to previous chunk: plain %.6g, guided %.6g\n", d_plain, d_guided);
            check(d_guided < 0.5 * d_plain, "rtc pulls the frozen rows toward the previous chunk");
            vla_free_actions(guided);
        }
        rtc.n_prev = 0;
        rtc.prev_chunk = NULL;
        rc = vla_predict_rtc(m, &in, &rtc, &guided, &gn);
        /* Bit for bit on CPU and CUDA. Backends that round the guided graph on their own
         * (Hexagon's qf32, OpenVINO compiling it separately) need VLA_TEST_RTC_TOL. */
        const double tol = getenv("VLA_TEST_RTC_TOL") ? atof(getenv("VLA_TEST_RTC_TOL")) : 0.0;
        double d_max = rc == VLA_OK && gn == plain_n ? 0.0 : INFINITY;
        for (int64_t i = 0; rc == VLA_OK && gn == plain_n && i < gn; ++i) {
            const double d = fabs((double) guided[i] - (double) plain[i]);
            if (d > d_max || d != d) d_max = d;
        }
        printf("c api: rtc guided graph without a previous chunk: max|d| to plain %.3g (tolerance %.3g)\n", d_max, tol);
        check(tol > 0.0 ? d_max <= tol
                        : rc == VLA_OK && gn == plain_n && memcmp(guided, plain, (size_t) gn * sizeof(float)) == 0,
              "guided graph without a previous chunk matches plain predict");
        if (rc == VLA_OK) vla_free_actions(guided);
        rtc.prev_chunk = plain;
        rtc.n_prev = (int32_t) cfg.n_suffix + 1;
        check(vla_predict_rtc(m, &in, &rtc, &guided, &gn) == VLA_ERR_PREDICT, "rtc rejects n_prev > n_suffix");
    } else if (plain) {
        memset(&rtc, 0, sizeof(rtc));
        rtc.prev_chunk = plain;
        rtc.n_prev = 1;
        check(vla_predict_rtc(m, &in, &rtc, &act, &n) == VLA_ERR_PREDICT, "rtc is refused where unsupported");
    }
    free(prev);
    free(plain);

    free(noise); free(state); free(px); free(lang);
    vla_model_free(m);

    if (failures) { printf("c api: %d FAILURES\n", failures); return 1; }
    printf("c api: ok\n");
    return 0;
}
