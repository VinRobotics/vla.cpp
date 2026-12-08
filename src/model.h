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

/**
 * @file model.h
 * @brief Public C++ API of the vla.cpp inference engine.
 *
 * A @ref vla::Model is the opaque handle returned by @ref vla::model_load.
 * Callers construct an @ref vla::Inputs struct (images, language tokens,
 * proprioception, noise), pass it to @ref vla::predict, and receive a flat
 * vector of normalised actions. @ref vla::model_config exposes the resolved
 * hyper-parameters needed to interpret that vector, and @ref vla::last_stats
 * reports per-phase timings for the most recent call.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vla {

// Declared in options.h. Kept incomplete here so this header stays free of
// ggml, which tests/test_vision_common.cpp and the pure CI job rely on.
struct Options;

/**
 * @brief Resolved hyper-parameters of a loaded model.
 *
 * Populated from the GGUF metadata at load time. Sequence counts are in
 * tokens; @c hidden / @c expert_h / @c intermediate refer to model widths.
 * The action chunk returned by @ref predict has shape
 * @c [num_steps, max_action_dim] in row-major order; only the first
 * @c real_action_dim columns are valid, the rest are zero padding.
 */
struct Config {
    int64_t n_img;            ///< Image-token count fed to the LM.
    int64_t n_lang;           ///< Language-token capacity.

    int64_t n_state;          ///< Proprioception-token count.
    int64_t n_prefix;         ///< Prefix length (vision + lang + state).
    int64_t n_suffix;         ///< Suffix length (action queries).
    int64_t n_full;           ///< Combined sequence length seen by attention.

    int64_t hidden;           ///< LM hidden width.
    int64_t expert_h;         ///< Action-expert hidden width.
    int64_t intermediate;     ///< LM FFN inner width.
    int64_t expert_inter;     ///< Action-expert FFN inner width.
    int64_t n_q_heads;        ///< Number of attention query heads.
    int64_t n_kv_heads;       ///< Number of attention KV heads (GQA).
    int64_t head_dim;         ///< Per-head dimension.
    int64_t q_full_dim;       ///< Flattened query projection width.
    int64_t kv_full_dim;      ///< Flattened key/value projection width.
    int64_t n_layers;         ///< Transformer layer count.
    int     self_attn_every_n;///< Cadence of self-attn vs. cross-attn layers.

    int64_t max_state_dim;    ///< Max proprio dim the checkpoint supports.
    int64_t max_action_dim;   ///< Max action dim the checkpoint supports.
    int64_t real_state_dim;   ///< Active proprio dim for this embodiment.
    int64_t real_action_dim;  ///< Active action dim for this embodiment.
    float   norm_eps;         ///< Epsilon for the LM normalisation layers.
    double  min_period;       ///< Flow-matching schedule lower bound.
    double  max_period;       ///< Flow-matching schedule upper bound.
    int     num_steps;        ///< Denoising / flow-matching step count.

    float   rms_eps;          ///< Epsilon for RMSNorm.

    int     rope_n_dims;      ///< RoPE rotation width (per head).
    int     rope_mode;        ///< RoPE variant (NeoX / GPT-J / etc).
    float   rope_freq_base;   ///< RoPE base frequency.

    /// True if @ref predict already applied the dataset statistics. False for the
    /// GR00T family and VLA-JEPA, whose callers un-normalise from a stats JSON.
    bool    denormalized = true;
};

/// Opaque engine handle; created by @ref model_load and released by
/// @ref model_free.
struct Model;

/**
 * @brief Granularity of timing data accumulated during @ref predict.
 */
enum class TimingDetail {
    NONE,   ///< Only @c ms_total is populated.
    /// Per-phase timings (vision, prefill, denoise, ...). SmolVLA builds the graph
    /// here without padding the prefix to @c n_lang; same positions and masking,
    /// so it differs from @c NONE only by float reduction order.
    PHASE,
};

/**
 * @brief In-memory pixel format consumed by @ref predict.
 */
enum class PixelFormat {
    U8,         ///< 8-bit interleaved RGB.
    F32_RGB_01, ///< Float32 interleaved RGB in [0, 1].
};

/**
 * @brief Lightweight view over a single image in caller-owned memory.
 */
struct ImageView {
    const void*  data;                       ///< Pointer to the first pixel.
    int          w;                          ///< Image width in pixels.
    int          h;                          ///< Image height in pixels.
    PixelFormat  format = PixelFormat::U8;   ///< Pixel format of @ref data.
};

/**
 * @brief How the RTC prefix weights fall off over the overlap with the previous
 * chunk (LeRobot RTCAttentionSchedule).
 */
enum class RtcSchedule {
    LINEAR, ///< 1 on the frozen rows, then linear down to 0 at the horizon (default).
    EXP,    ///< As LINEAR, the ramp shaped by w * expm1(w) / (e - 1).
    ONES,   ///< 1 up to the horizon, 0 after.
    ZEROS,  ///< 1 on the frozen rows only.
};

/**
 * @brief Real-Time Chunking guidance for one @ref predict call.
 *
 * Inpaints the new chunk onto the part of the previous one the robot has not
 * executed yet (Black et al., 2025), as LeRobot's RTCProcessor does. Supported
 * by the flow-matching heads: SmolVLA, pi0, pi0.5, GR00T N1.5 / N1.6 / N1.7,
 * VLA-JEPA, MolmoAct2 and Evo1 (see @ref supports_rtc).
 */
struct RtcParams {
    /// Unexecuted rows of the previous chunk, [n_prev, max_action_dim] row-major,
    /// in the same units @ref predict returned them (so world units where
    /// @ref Config::denormalized is set). Row 0 is the action due next.
    const float* prev_chunk          = nullptr;
    int          n_prev              = 0;    ///< Rows in @ref prev_chunk, at most n_suffix. 0 = no guidance.
    /// Rows the robot will execute while this call runs; held fully to the
    /// previous chunk.
    int          inference_delay     = 0;
    /// Rows past which the previous chunk has no pull; clamped to @ref n_prev.
    /// <= 0 selects LeRobot's default of 10.
    int          execution_horizon   = 10;
    /// Cap on the guidance weight; <= 0 selects LeRobot's default of 10.
    float        max_guidance_weight = 10.0f;
    RtcSchedule  schedule            = RtcSchedule::LINEAR;
};

/**
 * @brief Inputs for one @ref predict call.
 *
 * All pointers are borrowed from the caller and must remain valid for the
 * duration of @ref predict. Pass either @ref images (and the engine will
 * run the vision tower) or pre-computed embeddings via
 * @ref precomputed_img_emb -- never both.
 */
struct Inputs {
    const ImageView* images;          ///< Camera views (host memory).
    int              n_images;        ///< Number of @ref images.

    /// Pre-computed image embeddings, [n_img_views * n_img, hidden]; bypasses the
    /// vision tower. Passed to the LM as-is; pi0 and pi0.5 expect the raw
    /// projector output.
    const float*     precomputed_img_emb = nullptr;
    int              n_img_views         = 0; ///< Number of views in
                                              ///  @ref precomputed_img_emb.

    const int32_t*   lang_tokens;     ///< Tokenised language instruction.
    int              n_lang;          ///< Length of @ref lang_tokens.

    const float*     state;           ///< Proprioception, length @c max_state_dim
                                      ///  (pad @c real_state_dim..max with zeros).
    const float*     noise;           ///< Initial noise for the action expert.

    /// Optional per-token language attention mask. Evo-1 and Octo honor it; the
    /// other architectures derive their own mask and ignore it.
    const int32_t*   attention_mask   = nullptr;
    int              attention_mask_n = 0;     ///< Length of @ref attention_mask.

    TimingDetail     timing_detail    = TimingDetail::NONE;

    /// Optional Real-Time Chunking guidance; null for none.
    const RtcParams* rtc              = nullptr;
};

/**
 * @brief Load a model from one (vision-baked) or two (mmproj+ckpt) GGUFs.
 *
 * The architecture is detected from the checkpoint via
 * @ref detect_arch_from_ckpt. Fails loud: a missing file, unknown
 * architecture, or shape mismatch aborts rather than returning a
 * half-initialised handle.
 *
 * @param mmproj_path Path to the vision-tower GGUF, or empty if the
 *        architecture bakes vision into @p ckpt_path.
 * @param ckpt_path   Path to the main checkpoint GGUF.
 * @param config_path Optional JSON override; empty to use bundled config.
 * @return Owning handle. Free with @ref model_free.
 */
Model* model_load(const std::string& mmproj_path, const std::string& ckpt_path,
                  const std::string& config_path = "");

/**
 * @brief Load with explicit runtime options; include options.h to use it.
 * @copydetails model_load
 */
Model* model_load(const std::string& mmproj_path, const std::string& ckpt_path,
                  const std::string& config_path, const Options& opts);

/**
 * @brief Release a model handle returned by @ref model_load.
 * @param m Handle to free; may be @c nullptr.
 */
void   model_free(Model* m);

/**
 * @brief Resolved config of a loaded model.
 * @param m A handle from @ref model_load.
 * @return Reference valid for the lifetime of @p m.
 */
const Config& model_config(const Model* m);

/**
 * @brief Run one forward pass.
 *
 * See @ref Config::denormalized for whether the result is in world units.
 * NaN/Inf inputs cause the call to abort.
 *
 * @param m  A handle from @ref model_load.
 * @param in Filled-in @ref Inputs struct.
 * @return Action chunk of length @c num_steps * max_action_dim, in
 *         row-major order (first @c real_action_dim columns valid).
 */
std::vector<float> predict(Model* m, const Inputs& in);

/**
 * @brief Whether @ref predict honours @ref Inputs::rtc on this model.
 *
 * A request with a previous chunk fails on a model that does not.
 */
bool supports_rtc(const Model* m);

/**
 * @brief Run only the vision tower; the output feeds @ref Inputs::precomputed_img_emb.
 *
 * Lets the vision tower run in another process or on another device than the
 * LM and action head. Only some archs support it (pi0.5 does).
 *
 * @param m        A handle from @ref model_load.
 * @param images   Camera views.
 * @param n_images Number of @p images.
 * @param out      Receives [n_images * tokens_per_view, hidden] floats.
 * @return false if the arch does not support it or the forward pass failed.
 */
bool encode_images(Model* m, const ImageView* images, int n_images, std::vector<float>& out);

/**
 * @brief Wall-clock timings of the most recent @ref predict call.
 *
 * Times are in milliseconds. Per-phase fields are zero unless
 * @ref Inputs::timing_detail was @ref TimingDetail::PHASE.
 */
struct Stats {
    float ms_total      = 0.f; ///< Total time spent in @ref predict.
    float ms_vision     = 0.f; ///< Vision-tower forward pass.
    float ms_inference  = 0.f; ///< LM + action-expert combined.
    float ms_prefill    = 0.f; ///< Prefix prefill (vision + lang + state).
    float ms_denoise    = 0.f; ///< Flow-matching denoising loop.
};

/**
 * @brief Stats from the most recent call to @ref predict on @p m.
 * @param m A handle from @ref model_load.
 * @return Reference valid until the next @ref predict call.
 */
const Stats& last_stats(const Model* m);

/**
 * @brief Reject a config whose real_* dims exceed its max_* dims.
 *
 * predict() sizes buffers from the max_* dims and loops to the real_* dims, so
 * real > max writes out of bounds. Checked once for all archs at load.
 */
bool config_is_sane(const Config& c);

}
