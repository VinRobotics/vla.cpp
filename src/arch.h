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
 * @file arch.h
 * @brief Per-architecture model interface and factory declarations.
 *
 * Every supported VLA architecture implements @ref vla::ModelArchBase and is
 * created through a matching @c *_create factory in this header. Adding a new
 * architecture means: extend the @ref vla::Arch enum, declare a new factory
 * here, implement it under @c src/models/, and wire detection/dispatch in
 * @c src/model.cpp.
 */

#pragma once

#include "model.h"
#include "options.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>

namespace vla {

// CPU threads for the in-tree loaders; VLA_N_THREADS overrides. Cap measured on
// a 24-core host: 8 to 16 is 38-41% faster on vla_adapter, evo1 and gr00tn1d5,
// and 24 is slower than 16. Output is bit-identical either way.
inline int default_cpu_threads() {
    if (const char * e = std::getenv("VLA_N_THREADS")) {
        char * end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (*end == '\0' && n > 0 && n <= 1024)
            return (int) n;
        std::fprintf(stderr, "vla: ignoring VLA_N_THREADS='%s'\n", e);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 4 : (int) std::min(hw, 16u);
}

/**
 * @brief Identifier for every VLA architecture the engine can serve.
 *
 * The value is detected from the GGUF checkpoint at load time
 * (@ref detect_arch_from_ckpt) and routed to the corresponding factory.
 */
enum class Arch {
    SMOLVLA,    // Hugging Face SmolVLA (SigLIP + LM + flow-matching head).
    PI0,        // Physical Intelligence pi0 (PaliGemma + flow-matching).
    PI05,       // PaliGemma-3B + SigLIP-So400m + Gemma-300m + FM.
    EVO1,       // MINT-SJTU Evo-1 (InternVL3 + cross-attention head).
    GR00T_N1_5, // NVIDIA Isaac GR00T N1.5 (Eagle VLM + DiT action head).
    GR00T_N1_6, // NVIDIA Isaac GR00T N1.6 (Eagle Block-2A + DiT).
    GR00T_N1_7, // NVIDIA Isaac GR00T N1.7 (Qwen3 backbone + DiT).
    OCTO,       // UC Berkeley Octo small 1.5 (SmallStem16 + T5 + diffusion/L1 head).
    BITVLA,     // Microsoft BitVLA (1.58-bit ternary LM/ViT).
    VLA_ADAPTER,// OpenHelix VLA-Adapter DINOv2 + SigLIP + Bridge-Attention.
    OPENVLA_OFT,// DINOv2-L/14-reg4 + SigLIP-so400m/14 +Llama-2-7B + MLPResNet.
    VLA_JEPA,   // LeRobot Qwen3-VL-2B-Instruct+V-JEPÀ+DiT-B FM.
    TURBOVLA,   // TurboVLA (DINOv3 + BERT + VL Fusion + ACT decoder).
    ACT,        // LeRobot ACT (ResNet + transformer encoder-decoder, no language).
    COSMOS3_POLICY,// NVIDIA Cosmos3 Policy world-action model (Nemotron MoT + Wan2.2 VAE, UniPC).
    MOLMOACT2,  // Ai2 MolmoAct2 (SigLIP + Qwen3-style LM + per-layer KV flow-matching expert).
    COMPILED,   // Any policy compiled by ggml-compiler, run from its GGUF's program and `vla` manifest.
};

/**
 * @brief Common base for every concrete architecture implementation.
 *
 * Each subclass owns its llama.cpp contexts, vision tower, and any custom
 * CUDA state. Construction is performed through the per-arch
 * @c *_create factories declared below; the engine never instantiates
 * @ref ModelArchBase directly.
 */
class ModelArchBase {
public:
    Arch   arch;       ///< The architecture this instance implements.
    Config cfg{};      ///< Resolved model hyper-parameters (see @ref Config).
    Stats  stats{};    ///< Phase timings of the most recent @ref predict call.

    /**
     * @brief Construct a base for the given architecture.
     * @param a Arch tag the subclass implements.
     */
    explicit ModelArchBase(Arch a) : arch(a) {}
    virtual ~ModelArchBase() = default;

    /**
     * @brief Run a full forward pass and return one chunk of normalised actions.
     * @param in Vision+language+state inputs (see @ref Inputs).
     * @return Flattened action chunk of length
     *         @c cfg.num_steps*cfg.real_action_dim.
     */
    virtual std::vector<float> predict(const Inputs& in) = 0;

    /// Whether @ref predict honours @ref Inputs::rtc (see src/rtc.h).
    virtual bool supports_rtc() const { return false; }

    /// Set by an RTC-capable arch once a request carried a previous chunk; from
    /// then on its cached graph keeps the guidance ops (fed zeros when a request
    /// has none, which leaves the velocity bit-identical), so an episode start
    /// does not rebuild it.
    bool rtc_graph = false;

    /**
     * @brief Run only the vision tower (and projector) on @p n_images views.
     *
     * The result is what @ref Inputs::precomputed_img_emb takes, so a second
     * process (or another device) can run the LM and action head on it.
     * Archs that do not support it return false.
     * @param images  Camera views.
     * @param n_images Number of @p images.
     * @param out     Receives [n_images * tokens_per_view, hidden] floats.
     * @return true on success.
     */
    virtual bool encode_images(const ImageView* images, int n_images, std::vector<float>& out) {
        (void) images; (void) n_images; (void) out;
        return false;
    }
};

/**
 * @brief Build a SmolVLA model from its checkpoint GGUF.
 * @param mmproj_path Ignored; the vision tower is bundled in @p ckpt_path.
 * @param ckpt_path   Path to the vision+LM+action-expert GGUF.
 * @param config_path Optional JSON override; pass empty to use bundled config.
 * @return Owning pointer to the constructed model.
 */
std::unique_ptr<ModelArchBase> smolvla_create(const std::string& mmproj_path,
                                              const std::string& ckpt_path,
                                              const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a pi0 model from its checkpoint GGUF.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> pi0_create(const std::string& mmproj_path,
                                          const std::string& ckpt_path,
                                          const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a pi0.5 model from its checkpoint GGUF.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> pi05_create(const std::string& mmproj_path,
                                           const std::string& ckpt_path,
                                           const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build an Evo-1 model. Vision is baked into @p ckpt_path; pass
 *        an empty @p mmproj_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> evo1_create(const std::string& mmproj_path,
                                           const std::string& ckpt_path,
                                           const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a GR00T N1.5 model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> gr00t_n1_5_create(const std::string& mmproj_path,
                                                 const std::string& ckpt_path,
                                                 const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a GR00T N1.6 model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> gr00t_n1_6_create(const std::string& mmproj_path,
                                                 const std::string& ckpt_path,
                                                 const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a GR00T N1.7 model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> gr00t_n1_7_create(const std::string& mmproj_path,
                                                 const std::string& ckpt_path,
                                                 const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build an Octo model. Vision, T5 text encoder and tokenizer vocab are
 *        all baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> octo_create(const std::string& mmproj_path,
                                           const std::string& ckpt_path,
                                           const std::string& config_path);

/**
 * @brief Build a BitVLA model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> bitvla_create(const std::string& mmproj_path,
                                             const std::string& ckpt_path,
                                             const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a VLA-Adapter model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> vla_adapter_create(const std::string& mmproj_path,
                                                  const std::string& ckpt_path,
                                                  const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a OpenVLA-OFT model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> openvla_oft_create(const std::string& mmproj_path,
                                                  const std::string& ckpt_path,
                                                  const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a VLA-JEPA model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> vla_jepa_create(const std::string& mmproj_path,
                                                  const std::string& ckpt_path,
                                                  const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build a TurboVLA model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> turbovla_create(const std::string& mmproj_path,
                                                  const std::string& ckpt_path,
                                                  const std::string& config_path,
                                              const Options& opts);

/**
 * @brief Build an ACT model. The ResNet backbone is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> act_create(const std::string& mmproj_path,
                                          const std::string& ckpt_path,
                                          const std::string& config_path,
                                          const Options& opts);

/**
 * @brief Build a Cosmos3 Policy model (LIBERO). The VAE is baked into @p ckpt_path; the graphs are generated.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> cosmos3_policy_create(const std::string& mmproj_path,
                                                   const std::string& ckpt_path,
                                                   const std::string& config_path,
                                                   const Options& opts);

/**
 * @brief Build a MolmoAct2 model. Vision is baked into @p ckpt_path.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> molmoact2_create(const std::string& mmproj_path,
                                                const std::string& ckpt_path,
                                                const std::string& config_path,
                                                const Options& opts);

/**
 * @brief Load a GGUF written by `ggml-compiler compile`. Needs a build with
 *        VLA_COMPILED=ON; the program's `vla` manifest supplies the config.
 * @copydetails smolvla_create
 */
std::unique_ptr<ModelArchBase> compiled_create(const std::string& mmproj_path,
                                               const std::string& ckpt_path,
                                               const std::string& config_path,
                                               const Options& opts);

/**
 * @brief Inspect a GGUF and identify the architecture tag.
 *
 * Reads the GGUF metadata (without loading weights) and matches it against
 * the per-arch fingerprints declared in @c src/model.cpp.
 *
 * @param ckpt_path Path to the candidate GGUF.
 * @param[out] out  Receives the detected @ref Arch on success.
 * @return @c true if the architecture was recognised; @c false otherwise
 *         (and @p out is left untouched).
 */
bool detect_arch_from_ckpt(const std::string& ckpt_path, Arch* out);

}
