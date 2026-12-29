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
 * @file backend.h
 * @brief Compute-backend selection shared by every in-tree arch.
 *
 * Each arch used to open-code the same accelerator-then-CPU ladder, so adding a
 * backend meant editing a dozen files. They all call @ref vla::backend_init
 * instead; the ladder lives here once.
 *
 * Exactly one accelerator is compiled in, picked by the CMake flag that was
 * used (`GGML_CUDA` / `GGML_HIP` / `GGML_SYCL` / `GGML_METAL` /
 * `GGML_OPENVINO` / `GGML_CANN` / `GGML_HEXAGON` / `GGML_OPENCL`). The core
 * drives a single backend through `gallocr` rather than a scheduler. CUDA, HIP,
 * SYCL, Metal and OpenVINO have no per-op CPU fallback: an unsupported op fails
 * prediction. CANN, Hexagon and OpenCL are wrapped by @ref
 * fallback_backend_new, which runs the ops they reject on the CPU.
 */

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_SYCL
#include "ggml-sycl.h"
#include "options.h"
#include "layers/fused_ew.h"
#include "sycl/vla_sycl_ops.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#ifdef GGML_USE_OPENVINO
#include "ggml-openvino.h"
#endif
#ifdef GGML_USE_CANN
#include "ggml-cann.h"
#endif
#ifdef GGML_USE_HEXAGON
#include "ggml-hexagon.h"
#endif
#ifdef GGML_USE_OPENCL
#include "ggml-opencl.h"
#endif
#if defined(GGML_USE_HEXAGON) || defined(GGML_USE_OPENCL) || defined(GGML_USE_CANN)
#include "backend_fallback.h"
#endif

#include <cstdio>
#include <cstring>
#include <cstdlib>
#ifdef GGML_USE_OPENVINO
#include <string>
#include <unordered_set>
#endif
#include <stdlib.h>  // setenv / _putenv_s
#if defined(GGML_USE_SYCL) || defined(GGML_USE_OPENVINO) || \
    defined(GGML_USE_HEXAGON) || defined(GGML_USE_OPENCL)
#include <mutex>
#endif

namespace vla {

// setenv is POSIX. _putenv_s has no "do not overwrite" mode, so check first.
// Empty counts as unset; an empty KEY= in a compose file is not a choice.
// Used by the SYCL/OpenVINO/Hexagon/OpenCL ladders and by the FoldQuant reference switch.
inline void setenv_default(const char * key, const char * val) {
#ifdef _WIN32
    size_t len = 0;
    if (getenv_s(&len, nullptr, 0, key) == 0 && len > 1)  // len counts the NUL
        return;
    _putenv_s(key, val);
#else
    const char * cur = std::getenv(key);
    if (cur && *cur)
        return;
    setenv(key, val, /*overwrite=*/1);
#endif
}

/// Outcome of @ref backend_init. @c handle is null only if even the CPU backend
/// failed to come up, which callers treat as a fatal load error.
struct Backend {
    ggml_backend_t handle = nullptr;
    /// True only for a live CUDA backend, never for the CPU fallback. The BF16
    /// activation path needs the CUDA BF16 GEMM and elementwise kernels, so
    /// archs gate on this rather than on the compiled-in accelerator.
    bool           is_cuda = false;
    /// Same, for a live ROCm/HIP backend. It runs ggml-cuda's kernels, so graph
    /// choices made for those hold here too; vla.cpp's own CUDA kernels do not.
    bool           is_hip = false;
    /// Same, for a live SYCL backend. The BF16 activation path is served there
    /// by src/sycl/vla_sycl_bf16.cpp plus ggml-sycl's own BF16 add/mul/unary.
    bool           is_sycl = false;
    /// Same, for a live OpenVINO backend.
    bool           is_openvino = false;
    /// Same, for a live CANN (Ascend NPU) backend. It runs a subset of the ops
    /// the archs build, so like Hexagon and OpenCL it is wrapped by
    /// fallback_backend_new and the ops it rejects run on the CPU.
    bool           is_cann = false;
};

/**
 * @brief Give every tensor in a built graph a name unique within that graph.
 *
 * ggml derives a name for a result from its source -- `ggml_reshape_2d` of an
 * unnamed tensor is called " (reshaped)" -- so a graph whose intermediates were
 * never named ends up with many tensors sharing one name. That is legal ggml,
 * and llama.cpp never trips over it because it labels every node it builds.
 *
 * ggml-openvino keys its translation map on those names: two nodes with the same
 * name silently become one, and the graph it hands OpenVINO wires the wrong
 * tensor into the next op. Renaming duplicates in place before compute is enough
 * to keep them apart, and only the OpenVINO build pays for it -- elsewhere this
 * compiles to nothing, so backend logs and profiles keep the names ggml chose.
 *
 * @param gf Graph to relabel, already built.
 */
inline void graph_unique_names([[maybe_unused]] ggml_cgraph * gf) {
#ifdef GGML_USE_OPENVINO
    // Leafs cannot collide: ggml names an unnamed one "leaf_<i>" as it walks the
    // graph, and a named one came from the checkpoint. Only results carry a name
    // derived from their source, so only nodes are checked.
    const int n = ggml_graph_n_nodes(gf);

    std::unordered_set<std::string> seen;
    seen.reserve((size_t) n);

    char buf[GGML_MAX_NAME];
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (seen.insert(ggml_get_name(t)).second) continue;
        // Local buffer: ggml_format_name would pass t->name as both destination
        // and "%s" source, and glibc empties it. Index leads so truncation eats
        // the tail, not the distinguisher. k steps by n to stay out of range.
        for (int k = i; ; k += n) {
            std::snprintf(buf, sizeof(buf), "%d#%s", k, ggml_get_name(t));
            if (seen.insert(buf).second) break;
        }
        ggml_set_name(t, buf);
    }
#endif
}

/**
 * @brief Allocate an arch's weights and tag the buffer as holding weights.
 *
 * `ggml_backend_alloc_ctx_tensors` leaves the buffer on the default
 * `GGML_BACKEND_BUFFER_USAGE_ANY`, which backends read as "this is not weights".
 * ggml-openvino takes it literally and classifies every ANY tensor as a KV
 * cache, giving it a dynamic sequence dimension; the first translator that asks
 * a weight for its static shape then throws `to_shape was called on a dynamic
 * shape`. Tagging the buffer is what llama.cpp does with its own weights, and it
 * is what lets the OpenVINO frontend fold them in as constants.
 *
 * @return The weight buffer, or null if the allocation failed (OOM).
 */
inline ggml_backend_buffer_t alloc_weights(ggml_context * ctx, ggml_backend_t backend) {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    return buf;
}

/**
 * @brief K or V as the compiled-in backend's flash-attention kernel takes it.
 *
 * The archs hand `ggml_flash_attn_ext` F32 K/V. Hexagon's kernel accepts only
 * F16 or Q8_0 K/V, so F32 sends every attention to the CPU fallback, and a
 * 10-step denoise loop then copies its activations back and forth once per
 * layer per step. Cast before any permute: the NPU's copy kernel converts
 * contiguous tensors only. Everywhere else this returns @p t untouched, so the
 * graph and its numerics are unchanged. ggml-cann also takes only F16 K/V, but
 * casting there measured 3x slower than the CPU fallback (SmolVLA, A3), so
 * SmolVLA uses explicit attention on CANN instead (attn_mlp).
 */
inline ggml_tensor * fa_kv([[maybe_unused]] ggml_context * ctx, ggml_tensor * t) {
#ifdef GGML_USE_HEXAGON
    return t->type == GGML_TYPE_F16 ? t : ggml_cast(ctx, t, GGML_TYPE_F16);
#else
    return t;
#endif
}

/**
 * @brief Whether the compiled-in backend's matrix unit multiplies with F16
 * activations whatever the weight type (Hexagon's HMX).
 */
constexpr bool hmx_f16_activations() {
#ifdef GGML_USE_HEXAGON
    return true;
#else
    return false;
#endif
}

/**
 * @brief Keep the matmuls with weight @p w on the CPU where the compiled-in
 * backend would round their activations to F16 (Hexagon's matrix unit).
 *
 * See fallback_keep_on_cpu(). Elsewhere this does nothing.
 */
inline void keep_matmul_on_cpu([[maybe_unused]] const ggml_tensor * w) {
#ifdef GGML_USE_HEXAGON
    fallback_keep_on_cpu(w);
#endif
}

/**
 * @brief `ggml_concat(a, b, 2)` of [d0, d1, n] tensors, as the compiled-in
 * backend runs it.
 *
 * Hexagon runs a concat on the NPU only as a dim-1 copy of whole rows; any other
 * goes to the CPU fallback (src/backend_fallback.cpp). For contiguous inputs a
 * dim-2 concat appends whole d0*d1 rows, so it is done as a dim-1 concat of the
 * [d0*d1, n] views, which writes the same bytes. Everywhere else, and for
 * non-contiguous inputs, this is ggml_concat(a, b, 2).
 */
inline ggml_tensor * concat_dim2(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
#ifdef GGML_USE_HEXAGON
    if (ggml_is_contiguous(a) && ggml_is_contiguous(b) && a->ne[3] == 1 && b->ne[3] == 1 &&
        a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1]) {
        ggml_tensor * rows = ggml_concat(ctx, ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1], a->ne[2]),
                                         ggml_reshape_2d(ctx, b, b->ne[0] * b->ne[1], b->ne[2]), 1);
        return ggml_reshape_3d(ctx, rows, a->ne[0], a->ne[1], a->ne[2] + b->ne[2]);
    }
#endif
    return ggml_concat(ctx, a, b, 2);
}

/**
 * @brief A GEMM's inner width as the compiled-in backend's matmul takes it.
 *
 * Hexagon's matrix unit (HMX) takes an F16 weight only when both of its dims
 * are multiples of 32; anything else runs on the vector units. SigLIP's
 * 4304-wide MLP spends 440 ms there per tower on the IQ-10, against about
 * 0.5 ms a matmul on the HMX. Everywhere else this returns @p n.
 */
inline int64_t gemm_width(int64_t n) {
#ifdef GGML_USE_HEXAGON
    return (n + 31) / 32 * 32;
#else
    return n;
#endif
}

/**
 * @brief `ggml_gelu_erf`, in ops the compiled-in backend runs.
 *
 * ggml-hexagon has no GELU_ERF, so every MLP that uses it round-trips its
 * activations through the CPU. There it is x*sigmoid(p(x)), p an odd cubic in
 * x clamped to [-5, 5] fitted to logit(Phi(x)): within 2.5e-5 of the exact
 * GELU for every x. Elsewhere this is plain ggml_gelu_erf.
 */
inline ggml_tensor * gelu_erf(ggml_context * ctx, ggml_tensor * x) {
#ifdef GGML_USE_HEXAGON
    ggml_tensor * xc = ggml_clamp(ctx, x, -5.0f, 5.0f);
    ggml_tensor * x2 = ggml_mul(ctx, xc, xc);
    ggml_tensor * p  = ggml_mul(ctx, ggml_scale_bias(ctx, x2, -7.0303601711e-4f, 7.4011308986e-2f), x2);
    p = ggml_mul(ctx, ggml_scale_bias(ctx, p, 1.0f, 1.5950157475f), xc);
    return ggml_mul(ctx, x, ggml_sigmoid(ctx, p));
#else
    return ggml_gelu_erf(ctx, x);
#endif
}

inline ggml_tensor * geglu(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up) {
#if !defined(GGML_USE_METAL) && !defined(GGML_USE_OPENVINO) && \
    !defined(GGML_USE_HEXAGON) && !defined(GGML_USE_OPENCL)
    // ggml-sycl's fused GEGLU (b11223+) handles F32/F16 only and asserts on BF16
    // without declining it in supports_op, hence the type check.
    if (gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32)
        return ggml_geglu_split(ctx, gate, up);
#endif
#ifdef GGML_USE_SYCL
    // BF16 goes through the in-tree fused node, when a model registered it.
    if (gate->type == GGML_TYPE_BF16 && up->type == GGML_TYPE_BF16 && fused_ew_registered())
        return fused_geglu(ctx, gate, up);
#endif
    return ggml_mul(ctx, ggml_gelu(ctx, gate), up);
}

/**
 * @brief An arch's default resident type for GEMM weights, on this backend.
 *
 * Most archs keep BF16 weights resident. Hexagon has no BF16 kernel for any op
 * and Adreno's OpenCL backend none for MUL_MAT, so BF16 there means every GEMM
 * runs on the CPU fallback. F16 holds every BF16 value in the normal range
 * exactly (it has more mantissa bits), so the swap costs nothing. (On Adreno
 * that holds only with the xmem GEMM off; see the OpenCL rung.)
 * `--weight-dtype` still overrides.
 */
inline ggml_type default_weight_dtype(ggml_type arch_default) {
#if defined(GGML_USE_HEXAGON) || defined(GGML_USE_OPENCL)
    return arch_default == GGML_TYPE_BF16 ? GGML_TYPE_F16 : arch_default;
#else
    return arch_default;
#endif
}

/**
 * @brief Whether towers use flash attention when `--flash-attn` is not given.
 *
 * On Hexagon the explicit path's 1024x1024 F32 score matmuls are what make
 * SmolVLA's vision stage take 3.8 s; flash attention runs it in 0.44 s within
 * the fidelity bar. Everywhere else the default stays off.
 */
constexpr bool default_flash_attn() {
#ifdef GGML_USE_HEXAGON
    return true;
#else
    return false;
#endif
}

/// GPU ordinal for CUDA, HIP and SYCL; `VLA_DEVICE` overrides. Junk is rejected,
/// not silently read as device 0.
inline int backend_device_index() {
    const char * e = std::getenv("VLA_DEVICE");
    if (!e || !*e)
        return 0;
    char * end = nullptr;
    const long idx = std::strtol(e, &end, 10);
    if (*end != '\0' || idx < 0 || idx > 1024) {
        std::fprintf(stderr, "vla: ignoring VLA_DEVICE='%s' (not a device index); using 0\n", e);
        return 0;
    }
    return (int) idx;
}

/**
 * @brief Bring up the best compute backend available to this build.
 *
 * @param tag        Log prefix identifying the arch, e.g. @c "vla(pi0)".
 * @param n_threads  Thread count handed to the CPU backend if it is used.
 * @return The backend plus the flags the arch records about it.
 */
inline Backend backend_init(const char * tag, int n_threads) {
    Backend b;

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
    {
        const int dev = backend_device_index();
        b.handle = ggml_backend_cuda_init(dev);
        if (b.handle) {
            b.is_cuda = true;
            std::printf("%s: backend = CUDA (device %d)\n", tag, dev);
        } else {
            std::fprintf(stderr, "%s: ggml_backend_cuda_init failed; falling back to CPU\n", tag);
        }
    }
#elif defined(GGML_USE_HIP)
    {
        // ggml-hip compiles the ggml-cuda sources and keeps their entry points.
        const int dev = backend_device_index();
        b.handle = ggml_backend_cuda_init(dev);
        if (b.handle) {
            b.is_hip = true;
            char desc[256] = { 0 };
            ggml_backend_cuda_get_device_description(dev, desc, sizeof(desc));
            std::printf("%s: backend = ROCm/HIP (device %d: %s)\n", tag, dev, desc);
        } else {
            std::fprintf(stderr, "%s: ggml_backend_cuda_init failed on ROCm; falling back to CPU\n", tag);
        }
    }
#elif defined(GGML_USE_SYCL)
    {
        // ggml-sycl's VMM pool hands out virtual-memory-backed pointers that
        // oneDNN cannot wrap in a dnnl::memory: the GEMM aborts the process with
        // "could not create a memory object". Any src0 that is not already F32
        // (BF16, F16, and every quantized type) is converted into that pool
        // first, so the crash hits most checkpoints. Turning the pool off is
        // also the faster of the two workarounds -- measurably better than
        // disabling oneDNN outright. Only a default: an explicit setting wins,
        // for Intel GPUs where the pool is worth keeping.
        // ggml reads this on the first SYCL entry point, so it must be set here.
        // call_once: concurrent model_load would race on the environment.
        static std::once_flag vmm_once;
        std::call_once(vmm_once, [] { setenv_default("GGML_SYCL_ENABLE_VMM", "0"); });

        // ggml_backend_sycl_init() guards the device index with assert(), which
        // a Release build compiles out and then indexes past the device array.
        // Range-check here so a SYCL build on a box with no Intel GPU (or a bad
        // VLA_DEVICE) lands on CPU instead of corrupting memory.
        const int dev   = backend_device_index();
        const int n_dev = ggml_backend_sycl_get_device_count();
        if (dev >= n_dev) {
            std::fprintf(stderr, "%s: SYCL device %d out of range (%d visible); falling back to CPU\n",
                         tag, dev, n_dev);
        } else if ((b.handle = ggml_backend_sycl_init(dev)) != nullptr) {
            b.is_sycl = true;
            // The in-tree hook declines every op it does not own, so it is safe
            // on F32 graphs. FLASH_ATTN_EXT, which it does own, runs on oneDNN's
            // SDPA for every activation dtype.
            vla::sycl_register_bf16_ops();
            vla::set_fa_takes_views(true);
            char desc[256] = { 0 };
            ggml_backend_sycl_get_device_description(dev, desc, sizeof(desc));
            std::printf("%s: backend = SYCL (device %d: %s)\n", tag, dev, desc);
        } else {
            std::fprintf(stderr, "%s: ggml_backend_sycl_init failed; falling back to CPU\n", tag);
        }
    }
#elif defined(GGML_USE_METAL)
    {
        b.handle = ggml_backend_metal_init();
        if (b.handle) {
            std::printf("%s: backend = Metal\n", tag);
        } else {
            std::fprintf(stderr, "%s: ggml_backend_metal_init failed; falling back to CPU\n", tag);
        }
    }
#elif defined(GGML_USE_OPENVINO)
    {
        // ggml-openvino translates a graph under 20 nodes literally and anything
        // larger through a decoder-only-LLM model builder that infers a KV cache
        // and one position input. No vla.cpp graph is that shape and all of them
        // are far larger, so raise the bar the literal path is chosen under;
        // scripts/patch_ggml_openvino.py is what makes the threshold settable.
        // Only a default: an explicit setting wins. The patched reader latches it
        // on the first graph_compute, so here is early enough. call_once because
        // a concurrent model_load would race on the environment.
        static std::once_flag naive_once;
        std::call_once(naive_once, [] { setenv_default("GGML_OPENVINO_NAIVE_GRAPH_SIZE", "1000000"); });

        // pi0 runs its whole 10-step denoise loop inside a single graph, so the
        // GPU plugin's F16 arithmetic compounds across every step with nothing to
        // reset it. On the continuous action dims that shows up as ~4e-2 against
        // an F32 reference, and it is enough to move the bistable gripper channel
        // across its threshold a step early -- which reads as a 1.7 error on a
        // metric, and as the gripper closing late on a robot. Asking the GPU for
        // F32 puts it back at 6.5e-5, and costs about 3x (383 ms -> 1170 ms).
        // Only pi0 needs it: every other arch is inside the bar on the GPU at F16.
        // A default, so GGML_OPENVINO_GPU_PRECISION=f16 still wins.
        // Exact match: `tag` is the log prefix, and "vla(pi05)" contains "vla(pi0)",
        // so anything looser would drag pi0.5 in too -- it does not need this.
        if (tag && std::strcmp(tag, "vla(pi0)") == 0) {
            setenv_default("GGML_OPENVINO_GPU_PRECISION", "f32");
        }

        // VLA_DEVICE does not apply: the target is chosen by name through
        // GGML_OPENVINO_DEVICE (CPU / GPU / NPU) and resolved inside ggml.
        //
        // OpenVINO's blob cache reloads a graph that computes the wrong thing:
        // cold run correct, next run wrong, nothing logged. A warning is no use
        // when stderr goes nowhere, so clear it and make opting back in explicit.
        if (const char * cd = std::getenv("GGML_OPENVINO_CACHE_DIR"); cd && *cd) {
            const char * allow = std::getenv("VLA_ALLOW_OV_CACHE");
            const bool   keep  = allow && allow[0] == '1' && allow[1] == '\0';
            std::fprintf(stderr,
                         "%s: WARNING GGML_OPENVINO_CACHE_DIR is set. Reloading cached blobs has been\n"
                         "%s:         seen to produce silently incorrect actions on the GPU plugin.\n"
                         "%s:         %s See docs/backend/ov.md.\n",
                         tag, tag, tag,
                         keep ? "Kept: VLA_ALLOW_OV_CACHE=1."
                              : "Ignoring it; set VLA_ALLOW_OV_CACHE=1 to keep it.");
            if (!keep) {
#ifdef _WIN32
                _putenv_s("GGML_OPENVINO_CACHE_DIR", "");
#else
                unsetenv("GGML_OPENVINO_CACHE_DIR");
#endif
            }
        }

        // ggml registers one device per OpenVINO device, and only the one
        // GGML_OPENVINO_DEVICE selects runs anything; it is the one typed GPU.
        // A name OpenVINO does not list aborts inside ggml with the list.
        const char * want = std::getenv("GGML_OPENVINO_DEVICE");
        {
            ggml_backend_reg_t reg = ggml_backend_openvino_reg();
            for (size_t i = 0; i < ggml_backend_reg_dev_count(reg) && !b.handle; ++i) {
                if (ggml_backend_dev_type(ggml_backend_reg_dev_get(reg, i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    b.handle = ggml_backend_openvino_init((int) i);
                }
            }
        }
        b.is_openvino = b.handle != nullptr;
        if (b.handle) {
            std::printf("%s: backend = OPENVINO (asked for %s, see ggml's \"using device\" line)\n",
                        tag, (want && *want) ? want : "CPU");
        } else {
            std::fprintf(stderr, "%s: ggml_backend_openvino_init failed; falling back to CPU\n", tag);
        }
    }
#elif defined(GGML_USE_CANN)
    {
        // ggml_backend_cann_init() range-checks the device, so a VLA_DEVICE past
        // the registered NPUs lands on the CPU instead of aborting. The aclnn
        // kernels cover a subset of the ops the archs build, and which of those
        // a graph gets depends on tensor shapes, so the backend goes through the
        // same CPU fallback wrapper as Hexagon and OpenCL.
        const int      dev   = backend_device_index();
        ggml_backend_t accel = ggml_backend_cann_init(dev);
        if (!accel) {
            std::fprintf(stderr, "%s: ggml_backend_cann_init failed on device %d; falling back to CPU\n",
                         tag, dev);
        } else if ((b.handle = fallback_backend_new(accel, n_threads)) != nullptr) {
            b.is_cann = true;
            std::printf("%s: backend = CANN (device %d: %s), rejected ops on CPU (%d threads)\n",
                        tag, dev, ggml_backend_name(b.handle), n_threads);
        }
    }
#elif defined(GGML_USE_HEXAGON) || defined(GGML_USE_OPENCL)
    {
        // Both go through the registry: ggml_backend_hexagon_init is declared
        // but has no definition upstream. VLA_DEVICE indexes the registry's
        // devices (HTP sessions, or OpenCL GPUs), and VLA_DEVICE=cpu skips the
        // accelerator so the same build yields the CPU reference an
        // accelerator run is checked against.
        const char * want = std::getenv("VLA_DEVICE");
        if (want && (std::strcmp(want, "cpu") == 0 || std::strcmp(want, "CPU") == 0)) {
            std::printf("%s: VLA_DEVICE=%s, not starting the accelerator\n", tag, want);
        } else {
#ifdef GGML_USE_HEXAGON
            // Op fusion stays at ggml's default, on. It cost SmolVLA 1.2e-2
            // max|delta| at b11223; since v1.0.0 its output is bit-identical to
            // GGML_HEXAGON_OPFUSION=0, and SmolVLA runs 7% faster (VENTUNO Q).
            hexagon_default_skel_path();
            ggml_backend_reg_t reg  = ggml_backend_hexagon_reg();
            const char *       what = "Hexagon";
#else
            // Adreno's "xmem" F16xF32 GEMM prepacks weights into images: it
            // rounds activations (SmolVLA 5.0e-3 max|delta| against an F32
            // reference, 2.9e-4 without it) and aborts with CL_OUT_OF_RESOURCES
            // on GR00T N1.7's larger weights. It is ~1.4x faster where it works,
            // so only a default: GGML_OPENCL_ADRENO_XMEM_GEMM=1 turns it back on.
            static std::once_flag xmem_once;
            std::call_once(xmem_once, [] { setenv_default("GGML_OPENCL_ADRENO_XMEM_GEMM", "0"); });
            ggml_backend_reg_t reg  = ggml_backend_opencl_reg();
            const char *       what = "OpenCL";
#endif
            const int      dev   = backend_device_index();
            const size_t   n_dev = reg ? ggml_backend_reg_dev_count(reg) : 0;
            ggml_backend_t accel = nullptr;
            if ((size_t) dev >= n_dev) {
                std::fprintf(stderr,
                             "%s: %s device %d out of range (%zu visible); falling back to CPU\n",
                             tag, what, dev, n_dev);
            } else if (!(accel = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, dev), nullptr))) {
                std::fprintf(stderr, "%s: %s init failed; falling back to CPU\n", tag, what);
            } else if ((b.handle = fallback_backend_new(accel, n_threads)) != nullptr) {
                std::printf("%s: backend = %s (%s), rejected ops on CPU (%d threads)\n",
                            tag, what, ggml_backend_name(b.handle), n_threads);
            }
        }
    }
#endif

    if (!b.handle) {
        b.handle = ggml_backend_cpu_init();
        if (!b.handle) {
            std::fprintf(stderr, "%s: ggml_backend_cpu_init failed\n", tag);
            return b;
        }
        ggml_backend_cpu_set_n_threads(b.handle, n_threads);
        std::printf("%s: backend = CPU (%d threads)\n", tag, n_threads);
    }
    return b;
}

}  // namespace vla
