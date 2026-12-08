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

#include "arch.h"
#include "loader.h"
#include "options.h"
#include "model.h"
#include "rtc.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "backend.h"
#include "gguf.h"
#include "gguf_reader.h"
#include "scratch_ctx.h"
#include "act_dtype.h"
#include "cuda/vla_cuda_ops.h"
#include "layers/fused_ops.h"
#include "modules/preprocess.h"
#include "sycl/vla_sycl_ops.h"
#include "env_flag.h"
#include "layers/fused_ew.h"
#include "modules/encoder.h"
#include "modules/fused_lm.h"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace vla {
namespace {


struct Qwen2LayerW {
    ggml_tensor *attn_norm, *Wq, *bq, *Wk, *bk, *Wv, *bv, *Wo, *ffn_norm, *Wgate, *Wup, *Wdown;
    // Evo1ModelArch::fused: the layer as modules/fused_lm.h takes it, in place
    // of the separate weights above.
    FusedLmW fw;
};
struct DitLayerW {
    ggml_tensor *n1w, *n1b, *n2w, *n2b, *Win, *bin, *Wo, *bo, *f1w, *f1b, *f2w, *f2b;
};
struct ViTLayerW {
    ggml_tensor *n1w, *n1b, *n2w, *n2b, *ls1, *ls2, *Wqkv, *bqkv, *Wproj, *bproj, *Wfc1, *bfc1, *Wfc2, *bfc2;
};

}

struct Evo1ModelArch : public ModelArchBase {
    Evo1ModelArch() : ModelArchBase(Arch::EVO1) {}
    ~Evo1ModelArch() override;

    // Opened once at load: reopening per predict re-parses the whole GGUF header.
    gguf_reader           io{"evo1"};
    ggml_backend_t        backend     = nullptr;
    int                   n_threads   = default_cpu_threads();
    ggml_context *        ctx_weights = nullptr;
    scratch_ctx           vision_scratch;

    struct MainKey {
        int64_t seq=-1, nsteps=-1; bool rtc=false;
        bool operator==(const MainKey & o) const {
            return seq==o.seq && nsteps==o.nsteps && rtc==o.rtc;
        }
    };
    struct MainIO {
        ggml_tensor *t_embeds=nullptr,*t_pos=nullptr,*t_lmmask=nullptr,*t_qmask=nullptr;
        ggml_tensor *t_state=nullptr,*t_x=nullptr,*t_amask=nullptr,*x_action=nullptr;
        ggml_tensor *t_dmask=nullptr;
        RtcIO rtc;
        std::vector<int32_t> lm_ok;
    };
    graph_cache<MainKey, MainIO> main_graph;
    ggml_backend_buffer_t weight_buf  = nullptr;
    ggml_type             matmul_type = GGML_TYPE_BF16;
    // Activation dtype carried between ops. F32 by default; BF16 under
    // --act-dtype bf16, which removes the per-GEMM F32<->BF16 round trip ggml
    // pays when BF16 weights meet F32 activations. See mm_act/as_type below.
    ggml_type             act_type    = GGML_TYPE_F32;
    bool                  fused_ops   = false;   // CUDA fused (bit-exact) paths, F32 activations only
    bool                  fused_vit = false, fused_lm = false, fused_dit = false;   // per tower (VLA_FUSED_OPS=vit / lm / dit for A/B checks)
    // The fused graph (SYCL, BF16 activations, view-taking flash attention):
    // InternViT as EncStack's fused blocks with LayerScale folded into the proj
    // and fc2 weights, the LM and DiT layers as fused nodes (layers/fused_ew.h).
    bool                  fused       = false;
    EncStack              vit_enc;
    FusedRmsSpec          lm_rms_spec;
    FusedLNormSpec        proj_ln_spec;

    int64_t lm_hidden=896, lm_layers=14, n_q=14, n_kv=2, lm_head_dim=64, lm_inter=4864;
    int64_t embed_dim=896, dit_layers=8, dit_heads=8;
    int64_t horizon=50, per_a=24, action_dim=1200, num_steps=32;
    int64_t num_image_token=256, n_images=3, max_text_length=1024;
    int64_t img_ctx_id=151667, img_start_id=151665, img_end_id=151666, pad_token_id=151643;
    int64_t real_state_dim=8, real_action_dim=7;
    int64_t vit_hidden=1024, vit_layers=24, vit_heads=16, image_size=448, patch_size=14;
    float   lm_rms_eps=1e-6f, proj_ln_eps=1e-5f, norm_eps_denom=1e-8f, vit_ln_eps=1e-6f;
    float   lm_rope_base=1000000.0f;
    bool    have_vision = false;

    ggml_tensor * lm_output_norm = nullptr;
    std::vector<Qwen2LayerW> lm;

    ggml_tensor *vit_patch_w=nullptr,*vit_patch_b=nullptr,*vit_cls=nullptr,*vit_pos=nullptr;
    std::vector<ViTLayerW> vit;
    ggml_tensor *mm_ln_w=nullptr,*mm_ln_b=nullptr,*mm_W1=nullptr,*mm_b1=nullptr,*mm_W2=nullptr,*mm_b2=nullptr;

    ggml_tensor *ae_W1=nullptr,*ae_b1=nullptr,*ae_W2=nullptr,*ae_b2=nullptr,*ae_W3=nullptr,*ae_b3=nullptr,*ae_pos=nullptr;
    std::vector<DitLayerW> dit;
    ggml_tensor *norm_out_w=nullptr,*norm_out_b=nullptr,*seq_pool_w=nullptr,*seq_pool_b=nullptr;
    ggml_tensor *head_W1=nullptr,*head_b1=nullptr,*head_W2=nullptr,*head_b2=nullptr,*time_pos=nullptr;
    ggml_tensor *state_W1=nullptr,*state_b1=nullptr,*state_W2=nullptr,*state_b2=nullptr;

    std::vector<float> state_min, state_max, action_min, action_max;

    std::vector<float> predict(const Inputs& in) override;
    bool supports_rtc() const override { return true; }
};

namespace {

// BF16 activation path (--act-dtype bf16); see act_dtype.h for what
// mm_act/as_type do and why. The split here: GEMMs, bias adds, residuals,
// norms and activations in BF16; attention scores, softmax and RoPE in F32;
// and the flow-matching Euler integrator in F32 so 32 steps of dt = 1/32 do
// not quantise. At act_type == GGML_TYPE_F32 the graph is unchanged.

ggml_tensor * build_qwen2_layer(ggml_context * C, const Evo1ModelArch & m, const Qwen2LayerW & w,
                                ggml_tensor * h, ggml_tensor * positions, ggml_tensor * mask, int64_t seq,
                                ggml_tensor * qmask = nullptr) {
    const int64_t hd = m.lm_head_dim, n_q = m.n_q, n_kv = m.n_kv, hq = n_q * hd;
    const ggml_type at = m.act_type;
    const float scale = 1.0f/std::sqrt((float) hd);
    if (m.fused_lm && cublas_rows(seq) && seq <= 4096) {
        // The same layer on the fused (bit-identical) kernels: RMSNorm into the
        // BF16 operand, bias + NEOX RoPE + head layout in one pass per operand,
        // exact attention (K/V broadcast over query heads, the mask), SiLU-gated
        // FFN into the BF16 operand.
        ggml_tensor * hn = fused_rms_mul(C, h, w.attn_norm, m.lm_rms_eps,
                                         bf16_operand(w.Wq, seq) && bf16_operand(w.Wk, seq) && bf16_operand(w.Wv, seq));
        ggml_tensor * Q  = fused_heads_rope(C, mm_exact(C, w.Wq, hn), positions, nullptr, hd, n_q,  m.lm_rope_base, false, w.bq);
        ggml_tensor * K  = fused_heads_rope(C, mm_exact(C, w.Wk, hn), positions, nullptr, hd, n_kv, m.lm_rope_base, false, w.bk);
        ggml_tensor * Vt = fused_heads_rope(C, mm_exact(C, w.Wv, hn), nullptr,   nullptr, hd, n_kv, m.lm_rope_base, true,  w.bv);
        ggml_tensor * attn_out = mm_exact(C, w.Wo, fused_attn_exact(C, Q, K, Vt, scale, bf16_operand(w.Wo, seq), 1, mask));
        if (qmask)
            attn_out = ggml_mul(C, attn_out, qmask);
        ggml_tensor * h_attn = ggml_add(C, h, attn_out);
        ggml_tensor * hn2 = fused_rms_mul(C, h_attn, w.ffn_norm, m.lm_rms_eps, bf16_operand(w.Wgate, seq) && bf16_operand(w.Wup, seq));
        ggml_tensor * mid = fused_silu_mul(C, mm_exact(C, w.Wgate, hn2), mm_exact(C, w.Wup, hn2), bf16_operand(w.Wdown, seq));
        return ggml_add(C, h_attn, mm_exact(C, w.Wdown, mid));
    }
    ggml_tensor * h_n1 = ggml_mul(C, ggml_rms_norm(C, h, m.lm_rms_eps), w.attn_norm);
    ggml_tensor * qp = ggml_add(C, mm_act(C, w.Wq, h_n1, at), w.bq);
    ggml_tensor * kp = ggml_add(C, mm_act(C, w.Wk, h_n1, at), w.bk);
    ggml_tensor * vp = ggml_add(C, mm_act(C, w.Wv, h_n1, at), w.bv);
    // RoPE, scores and softmax stay F32 (autocast keeps softmax in fp32, and the
    // flash-attention experiment showed evo1's SR is sensitive to attention precision)
    qp = as_type(C, qp, GGML_TYPE_F32);
    kp = as_type(C, kp, GGML_TYPE_F32);
    vp = as_type(C, vp, GGML_TYPE_F32);
    ggml_tensor * q_rope = ggml_rope_ext(C, ggml_reshape_3d(C, qp, hd, n_q,  seq), positions, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 0, m.lm_rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * k_rope = ggml_rope_ext(C, ggml_reshape_3d(C, kp, hd, n_kv, seq), positions, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, 0, m.lm_rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * att;
    if (vla::flash_attn_enabled() && vla::fa_takes_views()) {
        // Fused attention straight off the RoPE'd views (see fa_takes_views).
        // The mask holds only 0 and -inf, exact in F16, which is what FA takes.
        ggml_tensor * fa = ggml_flash_attn_ext(
            C, ggml_permute(C, q_rope, 0, 2, 1, 3), ggml_permute(C, k_rope, 0, 2, 1, 3),
            ggml_permute(C, ggml_reshape_3d(C, vp, hd, n_kv, seq), 0, 2, 1, 3),
            mask ? ggml_cast(C, mask, GGML_TYPE_F16) : nullptr, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        att = ggml_reshape_2d(C, fa, hq, seq);
    } else {
        ggml_tensor * Q = ggml_cont(C, ggml_permute(C, q_rope, 0, 2, 1, 3));
        // fa_kv: on Hexagon K and V go to F16, so both matmuls run on the HMX, which
        // takes no batched F32 src0 (1 s of vector-unit time per chunk on the IQ-10).
        // The scores still accumulate in F32 and the softmax stays F32: 4.3e-4 from
        // the CPU F32 reference there. Other backends keep F32 K/V.
        ggml_tensor * K = fa_kv(C, ggml_cont(C, ggml_permute(C, k_rope, 0, 2, 1, 3)));
        ggml_tensor * V = fa_kv(C, ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, vp, hd, n_kv, seq), 1, 2, 0, 3)));
        ggml_tensor * kq = ggml_mul_mat(C, K, Q); ggml_prec_set_acc(kq, GGML_PREC_F32);
        ggml_tensor * aw = ggml_soft_max_ext(C, kq, mask, scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(C, V, aw);
        att = ggml_reshape_2d(C, ggml_cont(C, ggml_permute(C, kqv, 0, 2, 1, 3)), hq, seq);
    }
    ggml_tensor * attn_out = mm_act(C, w.Wo, as_type(C, att, at), at);
    if (qmask)
        attn_out = ggml_mul(C, attn_out, qmask);
    ggml_tensor * h_attn = ggml_add(C, h, attn_out);
    ggml_tensor * h_n2 = ggml_mul(C, ggml_rms_norm(C, h_attn, m.lm_rms_eps), w.ffn_norm);
    ggml_tensor * gate = ggml_silu(C, mm_act(C, w.Wgate, h_n2, at));
    ggml_tensor * up   = mm_act(C, w.Wup, h_n2, at);
    return ggml_add(C, h_attn, mm_act(C, w.Wdown, ggml_mul(C, gate, up), at));
}

// Fused attention for the InternViT tower.
//
// The tower runs 1025 tokens (32x32 patches + CLS) per view over 24 layers, so
// the explicit path below materialises a 1025x1025 score matrix for each of 16
// heads — ~67 MiB per layer, written by the matmul, read and rewritten by the
// softmax, then read again by the AV matmul. That memory traffic, not the FLOPs,
// is what made the vision stage dominate evo1's latency.
//
// Flash attention keeps the scores in registers/shared memory instead. It is
// also what the reference implementation does: InternVL3's `InternAttention`
// calls `flash_attn_varlen_qkvpacked_func` whenever flash-attn is importable
// (see modeling_intern_vit.py), so this path is closer to the upstream model
// than the explicit one, not a divergence from it.
//
// OPT-IN (--flash-attn), not default. It cuts the vision stage from ~132 ms to
// ~82 ms, but ggml's CUDA flash attention computes K/V at F16 — fattn.cu accepts
// an F32 K/V only by reinterpreting it as F16, so there is no full-precision FA
// path on this backend. Over 24 ViT layers that moved actions by ~1e-2 and
// measured 92/100 on libero_object against 97/100 for explicit attention
// (n=100, same binary). That is inside sampling noise at ~1.6 SE, but the drop
// concentrated in the two tasks the control aced, so the default stays on the
// accuracy-preserving path and the speedup is opt-in.

ggml_tensor * evo1_flash_attn(ggml_context * C, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                              float scale, int64_t hidden, int64_t N) {
    // K/V stay F32. Casting them to F16 (as some in-tree FA helpers do) costs
    // real precision: over 24 ViT layers it moved evo1's actions by ~1e-2, which
    // is enough to change a LIBERO episode's outcome. smolvla's expert passes
    // F32 K/V to the same op, so the backend handles it. Hexagon's kernel takes
    // F16 K/V only, and casting there measured 3.9e-2 against the CPU reference,
    // so on Hexagon this attention runs on the CPU fallback instead.
    ggml_tensor * o = ggml_flash_attn_ext(C, q, k, v, nullptr, scale, 0.0f, 0.0f);
    // F32 accumulation keeps the softmax/AV reduction at the precision the
    // explicit path used, so switching kernels does not move the actions.
    ggml_prec_set_acc(o, GGML_PREC_F32);
    return ggml_reshape_2d(C, o, hidden, N);
}

ggml_tensor * build_internvit_layer(ggml_context * C, const Evo1ModelArch & m, const ViTLayerW & w,
                                    ggml_tensor * x, int64_t N) {
    const int64_t H = m.vit_hidden, n_heads = m.vit_heads, hd = H/n_heads;
    const ggml_type at = m.act_type;
    const float scale = 1.0f/std::sqrt((float) hd);
    if (m.fused_vit && !vla::flash_attn_enabled()) {
        // The same block on the fused (bit-identical) kernels: LayerNorm into the
        // BF16 operand, bias + head split + V^T in one pass, exact attention,
        // bias + layer scale + residual and bias + GELU (erf) epilogues.
        ggml_tensor * n1  = fused_ln(C, x, w.n1w, w.n1b, m.vit_ln_eps, false, bf16_operand(w.Wqkv, N));
        ggml_tensor * qkv = fused_qkv_heads(C, mm_exact(C, w.Wqkv, n1), w.bqkv, nullptr, nullptr, 3, hd, n_heads, N, 1, 0b100, 0);
        ggml_tensor * att = attention_rows_exact(C, fused_part(C, qkv, 0, false), fused_part(C, qkv, 1, false),
                                                 fused_part(C, qkv, 2, true), scale, H, N, 1, bf16_operand(w.Wproj, N));
        ggml_tensor * x1  = fused_bias_gate_res(C, mm_exact(C, w.Wproj, att), w.bproj, w.ls1, x);
        ggml_tensor * n2  = fused_ln(C, x1, w.n2w, w.n2b, m.vit_ln_eps, false, bf16_operand(w.Wfc1, N));
        ggml_tensor * ff  = fused_bias_gelu_erf(C, mm_exact(C, w.Wfc1, n2), w.bfc1, bf16_operand(w.Wfc2, N));
        return fused_bias_gate_res(C, mm_exact(C, w.Wfc2, ff), w.bfc2, w.ls2, x1);
    }
    ggml_tensor * x_n1 = ggml_add(C, ggml_mul(C, ggml_norm(C, x, m.vit_ln_eps), w.n1w), w.n1b);
    ggml_tensor * qkv = ggml_add(C, mm_act(C, w.Wqkv, x_n1, at), w.bqkv);
    ggml_tensor * att;
    if (vla::flash_attn_enabled() && vla::fa_takes_views()) {
        // The backend's FA converts on load and reads any strides, so it takes
        // [hd, N, heads] views straight into the packed QKV plane: no F32 cast,
        // no slice copies, no contiguous permutes. Same values reach the kernel.
        auto heads_view = [&](int which) {
            const size_t es = ggml_element_size(qkv);
            ggml_tensor * v3 = ggml_view_3d(C, qkv, hd, n_heads, N, hd * es, qkv->nb[1],
                                            (size_t) which * H * es);
            return ggml_permute(C, v3, 0, 2, 1, 3);
        };
        att = evo1_flash_attn(C, heads_view(0), heads_view(1), heads_view(2), scale, H, N);
        ggml_tensor * attn_out = ggml_add(C, mm_act(C, w.Wproj, as_type(C, att, at), at), w.bproj);
        ggml_tensor * x1 = ggml_add(C, x, ggml_mul(C, attn_out, w.ls1));
        ggml_tensor * x_n2 = ggml_add(C, ggml_mul(C, ggml_norm(C, x1, m.vit_ln_eps), w.n2w), w.n2b);
        ggml_tensor * ff = ggml_add(C, mm_act(C, w.Wfc1, x_n2, at), w.bfc1);
        ff = ggml_gelu_erf(C, ff);
        ff = ggml_add(C, mm_act(C, w.Wfc2, ff, at), w.bfc2);
        return ggml_add(C, x1, ggml_mul(C, ff, w.ls2));
    }
    // one cast of the packed QKV rather than three of its slices
    qkv = as_type(C, qkv, GGML_TYPE_F32);
    ggml_tensor * q = ggml_cont(C, ggml_view_2d(C, qkv, H, N, qkv->nb[1], 0*H * ggml_element_size(qkv)));
    ggml_tensor * k = ggml_cont(C, ggml_view_2d(C, qkv, H, N, qkv->nb[1], 1*H * ggml_element_size(qkv)));
    ggml_tensor * v = ggml_cont(C, ggml_view_2d(C, qkv, H, N, qkv->nb[1], 2*H * ggml_element_size(qkv)));
    ggml_tensor * Q = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, q, hd, n_heads, N), 0, 2, 1, 3));
    ggml_tensor * K = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, k, hd, n_heads, N), 0, 2, 1, 3));
    if (vla::flash_attn_enabled()) {
        ggml_tensor * V = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, v, hd, n_heads, N), 0, 2, 1, 3));
        att = evo1_flash_attn(C, Q, K, V, scale, H, N);
    } else {
        ggml_tensor * V = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, v, hd, n_heads, N), 1, 2, 0, 3));
        ggml_tensor * kq = ggml_mul_mat(C, K, Q); ggml_prec_set_acc(kq, GGML_PREC_F32);
        ggml_tensor * aw = ggml_soft_max_ext(C, kq, nullptr, scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(C, V, aw);
        att = ggml_reshape_2d(C, ggml_cont(C, ggml_permute(C, kqv, 0, 2, 1, 3)), H, N);
    }
    ggml_tensor * attn_out = ggml_add(C, mm_act(C, w.Wproj, as_type(C, att, at), at), w.bproj);
    ggml_tensor * x1 = ggml_add(C, x, ggml_mul(C, attn_out, w.ls1));
    ggml_tensor * x_n2 = ggml_add(C, ggml_mul(C, ggml_norm(C, x1, m.vit_ln_eps), w.n2w), w.n2b);
    ggml_tensor * ff = ggml_add(C, mm_act(C, w.Wfc1, x_n2, at), w.bfc1);
    ff = ggml_gelu_erf(C, ff);
    ff = ggml_add(C, mm_act(C, w.Wfc2, ff, at), w.bfc2);
    return ggml_add(C, x1, ggml_mul(C, ff, w.ls2));
}

ggml_tensor * build_internvit_view(ggml_context * C, const Evo1ModelArch & m, ggml_tensor * pixels) {
    const int64_t H = m.vit_hidden, grid = m.image_size/m.patch_size, n_patches = grid * grid, n_tok = n_patches+1;
    const int64_t shuf_c = H*4, sgrid = grid/2;

    ggml_tensor * conv = ggml_conv_2d(C, m.vit_patch_w, pixels, (int) m.patch_size, (int) m.patch_size, 0, 0, 1, 1);
    ggml_tensor * patches = ggml_add(C, ggml_cont(C, ggml_transpose(C, ggml_reshape_2d(C, conv, n_patches, H))), m.vit_patch_b);
    ggml_tensor * cls2d = ggml_reshape_2d(C, m.vit_cls, H, 1);
    // patch embed (conv_2d) and the positional add stay F32; the tower runs in
    // the activation dtype from here
    ggml_tensor * x = as_type(C, ggml_add(C, ggml_concat(C, cls2d, patches, 1), m.vit_pos), m.act_type);

    for (int64_t i=0; i<m.vit_layers; ++i)
        x = build_internvit_layer(C, m, m.vit[i], x, n_tok);

    ggml_tensor * pnc = ggml_cont(C, ggml_view_2d(C, x, H, n_patches, x->nb[1], x->nb[1]));
    ggml_tensor * s1 = ggml_reshape_3d(C, pnc, 2*H, sgrid, grid);
    ggml_tensor * s2 = ggml_cont(C, ggml_permute(C, s1, 0, 2, 1, 3));
    ggml_tensor * s3 = ggml_reshape_3d(C, s2, shuf_c, sgrid, sgrid);
    ggml_tensor * s4 = ggml_cont(C, ggml_permute(C, s3, 0, 2, 1, 3));
    ggml_tensor * shuf = ggml_reshape_2d(C, s4, shuf_c, sgrid * sgrid);
    ggml_tensor * x_ln = ggml_add(C, ggml_mul(C, ggml_norm(C, shuf, m.proj_ln_eps), m.mm_ln_w), m.mm_ln_b);
    ggml_tensor * hh = ggml_add(C, mm_act(C, m.mm_W1, x_ln, m.act_type), m.mm_b1);
    hh = ggml_gelu_erf(C, hh);
    // the view embeddings are read back to the host as F32
    return as_type(C, ggml_add(C, mm_act(C, m.mm_W2, hh, m.act_type), m.mm_b2), GGML_TYPE_F32);
}

// Evo1ModelArch::fused: every view through InternViT in one pass (nv * 1025
// rows per GEMM, a batch of nv to the attention), then the pixel shuffle and
// the projector over all views' tokens. Returns F32 [lm_hidden, 256 * nv].
ggml_tensor * build_internvit_views_fused(ggml_context * C, const Evo1ModelArch & m, ggml_tensor * pixels) {
    const int64_t H = m.vit_hidden, grid = m.image_size/m.patch_size, n_patches = grid * grid, n_tok = n_patches+1;
    const int64_t shuf_c = H*4, sgrid = grid/2, nv = pixels->ne[3];
    ggml_tensor * x = nullptr;
    for (int64_t v=0; v<nv; ++v) {
        ggml_tensor * px = ggml_view_3d(C, pixels, m.image_size, m.image_size, 3, pixels->nb[1], pixels->nb[2],
                                        (size_t) v * pixels->nb[3]);
        ggml_tensor * conv = ggml_conv_2d(C, m.vit_patch_w, px, (int) m.patch_size, (int) m.patch_size, 0, 0, 1, 1);
        ggml_tensor * patches = ggml_add(C, ggml_cont(C, ggml_transpose(C, ggml_reshape_2d(C, conv, n_patches, H))),
                                         m.vit_patch_b);
        ggml_tensor * e = ggml_add(C, ggml_concat(C, ggml_reshape_2d(C, m.vit_cls, H, 1), patches, 1), m.vit_pos);
        x = x ? ggml_concat(C, x, e, 1) : e;
    }
    x = m.vit_enc.build(C, as_type(C, x, GGML_TYPE_BF16), n_tok, nv);
    ggml_tensor * shuf = nullptr;
    for (int64_t v=0; v<nv; ++v) {
        // the patch rows of view v (its CLS row dropped), shuffled 2x2 into channels
        ggml_tensor * pv = ggml_view_2d(C, x, H, n_patches, x->nb[1], (size_t) (v * n_tok + 1) * x->nb[1]);
        ggml_tensor * s1 = ggml_reshape_3d(C, ggml_cont(C, ggml_cast(C, pv, GGML_TYPE_F32)), 2*H, sgrid, grid);
        ggml_tensor * s3 = ggml_reshape_3d(C, ggml_cont(C, ggml_permute(C, s1, 0, 2, 1, 3)), shuf_c, sgrid, sgrid);
        ggml_tensor * s  = ggml_reshape_2d(C, ggml_cont(C, ggml_permute(C, s3, 0, 2, 1, 3)), shuf_c, sgrid * sgrid);
        shuf = shuf ? ggml_concat(C, shuf, s, 1) : s;
    }
    ggml_tensor * hh = fused_linear(C, m.mm_W1, fused_lnorm(C, shuf, m.mm_ln_w, m.mm_ln_b, GGML_TYPE_BF16, m.proj_ln_spec),
                                    m.mm_b1, nullptr, GGML_TYPE_BF16, FUSED_GELU_ERF);
    return fused_linear(C, m.mm_W2, hh, m.mm_b2, nullptr, GGML_TYPE_F32, 0);
}

ggml_tensor * inproj_split_w(ggml_context * C, ggml_tensor * Win, int64_t E, int64_t k) {
    return ggml_view_2d(C, Win, Win->ne[0], E, Win->nb[1], (size_t) k * E * Win->nb[1]);
}
ggml_tensor * inproj_split_b(ggml_context * C, ggml_tensor * bin, int64_t E, int64_t k) {
    return ggml_view_1d(C, bin, E, (size_t) k * E * bin->nb[0]);
}

bool load_config(const gguf_reader & g, const Options & opts, Evo1ModelArch & m, Config & cfg) {
    auto u = [&](const char * k, int64_t & dst) { if (g.has((std::string("evo1.")+k).c_str())) dst = g.u32((std::string("evo1.")+k).c_str()); };
    u("lm_hidden", m.lm_hidden); u("lm_layers_used", m.lm_layers); u("lm_q_heads", m.n_q); u("lm_kv_heads", m.n_kv);
    u("lm_head_dim", m.lm_head_dim); u("lm_inter", m.lm_inter); u("embed_dim", m.embed_dim); u("dit_layers", m.dit_layers);
    u("dit_heads", m.dit_heads); u("horizon", m.horizon); u("per_action_dim", m.per_a);
    u("action_dim", m.action_dim); u("num_inference_timesteps", m.num_steps); u("num_image_token", m.num_image_token);
    u("n_images", m.n_images); u("max_text_length", m.max_text_length);
    u("img_context_token_id", m.img_ctx_id); u("img_start_token_id", m.img_start_id); u("img_end_token_id", m.img_end_id);
    u("pad_token_id", m.pad_token_id);
    u("real_state_dim", m.real_state_dim); u("real_action_dim", m.real_action_dim);
    u("vit_hidden", m.vit_hidden); u("vit_layers", m.vit_layers); u("vit_heads", m.vit_heads);
    u("image_size", m.image_size); u("patch_size", m.patch_size);
    if (g.has("evo1.lm_rms_eps"))
        m.lm_rms_eps     = g.f32("evo1.lm_rms_eps");
    if (g.has("evo1.proj_ln_eps"))
        m.proj_ln_eps    = g.f32("evo1.proj_ln_eps");
    if (g.has("evo1.norm_eps"))
        m.norm_eps_denom = g.f32("evo1.norm_eps");
    if (g.has("evo1.vit_ln_eps"))
        m.vit_ln_eps     = g.f32("evo1.vit_ln_eps");
    if (g.has("evo1.lm_rope_theta"))
        m.lm_rope_base = (float) g.f64("evo1.lm_rope_theta");
    if (m.embed_dim != m.lm_hidden) {
        std::fprintf(stderr, "vla(evo1): embed_dim (%lld) != lm_hidden (%lld) - not handled\n",
                     (long long) m.embed_dim, (long long) m.lm_hidden); return false;
    }
    // predict() reads action_dim noise floats; the server sizes noise as
    // horizon*per_action_dim, so they must agree or a client noise buffer underruns.
    if (m.action_dim != m.horizon*m.per_a) {
        std::fprintf(stderr, "vla(evo1): action_dim (%lld) != horizon (%lld) * per_action_dim (%lld)\n",
                     (long long) m.action_dim, (long long) m.horizon, (long long) m.per_a); return false;
    }

    if (!resolve_num_steps("evo1", opts, m.num_steps))
        return false;

    cfg = Config{};
    cfg.n_suffix       = m.horizon;
    cfg.n_full         = m.horizon;
    cfg.hidden         = m.lm_hidden;
    cfg.expert_h       = m.embed_dim;
    cfg.intermediate   = m.lm_inter;
    cfg.n_q_heads      = m.n_q;
    cfg.n_kv_heads     = m.n_kv;
    cfg.head_dim       = m.lm_head_dim;
    cfg.n_layers       = m.lm_layers;
    cfg.max_state_dim  = m.per_a;
    cfg.max_action_dim = m.per_a;
    cfg.real_state_dim = m.real_state_dim;
    cfg.real_action_dim= m.real_action_dim;
    cfg.norm_eps       = m.norm_eps_denom;
    cfg.num_steps      = (int) m.num_steps;
    cfg.rms_eps        = m.lm_rms_eps;
    cfg.rope_n_dims    = (int) m.lm_head_dim;
    cfg.rope_mode      = GGML_ROPE_TYPE_NEOX;
    cfg.rope_freq_base = m.lm_rope_base;
    cfg.n_img          = m.num_image_token;
    cfg.n_lang         = m.max_text_length;
    cfg.n_state        = 1;
    return true;
}

}

Evo1ModelArch::~Evo1ModelArch() {
    if (weight_buf)
        ggml_backend_buffer_free(weight_buf);
    if (ctx_weights)
        ggml_free(ctx_weights);
    if (backend)
        ggml_backend_free(backend);
}

std::unique_ptr<ModelArchBase> evo1_create(const std::string& mmproj_path,
                                           const std::string& ckpt_path,
                                           const std::string&,
                                           const Options& opts) {
    if (!mmproj_path.empty())
        std::printf("vla(evo1): note - mmproj '%s' is ignored (the vision tower is bundled in the combined GGUF)\n",
                    mmproj_path.c_str());

    auto m = std::make_unique<Evo1ModelArch>();
    m->matmul_type = opts.weight_dtype.value_or(vla::default_weight_dtype(GGML_TYPE_BF16));

    if (!m->io.open(ckpt_path))
        return nullptr;
    gguf_reader & g = m->io;
    if (!g.has("evo1.architecture")) {
        std::fprintf(stderr, "vla(evo1): %s is not an evo1 GGUF (no evo1.architecture KV)\n", ckpt_path.c_str()); return nullptr;
    }
    if (!load_config(g, opts, *m, m->cfg))
        return nullptr;
    std::printf("vla(evo1): lm=%lldd×%lldL (%lldq/%lldkv×%lld) inter=%lld  embed=%lld dit=%lldL×%lldh  "
                "horizon=%lld per_a=%lld N_steps=%lld  resident matmul=%s\n",
                (long long) m->lm_hidden, (long long) m->lm_layers, (long long) m->n_q, (long long) m->n_kv,
                (long long) m->lm_head_dim, (long long) m->lm_inter, (long long) m->embed_dim,
                (long long) m->dit_layers, (long long) m->dit_heads, (long long) m->horizon, (long long) m->per_a,
                (long long) m->num_steps, m->matmul_type == GGML_TYPE_F32 ? "F32" : "BF16");

    {
        const Backend b = backend_init("vla(evo1)", m->n_threads);
        if (!b.handle) {
            return nullptr;
        }
        m->backend = b.handle;

        // On SYCL, flash attention runs on oneDNN's fused SDPA and is both faster
        // and LIBERO-validated (docs/backend/sycl.md), so it is the default there
        // unless --flash-attn was given either way.
        if (b.is_sycl && !opts.flash_attn.has_value() && vla::fa_takes_views()) {
            vla::set_flash_attn(true);
            std::printf("vla(evo1): flash attention = on (SYCL default; --flash-attn 0 to disable)\n");
        }

        // BF16 activations need BF16-resident weights and a GPU BF16 GEMM path.
        // Both are in tree: src/cuda/vla_cuda_bf16.cu and src/sycl/vla_sycl_bf16.cpp.
        // Only one of the two register calls is ever more than an empty inline.
        if (opts.act_dtype.value_or(GGML_TYPE_F32) == GGML_TYPE_BF16) {
            if ((b.is_cuda || b.is_sycl) && m->matmul_type == GGML_TYPE_BF16) {
                m->act_type = GGML_TYPE_BF16;
                cuda_register_bf16_ops();   // installs the in-tree BF16 CUDA kernels
                sycl_register_bf16_ops();   // ... or the SYCL ones
                std::printf("vla(evo1): activations = BF16\n");
            } else {
                std::fprintf(stderr, "vla(evo1): --act-dtype bf16 ignored - needs CUDA or SYCL and BF16 weights\n");
            }
        }
        if (m->act_type == GGML_TYPE_F32)
            m->fused_ops = enable_fused_ops("evo1", b.is_cuda);
        // VLA_FUSED_OPS=vit, lm or dit limits the fused ops to that part; any
        // other value leaves them all on.
        const char * fo = std::getenv("VLA_FUSED_OPS");
        auto is = [&](const char * part) { return fo && std::strcmp(fo, part) == 0; };
        const bool all = !is("vit") && !is("lm") && !is("dit");
        m->fused_vit = m->fused_ops && (all || is("vit"));
        m->fused_lm  = m->fused_ops && (all || is("lm"));
        m->fused_dit = m->fused_ops && (all || is("dit"));

        // The fused graph: SYCL, BF16 activations, view-taking flash attention.
        // VLA_EVO1_NO_FUSE=1 keeps the per-op graph.
        if (b.is_sycl && m->act_type == GGML_TYPE_BF16 && vla::flash_attn_enabled() && vla::fa_takes_views() &&
            !env_flag("VLA_EVO1_NO_FUSE")) {
            m->fused = true;
            m->lm_rms_spec.eps  = m->lm_rms_eps;
            m->proj_ln_spec.eps = m->proj_ln_eps;
            sycl_register_fused_ops();
            std::printf("vla(evo1): fused InternViT, LM and DiT layers (VLA_EVO1_NO_FUSE=1 to disable)\n");
        }
    }

    ggml_init_params wp = {  (size_t) 32*1024*1024,
                             nullptr,  true };
    m->ctx_weights = ggml_init(wp);
    if (!m->ctx_weights) {
        std::fprintf(stderr, "vla(evo1): ggml_init(ctx_weights) failed\n");
        return nullptr;
    }
    // The vision tower is optional here, so misses are reported by the ok chain
    // below rather than by the loader.
    WeightLoader L("evo1", g, m->ctx_weights, m->matmul_type);
    auto mk_mm  = [&](const char * name) { return L.opt_gemm("%s", name); };
    auto mk_f32 = [&](const char * name) { return L.opt_f32 ("%s", name); };

    bool ok = true;
    m->lm_output_norm = mk_f32("vlm.output_norm.weight"); ok &= (m->lm_output_norm != nullptr);
    m->lm.resize(m->lm_layers);
    for (int64_t i=0; i<m->lm_layers && ok; ++i) {
        char p[64]; auto N = [&](const char * suf) { std::snprintf(p, sizeof(p), "vlm.blk.%lld.%s", (long long) i, suf); return p; };
        auto & w = m->lm[i];
        if (m->fused) {
            w = Qwen2LayerW{};
            w.fw = fused_lm_declare(L, "vlm.blk." + std::to_string(i) + ".", true);
            ok &= (bool) w.fw;
            continue;
        }
        w.attn_norm = mk_f32(N("attn_norm.weight"));
        w.Wq = mk_mm(N("attn_q.weight")); w.bq = mk_f32(N("attn_q.bias"));
        w.Wk = mk_mm(N("attn_k.weight")); w.bk = mk_f32(N("attn_k.bias"));
        w.Wv = mk_mm(N("attn_v.weight")); w.bv = mk_f32(N("attn_v.bias"));
        w.Wo = mk_mm(N("attn_o.weight"));
        w.ffn_norm = mk_f32(N("ffn_norm.weight"));
        w.Wgate = mk_mm(N("ffn_gate.weight")); w.Wup = mk_mm(N("ffn_up.weight")); w.Wdown = mk_mm(N("ffn_down.weight"));
        ok &= w.attn_norm && w.Wq && w.bq && w.Wk && w.bk && w.Wv && w.bv && w.Wo && w.ffn_norm && w.Wgate && w.Wup && w.Wdown;
    }

    m->ae_W1 = mk_mm("aex.ae.W1.weight"); m->ae_b1 = mk_f32("aex.ae.W1.bias");
    m->ae_W2 = mk_mm("aex.ae.W2.weight"); m->ae_b2 = mk_f32("aex.ae.W2.bias");
    m->ae_W3 = mk_mm("aex.ae.W3.weight"); m->ae_b3 = mk_f32("aex.ae.W3.bias");
    m->ae_pos = mk_f32("aex.ae.pos_enc");
    m->dit.resize(m->dit_layers);
    for (int64_t i=0; i<m->dit_layers && ok; ++i) {
        char p[64]; auto N = [&](const char * suf) { std::snprintf(p, sizeof(p), "aex.blk.%lld.%s", (long long) i, suf); return p; };
        auto & w = m->dit[i];
        w.n1w = mk_f32(N("norm1.weight")); w.n1b = mk_f32(N("norm1.bias"));
        w.n2w = mk_f32(N("norm2.weight")); w.n2b = mk_f32(N("norm2.bias"));
        w.Win = mk_mm(N("attn_in.weight")); w.bin = mk_f32(N("attn_in.bias"));
        w.Wo  = mk_mm(N("attn_out.weight")); w.bo = mk_f32(N("attn_out.bias"));
        w.f1w = mk_mm(N("ff1.weight")); w.f1b = mk_f32(N("ff1.bias"));
        w.f2w = mk_mm(N("ff2.weight")); w.f2b = mk_f32(N("ff2.bias"));
        ok &= w.n1w && w.n1b && w.n2w && w.n2b && w.Win && w.bin && w.Wo && w.bo && w.f1w && w.f1b && w.f2w && w.f2b;
#ifdef GGML_USE_OPENCL
        if (ok && ggml_is_quantized(w.Win->type) &&
            std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(m->backend))), "OpenCL") == 0) {
            std::fprintf(stderr, "vla(evo1): %s is %s; OpenCL cannot split a quantized attn_in, requantize with attn_in kept float\n",
                         N("attn_in.weight"), ggml_type_name(w.Win->type));
            return nullptr;
        }
#endif
    }
    m->norm_out_w = mk_f32("aex.norm_out.weight"); m->norm_out_b = mk_f32("aex.norm_out.bias");
    m->seq_pool_w = mk_mm("aex.seq_pool.weight");  m->seq_pool_b = mk_f32("aex.seq_pool.bias");
    m->head_W1 = mk_mm("aex.head.fc1.weight"); m->head_b1 = mk_f32("aex.head.fc1.bias");
    m->head_W2 = mk_mm("aex.head.fc2.weight"); m->head_b2 = mk_f32("aex.head.fc2.bias");
    m->time_pos = mk_f32("aex.time_pos_enc");
    m->state_W1 = mk_mm("aex.state_enc.fc1.weight"); m->state_b1 = mk_f32("aex.state_enc.fc1.bias");
    m->state_W2 = mk_mm("aex.state_enc.fc2.weight"); m->state_b2 = mk_f32("aex.state_enc.fc2.bias");
    ok &= m->ae_W1 && m->ae_b1 && m->ae_W2 && m->ae_b2 && m->ae_W3 && m->ae_b3 && m->ae_pos &&
          m->norm_out_w && m->norm_out_b && m->seq_pool_w && m->seq_pool_b && m->head_W1 && m->head_b1 &&
          m->head_W2 && m->head_b2 && m->time_pos && m->state_W1 && m->state_b1 && m->state_W2 && m->state_b2;

    if (g.meta("vit.patch_embd.weight") && ok) {
        m->vit_patch_w = mk_f32("vit.patch_embd.weight");
        m->vit_patch_b = mk_f32("vit.patch_embd.bias");
        m->vit_cls     = mk_f32("vit.class_embd");
        m->vit_pos     = mk_f32("vit.pos_embd");
        m->vit.resize(m->vit_layers);
        for (int64_t i=0; i<m->vit_layers && ok; ++i) {
            char p[64]; auto N = [&](const char * suf) { std::snprintf(p, sizeof(p), "vit.blk.%lld.%s", (long long) i, suf); return p; };
            auto & w = m->vit[i];
            w.n1w = mk_f32(N("norm1.weight")); w.n1b = mk_f32(N("norm1.bias"));
            w.n2w = mk_f32(N("norm2.weight")); w.n2b = mk_f32(N("norm2.bias"));
            w.ls1 = mk_f32(N("ls1")); w.ls2 = mk_f32(N("ls2"));
            w.Wqkv = mk_mm(N("attn_qkv.weight")); w.bqkv = mk_f32(N("attn_qkv.bias"));
            w.Wproj = mk_mm(N("attn_proj.weight")); w.bproj = mk_f32(N("attn_proj.bias"));
            w.Wfc1 = mk_mm(N("fc1.weight")); w.bfc1 = mk_f32(N("fc1.bias"));
            w.Wfc2 = mk_mm(N("fc2.weight")); w.bfc2 = mk_f32(N("fc2.bias"));
            ok &= w.n1w && w.n1b && w.n2w && w.n2b && w.ls1 && w.ls2 && w.Wqkv && w.bqkv && w.Wproj && w.bproj && w.Wfc1 && w.bfc1 && w.Wfc2 && w.bfc2;
        }
        m->mm_ln_w = mk_f32("mm.ln.weight"); m->mm_ln_b = mk_f32("mm.ln.bias");
        m->mm_W1 = mk_mm("mm.fc1.weight"); m->mm_b1 = mk_f32("mm.fc1.bias");
        m->mm_W2 = mk_mm("mm.fc2.weight"); m->mm_b2 = mk_f32("mm.fc2.bias");
        ok &= m->vit_patch_w && m->vit_patch_b && m->vit_cls && m->vit_pos && m->mm_ln_w && m->mm_ln_b && m->mm_W1 && m->mm_b1 && m->mm_W2 && m->mm_b2;
        m->have_vision = ok;
    } else {
        std::printf("vla(evo1): note - no vit.*/mm.* weights in the GGUF; predict() will require Inputs::precomputed_img_emb\n");
    }
    if (!ok) {
        std::fprintf(stderr, "vla(evo1): weight tensor setup failed\n");
        return nullptr;
    }

    if (!L.upload(m->backend, &m->weight_buf))
        return nullptr;

    if (m->fused && m->have_vision) {
        EncStack & e = m->vit_enc;
        e.cfg = {m->vit_hidden, m->vit_heads, m->vit_hidden/m->vit_heads, m->vit_ln_eps, true};
        e.cfg.act = GGML_TYPE_BF16;
        e.cfg.fused = true;
        e.cfg.gelu_erf = true;
        e.ln_spec.eps = m->vit_ln_eps;
        e.blk.resize(m->vit_layers);
        for (int64_t i=0; i<m->vit_layers; ++i) {
            ViTLayerW & v = m->vit[i];
            // LayerScale into proj and fc2 (modules/encoder.h), so the residual
            // adds are their GEMMs' epilogues.
            if (!fold_layer_scale(v.Wproj, v.bproj, v.ls1) || !fold_layer_scale(v.Wfc2, v.bfc2, v.ls2)) {
                std::fprintf(stderr, "vla(evo1): fused InternViT needs BF16 proj/fc2 weights\n");
                return nullptr;
            }
            EncBlockW & w = e.blk[i];
            w = EncBlockW{};
            w.ln1w = v.n1w; w.ln1b = v.n1b; w.ln2w = v.n2w; w.ln2b = v.n2b;
            w.Wqkv = v.Wqkv; w.bqkv = v.bqkv; w.Wo = v.Wproj; w.bo = v.bproj;
            w.Wfc1 = v.Wfc1; w.bfc1 = v.bfc1; w.Wfc2 = v.Wfc2; w.bfc2 = v.bfc2;
        }
    }

    std::printf("vla(evo1): weights resident in %.2f GiB (%s)%s\n",
                ggml_backend_buffer_get_size(m->weight_buf)/(1024.0*1024.0*1024.0),
                dtype_name(m->matmul_type),
                m->have_vision ? " - incl. InternViT vision tower" : " - vision tower NOT loaded (precomputed_img_emb required)");

    m->state_min  = g.read_f32("state_min");
    m->state_max  = g.read_f32("state_max");
    m->action_min = g.read_f32("action_min");
    m->action_max = g.read_f32("action_max");
    if ((int64_t) m->state_min.size() != m->per_a || (int64_t) m->action_min.size() != m->per_a) {
        std::fprintf(stderr, "vla(evo1): norm-stats length mismatch\n"); return nullptr;
    }

    return m;
}

std::vector<float> Evo1ModelArch::predict(const Inputs& in) {
    const auto t0 = std::chrono::steady_clock::now();
    stats = Stats{};

    int64_t n_views = 0;
    const float * img_emb_ptr = nullptr;
    std::vector<float> img_emb_host;
    if (in.precomputed_img_emb) {
        if (in.n_img_views < 1) {
            std::fprintf(stderr, "vla(evo1): precomputed_img_emb set but n_img_views=%d; cannot infer view count\n", in.n_img_views);
            return {};
        }
        n_views = in.n_img_views;
        img_emb_ptr = in.precomputed_img_emb;
    } else if (in.images && in.n_images > 0) {
        if (!have_vision) {
            std::fprintf(stderr, "vla(evo1): GGUF has no vision-tower weights - pass Inputs::precomputed_img_emb instead\n");
            return {};
        }
        n_views = in.n_images;

        // All views go into ONE graph, one compute, instead of a graph_compute
        // (plus its host round-trip and implicit device sync) per view. The
        // reference does the same thing: InternVL3's _preprocess_images
        // concatenates every tile into a single pixel_values batch and calls
        // extract_feature once. Encoding views one at a time left the GPU
        // draining between each, and made the vision stage dominate latency.
        //
        // The branches are independent, so the arithmetic per view is unchanged
        // - only the submission pattern differs.
        ggml_context * VC = vision_scratch.reset((size_t) 32*1024*1024*(size_t) std::max<int64_t>(n_views, 1));
        if (!VC) { std::fprintf(stderr, "vla(evo1): ggml_init(vision ctx) failed\n"); return {}; }
        std::vector<ggml_tensor *> t_px((size_t) n_views), t_ie((size_t) n_views);
        if (fused) {
            // One [448, 448, 3, nv] input and one [lm_hidden, 256 * nv] output;
            // t_px / t_ie below are their per-view views.
            ggml_tensor * px = ggml_new_tensor_4d(VC, GGML_TYPE_F32, image_size, image_size, 3, n_views);
            ggml_set_input(px);
            ggml_tensor * ie = build_internvit_views_fused(VC, *this, px);
            ggml_set_output(ie);
            for (int64_t v=0; v<n_views; ++v) {
                t_px[v] = ggml_view_3d(VC, px, image_size, image_size, 3, px->nb[1], px->nb[2], (size_t) v * px->nb[3]);
                t_ie[v] = ggml_view_2d(VC, ie, lm_hidden, num_image_token, ie->nb[1],
                                       (size_t) (v * num_image_token) * ie->nb[1]);
            }
            t_ie.assign(1, ie);  // the graph's one output, read back whole below
            t_px.assign(1, px);
        } else
        for (int64_t v=0; v<n_views; ++v) {
            t_px[v] = ggml_new_tensor_3d(VC, GGML_TYPE_F32, image_size, image_size, 3);
            ggml_set_input(t_px[v]);
            t_ie[v] = build_internvit_view(VC, *this, t_px[v]);
            ggml_set_output(t_ie[v]);
        }
        ggml_cgraph * vg = ggml_new_graph_custom(VC,  (size_t) 8192*std::max<int64_t>(n_views, 1),  false);
        for (ggml_tensor * t : t_ie)
            ggml_build_forward_expand(vg, t);
        if (!vision_scratch.alloc(backend, vg)) {
            std::fprintf(stderr, "vla(evo1): vision ggml_gallocr_alloc_graph failed\n");
            return {};
        }
        img_emb_host.assign((size_t) n_views * num_image_token * lm_hidden, 0.0f);
        static const float MEAN[3] = {0.485f, 0.456f, 0.406f}, STD[3] = {0.229f, 0.224f, 0.225f};
        std::vector<float> chw;
        const auto tv0 = std::chrono::steady_clock::now();
        for (int64_t v=0; v<n_views; ++v) {
            if (!preprocess_image_chw("evo1", in.images[v], image_size, MEAN, STD, chw)) { return {}; }
            // fused: views are consecutive planes of the one input
            ggml_tensor * dst = fused ? t_px[0] : t_px[v];
            const size_t  off = fused ? (size_t) v * dst->nb[3] : 0;
            ggml_backend_tensor_set(dst, chw.data(), off, chw.size() * sizeof(float));
        }
        graph_unique_names(vg);
        if (ggml_backend_graph_compute(backend, vg) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "vla(evo1): vision graph compute failed (%lld views)\n", (long long) n_views);
            return {};
        }
        for (size_t v=0; v<t_ie.size(); ++v) {
            ggml_backend_tensor_get(t_ie[v], img_emb_host.data()+v * num_image_token * lm_hidden,
                                    0, ggml_nbytes(t_ie[v]));
        }
        stats.ms_vision = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now()-tv0).count();
        img_emb_ptr = img_emb_host.data();
    } else {
        std::fprintf(stderr, "vla(evo1): no images and no precomputed_img_emb in the request\n");
        return {};
    }
    const int64_t n_img_tokens = n_views * num_image_token;
    if (n_views != n_images)
        std::fprintf(stderr, "vla(evo1): note - %lld image views (model n_images=%lld); prompt adapts\n", (long long) n_views, (long long) n_images);

    bool pre_built = false;
    for (int j=0; j<in.n_lang; ++j)
        if (in.lang_tokens[j] == (int32_t) img_ctx_id) {
            pre_built = true;
            break;
        }
    std::vector<int32_t> input_ids;
    input_ids.reserve(max_text_length);
    if (pre_built) {
        for (int j=0; j<in.n_lang; ++j)
            input_ids.push_back(in.lang_tokens[j]);
    } else {
        constexpr int32_t tok_image=1906, tok_dash=12, tok_digit0=15, tok_colon=25, tok_space=220, tok_newline=198;
        for (int64_t v=0; v<n_views; ++v) {
            input_ids.insert(input_ids.end(), {tok_image, tok_dash});
            for (char c : std::to_string(v+1))
                input_ids.push_back(tok_digit0+(c-'0'));
            input_ids.insert(input_ids.end(), {tok_colon, tok_space, (int32_t) img_start_id});
            input_ids.insert(input_ids.end(), (size_t) num_image_token, (int32_t) img_ctx_id);
            input_ids.insert(input_ids.end(), {(int32_t) img_end_id, tok_newline});
        }
        for (int j=0; j<in.n_lang; ++j)
            input_ids.push_back(in.lang_tokens[j]);
    }
    const int64_t n_real = (int64_t) input_ids.size();
    if (n_real > max_text_length) {
        std::fprintf(stderr, "vla(evo1): prompt too long (%lld > %lld)\n", (long long) n_real, (long long) max_text_length);
        return {};
    }
    const int32_t pad_id = (int32_t) pad_token_id;
    input_ids.resize(max_text_length, pad_id);
    const int64_t SEQ = max_text_length;

    std::vector<float> inputs_embeds((size_t) SEQ * lm_hidden);
    {
        std::vector<int32_t> uniq(input_ids);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        std::vector<float> rows(uniq.size() * lm_hidden);
        if (!io.fetch_rows_f32("token_embd.weight", uniq, rows.data(), lm_hidden)) return {};
        for (int64_t p=0; p<SEQ; ++p) {
            const size_t r = std::lower_bound(uniq.begin(), uniq.end(), input_ids[p])-uniq.begin();
            std::memcpy(inputs_embeds.data()+p * lm_hidden, rows.data()+r * lm_hidden, lm_hidden * sizeof(float));
        }
    }
    {
        int64_t img_idx = 0;
        for (int64_t p=0; p<SEQ; ++p) {
            if (input_ids[p] == (int32_t) img_ctx_id) {
                if (img_idx >= n_img_tokens) { std::fprintf(stderr, "vla(evo1): more IMG_CTX tokens than ViT embeds\n"); return {}; }
                std::memcpy(inputs_embeds.data()+p * lm_hidden,
                            img_emb_ptr+img_idx * lm_hidden, lm_hidden * sizeof(float));
                ++img_idx;
            }
        }
        if (img_idx != n_img_tokens) {
            std::fprintf(stderr, "vla(evo1): spliced %lld of %lld ViT embeds - IMG_CTX slot count does not match the images\n", (long long) img_idx, (long long) n_img_tokens);
            return {};
        }
    }

    std::vector<int32_t> attn_ok(SEQ, 0);
    if (in.attention_mask && in.attention_mask_n > 0) {
        if (in.attention_mask_n != (int) SEQ) {
            std::fprintf(stderr, "vla(evo1): attention_mask_n=%d does not match max_text_length=%lld\n",
                         in.attention_mask_n, (long long) SEQ);
            return {};
        }
        for (int64_t p=0; p<SEQ; ++p)
            attn_ok[p] = in.attention_mask[p] ? 1 : 0;
    } else {
        for (int64_t p=0; p<n_real; ++p)
            attn_ok[p] = 1;
    }

    std::vector<float> state_norm(per_a, 0.0f);
    for (int64_t i=0; i<std::min(real_state_dim, per_a); ++i) {
        const float lo = state_min[i], hi = state_max[i];
        const float sv = in.state ? in.state[i] : 0.0f;
        float xn = 2.0f * (sv-lo)/(hi-lo+norm_eps_denom)-1.0f;
        if (xn < -1.0f)
            xn = -1.0f;
        if (xn >  1.0f)
            xn =  1.0f;
        state_norm[i] = xn;
    }

    std::vector<float> x_init((size_t) action_dim);
    if (in.noise) {
        std::memcpy(x_init.data(), in.noise, x_init.size()*sizeof(float));
    } else {
        // Evo1 is trained with uniform[-1,1] noise
        uint64_t s = 0xE701ACE5ULL ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        for (auto & v : x_init) {
            s = s*6364136223846793005ULL+1442695040888963407ULL;
            v = ((float) (uint32_t) (s >> 32)/2147483648.0f)-1.0f; // uniform[-1,1)
        }
    }

    // Evo1 integrates t from 0 (noise) to 1 and returns the min/max-unnormalised
    // chunk; invert that map for the previous chunk.
    RtcPlan rtc;
    if (!rtc_plan("evo1", in.rtc, horizon, per_a, real_action_dim, (int) num_steps, FlowDir::NOISE_AT_ZERO,
                  [&](int64_t c, float u) {
                      const double span = (double) action_max[c]-(double) action_min[c]+(double) norm_eps_denom;
                      return (float) (2.0*((double) u-(double) action_min[c])/span-1.0);
                  }, rtc))
        return {};
    rtc_graph = rtc_graph || rtc.active;

    // LM + DiT graph depends only on the padded length, step count and guidance.
    const MainKey mkey{ SEQ, num_steps, rtc_graph };
    const size_t main_nodes = 32768 + (size_t) num_steps*64*(dit_layers+1);
    const bool built = main_graph.ensure(backend, mkey, main_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(main_nodes, false),
                                         [&](ggml_context * C, MainIO & gio) -> ggml_cgraph * {
    const int64_t E = embed_dim, hd_dit = E/dit_heads;
    const float   scale_dit = 1.0f/std::sqrt((float) hd_dit);
    const int64_t Nctx = SEQ+1;
    // On Hexagon the DiT's cross-attention pads its head dim and its keys with
    // zeros to gemm_width(), the keys masked out, and takes F16 K/V: both
    // matmuls then run on the HMX instead of as F32 x F32 on the vector units.
    const int64_t HP = gemm_width(hd_dit), NK = gemm_width(Nctx);
    ggml_tensor * t_dmask = nullptr;
    if (NK > Nctx) {
        t_dmask = ggml_new_tensor_2d(C, GGML_TYPE_F32, NK, horizon); ggml_set_input(t_dmask); ggml_set_output(t_dmask);
    }

    ggml_tensor * t_embeds   = ggml_new_tensor_2d(C, GGML_TYPE_F32, lm_hidden, SEQ);     ggml_set_input(t_embeds);
    ggml_tensor * t_pos      = ggml_new_tensor_1d(C, GGML_TYPE_I32, SEQ);                ggml_set_input(t_pos);
    ggml_tensor * t_lmmask   = ggml_new_tensor_2d(C, GGML_TYPE_F32, SEQ, SEQ);           ggml_set_input(t_lmmask);

    ggml_tensor * t_qmask    = ggml_new_tensor_2d(C, GGML_TYPE_F32, 1, SEQ);              ggml_set_input(t_qmask);
    ggml_tensor * t_state    = ggml_new_tensor_1d(C, GGML_TYPE_F32, per_a);              ggml_set_input(t_state);
    ggml_tensor * t_x        = ggml_new_tensor_1d(C, GGML_TYPE_F32, action_dim);         ggml_set_input(t_x);
    ggml_tensor * t_amask    = ggml_new_tensor_1d(C, GGML_TYPE_F32, per_a);              ggml_set_input(t_amask);
    ggml_set_output(t_pos); ggml_set_output(t_lmmask); ggml_set_output(t_qmask); ggml_set_output(t_amask);

    const ggml_type at = act_type;

    ggml_tensor * h;
    if (fused) {
        // One F16 K/V buffer pair, rewritten by each layer: a layer's RoPE
        // node runs after the previous layer's attention (it reads its output).
        const FusedLmDims d{lm_head_dim, n_q, n_kv, lm_rope_base};
        ggml_tensor * kbuf, * vbuf;
        fused_lm_kv(C, d, SEQ, &kbuf, &vbuf);
        ggml_tensor * mask_f16 = ggml_cast(C, t_lmmask, GGML_TYPE_F16);
        h = t_embeds;
        for (int64_t i=0; i<lm_layers; ++i)
            h = fused_lm_layer(C, lm[i].fw, d, lm_rms_spec, h, t_pos, mask_f16, SEQ, t_qmask, kbuf, vbuf);
    } else {
        h = as_type(C, t_embeds, at);
        for (int64_t i=0; i<lm_layers; ++i)
            h = build_qwen2_layer(C, *this, lm[i], h, t_pos, t_lmmask, SEQ, t_qmask);
    }
    // (fused: the residual stream is F32; the DiT side takes the activation dtype)
    ggml_tensor * context = as_type(C, ggml_mul(C, ggml_rms_norm(C, h, lm_rms_eps), lm_output_norm), at);

    ggml_tensor * se = ggml_relu(C, ggml_add(C, mm_act(C, state_W1, as_type(C, t_state, at), at), state_b1));
    ggml_tensor * state_tok = ggml_add(C, mm_act(C, state_W2, se, at), state_b2);
    ggml_tensor * context_tokens = ggml_concat(C, context, ggml_reshape_2d(C, state_tok, E, 1), 1);

    struct DC { ggml_tensor *Wq, *bq, *K, *V; };
    std::vector<DC> dc(dit_layers);
    const bool dit_fa = vla::flash_attn_enabled() && vla::fa_takes_views();
    for (int64_t i=0; i<dit_layers; ++i) {
        const auto & w = dit[i];
        dc[i].Wq = inproj_split_w(C, w.Win, E, 0);
        ggml_tensor * Wk = inproj_split_w(C, w.Win, E, 1);
        ggml_tensor * Wv = inproj_split_w(C, w.Win, E, 2);
        dc[i].bq = inproj_split_b(C, w.bin, E, 0);
        ggml_tensor * bk = inproj_split_b(C, w.bin, E, 1);
        ggml_tensor * bv = inproj_split_b(C, w.bin, E, 2);
        // cross-attention K/V feed the F32 attention core
        ggml_tensor * kp = as_type(C, ggml_add(C, mm_act(C, Wk, context_tokens, at), bk), GGML_TYPE_F32);
        ggml_tensor * vp = as_type(C, ggml_add(C, mm_act(C, Wv, context_tokens, at), bv), GGML_TYPE_F32);
        if (dit_fa) {
            // FA layout: K and V both [hd, Nctx, heads]; one contiguous copy each,
            // made once and re-read by all num_steps denoise passes.
            dc[i].K = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, kp, hd_dit, dit_heads, Nctx), 0, 2, 1, 3));
            dc[i].V = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, vp, hd_dit, dit_heads, Nctx), 0, 2, 1, 3));
            if (fused) {
                // In the BF16 the queries come in: the attention then reads all
                // three in place rather than converting the 1025-row K/V on
                // every one of the 32 x dit_layers calls.
                dc[i].K = ggml_cast(C, dc[i].K, GGML_TYPE_BF16);
                dc[i].V = ggml_cast(C, dc[i].V, GGML_TYPE_BF16);
            }
        } else {
            dc[i].K = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, kp, hd_dit, dit_heads, Nctx), 0, 2, 1, 3));
            dc[i].V = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, vp, hd_dit, dit_heads, Nctx), 1, 2, 0, 3));
            if (HP > hd_dit || NK > Nctx) {
                dc[i].K = ggml_pad(C, dc[i].K, (int) (HP-hd_dit), (int) (NK-Nctx), 0, 0);
                dc[i].V = ggml_pad(C, dc[i].V, (int) (NK-Nctx), (int) (HP-hd_dit), 0, 0);
            }
            dc[i].K = fa_kv(C, dc[i].K);
            dc[i].V = fa_kv(C, dc[i].V);
        }
    }

    // fused: each layer's norm2 bias with the step's time embedding added, the
    // add the per-op graph runs after norm2: [E, dit_layers], one add per step.
    ggml_tensor * n2b_all = nullptr;
    if (fused)
        for (int64_t i=0; i<dit_layers; ++i)
            n2b_all = n2b_all ? ggml_concat(C, n2b_all, ggml_reshape_2d(C, dit[i].n2b, E, 1), 1)
                              : ggml_reshape_2d(C, dit[i].n2b, E, 1);

    auto denoise = [&](ggml_tensor * x_seq_masked, int64_t time_index) -> ggml_tensor * {
        ggml_tensor * time_emb = ggml_cont(C, ggml_view_1d(C, time_pos, E, (size_t) time_index * E * sizeof(float)));
        ggml_tensor * ae = ggml_relu(C, ggml_add(C, mm_act(C, ae_W1, x_seq_masked, at), ae_b1));
        ae = ggml_add(C, ae, ae_pos);
        ae = ggml_relu(C, ggml_add(C, mm_act(C, ae_W2, ae, at), ae_b2));
        ggml_tensor * x = ggml_add(C, mm_act(C, ae_W3, ae, at), ae_b3);
        if (fused) {
            // 7 nodes per layer: LayerNorm into BF16, q (bias), attention, o
            // (bias, residual), LayerNorm with the step's bias, ff1 (bias, erf
            // GELU), ff2 (bias, residual). The residual stream stays F32.
            x = as_type(C, x, GGML_TYPE_F32);
            ggml_tensor * n2b_t = ggml_add(C, n2b_all, ggml_reshape_2d(C, time_emb, E, 1));
            for (int64_t i=0; i<dit_layers; ++i) {
                const auto & w = dit[i]; const auto & c = dc[i];
                ggml_tensor * q = fused_linear(C, c.Wq, fused_lnorm(C, x, w.n1w, w.n1b, GGML_TYPE_BF16, proj_ln_spec),
                                               c.bq, nullptr, GGML_TYPE_BF16, 0);
                ggml_tensor * fa = ggml_flash_attn_ext(
                    C, ggml_permute(C, ggml_reshape_3d(C, q, hd_dit, dit_heads, horizon), 0, 2, 1, 3),
                    c.K, c.V, nullptr, scale_dit, 0.0f, 0.0f);
                ggml_prec_set_acc(fa, GGML_PREC_F32);
                retype(fa, GGML_TYPE_BF16);
                ggml_tensor * x1 = fused_linear(C, w.Wo, ggml_reshape_2d(C, fa, E, horizon), w.bo, x, GGML_TYPE_F32, 0);
                ggml_tensor * n2b = ggml_view_1d(C, n2b_t, E, (size_t) i * n2b_t->nb[1]);
                ggml_tensor * ff = fused_linear(C, w.f1w, fused_lnorm(C, x1, w.n2w, n2b, GGML_TYPE_BF16, proj_ln_spec),
                                                w.f1b, nullptr, GGML_TYPE_BF16, FUSED_GELU_ERF);
                x = fused_linear(C, w.f2w, ff, w.f2b, x1, GGML_TYPE_F32, 0);
            }
            x = as_type(C, x, at);
        } else
        for (int64_t i=0; i<dit_layers; ++i) {
            const auto & w = dit[i]; const auto & c = dc[i];
            if (fused_dit) {
                // The same layer on the fused (bit-identical) kernels.
                ggml_tensor * x_q = fused_ln(C, x, w.n1w, w.n1b, proj_ln_eps, false, bf16_operand(c.Wq, horizon));
                ggml_tensor * Q   = fused_part(C, fused_qkv_heads(C, mm_exact(C, c.Wq, x_q), c.bq, nullptr, nullptr, 1, hd_dit,
                                                                  dit_heads, horizon, 1, 0, 0), 0, false);
                ggml_tensor * att = attention_rows_exact(C, Q, c.K, c.V, scale_dit, E, horizon, 1, bf16_operand(w.Wo, horizon));
                ggml_tensor * x1  = fused_bias_res(C, mm_exact(C, w.Wo, att), w.bo, x);
                ggml_tensor * x2  = ggml_add(C, fused_ln(C, x1, w.n2w, w.n2b, proj_ln_eps, false), time_emb);
                ggml_tensor * ff  = fused_bias_gelu_erf(C, mm_exact(C, w.f1w, x2), w.f1b, bf16_operand(w.f2w, horizon));
                x = fused_bias_res(C, mm_exact(C, w.f2w, ff), w.f2b, x1);
                continue;
            }
            ggml_tensor * x_q = ggml_add(C, ggml_mul(C, ggml_norm(C, x, proj_ln_eps), w.n1w), w.n1b);
            ggml_tensor * att_pre;
            if (dit_fa) {
                // The Evo-1 reference cross-attends over the full padded context
                // (no key mask), so the action queries see every LM position.
                ggml_tensor * qv = ggml_add(C, mm_act(C, c.Wq, x_q, at), c.bq);
                ggml_tensor * fa = ggml_flash_attn_ext(
                    C, ggml_permute(C, ggml_reshape_3d(C, qv, hd_dit, dit_heads, horizon), 0, 2, 1, 3),
                    c.K, c.V, nullptr, scale_dit, 0.0f, 0.0f);
                ggml_prec_set_acc(fa, GGML_PREC_F32);
                att_pre = ggml_reshape_2d(C, fa, E, horizon);
            } else {
                ggml_tensor * qp = as_type(C, ggml_add(C, mm_act(C, c.Wq, x_q, at), c.bq), GGML_TYPE_F32);
                ggml_tensor * Q = ggml_cont(C, ggml_permute(C, ggml_reshape_3d(C, qp, hd_dit, dit_heads, horizon), 0, 2, 1, 3));
                if (HP > hd_dit)
                    Q = ggml_pad(C, Q, (int) (HP-hd_dit), 0, 0, 0);
                ggml_tensor * kq = ggml_mul_mat(C, c.K, Q); ggml_prec_set_acc(kq, GGML_PREC_F32);
                // The Evo-1 reference cross-attends over the full padded context
                // (no key mask), so the action queries see every LM position;
                // t_dmask hides only the keys padded on Hexagon.
                ggml_tensor * aw = ggml_soft_max_ext(C, kq, t_dmask, scale_dit, 0.0f);
                ggml_tensor * kqv = ggml_mul_mat(C, c.V, aw);
                if (HP > hd_dit)
                    kqv = ggml_view_3d(C, kqv, hd_dit, horizon, dit_heads, kqv->nb[1], kqv->nb[2], 0);
                att_pre = ggml_reshape_2d(C, ggml_cont(C, ggml_permute(C, kqv, 0, 2, 1, 3)), E, horizon);
            }
            ggml_tensor * attn_out = ggml_add(C, mm_act(C, w.Wo, as_type(C, att_pre, at), at), w.bo);
            ggml_tensor * x1 = ggml_add(C, x, attn_out);
            ggml_tensor * x2 = ggml_add(C, ggml_mul(C, ggml_norm(C, x1, proj_ln_eps), w.n2w), w.n2b);
            x2 = ggml_add(C, x2, time_emb);
            ggml_tensor * ff = ggml_add(C, mm_act(C, w.f1w, x2, at), w.f1b);
            ff = ggml_gelu_erf(C, ff);
            ff = ggml_add(C, mm_act(C, w.f2w, ff, at), w.f2b);
            x = ggml_add(C, x1, ff);
        }
        ggml_tensor * x_no = ggml_add(C, ggml_mul(C, ggml_norm(C, x, proj_ln_eps), norm_out_w), norm_out_b);
        ggml_tensor * x_flat = ggml_reshape_1d(C, ggml_cont(C, x_no), horizon * E);
        ggml_tensor * x_pooled = ggml_add(C, mm_act(C, seq_pool_w, x_flat, at), seq_pool_b);
        ggml_tensor * mh = ggml_relu(C, ggml_add(C, mm_act(C, head_W1, x_pooled, at), head_b1));
        // the Euler integrator below accumulates in F32
        return as_type(C, ggml_add(C, mm_act(C, head_W2, mh, at), head_b2), GGML_TYPE_F32);
    };

    const float dt = 1.0f/(float) num_steps;
    ggml_tensor * x_action = t_x;
    if (rtc_graph)
        gio.rtc = rtc_inputs(C, per_a, horizon, (int) num_steps);
    for (int64_t step=0; step<num_steps; ++step) {
        const int64_t time_index = (int64_t) ((double) step/(double) num_steps*1000.0);
        ggml_tensor * x_seq = ggml_reshape_2d(C, x_action, per_a, horizon);
        ggml_tensor * x_seq_masked = as_type(C, ggml_mul(C, x_seq, t_amask), at);
        ggml_tensor * v_t = denoise(x_seq_masked, time_index);
        if (rtc_graph)   // the padded columns are masked out of the next step's input, so their guidance is inert
            v_t = ggml_reshape_1d(C, rtc_guide(C, gio.rtc, (int) step, x_seq, ggml_reshape_2d(C, v_t, per_a, horizon),
                                               (float) (1.0 - (double) step/(double) num_steps)), action_dim);
        x_action = ggml_add(C, x_action, ggml_scale(C, v_t, dt));
    }
    ggml_set_name(x_action, "x_final");
    ggml_set_output(x_action);

    gio.t_embeds=t_embeds; gio.t_pos=t_pos; gio.t_lmmask=t_lmmask; gio.t_qmask=t_qmask;
    gio.t_state=t_state; gio.t_x=t_x; gio.t_amask=t_amask; gio.x_action=x_action; gio.t_dmask=t_dmask;

    ggml_cgraph * gf = ggml_new_graph_custom(C, main_nodes, false);
    ggml_build_forward_expand(gf, x_action);
    return gf;
    });
    if (!built) { std::fprintf(stderr, "vla(evo1): main graph build failed\n"); return {}; }

    MainIO & gio = main_graph.io();
    ggml_cgraph * gf = main_graph.graph();
    ggml_tensor * t_embeds = gio.t_embeds, * t_pos = gio.t_pos, * t_lmmask = gio.t_lmmask;
    ggml_tensor * t_qmask = gio.t_qmask, * t_state = gio.t_state, * t_x = gio.t_x;
    ggml_tensor * t_amask = gio.t_amask, * x_action = gio.x_action;

    ggml_backend_tensor_set(t_embeds, inputs_embeds.data(), 0, ggml_nbytes(t_embeds));
    if (gio.lm_ok != attn_ok) {
        std::vector<int32_t> pp(SEQ);
        for (int64_t i=0; i<SEQ; ++i)
            pp[i] = (int32_t) i;
        ggml_backend_tensor_set(t_pos, pp.data(), 0, ggml_nbytes(t_pos));
        { std::vector<float> mk((size_t) SEQ * SEQ); const float NEG = -std::numeric_limits<float>::infinity();
          for (int64_t q=0; q<SEQ; ++q) for (int64_t kv = 0; kv < SEQ; ++kv) mk[q * SEQ+kv] = (kv == q || (kv <= q && attn_ok[kv])) ? 0.0f : NEG;
          ggml_backend_tensor_set(t_lmmask, mk.data(), 0, ggml_nbytes(t_lmmask)); }
        { std::vector<float> am(per_a, 0.0f); for (int64_t i=0; i<real_action_dim && i<per_a; ++i) am[i] = 1.0f;
          ggml_backend_tensor_set(t_amask, am.data(), 0, ggml_nbytes(t_amask)); }
        { std::vector<float> qm(SEQ, 0.0f); for (int64_t p=0; p<SEQ; ++p) qm[p] = attn_ok[p] ? 1.0f : 0.0f;
          ggml_backend_tensor_set(t_qmask, qm.data(), 0, ggml_nbytes(t_qmask)); }
        if (gio.t_dmask) {
            const int64_t NK = gio.t_dmask->ne[0], rows = gio.t_dmask->ne[1], Nctx = SEQ+1;
            std::vector<float> dm((size_t) (NK*rows), 0.0f);
            for (int64_t r=0; r<rows; ++r)
                for (int64_t k=Nctx; k<NK; ++k)
                    dm[(size_t) (r*NK+k)] = -std::numeric_limits<float>::infinity();
            ggml_backend_tensor_set(gio.t_dmask, dm.data(), 0, ggml_nbytes(gio.t_dmask));
        }
        gio.lm_ok = attn_ok;
    }
    ggml_backend_tensor_set(t_state, state_norm.data(), 0, ggml_nbytes(t_state));
    ggml_backend_tensor_set(t_x, x_init.data(), 0, ggml_nbytes(t_x));
    rtc_upload(gio.rtc, rtc);

    graph_unique_names(gf);
    const auto tc0 = std::chrono::steady_clock::now();
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    const auto tc1 = std::chrono::steady_clock::now();
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "vla(evo1): ggml_backend_graph_compute failed (%d)\n", (int) st);
        return {};
    }
    stats.ms_inference = std::chrono::duration<float, std::milli>(tc1-tc0).count();

    std::vector<float> x_final((size_t) action_dim);
    ggml_backend_tensor_get(x_action, x_final.data(), 0, x_final.size()*sizeof(float));

    std::vector<float> out((size_t) horizon * per_a);
    for (int64_t hstep=0; hstep<horizon; ++hstep)
        for (int64_t c=0; c<per_a; ++c) {
            const double a = (double) x_final[hstep * per_a+c];
            out[hstep * per_a+c] = (float) ((a+1.0)/2.0*((double) action_max[c]-(double) action_min[c]+(double) norm_eps_denom)+(double) action_min[c]);
        }
    stats.ms_total = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now()-t0).count();
    return out;
}

}
