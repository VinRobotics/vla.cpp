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
#include "options.h"
#include "act_dtype.h"
#include "backend.h"
#include "foldquant.h"
#include "gguf_reader.h"
#include "layers/embed.h"
#include "layers/ffn.h"
#include "layers/linear.h"
#include "layers/norm.h"
#include "model.h"
#include "modules/action_expert.h"
#include "modules/dit_head.h"
#include "modules/preprocess.h"
#include "modules/prompt.h"
#include "modules/qwen3_lm.h"
#include "modules/siglip_vit.h"
#include "cuda/vla_cuda_ops.h"
#include "scratch_ctx.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace vla {

struct Gr00tN1d6ModelArch : public ModelArchBase {
    Gr00tN1d6ModelArch() : ModelArchBase(Arch::GR00T_N1_6) {}
    ~Gr00tN1d6ModelArch() override;

    // Opened once at load: reopening per predict re-parses the whole GGUF header.
    gguf_reader           io{"gr00tn1d6"};
    ggml_backend_t        backend     = nullptr;
    int                   n_threads   = default_cpu_threads();
    ggml_context *        ctx_weights = nullptr;
    ggml_backend_buffer_t weight_buf  = nullptr;
    ggml_type             matmul_type = GGML_TYPE_F32;
    FlowTimes             times;
    std::vector<float>    c_mask;
    int64_t               c_mask_seq  = -1;

    struct MainKey {
        int64_t seq=-1, n_img=-1, seq_txt=-1, nsteps=-1; bool rtc=false;
        bool operator==(const MainKey & o) const {
            return seq==o.seq && n_img==o.n_img && seq_txt==o.seq_txt && nsteps==o.nsteps && rtc==o.rtc;
        }
    };
    struct MainIO {
        ggml_tensor *t_embeds=nullptr,*t_pos=nullptr,*t_lmmask=nullptr,*t_state=nullptr,*t_x0=nullptr;
        ggml_tensor *t_img_idx=nullptr,*t_txt_idx=nullptr,*actions=nullptr;
        RtcIO rtc;
    };
    graph_cache<MainKey, MainIO> main_graph;
    struct VisIO {
        ggml_tensor *t_patches=nullptr,*vit_embeds=nullptr;
    };
    graph_cache<int64_t, VisIO> vis_graph;

    SigLipTower  vit;
    Qwen3LM      lm;
    ActionExpert aex;
    DitHead      dit;
    ggml_tensor *mm_ln_w=nullptr, *mm_ln_b=nullptr;
    ggml_tensor *mm_fc1_w=nullptr, *mm_fc1_b=nullptr, *mm_fc2_w=nullptr, *mm_fc2_b=nullptr;
    ggml_tensor *vlln_w=nullptr, *vlln_b=nullptr;

    int64_t vit_layers=27, vit_inter=4304, image_size=224, patch_size=14;
    int64_t vit_num_patches=256, n_img_tokens=64, vit_pixel_shuffle=2, mlp_inner=4608;
    int64_t lm_inter=6144, vocab=151680, image_token_index=151669;
    int64_t bb_embed_dim=2048, in_embed_dim=1536, dit_interleave=1, attend_text_every_n=2;
    int64_t action_horizon=50, action_dim=128, max_state_dim=128;
    int64_t num_steps=4, num_buckets=1000, max_embodiments=32, max_seq_len=1024;
    float   vlln_eps=1e-5f, connector_ln_eps=1e-5f;

    std::vector<float> predict(const Inputs& in) override;
    bool supports_rtc() const override { return true; }
};

namespace {

bool load_config(const gguf_reader & g, const Options & opts, Gr00tN1d6ModelArch & m, Config & cfg) {
    auto U  = [&](const char * k, int64_t & dst) { if (g.has(k)) dst = (int64_t) g.u32(k); };
    auto F  = [&](const char * k, float & dst)   { if (g.has(k)) dst = g.f32(k); };
    auto fk = [&](const char * s) { thread_local char b[64]; std::snprintf(b, sizeof(b), "gr00t_n1_6.%s", s); return b; };

    U(fk("vit_hidden"       ), m.vit.enc.cfg.hidden);
    U(fk("vit_layers"       ), m.vit_layers);
    U(fk("vit_heads"        ), m.vit.enc.cfg.heads);
    U(fk("vit_inter"        ), m.vit_inter);
    U(fk("image_size"       ), m.image_size);
    U(fk("patch_size"       ), m.patch_size);
    U(fk("vit_num_patches"  ), m.vit_num_patches);
    U(fk("n_img_tokens"     ), m.n_img_tokens);
    U(fk("vit_pixel_shuffle"), m.vit_pixel_shuffle);
    U(fk("mlp_connector_inner"), m.mlp_inner);
    U(fk("lm_hidden"        ), m.lm.cfg.hidden);
    U(fk("lm_layers_used"   ), m.lm.cfg.layers);
    U(fk("lm_q_heads"       ), m.lm.cfg.n_q);
    U(fk("lm_kv_heads"      ), m.lm.cfg.n_kv);
    U(fk("lm_head_dim"      ), m.lm.cfg.head_dim);
    U(fk("lm_inter"         ), m.lm_inter);
    U(fk("vocab_size"       ), m.vocab);
    U(fk("image_token_index"), m.image_token_index);
    U(fk("backbone_embedding_dim"), m.bb_embed_dim);
    U(fk("input_embedding_dim"   ), m.in_embed_dim);
    U(fk("dit_hidden"       ), m.dit.cfg.hidden);
    U(fk("dit_heads"        ), m.dit.cfg.heads);
    U(fk("dit_head_dim"     ), m.dit.cfg.head_dim);
    U(fk("dit_layers"       ), m.dit.cfg.layers);
    U(fk("dit_interleave"   ), m.dit_interleave);
    U(fk("attend_text_every_n_blocks"), m.attend_text_every_n);
    U(fk("action_horizon"   ), m.action_horizon);
    U(fk("action_dim"       ), m.action_dim);
    U(fk("max_state_dim"    ), m.max_state_dim);
    U(fk("num_inference_timesteps"), m.num_steps);
    U(fk("num_timestep_buckets"   ), m.num_buckets);
    U(fk("max_num_embodiments"    ), m.max_embodiments);
    U(fk("max_seq_len"      ), m.max_seq_len);

    F(fk("vit_ln_eps"       ), m.vit.enc.cfg.ln_eps);
    F(fk("lm_rms_eps"       ), m.lm.cfg.rms_eps);
    F(fk("ln_eps"           ), m.dit.cfg.ln_eps);
    F(fk("norm_out_eps"     ), m.dit.cfg.norm_out_eps);
    F(fk("vlln_eps"         ), m.vlln_eps);
    F(fk("connector_ln_eps" ), m.connector_ln_eps);

    if (g.has(fk("lm_rope_theta")))
        m.lm.cfg.rope.freq_base = (float) g.f64(fk("lm_rope_theta"));

    if (m.vit.enc.cfg.heads <= 0 || m.attend_text_every_n <= 0) {
        std::fprintf(stderr, "vla(gr00tn1d6): vit_heads %lld and attend_text_every_n_blocks %lld must be positive\n",
                     (long long) m.vit.enc.cfg.heads, (long long) m.attend_text_every_n);
        return false;
    }
    m.vit.enc.cfg.head_dim = m.vit.enc.cfg.hidden/m.vit.enc.cfg.heads;
    m.lm.cfg.rope.n_dims   = (int) m.lm.cfg.head_dim;
    m.vit.enc.cfg.flash_attn = m.lm.cfg.flash_attn = flash_attn_enabled();

    m.aex.embodiment_id = 20;
    if (!resolve_embodiment("gr00tn1d6", g.str(fk("embodiment_id_mapping")), "gr1", m.max_embodiments, m.aex.embodiment_id))
        return false;

    // The pixel unshuffle yields (grid/shuffle)^2 tokens and is reshaped to
    // n_img_tokens, so the KV has to agree with the grid it is derived from.
    if (m.patch_size <= 0 || m.vit_pixel_shuffle <= 0 || m.image_size%m.patch_size != 0 ||
        (m.image_size/m.patch_size)%m.vit_pixel_shuffle != 0) {
        std::fprintf(stderr, "vla(gr00tn1d6): image %lld / patch %lld / shuffle %lld do not divide evenly\n",
                     (long long) m.image_size, (long long) m.patch_size, (long long) m.vit_pixel_shuffle);
        return false;
    }
    {
        const int64_t g2 = (m.image_size/m.patch_size)/m.vit_pixel_shuffle;
        if (m.n_img_tokens != g2*g2) {
            std::fprintf(stderr, "vla(gr00tn1d6): n_img_tokens %lld does not match the %lldx%lld shuffled grid\n",
                         (long long) m.n_img_tokens, (long long) g2, (long long) g2);
            return false;
        }
    }

    if (!resolve_num_steps("gr00tn1d6", opts, m.num_steps))
        return false;

    cfg = Config{};
    cfg.n_img           = m.n_img_tokens;
    cfg.n_lang          = m.max_seq_len;
    cfg.n_state         = 1;
    cfg.n_suffix        = m.action_horizon;
    cfg.max_state_dim   = m.max_state_dim;
    cfg.max_action_dim  = m.action_dim;
    cfg.real_state_dim  = m.max_state_dim;
    cfg.real_action_dim = m.action_dim;
    cfg.hidden          = m.lm.cfg.hidden;
    cfg.n_q_heads       = m.lm.cfg.n_q;
    cfg.n_kv_heads      = m.lm.cfg.n_kv;
    cfg.head_dim        = m.lm.cfg.head_dim;
    cfg.n_layers        = m.lm.cfg.layers;
    cfg.num_steps       = (int) m.num_steps;
    cfg.rms_eps         = m.lm.cfg.rms_eps;
    cfg.rope_n_dims     = (int) m.lm.cfg.head_dim;
    cfg.rope_mode       = GGML_ROPE_TYPE_NEOX;
    cfg.rope_freq_base  = m.lm.cfg.rope.freq_base;
    // Raw output: this arch expects the client to apply the dataset statistics
    // (see the --stats-json flag in eval/client).
    cfg.denormalized    = false;
    cfg.norm_eps        = 1e-8f;
    return true;
}

}

Gr00tN1d6ModelArch::~Gr00tN1d6ModelArch() {
    if (weight_buf)
        ggml_backend_buffer_free(weight_buf);
    if (ctx_weights)
        ggml_free(ctx_weights);
    if (backend)
        ggml_backend_free(backend);
}

std::unique_ptr<ModelArchBase> gr00t_n1_6_create(const std::string& mmproj_path,
                                                 const std::string& ckpt_path,
                                                 const std::string&,
                                                 const Options& opts) {
    if (!mmproj_path.empty())
        std::printf("vla(gr00tn1d6): note - mmproj '%s' is ignored (the vision tower is bundled in the combined GGUF)\n", mmproj_path.c_str());

    auto m = std::make_unique<Gr00tN1d6ModelArch>();
    m->matmul_type           = opts.weight_dtype.value_or(vla::default_weight_dtype(GGML_TYPE_BF16));
    m->lm.cfg.rope.freq_base = 1000000.0f;

    if (!m->io.open(ckpt_path))
        return nullptr;
    gguf_reader & g = m->io;
    if (!g.has("gr00t_n1_6.architecture")) {
        std::fprintf(stderr, "vla(gr00tn1d6): %s is not a gr00t_n1_6 GGUF\n", ckpt_path.c_str());
        return nullptr;
    }
    if (!load_config(g, opts, *m, m->cfg))
        return nullptr;

    std::printf("vla(gr00tn1d6): vit=%lldd×%lldL×%lldh (Linear patch embed)  pixel_shuffle÷%lld ⇒ n_img_tok=%lld  mlp1=LN(%lld)→Linear→GELU→Linear  "
                "lm=Qwen3 %lldd×%lldL (%lldq/%lldkv×%lld)  dit=AlternateVLDiT %lldL×%lldh×%lld(inner %lld) attend_text_every_n=%lld  in_emb=%lld  "
                "horizon=%lld action_dim=%lld max_state=%lld N_steps=%lld  embodiment=%lld  resident=%s\n",
                (long long) m->vit.enc.cfg.hidden, (long long) m->vit_layers, (long long) m->vit.enc.cfg.heads, (long long) m->vit_pixel_shuffle, (long long) m->n_img_tokens, (long long) m->mlp_inner,
                (long long) m->lm.cfg.hidden, (long long) m->lm.cfg.layers, (long long) m->lm.cfg.n_q, (long long) m->lm.cfg.n_kv, (long long) m->lm.cfg.head_dim,
                (long long) m->dit.cfg.layers, (long long) m->dit.cfg.heads, (long long) m->dit.cfg.head_dim, (long long) m->dit.cfg.hidden, (long long) m->attend_text_every_n, (long long) m->in_embed_dim,
                (long long) m->action_horizon, (long long) m->action_dim, (long long) m->max_state_dim, (long long) m->num_steps, (long long) m->aex.embodiment_id,
                m->matmul_type == GGML_TYPE_F32 ? "F32" : "BF16");

    FoldQuantSpec fq = foldquant_parse(g, "gr00t_n1_6");
    const Backend b = backend_init("vla(gr00tn1d6)", m->n_threads);
    if (!b.handle)
        return nullptr;
    m->backend = b.handle;
    if (!foldquant_check_backend("vla(gr00tn1d6)", b, fq, opts.weight_dtype.has_value()))
        return nullptr;
    if (enable_fused_ops("gr00tn1d6", b.is_cuda)) {
        m->lm.cfg.fused_ops  = true;
        m->dit.cfg.fused_ops = true;
        m->vit.enc.cfg.fused_ops = true;   // SigLIP blocks are EncStack blocks
    }
    if (dit_enable_fused(m->dit, b, m->matmul_type, fq.present, opts, "gr00tn1d6")) {
        // SigLIP as EncStack's fused blocks too (BF16 activations, views in
        // one pass); same conditions and switch as the DiT.
        m->vit.enc.cfg.fused = true;
        m->vit.enc.cfg.act   = GGML_TYPE_BF16;
    }

    ggml_init_params wp = { (size_t) 32*1024*1024, nullptr, true };
    m->ctx_weights = ggml_init(wp);
    if (!m->ctx_weights) {
        std::fprintf(stderr, "vla(gr00tn1d6): ggml_init(ctx_weights) failed\n");
        return nullptr;
    }

    WeightLoader L("gr00tn1d6", g, m->ctx_weights, m->matmul_type);

    // Where the matrix unit multiplies with F16 activations (Hexagon), the
    // rounding in SigLIP2's first blocks grows through the tower: a served
    // LIBERO observation lands 1.0e-2 from the CPU F32 reference on the
    // Dragonwing IQ-10. Unless --weight-dtype is given, the tower and its
    // projector keep F32 weights there and the first three blocks' matmuls run
    // on the CPU: 8.9e-4, 7% slower. Weights packed in the file stay packed
    // and on the NPU.
    const bool precise_vit = vla::hmx_f16_activations() && !opts.weight_dtype.has_value();
    {
        WeightLoader::GemmScope vit_type(L, precise_vit ? GGML_TYPE_F32 : L.gemm_type());
        m->vit.declare(L, "vit", m->vit_layers, /*patch_embd_is_gemm=*/true);

        m->mm_ln_w  = L.f32 ("mm.ln.weight");
        m->mm_ln_b  = L.f32 ("mm.ln.bias");
        m->mm_fc1_w = L.gemm("mm.fc1.weight");
        m->mm_fc1_b = L.f32 ("mm.fc1.bias");
        m->mm_fc2_w = L.gemm("mm.fc2.weight");
        m->mm_fc2_b = L.f32 ("mm.fc2.bias");
    }
    if (precise_vit)
        for (size_t i = 0; i < 3 && i < m->vit.enc.blk.size(); ++i) {
            const EncBlockW & w = m->vit.enc.blk[i];
            for (ggml_tensor * t : {w.Wq, w.Wk, w.Wv, w.Wqkv, w.Wo, w.Wfc1, w.Wfc2})
                if (t && t->type == GGML_TYPE_F32)
                    vla::keep_matmul_on_cpu(t);
        }

    m->lm.declare(L, "vlm", fq.present ? &fq.llm : nullptr);

    m->vlln_w = L.f32("aex.vlln.weight");
    m->vlln_b = L.f32("aex.vlln.bias");

    if (!m->aex.declare(L, g, m->backend, "aex"))
        return nullptr;
    m->dit.declare(L, "aex.dit", false, false, nullptr, fq.present ? &fq.action : nullptr);

    if (!L.upload(m->backend, &m->weight_buf))
        return nullptr;
    if (!m->times.build("gr00tn1d6", m->backend, m->dit, m->num_steps, m->num_buckets, m->in_embed_dim, m->action_horizon))
        return nullptr;

    std::printf("vla(gr00tn1d6): weights resident in %.2f GiB (%s) - incl. SigLIP2 vision tower; embodiment id %lld\n",
                ggml_backend_buffer_get_size(m->weight_buf)/(1024.0*1024.0*1024.0),
                m->matmul_type == GGML_TYPE_F32 ? "F32" : "BF16", (long long) m->aex.embodiment_id);
    return m;
}

std::vector<float> Gr00tN1d6ModelArch::predict(const Inputs& in) {
    const auto t0 = std::chrono::steady_clock::now();
    stats = Stats{};

    const int64_t H         = lm.cfg.hidden;
    const int64_t K         = n_img_tokens;
    const int64_t grid      = image_size/patch_size;
    const int64_t r         = vit_pixel_shuffle;
    const int64_t n_patches = grid*grid;
    const int64_t patch_dim = 3*patch_size*patch_size;
    const int64_t c4        = vit.enc.cfg.hidden*r*r;
    const int64_t AD        = action_dim;
    const int64_t AH        = action_horizon;

    int64_t n_views = 0;
    std::vector<float> img_emb_host;
    const float * img_emb_ptr = nullptr;

    if (in.precomputed_img_emb && in.n_img_views > 0) {
        n_views     = in.n_img_views;
        img_emb_ptr = in.precomputed_img_emb;
    } else if (in.images && in.n_images > 0) {
        n_views = in.n_images;
        img_emb_host.assign((size_t) n_views*K*H, 0.0f);

        const bool vbuilt = vis_graph.ensure(backend, n_views, (size_t) 64*1024*1024, [&](ggml_context * VC, VisIO & vio) -> ggml_cgraph * {
            ggml_tensor * t_patches = ggml_new_tensor_3d(VC, GGML_TYPE_F32, patch_dim, n_patches, n_views);
            ggml_set_input(t_patches);
            const int64_t hid = vit.enc.cfg.hidden, g2 = grid/r;
            ggml_tensor * emb = vit.embed_patches(VC, t_patches);
            // fused: [hid, n_patches * n_views] rows into the tower, BF16 activations
            ggml_tensor * post_ln = vit.enc.cfg.fused
                ? as_type(VC, vit.build(VC, as_type(VC, ggml_reshape_2d(VC, emb, hid, n_patches*n_views), GGML_TYPE_BF16),
                                        n_patches, n_views), GGML_TYPE_F32)
                : vit.build(VC, emb, n_patches, n_views);

            ggml_tensor * shuf = ggml_reshape_3d(VC, post_ln, hid, r, g2*r*g2*n_views);
            shuf = ggml_cont(VC, ggml_permute(VC, shuf, 1, 0, 2, 3));
            shuf = ggml_reshape_4d(VC, shuf, r, hid*g2, r, g2*n_views);
            shuf = ggml_cont(VC, ggml_permute(VC, shuf, 0, 2, 1, 3));
            shuf = ggml_reshape_3d(VC, shuf, c4, K, n_views);
            ggml_tensor * mln = layer_norm(VC, shuf, mm_ln_w, mm_ln_b, connector_ln_eps);
            ggml_tensor * vit_embeds = ffn_gelu_erf(VC, mm_fc1_w, mm_fc1_b, mm_fc2_w, mm_fc2_b, mln);
            ggml_set_output(vit_embeds);
            vio.t_patches = t_patches; vio.vit_embeds = vit_embeds;

            ggml_cgraph * vg = ggml_new_graph_custom(VC, 8192, false);
            ggml_build_forward_expand(vg, vit_embeds);
            return vg;
        });
        if (!vbuilt) { std::fprintf(stderr, "vla(gr00tn1d6): vision graph build failed\n"); return {}; }
        ggml_tensor * t_patches = vis_graph.io().t_patches, * vit_embeds = vis_graph.io().vit_embeds;
        ggml_cgraph * vg = vis_graph.graph();

        const auto tv0 = std::chrono::steady_clock::now();
        std::vector<float> patches;
        std::vector<float> patches_all((size_t) patch_dim*n_patches*n_views);

        bool vok = true;
        for (int64_t v=0; v<n_views && vok; ++v) {
            if (!preprocess_image_patches("gr00tn1d6", in.images[v], image_size, patch_size, patches)) {
                vok = false;
                break;
            }
            std::memcpy(patches_all.data()+(size_t) v*patch_dim*n_patches, patches.data(), patches.size()*sizeof(float));
        }
        if (vok) {
            ggml_backend_tensor_set(t_patches, patches_all.data(), 0, ggml_nbytes(t_patches));
            graph_unique_names(vg);
            if (ggml_backend_graph_compute(backend, vg) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "vla(gr00tn1d6): vision compute failed\n");
                vok = false;
            }
        }
        if (vok)
            ggml_backend_tensor_get(vit_embeds, img_emb_host.data(), 0, ggml_nbytes(vit_embeds));
        stats.ms_vision = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now()-tv0).count();
        if (!vok) return {};
        img_emb_ptr = img_emb_host.data();
    } else {
        std::fprintf(stderr, "vla(gr00tn1d6): no images and no precomputed_img_emb in the request\n");
        return {};
    }
    const int64_t n_img = n_views*K;

    Prompt prompt;
    if (!build_prompt("gr00tn1d6", in, n_img, (int32_t) image_token_index, max_seq_len, prompt)) return {};
    const int64_t SEQ     = prompt.len();
    const int64_t SEQ_TXT = prompt.n_text();

    std::vector<float> inputs_embeds;
    if (!fetch_embeds(io, prompt, img_emb_ptr, H, inputs_embeds)) return {};

    std::vector<float> x_init;
    init_noise(in, (size_t) AH*AD, x_init);

    // GR00T returns normalised actions and the caller un-normalises them, so the
    // previous chunk comes back in model space already.
    RtcPlan rtc;
    if (!rtc_plan("gr00tn1d6", in.rtc, AH, AD, cfg.real_action_dim, (int) num_steps, FlowDir::NOISE_AT_ZERO,
                  [](int64_t, float a) { return a; }, rtc))
        return {};
    rtc_graph = rtc_graph || rtc.active;

    const MainKey mkey{ SEQ, n_img, SEQ_TXT, num_steps, rtc_graph };
    const size_t main_nodes = 65536 + (size_t) num_steps*64*(dit.cfg.layers+1);
    const bool built = main_graph.ensure(backend, mkey, main_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(main_nodes, false),
                                         [&](ggml_context * C, MainIO & gio) -> ggml_cgraph * {
        ggml_tensor * t_embeds = ggml_new_tensor_2d(C, GGML_TYPE_F32, H, SEQ);           ggml_set_input(t_embeds);
        ggml_tensor * t_pos    = ggml_new_tensor_1d(C, GGML_TYPE_I32, SEQ);              ggml_set_input(t_pos);
        ggml_tensor * t_lmmask = ggml_new_tensor_2d(C, GGML_TYPE_F32, SEQ, SEQ);         ggml_set_input(t_lmmask);
        ggml_tensor * t_state  = ggml_new_tensor_2d(C, GGML_TYPE_F32, max_state_dim, 1); ggml_set_input(t_state);
        ggml_tensor * t_x0     = ggml_new_tensor_2d(C, GGML_TYPE_F32, AD, AH);           ggml_set_input(t_x0);

        ggml_tensor * t_img_idx = ggml_new_tensor_1d(C, GGML_TYPE_I32, n_img);
        ggml_set_input(t_img_idx);
        ggml_tensor * t_txt_idx = (SEQ_TXT > 0) ? ggml_new_tensor_1d(C, GGML_TYPE_I32, SEQ_TXT) : nullptr;
        if (t_txt_idx)
            ggml_set_input(t_txt_idx);

        ggml_tensor * eagle   = lm.build(C, t_embeds, t_pos, t_lmmask, SEQ);
        ggml_tensor * vl_embs = layer_norm(C, eagle, vlln_w, vlln_b, vlln_eps);
        ggml_tensor * vl_img  = ggml_get_rows(C, vl_embs, t_img_idx);
        ggml_tensor * vl_txt  = t_txt_idx ? ggml_get_rows(C, vl_embs, t_txt_idx) : vl_img;

        if (rtc_graph)
            gio.rtc = rtc_inputs(C, AD, AH, (int) num_steps);
        ggml_tensor * actions = aex.denoise(C, dit, times, dit_interleave != 0, 2*attend_text_every_n, t_state, nullptr,
                                            vl_txt, vl_img, t_x0, rtc_graph ? &gio.rtc : nullptr);
        ggml_set_name(actions, "action_pred");
        ggml_set_output(actions);

        gio.t_embeds=t_embeds; gio.t_pos=t_pos; gio.t_lmmask=t_lmmask; gio.t_state=t_state; gio.t_x0=t_x0;
        gio.t_img_idx=t_img_idx; gio.t_txt_idx=t_txt_idx; gio.actions=actions;

        ggml_cgraph * gf = ggml_new_graph_custom(C, main_nodes, false);
        ggml_build_forward_expand(gf, actions);
        return gf;
    });
    if (!built) { std::fprintf(stderr, "vla(gr00tn1d6): main graph build failed\n"); return {}; }

    MainIO & gio = main_graph.io();

    ggml_backend_tensor_set(gio.t_embeds, inputs_embeds.data(), 0, ggml_nbytes(gio.t_embeds));

    std::vector<int32_t> pp(SEQ);
    for (int64_t i=0; i<SEQ; ++i)
        pp[i] = (int32_t) i;
    ggml_backend_tensor_set(gio.t_pos, pp.data(), 0, ggml_nbytes(gio.t_pos));

    if (c_mask_seq != SEQ) {
        build_causal_mask(SEQ, c_mask);
        c_mask_seq = SEQ;
    }
    ggml_backend_tensor_set(gio.t_lmmask, c_mask.data(), 0, ggml_nbytes(gio.t_lmmask));

    std::vector<float> st(max_state_dim, 0.0f);
    for (int64_t i=0; i<max_state_dim; ++i)
        st[i] = in.state ? in.state[i] : 0.0f;
    ggml_backend_tensor_set(gio.t_state, st.data(), 0, ggml_nbytes(gio.t_state));

    ggml_backend_tensor_set(gio.t_x0, x_init.data(), 0, ggml_nbytes(gio.t_x0));
    rtc_upload(gio.rtc, rtc);
    ggml_backend_tensor_set(gio.t_img_idx, prompt.image_pos.data(), 0, ggml_nbytes(gio.t_img_idx));
    if (gio.t_txt_idx)
        ggml_backend_tensor_set(gio.t_txt_idx, prompt.text_pos.data(), 0, ggml_nbytes(gio.t_txt_idx));

    graph_unique_names(main_graph.graph());
    const auto tc0 = std::chrono::steady_clock::now();
    const ggml_status status = ggml_backend_graph_compute(backend, main_graph.graph());
    const auto tc1 = std::chrono::steady_clock::now();
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "vla(gr00tn1d6): graph compute failed (%d)\n", (int) status);
        return {};
    }
    stats.ms_inference = std::chrono::duration<float, std::milli>(tc1-tc0).count();

    std::vector<float> out((size_t) AH*AD);
    ggml_backend_tensor_get(gio.actions, out.data(), 0, out.size()*sizeof(float));
    stats.ms_total = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now()-t0).count();
    return out;
}

}
