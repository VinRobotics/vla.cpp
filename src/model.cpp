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
#include "backend.h"
#include "model.h"
#include "options.h"

#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

namespace vla {

struct Model {
    std::unique_ptr<ModelArchBase> impl;
    bool fa = false;
    bool mm = true;
};

namespace {

bool ends_with_gguf(const std::string& p) {
    if (p.size() < 5)
        return false;
    return std::strcmp(p.c_str()+p.size()-5, ".gguf") == 0;
}

bool detect_arch_gguf(const std::string& path, Arch* out) {
    gguf_init_params p{};
    p.no_alloc = true;
    p.ctx      = nullptr;
    gguf_context * gctx = gguf_init_from_file(path.c_str(), p);
    if (!gctx)
        return false;

    auto try_str = [&](const char * key, std::string& val) -> bool {
        const int64_t kid = gguf_find_key(gctx, key);
        if (kid < 0)
            return false;
        // gguf_get_val_str asserts (aborts) if the key is not a string, so a
        // malformed GGUF would kill the process here. Fail the probe instead.
        if (gguf_get_kv_type(gctx, kid) != GGUF_TYPE_STRING)
            return false;
        const char * s = gguf_get_val_str(gctx, kid);
        if (!s)
            return false;
        val = s;
        return true;
    };

    bool ok = false;
    std::string arch_str;
    if (try_str("general.architecture",  arch_str) ||
        try_str("smolvla.architecture",  arch_str) ||
        try_str("pi0.architecture",      arch_str) ||
        try_str("pi05.architecture",     arch_str) ||
        try_str("evo1.architecture",     arch_str) ||
        try_str("gr00t_n1_5.architecture", arch_str) ||
        try_str("gr00t_n1_6.architecture", arch_str) ||
        try_str("gr00t_n1_7.architecture", arch_str) ||
        try_str("octo.architecture",       arch_str) ||
        try_str("bitvla.architecture",     arch_str) ||
        try_str("openvla_oft.architecture", arch_str) ||
        try_str("vla_jepa.architecture",   arch_str) ||
        try_str("vla_adapter.architecture", arch_str) ||
        try_str("turbovla.architecture",  arch_str) ||
        try_str("cosmos3_policy.architecture", arch_str) ||
        try_str("molmoact2.architecture", arch_str) ||
        try_str("act.architecture",       arch_str)) {
        if      (arch_str == "smolvla")    {
            *out = Arch::SMOLVLA;
            ok = true;
        }
        else if (arch_str == "ggml_compiler") {
            *out = Arch::COMPILED;
            ok = true;
        }
        else if (arch_str == "pi0")        {
            *out = Arch::PI0;
            ok = true;
        }
        else if (arch_str == "pi05")       {
            *out = Arch::PI05;
            ok = true;
        }
        else if (arch_str == "evo1")       {
            *out = Arch::EVO1;
            ok = true;
        }
        else if (arch_str == "gr00t_n1_5") {
            *out = Arch::GR00T_N1_5;
            ok = true;
        }
        else if (arch_str == "gr00t_n1_6") {
            *out = Arch::GR00T_N1_6;
            ok = true;
        }
        else if (arch_str == "gr00t_n1_7") {
            *out = Arch::GR00T_N1_7;
            ok = true;
        }
        else if (arch_str == "octo" || arch_str == "octo-small-1.5") {
            *out = Arch::OCTO;
            ok = true;
        }
        else if (arch_str == "bitvla")     {
            *out = Arch::BITVLA;
            ok = true;
        }
        else if (arch_str == "vla_adapter"){
            *out = Arch::VLA_ADAPTER;
            ok = true;
        }
        else if (arch_str == "openvla_oft"){
            *out = Arch::OPENVLA_OFT;
            ok = true;
        }
        else if (arch_str == "vla_jepa")   {
            *out = Arch::VLA_JEPA;
            ok = true;
        }
        else if (arch_str == "turbovla")  {
            *out = Arch::TURBOVLA;
            ok = true;
        }
        else if (arch_str == "act")       {
            *out = Arch::ACT;
            ok = true;
        }
        else if (arch_str == "cosmos3_policy") {
            *out = Arch::COSMOS3_POLICY;
            ok = true;
        }
        else if (arch_str == "molmoact2") {
            *out = Arch::MOLMOACT2;
            ok = true;
        }
    }

    gguf_free(gctx);
    return ok;
}

}  // namespace

bool config_is_sane(const Config& c) {
    struct { const char* name; int64_t real; int64_t max; } pairs[] = {
        { "state",  c.real_state_dim,  c.max_state_dim  },
        { "action", c.real_action_dim, c.max_action_dim },
    };
    for (const auto& p : pairs) {
        if (p.real < 0 || p.max < 0) {
            std::fprintf(stderr, "vla: negative %s dim (real=%lld max=%lld)\n",
                         p.name, (long long) p.real, (long long) p.max);
            return false;
        }
        if (p.max > 0 && p.real > p.max) {
            std::fprintf(stderr, "vla: real_%s_dim %lld exceeds max_%s_dim %lld\n",
                         p.name, (long long) p.real, p.name, (long long) p.max);
            return false;
        }
    }
    return true;
}

namespace {

bool detect_arch_safetensors(const std::string& path, Arch* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    uint64_t header_size = 0;
    f.read(reinterpret_cast<char *>(&header_size), sizeof(header_size));
    // The probe only substring-searches for a namespace prefix, so it never
    // needs more than a real header: the largest in tree is a couple of MB.
    if (!f || header_size == 0 || header_size > (1u << 24))
        return false;
    std::string header(header_size, '\0');
    f.read(header.data(), header_size);
    if (!f)
        return false;

    if (header.find("vlm_with_expert.vlm.") != std::string::npos) {
        *out = Arch::SMOLVLA;
        return true;
    }
    if (header.find("paligemma_with_expert.paligemma.") != std::string::npos) {

        if (header.find("action_time_mlp_in") != std::string::npos) {
            *out = Arch::PI0;
        } else if (header.find("time_mlp_in") != std::string::npos) {
            *out = Arch::PI05;
        } else {

            return false;
        }
        return true;
    }
    return false;
}

}

bool detect_arch_from_ckpt(const std::string& ckpt_path, Arch* out) {
    if (!out)
        return false;
    if (ends_with_gguf(ckpt_path))
        return detect_arch_gguf(ckpt_path, out);
    return detect_arch_safetensors(ckpt_path, out);
}

Model* model_load(const std::string& mmproj_path, const std::string& ckpt_path,
                  const std::string& config_path) {
    Options o;
    std::string err;
    if (!o.load_json(config_path, err)) {
        std::fprintf(stderr, "vla: %s\n", err.c_str());
        return nullptr;
    }
    return model_load(mmproj_path, ckpt_path, config_path, o);
}

Model* model_load(const std::string& mmproj_path, const std::string& ckpt_path,
                  const std::string& config_path, const Options& opts) {
    Arch arch;
    if (!detect_arch_from_ckpt(ckpt_path, &arch)) {
        std::fprintf(stderr,
                     "vla: cannot detect architecture from %s "
                     "(unrecognised GGUF KV / safetensors namespace)\n",
                     ckpt_path.c_str());
        return nullptr;
    }

    std::unique_ptr<ModelArchBase> impl;
    {
        std::string err;
        if (!Options::reject_retired_env(err)) {
            std::fprintf(stderr, "vla: %s\n", err.c_str());
            return nullptr;
        }
    }

    if (opts.num_steps) {
        const char * name = arch == Arch::OCTO        ? "octo"
                          : arch == Arch::BITVLA      ? "bitvla"
                          : arch == Arch::VLA_ADAPTER ? "vla_adapter"
                          : arch == Arch::OPENVLA_OFT ? "openvla_oft"
                          : arch == Arch::TURBOVLA    ? "turbovla"
                          : arch == Arch::ACT         ? "act"
                          : arch == Arch::COMPILED    ? "compiled" : nullptr;
        if (name) {
            std::fprintf(stderr, "vla(%s): num_steps is not supported\n", name);
            return nullptr;
        }
    }
    if (opts.act_dtype == GGML_TYPE_BF16 && arch != Arch::PI0 && arch != Arch::PI05 && arch != Arch::EVO1) {
        std::fprintf(stderr, "vla: act_dtype bf16 is only supported by pi0, pi0.5 and evo1\n");
        return nullptr;
    }

    const bool fa = opts.flash_attn.value_or(default_flash_attn());
    const bool mm = opts.mm_prec_f32.value_or(true);
    set_flash_attn(fa);
    set_mm_prec_f32(mm);

    switch (arch) {
        case Arch::SMOLVLA:
            std::printf("vla: arch = smolvla\n");
            impl = smolvla_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::PI0:
            std::printf("vla: arch = pi0\n");
            impl = pi0_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::PI05:
            std::printf("vla: arch = pi05\n");
            impl = pi05_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::EVO1:
            std::printf("vla: arch = evo1\n");
            impl = evo1_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::GR00T_N1_5:
            std::printf("vla: arch = gr00t_n1_5\n");
            impl = gr00t_n1_5_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::GR00T_N1_6:
            std::printf("vla: arch = gr00t_n1_6\n");
            impl = gr00t_n1_6_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::GR00T_N1_7:
            std::printf("vla: arch = gr00t_n1_7\n");
            impl = gr00t_n1_7_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::OCTO:
            std::printf("vla: arch = octo\n");
            impl = octo_create(mmproj_path, ckpt_path, config_path);
            break;
        case Arch::BITVLA:
            std::printf("vla: arch = bitvla\n");
            impl = bitvla_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::VLA_ADAPTER:
            std::printf("vla: arch = vla_adapter\n");
            impl = vla_adapter_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::OPENVLA_OFT:
            std::printf("vla: arch = openvla_oft\n");
            impl = openvla_oft_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::VLA_JEPA:
            std::printf("vla: arch = vla_jepa\n");
            impl = vla_jepa_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::TURBOVLA:
            std::printf("vla: arch = turbovla\n");
            impl = turbovla_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::ACT:
            std::printf("vla: arch = act\n");
            impl = act_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::COSMOS3_POLICY:
            std::printf("vla: arch = cosmos3_policy\n");
            impl = cosmos3_policy_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::MOLMOACT2:
            std::printf("vla: arch = molmoact2\n");
            impl = molmoact2_create(mmproj_path, ckpt_path, config_path, opts);
            break;
        case Arch::COMPILED:
            std::printf("vla: arch = compiled (ggml-compiler)\n");
#ifdef VLA_COMPILED
            impl = compiled_create(mmproj_path, ckpt_path, config_path, opts);
#else
            std::fprintf(stderr, "vla: %s was written by ggml-compiler; this build has VLA_COMPILED=OFF\n",
                         ckpt_path.c_str());
            return nullptr;
#endif
            break;
    }
    if (!impl)
        return nullptr;
    if (!config_is_sane(impl->cfg)) {
        std::fprintf(stderr, "vla: refusing to load %s\n", ckpt_path.c_str());
        return nullptr;
    }

    auto* m = new Model();
    m->impl = std::move(impl);
    // Read back rather than reuse `fa`: an arch may pick its own default during
    // create when --flash-attn was not given (pi0 and pi0.5 turn it on
    // on SYCL, where it runs on oneDNN's fused SDPA), and predict() re-applies
    // this value on every call.
    m->fa = flash_attn_enabled();
    m->mm = mm;
    return m;
}

void model_free(Model* m) {
    delete m;
}

const Config& model_config(const Model* m) {
    return m->impl->cfg;
}

const Stats& last_stats(const Model* m) {
    return m->impl->stats;
}

std::vector<float> predict(Model* m, const Inputs& in) {
    if (!m || !m->impl) return {};
    if (in.rtc && in.rtc->prev_chunk && in.rtc->n_prev > 0 && !m->impl->supports_rtc()) {
        std::fprintf(stderr, "vla: this architecture does not support RTC guidance (Inputs::rtc)\n");
        return {};
    }
    set_flash_attn(m->fa);
    set_mm_prec_f32(m->mm);
    return m->impl->predict(in);
}

bool supports_rtc(const Model* m) {
    return m && m->impl && m->impl->supports_rtc();
}

bool encode_images(Model* m, const ImageView* images, int n_images, std::vector<float>& out) {
    if (!m || !m->impl || !images || n_images < 1) return false;
    set_flash_attn(m->fa);
    set_mm_prec_f32(m->mm);
    return m->impl->encode_images(images, n_images, out);
}

}
