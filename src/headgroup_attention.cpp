// SPDX-License-Identifier: Apache-2.0
#include "headgroup_attention.h"
#include "attention_tiles.h"
#include "h3_config.h"
#include "quant_gemm.h"
#include "layer/rmsnorm.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3
{
namespace
{
// Fused RMSNorm(128, gamma) + RoPE(first 96 dims, non-interleaved) + HeadPermute([G*128, T] -> [128, T, G] pack1)
static const char* k_hg_prep_qk_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifdef HG_SRC_PACK4
layout (binding = 0) readonly buffer src_blob { sfpvec4 src_data[]; };
#else
layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
#endif
layout (binding = 1) readonly buffer gamma_blob { float gamma_data[]; };
layout (binding = 2) readonly buffer cos_blob { sfp cos_data[]; };
layout (binding = 3) readonly buffer sin_blob { sfp sin_data[]; };
layout (binding = 4) writeonly buffer dst_blob { sfp dst_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int G;
    int dst_cstep;
    int cos_w;
    float eps;
} p;

shared float s_x[128];
shared float s_sq[8];

void main()
{
    const int d = int(gl_LocalInvocationID.x);
    const int t = int(gl_WorkGroupID.x);
    const int h = int(gl_WorkGroupID.y);
    if (t >= p.T || h >= p.G)
        return;

    const int col = h * 128 + d;
#ifdef HG_SRC_PACK4
    const int tb = t >> 2;
    const int lane4 = t & 3;
    const vec4 v4 = vec4(buffer_ld4(src_data, tb * (p.G * 128) + col));
    const float x = (lane4 == 0) ? v4.x : ((lane4 == 1) ? v4.y : ((lane4 == 2) ? v4.z : v4.w));
#else
    const float x = float(buffer_ld1(src_data, t * (p.G * 128) + col));
#endif

    const float sq = subgroupAdd(x * x);
    if (gl_SubgroupInvocationID == 0)
        s_sq[gl_SubgroupID] = sq;
    barrier();

    float sum_sq = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i)
        sum_sq += s_sq[i];
    const float inv_rms = inversesqrt(sum_sq * (1.0 / 128.0) + p.eps);
    s_x[d] = x * inv_rms * gamma_data[d];
    barrier();

    float out_val = s_x[d];
    if (d < 48)
    {
        const float c = float(buffer_ld1(cos_data, t * p.cos_w + d));
        const float s = float(buffer_ld1(sin_data, t * p.cos_w + d));
        out_val = s_x[d] * c - s_x[d + 48] * s;
    }
    else if (d < 96)
    {
        const int dp = d - 48;
        const int c_col = (p.cos_w == 96) ? d : dp;
        const float c = float(buffer_ld1(cos_data, t * p.cos_w + c_col));
        const float s = float(buffer_ld1(sin_data, t * p.cos_w + c_col));
        out_val = s_x[d] * c + s_x[dp] * s;
    }

    buffer_st1(dst_data, h * p.dst_cstep + t * 128 + d, afp(out_val));
}
)GLSL";

// Fused HeadPermute for V: [G*128, T] (pack1 or pack4) -> [128, T, G] (pack1)
static const char* k_hg_prep_v_shader = R"GLSL(
#version 450

#ifdef HG_SRC_PACK4
layout (binding = 0) readonly buffer src_blob { sfpvec4 src_data[]; };
#else
layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
#endif
layout (binding = 1) writeonly buffer dst_blob { sfp dst_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int G;
    int dst_cstep;
} p;

void main()
{
    const int d = int(gl_LocalInvocationID.x);
    const int t = int(gl_WorkGroupID.x);
    const int h = int(gl_WorkGroupID.y);
    if (t >= p.T || h >= p.G)
        return;

    const int col = h * 128 + d;
#ifdef HG_SRC_PACK4
    const int tb = t >> 2;
    const int lane4 = t & 3;
    const vec4 v4 = vec4(buffer_ld4(src_data, tb * (p.G * 128) + col));
    const float x = (lane4 == 0) ? v4.x : ((lane4 == 1) ? v4.y : ((lane4 == 2) ? v4.z : v4.w));
#else
    const float x = float(buffer_ld1(src_data, t * (p.G * 128) + col));
#endif
    buffer_st1(dst_data, h * p.dst_cstep + t * 128 + d, afp(x));
}
)GLSL";

// Scatter head-group attention output [128, T, G] (pack1) -> [total_cols, T] (pack1 or pack4)
static const char* k_hg_scatter_out_shader = R"GLSL(
#version 450

layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
#ifdef HG_DST_PACK4
layout (binding = 1) writeonly buffer dst_blob { sfpvec4 dst_data[]; };
#else
layout (binding = 1) writeonly buffer dst_blob { sfp dst_data[]; };
#endif

layout (push_constant) uniform parameter
{
    int T;
    int G;
    int src_cstep;
    int h0;
    int total_cols;
} p;

void main()
{
    const int d = int(gl_LocalInvocationID.x);
    const int h = int(gl_WorkGroupID.y);
    if (h >= p.G)
        return;

    const int col = (p.h0 + h) * 128 + d;
#ifdef HG_DST_PACK4
    const int tb = int(gl_WorkGroupID.x);
    const int t0 = tb << 2;
    if (t0 >= p.T)
        return;
    const int base = h * p.src_cstep + t0 * 128 + d;
    const afp v0 = buffer_ld1(src_data, base + 0 * 128);
    const afp v1 = buffer_ld1(src_data, base + 1 * 128);
    const afp v2 = buffer_ld1(src_data, base + 2 * 128);
    const afp v3 = buffer_ld1(src_data, base + 3 * 128);
    buffer_st4(dst_data, tb * p.total_cols + col, afpvec4(v0, v1, v2, v3));
#else
    const int t = int(gl_WorkGroupID.x);
    if (t >= p.T)
        return;
    const afp v = buffer_ld1(src_data, h * p.src_cstep + t * 128 + d);
    buffer_st1(dst_data, t * p.total_cols + col, v);
#endif
}
)GLSL";

struct HeadGroupContext
{
    ncnn::Net* net = nullptr;
    AttentionKernels* kernels = nullptr;
};

static std::mutex g_hg_pipe_mu;
static std::unordered_map<std::string, ncnn::Pipeline*> g_hg_pipe_cache;

static int compile_hg_pipeline(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt, const char* glsl,
    const std::string& defs, int local_x, ncnn::Pipeline*& out_pipe)
{
    char key_buf[160];
    std::snprintf(key_buf, sizeof(key_buf), "%p|%p|%d|%d|%d|%d|%d|%s",
        (const void*)vkdev, (const void*)glsl,
        int(opt.use_bf16_storage), int(opt.use_bf16_packed),
        int(opt.use_fp16_storage), int(opt.use_fp16_packed), local_x, defs.c_str());
    const std::string cache_key(key_buf);

    {
        std::lock_guard<std::mutex> lock(g_hg_pipe_mu);
        auto it = g_hg_pipe_cache.find(cache_key);
        if (it != g_hg_pipe_cache.end())
        {
            out_pipe = it->second;
            return 0;
        }
    }

    std::string full_src(glsl);
    if (!defs.empty())
    {
        const auto pos = full_src.find("#version 450\n");
        if (pos == std::string::npos)
            return -1;
        full_src.insert(pos + std::strlen("#version 450\n"), defs);
    }

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(full_src.c_str(), opt, spirv) != 0)
        return -1;

    auto* pipe = new ncnn::Pipeline(vkdev);
    pipe->set_local_size_xyz(local_x, 1, 1);
    if (pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete pipe;
        return -1;
    }
    {
        std::lock_guard<std::mutex> lock(g_hg_pipe_mu);
        auto [it, inserted] = g_hg_pipe_cache.emplace(cache_key, pipe);
        if (!inserted)
        {
            delete pipe;
            pipe = it->second;
        }
    }
    out_pipe = pipe;
    return 0;
}

class H3HeadGroupAttention : public ncnn::Layer
{
public:
    explicit H3HeadGroupAttention(HeadGroupContext ctx)
        : ctx_(ctx)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        q_gemm_idx_ = pd.get(0, -1);
        k_gemm_idx_ = pd.get(1, -1);
        v_gemm_idx_ = pd.get(2, -1);
        q_norm_idx_ = pd.get(3, -1);
        k_norm_idx_ = pd.get(4, -1);
        total_heads_ = pd.get(5, kDiTHeads);
        if (q_gemm_idx_ < 0 || k_gemm_idx_ < 0 || v_gemm_idx_ < 0 || q_norm_idx_ < 0 || k_norm_idx_ < 0
            || total_heads_ <= 0)
            return -1;
        scale_ = 1.f / std::sqrt(float(kDiTHeadWidth));
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev || !ctx_.net || !ctx_.kernels)
            return -1;
        const auto& layers = ctx_.net->layers();
        const int nlayers = (int)layers.size();
        if (q_gemm_idx_ >= nlayers || k_gemm_idx_ >= nlayers || v_gemm_idx_ >= nlayers
            || q_norm_idx_ >= nlayers || k_norm_idx_ >= nlayers)
            return -1;
        if (layers[q_gemm_idx_]->type != "QuantGemm" || layers[k_gemm_idx_]->type != "QuantGemm"
            || layers[v_gemm_idx_]->type != "QuantGemm" || layers[q_norm_idx_]->type != "RMSNorm"
            || layers[k_norm_idx_]->type != "RMSNorm")
            return -1;

        q_gemm_ = static_cast<const qwenimage::QuantGemm*>(layers[q_gemm_idx_]);
        k_gemm_ = static_cast<const qwenimage::QuantGemm*>(layers[k_gemm_idx_]);
        v_gemm_ = static_cast<const qwenimage::QuantGemm*>(layers[v_gemm_idx_]);
        q_norm_ = static_cast<const ncnn::RMSNorm*>(layers[q_norm_idx_]);
        k_norm_ = static_cast<const ncnn::RMSNorm*>(layers[k_norm_idx_]);

        if (compile_hg_pipeline(vkdev, opt, k_hg_prep_qk_shader, "", 128, pipe_qk_p1_) != 0)
            return -1;
        if (compile_hg_pipeline(vkdev, opt, k_hg_prep_qk_shader, "#define HG_SRC_PACK4 1\n", 128, pipe_qk_p4_) != 0)
            return -1;
        if (compile_hg_pipeline(vkdev, opt, k_hg_prep_v_shader, "", 128, pipe_v_p1_) != 0)
            return -1;
        if (compile_hg_pipeline(vkdev, opt, k_hg_prep_v_shader, "#define HG_SRC_PACK4 1\n", 128, pipe_v_p4_) != 0)
            return -1;
        if (compile_hg_pipeline(vkdev, opt, k_hg_scatter_out_shader, "", 128, pipe_out_p1_) != 0)
            return -1;
        if (compile_hg_pipeline(vkdev, opt, k_hg_scatter_out_shader, "#define HG_DST_PACK4 1\n", 128, pipe_out_p4_) != 0)
            return -1;
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        if (!q_norm_ || !k_norm_ || q_norm_->gamma_data.empty() || k_norm_->gamma_data.empty())
            return -1;
        ncnn::Option fp32_opt = opt;
        fp32_opt.use_fp16_storage = false;
        fp32_opt.use_bf16_storage = false;
        fp32_opt.use_fp16_packed = false;
        fp32_opt.use_bf16_packed = false;
        fp32_opt.use_packing_layout = false;
        cmd.record_upload(q_norm_->gamma_data, gamma_q_vk_, fp32_opt);
        cmd.record_upload(k_norm_->gamma_data, gamma_k_vk_, fp32_opt);
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        // Pipelines are owned by g_hg_pipe_cache and freed in clear_headgroup_pipeline_cache().
        pipe_qk_p1_ = nullptr;
        pipe_qk_p4_ = nullptr;
        pipe_v_p1_ = nullptr;
        pipe_v_p4_ = nullptr;
        pipe_out_p1_ = nullptr;
        pipe_out_p4_ = nullptr;
        gamma_q_vk_.release();
        gamma_k_vk_.release();
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (in.size() != 3 || out.size() != 1 || !q_gemm_ || !k_gemm_ || !v_gemm_)
            return -1;
        if (!q_gemm_->supports_headgroup_slice() || !k_gemm_->supports_headgroup_slice()
            || !v_gemm_->supports_headgroup_slice())
            return -1;

        const ncnn::VkMat& x = in[0];
        ncnn::VkMat cos_blob = in[1];
        ncnn::VkMat sin_blob = in[2];
        if (cos_blob.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(cos_blob, tmp, 1, cmd, opt);
            if (tmp.empty()) return -100;
            cos_blob = tmp;
        }
        if (sin_blob.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(sin_blob, tmp, 1, cmd, opt);
            if (tmp.empty()) return -100;
            sin_blob = tmp;
        }
        const int elempack = x.elempack;
        const int T = x.h * elempack;
        const int total_cols = total_heads_ * kDiTHeadWidth;
        const int G = choose_head_group_size(total_heads_, T);
        const int g_cols = G * kDiTHeadWidth;

        // Allocate final output [total_cols, T / elempack, elempack]
        const size_t sfp_elemsize = (opt.use_fp16_storage || opt.use_bf16_storage) ? size_t(2) : size_t(4);
        const size_t out_elemsize = sfp_elemsize * size_t(elempack);
        out[0].create(total_cols, x.h, out_elemsize, elempack, opt.blob_vkallocator);
        if (out[0].empty())
            return -100;

        // Pre-quantize x once per Q/K/V when T <= 18000 (3 quant_act calls total, zero overhead);
        // for ultra-long sequences (T > 18000), reuse a single act_i8 buffer to avoid WDDM VRAM spillover.
        const bool cache_all_act = (T <= 18000);
        ncnn::VkMat act_q, scale_q, act_k, scale_k, act_v, scale_v;
        if (cache_all_act)
        {
            if (q_gemm_->quantize_activation(x, act_q, scale_q, cmd, opt) != 0) return -1;
            if (k_gemm_->quantize_activation(x, act_k, scale_k, cmd, opt) != 0) return -1;
            if (v_gemm_->quantize_activation(x, act_v, scale_v, cmd, opt) != 0) return -1;
        }

        // Reusable head-group scratch buffers: ONLY G heads live at a time (e.g., 8/56 = 14% of full QKV VRAM!)
        ncnn::VkMat raw_g, q_g, k_g, v_g, attn_g;
        q_g.create(kDiTHeadWidth, T, G, sfp_elemsize, 1, opt.workspace_vkallocator);
        k_g.create(kDiTHeadWidth, T, G, sfp_elemsize, 1, opt.workspace_vkallocator);
        v_g.create(kDiTHeadWidth, T, G, sfp_elemsize, 1, opt.workspace_vkallocator);
        attn_g.create(kDiTHeadWidth, T, G, sfp_elemsize, 1, opt.workspace_vkallocator);
        if (q_g.empty() || k_g.empty() || v_g.empty() || attn_g.empty())
            return -100;

        const ncnn::Pipeline* qk_pipe = (elempack == 4) ? pipe_qk_p4_ : pipe_qk_p1_;
        const ncnn::Pipeline* v_pipe = (elempack == 4) ? pipe_v_p4_ : pipe_v_p1_;
        const ncnn::Pipeline* out_pipe = (elempack == 4) ? pipe_out_p4_ : pipe_out_p1_;

        for (int h0 = 0; h0 < total_heads_; h0 += G)
        {
            const int n_off = h0 * kDiTHeadWidth;

            // 1. Q slice -> fused RMSNorm + RoPE + Permute -> q_g [128, T, G]
            if (!cache_all_act && q_gemm_->quantize_activation(x, act_q, scale_q, cmd, opt) != 0)
                return -1;
            if (q_gemm_->forward_slice_quantized(act_q, scale_q, raw_g, T, elempack, n_off, g_cols, cmd, opt) != 0)
                return -1;
            {
                std::vector<ncnn::VkMat> b = { raw_g, gamma_q_vk_, cos_blob, sin_blob, q_g };
                std::vector<ncnn::vk_constant_type> c(5);
                c[0].i = T; c[1].i = G; c[2].i = int(q_g.cstep); c[3].i = cos_blob.w; c[4].f = q_norm_->eps;
                ncnn::VkMat disp; disp.w = T * 128; disp.h = G; disp.c = 1;
                cmd.record_pipeline(qk_pipe, b, c, disp);
            }

            // 2. K slice -> fused RMSNorm + RoPE + Permute -> k_g [128, T, G]
            if (!cache_all_act && k_gemm_->quantize_activation(x, act_q, scale_q, cmd, opt) != 0)
                return -1;
            if (k_gemm_->forward_slice_quantized(cache_all_act ? act_k : act_q, cache_all_act ? scale_k : scale_q,
                    raw_g, T, elempack, n_off, g_cols, cmd, opt) != 0)
                return -1;
            {
                std::vector<ncnn::VkMat> b = { raw_g, gamma_k_vk_, cos_blob, sin_blob, k_g };
                std::vector<ncnn::vk_constant_type> c(5);
                c[0].i = T; c[1].i = G; c[2].i = int(k_g.cstep); c[3].i = cos_blob.w; c[4].f = k_norm_->eps;
                ncnn::VkMat disp; disp.w = T * 128; disp.h = G; disp.c = 1;
                cmd.record_pipeline(qk_pipe, b, c, disp);
            }

            // 3. V slice -> Permute -> v_g [128, T, G]
            if (!cache_all_act && v_gemm_->quantize_activation(x, act_q, scale_q, cmd, opt) != 0)
                return -1;
            if (v_gemm_->forward_slice_quantized(cache_all_act ? act_v : act_q, cache_all_act ? scale_v : scale_q,
                    raw_g, T, elempack, n_off, g_cols, cmd, opt) != 0)
                return -1;
            {
                std::vector<ncnn::VkMat> b = { raw_g, v_g };
                std::vector<ncnn::vk_constant_type> c(3);
                c[0].i = T; c[1].i = G; c[2].i = int(v_g.cstep);
                ncnn::VkMat disp; disp.w = T * 128; disp.h = G; disp.c = 1;
                cmd.record_pipeline(v_pipe, b, c, disp);
            }

            // 4. Direct CoopMat FlashAttention on just these G heads -> attn_g [128, T, G]
            if (run_direct_attention_group(*ctx_.kernels, vkdev, q_g, k_g, v_g, attn_g, G, cmd, opt, scale_) != 0)
                return -1;

            // 5. Scatter attn_g directly into final output [total_cols, T] at head offset h0
            {
                std::vector<ncnn::VkMat> b = { attn_g, out[0] };
                std::vector<ncnn::vk_constant_type> c(5);
                c[0].i = T; c[1].i = G; c[2].i = int(attn_g.cstep); c[3].i = h0; c[4].i = total_cols;
                ncnn::VkMat disp;
                disp.w = ((elempack == 4) ? (T >> 2) : T) * 128;
                disp.h = G;
                disp.c = 1;
                cmd.record_pipeline(out_pipe, b, c, disp);
            }
        }
        return 0;
    }

private:
    HeadGroupContext ctx_;
    int q_gemm_idx_ = -1, k_gemm_idx_ = -1, v_gemm_idx_ = -1;
    int q_norm_idx_ = -1, k_norm_idx_ = -1;
    int total_heads_ = kDiTHeads;
    float scale_ = 0.f;

    const qwenimage::QuantGemm* q_gemm_ = nullptr;
    const qwenimage::QuantGemm* k_gemm_ = nullptr;
    const qwenimage::QuantGemm* v_gemm_ = nullptr;
    const ncnn::RMSNorm* q_norm_ = nullptr;
    const ncnn::RMSNorm* k_norm_ = nullptr;

    ncnn::VkMat gamma_q_vk_;
    ncnn::VkMat gamma_k_vk_;
    ncnn::Pipeline* pipe_qk_p1_ = nullptr;
    ncnn::Pipeline* pipe_qk_p4_ = nullptr;
    ncnn::Pipeline* pipe_v_p1_ = nullptr;
    ncnn::Pipeline* pipe_v_p4_ = nullptr;
    ncnn::Pipeline* pipe_out_p1_ = nullptr;
    ncnn::Pipeline* pipe_out_p4_ = nullptr;
};

ncnn::Layer* create_headgroup_attention(void* userdata)
{
    return new H3HeadGroupAttention(*static_cast<HeadGroupContext*>(userdata));
}
} // namespace

bool device_supports_headgroup_qkv(const ncnn::VulkanDevice* vkdev)
{
    if (!vkdev)
        return false;
    const char* no_hg = std::getenv("H3_NO_HEADGROUP_QKV");
    if (no_hg && no_hg[0] == '1')
        return false;
    const char* no_cm = std::getenv("H3_QUANT_GEMM_NO_COOPMAT");
    if (no_cm && no_cm[0] == '1')
        return false;
    const auto& info = vkdev->info;
    return info.support_VK_KHR_cooperative_matrix()
        && info.support_int8_cooperative_matrix()
        && info.support_int8_storage()
        && info.support_int8_arithmetic()
        && (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
        && info.subgroup_size() == 32;
}

bool register_headgroup_attention(ncnn::Net& net, AttentionKernels* kernels)
{
    // Store context per net instance? We use a small static ring/list so userdata remains valid for net lifetime.
    static std::vector<std::unique_ptr<HeadGroupContext>> contexts;
    contexts.push_back(std::make_unique<HeadGroupContext>(HeadGroupContext { &net, kernels }));
    return net.register_custom_layer("H3HeadGroupAttention", create_headgroup_attention, nullptr, contexts.back().get()) == 0;
}

void clear_headgroup_pipeline_cache()
{
    std::lock_guard<std::mutex> lock(g_hg_pipe_mu);
    for (auto& kv : g_hg_pipe_cache)
        delete kv.second;
    g_hg_pipe_cache.clear();
}
} // namespace h3
