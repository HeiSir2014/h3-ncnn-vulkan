// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"
#include "transformer_graph.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3
{
namespace vae_fused_detail
{
// 1. Fused Bias + RMSNorm(64, no-affine) + RoPE(first 48 dims) + Permute([2048, T] -> [64, T, 32] pack1)
static const char* k_vae_prep_qk_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifdef VAE_PACK4
layout (binding = 0) readonly buffer src_blob { sfpvec4 src_data[]; };
#else
layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
#endif
layout (binding = 1) readonly buffer bias_blob { sfp bias_data[]; };
layout (binding = 2) readonly buffer cos_blob { sfp cos_data[]; };
layout (binding = 3) readonly buffer sin_blob { sfp sin_data[]; };
layout (binding = 4) writeonly buffer dst_blob { sfp dst_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int H;        // 32 heads
    int dst_cstep;
    int cos_w;    // 48
    float eps;
} p;

shared float s_x[64];
shared float s_sq[4];

void main()
{
    const int d = int(gl_LocalInvocationID.x); // 0..63
    const int t = int(gl_WorkGroupID.x);
    const int h = int(gl_WorkGroupID.y);
    if (t >= p.T || h >= p.H)
        return;

    const int col = h * 64 + d;
    const float b = float(buffer_ld1(bias_data, col));
#ifdef VAE_PACK4
    const int tb = t >> 2;
    const int lane4 = t & 3;
    const vec4 v4 = vec4(buffer_ld4(src_data, tb * (p.H * 64) + col));
    const float x = ((lane4 == 0) ? v4.x : ((lane4 == 1) ? v4.y : ((lane4 == 2) ? v4.z : v4.w))) + b;
#else
    const float x = float(buffer_ld1(src_data, t * (p.H * 64) + col)) + b;
#endif

    const float sq = subgroupAdd(x * x);
    if (gl_SubgroupInvocationID == 0)
        s_sq[gl_SubgroupID] = sq;
    barrier();

    float sum_sq = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i)
        sum_sq += s_sq[i];
    const float inv_rms = inversesqrt(sum_sq * (1.0 / 64.0) + p.eps);
    s_x[d] = x * inv_rms;
    barrier();

    float out_val = s_x[d];
    if (d < 24)
    {
        const float c = float(buffer_ld1(cos_data, t * p.cos_w + d));
        const float s = float(buffer_ld1(sin_data, t * p.cos_w + d));
        out_val = s_x[d] * c - s_x[d + 24] * s;
    }
    else if (d < 48)
    {
        const int dp = d - 24;
        const float c = float(buffer_ld1(cos_data, t * p.cos_w + d));
        const float s = float(buffer_ld1(sin_data, t * p.cos_w + d));
        out_val = s_x[d] * c + s_x[dp] * s;
    }

    buffer_st1(dst_data, h * p.dst_cstep + t * 64 + d, afp(out_val));
}
)GLSL";

// 2. Fused Bias + Permute([2048, T] -> [64, T, 32] pack1) for V
static const char* k_vae_prep_v_shader = R"GLSL(
#version 450

#ifdef VAE_PACK4
layout (binding = 0) readonly buffer src_blob { sfpvec4 src_data[]; };
#else
layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
#endif
layout (binding = 1) readonly buffer bias_blob { sfp bias_data[]; };
layout (binding = 2) writeonly buffer dst_blob { sfp dst_data[]; };

layout (push_constant) uniform parameter
{
    int T;
    int H;
    int dst_cstep;
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int t = int(gl_GlobalInvocationID.y);
    const int h = int(gl_GlobalInvocationID.z);
    if (d >= 64 || t >= p.T || h >= p.H)
        return;

    const int col = h * 64 + d;
    const float b = float(buffer_ld1(bias_data, col));
#ifdef VAE_PACK4
    const int tb = t >> 2;
    const int lane4 = t & 3;
    const vec4 v4 = vec4(buffer_ld4(src_data, tb * (p.H * 64) + col));
    const float x = ((lane4 == 0) ? v4.x : ((lane4 == 1) ? v4.y : ((lane4 == 2) ? v4.z : v4.w))) + b;
#else
    const float x = float(buffer_ld1(src_data, t * (p.H * 64) + col)) + b;
#endif
    buffer_st1(dst_data, h * p.dst_cstep + t * 64 + d, afp(x));
}
)GLSL";

// 3. Fused Bias + Scale + Residual Add: out[t, d] = res[t, d] + (x[t, d] + bias[d]) * scale[d]
static const char* k_vae_bias_scale_add_shader = R"GLSL(
#version 450

#ifdef VAE_PACK4
layout (binding = 0) readonly buffer res_blob { sfpvec4 res_data[]; };
layout (binding = 1) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 4) writeonly buffer out_blob { sfpvec4 out_data[]; };
#else
layout (binding = 0) readonly buffer res_blob { sfp res_data[]; };
layout (binding = 1) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 4) writeonly buffer out_blob { sfp out_data[]; };
#endif
layout (binding = 2) readonly buffer bias_blob { sfp bias_data[]; };
layout (binding = 3) readonly buffer scale_blob { sfp scale_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int H;
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (d >= p.D || h >= p.H)
        return;
    const float b = float(buffer_ld1(bias_data, d));
    const float s = float(buffer_ld1(scale_data, d));
#ifdef VAE_PACK4
    const vec4 r = vec4(buffer_ld4(res_data, h * p.D + d));
    const vec4 x = vec4(buffer_ld4(x_data, h * p.D + d));
    buffer_st4(out_data, h * p.D + d, afpvec4(r + (x + b) * s));
#else
    const float r = float(buffer_ld1(res_data, h * p.D + d));
    const float x = float(buffer_ld1(x_data, h * p.D + d));
    buffer_st1(out_data, h * p.D + d, afp(r + (x + b) * s));
#endif
}
)GLSL";

// 4. Fused Bias + Split(half, half) + Swish(second_half) * first_half
static const char* k_vae_bias_swiglu_shader = R"GLSL(
#version 450

#ifdef VAE_PACK4
layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 2) writeonly buffer out_blob { sfpvec4 out_data[]; };
#else
layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 2) writeonly buffer out_blob { sfp out_data[]; };
#endif
layout (binding = 1) readonly buffer bias_blob { sfp bias_data[]; };

layout (push_constant) uniform parameter
{
    int halfD; // 8192
    int H;
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (d >= p.halfD || h >= p.H)
        return;
    const int fullD = p.halfD * 2;
    const float b0 = float(buffer_ld1(bias_data, d));
    const float b1 = float(buffer_ld1(bias_data, p.halfD + d));
#ifdef VAE_PACK4
    const vec4 v = vec4(buffer_ld4(x_data, h * fullD + d)) + b0;
    const vec4 g = vec4(buffer_ld4(x_data, h * fullD + p.halfD + d)) + b1;
    const vec4 sg = g / (vec4(1.0) + exp(-g));
    buffer_st4(out_data, h * p.halfD + d, afpvec4(v * sg));
#else
    const float v = float(buffer_ld1(x_data, h * fullD + d)) + b0;
    const float g = float(buffer_ld1(x_data, h * fullD + p.halfD + d)) + b1;
    const float sg = g / (1.0 + exp(-g));
    buffer_st1(out_data, h * p.halfD + d, afp(v * sg));
#endif
}
)GLSL";

struct VaeFusedPipelines
{
    std::unique_ptr<ncnn::Pipeline> qk_p1, qk_p4;
    std::unique_ptr<ncnn::Pipeline> v_p1, v_p4;
    std::unique_ptr<ncnn::Pipeline> bsa_p1, bsa_p4;
    std::unique_ptr<ncnn::Pipeline> swi_p1, swi_p4;
};

inline std::mutex& vae_pipe_mutex() { static std::mutex m; return m; }
inline std::unordered_map<uint64_t, VaeFusedPipelines>& vae_pipe_cache() { static std::unordered_map<uint64_t, VaeFusedPipelines> c; return c; }
inline void clear_vae_fused_pipeline_cache()
{
    std::lock_guard<std::mutex> lock(vae_pipe_mutex());
    vae_pipe_cache().clear();
}

inline std::unique_ptr<ncnn::Pipeline> compile_vae_pipe(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt,
    const char* src, bool pack4, int lx, int ly, int lz, const char* name)
{
    std::string code(src);
    if (pack4)
    {
        const size_t pos = code.find("#version 450");
        if (pos != std::string::npos)
            code.insert(pos + 12, "\n#define VAE_PACK4 1");
    }
    auto p = std::make_unique<ncnn::Pipeline>(vkdev);
    p->set_local_size_xyz(lx, ly, lz);
    std::vector<ncnn::vk_specialization_type> specs;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(code.c_str(), int(code.size()), opt, spirv) != 0 || p->create(spirv.data(), spirv.size() * 4, specs) != 0)
    {
        std::fprintf(stderr, "[VaeFused] failed compiling %s\n", name);
        return nullptr;
    }
    return p;
}

inline const VaeFusedPipelines* get_vae_fused_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    std::lock_guard<std::mutex> lock(vae_pipe_mutex());
    uint64_t key = reinterpret_cast<uintptr_t>(vkdev);
    key ^= uint64_t(opt.use_fp16_storage ? 1 : 0) << 1;
    key ^= uint64_t(opt.use_bf16_storage ? 1 : 0) << 2;
    key ^= uint64_t(opt.use_fp16_arithmetic ? 1 : 0) << 3;
    auto it = vae_pipe_cache().find(key);
    if (it != vae_pipe_cache().end())
        return &it->second;

    VaeFusedPipelines ps;
    ps.qk_p1 = compile_vae_pipe(vkdev, opt, k_vae_prep_qk_shader, false, 64, 1, 1, "vae_qk_p1");
    ps.qk_p4 = compile_vae_pipe(vkdev, opt, k_vae_prep_qk_shader, true, 64, 1, 1, "vae_qk_p4");
    ps.v_p1 = compile_vae_pipe(vkdev, opt, k_vae_prep_v_shader, false, 64, 4, 1, "vae_v_p1");
    ps.v_p4 = compile_vae_pipe(vkdev, opt, k_vae_prep_v_shader, true, 64, 4, 1, "vae_v_p4");
    ps.bsa_p1 = compile_vae_pipe(vkdev, opt, k_vae_bias_scale_add_shader, false, 64, 4, 1, "vae_bsa_p1");
    ps.bsa_p4 = compile_vae_pipe(vkdev, opt, k_vae_bias_scale_add_shader, true, 64, 4, 1, "vae_bsa_p4");
    ps.swi_p1 = compile_vae_pipe(vkdev, opt, k_vae_bias_swiglu_shader, false, 64, 4, 1, "vae_swi_p1");
    ps.swi_p4 = compile_vae_pipe(vkdev, opt, k_vae_bias_swiglu_shader, true, 64, 4, 1, "vae_swi_p4");
    if (!ps.qk_p1 || !ps.qk_p4 || !ps.v_p1 || !ps.v_p4 || !ps.bsa_p1 || !ps.bsa_p4 || !ps.swi_p1 || !ps.swi_p4)
        return nullptr;
    auto [ins, _] = vae_pipe_cache().emplace(key, std::move(ps));
    return &ins->second;
}

inline ncnn::VkMat to_pack1(const ncnn::VulkanDevice* vkdev, const ncnn::VkMat& src, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (src.elempack == 1)
        return src;
    auto ws = opt;
    ws.blob_vkallocator = opt.workspace_vkallocator;
    ncnn::VkMat dst;
    vkdev->convert_packing(src, dst, 1, cmd, ws);
    return dst;
}

class VaePrepQK : public ncnn::Layer
{
public:
    VaePrepQK() { one_blob_only = false; support_vulkan = true; support_packing = true; support_fp16_storage = true; support_bf16_storage = true; }
    int create_pipeline(const ncnn::Option& opt) override { pipes_ = get_vae_fused_pipelines(vkdev, opt); return pipes_ ? 0 : -1; }
    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = in[0];
        ncnn::VkMat bias = to_pack1(vkdev, in[1], cmd, opt);
        ncnn::VkMat cos_b = to_pack1(vkdev, in[2], cmd, opt);
        ncnn::VkMat sin_b = to_pack1(vkdev, in[3], cmd, opt);
        const int T = x.h * x.elempack;
        const int H = 32;
        const size_t sfp = (opt.use_fp16_storage || opt.use_bf16_storage) ? 2u : 4u;
        out[0].create(64, T, H, sfp, 1, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::VkMat> b = { x, bias, cos_b, sin_b, out[0] };
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = T; c[1].i = H; c[2].i = int(out[0].cstep); c[3].i = cos_b.w; c[4].f = 1e-5f;
        ncnn::VkMat disp; disp.w = T * 64; disp.h = H; disp.c = 1;
        cmd.record_pipeline(x.elempack == 4 ? pipes_->qk_p4.get() : pipes_->qk_p1.get(), b, c, disp);
        return 0;
    }
private:
    const VaeFusedPipelines* pipes_ = nullptr;
};

class VaePrepV : public ncnn::Layer
{
public:
    VaePrepV() { one_blob_only = false; support_vulkan = true; support_packing = true; support_fp16_storage = true; support_bf16_storage = true; }
    int create_pipeline(const ncnn::Option& opt) override { pipes_ = get_vae_fused_pipelines(vkdev, opt); return pipes_ ? 0 : -1; }
    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = in[0];
        ncnn::VkMat bias = to_pack1(vkdev, in[1], cmd, opt);
        const int T = x.h * x.elempack;
        const int H = 32;
        const size_t sfp = (opt.use_fp16_storage || opt.use_bf16_storage) ? 2u : 4u;
        out[0].create(64, T, H, sfp, 1, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::VkMat> b = { x, bias, out[0] };
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = T; c[1].i = H; c[2].i = int(out[0].cstep);
        ncnn::VkMat disp; disp.w = 64; disp.h = T; disp.c = H;
        cmd.record_pipeline(x.elempack == 4 ? pipes_->v_p4.get() : pipes_->v_p1.get(), b, c, disp);
        return 0;
    }
private:
    const VaeFusedPipelines* pipes_ = nullptr;
};

class VaeBiasScaleAdd : public ncnn::Layer
{
public:
    VaeBiasScaleAdd() { one_blob_only = false; support_vulkan = true; support_packing = true; support_fp16_storage = true; support_bf16_storage = true; }
    int create_pipeline(const ncnn::Option& opt) override { pipes_ = get_vae_fused_pipelines(vkdev, opt); return pipes_ ? 0 : -1; }
    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        ncnn::VkMat res = in[0];
        const ncnn::VkMat& x = in[1];
        if (res.elempack != x.elempack)
        {
            auto ws = opt; ws.blob_vkallocator = opt.workspace_vkallocator;
            ncnn::VkMat tmp; vkdev->convert_packing(res, tmp, x.elempack, cmd, ws); res = tmp;
        }
        ncnn::VkMat bias = to_pack1(vkdev, in[2], cmd, opt);
        ncnn::VkMat scale = to_pack1(vkdev, in[3], cmd, opt);
        out[0].create(x.w, x.h, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::VkMat> b = { res, x, bias, scale, out[0] };
        std::vector<ncnn::vk_constant_type> c(2);
        c[0].i = x.w; c[1].i = x.h;
        ncnn::VkMat disp; disp.w = x.w; disp.h = x.h; disp.c = 1;
        cmd.record_pipeline(x.elempack == 4 ? pipes_->bsa_p4.get() : pipes_->bsa_p1.get(), b, c, disp);
        return 0;
    }
private:
    const VaeFusedPipelines* pipes_ = nullptr;
};

class VaeBiasSwiGLU : public ncnn::Layer
{
public:
    VaeBiasSwiGLU() { one_blob_only = false; support_vulkan = true; support_packing = true; support_fp16_storage = true; support_bf16_storage = true; }
    int create_pipeline(const ncnn::Option& opt) override { pipes_ = get_vae_fused_pipelines(vkdev, opt); return pipes_ ? 0 : -1; }
    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const ncnn::VkMat& x = in[0];
        ncnn::VkMat bias = to_pack1(vkdev, in[1], cmd, opt);
        const int halfD = x.w / 2;
        out[0].create(halfD, x.h, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::VkMat> b = { x, bias, out[0] };
        std::vector<ncnn::vk_constant_type> c(2);
        c[0].i = halfD; c[1].i = x.h;
        ncnn::VkMat disp; disp.w = halfD; disp.h = x.h; disp.c = 1;
        cmd.record_pipeline(x.elempack == 4 ? pipes_->swi_p4.get() : pipes_->swi_p1.get(), b, c, disp);
        return 0;
    }
private:
    const VaeFusedPipelines* pipes_ = nullptr;
};
} // namespace vae_fused_detail

inline bool register_vae_fused_layers(ncnn::Net& net)
{
    return net.register_custom_layer("VaePrepQK", [](void*) -> ncnn::Layer* { return new vae_fused_detail::VaePrepQK(); }) == 0
        && net.register_custom_layer("VaePrepV", [](void*) -> ncnn::Layer* { return new vae_fused_detail::VaePrepV(); }) == 0
        && net.register_custom_layer("VaeBiasScaleAdd", [](void*) -> ncnn::Layer* { return new vae_fused_detail::VaeBiasScaleAdd(); }) == 0
        && net.register_custom_layer("VaeBiasSwiGLU", [](void*) -> ncnn::Layer* { return new vae_fused_detail::VaeBiasSwiGLU(); }) == 0;
}

// Graph fusion pass for the 36-layer H3 Video VAE decoder (zero .bin weight offset changes!).
inline void fuse_video_decoder_graph(MemoryGraph& graph)
{
    auto& nodes = graph.nodes;
    std::map<std::string, size_t> use_count;
    std::map<std::string, std::vector<size_t>> uses;
    for (size_t i = 0; i < nodes.size(); ++i)
        for (const auto& inp : nodes[i].inputs)
        {
            use_count[inp]++;
            uses[inp].push_back(i);
        }

    auto is_binop = [&](size_t idx, const char* op) -> bool
    {
        if (idx >= nodes.size() || nodes[idx].type != "BinaryOp" || nodes[idx].inputs.size() != 2) return false;
        auto it = nodes[idx].parameters.find(0);
        return (it == nodes[idx].parameters.end() ? "0" : it->second) == op;
    };

    std::vector<bool> drop(nodes.size(), false);
    std::map<size_t, MemoryNode> replace;
    int fused_qk = 0, fused_v = 0, fused_bsa = 0, fused_swi = 0;

    for (size_t i = 0; i + 5 < nodes.size(); ++i)
    {
        // Pattern A: QuantGemm -> MemoryData(bias) -> Reshape(b2) -> BinaryOp(add)
        if (nodes[i].type != "QuantGemm" || nodes[i + 1].type != "MemoryData" || nodes[i + 2].type != "Reshape"
            || !is_binop(i + 3, "0"))
            continue;
        const std::string& mm = nodes[i].outputs[0];
        const std::string& b1 = nodes[i + 1].outputs[0];
        const std::string& b2 = nodes[i + 2].outputs[0];
        const std::string& badd = nodes[i + 3].outputs[0];
        if (nodes[i + 2].inputs[0] != b1 || use_count[mm] != 1 || use_count[b1] != 1 || use_count[b2] != 1 || use_count[badd] != 1)
            continue;

        // A1: Q or K -> Reshape(64,32,0h) -> RMSNorm(64, affine=0) -> Permute(2) -> Slice(48,16) -> RotaryEmbed -> Concat
        if (i + 6 < nodes.size() && nodes[i + 4].type == "Reshape" && nodes[i + 5].type == "RMSNorm"
            && nodes[i + 6].type == "Permute" && nodes[i + 4].inputs[0] == badd && nodes[i + 5].inputs[0] == nodes[i + 4].outputs[0]
            && nodes[i + 6].inputs[0] == nodes[i + 5].outputs[0])
        {
            const std::string& perm_out = nodes[i + 6].outputs[0];
            if (use_count[perm_out] == 1)
            {
                const size_t slc_idx = uses[perm_out][0];
                if (slc_idx + 2 < nodes.size() && nodes[slc_idx].type == "Slice" && nodes[slc_idx + 1].type == "RotaryEmbed"
                    && nodes[slc_idx + 2].type == "Concat" && nodes[slc_idx].outputs.size() == 2
                    && nodes[slc_idx + 1].inputs[0] == nodes[slc_idx].outputs[0]
                    && nodes[slc_idx + 2].inputs[0] == nodes[slc_idx + 1].outputs[0]
                    && nodes[slc_idx + 2].inputs[1] == nodes[slc_idx].outputs[1])
                {
                    drop[i + 2] = drop[i + 3] = drop[i + 4] = drop[i + 5] = drop[i + 6] = true;
                    drop[slc_idx] = drop[slc_idx + 1] = drop[slc_idx + 2] = true;
                    replace[slc_idx + 2] = {
                        "VaePrepQK", nodes[i].name + "_qk",
                        { mm, b1, nodes[slc_idx + 1].inputs[1], nodes[slc_idx + 1].inputs[2] },
                        nodes[slc_idx + 2].outputs, {}, {}
                    };
                    fused_qk++;
                    continue;
                }
            }
        }

        // A2: V -> Reshape(64,32,0h) -> Permute(2)
        if (i + 5 < nodes.size() && nodes[i + 4].type == "Reshape" && nodes[i + 5].type == "Permute"
            && nodes[i + 4].inputs[0] == badd && nodes[i + 5].inputs[0] == nodes[i + 4].outputs[0])
        {
            drop[i + 2] = drop[i + 3] = drop[i + 4] = drop[i + 5] = true;
            replace[i + 5] = {
                "VaePrepV", nodes[i].name + "_v", { mm, b1 }, nodes[i + 5].outputs, {}, {}
            };
            fused_v++;
            continue;
        }

        // A3: Post-Attn / Post-FFN -> Reshape(scale) -> BinaryOp(mul) -> BinaryOp(add residual)
        if (i + 6 < nodes.size() && nodes[i + 4].type == "Reshape" && is_binop(i + 5, "2") && is_binop(i + 6, "0")
            && nodes[i + 5].inputs[0] == badd && nodes[i + 5].inputs[1] == nodes[i + 4].outputs[0]
            && nodes[i + 6].inputs[1] == nodes[i + 5].outputs[0])
        {
            drop[i + 2] = drop[i + 3] = drop[i + 4] = drop[i + 5] = drop[i + 6] = true;
            replace[i + 6] = {
                "VaeBiasScaleAdd", nodes[i].name + "_bsa",
                { nodes[i + 6].inputs[0], mm, b1, nodes[i + 4].inputs[0] },
                nodes[i + 6].outputs, {}, {}
            };
            fused_bsa++;
            continue;
        }

        // A4: FFN GateUp -> Slice(half, half) -> Swish(second) -> BinaryOp(mul)
        if (i + 6 < nodes.size() && nodes[i + 4].type == "Slice" && nodes[i + 5].type == "Swish" && is_binop(i + 6, "2")
            && nodes[i + 4].inputs[0] == badd && nodes[i + 4].outputs.size() == 2
            && nodes[i + 5].inputs[0] == nodes[i + 4].outputs[1]
            && nodes[i + 6].inputs[0] == nodes[i + 4].outputs[0]
            && nodes[i + 6].inputs[1] == nodes[i + 5].outputs[0])
        {
            drop[i + 2] = drop[i + 3] = drop[i + 4] = drop[i + 5] = drop[i + 6] = true;
            replace[i + 6] = {
                "VaeBiasSwiGLU", nodes[i].name + "_swiglu",
                { mm, b1 }, nodes[i + 6].outputs, {}, {}
            };
            fused_swi++;
            continue;
        }
    }

    if (fused_qk + fused_v + fused_bsa + fused_swi > 0)
    {
        std::vector<MemoryNode> old;
        old.swap(graph.nodes);
        graph.nodes.reserve(old.size());
        graph.producers.clear();
        auto add_node = [&](MemoryNode&& n)
        {
            const size_t idx = graph.nodes.size();
            for (const auto& o : n.outputs)
                graph.producers[o] = idx;
            graph.nodes.push_back(std::move(n));
        };
        for (size_t i = 0; i < old.size(); ++i)
        {
            auto it = replace.find(i);
            if (it != replace.end())
            {
                add_node(std::move(it->second));
                continue;
            }
            if (!drop[i])
                add_node(std::move(old[i]));
        }
        std::fprintf(stderr, "[VaeFused] fused QK=%d V=%d BSA=%d SwiGLU=%d (nodes %zu -> %zu)\n",
            fused_qk, fused_v, fused_bsa, fused_swi, old.size(), graph.nodes.size());
    }
}
} // namespace h3
