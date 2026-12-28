// SPDX-License-Identifier: Apache-2.0
#include "h3_quant_ffn.h"
#include "h3_config.h"
#include "quant_gemm.h"
#include "vk_runtime.h"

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
#include <string>
#include <vector>

namespace h3
{
namespace
{
// Fused Slice(up, gate) + Swish(gate) + Mul(up, swish(gate)) + optional SmoothQuant + per-row INT8 Quantize.
// Eliminates Slice, Swish, BinaryOp(Mul), and quant_act dispatches + ~147 MB/tile VRAM traffic!
// Input:  fc1_blob [2*FFN, count] (pack1 or pack4)
// Output: mid_i8   [count * (FFN/4)] uint32 (packed int8x4), mid_scale [count] float32.
// Local size: (256, 1, 1), Grid: (pack4 ? count/4 : count, 1, 1).
static const char* k_qffn_swiglu_quant_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifdef QFFN_PACK4
layout (binding = 0) readonly buffer fc1_blob { sfpvec4 fc1_data[]; };
#else
layout (binding = 0) readonly buffer fc1_blob { sfp fc1_data[]; };
#endif
layout (binding = 1) writeonly buffer mid_i8_blob { uint mid_i8_data[]; };
layout (binding = 2) writeonly buffer mid_scale_blob { float mid_scale_data[]; };
#ifdef QFFN_SMOOTH
layout (binding = 3) readonly buffer smooth_blob { float smooth_data[]; };
#endif

layout (push_constant) uniform parameter
{
    int count;     // number of rows in this tile
    int FFN;       // 14336 (multiple of 4)
} p;

#ifdef QFFN_PACK4
shared vec4 s_max[32]; // supports subgroup_size down to 8 (NVIDIA/AMD/Intel/Mali/Adreno)
#else
shared float s_max[32];
#endif

uint pack_i8x4(float a, float b, float c, float d, float inv_sc)
{
    int q0 = clamp(int(round(a * inv_sc)), -127, 127);
    int q1 = clamp(int(round(b * inv_sc)), -127, 127);
    int q2 = clamp(int(round(c * inv_sc)), -127, 127);
    int q3 = clamp(int(round(d * inv_sc)), -127, 127);
    return (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8) | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
}

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int wg = int(gl_WorkGroupID.x);
    const int two_ffn = p.FFN * 2;
    const int ffn_u32 = p.FFN >> 2;

#ifdef QFFN_PACK4
    const int tb = wg;
    if (tb * 4 >= p.count)
        return;
    const int row_base = tb * two_ffn;

    vec4 lmax = vec4(0.0);
    for (int d = tid; d < p.FFN; d += 256)
    {
        const vec4 u = vec4(buffer_ld4(fc1_data, row_base + d));
        const vec4 g = vec4(buffer_ld4(fc1_data, row_base + p.FFN + d));
        vec4 v = u * (g / (vec4(1.0) + exp(-g)));
#ifdef QFFN_SMOOTH
        v *= smooth_data[d];
#endif
        lmax = max(lmax, abs(v));
    }

    vec4 sm = vec4(
        subgroupMax(lmax.x),
        subgroupMax(lmax.y),
        subgroupMax(lmax.z),
        subgroupMax(lmax.w)
    );
    if (gl_SubgroupInvocationID == 0u)
        s_max[gl_SubgroupID] = sm;
    barrier();

    vec4 rmax = vec4(0.0);
    for (uint i = 0u; i < gl_NumSubgroups; ++i)
        rmax = max(rmax, s_max[i]);

    const vec4 safe_max = max(rmax, vec4(1e-6));
    const vec4 inv_sc = vec4(127.0) / safe_max;
    const int r0 = tb * 4;
    if (tid == 0)
    {
        mid_scale_data[r0 + 0] = safe_max.x * (1.0 / 127.0);
        mid_scale_data[r0 + 1] = safe_max.y * (1.0 / 127.0);
        mid_scale_data[r0 + 2] = safe_max.z * (1.0 / 127.0);
        mid_scale_data[r0 + 3] = safe_max.w * (1.0 / 127.0);
    }

    for (int d4 = tid; d4 < ffn_u32; d4 += 256)
    {
        const int d = d4 << 2;
        const vec4 u0 = vec4(buffer_ld4(fc1_data, row_base + d + 0));
        const vec4 u1 = vec4(buffer_ld4(fc1_data, row_base + d + 1));
        const vec4 u2 = vec4(buffer_ld4(fc1_data, row_base + d + 2));
        const vec4 u3 = vec4(buffer_ld4(fc1_data, row_base + d + 3));
        const vec4 g0 = vec4(buffer_ld4(fc1_data, row_base + p.FFN + d + 0));
        const vec4 g1 = vec4(buffer_ld4(fc1_data, row_base + p.FFN + d + 1));
        const vec4 g2 = vec4(buffer_ld4(fc1_data, row_base + p.FFN + d + 2));
        const vec4 g3 = vec4(buffer_ld4(fc1_data, row_base + p.FFN + d + 3));
        vec4 v0 = u0 * (g0 / (vec4(1.0) + exp(-g0)));
        vec4 v1 = u1 * (g1 / (vec4(1.0) + exp(-g1)));
        vec4 v2 = u2 * (g2 / (vec4(1.0) + exp(-g2)));
        vec4 v3 = u3 * (g3 / (vec4(1.0) + exp(-g3)));
#ifdef QFFN_SMOOTH
        v0 *= smooth_data[d + 0];
        v1 *= smooth_data[d + 1];
        v2 *= smooth_data[d + 2];
        v3 *= smooth_data[d + 3];
#endif
        mid_i8_data[(r0 + 0) * ffn_u32 + d4] = pack_i8x4(v0.x, v1.x, v2.x, v3.x, inv_sc.x);
        mid_i8_data[(r0 + 1) * ffn_u32 + d4] = pack_i8x4(v0.y, v1.y, v2.y, v3.y, inv_sc.y);
        mid_i8_data[(r0 + 2) * ffn_u32 + d4] = pack_i8x4(v0.z, v1.z, v2.z, v3.z, inv_sc.z);
        mid_i8_data[(r0 + 3) * ffn_u32 + d4] = pack_i8x4(v0.w, v1.w, v2.w, v3.w, inv_sc.w);
    }
#else
    const int r = wg;
    if (r >= p.count)
        return;
    const int row_base = r * two_ffn;

    float lmax = 0.0;
    for (int d = tid; d < p.FFN; d += 256)
    {
        const float u = float(buffer_ld1(fc1_data, row_base + d));
        const float g = float(buffer_ld1(fc1_data, row_base + p.FFN + d));
        float v = u * (g / (1.0 + exp(-g)));
#ifdef QFFN_SMOOTH
        v *= smooth_data[d];
#endif
        lmax = max(lmax, abs(v));
    }

    const float sm = subgroupMax(lmax);
    if (gl_SubgroupInvocationID == 0u)
        s_max[gl_SubgroupID] = sm;
    barrier();

    float rmax = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; ++i)
        rmax = max(rmax, s_max[i]);

    const float safe_max = max(rmax, 1e-6);
    const float inv_sc = 127.0 / safe_max;
    if (tid == 0)
        mid_scale_data[r] = safe_max * (1.0 / 127.0);

    for (int d4 = tid; d4 < ffn_u32; d4 += 256)
    {
        const int d = d4 << 2;
        float vals[4];
        for (int k = 0; k < 4; ++k)
        {
            const float u = float(buffer_ld1(fc1_data, row_base + d + k));
            const float g = float(buffer_ld1(fc1_data, row_base + p.FFN + d + k));
            float v = u * (g / (1.0 + exp(-g)));
#ifdef QFFN_SMOOTH
            v *= smooth_data[d + k];
#endif
            vals[k] = v;
        }
        mid_i8_data[r * ffn_u32 + d4] = pack_i8x4(vals[0], vals[1], vals[2], vals[3], inv_sc);
    }
#endif
}
)GLSL";

// Unfused SwiGLU -> BF16 fallback shader (used ONLY when RefRowLoRA targets fc1/fc2 or QuantGemm is SIMT).
static const char* k_qffn_swiglu_bf16_shader = R"GLSL(
#version 450

#ifdef QFFN_PACK4
layout (binding = 0) readonly buffer fc1_blob { sfpvec4 fc1_data[]; };
layout (binding = 1) writeonly buffer mid_blob { sfpvec4 mid_data[]; };
#else
layout (binding = 0) readonly buffer fc1_blob { sfp fc1_data[]; };
layout (binding = 1) writeonly buffer mid_blob { sfp mid_data[]; };
#endif

layout (push_constant) uniform parameter
{
    int H;   // count (pack1) or count/4 (pack4)
    int FFN;
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (d >= p.FFN || h >= p.H)
        return;

    const int src_row = h * (p.FFN * 2);
#ifdef QFFN_PACK4
    const vec4 u = vec4(buffer_ld4(fc1_data, src_row + d));
    const vec4 g = vec4(buffer_ld4(fc1_data, src_row + p.FFN + d));
    buffer_st4(mid_data, h * p.FFN + d, afpvec4(u * (g / (vec4(1.0) + exp(-g)))));
#else
    const float u = float(buffer_ld1(fc1_data, src_row + d));
    const float g = float(buffer_ld1(fc1_data, src_row + p.FFN + d));
    buffer_st1(mid_data, h * p.FFN + d, afp(u * (g / (1.0 + exp(-g)))));
#endif
}
)GLSL";

// Portable 2D row-slice copy shader for tiled fallback (keeps VRAM bounded on SIMT GPUs & FFN RefRowLoRA).
static const char* k_qffn_row_copy_shader = R"GLSL(
#version 450

#ifdef QFFN_PACK4
layout (binding = 0) readonly buffer src_blob { sfpvec4 src_data[]; };
layout (binding = 1) writeonly buffer dst_blob { sfpvec4 dst_data[]; };
#else
layout (binding = 0) readonly buffer src_blob { sfp src_data[]; };
layout (binding = 1) writeonly buffer dst_blob { sfp dst_data[]; };
#endif

layout (push_constant) uniform parameter
{
    int W;
    int H;        // rows to copy (in pack units)
    int src_h0;   // source starting row (in pack units)
    int dst_h0;   // destination starting row (in pack units)
} p;

void main()
{
    const int x = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (x >= p.W || h >= p.H)
        return;
#ifdef QFFN_PACK4
    buffer_st4(dst_data, (p.dst_h0 + h) * p.W + x, buffer_ld4(src_data, (p.src_h0 + h) * p.W + x));
#else
    buffer_st1(dst_data, (p.dst_h0 + h) * p.W + x, buffer_ld1(src_data, (p.src_h0 + h) * p.W + x));
#endif
}
)GLSL";

int compile_qffn_pipeline(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt,
    const char* src, bool pack4, bool smooth, int lx, int ly, ncnn::Pipeline*& out_pipe)
{
    char key_buf[128];
    std::snprintf(key_buf, sizeof(key_buf), "qffn:%p|%d|%d|%d|%d|%d|%d|%d|%d",
        (const void*)src, int(pack4), int(smooth),
        int(opt.use_bf16_storage), int(opt.use_bf16_packed),
        int(opt.use_fp16_storage), int(opt.use_fp16_packed), lx, ly);
    const std::string key(key_buf);
    if (auto* cached = vk_pipeline_cache_find(vkdev, key))
    {
        out_pipe = cached;
        return 0;
    }

    std::string code(src);
    std::string defs;
    if (pack4) defs += "#define QFFN_PACK4 1\n";
    if (smooth) defs += "#define QFFN_SMOOTH 1\n";
    if (!defs.empty())
    {
        const auto pos = code.find("#version 450\n");
        if (pos == std::string::npos)
            return -1;
        code.insert(pos + std::strlen("#version 450\n"), defs);
    }

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(code.c_str(), opt, spirv) != 0)
        return -1;

    auto pipe = std::make_unique<ncnn::Pipeline>(vkdev);
    pipe->set_local_size_xyz(lx, ly, 1);
    if (pipe->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
        return -1;

    out_pipe = vk_pipeline_cache_store(vkdev, key, std::move(pipe));
    return 0;
}

class H3QuantFFN : public ncnn::Layer
{
public:
    explicit H3QuantFFN(ncnn::Net* net)
        : net_(net)
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        fc1_idx_ = pd.get(0, -1);
        fc2_idx_ = pd.get(1, -1);
        ffn_width_ = pd.get(2, kDiTFfnWidth);
        hidden_width_ = pd.get(3, kDiTWidth);
        if (fc1_idx_ < 0 || fc2_idx_ < 0 || ffn_width_ <= 0 || hidden_width_ <= 0)
            return -1;
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev || !net_)
            return -1;
        const auto& layers = net_->layers();
        const int nlayers = static_cast<int>(layers.size());
        if (fc1_idx_ >= nlayers || fc2_idx_ >= nlayers)
            return -1;
        if (layers[fc1_idx_]->type != "QuantGemm" || layers[fc2_idx_]->type != "QuantGemm")
            return -1;
        fc1_ = static_cast<const qwenimage::QuantGemm*>(layers[fc1_idx_]);
        fc2_ = static_cast<const qwenimage::QuantGemm*>(layers[fc2_idx_]);

        if (compile_qffn_pipeline(vkdev, opt, k_qffn_swiglu_bf16_shader, false, false, 64, 4, pipe_swiglu_bf16_p1_) != 0)
            return -1;
        if (compile_qffn_pipeline(vkdev, opt, k_qffn_swiglu_bf16_shader, true, false, 64, 4, pipe_swiglu_bf16_p4_) != 0)
            return -1;
        if (compile_qffn_pipeline(vkdev, opt, k_qffn_row_copy_shader, false, false, 64, 4, pipe_copy_p1_) != 0)
            return -1;
        if (compile_qffn_pipeline(vkdev, opt, k_qffn_row_copy_shader, true, false, 64, 4, pipe_copy_p4_) != 0)
            return -1;

        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        const bool can_fused_quant = fc1_->supports_quant_ffn() && fc2_->supports_quant_ffn()
            && (vkdev->info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
            && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeWorkGroupSize[0] >= 256;
        if (can_fused_quant)
        {
            const bool fc2_smooth = fc2_->has_smooth();
            if (compile_qffn_pipeline(vkdev, opt, k_qffn_swiglu_quant_shader, false, fc2_smooth, 256, 1, pipe_swiglu_q_p1_) != 0
                || compile_qffn_pipeline(vkdev, opt, k_qffn_swiglu_quant_shader, true, fc2_smooth, 256, 1, pipe_swiglu_q_p4_) != 0)
            {
                pipe_swiglu_q_p1_ = nullptr;
                pipe_swiglu_q_p4_ = nullptr;
            }
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        pipe_swiglu_q_p1_ = nullptr;
        pipe_swiglu_q_p4_ = nullptr;
        pipe_swiglu_bf16_p1_ = nullptr;
        pipe_swiglu_bf16_p4_ = nullptr;
        pipe_copy_p1_ = nullptr;
        pipe_copy_p4_ = nullptr;
        return 0;
    }

    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (bottom_blob.empty() || bottom_blob.dims != 2 || bottom_blob.w != hidden_width_ || !fc1_ || !fc2_)
            return -1;
        const int elempack = bottom_blob.elempack;
        if (elempack != 1 && elempack != 4)
            return -1;
        const int T = bottom_blob.h * elempack;

        // If a row-patch hook (e.g. RefRowLoRA) targets fc1 or fc2, or if QuantGemm is on SIMT fallback, run clean tiled fallback
        const auto* hook = qwenimage::QuantGemmRowPatchHook::current();
        const bool hook_on_ffn = hook && (hook->targets(fc1_->name) || hook->targets(fc2_->name));
        const bool use_fast = fc1_->supports_quant_ffn() && fc2_->supports_quant_ffn()
            && pipe_swiglu_q_p1_ != nullptr && pipe_swiglu_q_p4_ != nullptr && !hook_on_ffn;

        if (!use_fast)
        {
            const ncnn::Pipeline* sp = (elempack == 4) ? pipe_swiglu_bf16_p4_ : pipe_swiglu_bf16_p1_;
            const int fb_tile = 1024; // multiple of 64 (and 4); keeps fallback scratch <= shape_memory budget
            if (T <= fb_tile)
            {
                ncnn::Option tile_opt = opt;
                tile_opt.blob_vkallocator = opt.workspace_vkallocator;
                ncnn::VkMat fc1_out, mid_bf16;
                if (fc1_->forward(bottom_blob, fc1_out, cmd, tile_opt) != 0)
                    return -1;
                mid_bf16.create(ffn_width_, bottom_blob.h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
                if (mid_bf16.empty())
                    return -100;
                std::vector<ncnn::vk_constant_type> c(2);
                c[0].i = bottom_blob.h;
                c[1].i = ffn_width_;
                ncnn::VkMat disp;
                disp.w = ffn_width_;
                disp.h = bottom_blob.h;
                disp.c = 1;
                cmd.record_pipeline(sp, { fc1_out, mid_bf16 }, c, disp);
                return fc2_->forward(mid_bf16, top_blob, cmd, opt);
            }

            top_blob.create(hidden_width_, bottom_blob.h, bottom_blob.elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;
            const int max_h = fb_tile / elempack;
            // Allocate tile scratch ONCE outside the loop so all tiles share the exact same VkBufferMemory*
            // (prevents VkBlobAllocator fastFree/re-slice aliasing without barriers inside one VkCompute!).
            ncnn::VkMat tile_in_buf, fc1_out_buf, mid_bf16_buf, tile_out_buf;
            tile_in_buf.create(hidden_width_, max_h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
            fc1_out_buf.create(2 * ffn_width_, max_h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
            mid_bf16_buf.create(ffn_width_, max_h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
            tile_out_buf.create(hidden_width_, max_h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
            if (tile_in_buf.empty() || fc1_out_buf.empty() || mid_bf16_buf.empty() || tile_out_buf.empty())
                return -100;

            ncnn::Option tile_opt = opt;
            tile_opt.blob_vkallocator = opt.workspace_vkallocator;
            const ncnn::Pipeline* cp = (elempack == 4) ? pipe_copy_p4_ : pipe_copy_p1_;
            for (int row0 = 0; row0 < T; row0 += fb_tile)
            {
                const int count = std::min(fb_tile, T - row0);
                const int h_cnt = count / elempack;
                const int h0 = row0 / elempack;

                ncnn::VkMat tile_in = tile_in_buf;   tile_in.h = h_cnt;
                ncnn::VkMat fc1_out = fc1_out_buf;   fc1_out.h = h_cnt;
                ncnn::VkMat mid_bf16 = mid_bf16_buf; mid_bf16.h = h_cnt;
                ncnn::VkMat tile_out = tile_out_buf; tile_out.h = h_cnt;
                {
                    std::vector<ncnn::vk_constant_type> c(4);
                    c[0].i = hidden_width_;
                    c[1].i = h_cnt;
                    c[2].i = h0;
                    c[3].i = 0;
                    ncnn::VkMat disp;
                    disp.w = hidden_width_;
                    disp.h = h_cnt;
                    disp.c = 1;
                    cmd.record_pipeline(cp, { bottom_blob, tile_in }, c, disp);
                }

                // Remap any active QuantGemm row-patch hook to this tile's local row range [0 .. count)
                const int ov_begin = (hook && hook->active()) ? std::max(row0, hook->row_start) : 0;
                const int ov_end = (hook && hook->active()) ? std::min(row0 + count, hook->row_start + hook->row_count) : 0;
                const int tile_row_start = (ov_end > ov_begin) ? (ov_begin - row0) : 0;
                const int tile_row_count = (ov_end > ov_begin) ? (ov_end - ov_begin) : 0;
                qwenimage::QuantGemmRowPatchHook tile_hook_scope(
                    tile_row_count > 0 ? hook->has_layer : nullptr,
                    tile_row_count > 0 ? hook->apply_vk : nullptr,
                    tile_row_count > 0 ? hook->ctx : nullptr,
                    tile_row_start, tile_row_count);

                if (fc1_->forward(tile_in, fc1_out, cmd, tile_opt) != 0)
                    return -1;
                {
                    std::vector<ncnn::vk_constant_type> c(2);
                    c[0].i = h_cnt;
                    c[1].i = ffn_width_;
                    ncnn::VkMat disp;
                    disp.w = ffn_width_;
                    disp.h = h_cnt;
                    disp.c = 1;
                    cmd.record_pipeline(sp, { fc1_out, mid_bf16 }, c, disp);
                }
                if (fc2_->forward(mid_bf16, tile_out, cmd, tile_opt) != 0)
                    return -1;
                {
                    std::vector<ncnn::vk_constant_type> c(4);
                    c[0].i = hidden_width_;
                    c[1].i = h_cnt;
                    c[2].i = 0;
                    c[3].i = h0;
                    ncnn::VkMat disp;
                    disp.w = hidden_width_;
                    disp.h = h_cnt;
                    disp.c = 1;
                    cmd.record_pipeline(cp, { tile_out, top_blob }, c, disp);
                }
            }
            return 0;
        }

        // Allocate final output [hidden_width_, T / elempack, elempack]
        top_blob.create(hidden_width_, bottom_blob.h, bottom_blob.elemsize, elempack, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        // 1. Quantize entire input x [hidden_width_, T] ONCE across all tiles
        ncnn::VkMat x_i8, x_scale;
        if (fc1_->quantize_activation(bottom_blob, x_i8, x_scale, cmd, opt) != 0)
            return -1;

        const int tile_rows = choose_quant_ffn_tile_rows(T);
        const int max_tile = std::min(tile_rows, T);
        const int max_h = max_tile / elempack;

        // 2. Reusable tile scratch: ONLY fc1_out [2*FFN, max_tile] + mid_i8 [FFN/4, max_tile] + mid_scale [max_tile]
        ncnn::VkMat fc1_out, mid_i8, mid_scale;
        fc1_out.create(2 * ffn_width_, max_h, bottom_blob.elemsize, elempack, opt.workspace_vkallocator);
        mid_i8.create(max_tile * (ffn_width_ / 4), size_t(4), 1, opt.workspace_vkallocator);
        mid_scale.create(max_tile, size_t(4), 1, opt.workspace_vkallocator);
        if (fc1_out.empty() || mid_i8.empty() || mid_scale.empty())
            return -100;

        const ncnn::Pipeline* swiglu_q_pipe = (elempack == 4) ? pipe_swiglu_q_p4_ : pipe_swiglu_q_p1_;
        const bool fc2_smooth = fc2_->has_smooth();

        // Retain paged fc1/fc2 weights once across row tiles to avoid redundant PCIe uploads.
        qwenimage::QuantGemm::RetainedWeights rw_fc1, rw_fc2;
        const bool retain_ffn = (tile_rows < T);
        if (retain_ffn)
        {
            fc1_->retain_weights(rw_fc1, cmd, opt);
            fc2_->retain_weights(rw_fc2, cmd, opt);
        }

        for (int row0 = 0; row0 < T; row0 += tile_rows)
        {
            const int count = std::min(tile_rows, T - row0);

            // 2a. fc1 on rows [row0, row0+count) -> fc1_out [2*FFN, count]
            if (fc1_->forward_row_slice_quantized(x_i8, x_scale, fc1_out, count, elempack, row0, 0, cmd, opt,
                    retain_ffn ? &rw_fc1 : nullptr) != 0)
                return -1;

            // 2b. Fused Slice + Swish + Mul + SmoothQuant + INT8 Quantize -> mid_i8, mid_scale
            {
                std::vector<ncnn::VkMat> b(fc2_smooth ? 4 : 3);
                b[0] = fc1_out;
                b[1] = mid_i8;
                b[2] = mid_scale;
                if (fc2_smooth)
                    b[3] = (retain_ffn && !rw_fc2.smooth_inv_s.empty()) ? rw_fc2.smooth_inv_s : fc2_->smooth_inv_s_vk();
                std::vector<ncnn::vk_constant_type> c(2);
                c[0].i = count;
                c[1].i = ffn_width_;
                ncnn::VkMat disp;
                disp.w = ((elempack == 4) ? (count >> 2) : count) * 256;
                disp.h = 1;
                disp.c = 1;
                cmd.record_pipeline(swiglu_q_pipe, b, c, disp);
            }

            // 2c. fc2 directly into top_blob at row offset row0 (ZERO clone!)
            if (fc2_->forward_row_slice_quantized(mid_i8, mid_scale, top_blob, count, elempack, 0, row0, cmd, opt,
                    retain_ffn ? &rw_fc2 : nullptr) != 0)
                return -1;
        }
        return 0;
    }

private:
    ncnn::Net* net_ = nullptr;
    int fc1_idx_ = -1;
    int fc2_idx_ = -1;
    int ffn_width_ = kDiTFfnWidth;
    int hidden_width_ = kDiTWidth;

    const qwenimage::QuantGemm* fc1_ = nullptr;
    const qwenimage::QuantGemm* fc2_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_q_p1_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_q_p4_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_bf16_p1_ = nullptr;
    ncnn::Pipeline* pipe_swiglu_bf16_p4_ = nullptr;
    ncnn::Pipeline* pipe_copy_p1_ = nullptr;
    ncnn::Pipeline* pipe_copy_p4_ = nullptr;
};

ncnn::Layer* create_h3_quant_ffn(void* net)
{
    return new H3QuantFFN(static_cast<ncnn::Net*>(net));
}
} // namespace

bool register_h3_quant_ffn(ncnn::Net& net)
{
    return net.register_custom_layer("H3QuantFFN", create_h3_quant_ffn, nullptr, &net) == 0;
}
} // namespace h3
