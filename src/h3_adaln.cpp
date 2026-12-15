// SPDX-License-Identifier: Apache-2.0
#include "h3_adaln.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3
{
namespace
{
// Fused AdaLN Affine: out[t, d] = x[t, d] * (1.0 + sum_k sel[t,k]*raw[k, (slot+1)*D + d])
//                               + sum_k sel[t,k]*raw[k, slot*D + d]
static const char* k_adaln_affine_shader = R"GLSL(
#version 450

#ifdef ADALN_PACK4
layout (binding = 0) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfpvec4 out_data[]; };
#else
layout (binding = 0) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 3) writeonly buffer out_blob { sfp out_data[]; };
#endif
layout (binding = 1) readonly buffer sel_blob { sfp sel_data[]; };
layout (binding = 2) readonly buffer raw_blob { sfp raw_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int H;      // number of pack-rows (T for pack1, T/4 for pack4)
    int K;      // selector width (3 * times)
    int raw_w;  // 6 * D
    int slot;   // 0 (attn) or 3 (ffn)
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (d >= p.D || h >= p.H)
        return;

    const int shift_off = p.slot * p.D + d;
    const int scale_off = (p.slot + 1) * p.D + d;

#ifdef ADALN_PACK4
    const vec4 xv = vec4(buffer_ld4(x_data, h * p.D + d));
    vec4 ov;
    for (int lane = 0; lane < 4; ++lane)
    {
        const int t = h * 4 + lane;
        float sh = 0.0;
        float sc = 1.0;
        const int sel_base = t * p.K;
        for (int k = 0; k < p.K; ++k)
        {
            const float w = float(buffer_ld1(sel_data, sel_base + k));
            if (w != 0.0)
            {
                const int rb = k * p.raw_w;
                sh += w * float(buffer_ld1(raw_data, rb + shift_off));
                sc += w * float(buffer_ld1(raw_data, rb + scale_off));
            }
        }
        ov[lane] = xv[lane] * sc + sh;
    }
    buffer_st4(out_data, h * p.D + d, ov);
#else
    const float xv = float(buffer_ld1(x_data, h * p.D + d));
    float sh = 0.0;
    float sc = 1.0;
    const int sel_base = h * p.K;
    for (int k = 0; k < p.K; ++k)
    {
        const float w = float(buffer_ld1(sel_data, sel_base + k));
        if (w != 0.0)
        {
            const int rb = k * p.raw_w;
            sh += w * float(buffer_ld1(raw_data, rb + shift_off));
            sc += w * float(buffer_ld1(raw_data, rb + scale_off));
        }
    }
    buffer_st1(out_data, h * p.D + d, xv * sc + sh);
#endif
}
)GLSL";

// Fused AdaLN Gate + Residual Add: out[t, d] = res[t, d] + x[t, d] * sum_k sel[t,k]*raw[k, slot*D + d]
static const char* k_adaln_gate_shader = R"GLSL(
#version 450

#ifdef ADALN_PACK4
layout (binding = 0) readonly buffer res_blob { sfpvec4 res_data[]; };
layout (binding = 1) readonly buffer x_blob { sfpvec4 x_data[]; };
layout (binding = 4) writeonly buffer out_blob { sfpvec4 out_data[]; };
#else
layout (binding = 0) readonly buffer res_blob { sfp res_data[]; };
layout (binding = 1) readonly buffer x_blob { sfp x_data[]; };
layout (binding = 4) writeonly buffer out_blob { sfp out_data[]; };
#endif
layout (binding = 2) readonly buffer sel_blob { sfp sel_data[]; };
layout (binding = 3) readonly buffer raw_blob { sfp raw_data[]; };

layout (push_constant) uniform parameter
{
    int D;
    int H;      // number of pack-rows (T for pack1, T/4 for pack4)
    int K;      // selector width (3 * times)
    int raw_w;  // 6 * D
    int slot;   // 2 (attn gate) or 5 (ffn gate)
} p;

void main()
{
    const int d = int(gl_GlobalInvocationID.x);
    const int h = int(gl_GlobalInvocationID.y);
    if (d >= p.D || h >= p.H)
        return;

    const int gate_off = p.slot * p.D + d;

#ifdef ADALN_PACK4
    const vec4 rv = vec4(buffer_ld4(res_data, h * p.D + d));
    const vec4 xv = vec4(buffer_ld4(x_data, h * p.D + d));
    vec4 ov;
    for (int lane = 0; lane < 4; ++lane)
    {
        const int t = h * 4 + lane;
        float g = 0.0;
        const int sel_base = t * p.K;
        for (int k = 0; k < p.K; ++k)
        {
            const float w = float(buffer_ld1(sel_data, sel_base + k));
            if (w != 0.0)
                g += w * float(buffer_ld1(raw_data, k * p.raw_w + gate_off));
        }
        ov[lane] = rv[lane] + xv[lane] * g;
    }
    buffer_st4(out_data, h * p.D + d, ov);
#else
    const float rv = float(buffer_ld1(res_data, h * p.D + d));
    const float xv = float(buffer_ld1(x_data, h * p.D + d));
    float g = 0.0;
    const int sel_base = h * p.K;
    for (int k = 0; k < p.K; ++k)
    {
        const float w = float(buffer_ld1(sel_data, sel_base + k));
        if (w != 0.0)
            g += w * float(buffer_ld1(raw_data, k * p.raw_w + gate_off));
    }
    buffer_st1(out_data, h * p.D + d, rv + xv * g);
#endif
}
)GLSL";

struct AdaLNPipelines
{
    std::unique_ptr<ncnn::Pipeline> affine_p1;
    std::unique_ptr<ncnn::Pipeline> affine_p4;
    std::unique_ptr<ncnn::Pipeline> gate_p1;
    std::unique_ptr<ncnn::Pipeline> gate_p4;
};

std::mutex g_adaln_mutex;
std::unordered_map<uint64_t, AdaLNPipelines> g_adaln_cache;

uint64_t pipeline_key(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    uint64_t key = reinterpret_cast<uintptr_t>(vkdev);
    key ^= uint64_t(opt.use_fp16_storage ? 1 : 0) << 1;
    key ^= uint64_t(opt.use_bf16_storage ? 1 : 0) << 2;
    key ^= uint64_t(opt.use_fp16_arithmetic ? 1 : 0) << 3;
    return key;
}

std::unique_ptr<ncnn::Pipeline> compile_adaln_pipeline(
    const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt, const char* src, bool pack4, const char* name)
{
    std::string code(src);
    if (pack4)
    {
        const size_t pos = code.find("#version 450");
        if (pos != std::string::npos)
            code.insert(pos + 12, "\n#define ADALN_PACK4 1");
    }
    auto p = std::make_unique<ncnn::Pipeline>(vkdev);
    p->set_local_size_xyz(64, 4, 1);
    std::vector<ncnn::vk_specialization_type> specs;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(code.c_str(), int(code.size()), opt, spirv) != 0)
    {
        std::fprintf(stderr, "[H3AdaLN] failed to compile shader %s\n", name);
        return nullptr;
    }
    if (p->create(spirv.data(), spirv.size() * 4, specs) != 0)
    {
        std::fprintf(stderr, "[H3AdaLN] failed to create pipeline %s\n", name);
        return nullptr;
    }
    return p;
}

const AdaLNPipelines* get_adaln_pipelines(const ncnn::VulkanDevice* vkdev, const ncnn::Option& opt)
{
    std::lock_guard<std::mutex> lock(g_adaln_mutex);
    const uint64_t key = pipeline_key(vkdev, opt);
    auto it = g_adaln_cache.find(key);
    if (it != g_adaln_cache.end())
        return &it->second;

    AdaLNPipelines pipes;
    pipes.affine_p1 = compile_adaln_pipeline(vkdev, opt, k_adaln_affine_shader, false, "adaln_affine_p1");
    pipes.affine_p4 = compile_adaln_pipeline(vkdev, opt, k_adaln_affine_shader, true, "adaln_affine_p4");
    pipes.gate_p1 = compile_adaln_pipeline(vkdev, opt, k_adaln_gate_shader, false, "adaln_gate_p1");
    pipes.gate_p4 = compile_adaln_pipeline(vkdev, opt, k_adaln_gate_shader, true, "adaln_gate_p4");
    if (!pipes.affine_p1 || !pipes.affine_p4 || !pipes.gate_p1 || !pipes.gate_p4)
        return nullptr;
    auto [ins, _] = g_adaln_cache.emplace(key, std::move(pipes));
    return &ins->second;
}

class H3AdaLNAffine : public ncnn::Layer
{
public:
    H3AdaLNAffine()
    {
        one_blob_only = false;
        support_vulkan = true;
        support_packing = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        slot_ = pd.get(0, 0);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& x = bottom_blobs[0];
        const ncnn::Mat& sel = bottom_blobs[1];
        const ncnn::Mat& raw = bottom_blobs[2];
        const int D = x.w;
        const int T = x.h;
        const int K = sel.w;
        ncnn::Mat& out = top_blobs[0];
        out.create(D, T, size_t(4), opt.blob_allocator);
        if (out.empty())
            return -100;
        for (int t = 0; t < T; ++t)
        {
            const float* xr = x.row(t);
            const float* sr = sel.row(t);
            float* orow = out.row(t);
            for (int d = 0; d < D; ++d)
            {
                float sh = 0.f, sc = 1.f;
                for (int k = 0; k < K; ++k)
                {
                    const float w = sr[k];
                    if (w != 0.f)
                    {
                        const float* rr = raw.row(k);
                        sh += w * rr[slot_ * D + d];
                        sc += w * rr[(slot_ + 1) * D + d];
                    }
                }
                orow[d] = xr[d] * sc + sh;
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipes_ = get_adaln_pipelines(vkdev, opt);
        return pipes_ ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (!pipes_)
            return -1;
        const ncnn::VkMat& x = bottom_blobs[0];
        ncnn::VkMat sel = bottom_blobs[1];
        ncnn::VkMat raw = bottom_blobs[2];
        auto ws_opt = opt;
        ws_opt.blob_vkallocator = opt.workspace_vkallocator;
        if (sel.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(sel, tmp, 1, cmd, ws_opt);
            sel = tmp;
        }
        if (raw.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(raw, tmp, 1, cmd, ws_opt);
            raw = tmp;
        }
        const int elempack = x.elempack;
        const int D = x.w;
        const int H = x.h;
        ncnn::VkMat& out = top_blobs[0];
        out.create(D, H, x.elemsize, elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings = { x, sel, raw, out };
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = D;
        c[1].i = H;
        c[2].i = sel.w;
        c[3].i = raw.w;
        c[4].i = slot_;
        ncnn::VkMat disp;
        disp.w = D;
        disp.h = H;
        disp.c = 1;
        cmd.record_pipeline(elempack == 4 ? pipes_->affine_p4.get() : pipes_->affine_p1.get(), bindings, c, disp);
        return 0;
    }
#endif

private:
    int slot_ = 0;
#if NCNN_VULKAN
    const AdaLNPipelines* pipes_ = nullptr;
#endif
};

class H3AdaLNGate : public ncnn::Layer
{
public:
    H3AdaLNGate()
    {
        one_blob_only = false;
        support_vulkan = true;
        support_packing = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        slot_ = pd.get(0, 2);
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override
    {
        const ncnn::Mat& res = bottom_blobs[0];
        const ncnn::Mat& x = bottom_blobs[1];
        const ncnn::Mat& sel = bottom_blobs[2];
        const ncnn::Mat& raw = bottom_blobs[3];
        const int D = x.w;
        const int T = x.h;
        const int K = sel.w;
        ncnn::Mat& out = top_blobs[0];
        out.create(D, T, size_t(4), opt.blob_allocator);
        if (out.empty())
            return -100;
        for (int t = 0; t < T; ++t)
        {
            const float* resr = res.row(t);
            const float* xr = x.row(t);
            const float* sr = sel.row(t);
            float* orow = out.row(t);
            for (int d = 0; d < D; ++d)
            {
                float g = 0.f;
                for (int k = 0; k < K; ++k)
                {
                    const float w = sr[k];
                    if (w != 0.f)
                        g += w * raw.row(k)[slot_ * D + d];
                }
                orow[d] = resr[d] + xr[d] * g;
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        pipes_ = get_adaln_pipelines(vkdev, opt);
        return pipes_ ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (!pipes_)
            return -1;
        ncnn::VkMat res = bottom_blobs[0];
        ncnn::VkMat x = bottom_blobs[1];
        ncnn::VkMat sel = bottom_blobs[2];
        ncnn::VkMat raw = bottom_blobs[3];
        auto ws_opt = opt;
        ws_opt.blob_vkallocator = opt.workspace_vkallocator;
        if (res.elempack != x.elempack)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(res, tmp, x.elempack, cmd, ws_opt);
            res = tmp;
        }
        if (sel.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(sel, tmp, 1, cmd, ws_opt);
            sel = tmp;
        }
        if (raw.elempack != 1)
        {
            ncnn::VkMat tmp;
            vkdev->convert_packing(raw, tmp, 1, cmd, ws_opt);
            raw = tmp;
        }
        const int elempack = x.elempack;
        const int D = x.w;
        const int H = x.h;
        ncnn::VkMat& out = top_blobs[0];
        out.create(D, H, x.elemsize, elempack, opt.blob_vkallocator);
        if (out.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings = { res, x, sel, raw, out };
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = D;
        c[1].i = H;
        c[2].i = sel.w;
        c[3].i = raw.w;
        c[4].i = slot_;
        ncnn::VkMat disp;
        disp.w = D;
        disp.h = H;
        disp.c = 1;
        cmd.record_pipeline(elempack == 4 ? pipes_->gate_p4.get() : pipes_->gate_p1.get(), bindings, c, disp);
        return 0;
    }
#endif

private:
    int slot_ = 2;
#if NCNN_VULKAN
    const AdaLNPipelines* pipes_ = nullptr;
#endif
};

ncnn::Layer* create_adaln_affine(void*) { return new H3AdaLNAffine(); }
ncnn::Layer* create_adaln_gate(void*) { return new H3AdaLNGate(); }
} // namespace

bool register_h3_adaln(ncnn::Net& net)
{
    return net.register_custom_layer("H3AdaLNAffine", create_adaln_affine, nullptr, nullptr) == 0
        && net.register_custom_layer("H3AdaLNGate", create_adaln_gate, nullptr, nullptr) == 0;
}

void clear_h3_adaln_pipeline_cache()
{
    std::lock_guard<std::mutex> lock(g_adaln_mutex);
    g_adaln_cache.clear();
}
} // namespace h3
