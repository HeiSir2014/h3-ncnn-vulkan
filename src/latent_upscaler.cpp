// SPDX-License-Identifier: Apache-2.0
#include "latent_upscaler.h"
#include "vae_tiles.h"

#include <command.h>
#include <layer.h>
#include <modelbin.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <chrono>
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
#if NCNN_VULKAN
static const char k_temporal_dwconv3d_shader[] = R"glsl(
#version 450

#ifdef TDW_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
layout(binding = 2) readonly buffer weight_blob { vec4 weight_data[]; };
layout(binding = 3) readonly buffer bias_blob { vec4 bias_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };
layout(binding = 2) readonly buffer weight_blob { float weight_data[]; };
layout(binding = 3) readonly buffer bias_blob { float bias_data[]; };
#endif

layout(push_constant) uniform parameter
{
    int w;
    int h;
    int d;
    int c;
    int cstep;
    int outcstep;
    int kd;
    int pad_d;
} p;

void main()
{
    const int x = int(gl_GlobalInvocationID.x);
    const int yz = int(gl_GlobalInvocationID.y);
    const int ci = int(gl_GlobalInvocationID.z);
    if (x >= p.w || yz >= p.h * p.d || ci >= p.c)
        return;

    const int z = yz / p.h;
    const int y = yz - z * p.h;
    const int base_c = ci * p.cstep;
    const int xy = y * p.w + x;
    const int hw = p.h * p.w;

#ifdef TDW_PACK4
    vec4 sum = bias_data[ci];
    for (int k = 0; k < p.kd; k++)
    {
        const int iz = z + k - p.pad_d;
        if (iz >= 0 && iz < p.d)
        {
            const vec4 v = vec4(buffer_ld4(bottom_blob_data, base_c + iz * hw + xy));
            sum += v * weight_data[ci * p.kd + k];
        }
    }
    buffer_st4(top_blob_data, ci * p.outcstep + z * hw + xy, afpvec4(sum));
#else
    float sum = bias_data[ci];
    for (int k = 0; k < p.kd; k++)
    {
        const int iz = z + k - p.pad_d;
        if (iz >= 0 && iz < p.d)
        {
            const float v = float(buffer_ld1(bottom_blob_data, base_c + iz * hw + xy));
            sum += v * weight_data[ci * p.kd + k];
        }
    }
    buffer_st1(top_blob_data, ci * p.outcstep + z * hw + xy, afp(sum));
#endif
}
)glsl";
#endif

class TemporalDWConv3D : public ncnn::Layer
{
public:
    TemporalDWConv3D()
    {
        one_blob_only = true;
        support_inplace = false;
        support_packing = false;
        support_bf16_storage = true;
        support_fp16_storage = true;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        channels_ = pd.get(0, 0);
        kd_ = pd.get(1, 5);
        pad_d_ = pd.get(2, kd_ / 2);
        return (channels_ > 0 && kd_ > 0) ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        weight_ = mb.load(channels_ * kd_, 1);
        bias_ = mb.load(channels_, 1);
        if (weight_.empty() || bias_.empty())
            return -100;
        return 0;
    }

    int forward(const ncnn::Mat& bottom, ncnn::Mat& top, const ncnn::Option& opt) const override
    {
        if (bottom.dims != 4 || bottom.c != channels_)
            return -1;
        top.create(bottom.w, bottom.h, bottom.d, bottom.c, bottom.elemsize, bottom.elempack, opt.blob_allocator);
        if (top.empty())
            return -100;
        const float* wptr = weight_;
        const float* bptr = bias_;
        const int hw = bottom.w * bottom.h;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int c = 0; c < channels_; c++)
        {
            const float* wc = wptr + c * kd_;
            const float bc = bptr[c];
            for (int z = 0; z < bottom.d; z++)
            {
                float* dst = top.channel(c).depth(z);
                std::fill_n(dst, hw, bc);
                for (int k = 0; k < kd_; k++)
                {
                    const int iz = z + k - pad_d_;
                    if (iz < 0 || iz >= bottom.d)
                        continue;
                    const float wk = wc[k];
                    const float* src = bottom.channel(c).depth(iz);
                    for (int i = 0; i < hw; i++)
                        dst[i] += src[i] * wk;
                }
            }
        }
        return 0;
    }

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!opt.use_vulkan_compute)
            return 0;
        delete pipe1_;
        pipe1_ = nullptr;
        delete pipe4_;
        pipe4_ = nullptr;

        auto build = [&](bool pack4, ncnn::Pipeline*& out) -> int
        {
            std::string src(k_temporal_dwconv3d_shader);
            if (pack4)
            {
                const auto pos = src.find("#version 450\n");
                src.insert(pos + std::strlen("#version 450\n"), "#define TDW_PACK4 1\n");
            }
            std::vector<uint32_t> spirv;
            int ret = ncnn::compile_spirv_module(src.c_str(), opt, spirv);
            if (ret != 0)
                return ret;
            auto* p = new ncnn::Pipeline(vkdev);
            p->set_local_size_xyz(8, 8, 1);
            ret = p->create(spirv.data(), spirv.size() * sizeof(uint32_t), {});
            if (ret != 0)
            {
                delete p;
                return ret;
            }
            out = p;
            return 0;
        };

        int ret = build(false, pipe1_);
        if (ret != 0)
            return ret;
        if (opt.use_packing_layout && (channels_ % 4) == 0)
        {
            ret = build(true, pipe4_);
            if (ret != 0)
                return ret;
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipe1_;
        pipe1_ = nullptr;
        delete pipe4_;
        pipe4_ = nullptr;
        weight_vk_.release();
        bias_vk_.release();
        weight_vk4_.release();
        bias_vk4_.release();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        ncnn::Option raw = opt;
        raw.use_bf16_storage = false;
        raw.use_bf16_packed = false;
        raw.use_fp16_storage = false;
        raw.use_fp16_packed = false;
        raw.use_packing_layout = false;

        cmd.record_upload(weight_, weight_vk_, raw);
        cmd.record_upload(bias_, bias_vk_, raw);
        if ((channels_ % 4) == 0)
        {
            const int c4 = channels_ / 4;
            ncnn::Mat w4(kd_ * c4 * 4);
            ncnn::Mat b4(channels_);
            const float* wp = weight_;
            const float* bp = bias_;
            float* w4p = w4;
            float* b4p = b4;
            for (int ci = 0; ci < c4; ci++)
            {
                for (int k = 0; k < kd_; k++)
                {
                    for (int l = 0; l < 4; l++)
                        w4p[(ci * kd_ + k) * 4 + l] = wp[(ci * 4 + l) * kd_ + k];
                }
                for (int l = 0; l < 4; l++)
                    b4p[ci * 4 + l] = bp[ci * 4 + l];
            }
            cmd.record_upload(w4, weight_vk4_, raw);
            cmd.record_upload(b4, bias_vk4_, raw);
        }
        if (opt.lightmode)
        {
            weight_.release();
            bias_.release();
        }
        return 0;
    }

    int forward(const ncnn::VkMat& bottom, ncnn::VkMat& top, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const int ep = bottom.elempack;
        if (bottom.dims != 4 || (ep != 1 && ep != 4))
            return -1;
        const ncnn::Pipeline* pipe = (ep == 4) ? pipe4_ : pipe1_;
        if (!pipe)
            return -1;
        top.create(bottom.w, bottom.h, bottom.d, bottom.c, bottom.elemsize, ep, opt.blob_vkallocator);
        if (top.empty())
            return -100;

        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = bottom;
        bindings[1] = top;
        bindings[2] = (ep == 4) ? weight_vk4_ : weight_vk_;
        bindings[3] = (ep == 4) ? bias_vk4_ : bias_vk_;

        std::vector<ncnn::vk_constant_type> constants(8);
        constants[0].i = bottom.w;
        constants[1].i = bottom.h;
        constants[2].i = bottom.d;
        constants[3].i = bottom.c;
        constants[4].i = (int)bottom.cstep;
        constants[5].i = (int)top.cstep;
        constants[6].i = kd_;
        constants[7].i = pad_d_;

        ncnn::VkMat dispatcher;
        dispatcher.w = bottom.w;
        dispatcher.h = bottom.h * bottom.d;
        dispatcher.c = bottom.c;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        return 0;
    }
#endif

private:
    int channels_ = 0;
    int kd_ = 5;
    int pad_d_ = 2;
    ncnn::Mat weight_;
    ncnn::Mat bias_;
#if NCNN_VULKAN
    ncnn::Pipeline* pipe1_ = nullptr;
    ncnn::Pipeline* pipe4_ = nullptr;
    ncnn::VkMat weight_vk_;
    ncnn::VkMat bias_vk_;
    ncnn::VkMat weight_vk4_;
    ncnn::VkMat bias_vk4_;
#endif
};

ncnn::Layer* create_temporal_dwconv3d(void*)
{
    return new TemporalDWConv3D;
}

ncnn::Mat resize_spatial_4d(const ncnn::Mat& src, int dst_w, int dst_h)
{
    if (src.empty() || (src.w == dst_w && src.h == dst_h))
        return src.clone();
    ncnn::Mat dst(dst_w, dst_h, src.d, src.c);
    if (dst.empty())
        return {};
    const float scale_x = (float)src.w / (float)dst_w;
    const float scale_y = (float)src.h / (float)dst_h;
    #pragma omp parallel for
    for (int c = 0; c < src.c; c++)
    {
        for (int f = 0; f < src.d; f++)
        {
            const float* sp = src.channel(c).depth(f);
            float* dp = dst.channel(c).depth(f);
            for (int y = 0; y < dst_h; y++)
            {
                const float sy = std::clamp((y + 0.5f) * scale_y - 0.5f, 0.f, (float)(src.h - 1));
                const int y0 = (int)std::floor(sy);
                const int y1 = std::min(y0 + 1, src.h - 1);
                const float wy = sy - (float)y0;
                const float* row0 = sp + (size_t)y0 * src.w;
                const float* row1 = sp + (size_t)y1 * src.w;
                float* drow = dp + (size_t)y * dst_w;
                for (int x = 0; x < dst_w; x++)
                {
                    const float sx = std::clamp((x + 0.5f) * scale_x - 0.5f, 0.f, (float)(src.w - 1));
                    const int x0 = (int)std::floor(sx);
                    const int x1 = std::min(x0 + 1, src.w - 1);
                    const float wx = sx - (float)x0;
                    const float v0 = row0[x0] + wx * (row0[x1] - row0[x0]);
                    const float v1 = row1[x0] + wx * (row1[x1] - row1[x0]);
                    drow[x] = v0 + wy * (v1 - v0);
                }
            }
        }
    }
    return dst;
}

bool run_stage(std::string& error, const ncnn::VulkanDevice* device, const std::string& base_path,
    const ncnn::Mat& input, float scale_val, ncnn::Mat& output)
{
    const bool use_gpu = (device != nullptr);

    ncnn::Net net;
    net.register_custom_layer("TemporalDWConv3D", create_temporal_dwconv3d);
    if (use_gpu)
        net.set_vulkan_device(device);
    net.opt.use_vulkan_compute = use_gpu;
    const bool fp16 = use_gpu && device->info.support_fp16_storage() && device->info.support_fp16_packed();
    const bool bf16 = use_gpu && !fp16 && device->info.support_bf16_storage();
    net.opt.use_fp16_packed = fp16;
    net.opt.use_fp16_storage = fp16;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = bf16;
    net.opt.use_bf16_storage = bf16;
    net.opt.use_cooperative_matrix = fp16;
    net.opt.use_winograd_convolution = false;

    const std::string param_path = base_path + ".ncnn.param";
    const std::string bin_path = base_path + ".ncnn.bin";
    if (net.load_param(param_path.c_str()) != 0 || net.load_model(bin_path.c_str()) != 0)
    {
        error = "failed to load latent upscaler model: " + base_path;
        return false;
    }

    ncnn::Mat scale_in(1);
    scale_in[0] = scale_val - 1.f;

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", input) != 0 || ex.input("scale_in", scale_in) != 0)
    {
        error = "latent upscaler input failed: " + base_path;
        return false;
    }
    if (ex.extract("out0", output) != 0)
    {
        error = "latent upscaler inference failed: " + base_path;
        return false;
    }
    return !output.empty();
}
} // namespace

ncnn::Mat upscale_video_latent_3d(std::string& error, const ncnn::VulkanDevice* device,
    const std::string& upscaler_dir, const ncnn::Mat& video, int target_latent_w, int target_latent_h)
{
    if (video.empty() || video.dims != 4)
    {
        error = "invalid video latent for 3D upscaler";
        return {};
    }
    if (video.w == target_latent_w && video.h == target_latent_h)
        return video.clone();

    const auto t0 = std::chrono::steady_clock::now();
    const float effective_scale = 0.5f * ((float)target_latent_w / (float)video.w + (float)target_latent_h / (float)video.h);
    std::fprintf(stderr, "latent upscaler 3D: %dx%d -> %dx%d (T=%d, scale=%.3f)\n",
        video.w, video.h, target_latent_w, target_latent_h, video.d, effective_scale);

    // The MiniMax H3 3D latent upscaler was trained on VAE latents normalized a second time
    // with the same per-channel mean/std stats.
    ncnn::Mat norm_video = video.clone();
    if (norm_video.empty())
    {
        error = "cannot allocate normalized video latent for 3D upscaler";
        return {};
    }
    for (int c = 0; c < kVideoLatentChannels && c < norm_video.c; c++)
    {
        float* ptr = norm_video.channel(c);
        const float mean = kVideoLatentMean[c];
        const float inv_std = 1.f / kVideoLatentStd[c];
        const size_t n = (size_t)norm_video.w * norm_video.h * norm_video.d;
        for (size_t i = 0; i < n; i++)
            ptr[i] = (ptr[i] - mean) * inv_std;
    }

    // Run in temporal chunks of <= 24 frames (with overlap=5) to avoid splitting standard 56f (T=17) clips
    // while keeping VRAM modest for long videos.
    constexpr int kChunk = 24;
    constexpr int kOverlap = 5;
    const int T = norm_video.d;
    const int C = norm_video.c;

    auto run_seg = [&](const ncnn::Mat& seg) -> ncnn::Mat
    {
        ncnn::Mat mid, out;
        if (!run_stage(error, device, upscaler_dir + "/upscaler_in", seg, effective_scale, mid))
            return {};
        ncnn::Mat mid_up = resize_spatial_4d(mid, target_latent_w, target_latent_h);
        mid.release();
        if (mid_up.empty())
        {
            error = "failed to spatially interpolate 3D upscaler features";
            return {};
        }
        if (!run_stage(error, device, upscaler_dir + "/upscaler_out", mid_up, effective_scale, out))
            return {};
        return out;
    };

    ncnn::Mat result;
    if (T <= kChunk)
    {
        result = run_seg(norm_video);
    }
    else
    {
        result.create(target_latent_w, target_latent_h, T, C);
        if (result.empty())
        {
            error = "cannot allocate upscaled video latent";
            return {};
        }
        result.fill(0.f);
        std::vector<float> weight_acc(T, 0.f);
        const int hw_in = norm_video.w * norm_video.h;
        const int hw_out = target_latent_w * target_latent_h;

        for (int seg_start = 0; seg_start < T; seg_start += kChunk)
        {
            const int seg_end = std::min(T, seg_start + kChunk);
            const int out_start = std::max(0, seg_start - kOverlap);
            const int out_end = std::min(T, seg_end + kOverlap);
            const int lo = std::max(0, out_start - kOverlap);
            const int hi = std::min(T, out_end + kOverlap);
            const int pad_front = std::max(0, kOverlap - out_start);
            const int pad_back = std::max(0, (out_end + kOverlap) - T);
            const int seg_len = (hi - lo) + pad_front + pad_back;

            ncnn::Mat seg(norm_video.w, norm_video.h, seg_len, C);
            if (seg.empty())
            {
                error = "cannot allocate upscaler temporal segment";
                return {};
            }
            for (int c = 0; c < C; c++)
            {
                for (int f = 0; f < seg_len; f++)
                {
                    const int src_f = std::clamp(lo + f - pad_front, 0, T - 1);
                    std::memcpy(seg.channel(c).depth(f), norm_video.channel(c).depth(src_f), (size_t)hw_in * sizeof(float));
                }
            }
            ncnn::Mat seg_out = run_seg(seg);
            if (seg_out.empty())
                return {};

            const int s0 = (out_start - lo) + pad_front;
            const int n_valid = out_end - out_start;
            for (int i = 0; i < n_valid; i++)
            {
                float w = 1.f;
                if (seg_start > out_start && i < seg_start - out_start)
                    w = (float)(i + 1) / (float)(seg_start - out_start + 1);
                if (out_end > seg_end && i >= seg_end - out_start)
                    w = std::min(w, (float)(n_valid - i) / (float)(out_end - seg_end + 1));
                const int dst_f = out_start + i;
                weight_acc[dst_f] += w;
                for (int c = 0; c < C; c++)
                {
                    const float* sp = seg_out.channel(c).depth(s0 + i);
                    float* dp = result.channel(c).depth(dst_f);
                    for (int p = 0; p < hw_out; p++)
                        dp[p] += sp[p] * w;
                }
            }
        }
        for (int f = 0; f < T; f++)
        {
            const float inv = 1.f / std::max(weight_acc[f], 1e-8f);
            for (int c = 0; c < C; c++)
            {
                float* dp = result.channel(c).depth(f);
                for (int p = 0; p < hw_out; p++)
                    dp[p] *= inv;
            }
        }
    }

    if (!result.empty())
    {
        for (int c = 0; c < kVideoLatentChannels && c < result.c; c++)
        {
            float* ptr = result.channel(c);
            const float mean = kVideoLatentMean[c];
            const float std = kVideoLatentStd[c];
            const size_t n = (size_t)result.w * result.h * result.d;
            for (size_t i = 0; i < n; i++)
                ptr[i] = ptr[i] * std + mean;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "latent upscaler 3D done in %.2f s\n", sec);
    }
    return result;
}
} // namespace h3
