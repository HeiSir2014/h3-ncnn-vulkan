// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn
{
class Net;
class Option;
class Pipeline;
class VkCompute;
class VkMat;
class VulkanDevice;
}

namespace h3
{
class ReferenceKVCache;

struct AttentionTile
{
    int rows;
    int heads;
};

struct AttentionPipelines
{
    std::unique_ptr<ncnn::Pipeline> contiguous;
    std::unique_ptr<ncnn::Pipeline> segmented;
    std::unique_ptr<ncnn::Pipeline> contiguous_sparse;
    std::unique_ptr<ncnn::Pipeline> segmented_sparse;
    int tile = 0;
    int threads = 0;

    const ncnn::Pipeline* pipeline(bool split, bool sparse = false) const
    {
        if (sparse)
        {
            const ncnn::Pipeline* p = split ? segmented_sparse.get() : contiguous_sparse.get();
            if (p)
                return p;
        }
        return split ? segmented.get() : contiguous.get();
    }
};

// Per-run / per-step mutable attention execution config (separated from immutable device pipelines).
struct AttentionRuntimeConfig
{
    bool use_scaled_fp16 = true;
    int unpack_heads = 0;
    int scaled_heads = 0;
    ReferenceKVCache* cache = nullptr;
    int sparse_text_rows = 0;
    int sparse_video_rows = 0;
    int sparse_frame_tokens = 0;
    int sparse_window = 0;
    float spark_topk = 0.f; // 0=off, (0,1)=Spark content-adaptive Top-K ratio for video blocks
};

// All transformer blocks on a device share the same D=128 immutable pipelines.
struct AttentionKernels
{
    AttentionKernels();
    ~AttentionKernels();

    AttentionPipelines direct;
    AttentionPipelines unpacked;
    AttentionPipelines scaled_fp16;
    AttentionPipelines range_fallback;
    std::unique_ptr<ncnn::Pipeline> convert_fp16;
    std::unique_ptr<ncnn::Pipeline> permute;
    std::unique_ptr<ncnn::Pipeline> concat;
    // Vulkan SageAttention (INT8 16x16x32 QK + FP16 16x16x16 PV) + Spark Dynamic Top-K Router
    std::unique_ptr<ncnn::Pipeline> sage_kmean;
    std::unique_ptr<ncnn::Pipeline> sage_quant;
    std::unique_ptr<ncnn::Pipeline> sage_v_fp16;
    std::unique_ptr<ncnn::Pipeline> sage_i8;
    std::unique_ptr<ncnn::Pipeline> sage_spark_pool;
    std::unique_ptr<ncnn::Pipeline> sage_spark_route;
    bool prefer_native = false;

    // Mutable per-run/per-step runtime state (callers mutate only `runtime`, never compiled pipelines).
    AttentionRuntimeConfig runtime;

    const ncnn::Pipeline* pipeline(bool split, int unpack, bool sparse = false) const
    {
        return (unpack ? unpacked : direct).pipeline(split, sparse);
    }
    bool supports_segmented(int unpack, bool scaled) const
    {
        return pipeline(true, unpack) && (!scaled || !convert_fp16 || (scaled_fp16.segmented && range_fallback.segmented));
    }
    bool pack_keys_values() const { return permute && concat; }
};

struct AttentionPlane
{
    int rows = 0, channels = 0, pack = 0;
    // cstep and nstep are packed elements. Offsets and capacity are bytes.
    uint64_t cstep = 0, nstep = 0, buffer_offset = 0, offset = 0, capacity = 0;
};

struct AttentionDispatchLimits
{
    uint64_t alignment = 0, range = 0;
    uint32_t max_x = 0, max_z = 0;
    int tile = 0, threads = 0;
    int unpack_heads = 0;
    bool pack_kv = false;
    bool scaled_fp16 = false;
    uint32_t max_conversion_y = 0;
    int scaled_heads = 0;
};

// Order: Q, active K/V, output, optionally prefix K/V and reference audio K/V.
AttentionDispatchLimits attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int unpack_heads = 0);
AttentionDispatchLimits scaled_attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int heads);
bool attention_head_groups(const std::vector<AttentionPlane>& planes, int keys, const AttentionDispatchLimits& limits,
    std::vector<int>& head_counts);

void create_attention_kernels(AttentionKernels& kernels, const ncnn::VulkanDevice* device);
int run_direct_attention_group(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const ncnn::VkMat& q, const ncnn::VkMat& k, const ncnn::VkMat& v, ncnn::VkMat& output,
    int num_heads, ncnn::VkCompute& cmd, const ncnn::Option& opt, float scale);
int run_direct_sage_prequant(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const ncnn::VkMat& q_i8, const ncnn::VkMat& sq, const ncnn::VkMat& k, const ncnn::VkMat& v_f16,
    ncnn::VkMat& output, int T_q, int num_heads, ncnn::VkCompute& cmd, const ncnn::Option& opt, float scale);
bool direct_attention_plane(uint64_t width, uint64_t heads, uint64_t batch, size_t scalar_bytes, unsigned pack);
AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed);
bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels = nullptr);
}
