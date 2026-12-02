// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn
{
class Net;
class Pipeline;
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

// All transformer blocks on a device share the same D=128 pipelines.
struct AttentionKernels
{
    AttentionKernels();
    ~AttentionKernels();

    std::unique_ptr<ncnn::Pipeline> contiguous;
    std::unique_ptr<ncnn::Pipeline> segmented;
    std::unique_ptr<ncnn::Pipeline> unpacked;
    std::unique_ptr<ncnn::Pipeline> unpacked_segmented;
    bool prefer_unpacked = false;
    int unpack_heads = 0;
    int unpacked_tile = 0, unpacked_threads = 0;
    std::unique_ptr<ncnn::Pipeline> permute;
    std::unique_ptr<ncnn::Pipeline> concat;
    const ncnn::Pipeline* pipeline(bool split, int unpack) const
    {
        if (unpack)
            return split ? unpacked_segmented.get() : unpacked.get();
        return split ? segmented.get() : contiguous.get();
    }
    bool pack_keys_values() const { return permute && concat; }
    int query_tile = 0;
    int threads = 0;
    ReferenceKVCache* cache = nullptr;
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
};

// Order: Q, active K/V, output, optionally prefix K/V and reference audio K/V.
AttentionDispatchLimits attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int unpack_heads = 0);
bool attention_head_groups(const std::vector<AttentionPlane>& planes, int keys, const AttentionDispatchLimits& limits,
    std::vector<int>& head_counts);

void create_attention_kernels(AttentionKernels& kernels, const ncnn::VulkanDevice* device);
bool direct_attention_plane(uint64_t width, uint64_t heads, uint64_t batch, size_t scalar_bytes, unsigned pack);
AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed);
bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels = nullptr);
}
