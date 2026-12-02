// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>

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
    int query_tile = 0;
    int threads = 0;
    ReferenceKVCache* cache = nullptr;
};

void create_attention_kernels(AttentionKernels& kernels, const ncnn::VulkanDevice* device);
AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed);
bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels = nullptr);
}
