// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

namespace ncnn
{
class Net;
class VulkanDevice;
}

namespace h3
{
struct AttentionKernels;

constexpr int kHeadGroupDefaultHeads = 8;

inline int choose_head_group_size(int total_heads, int seq_rows)
{
    if (total_heads <= 0)
        return 0;
    const int target = (seq_rows > 24000) ? 4 : kHeadGroupDefaultHeads;
    if (total_heads % target == 0)
        return target;
    for (int g = target; g >= 1; g--)
        if (total_heads % g == 0)
            return g;
    return total_heads;
}

bool device_supports_headgroup_qkv(const ncnn::VulkanDevice* vkdev);
bool register_headgroup_attention(ncnn::Net& net, AttentionKernels* kernels);
void unregister_headgroup_attention(const ncnn::Net* net);
} // namespace h3
