// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace ncnn
{
class GpuInfo;
class Net;
class Option;
class VulkanDevice;
}

namespace h3
{
inline int ffn_tile_rows(int rows, int cap, uint64_t width, uint64_t max_range)
{
    if (rows <= 0 || cap <= 0 || width == 0)
        return 0;
    if (max_range)
        cap = static_cast<int>(std::min<uint64_t>(cap, max_range / 2 / width));
    return rows <= cap ? rows : cap / 4 * 4;
}

struct FfnWeightLayout
{
    int columns = 0;
    int conversion_row_alignment = 0;
    bool scaled_fp16 = false;
};
bool supports_native_bf16_cooperative_matrix(const ncnn::GpuInfo& info);
FfnWeightLayout ffn_weight_layout(const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, bool gate, bool live, bool scaled_fp16);
bool register_h3ffn(ncnn::Net& net);
}
