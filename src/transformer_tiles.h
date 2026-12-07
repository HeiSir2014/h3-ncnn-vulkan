// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string>

namespace ncnn
{
class Net;
}

namespace h3
{
struct AttentionKernels;
constexpr int kTransformerTileRows = 1024;
bool register_transformer_tiles(ncnn::Net& net, AttentionKernels* kernels = nullptr);

inline std::string tile_input_name(const std::string& layer, size_t index)
{
    return layer + "_in" + std::to_string(index);
}

inline std::string tile_output_name(const std::string& layer, size_t index)
{
    return layer + "_out" + std::to_string(index);
}
}
