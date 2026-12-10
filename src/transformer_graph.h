// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"

namespace h3
{
void prepare_transformer_graph(std::string& error, MemoryGraph& graph, bool rough, int ffn_rows = 1024,
    int keep_weights = 3, bool segmented = false, bool pack_kv = false, bool scaled_fp16 = true,
    bool headgroup_qkv = false);
std::string graph_param(const MemoryGraph& graph);
}
