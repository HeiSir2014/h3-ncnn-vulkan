// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <net.h>

namespace h3
{
// Choose tile row count for H3QuantFFN (always a multiple of 64 for CoopMat and pack4 alignment).
inline int choose_quant_ffn_tile_rows(int rows)
{
    if (rows <= 0)
        return 1024;
    if (rows <= 4096)
        return rows;
    if (rows <= 16384)
        return 3584; // 3 tiles for T=10653 (~196 MiB fc1_out + ~49 MiB mid_i8)
    return 2048;     // keep workspace bounded on long sequences (T > 16k)
}

bool register_h3_quant_ffn(ncnn::Net& net);
} // namespace h3
