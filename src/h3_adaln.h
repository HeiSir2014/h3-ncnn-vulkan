// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ncnn
{
class Net;
}

namespace h3
{
// Register fused zero-workspace AdaLN layers (H3AdaLNAffine / H3AdaLNGate) that read
// directly from the tiny [32256, K] adaln_raw table instead of materializing
// [32256, T] adaln_expanded + 6x[5376, T] slices (~2.3 GiB at 124 frames).
bool register_h3_adaln(ncnn::Net& net);
void clear_h3_adaln_pipeline_cache();
} // namespace h3
