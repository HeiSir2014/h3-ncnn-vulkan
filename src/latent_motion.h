// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>

namespace h3
{
// Bidirectional block-matching motion estimation & compensation in 24-ch video latent space.
// Given anchor frames prev (t-1) and next (t+1) with shape (W, H, 1, C=24), synthesizes the
// intermediate B-frame latent (W, H, 1, C=24) via symmetric motion vectors (dy, dx) in [-radius, radius],
// falling back smoothly to temporal blend in high-disocclusion regions.
// Writes the estimated average motion magnitude (in latent px) to avg_mv if non-null.
ncnn::Mat warp_latent_bframe(const ncnn::Mat& prev, const ncnn::Mat& next, int radius = 3, float* avg_mv = nullptr);
}
