// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gpu.h>
#include <mat.h>
#include <string>

namespace h3
{
// Run the converted Minimax H3 3D Latent Upscaler (upscaler_in + spatial interp + upscaler_out)
// on normalized 24-channel video latents (w_in, h_in, T, 24) -> (target_latent_w, target_latent_h, T, 24).
ncnn::Mat upscale_video_latent_3d(std::string& error, const ncnn::VulkanDevice* device,
    const std::string& upscaler_dir, const ncnn::Mat& video, int target_latent_w, int target_latent_h);
}
