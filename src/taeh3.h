// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Python TAEH3 (Tiny AutoEncoder for MiniMax-H3) Fast Reference Encoder.
// Loads taeh3.safetensors (TAEHV 24-ch latent encoder: Conv2D + MemBlock + TPool)
// for 4x-8x faster reference image/video encoding compared to the full 1.5 GB H3 3D VAE.
#pragma once

#include <mat.h>
#include <string>
#include <vector>

namespace h3
{
// Encode 1 or more RGB frames (each ncnn::Mat w x h x 3, float [0..255] or [0..1])
// into H3 normalized 24-channel video latent (w/16, h/16, t_lat, 24) using TAEH3 weights.
ncnn::Mat encode_video_taeh3(std::string& error, const std::string& taeh3_path, const std::vector<ncnn::Mat>& frames);
}
