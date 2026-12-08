// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "lora.h"
#include "models.h"
#include "vae.h"

#include <string>

namespace h3
{
// Pure C++ / ncnn Vulkan implementation of LakonLab SolH3DWDHead (Decoding Without a Decoder).
// Decodes DiT final hidden states (`hidden_50` video rows) directly into RGB frames via the
// 8-layer shifted-window ViT pixel refiner, skipping the 36-layer Video VAE decoder entirely.
bool decode_dwd_video(std::string& error, H3ModelSet& models, const Lora& lora, const ncnn::Mat& final_hidden,
    float final_time, int latent_w, int latent_h, int latent_t, const WriteFrame& write_frame);
}
