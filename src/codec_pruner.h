// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Python Codec Reference Token Pruner (inspired by CodecOPSD).
// Evaluates H.264-style 16x16 intra-prediction (DC/V/H/Planar) luma residual for
// reference images and 16x16 inter-frame block-matching MV + residual for reference
// videos, producing 32x32 H3 token keep masks for both DiT and Qwen3-VL VLM.
#pragma once

#include <mat.h>

#include <cstdint>
#include <vector>

namespace h3
{
struct CodecPruneMasks
{
    int tok_t = 0;
    int tok_h = 0;
    int tok_w = 0;
    int kept_dit = 0;
    int kept_vlm = 0;
    std::vector<uint8_t> keep;     // size = tok_t * tok_h * tok_w (1 = keep, 0 = drop)
    std::vector<uint8_t> vlm_keep; // size = tok_t * tok_h * tok_w (superset of keep for images)
};

// Compute DiT and VLM 32x32 token keep masks for a reference image (frames.size() == 1)
// or reference video (frames.size() > 1). Each frame is an ncnn::Mat (w, h, 3, float32 [0..255] or [0..1]).
// drop_ratio in (0, 0.9]: target fraction of tokens to prune (e.g. 0.65 for images, 0.70 for videos).
// If drop_ratio <= 0, returns an empty mask (no pruning).
CodecPruneMasks compute_codec_ref_prune_masks(
    const std::vector<ncnn::Mat>& frames, int latent_frames, float drop_ratio, bool build_vlm_mask = true);
}
