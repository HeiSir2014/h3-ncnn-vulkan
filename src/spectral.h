// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "transformer.h"

#include <mat.h>
#include <string>
#include <vector>

namespace h3
{
struct SpectralPlan
{
    bool active = false;
    std::string mode; // "on" or "speed"
    int full_lw = 0;
    int full_lh = 0;
    int coarse_lw = 0;
    int coarse_lh = 0;
    int coarse_steps = 0; // run steps [0 .. coarse_steps - 1] at coarse resolution, then grow to full
    float base_sigma_at_grow = 0.f;
    float aligned_sigma_at_grow = 0.f;
    float grow_ratio = 1.f;
};

// Compute deterministic 2D-DCT spectral tracing schedule for a clip.
// For non-LCM samplers (Euler / ResMultistep), writes the kappa-aligned sigma at coarse_steps into video_sigmas.
SpectralPlan make_spectral_plan(const std::string& mode, int full_lw, int full_lh, int total_steps,
    bool is_lcm, std::vector<float>& video_sigmas);

// Forward orthonormal 2D-DCT on full_noise -> saves eps_dct [full_w, full_h, T, C] and returns coarse_out [coarse_w, coarse_h, T, C].
bool spectral_init_coarse(const ncnn::Mat& full_noise, ncnn::Mat& eps_dct, ncnn::Mat& coarse_out,
    int coarse_w, int coarse_h);

// Orthonormal 2D-DCT zero-pad + high-frequency noise injection + variance alignment:
// x_cur [coarse_w, coarse_h, T, C] + eps_dct [full_w, full_h, T, C] -> x_full [full_w, full_h, T, C].
bool spectral_expand_and_align(const ncnn::Mat& x_cur, const ncnn::Mat& eps_dct, ncnn::Mat& x_full,
    float t_transition, float scale_kappa);

// Build pixel-center-aligned coarse RoPE layout preserving exact text, condition, and audio rows.
TransformerLayout make_spectral_layout(const TransformerLayout& full_layout, int full_lw, int full_lh,
    int coarse_lw, int coarse_lh, int latent_frames);
} // namespace h3
