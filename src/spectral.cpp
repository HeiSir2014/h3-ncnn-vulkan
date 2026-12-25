// SPDX-License-Identifier: Apache-2.0
#include "spectral.h"
#include "h3_config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace h3
{
namespace
{
constexpr double kPi = 3.14159265358979323846;

int round_even(double v)
{
    return std::max(2, static_cast<int>(std::lround(v / 2.0)) * 2);
}

std::pair<int, int> spectral_stage_size(double scale, int full_lh, int full_lw)
{
    const int short_full = std::min(full_lh, full_lw);
    const int long_full = std::max(full_lh, full_lw);
    const int target_short = static_cast<int>(std::lround(scale * short_full));
    if (target_short >= short_full)
        return { full_lh, full_lw };
    const int short_side = std::clamp(round_even(target_short), 2, short_full);
    const double long_exact = double(short_side) * double(long_full) / double(short_full);
    const int long_side = std::clamp(round_even(long_exact), 2, long_full);
    return (full_lh <= full_lw) ? std::pair<int, int> { short_side, long_side }
                                : std::pair<int, int> { long_side, short_side };
}

// Orthonormal 1D DCT-II basis matrix [n x n] (row-major: out_idx * n + in_idx).
// Forward: row = freq, col = pos.  Inverse: row = pos, col = freq.
std::vector<float> build_dct_basis(int n, bool inverse)
{
    std::vector<float> b(size_t(n) * n);
    for (int row = 0; row < n; ++row)
    {
        for (int col = 0; col < n; ++col)
        {
            const int freq = inverse ? col : row;
            const int pos = inverse ? row : col;
            const double alpha = std::sqrt((freq == 0 ? 1.0 : 2.0) / double(n));
            b[size_t(row) * n + col] = static_cast<float>(alpha * std::cos(kPi * (double(pos) + 0.5) * double(freq) / double(n)));
        }
    }
    return b;
}

// Y[h, w] = C_h[h, h] * X[h, w] * C_w[w, w]^T (using precomputed row-major basis matrices)
void dct2d_plane(const float* src, int src_stride, float* dst, int h, int w,
    const float* bh, const float* bw, float* tmp)
{
    // Along width: tmp[y, u] = sum_x src[y, x] * bw[u, x]
    for (int y = 0; y < h; ++y)
    {
        const float* srow = src + size_t(y) * src_stride;
        float* trow = tmp + size_t(y) * w;
        for (int u = 0; u < w; ++u)
        {
            const float* brow = bw + size_t(u) * w;
            float acc = 0.f;
            for (int x = 0; x < w; ++x)
                acc += srow[x] * brow[x];
            trow[u] = acc;
        }
    }
    // Along height: dst[v, u] = sum_y bh[v, y] * tmp[y, u]
    for (int v = 0; v < h; ++v)
    {
        const float* hrow = bh + size_t(v) * h;
        float* drow = dst + size_t(v) * w;
        std::fill_n(drow, w, 0.f);
        for (int y = 0; y < h; ++y)
        {
            const float wt = hrow[y];
            const float* trow = tmp + size_t(y) * w;
            for (int u = 0; u < w; ++u)
                drow[u] += wt * trow[u];
        }
    }
}

std::vector<double> aligned_spatial_axis(int full_dim, int full_h, int full_w, int new_dim)
{
    const double ratio = double(full_dim) / std::sqrt(double(full_h) * double(full_w));
    const int n_full = full_dim / 2;
    const int n_new = new_dim / 2;
    std::vector<double> at(n_new);
    for (int i = 0; i < n_new; ++i)
        at[i] = (((double(i) + 0.5) / double(n_new) - 0.5 / double(n_full)) * ratio + (1.0 - ratio) / 2.0) * 32.0;
    return at;
}
} // namespace

SpectralPlan make_spectral_plan(const std::string& mode, int full_lw, int full_lh, int total_steps,
    bool is_lcm, std::vector<float>& video_sigmas)
{
    SpectralPlan plan;
    if (mode.empty() || mode == "off" || total_steps < 3 || full_lw < 8 || full_lh < 8)
        return plan;

    const bool speed = (mode == "speed");
    const double scale = speed ? 0.62 : 0.70;
    // Distilled low-step LCM trajectories commit fine structure early (by sigma ~0.80),
    // so transition to full resolution earlier (2/6 steps for 'on', 3/6 for 'speed').
    const int coarse_steps = is_lcm
        ? (speed ? std::max(1, total_steps / 2) : std::min(2, std::max(1, total_steps / 3)))
        : (speed ? std::max(1, total_steps - 2) : std::max(1, total_steps / 2));
    if (coarse_steps >= total_steps)
        return plan;

    const auto [ch, cw] = spectral_stage_size(scale, full_lh, full_lw);
    if (ch >= full_lh && cw >= full_lw)
        return plan;

    plan.active = true;
    plan.mode = mode;
    plan.full_lw = full_lw;
    plan.full_lh = full_lh;
    plan.coarse_lw = cw;
    plan.coarse_lh = ch;
    plan.coarse_steps = coarse_steps;
    plan.grow_ratio = static_cast<float>(std::sqrt((double(full_lh) * double(full_lw)) / (double(ch) * double(cw))));
    plan.base_sigma_at_grow = video_sigmas[coarse_steps];
    plan.aligned_sigma_at_grow = plan.base_sigma_at_grow;

    if (!is_lcm && plan.base_sigma_at_grow > 0.f && plan.base_sigma_at_grow < 1.f)
    {
        const double t = double(plan.base_sigma_at_grow);
        const double r = double(plan.grow_ratio);
        const double k = r / (1.0 + (r - 1.0) * t);
        plan.aligned_sigma_at_grow = static_cast<float>(t * k);
        video_sigmas[coarse_steps] = plan.aligned_sigma_at_grow;
    }
    return plan;
}

bool spectral_init_coarse(const ncnn::Mat& full_noise, ncnn::Mat& eps_dct, ncnn::Mat& coarse_out,
    int coarse_w, int coarse_h)
{
    const int full_w = full_noise.w;
    const int full_h = full_noise.h;
    const int T = full_noise.d;
    const int C = full_noise.c;
    if (full_noise.empty() || coarse_w <= 0 || coarse_h <= 0 || coarse_w > full_w || coarse_h > full_h)
        return false;

    eps_dct.create(full_w, full_h, T, C);
    coarse_out.create(coarse_w, coarse_h, T, C);
    if (eps_dct.empty() || coarse_out.empty())
        return false;

    const auto fwd_w = build_dct_basis(full_w, false);
    const auto fwd_h = build_dct_basis(full_h, false);
    const auto inv_w = build_dct_basis(coarse_w, true);
    const auto inv_h = build_dct_basis(coarse_h, true);

    const int total_slices = C * T;
    auto worker = [&](int s_begin, int s_end)
    {
        std::vector<float> tmp(size_t(full_h) * full_w);
        for (int s = s_begin; s < s_end; ++s)
        {
            const int c = s / T;
            const int t = s % T;
            const float* src = full_noise.channel(c).depth(t);
            float* spec = eps_dct.channel(c).depth(t);
            float* dst = coarse_out.channel(c).depth(t);
            dct2d_plane(src, full_w, spec, full_h, full_w, fwd_h.data(), fwd_w.data(), tmp.data());
            dct2d_plane(spec, full_w, dst, coarse_h, coarse_w, inv_h.data(), inv_w.data(), tmp.data());
        }
    };

    const int nthreads = std::max(1, std::min(int(std::thread::hardware_concurrency()), 8));
    if (nthreads <= 1 || total_slices < 16)
    {
        worker(0, total_slices);
    }
    else
    {
        std::vector<std::thread> threads;
        const int chunk = (total_slices + nthreads - 1) / nthreads;
        for (int th = 1; th < nthreads; ++th)
        {
            const int b = th * chunk, e = std::min(total_slices, b + chunk);
            if (b < e) threads.emplace_back(worker, b, e);
        }
        worker(0, std::min(total_slices, chunk));
        for (auto& th : threads) th.join();
    }
    return true;
}

bool spectral_expand_and_align(const ncnn::Mat& x_cur, const ncnn::Mat& eps_dct, ncnn::Mat& x_full,
    float t_transition, float scale_kappa)
{
    const int cur_w = x_cur.w;
    const int cur_h = x_cur.h;
    const int full_w = eps_dct.w;
    const int full_h = eps_dct.h;
    const int T = x_cur.d;
    const int C = x_cur.c;
    if (x_cur.empty() || eps_dct.empty() || T != eps_dct.d || C != eps_dct.c
        || cur_w > full_w || cur_h > full_h)
        return false;

    x_full.create(full_w, full_h, T, C);
    if (x_full.empty())
        return false;

    const auto fwd_w = build_dct_basis(cur_w, false);
    const auto fwd_h = build_dct_basis(cur_h, false);
    const auto inv_w = build_dct_basis(full_w, true);
    const auto inv_h = build_dct_basis(full_h, true);
    const float noise_scale = t_transition * scale_kappa;

    const int total_slices = C * T;
    auto worker = [&](int s_begin, int s_end)
    {
        std::vector<float> cur_spec(size_t(cur_h) * cur_w);
        std::vector<float> grid(size_t(full_h) * full_w);
        std::vector<float> tmp(size_t(full_h) * full_w);
        for (int s = s_begin; s < s_end; ++s)
        {
            const int c = s / T;
            const int t = s % T;
            const float* src = x_cur.channel(c).depth(t);
            const float* eps = eps_dct.channel(c).depth(t);
            float* dst = x_full.channel(c).depth(t);

            dct2d_plane(src, cur_w, cur_spec.data(), cur_h, cur_w, fwd_h.data(), fwd_w.data(), tmp.data());
            for (int y = 0; y < full_h; ++y)
            {
                float* grow = grid.data() + size_t(y) * full_w;
                const float* erow = eps + size_t(y) * full_w;
                if (y < cur_h)
                {
                    const float* crow = cur_spec.data() + size_t(y) * cur_w;
                    for (int x = 0; x < cur_w; ++x)
                        grow[x] = scale_kappa * crow[x];
                    for (int x = cur_w; x < full_w; ++x)
                        grow[x] = (noise_scale == 0.f) ? 0.f : (noise_scale * erow[x]);
                }
                else
                {
                    if (noise_scale == 0.f)
                        std::fill_n(grow, full_w, 0.f);
                    else
                        for (int x = 0; x < full_w; ++x)
                            grow[x] = noise_scale * erow[x];
                }
            }
            dct2d_plane(grid.data(), full_w, dst, full_h, full_w, inv_h.data(), inv_w.data(), tmp.data());
        }
    };

    const int nthreads = std::max(1, std::min(int(std::thread::hardware_concurrency()), 8));
    if (nthreads <= 1 || total_slices < 16)
    {
        worker(0, total_slices);
    }
    else
    {
        std::vector<std::thread> threads;
        const int chunk = (total_slices + nthreads - 1) / nthreads;
        for (int th = 1; th < nthreads; ++th)
        {
            const int b = th * chunk, e = std::min(total_slices, b + chunk);
            if (b < e) threads.emplace_back(worker, b, e);
        }
        worker(0, std::min(total_slices, chunk));
        for (auto& th : threads) th.join();
    }
    return true;
}

TransformerLayout make_spectral_layout(const TransformerLayout& full_layout, int full_lw, int full_lh,
    int coarse_lw, int coarse_lh, int latent_frames)
{
    const int full_frame_tok = (full_lh / 2) * (full_lw / 2);
    const int coarse_frame_tok = (coarse_lh / 2) * (coarse_lw / 2);
    const int coarse_gen_rows = latent_frames * coarse_frame_tok;
    const int prefix_end = full_layout.text_rows + full_layout.condition_video_rows;
    const int audio_begin = full_layout.text_rows + full_layout.video_rows;

    const auto ys = aligned_spatial_axis(full_lh, full_lh, full_lw, coarse_lh);
    const auto xs = aligned_spatial_axis(full_lw, full_lh, full_lw, coarse_lw);

    TransformerLayout out;
    out.text_rows = full_layout.text_rows;
    out.condition_video_rows = full_layout.condition_video_rows;
    out.condition_audio_rows = full_layout.condition_audio_rows;
    out.video_rows = full_layout.condition_video_rows + coarse_gen_rows;
    out.frame_tokens = coarse_frame_tok;

    const size_t audio_rows = full_layout.positions.size() - size_t(audio_begin);
    out.positions.reserve(size_t(prefix_end) + size_t(coarse_gen_rows) + audio_rows);
    out.tags.reserve(out.positions.capacity());

    out.positions.insert(out.positions.end(), full_layout.positions.begin(), full_layout.positions.begin() + prefix_end);
    out.tags.insert(out.tags.end(), full_layout.tags.begin(), full_layout.tags.begin() + prefix_end);

    for (int f = 0; f < latent_frames; ++f)
    {
        const double t_coord = full_layout.positions[size_t(prefix_end) + size_t(f) * full_frame_tok][0];
        for (double y : ys)
            for (double x : xs)
            {
                out.positions.push_back({ t_coord, y, x });
                out.tags.push_back(kVideoTag);
            }
    }

    out.positions.insert(out.positions.end(), full_layout.positions.begin() + audio_begin, full_layout.positions.end());
    out.tags.insert(out.tags.end(), full_layout.tags.begin() + audio_begin, full_layout.tags.end());
    return out;
}
} // namespace h3
