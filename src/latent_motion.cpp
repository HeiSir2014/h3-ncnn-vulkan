// SPDX-License-Identifier: Apache-2.0
#include "latent_motion.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace h3
{
ncnn::Mat warp_latent_bframe(const ncnn::Mat& prev, const ncnn::Mat& next, int radius, float* avg_mv)
{
    if (prev.empty() || next.empty() || prev.w != next.w || prev.h != next.h || prev.c != next.c)
        return {};

    const int w = prev.w;
    const int h = prev.h;
    const int c = prev.c;
    const int r = std::clamp(radius, 1, 6);

    // Pack into H x W x C interleaved buffer for cache-friendly L1 SAD across all 24 channels.
    std::vector<float> p_buf(size_t(h) * w * c);
    std::vector<float> n_buf(size_t(h) * w * c);
    for (int ch = 0; ch < c; ch++)
    {
        const ncnn::Mat pc = prev.channel(ch);
        const ncnn::Mat nc = next.channel(ch);
        for (int y = 0; y < h; y++)
        {
            const float* pr = pc.row(y);
            const float* nr = nc.row(y);
            for (int x = 0; x < w; x++)
            {
                const size_t idx = (size_t(y) * w + x) * c + ch;
                p_buf[idx] = pr[x];
                n_buf[idx] = nr[x];
            }
        }
    }

    auto sample_clamped = [&](const std::vector<float>& buf, int y, int x) -> const float*
    {
        y = std::clamp(y, 0, h - 1);
        x = std::clamp(x, 0, w - 1);
        return buf.data() + (size_t(y) * w + x) * c;
    };

    // Estimate symmetric bidirectional MV (dy, dx) on 2x2 macroblocks (32x32 pixel equiv)
    // minimizing 3x3 neighborhood SAD(prev(y-dy, x-dx), next(y+dy, x+dx)) + slight zero-MV prior.
    const int mb_w = (w + 1) / 2;
    const int mb_h = (h + 1) / 2;
    std::vector<int> mv_y(size_t(mb_h) * mb_w, 0);
    std::vector<int> mv_x(size_t(mb_h) * mb_w, 0);
    std::vector<float> mv_conf(size_t(mb_h) * mb_w, 1.f);

    double mv_sum = 0.0;
    for (int by = 0; by < mb_h; by++)
    {
        const int cy = std::min(h - 1, by * 2);
        for (int bx = 0; bx < mb_w; bx++)
        {
            const int cx = std::min(w - 1, bx * 2);
            float zero_cost = 0.f;
            float best_cost = 1e30f;
            int best_dy = 0, best_dx = 0;

            for (int dy = -r; dy <= r; dy++)
            {
                for (int dx = -r; dx <= r; dx++)
                {
                    float sad = 0.f;
                    int taps = 0;
                    for (int oy = 0; oy < 2; oy++)
                    {
                        const int y = cy + oy;
                        if (y >= h) continue;
                        for (int ox = 0; ox < 2; ox++)
                        {
                            const int x = cx + ox;
                            if (x >= w) continue;
                            const float* pp = sample_clamped(p_buf, y - dy, x - dx);
                            const float* np = sample_clamped(n_buf, y + dy, x + dx);
                            for (int ch = 0; ch < c; ch++)
                                sad += std::abs(pp[ch] - np[ch]);
                            taps++;
                        }
                    }
                    const float norm_sad = sad / float(std::max(1, taps * c));
                    // Tiny distance regularization prevents noisy random MVs on flat skies/walls.
                    const float reg = 0.015f * std::sqrt(float(dy * dy + dx * dx));
                    const float cost = norm_sad + reg;
                    if (dy == 0 && dx == 0)
                        zero_cost = norm_sad;
                    if (cost < best_cost)
                    {
                        best_cost = cost;
                        best_dy = dy;
                        best_dx = dx;
                    }
                }
            }
            const size_t bi = size_t(by) * mb_w + bx;
            mv_y[bi] = best_dy;
            mv_x[bi] = best_dx;
            // Confidence in [0,1]: high when MV clearly improves over static blend; low in disoccluded regions.
            const float gain = zero_cost > 1e-4f ? std::clamp((zero_cost - best_cost) / zero_cost, 0.f, 1.f) : 0.f;
            mv_conf[bi] = (best_dy == 0 && best_dx == 0) ? 1.f : std::clamp(0.35f + 0.65f * gain, 0.35f, 1.f);
            mv_sum += std::sqrt(float(best_dy * best_dy + best_dx * best_dx));
        }
    }
    if (avg_mv)
        *avg_mv = float(mv_sum / double(std::max<size_t>(1, size_t(mb_h) * mb_w)));

    // 3x3 median filter on MV field to eliminate isolated block outliers & preserve crisp object motion.
    std::vector<int> sm_y = mv_y, sm_x = mv_x;
    for (int by = 0; by < mb_h; by++)
    {
        for (int bx = 0; bx < mb_w; bx++)
        {
            int ys[9], xs[9], n = 0;
            for (int oy = -1; oy <= 1; oy++)
            {
                const int ny = by + oy;
                if (ny < 0 || ny >= mb_h) continue;
                for (int ox = -1; ox <= 1; ox++)
                {
                    const int nx = bx + ox;
                    if (nx < 0 || nx >= mb_w) continue;
                    const size_t ni = size_t(ny) * mb_w + nx;
                    ys[n] = mv_y[ni];
                    xs[n] = mv_x[ni];
                    n++;
                }
            }
            std::sort(ys, ys + n);
            std::sort(xs, xs + n);
            const size_t bi = size_t(by) * mb_w + bx;
            sm_y[bi] = ys[n / 2];
            sm_x[bi] = xs[n / 2];
        }
    }

    ncnn::Mat out(w, h, 1, c);
    if (out.empty())
        return {};
    for (int y = 0; y < h; y++)
    {
        const int by = std::min(mb_h - 1, y / 2);
        for (int x = 0; x < w; x++)
        {
            const int bx = std::min(mb_w - 1, x / 2);
            const size_t bi = size_t(by) * mb_w + bx;
            const int dy = sm_y[bi];
            const int dx = sm_x[bi];
            const float w_mv = mv_conf[bi];
            const float* pp_mv = sample_clamped(p_buf, y - dy, x - dx);
            const float* np_mv = sample_clamped(n_buf, y + dy, x + dx);
            const float* pp_0 = sample_clamped(p_buf, y, x);
            const float* np_0 = sample_clamped(n_buf, y, x);
            for (int ch = 0; ch < c; ch++)
            {
                const float warped = 0.5f * (pp_mv[ch] + np_mv[ch]);
                const float blend = 0.5f * (pp_0[ch] + np_0[ch]);
                out.channel(ch).row(y)[x] = w_mv * warped + (1.f - w_mv) * blend;
            }
        }
    }
    return out;
}
}
