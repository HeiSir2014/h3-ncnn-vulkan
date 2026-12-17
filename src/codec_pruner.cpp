// SPDX-License-Identifier: Apache-2.0
#include "codec_pruner.h"
#include "h3_config.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace h3
{
namespace
{
// Extract BT.601 luma [0..255] from ncnn::Mat (w, h, c=3, planar RGB float).
// Automatically detects [0..1] vs [0..255] range.
std::vector<float> extract_luma(const ncnn::Mat& rgb)
{
    const int w = rgb.w;
    const int h = rgb.h;
    const size_t n = size_t(w) * h;
    std::vector<float> y(n, 0.f);
    if (rgb.empty() || rgb.c < 3 || w <= 0 || h <= 0)
        return y;

    const float* r = rgb.channel(0);
    const float* g = rgb.channel(1);
    const float* b = rgb.channel(2);

    float max_v = 0.f;
    const size_t step = std::max<size_t>(1, n / 256);
    for (size_t i = 0; i < n; i += step)
        max_v = std::max(max_v, std::max(r[i], std::max(g[i], b[i])));
    const float scale = (max_v <= 1.5f) ? 255.f : 1.f;

    for (size_t i = 0; i < n; i++)
        y[i] = (0.299f * r[i] + 0.587f * g[i] + 0.114f * b[i]) * scale;
    return y;
}

// H.264 Intra-16x16 minimum mean-absolute-residual across DC, Vertical, Horizontal, and Planar predictors.
float intra_16x16_residual(const std::vector<float>& y, int w, int h, int bx, int by)
{
    const int x0 = bx * 16;
    const int y0 = by * 16;
    const int bw = std::min(16, w - x0);
    const int bh = std::min(16, h - y0);
    if (bw <= 0 || bh <= 0)
        return 0.f;

    const bool has_top = (y0 > 0);
    const bool has_left = (x0 > 0);

    float top[16];
    float left[16];
    float dc_sum = 0.f;
    int dc_cnt = 0;

    if (has_top)
    {
        for (int x = 0; x < bw; x++)
        {
            top[x] = y[size_t(y0 - 1) * w + (x0 + x)];
            dc_sum += top[x];
            dc_cnt++;
        }
    }
    if (has_left)
    {
        for (int r = 0; r < bh; r++)
        {
            left[r] = y[size_t(y0 + r) * w + (x0 - 1)];
            dc_sum += left[r];
            dc_cnt++;
        }
    }
    const float dc = (dc_cnt > 0) ? (dc_sum / float(dc_cnt)) : 128.f;

    // 1) DC predictor
    float sad_dc = 0.f;
    for (int r = 0; r < bh; r++)
    {
        const float* row = y.data() + size_t(y0 + r) * w + x0;
        for (int x = 0; x < bw; x++)
            sad_dc += std::abs(row[x] - dc);
    }
    float best_sad = sad_dc;

    // 2) Vertical predictor
    if (has_top)
    {
        float sad_v = 0.f;
        for (int r = 0; r < bh; r++)
        {
            const float* row = y.data() + size_t(y0 + r) * w + x0;
            for (int x = 0; x < bw; x++)
                sad_v += std::abs(row[x] - top[x]);
        }
        best_sad = std::min(best_sad, sad_v);
    }

    // 3) Horizontal predictor
    if (has_left)
    {
        float sad_h = 0.f;
        for (int r = 0; r < bh; r++)
        {
            const float* row = y.data() + size_t(y0 + r) * w + x0;
            const float lv = left[r];
            for (int x = 0; x < bw; x++)
                sad_h += std::abs(row[x] - lv);
        }
        best_sad = std::min(best_sad, sad_h);
    }

    // 4) Planar predictor (bilinear ramp from top/left boundaries)
    if (has_top && has_left)
    {
        const float tl = y[size_t(y0 - 1) * w + (x0 - 1)];
        float sad_p = 0.f;
        for (int r = 0; r < bh; r++)
        {
            const float* row = y.data() + size_t(y0 + r) * w + x0;
            const float lv = left[r];
            for (int x = 0; x < bw; x++)
            {
                const float pred = std::clamp(top[x] + lv - tl, 0.f, 255.f);
                sad_p += std::abs(row[x] - pred);
            }
        }
        best_sad = std::min(best_sad, sad_p);
    }

    return best_sad / float(bw * bh);
}

// Fast 16x16 inter-frame block matching (coarse +-4 step-2 + +-1 refine) returning {motion_px, mean_abs_residual}.
void inter_16x16_search(const std::vector<float>& cur, const std::vector<float>& prev, int w, int h, int bx, int by,
    float& out_motion, float& out_res)
{
    const int x0 = bx * 16;
    const int y0 = by * 16;
    const int bw = std::min(16, w - x0);
    const int bh = std::min(16, h - y0);
    if (bw <= 0 || bh <= 0)
    {
        out_motion = 0.f;
        out_res = 0.f;
        return;
    }

    auto block_sad = [&](int dx, int dy) -> float
    {
        const int px0 = std::clamp(x0 + dx, 0, w - bw);
        const int py0 = std::clamp(y0 + dy, 0, h - bh);
        float sad = 0.f;
        for (int r = 0; r < bh; r += 2)
        {
            const float* cr = cur.data() + size_t(y0 + r) * w + x0;
            const float* pr = prev.data() + size_t(py0 + r) * w + px0;
            for (int x = 0; x < bw; x += 2)
                sad += std::abs(cr[x] - pr[x]);
        }
        return sad;
    };

    int best_dx = 0, best_dy = 0;
    float best_sad = block_sad(0, 0);
    // Early skip for static macroblocks
    const float zero_res = best_sad / float(((bw + 1) / 2) * ((bh + 1) / 2));
    if (zero_res < 1.0f)
    {
        out_motion = 0.f;
        out_res = zero_res;
        return;
    }

    for (int dy = -6; dy <= 6; dy += 2)
    {
        for (int dx = -6; dx <= 6; dx += 2)
        {
            if (dx == 0 && dy == 0)
                continue;
            const float s = block_sad(dx, dy);
            if (s < best_sad)
            {
                best_sad = s;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }
    const int cx = best_dx, cy = best_dy;
    for (int dy = cy - 1; dy <= cy + 1; dy++)
    {
        for (int dx = cx - 1; dx <= cx + 1; dx++)
        {
            if (dx == cx && dy == cy)
                continue;
            const float s = block_sad(dx, dy);
            if (s < best_sad)
            {
                best_sad = s;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    out_motion = std::hypot(float(best_dx), float(best_dy));
    out_res = best_sad / float(((bw + 1) / 2) * ((bh + 1) / 2));
}

// Percentile rank in [0, 1] over all elements (matching CodecOPSD _rank).
std::vector<float> percentile_rank(const std::vector<float>& vals)
{
    const size_t n = vals.size();
    std::vector<float> out(n, 0.f);
    if (n <= 1)
        return out;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return vals[a] < vals[b]; });
    if (vals[idx.front()] == vals[idx.back()])
        return out;

    size_t i = 0;
    while (i < n)
    {
        size_t j = i + 1;
        while (j < n && vals[idx[j]] == vals[idx[i]])
            j++;
        const float mean_r = 0.5f * float(i + j - 1) / float(n - 1);
        for (size_t k = i; k < j; k++)
            out[idx[k]] = mean_r;
        i = j;
    }
    return out;
}

// Map pixel frame index f in [0..num_frames-1] to H3 VAE latent frame index in [0..latent_frames-1].
// H3 encodes 17-frame clips as [1, 4, 4, 4, 4] -> 5 latent frames per clip.
int h3_pixel_to_latent_frame(int f, int latent_frames)
{
    const int clip = f / kVaeClipFrames;
    const int rem = f % kVaeClipFrames;
    const int sub = (rem == 0) ? 0 : (1 + (rem - 1) / kVaeTemporalScale);
    return std::clamp(clip * kVaeClipLatents + sub, 0, std::max(0, latent_frames - 1));
}
} // namespace

CodecPruneMasks compute_codec_ref_prune_masks(
    const std::vector<ncnn::Mat>& frames, int latent_frames, float drop_ratio, bool build_vlm_mask)
{
    CodecPruneMasks out;
    if (frames.empty() || drop_ratio <= 0.f || latent_frames <= 0)
        return out;

    const int w = frames[0].w;
    const int h = frames[0].h;
    const int tok_w = std::max(1, (w / kSpatialScale) / 2);
    const int tok_h = std::max(1, (h / kSpatialScale) / 2);
    const int tok_t = std::max(1, latent_frames);
    const size_t total = size_t(tok_t) * tok_h * tok_w;

    out.tok_t = tok_t;
    out.tok_h = tok_h;
    out.tok_w = tok_w;
    out.keep.assign(total, 1);
    if (build_vlm_mask)
        out.vlm_keep.assign(total, 1);

    if (total <= 1)
    {
        out.kept_dit = (int)total;
        out.kept_vlm = (int)total;
        return out;
    }

    const int mb_w = (w + 15) / 16;
    const int mb_h = (h + 15) / 16;
    std::vector<float> tok_motion(total, 0.f);
    std::vector<float> tok_res(total, 0.f);

    std::vector<float> prev_y;
    for (int f = 0; f < (int)frames.size(); f++)
    {
        std::vector<float> cur_y = extract_luma(frames[f]);
        const int lt = (frames.size() == 1) ? 0 : h3_pixel_to_latent_frame(f, tok_t);
        const size_t t_base = size_t(lt) * tok_h * tok_w;

        for (int ty = 0; ty < tok_h; ty++)
        {
            for (int tx = 0; tx < tok_w; tx++)
            {
                float max_m = 0.f;
                float sum_r = 0.f;
                int cnt = 0;
                for (int dy = 0; dy < 2; dy++)
                {
                    const int by = ty * 2 + dy;
                    if (by >= mb_h)
                        continue;
                    for (int dx = 0; dx < 2; dx++)
                    {
                        const int bx = tx * 2 + dx;
                        if (bx >= mb_w)
                            continue;
                        if (f == 0 || prev_y.empty())
                        {
                            sum_r += intra_16x16_residual(cur_y, w, h, bx, by);
                        }
                        else
                        {
                            float m = 0.f, r = 0.f;
                            inter_16x16_search(cur_y, prev_y, w, h, bx, by, m, r);
                            max_m = std::max(max_m, m);
                            sum_r += r;
                        }
                        cnt++;
                    }
                }
                const float mean_r = cnt > 0 ? (sum_r / float(cnt)) : 0.f;
                const size_t idx = t_base + size_t(ty) * tok_w + tx;
                tok_motion[idx] = std::max(tok_motion[idx], max_m);
                tok_res[idx] = std::max(tok_res[idx], mean_r);
            }
        }
        prev_y = std::move(cur_y);
    }

    // Priority score matching CodecOPSD: r * (1.0 + lam * m), where r, m are percentile ranks in [0, 1].
    const std::vector<float> r_rank = percentile_rank(tok_res);
    const std::vector<float> m_rank = (frames.size() > 1) ? percentile_rank(tok_motion) : std::vector<float>(total, 0.f);
    std::vector<float> score(total, 0.f);
    for (size_t i = 0; i < total; i++)
        score[i] = r_rank[i] * (1.f + m_rank[i]);

    const float clamped_drop = std::clamp(drop_ratio, 0.f, 0.90f);
    const size_t keep_k = std::max<size_t>(1, size_t(std::lround(double(total) * (1.0 - double(clamped_drop)))));

    std::vector<size_t> order(total);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });

    out.keep.assign(total, 0);
    for (size_t i = 0; i < keep_k; i++)
        out.keep[order[i]] = 1;
    out.kept_dit = (int)keep_k;

    if (build_vlm_mask)
    {
        if (frames.size() > 1)
        {
            out.vlm_keep = out.keep;
            out.kept_vlm = out.kept_dit;
        }
        else
        {
            // For pictures, VLM keeps more context (CodecOPSD picture_threshold_scale = 0.25 -> ~50% fewer drops).
            const float vlm_drop = std::clamp(clamped_drop * 0.55f, 0.f, 0.75f);
            const size_t vlm_k = std::max(keep_k, size_t(std::lround(double(total) * (1.0 - double(vlm_drop)))));
            out.vlm_keep.assign(total, 0);
            for (size_t i = 0; i < vlm_k; i++)
                out.vlm_keep[order[i]] = 1;
            out.kept_vlm = (int)vlm_k;
        }
    }
    return out;
}
} // namespace h3
