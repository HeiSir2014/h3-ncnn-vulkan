// SPDX-License-Identifier: Apache-2.0
#include "taeh3.h"
#include "h3_config.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace h3
{
namespace
{
struct Conv2dWeights
{
    int out_c = 0, in_c = 0, kh = 0, kw = 0;
    std::vector<float> weight; // [out_c, in_c, kh, kw]
    std::vector<float> bias;   // [out_c] (optional)
};

bool load_conv2d(std::string& error, const SafeTensors& st, const std::string& prefix, Conv2dWeights& out)
{
    auto wit = st.tensors.find(prefix + ".weight");
    if (wit == st.tensors.end())
        return false;
    const SafeTensor& wt = wit->second;
    if (wt.shape.size() != 4)
    {
        error = "unexpected TAEH3 conv weight rank for " + prefix;
        return false;
    }
    out.out_c = wt.shape[0];
    out.in_c = wt.shape[1];
    out.kh = wt.shape[2];
    out.kw = wt.shape[3];
    out.weight.resize(size_t(wt.elements));
    if (!st.read(wt, 0, wt.elements, out.weight.data()))
    {
        error = "failed reading TAEH3 weight " + prefix;
        return false;
    }
    auto bit = st.tensors.find(prefix + ".bias");
    if (bit != st.tensors.end())
    {
        out.bias.resize(size_t(bit->second.elements));
        if (!st.read(bit->second, 0, bit->second.elements, out.bias.data()))
        {
            error = "failed reading TAEH3 bias " + prefix;
            return false;
        }
    }
    return true;
}

// Direct 2D convolution on planar CHW ncnn::Mat (w, h, c) -> (out_w, out_h, out_c).
ncnn::Mat conv2d_chw(const ncnn::Mat& in, const Conv2dWeights& cw, int stride, int pad, bool relu_after = false)
{
    const int in_w = in.w, in_h = in.h, in_c = in.c;
    const int out_w = (in_w + 2 * pad - cw.kw) / stride + 1;
    const int out_h = (in_h + 2 * pad - cw.kh) / stride + 1;
    ncnn::Mat out(out_w, out_h, cw.out_c);
    if (out.empty())
        return out;

#pragma omp parallel for schedule(static)
    for (int oc = 0; oc < cw.out_c; oc++)
    {
        float* dst = out.channel(oc);
        const float bias = (oc < (int)cw.bias.size()) ? cw.bias[oc] : 0.f;
        const float* w_oc = cw.weight.data() + size_t(oc) * in_c * cw.kh * cw.kw;
        for (int oy = 0; oy < out_h; oy++)
        {
            const int iy0 = oy * stride - pad;
            for (int ox = 0; ox < out_w; ox++)
            {
                const int ix0 = ox * stride - pad;
                float sum = bias;
                for (int ic = 0; ic < in_c; ic++)
                {
                    const float* src = in.channel(ic);
                    const float* w_ic = w_oc + size_t(ic) * cw.kh * cw.kw;
                    for (int ky = 0; ky < cw.kh; ky++)
                    {
                        const int iy = iy0 + ky;
                        if (iy < 0 || iy >= in_h)
                            continue;
                        const float* srow = src + size_t(iy) * in_w;
                        const float* wrow = w_ic + size_t(ky) * cw.kw;
                        for (int kx = 0; kx < cw.kw; kx++)
                        {
                            const int ix = ix0 + kx;
                            if (ix >= 0 && ix < in_w)
                                sum += srow[ix] * wrow[kx];
                        }
                    }
                }
                dst[size_t(oy) * out_w + ox] = relu_after ? std::max(0.f, sum) : sum;
            }
        }
    }
    return out;
}

ncnn::Mat concat_c(const ncnn::Mat& a, const ncnn::Mat& b)
{
    ncnn::Mat out(a.w, a.h, a.c + b.c);
    if (out.empty())
        return out;
    const size_t plane = size_t(a.w) * a.h * sizeof(float);
    for (int c = 0; c < a.c; c++)
        std::memcpy(out.channel(c), a.channel(c), plane);
    for (int c = 0; c < b.c; c++)
        std::memcpy(out.channel(a.c + c), b.channel(c), plane);
    return out;
}

ncnn::Mat pixel_unshuffle_chw(const ncnn::Mat& in, int r)
{
    if (r <= 1)
        return in;
    const int ow = in.w / r, oh = in.h / r, oc = in.c * r * r;
    ncnn::Mat out(ow, oh, oc);
    if (out.empty())
        return out;
    for (int c = 0; c < in.c; c++)
    {
        const float* src = in.channel(c);
        for (int dy = 0; dy < r; dy++)
            for (int dx = 0; dx < r; dx++)
            {
                float* dst = out.channel(c * r * r + dy * r + dx);
                for (int y = 0; y < oh; y++)
                    for (int x = 0; x < ow; x++)
                        dst[size_t(y) * ow + x] = src[size_t(y * r + dy) * in.w + (x * r + dx)];
            }
    }
    return out;
}

struct EncStage
{
    enum Kind { Conv, MemBlock, TPool } kind = Conv;
    Conv2dWeights conv0; // main conv (or TPool conv, or MemBlock conv.0)
    Conv2dWeights conv1; // MemBlock conv.2
    Conv2dWeights conv2; // MemBlock conv.4
    Conv2dWeights skip;  // MemBlock skip (optional 1x1)
    int stride = 1;
};
} // namespace

ncnn::Mat encode_video_taeh3(std::string& error, const std::string& taeh3_path, const std::vector<ncnn::Mat>& frames)
{
    if (frames.empty())
    {
        error = "TAEH3 received empty frames";
        return {};
    }
    SafeTensors st(error, taeh3_path);
    if (!error.empty())
        return {};

    // Discover sequential encoder.<idx> stages from safetensors keys.
    std::map<int, std::string> stage_keys;
    for (const auto& kv : st.tensors)
    {
        if (kv.first.rfind("encoder.", 0) != 0)
            continue;
        size_t dot = kv.first.find('.', 8);
        if (dot == std::string::npos)
            continue;
        char* endp = nullptr;
        long idx = std::strtol(kv.first.substr(8, dot - 8).c_str(), &endp, 10);
        if (endp && *endp == '\0' && idx >= 0)
            stage_keys[(int)idx] = "encoder." + std::to_string(idx);
    }
    if (stage_keys.empty())
    {
        error = "no encoder.* weights found in TAEH3 file: " + taeh3_path;
        return {};
    }

    std::vector<EncStage> stages;
    int first_in_c = 0;
    for (const auto& sk : stage_keys)
    {
        const std::string& pfx = sk.second;
        EncStage s;
        if (st.tensors.count(pfx + ".conv.0.weight"))
        {
            s.kind = EncStage::MemBlock;
            if (!load_conv2d(error, st, pfx + ".conv.0", s.conv0)
                || !load_conv2d(error, st, pfx + ".conv.2", s.conv1)
                || !load_conv2d(error, st, pfx + ".conv.4", s.conv2))
                return {};
            load_conv2d(error, st, pfx + ".skip", s.skip);
        }
        else if (st.tensors.count(pfx + ".conv.weight"))
        {
            s.kind = EncStage::TPool;
            if (!load_conv2d(error, st, pfx + ".conv", s.conv0))
                return {};
            s.stride = std::max(1, s.conv0.in_c / std::max(1, s.conv0.out_c));
        }
        else if (st.tensors.count(pfx + ".weight"))
        {
            s.kind = EncStage::Conv;
            if (!load_conv2d(error, st, pfx, s.conv0))
                return {};
            if (first_in_c == 0)
                first_in_c = s.conv0.in_c;
            // In madebyollin/taehv, spatial 2x downsample Conv2d layers have bias=False (empty bias).
            s.stride = (s.conv0.kh == 3 && s.conv0.bias.empty()) ? 2 : 1;
        }
        else
        {
            continue;
        }
        stages.push_back(std::move(s));
    }
    if (stages.empty())
    {
        error = "cannot parse TAEH3 encoder stages from " + taeh3_path;
        return {};
    }

    // Detect patch_size from first conv in_c = 3 * patch_size^2 (typically 3 or 12 for patch_size=2).
    const int patch_size = std::max(1, int(std::lround(std::sqrt(double(std::max(3, first_in_c)) / 3.0))));
    const bool single_frame = (frames.size() == 1);

    // Prepare [0..1] normalized CHW frames, padded to 17-frame clip + 3-frame head pad (matching taeh3_encode).
    std::vector<ncnn::Mat> seq;
    seq.reserve(frames.size() + 20);
    auto to_unit_rgb = [](const ncnn::Mat& f) -> ncnn::Mat
    {
        ncnn::Mat m(f.w, f.h, 3);
        float max_v = 0.f;
        const size_t n = size_t(f.w) * f.h;
        for (int c = 0; c < 3; c++)
        {
            const float* s = f.channel(c);
            for (size_t i = 0; i < n; i += std::max<size_t>(1, n / 128))
                max_v = std::max(max_v, s[i]);
        }
        const float inv = (max_v > 1.5f) ? (1.f / 255.f) : 1.f;
        for (int c = 0; c < 3; c++)
        {
            const float* s = f.channel(c);
            float* d = m.channel(c);
            for (size_t i = 0; i < n; i++)
                d[i] = std::clamp(s[i] * inv, 0.f, 1.f);
        }
        return m;
    };
    for (int k = 0; k < 3; k++)
        seq.push_back(to_unit_rgb(frames[0]));
    for (const auto& f : frames)
        seq.push_back(to_unit_rgb(f));
    while ((seq.size() - 3) % kVaeClipFrames != 0)
        seq.push_back(seq.back().clone());

    if (patch_size > 1)
        for (auto& f : seq)
            f = pixel_unshuffle_chw(f, patch_size);

    // Run sequential TAEH3 stages across time frames.
    for (size_t si = 0; si < stages.size(); si++)
    {
        const auto& stg = stages[si];
        if (stg.kind == EncStage::Conv)
        {
            const int pad = stg.conv0.kh / 2;
            const bool relu_after = (si + 1 < stages.size());
            for (auto& f : seq)
                f = conv2d_chw(f, stg.conv0, stg.stride, pad, relu_after);
        }
        else if (stg.kind == EncStage::MemBlock)
        {
            std::vector<ncnn::Mat> next;
            next.reserve(seq.size());
            for (size_t t = 0; t < seq.size(); t++)
            {
                ncnn::Mat past;
                if (t == 0)
                {
                    past.create(seq[t].w, seq[t].h, seq[t].c);
                    past.fill(0.f);
                }
                else
                {
                    past = seq[t - 1];
                }
                ncnn::Mat cat = concat_c(seq[t], past);
                ncnn::Mat h = conv2d_chw(cat, stg.conv0, 1, stg.conv0.kh / 2, true);
                h = conv2d_chw(h, stg.conv1, 1, stg.conv1.kh / 2, true);
                h = conv2d_chw(h, stg.conv2, 1, stg.conv2.kh / 2, false);
                ncnn::Mat sk = stg.skip.out_c > 0 ? conv2d_chw(seq[t], stg.skip, 1, 0, false) : seq[t];
                const size_t plane = size_t(h.w) * h.h;
                for (int c = 0; c < h.c; c++)
                {
                    float* hp = h.channel(c);
                    const float* sp = sk.channel(c);
                    for (size_t k = 0; k < plane; k++)
                        hp[k] = std::max(0.f, hp[k] + sp[k]);
                }
                next.push_back(std::move(h));
            }
            seq = std::move(next);
        }
        else if (stg.kind == EncStage::TPool)
        {
            std::vector<ncnn::Mat> next;
            const int s = std::max(1, stg.stride);
            for (size_t t = 0; t + s <= seq.size(); t += s)
            {
                ncnn::Mat cat = seq[t];
                for (int k = 1; k < s; k++)
                    cat = concat_c(cat, seq[t + k]);
                next.push_back(conv2d_chw(cat, stg.conv0, 1, stg.conv0.kh / 2, false));
            }
            seq = std::move(next);
        }
    }

    if (seq.empty())
    {
        error = "TAEH3 produced empty latent sequence";
        return {};
    }
    const int out_t = single_frame ? 1 : std::max(1, (int)seq.size() - 3);
    const int lw = seq[0].w, lh = seq[0].h, lc = seq[0].c;
    ncnn::Mat latent(lw, lh, out_t, lc);
    if (latent.empty())
    {
        error = "cannot allocate TAEH3 output latent";
        return {};
    }
    const size_t plane = size_t(lw) * lh;
    for (int c = 0; c < lc; c++)
    {
        float* dst = latent.channel(c);
        for (int t = 0; t < out_t; t++)
            std::memcpy(dst + size_t(t) * plane, seq[t].channel(c), plane * sizeof(float));
    }
    std::fprintf(stderr, "[CodecOPSD] TAEH3 encoded %zu frame(s) -> latent %dx%dx%dx%d\n",
        frames.size(), lw, lh, out_t, lc);
    return latent;
}
} // namespace h3
