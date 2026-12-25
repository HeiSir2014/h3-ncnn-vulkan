// SPDX-License-Identifier: Apache-2.0
#include "vae.h"
#include "image_io.h"
#include "vae_tiles.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace h3
{
namespace
{
bool get_video_tile_rope(std::string& error, int frames, int x_size, int y_size, ncnn::Mat& out_cos, ncnn::Mat& out_sin)
{
    static std::mutex rope_mu;
    static int cached_f = 0, cached_x = 0, cached_y = 0;
    static ncnn::Mat cached_cos, cached_sin;
    std::lock_guard<std::mutex> lock(rope_mu);
    if (cached_f != frames || cached_x != x_size || cached_y != y_size || cached_cos.empty() || cached_sin.empty())
    {
        const int rows = frames * x_size * y_size;
        ncnn::Mat cosine(48, rows + 5, 1), sine(48, rows + 5, 1);
        if (cosine.empty() || sine.empty())
        {
            error = "cannot allocate video decoder RoPE tables";
            return false;
        }
        float frequency[8];
        for (int i = 0; i < 8; i++)
            frequency[i] = 1.f / std::pow(100.f, (float)i / 8);
        for (int row = 0; row < rows + 5; row++)
        {
            float* cos_row = cosine.channel(0).row(row);
            float* sin_row = sine.channel(0).row(row);
            float pos[3] = {};
            if (row < rows)
            {
                const int t = row / (x_size * y_size), h = (row / x_size) % y_size, w = row % x_size;
                pos[0] = 2.f * ((t + 0.5f) / frames) - 1.f;
                pos[1] = 2.f * ((h + 0.5f) / y_size) - 1.f;
                pos[2] = 2.f * ((w + 0.5f) / x_size) - 1.f;
            }
            for (int axis = 0; axis < 3; axis++)
                for (int f = 0; f < 8; f++)
                {
                    const int j = axis * 8 + f;
                    const float angle = (6.28318530717958647692f * pos[axis]) * frequency[f];
                    cos_row[j] = cos_row[j + 24] = std::cos(angle);
                    sin_row[j] = sin_row[j + 24] = std::sin(angle);
                }
        }
        cached_f = frames; cached_x = x_size; cached_y = y_size;
        cached_cos = cosine; cached_sin = sine;
    }
    out_cos = cached_cos;
    out_sin = cached_sin;
    return true;
}

ncnn::Mat decode_video_tile(std::string& error, const ncnn::Net& net, const ncnn::Mat& video, int start,
    const TileSpan& x, const TileSpan& y, ReusableWorkspace* workspace)
{
    const int frames = kVaeClipLatents + kVaeTailLatents;
    const int rows = frames * x.size * y.size;
    ncnn::Mat cosine, sine;
    if (!get_video_tile_rope(error, frames, x.size, y.size, cosine, sine))
        return {};
    ncnn::Mat input(kVideoLatentChannels, rows);
    if (input.empty())
    {
        error = "cannot allocate video decoder inputs";
        return {};
    }
    for (int row = 0; row < rows; row++)
    {
        const int t = row / (x.size * y.size), h = (row / x.size) % y.size, w = row % x.size;
        float* values = input.row(row);
        for (int c = 0; c < kVideoLatentChannels; c++)
            values[c] = video.channel(c).depth(start + t).row(y.start + h)[x.start + w];
    }

    std::vector<ncnn::Mat> outputs;
    if (!run_model(error, net, { { "in0", input }, { "in1", cosine }, { "in2", sine } }, { "out0" }, outputs, false, workspace))
        return {};
    const ncnn::Mat& patches = outputs[0];
    if (patches.dims != 2 || patches.h != rows || patches.w != 3 * kVaeTemporalScale * kSpatialScale * kSpatialScale)
    {
        error = "unexpected video decoder output shape";
        return {};
    }

    ncnn::Mat clip(x.size * kSpatialScale, y.size * kSpatialScale, frames * kVaeTemporalScale, 3);
    if (clip.empty())
    {
        error = "cannot allocate decoded video tile";
        return {};
    }
    for (int t = 0, row = 0; t < frames; t++)
        for (int h = 0; h < y.size; h++)
            for (int w = 0; w < x.size; w++, row++)
            {
                const float* values = patches.row(row);
                for (int c = 0; c < 3; c++)
                    for (int pt = 0; pt < kVaeTemporalScale; pt++)
                        for (int py = 0; py < kSpatialScale; py++, values += kSpatialScale)
                        {
                            float* dest = clip.channel(c).depth(t * kVaeTemporalScale + pt).row(h * kSpatialScale + py);
                            std::memcpy(dest + w * kSpatialScale, values, kSpatialScale * sizeof(float));
                        }
            }
    return clip;
}
}

bool decode_video(std::string& error, H3ModelSet& models, ncnn::Mat& video, const WriteFrame& write_frame,
    const std::function<void()>& on_loaded)
{
    using Clock = std::chrono::steady_clock;
    const auto t_vae_load = Clock::now();
    const auto* net = models.prepare(error, Component::VideoDecoder);
    if (!net)
        return false;
    const double vae_load_s = std::chrono::duration<double>(Clock::now() - t_vae_load).count();
    if (on_loaded)
        on_loaded();
    double vae_gpu_s = 0.0, vae_enc_s = 0.0;
    for (int c = 0; c < kVideoLatentChannels; c++)
    {
        float* channel = video.channel(c);
        for (int i = 0; i < video.w * video.h * video.d; i++)
            channel[i] = channel[i] * kVideoLatentStd[c] + kVideoLatentMean[c];
    }
    const auto horizontal = split_tiles(video.w), vertical = split_tiles(video.h);
    const int width = video.w * kSpatialScale, height = video.h * kSpatialScale;
    ncnn::Mat previous;
    ncnn::Mat frame(width, height, (size_t)3, 3);
    if (frame.empty())
    {
        error = "cannot allocate video frame";
        return false;
    }

    // Strip the head padding from both the main clip and the overlapping tail.
    const int tail_start = kVaeClipLatents * kVaeTemporalScale + kVaeHeadPadding;
    const int clip_length = (kVaeClipLatents + kVaeTailLatents) * kVaeTemporalScale;
    const int chunks = (video.d - kVaeTailLatents) / kVaeClipLatents;
    auto workspace = make_reusable_workspace(models.device());
    for (int i = 0; i < chunks; i++)
    {
        std::vector<ncnn::Mat> tiles;
        const auto t_gpu = Clock::now();
        for (const auto& y : vertical)
            for (const auto& x : horizontal)
            {
                ncnn::Mat tile = decode_video_tile(error, *net, video, i * kVaeClipLatents, x, y, workspace.get());
                if (tile.empty())
                    return false;
                tiles.push_back(tile);
            }
        vae_gpu_s += std::chrono::duration<double>(Clock::now() - t_gpu).count();
        ncnn::Mat clip(width, height, clip_length, 3);
        if (clip.empty())
        {
            error = "cannot allocate decoded video clip";
            return false;
        }
        copy_tiles(clip, horizontal, vertical, tiles, kSpatialScale);
        const int count = kVaeClipFrames + (i + 1 == chunks ? kVaeTailFrames : 0);
        for (int t = 0; t < count; t++)
        {
            const int offset = t < kVaeClipFrames ? t + kVaeHeadPadding : tail_start + t - kVaeClipFrames;
            for (int c = 0; c < 3; c++)
            {
                const float* current = clip.channel(c).depth(offset);
                const float* old = i > 0 && t < kVaeTailFrames
                    ? static_cast<const float*>(previous.channel(c).depth(tail_start + t))
                    : nullptr;
                const float weight = (float)t / kVaeTailFrames;
                auto* dest = static_cast<unsigned char*>(frame.data);
                for (int p = 0; p < width * height; p++)
                {
                    const float value = old ? old[p] * (1.f - weight) + current[p] * weight : current[p];
                    const float rgb = value * kPixelStd[c] + kPixelMean[c];
                    if (!std::isfinite(rgb))
                    {
                        error = "non-finite video decoder output";
                        return false;
                    }
                    dest[p * 3 + c] = (unsigned char)std::lround(std::clamp(rgb, 0.f, 1.f) * 255.f);
                }
            }
            const auto t_enc = Clock::now();
            if (!write_frame(error, frame))
                return false;
            vae_enc_s += std::chrono::duration<double>(Clock::now() - t_enc).count();
        }
        previous = clip;
        std::fprintf(stderr, "video VAE %d/%d\n", i + 1, chunks);
    }
    std::fprintf(stderr, "video VAE breakdown: load %.2f s, gpu %.2f s, encode %.2f s\n", vae_load_s, vae_gpu_s, vae_enc_s);
    return true;
}

bool StreamingVideoVae::init(std::string& error, H3ModelSet& models, int latent_w, int latent_h, int total_latents)
{
    net_ = models.prepare_sidecar_vae(error);
    if (!net_)
        return false;
    latent_w_ = latent_w;
    latent_h_ = latent_h;
    total_latents_ = total_latents;
    width_ = latent_w * kSpatialScale;
    height_ = latent_h * kSpatialScale;
    total_chunks_ = (total_latents - kVaeTailLatents) / kVaeClipLatents;
    next_chunk_ = 0;
    decoded_frames_ = 0;
    gpu_s_ = 0.0;
    enc_s_ = 0.0;
    previous_.release();
    frame_.create(width_, height_, (size_t)3, 3);
    if (frame_.empty() || total_chunks_ <= 0)
    {
        net_ = nullptr;
        return false;
    }
    workspace_ = make_reusable_workspace(models.device());
    return true;
}

bool StreamingVideoVae::decode_ready(std::string& error, const ncnn::Mat& video_patch, int video_start,
    int committed_latents, const WriteFrame& write_frame, const std::string& preview_dir)
{
    if (!net_)
        return true;
    using Clock = std::chrono::steady_clock;
    const auto horizontal = split_tiles(latent_w_), vertical = split_tiles(latent_h_);
    const int tail_start = kVaeClipLatents * kVaeTemporalScale + kVaeHeadPadding;
    const int clip_length = (kVaeClipLatents + kVaeTailLatents) * kVaeTemporalScale;
    const int slice_lat = kVaeClipLatents + kVaeTailLatents;
    const int w_tok = latent_w_ / 2, h_tok = latent_h_ / 2, hw_tok = w_tok * h_tok;

    while (next_chunk_ < total_chunks_)
    {
        const int lat_begin = next_chunk_ * kVaeClipLatents;
        const int lat_end = lat_begin + slice_lat;
        const bool is_final = (next_chunk_ + 1 == total_chunks_);
        if (is_final ? (committed_latents < total_latents_) : (committed_latents < lat_end))
            break;

        // Deep-copy & unpatchify ONLY this 6-latent-frame slice so global DPB video latents are NEVER mutated!
        ncnn::Mat local_slice(latent_w_, latent_h_, slice_lat, kVideoLatentChannels);
        if (local_slice.empty())
        {
            error = "cannot allocate streaming VAE latent slice";
            return false;
        }
        for (int f = 0; f < slice_lat; f++)
        {
            const int src_f = std::min(lat_begin + f, total_latents_ - 1);
            for (int ty = 0; ty < h_tok; ty++)
            {
                for (int tx = 0; tx < w_tok; tx++)
                {
                    const float* row = video_patch.row(video_start + src_f * hw_tok + ty * w_tok + tx);
                    for (int c = 0; c < kVideoLatentChannels; c++)
                    {
                        float* plane = local_slice.channel(c).depth(f);
                        const float sc = kVideoLatentStd[c], mn = kVideoLatentMean[c];
                        plane[(ty * 2 + 0) * latent_w_ + tx * 2 + 0] = row[c * 4 + 0] * sc + mn;
                        plane[(ty * 2 + 0) * latent_w_ + tx * 2 + 1] = row[c * 4 + 1] * sc + mn;
                        plane[(ty * 2 + 1) * latent_w_ + tx * 2 + 0] = row[c * 4 + 2] * sc + mn;
                        plane[(ty * 2 + 1) * latent_w_ + tx * 2 + 1] = row[c * 4 + 3] * sc + mn;
                    }
                }
            }
        }

        std::vector<ncnn::Mat> tiles;
        const auto t_gpu = Clock::now();
        for (const auto& y : vertical)
            for (const auto& x : horizontal)
            {
                ncnn::Mat tile = decode_video_tile(error, *net_, local_slice, 0, x, y, workspace_.get());
                if (tile.empty())
                    return false;
                tiles.push_back(tile);
            }
        gpu_s_ += std::chrono::duration<double>(Clock::now() - t_gpu).count();

        ncnn::Mat clip(width_, height_, clip_length, 3);
        if (clip.empty())
        {
            error = "cannot allocate streaming decoded video clip";
            return false;
        }
        copy_tiles(clip, horizontal, vertical, tiles, kSpatialScale);
        const int count = kVaeClipFrames + (is_final ? kVaeTailFrames : 0);
        for (int t = 0; t < count; t++)
        {
            const int offset = t < kVaeClipFrames ? t + kVaeHeadPadding : tail_start + t - kVaeClipFrames;
            for (int c = 0; c < 3; c++)
            {
                const float* current = clip.channel(c).depth(offset);
                const float* old = next_chunk_ > 0 && t < kVaeTailFrames
                    ? static_cast<const float*>(previous_.channel(c).depth(tail_start + t))
                    : nullptr;
                const float weight = (float)t / kVaeTailFrames;
                auto* dest = static_cast<unsigned char*>(frame_.data);
                for (int p = 0; p < width_ * height_; p++)
                {
                    const float value = old ? old[p] * (1.f - weight) + current[p] * weight : current[p];
                    const float rgb = value * kPixelStd[c] + kPixelMean[c];
                    if (!std::isfinite(rgb))
                    {
                        error = "non-finite streaming video decoder output";
                        return false;
                    }
                    dest[p * 3 + c] = (unsigned char)std::lround(std::clamp(rgb, 0.f, 1.f) * 255.f);
                }
            }
            const auto t_enc = Clock::now();
            if (!write_frame(error, frame_))
                return false;
            enc_s_ += std::chrono::duration<double>(Clock::now() - t_enc).count();
            decoded_frames_++;
        }
        previous_ = clip;
        next_chunk_++;
        std::fprintf(stderr, "[StreamVAE] chunk %d/%d decoded live (%d frames, gpu=%.1fs)\n",
            next_chunk_, total_chunks_, decoded_frames_, gpu_s_);

        if (!preview_dir.empty())
        {
            std::error_code ec;
            std::filesystem::create_directories(preview_dir, ec);
            const auto tmp_p = std::filesystem::path(preview_dir) / "latest.tmp.png";
            const auto lat_p = std::filesystem::path(preview_dir) / "latest.png";
            std::string pe;
            if (save_rgb_png(pe, tmp_p.string(), static_cast<const unsigned char*>(frame_.data), width_, height_))
                std::filesystem::rename(tmp_p, lat_p, ec);
        }
    }
    return true;
}
}
