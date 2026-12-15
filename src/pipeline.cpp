// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "audio_vae.h"
#include "condition_tables.h"
#include "dwd_decoder.h"
#include "image_io.h"
#include "latent_upscaler.h"
#include "lora.h"
#include "reference_input.h"
#include "reference_kv.h"
#include "relay_vsr.h"
#include "runtime.h"
#include "scheduler.h"
#include "text_encoder.h"
#include "transformer.h"
#include "vae.h"
#include "vae_encoder.h"
#include "video_io.h"

#include <gpu.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <list>
#include <map>
#include <unordered_map>

namespace h3
{
namespace
{
using Clock = std::chrono::steady_clock;

struct Clip
{
    MemoryWorkload workload;
    PromptInput prompt;
    std::vector<Condition> conditions;
    std::vector<VisionResult> vision;
    ncnn::Mat grids, text, video, audio, dwd_hidden;
    std::vector<PromptInput> md_prompts;
    std::vector<ncnn::Mat> md_texts;
    std::array<ncnn::Mat, 2> waveform;
    int bank = 0;
    int audio_start = 0;
    int md_window_frames = 0;
    int md_overlap_frames = 22;
    std::string md_blend = "pin";
    float dwd_time = 0.f;
    int dwd_lw = 0, dwd_lh = 0, dwd_lt = 0;
};

struct Bank
{
    ModulationBank data;
    std::vector<std::vector<float>> schedule;
    int preset = -1;
    bool needs_build = false;
};

struct TextConditionCache
{
    static constexpr size_t kMaxEntries = 16;
    std::list<std::pair<std::string, ncnn::Mat>> lru;
    std::unordered_map<std::string, decltype(lru)::iterator> index;

    bool get(const std::string& key, ncnn::Mat& out)
    {
        auto it = index.find(key);
        if (it == index.end())
            return false;
        lru.splice(lru.begin(), lru, it->second);
        out = it->second->second.clone();
        return !out.empty();
    }

    void put(const std::string& key, const ncnn::Mat& val)
    {
        if (val.empty())
            return;
        auto it = index.find(key);
        if (it != index.end())
        {
            it->second->second = val.clone();
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        if (lru.size() >= kMaxEntries)
        {
            index.erase(lru.back().first);
            lru.pop_back();
        }
        lru.emplace_front(key, val.clone());
        index[key] = lru.begin();
    }
};

std::string text_cache_disk_path(const std::string& model_dir, const std::string& key)
{
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    for (unsigned char c : key)
    {
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 ^ c) * 0xbf58476d1ce4e5b9ULL;
    }
    char hex[36];
    std::snprintf(hex, sizeof(hex), "%016llx%016llx.bin",
        (unsigned long long)h1, (unsigned long long)h2);
    return model_dir + "/text_encoder/cache/" + hex;
}

bool load_text_cache_disk(const std::string& path, ncnn::Mat& out)
{
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f)
        return false;
    uint32_t hdr[6] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x48335443u || hdr[1] != 2u || hdr[5] != 4u || hdr[2] == 0 || hdr[3] == 0 || hdr[2] > 65536 || hdr[3] > 65536)
        return false;
    ncnn::Mat mat((int)hdr[2], (int)hdr[3]);
    if (mat.empty())
        return false;
    const size_t bytes = (size_t)hdr[2] * hdr[3] * sizeof(float);
    f.read(reinterpret_cast<char*>(mat.data), (std::streamsize)bytes);
    if (!f || (size_t)f.gcount() != bytes)
        return false;
    out = std::move(mat);
    return true;
}

void save_text_cache_disk(const std::string& path, const ncnn::Mat& mat)
{
    if (mat.empty() || mat.dims != 2 || mat.elemsize != 4u)
        return;
    std::error_code ec;
    const auto p = std::filesystem::u8path(path);
    std::filesystem::create_directories(p.parent_path(), ec);
    const auto tmp = std::filesystem::u8path(path + ".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f)
            return;
        const uint32_t hdr[6] = { 0x48335443u, (uint32_t)mat.dims, (uint32_t)mat.w, (uint32_t)mat.h, (uint32_t)mat.c, (uint32_t)mat.elemsize };
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(mat.data), (std::streamsize)((size_t)mat.w * mat.h * sizeof(float)));
        if (!f)
        {
            std::filesystem::remove(tmp, ec);
            return;
        }
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec)
        std::filesystem::remove(tmp, ec);
}

TextConditionCache& text_condition_cache()
{
    static TextConditionCache cache;
    return cache;
}

std::string clip_text_cache_key(const std::string& model_dir, const PromptInput& prompt)
{
    std::string key = model_dir;
    key.push_back('\x1f');
    key.append(std::to_string(prompt.ids.size()));
    key.push_back(':');
    for (int id : prompt.ids)
    {
        key.append(std::to_string(id));
        key.push_back(',');
    }
    key.push_back('\x1f');
    key.append(std::to_string(prompt.blocks.size()));
    for (const auto& block : prompt.blocks)
    {
        key.push_back('|');
        key.append(std::to_string(block.width));
        key.push_back('x');
        key.append(std::to_string(block.height));
        key.push_back('x');
        key.append(std::to_string(block.frames.size()));
        for (const auto& frame : block.frames)
        {
            if (frame.empty())
                continue;
            const uint8_t* p = reinterpret_cast<const uint8_t*>(frame.data);
            const size_t n = std::min<size_t>((size_t)frame.total() * frame.elemsize, 65536);
            uint64_t h = 14695981039346656037ULL;
            for (size_t i = 0; i < n; i += 17)
                h = (h ^ p[i]) * 1099511628211ULL;
            key.push_back('#');
            key.append(std::to_string(h));
        }
    }
    return key;
}

bool encode_vision(std::string& error, H3ModelSet& models, std::vector<Clip>& clips)
{
    if (std::none_of(clips.begin(), clips.end(), [](const Clip& clip) { return !clip.prompt.blocks.empty(); }))
        return true;
    VisionEncoder encoder(error, models);
    if (!error.empty())
        return false;

    std::map<const void*, VisionResult> features;
    for (auto& clip : clips)
    {
        auto& blocks = clip.prompt.blocks;
        if (blocks.empty())
            continue;
        clip.grids.create(3, (int)blocks.size());
        if (clip.grids.empty())
        {
            error = "cannot allocate vision grids";
            return false;
        }
        for (size_t i = 0; i < blocks.size(); i++)
        {
            const auto& block = blocks[i];
            const void* key = clips.size() > 1 ? block.frames[0].data : nullptr;
            const int h = block.height / 16, w = block.width / 16;
            float* grid = clip.grids.row((int)i);
            grid[0] = 1.f;
            grid[1] = h;
            grid[2] = w;
            const auto cached = features.find(key);
            if (cached != features.end())
            {
                clip.vision.push_back(cached->second);
                continue;
            }

            const auto pixels = prepare_vision_patches(error, block);
            if (pixels.empty())
                return false;
            auto result = encoder.encode(error, pixels, h, w);
            if (!error.empty())
                return false;
            if (key)
                features.emplace(key, result);
            clip.vision.push_back(std::move(result));
        }
        blocks.clear();
    }
    return true;
}

bool encode_text(std::string& error, H3ModelSet& models, std::vector<Clip>& clips)
{
    TextEncoder encoder(models);
    for (auto& clip : clips)
    {
        const auto& ids = clip.prompt.ids;
        ncnn::Mat input((int)ids.size());
        if (input.empty())
        {
            error = "cannot allocate prompt tokens";
            return false;
        }
        for (int i = 0; i < input.w; i++)
            input[i] = (float)ids[i];
        clip.text = encoder.encode(error, input, clip.vision, clip.grids);
        if (clip.text.empty())
            return false;
        clip.md_texts.clear();
        clip.md_texts.reserve(clip.md_prompts.size());
        for (auto& bp : clip.md_prompts)
        {
            ncnn::Mat b_in((int)bp.ids.size());
            if (b_in.empty())
            {
                error = "cannot allocate beat prompt tokens";
                return false;
            }
            for (int i = 0; i < b_in.w; i++)
                b_in[i] = (float)bp.ids[i];
            ncnn::Mat b_out = encoder.encode(error, b_in, {}, {});
            if (b_out.empty())
                return false;
            clip.md_texts.push_back(std::move(b_out));
            bp.ids = {};
        }
        clip.vision = {};
        clip.grids.release();
        clip.prompt.ids = {};
    }
    return true;
}

bool encode_references(std::string& error, H3ModelSet& models, std::vector<Clip>& clips)
{
    struct EncodedFrame
    {
        ncnn::Mat rgb, latent;
    };
    for (ReferenceKind kind : { ReferenceKind::Image, ReferenceKind::Video })
    {
        std::map<const void*, EncodedFrame> encoded;
        for (auto& clip : clips)
            for (auto& condition : clip.conditions)
            {
                if (condition.kind != kind)
                    continue;
                const void* key = clips.size() > 1 ? condition.frames.front().data : nullptr;
                const auto cached = encoded.find(key);
                if (cached != encoded.end())
                    condition.video = cached->second.latent;
                else
                {
                    condition.video = encode_video(error, models, condition.frames);
                    if (condition.video.empty())
                        return false;
                    if (key)
                        encoded.emplace(key, EncodedFrame { condition.frames.front(), condition.video });
                }
                condition.frames.clear();
            }
    }
    for (auto& clip : clips)
        for (auto& condition : clip.conditions)
        {
            if (condition.samples[0].empty())
                continue;
            condition.audio = encode_audio(error, models, condition.samples);
            if (condition.audio.empty())
                return false;
            condition.samples = {};
        }
    return true;
}

void fill_video_noise(GaussianNoise& noise, ncnn::Mat& video, bool condition)
{
    const size_t channel_size = (size_t)video.w * video.h * video.d;
    std::vector<float> values(channel_size * video.c);
    noise.fill(values.data(), values.size());
    for (int c = 0; c < video.c; c++)
    {
        float* channel = video.channel(c);
        const float* samples = values.data() + c * channel_size;
        if (condition)
            for (size_t i = 0; i < channel_size; i++)
                channel[i] = kConditionTime * channel[i] + (1.f - kConditionTime) * samples[i];
        else
            std::copy_n(samples, channel_size, channel);
    }
}

double elapsed_seconds(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool video_ok(int status, std::string& error)
{
    if (status == VideoOk)
        return true;
    error = video_error_message(status);
    return false;
}

int aligned_frames(std::string& error, int requested)
{
    if (requested > kMaxClipFrames)
    {
        error = "a segment supports up to " + std::to_string(kMaxClipFrames)
            + " frames. Use intermediate FL2VA keyframes for longer videos";
        return 0;
    }
    if (requested <= kVaeTailFrames)
    {
        error = "aligned frame count must include at least one VAE clip (22 frames)";
        return 0;
    }
    const int align = kVaeTailFrames + kVaeClipFrames - requested % kVaeClipFrames;
    return requested + align % kVaeClipFrames;
}

ncnn::Mat resize_video_latent(const ncnn::Mat& src, int dst_w, int dst_h)
{
    if (src.empty() || (src.w == dst_w && src.h == dst_h))
        return src.clone();
    ncnn::Mat dst(dst_w, dst_h, src.d, src.c);
    if (dst.empty())
        return {};
    const float scale_x = (float)src.w / (float)dst_w;
    const float scale_y = (float)src.h / (float)dst_h;
    for (int c = 0; c < src.c; c++)
    {
        for (int f = 0; f < src.d; f++)
        {
            const float* sp = src.channel(c).depth(f);
            float* dp = dst.channel(c).depth(f);
            for (int y = 0; y < dst_h; y++)
            {
                const float sy = std::clamp((y + 0.5f) * scale_y - 0.5f, 0.f, (float)(src.h - 1));
                const int y0 = (int)std::floor(sy);
                const int y1 = std::min(y0 + 1, src.h - 1);
                const float wy = sy - (float)y0;
                const float* row0 = sp + (size_t)y0 * src.w;
                const float* row1 = sp + (size_t)y1 * src.w;
                float* drow = dp + (size_t)y * dst_w;
                for (int x = 0; x < dst_w; x++)
                {
                    const float sx = std::clamp((x + 0.5f) * scale_x - 0.5f, 0.f, (float)(src.w - 1));
                    const int x0 = (int)std::floor(sx);
                    const int x1 = std::min(x0 + 1, src.w - 1);
                    const float wx = sx - (float)x0;
                    const float v0 = row0[x0] + wx * (row0[x1] - row0[x0]);
                    const float v1 = row1[x0] + wx * (row1[x1] - row1[x0]);
                    drow[x] = v0 + wy * (v1 - v0);
                }
            }
        }
    }
    return dst;
}

// Official MiniMax-H3 24x3 latent-to-RGB projection for <3ms 0-VAE live denoising previews.
constexpr float kH3LatentRgb[24][3] = {
    { -0.018555f,  0.024344f, -0.017536f },
    {  0.150164f,  0.137244f,  0.129221f },
    {  0.027367f, -0.050369f, -0.208606f },
    { -0.000793f, -0.164622f, -0.323161f },
    { -0.048556f,  0.013970f, -0.074286f },
    {  0.011740f,  0.014172f, -0.006906f },
    {  0.061517f,  0.061212f,  0.110025f },
    {  0.035321f,  0.086879f,  0.110059f },
    { -0.017426f,  0.002997f,  0.035356f },
    {  0.531539f,  0.548819f,  0.624404f },
    { -0.024968f, -0.040234f, -0.034302f },
    { -0.032549f, -0.029096f, -0.017221f },
    {  0.022609f,  0.020286f,  0.050661f },
    { -0.084001f, -0.038131f, -0.020805f },
    { -0.018830f,  0.010412f,  0.061120f },
    {  0.020777f,  0.011196f, -0.030994f },
    { -0.008390f, -0.012201f, -0.025687f },
    { -0.013281f, -0.002924f,  0.006331f },
    {  0.000260f,  0.001833f, -0.011038f },
    {  0.105471f,  0.100482f,  0.132106f },
    {  0.016529f,  0.015213f,  0.009999f },
    { -0.014015f, -0.017438f, -0.019134f },
    { -0.033787f, -0.009984f, -0.019725f },
    {  0.004224f,  0.017284f,  0.027196f },
};
constexpr float kH3LatentRgbBias[3] = { 0.057426f, -0.022078f, -0.071449f };

void write_latent_preview(const std::string& dir, int step_idx, int total_steps, float sigma,
    const ncnn::Mat& video, const ncnn::Mat& video_vel, int video_start, int latent_w, int latent_h, int latent_frames)
{
    if (dir.empty() || latent_frames <= 0 || latent_w <= 0 || latent_h <= 0)
        return;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    const int h_tok = latent_h / 2, w_tok = latent_w / 2, hw_tok = h_tok * w_tok;
    const int vel_offset = video_vel.h - (video.h - video_start);
    const int sample_t[3] = { 0, latent_frames / 2, latent_frames - 1 };
    constexpr int kScale = 4;
    constexpr int kGap = 4;
    const int pw = latent_w * kScale, ph = latent_h * kScale;
    const int out_w = pw * 3 + kGap * 2, out_h = ph;
    std::vector<unsigned char> canvas(size_t(out_w) * out_h * 3, 24);
    std::vector<float> panel(size_t(latent_w) * latent_h * 3);

    for (int p = 0; p < 3; p++)
    {
        const int t = sample_t[p];
        for (int y = 0; y < latent_h; y++)
            for (int x = 0; x < latent_w; x++)
            {
                const int row_rel = t * hw_tok + (y / 2) * w_tok + (x / 2);
                const int sub = (y & 1) * 2 + (x & 1);
                const float* xr = video.row(video_start + row_rel);
                const float* vr = video_vel.row(vel_offset + row_rel);
                float r = kH3LatentRgbBias[0], g = kH3LatentRgbBias[1], b = kH3LatentRgbBias[2];
                for (int c = 0; c < kVideoLatentChannels; c++)
                {
                    const float x0 = xr[c * 4 + sub] + sigma * vr[c * 4 + sub];
                    r += x0 * kH3LatentRgb[c][0];
                    g += x0 * kH3LatentRgb[c][1];
                    b += x0 * kH3LatentRgb[c][2];
                }
                float* dst = &panel[(size_t(y) * latent_w + x) * 3];
                dst[0] = std::clamp(r * 0.5f + 0.5f, 0.f, 1.f);
                dst[1] = std::clamp(g * 0.5f + 0.5f, 0.f, 1.f);
                dst[2] = std::clamp(b * 0.5f + 0.5f, 0.f, 1.f);
            }
        // 4x bilinear upscale into the 3-panel contact strip.
        const int ox = p * (pw + kGap);
        for (int dy = 0; dy < ph; dy++)
        {
            const float sy = std::clamp((dy + 0.5f) / kScale - 0.5f, 0.f, float(latent_h - 1));
            const int y0 = int(std::floor(sy)), y1 = std::min(y0 + 1, latent_h - 1);
            const float wy = sy - y0;
            for (int dx = 0; dx < pw; dx++)
            {
                const float sx = std::clamp((dx + 0.5f) / kScale - 0.5f, 0.f, float(latent_w - 1));
                const int x0 = int(std::floor(sx)), x1 = std::min(x0 + 1, latent_w - 1);
                const float wx = sx - x0;
                const float* c00 = &panel[(size_t(y0) * latent_w + x0) * 3];
                const float* c10 = &panel[(size_t(y0) * latent_w + x1) * 3];
                const float* c01 = &panel[(size_t(y1) * latent_w + x0) * 3];
                const float* c11 = &panel[(size_t(y1) * latent_w + x1) * 3];
                unsigned char* out = &canvas[(size_t(dy) * out_w + ox + dx) * 3];
                for (int ch = 0; ch < 3; ch++)
                {
                    const float top = c00[ch] + wx * (c10[ch] - c00[ch]);
                    const float bot = c01[ch] + wx * (c11[ch] - c01[ch]);
                    out[ch] = static_cast<unsigned char>(std::lround(std::clamp(top + wy * (bot - top), 0.f, 1.f) * 255.f));
                }
            }
        }
    }

    char fname[64];
    std::snprintf(fname, sizeof(fname), "step_%02d.png", step_idx);
    const auto step_p = std::filesystem::path(dir) / fname;
    const auto tmp_p = std::filesystem::path(dir) / "latest.tmp.png";
    const auto latest_p = std::filesystem::path(dir) / "latest.png";
    std::string png_err;
    if (save_rgb_png(png_err, step_p.string(), canvas.data(), out_w, out_h))
    {
        if (save_rgb_png(png_err, tmp_p.string(), canvas.data(), out_w, out_h))
            std::filesystem::rename(tmp_p, latest_p, ec);
        std::fprintf(stderr, "[PREVIEW] step=%d/%d sigma=%.4f path=%s\n", step_idx, total_steps, sigma, step_p.string().c_str());
    }
}

bool sample_clip(std::string& error, H3ModelSet& models, Component component, ModulationBank& bank,
    const std::vector<float>& video_sigmas, const std::vector<float>& audio_sigmas,
    uint64_t seed, bool shared_keyframes, float draft_scale, int draft_steps_req,
    const std::string& latent_upscaler, int sparse_attn, const std::string& preview_dir,
    Sampler sampler, Clip& clip)
{
    const auto& workload = clip.workload;
    const int width = workload.width, height = workload.height;
    const int latent_frames = video_latent_frames(workload.frames);
    const int audio_frames = workload.audio_frames;
    const bool reference = workload.ref2va;
    auto& conditions = clip.conditions;
    const int latent_w = width / kSpatialScale, latent_h = height / kSpatialScale;
    const int total_steps = (int)video_sigmas.size() - 1;

    int draft_w = width, draft_h = height;
    int draft_steps = 0;
    if (draft_scale > 0.f && draft_scale < 1.f && total_steps >= 2)
    {
        draft_w = std::max(64, (int)std::lround(width * draft_scale / 32.f) * 32);
        draft_h = std::max(64, (int)std::lround(height * draft_scale / 32.f) * 32);
        if (draft_w < width || draft_h < height)
        {
            draft_steps = draft_steps_req > 0 ? std::min(draft_steps_req, total_steps - 1) : (total_steps / 2);
            if (draft_steps <= 0)
                draft_steps = 0;
        }
    }
    const bool two_stage = draft_steps > 0;
    const int draft_latent_w = draft_w / kSpatialScale, draft_latent_h = draft_h / kSpatialScale;

    auto full_tags = clip.prompt.tags;
    auto layout = make_transformer_layout(
        std::move(clip.prompt.tags), conditions, latent_w, latent_h, latent_frames, audio_frames, reference);
    ncnn::Mat video(4 * kVideoLatentChannels, layout.video_rows),
        audio(kAudioLatentChannels, layout.condition_audio_rows + 2 * audio_frames);
    if (video.empty() || audio.empty())
    {
        error = "cannot allocate sampling latents";
        return false;
    }

    GaussianNoise noise(seed);
    int video_start = 0, audio_start = 0;
    std::vector<Condition> draft_conditions;
    if (two_stage)
    {
        draft_conditions.reserve(conditions.size());
        for (const auto& condition : conditions)
        {
            Condition dc = condition;
            if (!reference && !condition.video.empty())
            {
                dc.video = resize_video_latent(condition.video, draft_latent_w, draft_latent_h);
                if (dc.video.empty())
                {
                    error = "cannot resize keyframe latent for draft stage";
                    return false;
                }
            }
            draft_conditions.push_back(std::move(dc));
        }
    }

    for (auto& condition : conditions)
    {
        if (!condition.video.empty())
        {
            ncnn::Mat noisy = shared_keyframes ? condition.video.clone() : condition.video;
            if (noisy.empty())
            {
                error = "cannot allocate a keyframe latent";
                return false;
            }
            fill_video_noise(noise, noisy, true);
            patchify_video(noisy, video, video_start);
            video_start += condition.video.w * condition.video.h * condition.video.d / 4;
        }
        if (!condition.audio.empty())
        {
            std::memcpy(audio.row(audio_start), condition.audio.data,
                (size_t)condition.audio.w * condition.audio.h * sizeof(float));
            audio_start += condition.audio.h;
        }
    }
    std::vector<Condition> md_win0_conditions;
    if (conditions.size() == 1 && !conditions[0].video.empty() && conditions[0].audio.empty() && !conditions[0].last_frame
        && clip.md_window_frames > 0 && workload.frames > clip.md_window_frames
        && (clip.md_blend == "pin" || clip.md_blend == "warmup"))
    {
        md_win0_conditions.push_back(conditions[0]);
    }
    conditions.clear();
    noise.fill(audio.row(audio_start), (size_t)audio.w * (audio.h - audio_start));

    Clock::time_point denoise_start = Clock::now();
    int start_step = 0;

    if (two_stage)
    {
        auto draft_layout = make_transformer_layout(
            std::move(full_tags), draft_conditions, draft_latent_w, draft_latent_h, latent_frames, audio_frames, reference);
        ncnn::Mat draft_video(4 * kVideoLatentChannels, draft_layout.video_rows);
        ncnn::Mat draft_initial(draft_latent_w, draft_latent_h, latent_frames, kVideoLatentChannels);
        if (draft_video.empty() || draft_initial.empty())
        {
            error = "cannot allocate draft sampling latents";
            return false;
        }
        int draft_video_start = 0;
        for (auto& dc : draft_conditions)
        {
            if (!dc.video.empty())
            {
                ncnn::Mat noisy = dc.video.clone();
                if (noisy.empty())
                {
                    error = "cannot allocate draft keyframe latent";
                    return false;
                }
                fill_video_noise(noise, noisy, true);
                patchify_video(noisy, draft_video, draft_video_start);
                draft_video_start += dc.video.w * dc.video.h * dc.video.d / 4;
            }
        }
        draft_conditions.clear();
        fill_video_noise(noise, draft_initial, false);
        patchify_video(draft_initial, draft_video, draft_video_start);
        draft_initial.release();

        std::fprintf(stderr, "coarse-to-fine stage 1 (draft %dx%d, steps 1..%d/%d): packed rows %d text + %d video + %d audio\n",
            draft_w, draft_h, draft_steps, total_steps, draft_layout.text_rows, draft_video.h, audio.h);

        ncnn::Mat draft_x0_patch(draft_video.w, draft_video.h - draft_video_start);
        if (draft_x0_patch.empty())
        {
            error = "cannot allocate draft x0 buffer";
            return false;
        }
        {
            Transformer draft_transformer(models, component, draft_layout, bank, sparse_attn);
            denoise_start = Clock::now();
            for (int i = 0; i < draft_steps; i++)
            {
                const auto step = Clock::now();
                ncnn::Mat video_velocity, audio_velocity;
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                if (!draft_transformer.predict(error, draft_video, audio, clip.text, i, video_time, audio_time,
                        video_velocity, audio_velocity))
                    return false;

                const size_t count = (size_t)(draft_video.h - draft_video_start) * draft_video.w;
                float* v_samples = draft_video.row(draft_video_start);
                const float* v_vel = video_velocity.row(video_velocity.h - (draft_video.h - draft_video_start));
                if (i + 1 == draft_steps)
                {
                    // Extract clean draft prediction x0_hat = x_sigma + sigma * v for full-res upsampling.
                    float* x0 = draft_x0_patch.row(0);
                    const float sigma = video_sigmas[i];
                    for (size_t k = 0; k < count; k++)
                        x0[k] = v_samples[k] + sigma * v_vel[k];
                }
                else
                {
                    euler_step(v_samples, v_vel, count, video_sigmas[i], video_sigmas[i + 1]);
                }
                const int generated_audio = audio.h - audio_start;
                euler_step(audio.row(audio_start), audio_velocity.row(audio_velocity.h - generated_audio),
                    (size_t)audio.w * generated_audio, audio_sigmas[i], audio_sigmas[i + 1]);
                std::fprintf(stderr, "DiT[draft %dx%d] %d/%d %.2f s\n", draft_w, draft_h, i + 1, total_steps, elapsed_seconds(step));
            }
        }
        if (auto* cache = models.reference_cache())
            cache->clear();

        ncnn::Mat draft_x0 = unpatchify_video(draft_x0_patch, 0, draft_latent_w, draft_latent_h, latent_frames);
        draft_x0_patch.release();
        draft_video.release();
        ncnn::Mat full_x0 = !latent_upscaler.empty()
            ? upscale_video_latent_3d(error, models.device(), latent_upscaler, draft_x0, latent_w, latent_h)
            : resize_video_latent(draft_x0, latent_w, latent_h);
        draft_x0.release();
        if (full_x0.empty())
        {
            if (error.empty())
                error = "cannot upsample draft latent to full resolution";
            return false;
        }
        // Re-noise upsampled x0_hat onto the Rectified Flow trajectory at sigma_next.
        const float sigma_next = video_sigmas[draft_steps];
        const size_t channel_size = (size_t)full_x0.w * full_x0.h * full_x0.d;
        std::vector<float> eps(channel_size * full_x0.c);
        noise.fill(eps.data(), eps.size());
        const float keep = 1.f - sigma_next;
        for (int c = 0; c < full_x0.c; c++)
        {
            float* ch = full_x0.channel(c);
            const float* nch = eps.data() + c * channel_size;
            for (size_t k = 0; k < channel_size; k++)
                ch[k] = keep * ch[k] + sigma_next * nch[k];
        }
        patchify_video(full_x0, video, video_start);
        full_x0.release();
        start_step = draft_steps;
        std::fprintf(stderr, "coarse-to-fine stage 2 (refine %dx%d, steps %d..%d/%d, sigma=%.4f): packed rows %d text + %d video + %d audio\n",
            width, height, draft_steps + 1, total_steps, total_steps, sigma_next, layout.text_rows, video.h, audio.h);
    }
    else
    {
        ncnn::Mat initial(latent_w, latent_h, latent_frames, kVideoLatentChannels);
        if (initial.empty())
        {
            error = "cannot allocate initial video latent";
            return false;
        }
        fill_video_noise(noise, initial, false);
        patchify_video(initial, video, video_start);
        initial.release();
        std::fprintf(stderr, "packed rows %d text + %d video + %d audio\n", layout.text_rows, video.h, audio.h);
        denoise_start = Clock::now();
    }

    const bool can_md = (video_start == 0 && audio_start == 0) || !md_win0_conditions.empty();
    const bool use_md = clip.md_window_frames > 0 && workload.frames > clip.md_window_frames && can_md;
    if (use_md)
    {
        const int win_lat = video_latent_frames(clip.md_window_frames);
        const int win_audio = audio_latent_frames(clip.md_window_frames);
        const int ov_lat_req = std::max(kVaeClipLatents, video_latent_frames(std::max(kVaeTailFrames + 1, clip.md_overlap_frames)));
        const int stride_lat = std::max(kVaeClipLatents, ((win_lat - std::min(ov_lat_req, win_lat - kVaeClipLatents)) / kVaeClipLatents) * kVaeClipLatents);
        const int hw_tok = (latent_h / 2) * (latent_w / 2);

        std::vector<int> win_starts;
        for (int t0 = 0; t0 + win_lat < latent_frames; t0 += stride_lat)
            win_starts.push_back(t0);
        if (win_starts.empty() || win_starts.back() != latent_frames - win_lat)
            win_starts.push_back(latent_frames - win_lat);
        const int num_win = (int)win_starts.size();

        std::vector<int> audio_starts(num_win, 0);
        for (int w = 0; w < num_win; w++)
        {
            audio_starts[w] = std::min(audio_frames - win_audio,
                (int)std::lround((double)win_starts[w] * (audio_frames - win_audio) / std::max(1, latent_frames - win_lat)));
        }

        std::fprintf(stderr, "Flat-VRAM MultiDiffusion (%s): %d windows x %d frames (%d latents, stride %d latents) for %d total frames\n",
            clip.md_blend.c_str(), num_win, clip.md_window_frames, win_lat, stride_lat, workload.frames);

        std::vector<int> base_tags(layout.tags.begin(), layout.tags.begin() + layout.text_rows);
        layout = {};

        // Per-window beat prompts (split by "||") or single shared prompt.
        const int num_beats = (int)clip.md_texts.size();
        const int beat_count = std::max(1, num_beats);
        std::vector<TransformerLayout> beat_layouts;
        std::vector<std::unique_ptr<Transformer>> beat_transformers;
        beat_layouts.reserve(beat_count);
        beat_transformers.reserve(beat_count);
        for (int b = 0; b < beat_count; b++)
        {
            const auto& tags_b = num_beats > 0 ? clip.md_prompts[b].tags : base_tags;
            beat_layouts.push_back(make_transformer_layout(
                tags_b, conditions, latent_w, latent_h, win_lat, win_audio, reference));
            beat_transformers.push_back(
                std::make_unique<Transformer>(models, component, beat_layouts.back(), bank, sparse_attn));
        }
        auto beat_for_win = [&](int w) -> int {
            return num_beats > 0 ? std::min(num_beats - 1, w * num_beats / num_win) : 0;
        };
        auto text_for_beat = [&](int b) -> const ncnn::Mat& {
            return num_beats > 0 ? clip.md_texts[b] : clip.text;
        };

        const int gen_video_rows = latent_frames * hw_tok;
        const int gen_audio_rows = 2 * audio_frames;
        const bool want_dwd = models.lora() && models.lora()->has_dwd();
        ncnn::Mat win_video(video.w, win_lat * hw_tok);
        ncnn::Mat win_audio_mat(audio.w, 2 * win_audio);

        if (clip.md_blend == "pin" || clip.md_blend == "warmup")
        {
            const bool is_warmup = (clip.md_blend == "warmup") && (total_steps - start_step >= 2);
            const int seq_end = is_warmup ? (total_steps - 1) : total_steps;
            if (want_dwd)
                clip.dwd_hidden.create(kDiTWidth, gen_video_rows);

            // Sequential clean-history pass (pin): Window w freezes overlap from Window w-1 at t=0.999/1.0
            // so Step 0 immediately sees the exact subject identity, outfit, lighting, and motion.
            for (int w = 0; w < num_win; w++)
            {
                const auto win_start_t = Clock::now();
                const int t0 = win_starts[w];
                const int a0 = audio_starts[w];
                const int ov_l = (w == 0) ? 0 : (win_starts[w - 1] + win_lat - t0);
                const int a_ov_l = (w == 0) ? 0 : std::max(0, audio_starts[w - 1] + win_audio - a0);
                const int b_idx = beat_for_win(w);
                const ncnn::Mat& beat_text = text_for_beat(b_idx);
                const bool use_win0_cond = (w == 0 && !md_win0_conditions.empty());

                if (use_win0_cond)
                {
                    const auto& tags0 = num_beats > 0 ? clip.md_prompts[b_idx].tags : base_tags;
                    auto win0_layout = make_transformer_layout(
                        tags0, md_win0_conditions, latent_w, latent_h, win_lat, win_audio, reference);
                    Transformer win0_transformer(models, component, win0_layout, bank, sparse_attn);
                    ncnn::Mat win0_video(video.w, video_start + win_lat * hw_tok);
                    std::memcpy(win0_video.row(0), video.row(0), size_t(video_start) * video.w * sizeof(float));
                    std::memcpy(win0_video.row(video_start), video.row(video_start),
                        size_t(win_lat) * hw_tok * video.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                        size_t(win_audio) * audio.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                        size_t(win_audio) * audio.w * sizeof(float));

                    for (int i = start_step; i < seq_end; i++)
                    {
                        const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                        const bool capture_dwd = (!is_warmup) && (i + 1 == total_steps) && want_dwd;
                        ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                        if (!win0_transformer.predict(error, win0_video, win_audio_mat, beat_text, i, video_time, audio_time,
                                v_vel_w, a_vel_w, capture_dwd ? &hidden_w : nullptr))
                            return false;
                        const int v_off = v_vel_w.h - win_lat * hw_tok;
                        euler_step(win0_video.row(video_start), v_vel_w.row(v_off),
                            size_t(win_lat) * hw_tok * video.w, video_sigmas[i], video_sigmas[i + 1]);
                        euler_step(win_audio_mat.row(0), a_vel_w.row(a_vel_w.h - 2 * win_audio),
                            size_t(2 * win_audio) * audio.w, audio_sigmas[i], audio_sigmas[i + 1]);
                        if (capture_dwd)
                        {
                            const int h_off = hidden_w.h - win_lat * hw_tok;
                            std::memcpy(clip.dwd_hidden.row(0), hidden_w.row(h_off),
                                size_t(win_lat) * hw_tok * kDiTWidth * sizeof(float));
                            clip.dwd_time = video_time;
                            clip.dwd_lw = latent_w;
                            clip.dwd_lh = latent_h;
                            clip.dwd_lt = latent_frames;
                        }
                    }
                    std::memcpy(video.row(video_start), win0_video.row(video_start),
                        size_t(win_lat) * hw_tok * video.w * sizeof(float));
                    for (int ch = 0; ch < 2; ch++)
                    {
                        std::memcpy(audio.row(audio_start + ch * audio_frames + a0), win_audio_mat.row(ch * win_audio),
                            size_t(win_audio) * audio.w * sizeof(float));
                    }
                    std::fprintf(stderr, "DiT[MD %s win %d/%d (fl2va-cond), beat %d/%d] %.2f s\n",
                        clip.md_blend.c_str(), w + 1, num_win, b_idx + 1, beat_count, elapsed_seconds(win_start_t));
                    continue;
                }

                auto& transformer = *beat_transformers[b_idx];

                std::memcpy(win_video.data, video.row(video_start + t0 * hw_tok),
                    size_t(win_lat) * hw_tok * video.w * sizeof(float));
                std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                    size_t(win_audio) * audio.w * sizeof(float));
                std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                    size_t(win_audio) * audio.w * sizeof(float));

                for (int i = start_step; i < seq_end; i++)
                {
                    const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                    const bool capture_dwd = (!is_warmup) && (i + 1 == total_steps) && want_dwd;
                    ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                    if (!transformer.predict(error, win_video, win_audio_mat, beat_text, i, video_time, audio_time,
                            v_vel_w, a_vel_w, capture_dwd ? &hidden_w : nullptr, ov_l * hw_tok, a_ov_l, true))
                        return false;

                    // Update only non-pinned new frames; keep pinned clean history [0..ov_l) untouched.
                    const int new_v_rows = (win_lat - ov_l) * hw_tok;
                    euler_step(win_video.row(ov_l * hw_tok), v_vel_w.row(ov_l * hw_tok),
                        size_t(new_v_rows) * video.w, video_sigmas[i], video_sigmas[i + 1]);
                    const int new_a_rows = win_audio - a_ov_l;
                    for (int ch = 0; ch < 2; ch++)
                    {
                        euler_step(win_audio_mat.row(ch * win_audio + a_ov_l), a_vel_w.row(ch * win_audio + a_ov_l),
                            size_t(new_a_rows) * audio.w, audio_sigmas[i], audio_sigmas[i + 1]);
                    }
                    if (capture_dwd)
                    {
                        std::memcpy(clip.dwd_hidden.row((t0 + ov_l) * hw_tok), hidden_w.row(ov_l * hw_tok),
                            size_t(new_v_rows) * kDiTWidth * sizeof(float));
                        clip.dwd_time = video_time;
                        clip.dwd_lw = latent_w;
                        clip.dwd_lh = latent_h;
                        clip.dwd_lt = latent_frames;
                    }
                }

                // Commit newly denoised video/audio frames into the global buffer.
                std::memcpy(video.row(video_start + (t0 + ov_l) * hw_tok), win_video.row(ov_l * hw_tok),
                    size_t(win_lat - ov_l) * hw_tok * video.w * sizeof(float));
                for (int ch = 0; ch < 2; ch++)
                {
                    const int dst_base = audio_start + ch * audio_frames + a0 + a_ov_l;
                    std::memcpy(audio.row(dst_base), win_audio_mat.row(ch * win_audio + a_ov_l),
                        size_t(win_audio - a_ov_l) * audio.w * sizeof(float));
                    // 75ms (3 audio latents) linear seam crossfade to prevent clicks.
                    if (a_ov_l >= 3 && win_audio - a_ov_l >= 3)
                    {
                        for (int f = 0; f < 3; f++)
                        {
                            const float alpha = float(f + 1) / 4.f;
                            float* dst = audio.row(dst_base + f);
                            const float* prev = audio.row(dst_base - 1);
                            for (int k = 0; k < audio.w; k++)
                                dst[k] = prev[k] * (1.f - alpha) + dst[k] * alpha;
                        }
                    }
                }
                std::fprintf(stderr, "DiT[MD %s win %d/%d, beat %d/%d] %.2f s\n",
                    clip.md_blend.c_str(), w + 1, num_win, b_idx + 1, beat_count, elapsed_seconds(win_start_t));
            }

            // Optional final joint MultiDiffusion polish step for warmup mode.
            if (is_warmup)
            {
                const int i = total_steps - 1;
                const auto step = Clock::now();
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                ncnn::Mat v_vel_sum(video.w, gen_video_rows);
                ncnn::Mat a_vel_sum(audio.w, gen_audio_rows);
                v_vel_sum.fill(0.f);
                a_vel_sum.fill(0.f);
                std::vector<float> v_wsum(latent_frames, 0.f), a_wsum(audio_frames, 0.f);
                std::vector<float> dwd_best_dist(latent_frames, 1e9f);

                for (int w = 0; w < num_win; w++)
                {
                    const int t0 = win_starts[w];
                    const int a0 = audio_starts[w];
                    const int b_idx = beat_for_win(w);
                    std::memcpy(win_video.data, video.row(video_start + t0 * hw_tok),
                        size_t(win_lat) * hw_tok * video.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                        size_t(win_audio) * audio.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                        size_t(win_audio) * audio.w * sizeof(float));

                    ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                    if (!beat_transformers[b_idx]->predict(error, win_video, win_audio_mat, text_for_beat(b_idx), i,
                            video_time, audio_time, v_vel_w, a_vel_w, want_dwd ? &hidden_w : nullptr, 0, 0, true))
                        return false;

                    const int ov_l = (w == 0) ? 0 : (win_starts[w - 1] + win_lat - t0);
                    const int ov_r = (w + 1 == num_win) ? 0 : (t0 + win_lat - win_starts[w + 1]);
                    for (int f = 0; f < win_lat; f++)
                    {
                        float wt = 1.f;
                        if (ov_l > 0 && f < ov_l)
                            wt *= float(f + 1) / float(ov_l + 1);
                        if (ov_r > 0 && f >= win_lat - ov_r)
                            wt *= float(win_lat - f) / float(ov_r + 1);
                        v_wsum[t0 + f] += wt;
                        const float* src = v_vel_w.row(f * hw_tok);
                        float* dst = v_vel_sum.row((t0 + f) * hw_tok);
                        const size_t n = size_t(hw_tok) * video.w;
                        for (size_t k = 0; k < n; k++)
                            dst[k] += wt * src[k];
                        if (want_dwd)
                        {
                            const float dist = std::abs(float(f) - 0.5f * float(win_lat - 1));
                            if (dist < dwd_best_dist[t0 + f])
                            {
                                dwd_best_dist[t0 + f] = dist;
                                std::memcpy(clip.dwd_hidden.row((t0 + f) * hw_tok), hidden_w.row(f * hw_tok),
                                    size_t(hw_tok) * kDiTWidth * sizeof(float));
                            }
                        }
                    }
                    const int a_ov_l = (w == 0) ? 0 : std::max(0, audio_starts[w - 1] + win_audio - a0);
                    const int a_ov_r = (w + 1 == num_win) ? 0 : std::max(0, a0 + win_audio - audio_starts[w + 1]);
                    for (int af = 0; af < win_audio; af++)
                    {
                        float wt = 1.f;
                        if (a_ov_l > 0 && af < a_ov_l)
                            wt *= float(af + 1) / float(a_ov_l + 1);
                        if (a_ov_r > 0 && af >= win_audio - a_ov_r)
                            wt *= float(win_audio - af) / float(a_ov_r + 1);
                        a_wsum[a0 + af] += wt;
                        for (int ch = 0; ch < 2; ch++)
                        {
                            const float* src = a_vel_w.row(ch * win_audio + af);
                            float* dst = a_vel_sum.row(ch * audio_frames + a0 + af);
                            for (int k = 0; k < audio.w; k++)
                                dst[k] += wt * src[k];
                        }
                    }
                }
                for (int f = 0; f < latent_frames; f++)
                {
                    const float inv_w = 1.f / std::max(1e-6f, v_wsum[f]);
                    float* dst = v_vel_sum.row(f * hw_tok);
                    const size_t n = size_t(hw_tok) * video.w;
                    for (size_t k = 0; k < n; k++)
                        dst[k] *= inv_w;
                }
                for (int af = 0; af < audio_frames; af++)
                {
                    const float inv_w = 1.f / std::max(1e-6f, a_wsum[af]);
                    for (int ch = 0; ch < 2; ch++)
                    {
                        float* dst = a_vel_sum.row(ch * audio_frames + af);
                        for (int k = 0; k < audio.w; k++)
                            dst[k] *= inv_w;
                    }
                }
                if (want_dwd)
                {
                    clip.dwd_time = video_time;
                    clip.dwd_lw = latent_w;
                    clip.dwd_lh = latent_h;
                    clip.dwd_lt = latent_frames;
                }
                euler_step(video.row(video_start), v_vel_sum.row(0), size_t(gen_video_rows) * video.w,
                    video_sigmas[i], video_sigmas[i + 1]);
                euler_step(audio.row(audio_start), a_vel_sum.row(0), size_t(gen_audio_rows) * audio.w,
                    audio_sigmas[i], audio_sigmas[i + 1]);
                std::fprintf(stderr, "DiT[MD warmup polish %d/%d] %.2f s\n", i + 1, total_steps, elapsed_seconds(step));
            }
        }
        else
        {
            ncnn::Mat v_vel_sum(video.w, gen_video_rows);
            ncnn::Mat a_vel_sum(audio.w, gen_audio_rows);
            std::vector<float> v_wsum(latent_frames), a_wsum(audio_frames);
            ncnn::Mat dwd_best;
            std::vector<float> dwd_best_dist;
            if (want_dwd)
            {
                dwd_best.create(kDiTWidth, gen_video_rows);
                dwd_best_dist.assign(latent_frames, 1e9f);
            }

            for (int i = start_step; i < total_steps; i++)
            {
                const auto step = Clock::now();
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                const bool capture_dwd = (i + 1 == total_steps) && want_dwd;

                v_vel_sum.fill(0.f);
                a_vel_sum.fill(0.f);
                std::fill(v_wsum.begin(), v_wsum.end(), 0.f);
                std::fill(a_wsum.begin(), a_wsum.end(), 0.f);
                if (capture_dwd)
                    std::fill(dwd_best_dist.begin(), dwd_best_dist.end(), 1e9f);

                for (int w = 0; w < num_win; w++)
                {
                    const int t0 = win_starts[w];
                    const int a0 = audio_starts[w];
                    const int b_idx = beat_for_win(w);
                    std::memcpy(win_video.data, video.row(video_start + t0 * hw_tok),
                        size_t(win_lat) * hw_tok * video.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                        size_t(win_audio) * audio.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                        size_t(win_audio) * audio.w * sizeof(float));

                    ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                    if (!beat_transformers[b_idx]->predict(error, win_video, win_audio_mat, text_for_beat(b_idx), i,
                            video_time, audio_time, v_vel_w, a_vel_w, capture_dwd ? &hidden_w : nullptr))
                        return false;

                    const int ov_l = (w == 0) ? 0 : (win_starts[w - 1] + win_lat - t0);
                    const int ov_r = (w + 1 == num_win) ? 0 : (t0 + win_lat - win_starts[w + 1]);
                    for (int f = 0; f < win_lat; f++)
                    {
                        float wt = 1.f;
                        if (ov_l > 0 && f < ov_l)
                            wt *= float(f + 1) / float(ov_l + 1);
                        if (ov_r > 0 && f >= win_lat - ov_r)
                            wt *= float(win_lat - f) / float(ov_r + 1);
                        v_wsum[t0 + f] += wt;
                        const float* src = v_vel_w.row(f * hw_tok);
                        float* dst = v_vel_sum.row((t0 + f) * hw_tok);
                        const size_t n = size_t(hw_tok) * video.w;
                        for (size_t k = 0; k < n; k++)
                            dst[k] += wt * src[k];
                        if (capture_dwd)
                        {
                            const float dist = std::abs(float(f) - 0.5f * float(win_lat - 1));
                            if (dist < dwd_best_dist[t0 + f])
                            {
                                dwd_best_dist[t0 + f] = dist;
                                std::memcpy(dwd_best.row((t0 + f) * hw_tok), hidden_w.row(f * hw_tok),
                                    size_t(hw_tok) * kDiTWidth * sizeof(float));
                            }
                        }
                    }

                    const int a_ov_l = (w == 0) ? 0 : std::max(0, audio_starts[w - 1] + win_audio - a0);
                    const int a_ov_r = (w + 1 == num_win) ? 0 : std::max(0, a0 + win_audio - audio_starts[w + 1]);
                    for (int af = 0; af < win_audio; af++)
                    {
                        float wt = 1.f;
                        if (a_ov_l > 0 && af < a_ov_l)
                            wt *= float(af + 1) / float(a_ov_l + 1);
                        if (a_ov_r > 0 && af >= win_audio - a_ov_r)
                            wt *= float(win_audio - af) / float(a_ov_r + 1);
                        a_wsum[a0 + af] += wt;
                        for (int ch = 0; ch < 2; ch++)
                        {
                            const float* src = a_vel_w.row(ch * win_audio + af);
                            float* dst = a_vel_sum.row(ch * audio_frames + a0 + af);
                            for (int k = 0; k < audio.w; k++)
                                dst[k] += wt * src[k];
                        }
                    }
                }

                for (int f = 0; f < latent_frames; f++)
                {
                    const float inv_w = 1.f / std::max(1e-6f, v_wsum[f]);
                    float* dst = v_vel_sum.row(f * hw_tok);
                    const size_t n = size_t(hw_tok) * video.w;
                    for (size_t k = 0; k < n; k++)
                        dst[k] *= inv_w;
                }
                for (int af = 0; af < audio_frames; af++)
                {
                    const float inv_w = 1.f / std::max(1e-6f, a_wsum[af]);
                    for (int ch = 0; ch < 2; ch++)
                    {
                        float* dst = a_vel_sum.row(ch * audio_frames + af);
                        for (int k = 0; k < audio.w; k++)
                            dst[k] *= inv_w;
                    }
                }

                if (capture_dwd)
                {
                    clip.dwd_hidden = dwd_best;
                    clip.dwd_time = video_time;
                    clip.dwd_lw = latent_w;
                    clip.dwd_lh = latent_h;
                    clip.dwd_lt = latent_frames;
                }

                euler_step(video.row(video_start), v_vel_sum.row(0), size_t(gen_video_rows) * video.w,
                    video_sigmas[i], video_sigmas[i + 1]);
                euler_step(audio.row(audio_start), a_vel_sum.row(0), size_t(gen_audio_rows) * audio.w,
                    audio_sigmas[i], audio_sigmas[i + 1]);
                std::fprintf(stderr, "DiT[MD average %d wins] %d/%d %.2f s\n", num_win, i + 1, total_steps, elapsed_seconds(step));
            }
        }
        clip.md_texts.clear();
    }
    else
    {
        Transformer transformer(models, component, layout, bank, sparse_attn);
        std::vector<float> old_video_denoised, old_audio_denoised;
        GaussianNoise lcm_noise(seed ^ 0x9e3779b97f4a7c15ull);
        for (int i = start_step; i < total_steps; i++)
        {
            const auto step = Clock::now();
            ncnn::Mat video_velocity, audio_velocity;
            const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
            const bool capture_dwd = (i + 1 == total_steps) && models.lora() && models.lora()->has_dwd();
            if (!transformer.predict(error, video, audio, clip.text, i, video_time, audio_time,
                    video_velocity, audio_velocity, capture_dwd ? &clip.dwd_hidden : nullptr))
                return false;
            if (capture_dwd)
            {
                clip.dwd_time = video_time;
                clip.dwd_lw = latent_w;
                clip.dwd_lh = latent_h;
                clip.dwd_lt = latent_frames;
            }

            std::string active_preview = preview_dir;
            if (active_preview.empty())
            {
                if (const char* env = std::getenv("NCNN_PREVIEW_DIR"); env && env[0])
                    active_preview = env;
            }
            if (!active_preview.empty())
            {
                write_latent_preview(active_preview, i + 1, total_steps, video_sigmas[i], video, video_velocity,
                    video_start, latent_w, latent_h, latent_frames);
            }

            const size_t count = (size_t)(video.h - video_start) * video.w;
            const int generated_audio = audio.h - audio_start;
            const float* v_vel = video_velocity.row(video_velocity.h - (video.h - video_start));
            const float* a_vel = audio_velocity.row(audio_velocity.h - generated_audio);
            const size_t a_count = (size_t)audio.w * generated_audio;
            if (sampler == Sampler::ResMultistep)
            {
                const float v_prev = i > start_step ? video_sigmas[i - 1] : 0.f;
                const float a_prev = i > start_step ? audio_sigmas[i - 1] : 0.f;
                res_multistep_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1], v_prev, old_video_denoised);
                res_multistep_step(audio.row(audio_start), a_vel, a_count, audio_sigmas[i], audio_sigmas[i + 1], a_prev, old_audio_denoised);
            }
            else if (sampler == Sampler::Lcm)
            {
                lcm_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1], lcm_noise);
                lcm_step(audio.row(audio_start), a_vel, a_count, audio_sigmas[i], audio_sigmas[i + 1], lcm_noise);
            }
            else
            {
                euler_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1]);
                euler_step(audio.row(audio_start), a_vel, a_count, audio_sigmas[i], audio_sigmas[i + 1]);
            }
            std::fprintf(stderr, "DiT %d/%d %.2f s\n", i + 1, total_steps, elapsed_seconds(step));
        }
    }
    layout = {};
    clip.text.release();
    if (auto* cache = models.reference_cache())
        cache->clear();
    std::fprintf(stderr, "DiT total %.2f s\n", elapsed_seconds(denoise_start));

    clip.audio = audio;
    clip.audio_start = audio_start;
    clip.video = unpatchify_video(video, video_start, latent_w, latent_h, latent_frames);
    if (clip.video.empty())
    {
        error = "cannot allocate video decoder latents";
        return false;
    }
    return true;
}
}

bool generate(std::string& error, const RuntimeConfig& config, const GenerateRequest& request)
{
    return generate_batch(error, { BatchJob { config, request } });
}

bool generate_batch(std::string& error, const std::vector<BatchJob>& jobs)
{
    if (jobs.empty())
    {
        error = "empty batch";
        return false;
    }

    const auto start = Clock::now();
    const RuntimeConfig& config = jobs.front().config;
    const bool bake_only = config.bake_modulations >= 0;
    const bool reference = jobs.front().request.workflow == Workflow::ReferenceToVideo;
    const auto& first_loras = jobs.front().request.loras;

    for (size_t j = 1; j < jobs.size(); j++)
    {
        const auto& c = jobs[j].config;
        const auto& r = jobs[j].request;
        if (c.model != config.model || c.gpu != config.gpu || c.rough_mode != config.rough_mode
            || (r.workflow == Workflow::ReferenceToVideo) != reference)
        {
            error = "batch jobs must share the same model, gpu, rough-mode, and transformer family (t2va/fl2va vs ref2va)";
            return false;
        }
        if (r.loras.size() != first_loras.size())
        {
            error = "batch jobs must share the same LoRA configuration";
            return false;
        }
        for (size_t k = 0; k < first_loras.size(); k++)
        {
            if (r.loras[k].path != first_loras[k].path || r.loras[k].strength != first_loras[k].strength)
            {
                error = "batch jobs must share the same LoRA configuration";
                return false;
            }
        }
    }

    struct BatchItem
    {
        const GenerateRequest* request = nullptr;
        VideoFormat output_format = VideoFormat::Unknown;
        bool joined = false;
        size_t clip_offset = 0;
        size_t clip_count = 0;
        int64_t total_frames = 1;
        int width = 0;
        int height = 0;
        int steps = 50;
        int pi_steps = 0;
        std::vector<float> video_sigmas;
        std::vector<float> audio_sigmas;
        std::array<Bank, 4> banks;
    };

    constexpr float default_video_shift = 12.f;
    float video_shift = default_video_shift;
    constexpr float audio_shift = 3.f;
    std::unique_ptr<Lora> lora;
    if (!first_loras.empty())
    {
        lora = std::make_unique<Lora>(error, first_loras);
        if (!error.empty() || !lora->configure(error, config.model, reference))
            return false;
        video_shift = lora->video_shift(video_shift, reference);
    }

    std::vector<BatchItem> items(jobs.size());
    std::vector<Clip> clips;
    int max_steps = 0;
    for (size_t j = 0; j < jobs.size(); j++)
    {
        auto& item = items[j];
        const auto& request = jobs[j].request;
        item.request = &request;
        item.output_format = video_output_format(request.output);
        if (!bake_only && item.output_format == VideoFormat::Unknown)
            return video_ok(VideoUnsupportedFormat, error);

        item.joined = !request.segments.empty();
        item.clip_count = item.joined ? request.segments.size() : 1;
        item.clip_offset = clips.size();
        item.total_frames = 1;
        item.width = request.width;
        item.height = request.height;
        item.steps = request.steps;
        if (lora)
        {
            if (!request.steps_explicit && lora->default_steps())
                item.steps = lora->default_steps();
            item.pi_steps = lora->pi_steps();
            if (item.pi_steps < 0)
            {
                if (!request.steps_explicit || (item.steps != 3 && item.steps != 5))
                {
                    error = "use the original pi-H3 adapter name or specify -l 3 or -l 5";
                    return false;
                }
                item.pi_steps = item.steps - 1;
            }
        }
        max_steps = std::max(max_steps, item.steps);

        const auto schedule_for = [&](float shift)
        {
            if (!request.manual_sigmas.empty())
                return request.manual_sigmas;
            if (item.pi_steps)
                return pi_sigma_schedule(item.steps, shift, item.pi_steps, lora && lora->pi_v15());
            if (lora && lora->simple_schedule())
                return simple_sigma_schedule(item.steps, shift);
            return sigma_schedule(item.steps, shift);
        };
        item.video_sigmas = schedule_for(video_shift);
        item.audio_sigmas = schedule_for(audio_shift);

        clips.resize(item.clip_offset + item.clip_count);
        for (size_t i = 0; i < item.clip_count; i++)
        {
            const int requested = item.joined ? request.segments[i].frames : request.frames;
            const int frames = bake_only ? 0 : aligned_frames(error, requested);
            if (!bake_only && !frames)
                return false;
            clips[item.clip_offset + i].workload.frames = frames;
            if (!bake_only && request.md_window > 0)
            {
                const int md_win = aligned_frames(error, request.md_window);
                if (!md_win)
                    return false;
                clips[item.clip_offset + i].md_window_frames = md_win;
                clips[item.clip_offset + i].md_overlap_frames = request.md_overlap;
                clips[item.clip_offset + i].md_blend = request.md_blend;
            }
            item.total_frames += frames - 1;
            if (item.total_frames > std::numeric_limits<int>::max())
            {
                error = "the joined video has too many frames";
                return false;
            }
        }
    }

    const uint64_t kv_limit = config.rough_mode && max_steps > 2 ? uint64_t(config.kv_cache_mib) * kMiB : 0;
    H3ModelSet models(error, config.model, config.gpu, config.rough_mode, kv_limit);
    if (!error.empty())
        return false;
    models.set_lora(lora.get());
    const auto* device = models.device();

    if (items.size() > 1)
    {
        std::fprintf(stderr, "=== H3 Two-Phase Batch: %zu jobs (%zu clips), model=%s, gpu=%d ===\n",
            items.size(), clips.size(), config.model.c_str(), device->info.device_index());
    }
    else
    {
        const auto& request = *items[0].request;
        const char* workflow = "t2va";
        if (request.workflow == Workflow::KeyframesToVideo)
            workflow = "fl2va";
        else if (reference)
            workflow = "ref2va";
        if (!bake_only)
        {
            const auto& prompt = items[0].joined ? request.segments.front().prompt : request.prompt;
            if (std::any_of(request.segments.begin(), request.segments.end(),
                    [&](const KeyframeSegment& segment) { return segment.prompt != prompt; }))
            {
                for (size_t i = 0; i < items[0].clip_count; i++)
                    std::fprintf(stderr, "prompt[%zu] = %s\n", i + 1, request.segments[i].prompt.c_str());
            }
            else
                std::fprintf(stderr, "prompt = %s\n", prompt.c_str());
            std::fprintf(stderr, "output-path = %s\n", request.output.c_str());
        }
        std::fprintf(stderr, "model = %s\ngpu-id = %d\nworkflow = %s\nsteps = %d\n",
            config.model.c_str(), device->info.device_index(), workflow, items[0].steps);
        if (!bake_only)
            std::fprintf(stderr, "seed = %llu\nrough-mode = %d\n", (unsigned long long)request.seed, config.rough_mode);
        if (items[0].joined)
            std::fprintf(stderr, "FL2VA %zu segments, %lld output frames at %d fps\n",
                items[0].clip_count, (long long)items[0].total_frames, kVideoFps);
        if (lora)
            std::fprintf(stderr, "LoRA sampling %s, %d DiT forwards, video shift %.4g, audio shift %.4g\n",
                items[0].pi_steps             ? "pi-H3"
                    : lora->simple_schedule() ? "simple Euler"
                                              : "H3 Euler",
                items[0].steps - 1, video_shift, audio_shift);
    }

    const auto memory = query_memory(error, device);
    if (!error.empty())
        return false;

    std::map<std::string, ncnn::Mat> keyframes;
    for (size_t j = 0; j < items.size(); j++)
    {
        auto& item = items[j];
        const auto& request = *item.request;
        GenerateRequest clip_request = request;
        clip_request.segments.clear();
        for (size_t i = 0; i < item.clip_count; i++)
        {
            auto& clip = clips[item.clip_offset + i];
            auto& workload = clip.workload;
            auto& conditions = clip.conditions;
            auto& prompt = clip.prompt;
            const int frames = workload.frames;
            workload.lora = lora.get();
            workload.base_ram = memory.process_anonymous;
            workload.ref2va = reference;
            workload.steps = item.steps;
            workload.rough_mode = config.rough_mode;
            workload.kv_cache_mib = config.kv_cache_mib;
            workload.lossless = item.output_format == VideoFormat::Matroska;
            workload.pi_modulations = item.pi_steps != 0;
            bool has_video = bake_only && (config.bake_modulations & 1);
            bool has_audio = bake_only && (config.bake_modulations & 2);
            if (!bake_only)
            {
                if (item.joined)
                {
                    const auto& segment = request.segments[i];
                    clip_request.first_image = segment.first_image;
                    clip_request.last_image = segment.last_image;
                    clip_request.prompt = segment.prompt;
                }
                const uint64_t available = memory.ram_available + memory.process_resident;
                const uint64_t preprocess_limit = config.ram_budget && !config.estimate_memory
                    ? std::min(config.ram_budget, available)
                    : available;
                if (!prepare_conditions(error, clip_request, item.width, item.height, frames, preprocess_limit,
                        conditions, (item.joined || items.size() > 1) ? &keyframes : nullptr))
                    return false;
                if (items.size() > 1)
                    std::fprintf(stderr, "[Batch %zu/%zu] canvas %dx%d, %d frames, seed=%llu -> %s\n",
                        j + 1, items.size(), item.width, item.height, frames,
                        (unsigned long long)request.seed, request.output.c_str());
                else
                    std::fprintf(stderr, "canvas %dx%d, %d frames at %d fps\n", item.width, item.height, frames, kVideoFps);

                workload.width = item.width;
                workload.height = item.height;
                workload.frames = frames;
                workload.audio_frames = audio_latent_frames(frames);
                for (const auto& condition : conditions)
                {
                    const auto& media = condition.frames;
                    workload.references.push_back({ media.empty() ? 0 : media[0].w, media.empty() ? 0 : media[0].h,
                        (int)media.size(), (int)condition.samples[0].size() });
                    has_video |= !media.empty();
                    has_audio |= !condition.samples[0].empty();
                }

                prompt = prepare_prompt(error, config.model, clip_request.prompt, conditions);
                if (!error.empty())
                    return false;
                workload.text_rows = (int)prompt.ids.size();
                const bool md_cond_ok = conditions.empty()
                    || (conditions.size() == 1 && !conditions[0].frames.empty() && conditions[0].samples[0].empty()
                        && !conditions[0].last_frame && (clip.md_blend == "pin" || clip.md_blend == "warmup"));
                if (clip.md_window_frames > 0 && frames > clip.md_window_frames && md_cond_ok)
                {
                    if (clip.md_blend != "average")
                    {
                        has_video = true;
                        has_audio = true;
                    }
                    if (clip_request.prompt.find("||") != std::string::npos)
                    {
                        size_t pos = 0;
                        while (pos <= clip_request.prompt.size())
                        {
                            const size_t sep = clip_request.prompt.find("||", pos);
                            std::string part = (sep == std::string::npos)
                                ? clip_request.prompt.substr(pos)
                                : clip_request.prompt.substr(pos, sep - pos);
                            const size_t b0 = part.find_first_not_of(" \t\r\n");
                            const size_t b1 = part.find_last_not_of(" \t\r\n");
                            if (b0 != std::string::npos && b1 >= b0)
                            {
                                auto bp = prepare_prompt(error, config.model, part.substr(b0, b1 - b0 + 1), conditions);
                                if (!error.empty())
                                    return false;
                                workload.text_rows = std::max(workload.text_rows, (int)bp.ids.size());
                                clip.md_prompts.push_back(std::move(bp));
                            }
                            if (sep == std::string::npos)
                                break;
                            pos = sep + 2;
                        }
                    }
                }
                for (const auto& block : prompt.blocks)
                {
                    const int patches = block.width / 16 * (block.height / 16);
                    workload.vision_patches += patches;
                    workload.max_vision_patches = std::max(workload.max_vision_patches, patches);
                    workload.resized_vision_bytes = std::max(workload.resized_vision_bytes,
                        uint64_t(block.width) * block.height * 3 * (block.frames[0].data == block.frames[1].data ? 1 : 2));
                }
            }
            clip.bank = int(has_video) + 2 * int(has_audio);
            auto& bank = item.banks[clip.bank];
            if (bank.schedule.empty())
            {
                for (int step = 0; step + 1 < item.steps; step++)
                    bank.schedule.push_back(
                        modulation_times(1.f - item.video_sigmas[step], 1.f - item.audio_sigmas[step], has_video, has_audio));

                const bool base_schedule = !item.pi_steps && video_shift == default_video_shift
                    && (!lora || (!lora->simple_schedule() && lora->modulation_key().empty()));
                const bool pi_schedule = (item.pi_steps == 2 || item.pi_steps == 4) && item.steps == item.pi_steps + 1
                    && video_shift == default_video_shift && !has_audio;
                bank.preset = base_schedule || pi_schedule ? clip.bank : -1;
                if (!bank.data.prepare(error, models, reference, bank.schedule, bank.preset,
                        bake_only && bank.preset >= 0, &bank.needs_build))
                    return false;
                workload.prepare_modulations = bank.needs_build;
            }
            for (const auto& times : bank.schedule)
            {
                workload.modulation_step_rows.push_back((int)times.size());
                workload.modulation_rows = std::max(workload.modulation_rows, (int)times.size());
            }
        }
    }
    keyframes.clear();

    const auto preprocessing_peak = process_peak_ram();
    std::vector<MemoryWorkload> workloads;
    workloads.reserve(clips.size());
    for (auto& clip : clips)
    {
        clip.workload.preprocessing_peak = preprocessing_peak;
        MemoryWorkload planned = clip.workload;
        const bool md_cond_ok = clip.conditions.empty()
            || (clip.conditions.size() == 1 && !clip.conditions[0].frames.empty() && clip.conditions[0].samples[0].empty()
                && !clip.conditions[0].last_frame && (clip.md_blend == "pin" || clip.md_blend == "warmup"));
        if (clip.md_window_frames > 0 && planned.frames > clip.md_window_frames && md_cond_ok)
        {
            planned.frames = clip.md_window_frames;
            planned.audio_frames = audio_latent_frames(clip.md_window_frames);
        }
        workloads.push_back(planned);
    }
    auto plan = plan_memory(
        error, config.model, device, workloads, config.ram_budget, config.vram_budget, config.estimate_memory, models.attention());
    if (!error.empty())
        return false;
    print_memory_plan(plan, config.estimate_memory);
    if (!plan.feasible)
    {
        if (!config.estimate_memory || config.ram_budget || config.vram_budget || plan.disk_shortfall)
        {
            error = plan.failure;
            return false;
        }
        std::fprintf(stderr, "Selected plan exceeds currently available memory. %s\n", plan.failure.c_str());
    }
    if (config.strict_vram)
    {
        for (size_t i = 0; i < plan.stages.size(); ++i)
        {
            const auto& st = plan.stages[i].selected;
            if (st.paged && (st.host_weights || st.disk_weights))
            {
                error = std::string("--strict-vram: ") + component_name(static_cast<Component>(i))
                    + " requires PCIe weight paging (host " + std::to_string(st.host_weights / kMiB)
                    + " MiB, disk " + std::to_string(st.disk_weights / kMiB)
                    + " MiB); reduce resolution/frames or free GPU VRAM";
                return false;
            }
        }
    }
    models.set_strict_vram(config.strict_vram);
    models.set_memory_plan(std::move(plan));
    if (config.estimate_memory)
        return true;

    // Phase 1 (Encode-All): Vision + Text Encoder + Image/Audio VAE Encode loaded ONCE across all batch clips
    if (!bake_only)
    {
        const bool use_cache = std::any_of(items.begin(), items.end(),
            [](const BatchItem& it) { return it.request->persistent_cache; });
        const char* no_tc = std::getenv("H3_NO_TEXT_CACHE");
        const bool disk_cache_ok = (!no_tc || no_tc[0] != '1') && !clips.empty()
            && std::all_of(clips.begin(), clips.end(), [](const Clip& c) { return c.md_prompts.empty(); });
        std::vector<std::string> cache_keys(clips.size());
        std::vector<std::string> disk_paths(clips.size());
        bool all_text_cached = (use_cache || disk_cache_ok) && !clips.empty();
        if (use_cache || disk_cache_ok)
        {
            for (size_t i = 0; i < clips.size(); i++)
            {
                cache_keys[i] = clip_text_cache_key(config.model, clips[i].prompt);
                bool hit = use_cache && text_condition_cache().get(cache_keys[i], clips[i].text);
                if (!hit && disk_cache_ok)
                {
                    disk_paths[i] = text_cache_disk_path(config.model, cache_keys[i]);
                    hit = load_text_cache_disk(disk_paths[i], clips[i].text);
                    if (hit && use_cache)
                        text_condition_cache().put(cache_keys[i], clips[i].text);
                }
                if (!hit)
                    all_text_cached = false;
            }
        }
        if (all_text_cached)
        {
            for (auto& clip : clips)
                clip.prompt.blocks.clear();
            std::fprintf(stderr, "text/vision conditioning cache hit\n");
            if (!encode_references(error, models, clips))
                return false;
        }
        else
        {
            for (auto& clip : clips)
                clip.text.release();
            if (!encode_vision(error, models, clips) || !encode_text(error, models, clips)
                || !encode_references(error, models, clips))
                return false;
            if (use_cache || disk_cache_ok)
            {
                for (size_t i = 0; i < clips.size(); i++)
                {
                    if (use_cache)
                        text_condition_cache().put(cache_keys[i], clips[i].text);
                    if (disk_cache_ok && !disk_paths[i].empty())
                        save_text_cache_disk(disk_paths[i], clips[i].text);
                }
            }
        }
        models.release();
        std::fprintf(stderr, "conditioning %.2f s\n", elapsed_seconds(start));
    }

    for (auto& item : items)
    {
        for (auto& bank : item.banks)
        {
            if (!bank.needs_build)
                continue;
            const auto bank_start = Clock::now();
            if (!bank.data.prepare(error, models, reference, bank.schedule, bank.preset, bake_only && bank.preset >= 0))
                return false;
            std::fprintf(stderr, "modulation bank %.2f s\n", elapsed_seconds(bank_start));
        }
    }
    if (bake_only)
        return true;

    // Phase 2 (Denoise-All): Load DiT Core ONCE and denoise every shot in the batch back-to-back
    const auto component = reference ? Component::ReferenceTransformerCore : Component::TransformerCore;
    const auto load_start = Clock::now();
    if (!models.prepare(error, component))
        return false;
    std::fprintf(stderr, "DiT load %.2f s\n", elapsed_seconds(load_start));
    for (size_t j = 0; j < items.size(); j++)
    {
        auto& item = items[j];
        const auto& request = *item.request;
        for (size_t i = 0; i < item.clip_count; i++)
        {
            auto& clip = clips[item.clip_offset + i];
            if (items.size() > 1)
                std::fprintf(stderr, ">>> [Batch DiT %zu/%zu] %s\n", j + 1, items.size(), request.output.c_str());
            else if (item.joined)
                std::fprintf(stderr, "FL2VA segment %zu/%zu\n", i + 1, item.clip_count);
            const Sampler sampler = request.sampler == "res_multistep" ? Sampler::ResMultistep
                : request.sampler == "lcm"                             ? Sampler::Lcm
                                                                       : Sampler::Euler;
            if (!sample_clip(error, models, component, item.banks[clip.bank].data, item.video_sigmas, item.audio_sigmas,
                    request.seed, item.joined, request.draft_scale, request.draft_steps, request.latent_upscaler,
                    request.sparse_attn, request.preview_dir, sampler, clip))
                return false;
        }
    }
    models.release();

    // Phase 3 (Upscale-All & Decode-All): Optional 3D Latent Upscaler + Audio VAE Decode + Video VAE Decode loaded ONCE
    std::vector<int> out_widths(items.size()), out_heights(items.size());
    for (size_t j = 0; j < items.size(); j++)
    {
        auto& item = items[j];
        const auto& request = *item.request;
        int out_w = item.width, out_h = item.height;
        const bool use_dwd = lora && lora->has_dwd() && !clips[item.clip_offset].dwd_hidden.empty();
        if (!use_dwd && !request.latent_upscaler.empty())
        {
            if (request.upscale_width > 0 && request.upscale_height > 0)
            {
                out_w = request.upscale_width;
                out_h = request.upscale_height;
            }
            else if (request.upscale_scale > 1.f)
            {
                out_w = std::max(32, (int)std::lround(item.width * request.upscale_scale / 32.f) * 32);
                out_h = std::max(32, (int)std::lround(item.height * request.upscale_scale / 32.f) * 32);
            }
            if (out_w > item.width || out_h > item.height)
            {
                const int target_lw = out_w / kSpatialScale;
                const int target_lh = out_h / kSpatialScale;
                for (size_t i = 0; i < item.clip_count; i++)
                {
                    auto& clip = clips[item.clip_offset + i];
                    clip.video = upscale_video_latent_3d(
                        error, device, request.latent_upscaler, clip.video, target_lw, target_lh);
                    if (clip.video.empty())
                        return false;
                }
            }
        }
        out_widths[j] = out_w;
        out_heights[j] = out_h;
    }

    const auto decode_start = Clock::now();
    for (auto& clip : clips)
    {
        clip.waveform = decode_audio(error, models, clip.audio, clip.audio_start, clip.workload.audio_frames);
        clip.audio.release();
        if (clip.waveform[0].empty() || clip.waveform[1].empty())
            return false;
    }

    for (size_t j = 0; j < items.size(); j++)
    {
        auto& item = items[j];
        const auto& request = *item.request;
        const bool use_vsr = !request.vsr_wan_path.empty() || !request.vsr_vae_path.empty();
        if (use_vsr && (request.vsr_wan_path.empty() || request.vsr_vae_path.empty()))
        {
            error = "--vsr-2x and --vsr-vae must both be specified";
            return false;
        }
        if (items.size() > 1)
            std::fprintf(stderr, ">>> [Batch Decode %zu/%zu] -> %s\n", j + 1, items.size(), request.output.c_str());
        MediaWriter muxer;
        const int mux_w = use_vsr ? out_widths[j] * 2 : out_widths[j];
        const int mux_h = use_vsr ? out_heights[j] * 2 : out_heights[j];
        if (!video_ok(muxer.open(request.output, mux_w, mux_h, (int)item.total_frames), error))
            return false;
        std::vector<ncnn::Mat> lq_frames;
        if (use_vsr)
            lq_frames.reserve(item.total_frames);
        for (size_t i = 0; i < item.clip_count; i++)
        {
            auto& clip = clips[item.clip_offset + i];
            if (!video_ok(muxer.append_audio(clip.waveform, clip.workload.frames), error))
                return false;
            clip.waveform = {};
            bool skip_first = i != 0;
            const auto write_frame = [&](std::string& frame_error, const ncnn::Mat& frame)
            {
                if (skip_first)
                {
                    skip_first = false;
                    return true;
                }
                if (use_vsr)
                {
                    lq_frames.push_back(frame.clone());
                    return true;
                }
                return video_ok(muxer.write_video(frame), frame_error);
            };
            if (!clip.dwd_hidden.empty() && lora && lora->has_dwd())
            {
                clip.video.release();
                if (!decode_dwd_video(error, models, *lora, clip.dwd_hidden, clip.dwd_time, clip.dwd_lw, clip.dwd_lh,
                        clip.dwd_lt, write_frame))
                    return false;
                clip.dwd_hidden.release();
            }
            else
            {
                if (!decode_video(error, models, clip.video, write_frame))
                    return false;
                clip.video.release();
            }
        }
        if (use_vsr)
        {
            // Free VideoDecoder VRAM so RelayVSR 2x has full GPU memory.
            models.release();
            RelayVSRConfig vsr_cfg;
            vsr_cfg.wan_path = request.vsr_wan_path;
            vsr_cfg.vae_path = request.vsr_vae_path;
            vsr_cfg.detail = request.vsr_detail;
            vsr_cfg.seed = request.seed;
            const auto write_hr = [&](std::string& frame_error, const ncnn::Mat& hr_frame)
            {
                return video_ok(muxer.write_video(hr_frame), frame_error);
            };
            if (!run_relay_vsr_2x(error, models.device(), vsr_cfg, lq_frames, write_hr))
                return false;
            lq_frames.clear();
        }
        if (!video_ok(muxer.finish(), error))
            return false;
    }
    std::fprintf(stderr, "VAE and media output %.2f s, total %.2f s\n", elapsed_seconds(decode_start), elapsed_seconds(start));
    return true;
}
}
