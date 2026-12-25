// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "audio_io.h"
#include "audio_vae.h"
#include "codec_pruner.h"
#include "spectral.h"
#include "ref_lora.h"
#include "taeh3.h"
#include "condition_tables.h"
#include "dwd_decoder.h"
#include "image_io.h"
#include "latent_motion.h"
#include "latent_upscaler.h"
#include "live_webm.h"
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

constexpr float kDpbPrefixNoiseAug = 0.08f;

struct BeatSpec
{
    float seconds = 0.f;
    int windows = 0;
};

struct Clip
{
    MemoryWorkload workload;
    PromptInput prompt;
    std::vector<Condition> conditions;
    std::vector<VisionResult> vision;
    ncnn::Mat grids, text, video, audio, dwd_hidden;
    ncnn::Mat dpb_id_frame, dpb_id_latent;
    std::array<std::vector<float>, 2> drive_audio_samples;
    ncnn::Mat drive_audio;
    std::vector<PromptInput> md_prompts;
    std::vector<BeatSpec> md_beat_specs;
    std::vector<ncnn::Mat> md_texts;
    std::array<ncnn::Mat, 2> waveform;
    int bank = 0;
    int audio_start = 0;
    int md_window_frames = 0;
    int md_overlap_frames = 22;
    std::string md_blend = "pin";
    bool vlm_drop = false;
    std::string taeh3_path;
    std::string streamed_rgb_path;
    int streamed_rgb_w = 0, streamed_rgb_h = 0, streamed_rgb_frames = 0;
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
        std::vector<uint8_t> vlm_keep_rows;
        if (clip.vlm_drop && !clip.vision.empty())
        {
            vlm_keep_rows.assign(ids.size(), 1);
            // Collect visual pad positions in ids and match against each condition's vlm_keep_mask.
            std::vector<int> vis_pos;
            for (int i = 0; i < (int)ids.size(); i++)
                if (is_vision_pad(ids[i]))
                    vis_pos.push_back(i);
            std::vector<const Condition*> vis_conds;
            for (const auto& c : clip.conditions)
                if (!c.vlm_keep_mask.empty() && c.keep_tok_h > 0 && c.keep_tok_w > 0)
                    vis_conds.push_back(&c);
            size_t cursor = 0;
            int total_v = 0, kept_v = 0;
            for (size_t b = 0; b < clip.vision.size(); b++)
            {
                const int rows_b = clip.vision[b].merged.h;
                const int gh = std::max(1, int(clip.grids.row((int)b)[1]) / 2);
                const int gw = std::max(1, int(clip.grids.row((int)b)[2]) / 2);
                const int gt = std::max(1, rows_b / std::max(1, gh * gw));
                const Condition* cond = (b < vis_conds.size()) ? vis_conds[b] : (!vis_conds.empty() ? vis_conds.back() : nullptr);
                int kept_b = 0;
                for (int r = 0; r < rows_b && cursor < vis_pos.size(); r++, cursor++)
                {
                    total_v++;
                    uint8_t keep = 1;
                    if (cond)
                    {
                        const int t_i = std::min(gt - 1, r / std::max(1, gh * gw));
                        const int rem = r % std::max(1, gh * gw);
                        const int y_i = rem / gw;
                        const int x_i = rem % gw;
                        const int kt = std::min(cond->keep_tok_t - 1, t_i * cond->keep_tok_t / gt);
                        const int ky = std::min(cond->keep_tok_h - 1, y_i * cond->keep_tok_h / gh);
                        const int kx = std::min(cond->keep_tok_w - 1, x_i * cond->keep_tok_w / gw);
                        const size_t m_idx = (size_t(kt) * cond->keep_tok_h + ky) * cond->keep_tok_w + kx;
                        if (m_idx < cond->vlm_keep_mask.size())
                            keep = cond->vlm_keep_mask[m_idx];
                    }
                    vlm_keep_rows[vis_pos[cursor]] = keep;
                    if (keep) { kept_b++; kept_v++; }
                }
                if (kept_b == 0 && rows_b > 0 && cursor >= (size_t)rows_b)
                {
                    vlm_keep_rows[vis_pos[cursor - rows_b]] = 1;
                    kept_v++;
                }
            }
            if (total_v > 0 && kept_v < total_v)
            {
                std::fprintf(stderr, "[CodecOPSD] VLM vision drop: %d -> %d vision tokens (-%.1f%%), total text rows %zu -> %zu\n",
                    total_v, kept_v, 100.0 * (1.0 - double(kept_v) / double(total_v)),
                    ids.size(), ids.size() - size_t(total_v - kept_v));
            }
            else
            {
                vlm_keep_rows.clear();
            }
        }
        clip.text = encoder.encode(error, input, clip.vision, clip.grids,
            vlm_keep_rows.empty() ? nullptr : &vlm_keep_rows);
        if (clip.text.empty())
            return false;
        if (!vlm_keep_rows.empty() && clip.prompt.tags.size() == vlm_keep_rows.size())
        {
            std::vector<int> compacted_tags;
            compacted_tags.reserve(clip.text.h);
            for (size_t i = 0; i < vlm_keep_rows.size(); i++)
                if (vlm_keep_rows[i])
                    compacted_tags.push_back(clip.prompt.tags[i]);
            clip.prompt.tags = std::move(compacted_tags);
        }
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
                    condition.video = !clip.taeh3_path.empty()
                        ? encode_video_taeh3(error, clip.taeh3_path, condition.frames)
                        : encode_video(error, models, condition.frames);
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
    for (auto& clip : clips)
    {
        if (clip.dpb_id_frame.empty())
            continue;
        std::vector<ncnn::Mat> one(1, clip.dpb_id_frame);
        clip.dpb_id_latent = encode_video(error, models, one);
        if (clip.dpb_id_latent.empty())
            return false;
        clip.dpb_id_frame.release();
    }
    for (auto& clip : clips)
    {
        if (clip.drive_audio_samples[0].empty())
            continue;
        clip.drive_audio = encode_audio(error, models, clip.drive_audio_samples);
        if (clip.drive_audio.empty())
            return false;
        clip.drive_audio_samples = {};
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

int aligned_frames(std::string& error, int requested, bool allow_dpb_long = false)
{
    const int max_frames = allow_dpb_long ? kMaxDpbFrames : kMaxClipFrames;
    if (requested > max_frames)
    {
        error = "a segment supports up to " + std::to_string(max_frames)
            + " frames" + (allow_dpb_long ? " in DPB mode" : ". Use --md-window + --md-blend dpb or FL2VA keyframes for longer videos");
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

struct CtuEntry
{
    int count = 0;
    int rows[4] = {};
};

struct CtuPlan
{
    bool active = false;
    int cond_rows = 0;
    int gen_rows = 0;
    int packed_gen_rows = 0;
    TransformerLayout layout;
    std::vector<CtuEntry> entries;
    ncnn::Mat cached_vel;

    void reset()
    {
        active = false;
        cond_rows = gen_rows = packed_gen_rows = 0;
        layout = {};
        entries.clear();
        cached_vel.release();
    }

    bool build(const TransformerLayout& base, const ncnn::Mat& full_video, const ncnn::Mat& full_vel, float sigma,
        int cond_video_rows, int pin_latents, int gen_frames, int tok_w, int tok_h, float skip_quantile)
    {
        reset();
        const int hw_tok = tok_w * tok_h;
        if (skip_quantile <= 0.f || gen_frames <= std::max(1, pin_latents) || tok_w < 2 || tok_h < 2 || hw_tok <= 0)
            return false;
        const int total_gen = gen_frames * hw_tok;
        const int vel_off = full_vel.h - total_gen;
        if (vel_off < 0 || full_video.h < cond_video_rows + total_gen)
            return false;
        const int feat = full_video.w;

        // Compute x0_hat = x_sigma + sigma * v and global signal scale for relative motion guardrails.
        std::vector<float> x0(size_t(total_gen) * feat);
        double x0_abs_sum = 0.0;
        for (int r = 0; r < total_gen; r++)
        {
            const float* xv = full_video.row(cond_video_rows + r);
            const float* vv = full_vel.row(vel_off + r);
            float* dst = x0.data() + size_t(r) * feat;
            for (int k = 0; k < feat; k++)
            {
                const float val = xv[k] + sigma * vv[k];
                dst[k] = val;
                x0_abs_sum += std::abs(val);
            }
        }
        const float x0_scale = std::max(1e-3f, float(x0_abs_sum / double(size_t(total_gen) * feat)));

        const int ctu_w = (tok_w + 1) / 2;
        const int ctu_h = (tok_h + 1) / 2;
        const int ctu_per_frame = ctu_w * ctu_h;
        const int first_skip_t = std::max(1, pin_latents);
        const int skip_frames = gen_frames - first_skip_t;
        if (skip_frames <= 0)
            return false;

        std::vector<float> energy(size_t(skip_frames) * ctu_per_frame, 0.f);
        std::vector<float> sorted_e;
        sorted_e.reserve(energy.size());
        for (int f = first_skip_t; f < gen_frames; f++)
        {
            for (int cy = 0; cy < ctu_h; cy++)
            {
                for (int cx = 0; cx < ctu_w; cx++)
                {
                    double acc = 0.0;
                    int cnt = 0;
                    for (int dy = 0; dy < 2; dy++)
                    {
                        const int y = cy * 2 + dy;
                        if (y >= tok_h)
                            continue;
                        for (int dx = 0; dx < 2; dx++)
                        {
                            const int x = cx * 2 + dx;
                            if (x >= tok_w)
                                continue;
                            const int r_cur = f * hw_tok + y * tok_w + x;
                            const int r_prv = (f - 1) * hw_tok + y * tok_w + x;
                            const float* p_cur = x0.data() + size_t(r_cur) * feat;
                            const float* p_prv = x0.data() + size_t(r_prv) * feat;
                            double d = 0.0;
                            for (int k = 0; k < feat; k++)
                                d += std::abs(p_cur[k] - p_prv[k]);
                            acc += d / double(feat);
                            cnt++;
                        }
                    }
                    const float rel_e = cnt > 0 ? float(acc / cnt) / x0_scale : 0.f;
                    const size_t idx = size_t(f - first_skip_t) * ctu_per_frame + cy * ctu_w + cx;
                    energy[idx] = rel_e;
                    sorted_e.push_back(rel_e);
                }
            }
        }
        if (sorted_e.empty())
            return false;
        std::sort(sorted_e.begin(), sorted_e.end());
        const size_t q_idx = std::min(sorted_e.size() - 1, size_t(std::floor(skip_quantile * float(sorted_e.size()))));
        // Sigma-aware quality guardrail: at high sigma, x0_hat carries higher estimation jitter,
        // while fast camera motion still spikes well above the noise floor.
        const float max_static_rel = 0.22f + 0.32f * std::clamp(sigma, 0.f, 1.f);
        const float thresh = std::min(sorted_e[q_idx], max_static_rel);

        // Mark active CTUs and expand 4-neighbor 1-CTU halo to protect motion edges.
        std::vector<uint8_t> is_active(size_t(skip_frames) * ctu_per_frame, 0);
        for (size_t idx = 0; idx < energy.size(); idx++)
            if (energy[idx] >= thresh)
                is_active[idx] = 1;
        std::vector<uint8_t> dilated = is_active;
        for (int sf = 0; sf < skip_frames; sf++)
        {
            const size_t base_i = size_t(sf) * ctu_per_frame;
            for (int cy = 0; cy < ctu_h; cy++)
                for (int cx = 0; cx < ctu_w; cx++)
                    if (is_active[base_i + cy * ctu_w + cx])
                    {
                        if (cy > 0) dilated[base_i + (cy - 1) * ctu_w + cx] = 1;
                        if (cy + 1 < ctu_h) dilated[base_i + (cy + 1) * ctu_w + cx] = 1;
                        if (cx > 0) dilated[base_i + cy * ctu_w + (cx - 1)] = 1;
                        if (cx + 1 < ctu_w) dilated[base_i + cy * ctu_w + (cx + 1)] = 1;
                    }
        }

        // Build packed TransformerLayout: keep text + condition_video intact, pack gen_video, keep audio intact.
        layout.text_rows = base.text_rows;
        layout.condition_video_rows = base.condition_video_rows;
        layout.condition_audio_rows = base.condition_audio_rows;
        layout.frame_tokens = 0;
        const int prefix_end = base.text_rows + base.condition_video_rows;
        const int audio_begin = base.text_rows + base.video_rows;
        layout.positions.reserve(base.positions.size());
        layout.tags.reserve(base.tags.size());
        layout.positions.insert(layout.positions.end(), base.positions.begin(), base.positions.begin() + prefix_end);
        layout.tags.insert(layout.tags.end(), base.tags.begin(), base.tags.begin() + prefix_end);

        entries.reserve(total_gen);
        int skipped_ctus = 0, total_ctus = skip_frames * ctu_per_frame;
        for (int f = 0; f < gen_frames; f++)
        {
            if (f < first_skip_t)
            {
                for (int r = f * hw_tok; r < (f + 1) * hw_tok; r++)
                {
                    CtuEntry e;
                    e.count = 1;
                    e.rows[0] = r;
                    entries.push_back(e);
                    layout.positions.push_back(base.positions[prefix_end + r]);
                    layout.tags.push_back(kVideoTag);
                }
                continue;
            }
            const size_t base_i = size_t(f - first_skip_t) * ctu_per_frame;
            for (int cy = 0; cy < ctu_h; cy++)
            {
                for (int cx = 0; cx < ctu_w; cx++)
                {
                    const bool keep_fine = dilated[base_i + cy * ctu_w + cx] != 0;
                    if (keep_fine)
                    {
                        for (int dy = 0; dy < 2; dy++)
                        {
                            const int y = cy * 2 + dy;
                            if (y >= tok_h) continue;
                            for (int dx = 0; dx < 2; dx++)
                            {
                                const int x = cx * 2 + dx;
                                if (x >= tok_w) continue;
                                const int r = f * hw_tok + y * tok_w + x;
                                CtuEntry e;
                                e.count = 1;
                                e.rows[0] = r;
                                entries.push_back(e);
                                layout.positions.push_back(base.positions[prefix_end + r]);
                                layout.tags.push_back(kVideoTag);
                            }
                        }
                    }
                    else
                    {
                        CtuEntry e;
                        for (int dy = 0; dy < 2; dy++)
                        {
                            const int y = cy * 2 + dy;
                            if (y >= tok_h) continue;
                            for (int dx = 0; dx < 2; dx++)
                            {
                                const int x = cx * 2 + dx;
                                if (x >= tok_w) continue;
                                const int r = f * hw_tok + y * tok_w + x;
                                e.rows[e.count++] = r;
                            }
                        }
                        if (e.count > 0)
                        {
                            // Keep 1 unaveraged representative token at its exact native RoPE position so noise
                            // variance stays strictly 1.0 (zero SNR/AdaLN mismatch); skipped siblings reuse their
                            // cached per-token Rectified Flow velocity.
                            entries.push_back(e);
                            layout.positions.push_back(base.positions[prefix_end + e.rows[0]]);
                            layout.tags.push_back(kVideoTag);
                            skipped_ctus++;
                        }
                    }
                }
            }
        }
        packed_gen_rows = (int)entries.size();
        if (packed_gen_rows >= total_gen)
        {
            reset();
            return false;
        }
        layout.video_rows = base.condition_video_rows + packed_gen_rows;
        layout.positions.insert(layout.positions.end(), base.positions.begin() + audio_begin, base.positions.end());
        layout.tags.insert(layout.tags.end(), base.tags.begin() + audio_begin, base.tags.end());
        cond_rows = cond_video_rows;
        gen_rows = total_gen;
        cached_vel.create(feat, total_gen);
        if (cached_vel.empty())
        {
            reset();
            return false;
        }
        std::memcpy(cached_vel.row(0), full_vel.row(vel_off), size_t(total_gen) * feat * sizeof(float));
        active = true;
        std::fprintf(stderr, "[CTU] Static-skip locked: %d/%d CTUs skipped (rel p50=%.2f, cap=%.2f) -> video tokens %d -> %d (-%.1f%%)\n",
            skipped_ctus, total_ctus, sorted_e[sorted_e.size() / 2], max_static_rel, total_gen, packed_gen_rows,
            100.0 * double(total_gen - packed_gen_rows) / double(total_gen));
        return true;
    }

    bool pack_video(const ncnn::Mat& full_video, ncnn::Mat& packed_video) const
    {
        packed_video.create(full_video.w, cond_rows + packed_gen_rows);
        if (packed_video.empty())
            return false;
        const int feat = full_video.w;
        if (cond_rows > 0)
            std::memcpy(packed_video.row(0), full_video.row(0), size_t(cond_rows) * feat * sizeof(float));
        for (int i = 0; i < packed_gen_rows; i++)
        {
            const auto& e = entries[i];
            std::memcpy(packed_video.row(cond_rows + i), full_video.row(cond_rows + e.rows[0]),
                size_t(feat) * sizeof(float));
        }
        return true;
    }

    bool unpack_velocity(const ncnn::Mat& packed_vel, ncnn::Mat& full_gen_vel) const
    {
        full_gen_vel.create(packed_vel.w, gen_rows);
        if (full_gen_vel.empty())
            return false;
        const int feat = packed_vel.w;
        const int p_off = packed_vel.h - packed_gen_rows;
        if (p_off < 0 || cached_vel.empty())
            return false;
        for (int i = 0; i < packed_gen_rows; i++)
        {
            const auto& e = entries[i];
            const float* src = packed_vel.row(p_off + i);
            std::memcpy(full_gen_vel.row(e.rows[0]), src, size_t(feat) * sizeof(float));
            // For skipped siblings in static CTUs, reuse their cached per-token Rectified Flow velocity
            // plus damped first-order local drift from the freshly evaluated representative token.
            if (e.count > 1)
            {
                const float* rep_cached = cached_vel.row(e.rows[0]);
                for (int m = 1; m < e.count; m++)
                {
                    const float* sib_cached = cached_vel.row(e.rows[m]);
                    float* dst = full_gen_vel.row(e.rows[m]);
                    for (int k = 0; k < feat; k++)
                        dst[k] = sib_cached[k] + 0.5f * (src[k] - rep_cached[k]);
                }
            }
        }
        return true;
    }
};

bool save_dpb_checkpoint(const std::string& dir, int completed_win, int num_win, int width, int height,
    int frames, uint64_t seed, const ncnn::Mat& video, const ncnn::Mat& audio, const ncnn::Mat& ltp_patch)
{
    if (dir.empty())
        return true;
    std::error_code ec;
    const auto d = std::filesystem::u8path(dir);
    std::filesystem::create_directories(d, ec);
    const auto final_p = d / "dpb_state.bin";
    const auto tmp_p = d / "dpb_state.bin.tmp";
    {
        std::ofstream f(tmp_p, std::ios::binary | std::ios::trunc);
        if (!f)
            return false;
        const uint64_t hdr[12] = {
            0x4833434B50543130ULL, // "H3CKPT10"
            uint64_t(completed_win), uint64_t(num_win), uint64_t(width), uint64_t(height), uint64_t(frames),
            seed, uint64_t(video.w), uint64_t(video.h), uint64_t(audio.w), uint64_t(audio.h),
            uint64_t(ltp_patch.empty() ? 0 : ltp_patch.h)
        };
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(video.data), std::streamsize(size_t(video.w) * video.h * sizeof(float)));
        f.write(reinterpret_cast<const char*>(audio.data), std::streamsize(size_t(audio.w) * audio.h * sizeof(float)));
        if (!ltp_patch.empty())
            f.write(reinterpret_cast<const char*>(ltp_patch.data), std::streamsize(size_t(ltp_patch.w) * ltp_patch.h * sizeof(float)));
        if (!f)
        {
            std::filesystem::remove(tmp_p, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_p, final_p, ec);
    if (ec)
    {
        std::filesystem::remove(final_p, ec);
        ec.clear();
        std::filesystem::rename(tmp_p, final_p, ec);
    }
    return !ec;
}

int load_dpb_checkpoint(const std::string& dir, int num_win, int width, int height, int frames, uint64_t seed,
    ncnn::Mat& video, ncnn::Mat& audio, ncnn::Mat& ltp_patch_out)
{
    if (dir.empty())
        return -1;
    const auto p = std::filesystem::u8path(dir) / "dpb_state.bin";
    std::ifstream f(p, std::ios::binary);
    if (!f)
        return -1;
    uint64_t hdr[12] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] != 0x4833434B50543130ULL || int(hdr[2]) != num_win || int(hdr[3]) != width
        || int(hdr[4]) != height || int(hdr[5]) != frames || hdr[6] != seed
        || int(hdr[7]) != video.w || int(hdr[8]) != video.h || int(hdr[9]) != audio.w || int(hdr[10]) != audio.h)
        return -1;
    const int completed_win = int(hdr[1]);
    if (completed_win < 0 || completed_win >= num_win)
        return -1;
    const size_t v_bytes = size_t(video.w) * video.h * sizeof(float);
    const size_t a_bytes = size_t(audio.w) * audio.h * sizeof(float);
    f.read(reinterpret_cast<char*>(video.data), std::streamsize(v_bytes));
    f.read(reinterpret_cast<char*>(audio.data), std::streamsize(a_bytes));
    if (!f)
        return -1;
    const int ltp_h = int(hdr[11]);
    if (ltp_h > 0)
    {
        ltp_patch_out.create(video.w, ltp_h);
        if (ltp_patch_out.empty())
            return -1;
        f.read(reinterpret_cast<char*>(ltp_patch_out.data), std::streamsize(size_t(video.w) * ltp_h * sizeof(float)));
        if (!f)
            return -1;
    }
    return completed_win;
}

bool sample_clip(std::string& error, H3ModelSet& models, Component component, ModulationBank& bank,
    const std::vector<float>& video_sigmas, const std::vector<float>& audio_sigmas,
    uint64_t seed, bool shared_keyframes, float draft_scale, int draft_steps_req,
    const std::string& latent_upscaler, int sparse_attn, float codec_skip, int codec_gop,
    bool dpb_refresh_beat, bool dpb_idr_beat, const std::string& checkpoint_dir, const std::string& preview_dir,
    Sampler sampler, Clip& clip, const RefRowLoRA* ref_lora = nullptr,
    bool stream_vae = false, const std::string& stream_rgb_path = "",
    const std::string& live_webm_path = "", const std::vector<int>& reroll_wins = {},
    const SpectralPlan* spectral_plan = nullptr, float spark_topk = 0.f)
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
            const int full_rows = condition.video.w * condition.video.h * condition.video.d / 4;
            if (reference && !condition.keep_mask.empty() && (int)condition.keep_mask.size() == full_rows)
            {
                ncnn::Mat full_patch(video.w, full_rows);
                if (full_patch.empty())
                {
                    error = "cannot allocate reference prune staging buffer";
                    return false;
                }
                patchify_video(noisy, full_patch, 0);
                for (int r = 0; r < full_rows; r++)
                {
                    if (condition.keep_mask[r])
                    {
                        std::memcpy(video.row(video_start), full_patch.row(r), size_t(video.w) * sizeof(float));
                        video_start++;
                    }
                }
            }
            else
            {
                patchify_video(noisy, video, video_start);
                video_start += full_rows;
            }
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
        && (clip.md_blend == "pin" || clip.md_blend == "dpb" || clip.md_blend == "warmup"))
    {
        md_win0_conditions.push_back(conditions[0]);
    }
    conditions.clear();
    const bool has_drive_audio = !clip.drive_audio.empty();
    if (has_drive_audio)
    {
        const int drive_len = clip.drive_audio.h / 2;
        const int copy_len = std::min(drive_len, audio_frames);
        std::memset(audio.row(audio_start), 0, (size_t)audio.w * (audio.h - audio_start) * sizeof(float));
        for (int ch = 0; ch < 2; ch++)
        {
            std::memcpy(audio.row(audio_start + ch * audio_frames), clip.drive_audio.row(ch * drive_len),
                (size_t)copy_len * audio.w * sizeof(float));
        }
        std::fprintf(stderr, "[DriveAudio] Pinned %d/%d clean audio latent frames at t=1.0 for exact lip-sync\n",
            copy_len, audio_frames);
    }
    else
    {
        noise.fill(audio.row(audio_start), (size_t)audio.w * (audio.h - audio_start));
    }

    Clock::time_point denoise_start = Clock::now();
    int start_step = 0;

    const bool use_spectral = spectral_plan && spectral_plan->active && !two_stage;
    ncnn::Mat spectral_eps_dct, spectral_coarse_init;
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
            Transformer draft_transformer(models, component, draft_layout, bank, sparse_attn, nullptr, spark_topk);
            denoise_start = Clock::now();
            for (int i = 0; i < draft_steps; i++)
            {
                const auto step = Clock::now();
                ncnn::Mat video_velocity, audio_velocity;
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                if (!draft_transformer.predict(error, draft_video, audio, clip.text, i, video_time, audio_time,
                        video_velocity, audio_velocity, nullptr, 0,
                        has_drive_audio ? audio_frames : 0, has_drive_audio))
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
                if (!has_drive_audio)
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
        if (use_spectral)
        {
            if (!spectral_init_coarse(initial, spectral_eps_dct, spectral_coarse_init,
                    spectral_plan->coarse_lw, spectral_plan->coarse_lh))
            {
                error = "cannot initialize 2D-DCT spectral coarse latent";
                return false;
            }
        }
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
        const int ov_lat_req = (dpb_idr_beat && clip.md_overlap_frames <= kVaeTailFrames)
            ? kVaeTailLatents
            : std::max(kVaeClipLatents, video_latent_frames(std::max(kVaeTailFrames + 1, clip.md_overlap_frames)));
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
        if (num_beats > num_win)
        {
            error = "number of '||' beats (" + std::to_string(num_beats)
                + ") exceeds GOP window count (" + std::to_string(num_win)
                + "); reduce beats or increase --frames / reduce --md-window";
            return false;
        }
        std::vector<int> win_to_beat(num_win, 0);
        if (num_beats > 0)
        {
            const bool has_timed = std::any_of(clip.md_beat_specs.begin(), clip.md_beat_specs.end(),
                [](const BeatSpec& s) { return s.seconds > 0.f || s.windows > 0; });
            if (!has_timed || (int)clip.md_beat_specs.size() != num_beats)
            {
                for (int w = 0; w < num_win; w++)
                    win_to_beat[w] = std::min(num_beats - 1, w * num_beats / num_win);
            }
            else
            {
                const double stride_sec = double(stride_lat) * double(kVaeClipFrames) / double(kVaeClipLatents * kVideoFps);
                std::vector<int> beat_wins(num_beats, 0);
                int explicit_sum = 0;
                int unspec_cnt = 0;
                for (int b = 0; b < num_beats; b++)
                {
                    const auto& sp = clip.md_beat_specs[b];
                    if (sp.windows > 0)
                    {
                        beat_wins[b] = sp.windows;
                        explicit_sum += beat_wins[b];
                    }
                    else if (sp.seconds > 0.f)
                    {
                        beat_wins[b] = std::max(1, (int)std::lround(double(sp.seconds) / stride_sec));
                        explicit_sum += beat_wins[b];
                    }
                    else
                    {
                        unspec_cnt++;
                    }
                }
                if (explicit_sum + unspec_cnt > num_win)
                {
                    int excess = explicit_sum + unspec_cnt - num_win;
                    std::fprintf(stderr, "[DPB] Warning: timed beat durations sum to %d windows (> %d available); compressing multi-window beats\n",
                        explicit_sum + unspec_cnt, num_win);
                    while (excess > 0)
                    {
                        int best = -1;
                        for (int b = 0; b < num_beats; b++)
                            if (beat_wins[b] > 1 && (best < 0 || beat_wins[b] > beat_wins[best]))
                                best = b;
                        if (best < 0)
                            break;
                        beat_wins[best]--;
                        explicit_sum--;
                        excess--;
                    }
                }
                int rem = std::max(0, num_win - explicit_sum);
                if (unspec_cnt > 0)
                {
                    const int base_u = rem / unspec_cnt;
                    int extra_u = rem % unspec_cnt;
                    for (int b = 0; b < num_beats; b++)
                    {
                        if (beat_wins[b] == 0)
                        {
                            beat_wins[b] = std::max(1, base_u + (extra_u > 0 ? 1 : 0));
                            if (extra_u > 0)
                                extra_u--;
                        }
                    }
                }
                else if (rem > 0)
                {
                    // Extend the final beat so all preceding explicit beat boundaries stay exact.
                    beat_wins[num_beats - 1] += rem;
                }
                int cursor = 0;
                for (int b = 0; b < num_beats && cursor < num_win; b++)
                {
                    const int end_w = (b + 1 == num_beats) ? num_win : std::min(num_win, cursor + std::max(1, beat_wins[b]));
                    for (int w = cursor; w < end_w; w++)
                        win_to_beat[w] = b;
                    cursor = end_w;
                }
            }
            const double stride_sec = double(stride_lat) * double(kVaeClipFrames) / double(kVaeClipLatents * kVideoFps);
            std::fprintf(stderr, "[DPB] Beat schedule (%d beats across %d GOP windows, stride %.2fs):\n",
                num_beats, num_win, stride_sec);
            for (int b = 0; b < num_beats; b++)
            {
                int w0 = -1, w1 = -1;
                for (int w = 0; w < num_win; w++)
                {
                    if (win_to_beat[w] == b)
                    {
                        if (w0 < 0) w0 = w;
                        w1 = w;
                    }
                }
                const int cnt = (w0 >= 0) ? (w1 - w0 + 1) : 0;
                std::fprintf(stderr, "  Beat %d/%d: win [%d..%d] (%d GOP, ~%.1fs)%s\n",
                    b + 1, num_beats, w0 + 1, w1 + 1, cnt, cnt * stride_sec,
                    (cnt >= 5 && clip.md_blend == "dpb") ? "  [note: long beat — use state description, not one-shot action verb]" : "");
            }
        }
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
                std::make_unique<Transformer>(models, component, beat_layouts.back(), bank, sparse_attn, nullptr, spark_topk));
        }
        auto beat_for_win = [&](int w) -> int {
            return num_beats > 0 ? win_to_beat[std::clamp(w, 0, num_win - 1)] : 0;
        };
        auto text_for_beat = [&](int b) -> const ncnn::Mat& {
            return num_beats > 0 ? clip.md_texts[b] : clip.text;
        };

        const int gen_video_rows = latent_frames * hw_tok;
        const int gen_audio_rows = 2 * audio_frames;
        // RAM guardrail: DWD hidden buffer requires gen_video_rows * 5376 * 4 bytes (~9.3 GB for 2-min 960x544).
        // Auto-fallback to streaming Video VAE (constant ~2 GB VRAM) on very long DPB videos.
        const bool want_dwd = models.lora() && models.lora()->has_dwd() && gen_video_rows <= 120000;
        if (models.lora() && models.lora()->has_dwd() && !want_dwd)
            std::fprintf(stderr, "[DPB] Long video (%d tokens): bypassing monolithic DWD buffer to keep RAM O(1)\n", gen_video_rows);
        ncnn::Mat win_video(video.w, win_lat * hw_tok);
        ncnn::Mat win_audio_mat(audio.w, 2 * win_audio);

        if (clip.md_blend == "pin" || clip.md_blend == "dpb" || clip.md_blend == "warmup")
        {
            const bool is_dpb = (clip.md_blend == "dpb");
            const bool is_warmup = (clip.md_blend == "warmup") && (total_steps - start_step >= 2);
            const int seq_end = is_warmup ? (total_steps - 1) : total_steps;
            if (want_dwd)
                clip.dwd_hidden.create(kDiTWidth, gen_video_rows);

            // DPB Long-Term Picture (LTP) anchor state.
            // When dpb_refresh_beat or dpb_idr_beat is enabled, uses Dual-Slot LTP:
            //   Slot 0 (ID-LTP, locked forever from win 0 or --dpb-id-image): preserves faces/outfits across cuts.
            //   Slot 1 (Scene-LTP / AV1 GOLDEN_FRAME): rolls every 2 GOPs inside a scene and resets on IDR cuts.
            const bool dual_ltp = is_dpb && (dpb_refresh_beat || dpb_idr_beat);
            std::vector<TransformerLayout> dpb_layouts;
            std::vector<std::unique_ptr<Transformer>> dpb_transformers;
            ncnn::Mat ltp_patch;
            int slot_rows = 0;
            int ltp_rows = 0;
            int ltp_w_locked = 0, ltp_h_locked = 0;
            ncnn::Mat dpb_video;

            auto refresh_dpb_scene_ltp = [&](int src_latent_frame) -> bool
            {
                if (!is_dpb || ltp_rows <= 0 || ltp_w_locked <= 0 || ltp_h_locked <= 0)
                    return true;
                ncnn::Mat raw = unpatchify_video(video, video_start + src_latent_frame * hw_tok, latent_w, latent_h, 1);
                if (raw.empty())
                {
                    error = "cannot extract refreshed DPB Scene-LTP anchor latent";
                    return false;
                }
                if (raw.w != ltp_w_locked || raw.h != ltp_h_locked)
                {
                    raw = resize_video_latent(raw, ltp_w_locked, ltp_h_locked);
                    if (raw.empty())
                    {
                        error = "cannot resize refreshed DPB Scene-LTP anchor latent";
                        return false;
                    }
                }
                fill_video_noise(noise, raw, true);
                // Dual-Slot LTP: keep Slot 0 (ID-LTP) immutable, overwrite only Slot 1 (Scene-LTP).
                patchify_video(raw, ltp_patch, dual_ltp ? slot_rows : 0);
                return true;
            };

            auto init_dpb_ltp = [&]() -> bool
            {
                if (!is_dpb || ltp_rows > 0)
                    return true;
                const bool has_explicit_id = !clip.dpb_id_latent.empty();
                ncnn::Mat id_raw = has_explicit_id
                    ? clip.dpb_id_latent.clone()
                    : (!md_win0_conditions.empty()
                        ? md_win0_conditions[0].video.clone()
                        : unpatchify_video(video, video_start, latent_w, latent_h, 1));
                ncnn::Mat scene_raw = !md_win0_conditions.empty()
                    ? md_win0_conditions[0].video.clone()
                    : unpatchify_video(video, video_start, latent_w, latent_h, 1);
                if (id_raw.empty() || scene_raw.empty())
                {
                    error = "cannot extract DPB LTP anchor latent";
                    return false;
                }
                const int max_short_edge = dual_ltp ? 18 : 24; // Dual-Slot: ~144x2 = ~288 tok; Single: ~252 tok
                int ltp_w = scene_raw.w;
                int ltp_h = scene_raw.h;
                const int short_edge = std::min(ltp_w, ltp_h);
                if (short_edge > max_short_edge)
                {
                    const float s = float(max_short_edge) / float(short_edge);
                    ltp_w = std::max(2, int(std::lround(ltp_w * s / 2.f)) * 2);
                    ltp_h = std::max(2, int(std::lround(ltp_h * s / 2.f)) * 2);
                }
                if (id_raw.w != ltp_w || id_raw.h != ltp_h)
                {
                    id_raw = resize_video_latent(id_raw, ltp_w, ltp_h);
                    if (id_raw.empty())
                    {
                        error = "cannot resize DPB ID-LTP anchor latent";
                        return false;
                    }
                }
                if (scene_raw.w != ltp_w || scene_raw.h != ltp_h)
                {
                    scene_raw = resize_video_latent(scene_raw, ltp_w, ltp_h);
                    if (scene_raw.empty())
                    {
                        error = "cannot resize DPB Scene-LTP anchor latent";
                        return false;
                    }
                }
                ltp_w_locked = ltp_w;
                ltp_h_locked = ltp_h;
                slot_rows = (ltp_w / 2) * (ltp_h / 2);
                ltp_rows = dual_ltp ? (2 * slot_rows) : slot_rows;
                ltp_patch.create(video.w, ltp_rows);
                if (ltp_patch.empty())
                {
                    error = "cannot allocate DPB LTP patch buffer";
                    return false;
                }
                ncnn::Mat id_noisy = id_raw.clone();
                if (id_noisy.empty())
                {
                    error = "cannot clone DPB ID-LTP anchor latent";
                    return false;
                }
                fill_video_noise(noise, id_noisy, true);
                patchify_video(id_noisy, ltp_patch, 0);
                if (dual_ltp)
                {
                    if (has_explicit_id)
                    {
                        ncnn::Mat scene_noisy = scene_raw.clone();
                        if (scene_noisy.empty())
                        {
                            error = "cannot clone DPB Scene-LTP anchor latent";
                            return false;
                        }
                        fill_video_noise(noise, scene_noisy, true);
                        patchify_video(scene_noisy, ltp_patch, slot_rows);
                    }
                    else
                    {
                        std::memcpy(ltp_patch.row(slot_rows), ltp_patch.row(0), size_t(slot_rows) * video.w * sizeof(float));
                    }
                }

                std::vector<Condition> ltp_conditions;
                Condition id_cond;
                id_cond.kind = ReferenceKind::Image;
                id_cond.video = std::move(id_raw);
                id_cond.last_frame = false;
                ltp_conditions.push_back(std::move(id_cond));
                if (dual_ltp)
                {
                    Condition scene_cond;
                    scene_cond.kind = ReferenceKind::Image;
                    scene_cond.video = std::move(scene_raw);
                    scene_cond.last_frame = false;
                    ltp_conditions.push_back(std::move(scene_cond));
                }

                dpb_layouts.reserve(beat_count);
                dpb_transformers.reserve(beat_count);
                for (int b = 0; b < beat_count; b++)
                {
                    const auto& tags_b = num_beats > 0 ? clip.md_prompts[b].tags : base_tags;
                    dpb_layouts.push_back(make_transformer_layout(
                        tags_b, ltp_conditions, latent_w, latent_h, win_lat, win_audio, /*reference=*/true));
                }
                for (int b = 0; b < beat_count; b++)
                    dpb_transformers.push_back(
                        std::make_unique<Transformer>(models, component, dpb_layouts[b], bank, sparse_attn, nullptr, spark_topk));
                dpb_video.create(video.w, ltp_rows + win_lat * hw_tok);
                if (dpb_video.empty())
                {
                    error = "cannot allocate DPB GOP video buffer";
                    return false;
                }
                const double kv_mib = double(ltp_rows) * kDiTBlocks * (2.0 * kDiTHeads * kDiTHeadWidth * 2.0) / double(kMiB);
                const char* id_src = has_explicit_id ? "--dpb-id-image" : (!md_win0_conditions.empty() ? "first-image" : "frame-0");
                std::fprintf(stderr, "[DPB] %s LTP anchor locked: %dx%d latent (%d tokens, %.1f MiB KV if cached, Slot-0=%s)\n",
                    dual_ltp ? "Dual-Slot (ID+Scene)" : "Single-Slot", ltp_w, ltp_h, ltp_rows, kv_mib, id_src);
                if (dual_ltp && !has_explicit_id && md_win0_conditions.empty())
                    std::fprintf(stderr, "[DPB] Tip: pure T2V locks Frame 0 into Slot-0 ID-LTP; avoid transient props in Beat 1 or pass --dpb-id-image <portrait>\n");
                return true;
            };

            // Optional GOP-level checkpoint resume for 1-3 minute DPB renders.
            int start_win = 0;
            int done_w_ckpt = -1;
            int prev_beat = -1;
            int beat_start_win = 0;
            auto is_reroll_target = [&](int w0) -> bool
            {
                return std::find(reroll_wins.begin(), reroll_wins.end(), w0 + 1) != reroll_wins.end();
            };
            if (is_dpb && !checkpoint_dir.empty())
            {
                ncnn::Mat saved_ltp;
                const int done_w = load_dpb_checkpoint(checkpoint_dir, num_win, width, height, workload.frames, seed,
                    video, audio, saved_ltp);
                if (done_w >= 0)
                {
                    done_w_ckpt = done_w;
                    if (!init_dpb_ltp())
                        return false;
                    if (!saved_ltp.empty() && saved_ltp.h == ltp_patch.h && saved_ltp.w == ltp_patch.w)
                        std::memcpy(ltp_patch.data, saved_ltp.data, size_t(ltp_patch.w) * ltp_patch.h * sizeof(float));
                    start_win = done_w + 1;
                    prev_beat = beat_for_win(done_w);
                    beat_start_win = done_w;
                    while (beat_start_win > 0 && beat_for_win(beat_start_win - 1) == prev_beat)
                        beat_start_win--;
                    if (!reroll_wins.empty())
                    {
                        for (int rw : reroll_wins)
                        {
                            if (rw >= 1 && rw <= num_win)
                                start_win = std::min(start_win, rw - 1);
                        }
                        std::fprintf(stderr, "[DPB] In-place re-roll mode: loaded checkpoint (1..%d/%d), re-rolling %zu window(s)\n",
                            done_w + 1, num_win, reroll_wins.size());
                    }
                    else
                    {
                        std::fprintf(stderr, "[DPB] Resumed from checkpoint: skipping completed windows 1..%d/%d\n",
                            done_w + 1, num_win);
                    }
                }
            }

            // 24-channel In-Loop DPB Filter (HEVC SAO-style LF Moment Anchor + HF Overshoot Cap):
            // Prevents autoregressive exposure/shadow drift AND 2nd-order high-frequency over-sharpening (1.03^N)
            // without ever amplifying high-frequency noise or distorting normal texture sharpness.
            bool has_ref_moments = false;
            float ref_ch_mean[kVideoLatentChannels] = {};
            float ref_ch_std[kVideoLatentChannels] = {};
            float ref_hf_std[kVideoLatentChannels] = {};
            auto compute_band_moments = [&](int base_row, int num_frames, float out_mean[kVideoLatentChannels],
                                            float out_std[kVideoLatentChannels], float out_hf_std[kVideoLatentChannels],
                                            std::vector<ncnn::Mat>* out_lf = nullptr)
            {
                double sum[kVideoLatentChannels] = {}, sq[kVideoLatentChannels] = {}, hf_sq[kVideoLatentChannels] = {};
                const double n = double(num_frames) * double(latent_w) * double(latent_h);
                if (out_lf)
                    out_lf->resize(num_frames);
                for (int f = 0; f < num_frames; f++)
                {
                    ncnn::Mat z = unpatchify_video(video, base_row + f * hw_tok, latent_w, latent_h, 1);
                    ncnn::Mat lf(latent_w, latent_h, 1, kVideoLatentChannels);
                    for (int c = 0; c < kVideoLatentChannels; c++)
                    {
                        const float* src = z.channel(c);
                        float* dst = lf.channel(c);
                        for (int y = 0; y < latent_h; y++)
                        {
                            const int y0 = std::max(0, y - 1), y1 = std::min(latent_h - 1, y + 1);
                            for (int x = 0; x < latent_w; x++)
                            {
                                const int x0 = std::max(0, x - 1), x1 = std::min(latent_w - 1, x + 1);
                                // 3x3 separable Gaussian [1,2,1]/4 x [1,2,1]/4 low-pass filter
                                const float v = (src[y0 * latent_w + x0] + 2.f * src[y0 * latent_w + x] + src[y0 * latent_w + x1]
                                    + 2.f * src[y * latent_w + x0] + 4.f * src[y * latent_w + x] + 2.f * src[y * latent_w + x1]
                                    + src[y1 * latent_w + x0] + 2.f * src[y1 * latent_w + x] + src[y1 * latent_w + x1]) * (1.f / 16.f);
                                const double hf = double(src[y * latent_w + x]) - double(v);
                                dst[y * latent_w + x] = v;
                                sum[c] += v;
                                sq[c] += double(v) * double(v);
                                hf_sq[c] += hf * hf;
                            }
                        }
                    }
                    if (out_lf)
                        (*out_lf)[f] = std::move(lf);
                }
                for (int c = 0; c < kVideoLatentChannels; c++)
                {
                    const double m = sum[c] / std::max(1.0, n);
                    out_mean[c] = float(m);
                    out_std[c] = float(std::sqrt(std::max(1e-6, sq[c] / std::max(1.0, n) - m * m)));
                    out_hf_std[c] = float(std::sqrt(std::max(1e-6, hf_sq[c] / std::max(1.0, n))));
                }
            };
            auto record_latent_moments = [&](int base_row, int num_rows)
            {
                const int num_frames = (hw_tok > 0) ? (num_rows / hw_tok) : 0;
                if (num_frames <= 0)
                    return;
                compute_band_moments(base_row, num_frames, ref_ch_mean, ref_ch_std, ref_hf_std, nullptr);
                has_ref_moments = true;
            };
            auto anchor_latent_moments = [&](int base_row, int num_frames)
            {
                if (!has_ref_moments || num_frames <= 0)
                    return;
                float cur_mean[kVideoLatentChannels], cur_std[kVideoLatentChannels], cur_hf_std[kVideoLatentChannels];
                std::vector<ncnn::Mat> lf_frames;
                compute_band_moments(base_row, num_frames, cur_mean, cur_std, cur_hf_std, &lf_frames);

                // Auto-detect scene cut: if LF mean shifted strongly across channels, adopt new scene reference.
                double rel_shift = 0.0;
                for (int c = 0; c < kVideoLatentChannels; c++)
                    rel_shift += std::abs(double(cur_mean[c] - ref_ch_mean[c])) / std::max(0.1, double(ref_ch_std[c]));
                if (rel_shift / double(kVideoLatentChannels) > 0.55)
                {
                    std::memcpy(ref_ch_mean, cur_mean, sizeof(ref_ch_mean));
                    std::memcpy(ref_ch_std, cur_std, sizeof(ref_ch_std));
                    std::memcpy(ref_hf_std, cur_hf_std, sizeof(ref_hf_std));
                    return;
                }

                float gain[kVideoLatentChannels], shift[kVideoLatentChannels], hf_gain[kVideoLatentChannels];
                constexpr float kDeadzone = 0.02f;
                constexpr float kHfCap = 1.02f;
                for (int c = 0; c < kVideoLatentChannels; c++)
                {
                    const float delta = std::log(std::max(1e-4f, cur_std[c]) / std::max(1e-4f, ref_ch_std[c]));
                    float g = 1.f;
                    if (std::abs(delta) > kDeadzone)
                    {
                        const float excess = (delta > 0.f ? (delta - kDeadzone) : (delta + kDeadzone));
                        g = std::clamp(std::exp(-0.65f * excess), 0.95f, 1.05f);
                    }
                    gain[c] = g;
                    shift[c] = ref_ch_mean[c] - cur_mean[c];
                    // HEVC SAO-style one-sided HF cap: never amplify latent HF (avoids 32x32 patch ringing), only damp overshoot > 1.02x ref
                    const float hf_limit = kHfCap * ref_hf_std[c];
                    hf_gain[c] = (cur_hf_std[c] > hf_limit) ? std::max(0.90f, hf_limit / cur_hf_std[c]) : 1.f;
                }
                for (int f = 0; f < num_frames; f++)
                {
                    const float ramp = std::min(1.f, float(f + 1) / 4.f);
                    ncnn::Mat z = unpatchify_video(video, base_row + f * hw_tok, latent_w, latent_h, 1);
                    const ncnn::Mat& lf = lf_frames[f];
                    for (int c = 0; c < kVideoLatentChannels; c++)
                    {
                        float* zp = z.channel(c);
                        const float* lp = lf.channel(c);
                        const float g = 1.f + ramp * (gain[c] - 1.f);
                        const float hg = 1.f + ramp * (hf_gain[c] - 1.f);
                        const float sh = ramp * shift[c];
                        const float m = cur_mean[c];
                        const int pixels = latent_w * latent_h;
                        for (int i = 0; i < pixels; i++)
                        {
                            const float l_val = lp[i];
                            const float h_val = zp[i] - l_val;
                            zp[i] = (l_val - m) * g + m + sh + h_val * hg;
                        }
                    }
                    patchify_video(z, video, base_row + f * hw_tok);
                }
            };

            // Progressive per-GOP Video VAE streaming state (disabled automatically on checkpoint resume).
            StreamingVideoVae stream_vae_dec;
            std::ofstream stream_rgb_file;
            LiveWebmWriter live_webm_writer;
            bool stream_vae_enabled = stream_vae && is_dpb && start_win == 0 && reroll_wins.empty() && !stream_rgb_path.empty() && !want_dwd;
            bool stream_vae_tried = false;
            auto run_stream_vae_step = [&](int committed_latents) -> bool
            {
                if (!stream_vae_enabled)
                    return true;
                if (!stream_vae_tried)
                {
                    stream_vae_tried = true;
                    if (!stream_vae_dec.init(error, models, latent_w, latent_h, latent_frames))
                    {
                        stream_vae_enabled = false;
                        error.clear();
                        return true;
                    }
                    stream_rgb_file.open(std::filesystem::u8path(stream_rgb_path), std::ios::binary | std::ios::trunc);
                    if (!stream_rgb_file)
                    {
                        std::fprintf(stderr, "[StreamVAE] Cannot open temp stream file %s; falling back\n", stream_rgb_path.c_str());
                        models.release_sidecar_vae();
                        stream_vae_enabled = false;
                        return true;
                    }
                    if (!live_webm_path.empty())
                    {
                        const int lw_status = live_webm_writer.open(std::filesystem::u8path(live_webm_path), width, height);
                        if (lw_status != VideoOk)
                        {
                            std::fprintf(stderr, "[LiveWebM] Warning: cannot open %s (status=%d); continuing without live WebM\n",
                                live_webm_path.c_str(), lw_status);
                        }
                        else
                        {
                            std::fprintf(stderr, "[LiveWebM] Streaming zero-FFmpeg VP9 clusters -> %s (%dx%d @ %dfps)\n",
                                live_webm_path.c_str(), width, height, kVideoFps);
                        }
                    }
                }
                int frames_before = live_webm_writer.written_frames();
                const auto write_raw = [&](std::string& fe, const ncnn::Mat& f) -> bool
                {
                    const size_t bytes = size_t(f.w) * f.h * 3;
                    stream_rgb_file.write(static_cast<const char*>(f.data), std::streamsize(bytes));
                    if (!stream_rgb_file)
                    {
                        fe = "failed writing streaming VAE RGB frame";
                        return false;
                    }
                    if (live_webm_writer.is_open())
                    {
                        const int ws = live_webm_writer.write_frame(f);
                        if (ws != VideoOk)
                            std::fprintf(stderr, "[LiveWebM] Warning: frame encode error (%d)\n", ws);
                    }
                    return true;
                };
                if (!stream_vae_dec.decode_ready(error, video, video_start, committed_latents, write_raw, preview_dir))
                    return false;
                if (live_webm_writer.is_open() && live_webm_writer.written_frames() > frames_before)
                {
                    const int fs = live_webm_writer.flush_cluster();
                    if (fs == VideoOk)
                    {
                        std::fprintf(stderr, "[LiveWebM] Flushed cluster #%d (%d frames, %.1f KB committed)\n",
                            live_webm_writer.clusters(), live_webm_writer.written_frames(),
                            double(live_webm_writer.committed_bytes()) / 1024.0);
                    }
                }
                return true;
            };

            // Sequential clean-history pass (pin/dpb): Window w freezes overlap from Window w-1 at t=0.999/1.0
            // so Step 0 immediately sees the exact subject identity, outfit, lighting, and motion.
            // In DPB mode, Window w>=1 also injects compact LTP anchor(s) via bounded ref2va RoPE.
            for (int w = start_win; w < num_win; w++)
            {
                const bool is_reroll = (!reroll_wins.empty() && w <= done_w_ckpt);
                if (is_reroll && !is_reroll_target(w))
                    continue;
                if (auto* cache = models.reference_cache())
                    cache->clear();
                const auto win_start_t = Clock::now();
                const int t0 = win_starts[w];
                const int a0 = audio_starts[w];
                const int commit_ov_l = (w == 0) ? 0 : (win_starts[w - 1] + win_lat - t0);
                const int commit_a_ov_l = (w == 0) ? 0 : std::max(0, audio_starts[w - 1] + win_audio - a0);
                const int b_idx = beat_for_win(w);
                const bool beat_changed = (b_idx != prev_beat);
                const bool idr_cut = is_dpb && (dpb_idr_beat || is_reroll) && w > 0 && (beat_changed || is_reroll);
                const int ov_l = idr_cut ? 0 : commit_ov_l;
                const int a_ov_l = idr_cut ? 0 : commit_a_ov_l;
                if (beat_changed)
                    beat_start_win = w;
                // AV1 GOLDEN_FRAME rolling LTP refresh policy (Dual-Slot only):
                // Slot-0 (ID/First-Image/Frame-0 anchor) must remain immutable so long takes never degrade into
                // a generational-loss photocopy loop; only Slot-1 Scene-LTP rolls in Dual-Slot mode.
                const bool can_roll_ltp = dual_ltp;
                const bool gf_refresh = !idr_cut && can_roll_ltp && (beat_changed || (w % 2 == 0));
                if (is_dpb && w > 0 && gf_refresh && ltp_rows > 0)
                {
                    const int src_f = std::max(0, win_starts[w - 1] + std::max(0, win_lat - 2));
                    if (!refresh_dpb_scene_ltp(src_f))
                        return false;
                    std::fprintf(stderr, "[DPB] AV1 GOLDEN_FRAME refresh (win %d%s): updated %s from latent frame %d\n",
                        w + 1, beat_changed ? ", beat-cut" : "", dual_ltp ? "Slot-1 Scene-LTP" : "Slot-0 LTP", src_f);
                }
                prev_beat = b_idx;
                const ncnn::Mat& beat_text = text_for_beat(b_idx);
                const bool use_win0_cond = (w == 0 && !md_win0_conditions.empty());
                const uint64_t reroll_salt = is_reroll ? 0x517cc1b727220a95ULL : 0ULL;
                GaussianNoise win_lcm_noise(seed + 0x9e3779b97f4a7c15ULL + uint64_t(w) * 1315423911ULL + reroll_salt);
                std::vector<float> win_old_v_denoised, win_old_a_denoised;
                auto step_update = [&](float* v_dst, const float* v_vel, size_t v_cnt, float* a_dst, const float* a_vel,
                                       size_t a_cnt, int step_idx)
                {
                    if (is_dpb && sampler == Sampler::Lcm)
                    {
                        lcm_step(v_dst, v_vel, v_cnt, video_sigmas[step_idx], video_sigmas[step_idx + 1], win_lcm_noise);
                        if (!has_drive_audio && a_cnt > 0)
                            lcm_step(a_dst, a_vel, a_cnt, audio_sigmas[step_idx], audio_sigmas[step_idx + 1], win_lcm_noise);
                    }
                    else if (is_dpb && sampler == Sampler::ResMultistep)
                    {
                        const float v_prev = step_idx > start_step ? video_sigmas[step_idx - 1] : 0.f;
                        const float a_prev = step_idx > start_step ? audio_sigmas[step_idx - 1] : 0.f;
                        res_multistep_step(v_dst, v_vel, v_cnt, video_sigmas[step_idx], video_sigmas[step_idx + 1],
                            v_prev, win_old_v_denoised);
                        if (!has_drive_audio && a_cnt > 0)
                            res_multistep_step(a_dst, a_vel, a_cnt, audio_sigmas[step_idx], audio_sigmas[step_idx + 1],
                                a_prev, win_old_a_denoised);
                    }
                    else
                    {
                        euler_step(v_dst, v_vel, v_cnt, video_sigmas[step_idx], video_sigmas[step_idx + 1]);
                        if (!has_drive_audio && a_cnt > 0)
                            euler_step(a_dst, a_vel, a_cnt, audio_sigmas[step_idx], audio_sigmas[step_idx + 1]);
                    }
                };

                if (use_win0_cond)
                {
                    const auto& tags0 = num_beats > 0 ? clip.md_prompts[b_idx].tags : base_tags;
                    auto win0_layout = make_transformer_layout(
                        tags0, md_win0_conditions, latent_w, latent_h, win_lat, win_audio, reference);
                    Transformer win0_transformer(models, component, win0_layout, bank, sparse_attn, nullptr, spark_topk);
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
                        const float bank_pin_t = is_dpb ? pinned_video_timestep(kDpbPrefixNoiseAug, video_sigmas[i]) : -1.f;
                        const bool capture_dwd = (!is_warmup) && (i + 1 == total_steps) && want_dwd;
                        ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                        if (!win0_transformer.predict(error, win0_video, win_audio_mat, beat_text, i, video_time, audio_time,
                                v_vel_w, a_vel_w, capture_dwd ? &hidden_w : nullptr, 0,
                                has_drive_audio ? win_audio : 0, is_dpb || has_drive_audio, bank_pin_t))
                            return false;
                        const int v_off = v_vel_w.h - win_lat * hw_tok;
                        step_update(win0_video.row(video_start), v_vel_w.row(v_off),
                            size_t(win_lat) * hw_tok * video.w, win_audio_mat.row(0),
                            a_vel_w.row(a_vel_w.h - 2 * win_audio), size_t(2 * win_audio) * audio.w, i);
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
                    if (is_dpb)
                        record_latent_moments(video_start, win_lat * hw_tok);
                    for (int ch = 0; ch < 2; ch++)
                    {
                        std::memcpy(audio.row(audio_start + ch * audio_frames + a0), win_audio_mat.row(ch * win_audio),
                            size_t(win_audio) * audio.w * sizeof(float));
                    }
                    std::fprintf(stderr, "DiT[MD %s win %d/%d (fl2va-cond), beat %d/%d] %.2f s\n",
                        clip.md_blend.c_str(), w + 1, num_win, b_idx + 1, beat_count, elapsed_seconds(win_start_t));
                    if (!init_dpb_ltp())
                        return false;
                    if (is_dpb && !checkpoint_dir.empty())
                        save_dpb_checkpoint(checkpoint_dir, w, num_win, width, height, workload.frames, seed, video, audio, ltp_patch);
                    if (!run_stream_vae_step(win_lat))
                        return false;
                    continue;
                }

                // Always preserve Slot-0 ID-LTP memory across IDR scene cuts (even without --dpb-id-image!):
                // on idr_cut in dual-slot mode, duplicate Slot-0 (ID-LTP) into Slot-1 so the new scene inherits
                // the exact character faces/outfits from win 0 without leaking the previous scene's Slot-1 layout.
                const bool use_dpb_ltp = is_dpb && w > 0 && ltp_rows > 0;
                auto& transformer = use_dpb_ltp ? *dpb_transformers[b_idx] : *beat_transformers[b_idx];
                ncnn::Mat& active_win_video = use_dpb_ltp ? dpb_video : win_video;
                const int active_v_base = use_dpb_ltp ? ltp_rows : 0;

                if (use_dpb_ltp)
                {
                    if (idr_cut && dual_ltp && slot_rows > 0)
                    {
                        std::memcpy(active_win_video.row(0), ltp_patch.data, size_t(slot_rows) * video.w * sizeof(float));
                        std::memcpy(active_win_video.row(slot_rows), ltp_patch.data, size_t(slot_rows) * video.w * sizeof(float));
                    }
                    else
                    {
                        std::memcpy(active_win_video.row(0), ltp_patch.data, size_t(ltp_rows) * video.w * sizeof(float));
                    }
                }
                std::vector<float> str_clean, str_eps;
                const bool use_str_aug = is_dpb && w > 0 && ov_l > 0 && !idr_cut;
                if (idr_cut)
                {
                    // H.265/AV1 IDR Clean Scene Cut: fresh Gaussian noise for entire window (ov_l=0, zero morphing!)
                    win_lcm_noise.fill(active_win_video.row(active_v_base), size_t(win_lat) * hw_tok * video.w);
                    if (has_drive_audio)
                    {
                        std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                            size_t(win_audio) * audio.w * sizeof(float));
                        std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                            size_t(win_audio) * audio.w * sizeof(float));
                    }
                    else
                    {
                        win_lcm_noise.fill(win_audio_mat.row(0), size_t(2 * win_audio) * audio.w);
                    }
                    std::fprintf(stderr, "[DPB] H.265/AV1 IDR Clean Scene Cut (win %d, beat %d/%d): flushed STR overlap\n",
                        w + 1, b_idx + 1, beat_count);
                }
                else
                {
                    std::memcpy(active_win_video.row(active_v_base), video.row(video_start + t0 * hw_tok),
                        size_t(win_lat) * hw_tok * video.w * sizeof(float));
                    // Asymmetric Diffusion Forcing prefix noise augmentation (tela-matched):
                    // Preserve clean STR prefix + fixed per-window Gaussian noise; each step applies
                    // x_pin = t_pin * clean + (1 - t_pin) * eps AND matches DiT AdaLN timestep = t_pin,
                    // while Slot-0 LTP remains razor-sharp at t = kConditionTime (0.999).
                    if (use_str_aug)
                    {
                        const size_t str_cnt = size_t(ov_l) * hw_tok * video.w;
                        str_clean.assign(active_win_video.row(active_v_base), active_win_video.row(active_v_base) + str_cnt);
                        str_eps.resize(str_cnt);
                        win_lcm_noise.fill(str_eps.data(), str_cnt);
                    }
                    std::memcpy(win_audio_mat.row(0), audio.row(audio_start + a0),
                        size_t(win_audio) * audio.w * sizeof(float));
                    std::memcpy(win_audio_mat.row(win_audio), audio.row(audio_start + audio_frames + a0),
                        size_t(win_audio) * audio.w * sizeof(float));
                }
                auto apply_str_prefix_aug = [&](float* dst, float sigma_v) -> float
                {
                    const float pin_t = is_dpb ? pinned_video_timestep(kDpbPrefixNoiseAug, sigma_v) : -1.f;
                    if (use_str_aug && dst)
                    {
                        const float s_pin = 1.f - pin_t;
                        const size_t str_cnt = str_clean.size();
                        for (size_t k = 0; k < str_cnt; k++)
                            dst[k] = pin_t * str_clean[k] + s_pin * str_eps[k];
                    }
                    return pin_t;
                };

                auto update_win_audio = [&](const ncnn::Mat& a_vel_w, int step_idx) -> bool
                {
                    if (has_drive_audio)
                        return true;
                    const int a_off = a_vel_w.h - 2 * win_audio;
                    const int new_a_rows = win_audio - a_ov_l;
                    if (is_dpb && sampler == Sampler::Lcm)
                    {
                        for (int ch = 0; ch < 2; ch++)
                            lcm_step(win_audio_mat.row(ch * win_audio + a_ov_l), a_vel_w.row(a_off + ch * win_audio + a_ov_l),
                                size_t(new_a_rows) * audio.w, audio_sigmas[step_idx], audio_sigmas[step_idx + 1], win_lcm_noise);
                    }
                    else if (is_dpb && sampler == Sampler::ResMultistep)
                    {
                        const float a_prev = step_idx > start_step ? audio_sigmas[step_idx - 1] : 0.f;
                        ncnn::Mat a_pack(audio.w, 2 * new_a_rows), av_pack(audio.w, 2 * new_a_rows);
                        if (a_pack.empty() || av_pack.empty())
                        {
                            error = "cannot allocate DPB audio res_multistep buffer";
                            return false;
                        }
                        for (int ch = 0; ch < 2; ch++)
                        {
                            std::memcpy(a_pack.row(ch * new_a_rows), win_audio_mat.row(ch * win_audio + a_ov_l),
                                size_t(new_a_rows) * audio.w * sizeof(float));
                            std::memcpy(av_pack.row(ch * new_a_rows), a_vel_w.row(a_off + ch * win_audio + a_ov_l),
                                size_t(new_a_rows) * audio.w * sizeof(float));
                        }
                        res_multistep_step(a_pack.row(0), av_pack.row(0), size_t(2 * new_a_rows) * audio.w,
                            audio_sigmas[step_idx], audio_sigmas[step_idx + 1], a_prev, win_old_a_denoised);
                        for (int ch = 0; ch < 2; ch++)
                            std::memcpy(win_audio_mat.row(ch * win_audio + a_ov_l), a_pack.row(ch * new_a_rows),
                                size_t(new_a_rows) * audio.w * sizeof(float));
                    }
                    else
                    {
                        for (int ch = 0; ch < 2; ch++)
                            euler_step(win_audio_mat.row(ch * win_audio + a_ov_l), a_vel_w.row(a_off + ch * win_audio + a_ov_l),
                                size_t(new_a_rows) * audio.w, audio_sigmas[step_idx], audio_sigmas[step_idx + 1]);
                    }
                    return true;
                };

                int win_refine_start = start_step;
                const int new_lat = win_lat - ov_l;
                // Cap half-FPS I-anchor warp to at most 2 steps on DPB windows so at least 6/8 full-FPS 2nd-order steps
                // always refine high-frequency details and prevent 16x16 patch seam accumulation across chained GOPs.
                const int win_gop_steps = (is_dpb && codec_gop > 0 && new_lat >= 5 && (seq_end - start_step) >= 3)
                    ? std::min(std::min(codec_gop, 2), seq_end - start_step - 2)
                    : 0;
                if (win_gop_steps > 0)
                {
                    // Keep all STR pinned frames [0..ov_l) intact; subsample new frames [ov_l..win_lat) by 2x.
                    std::vector<int> win_anchors;
                    for (int f = 0; f < ov_l; f++)
                        win_anchors.push_back(f);
                    for (int f = ov_l; f < win_lat; f += 2)
                        win_anchors.push_back(f);
                    if (win_anchors.back() != win_lat - 1)
                        win_anchors.push_back(win_lat - 1);
                    const int num_wa = (int)win_anchors.size();
                    const int new_wa = num_wa - ov_l;
                    const int wa_rows = num_wa * hw_tok;

                    const auto& base_lay = transformer.layout();
                    TransformerLayout wg_layout;
                    wg_layout.text_rows = base_lay.text_rows;
                    wg_layout.condition_video_rows = base_lay.condition_video_rows;
                    wg_layout.condition_audio_rows = base_lay.condition_audio_rows;
                    wg_layout.video_rows = base_lay.condition_video_rows + wa_rows;
                    wg_layout.frame_tokens = 0;
                    const int prefix_end = base_lay.text_rows + base_lay.condition_video_rows;
                    const int audio_begin = base_lay.text_rows + base_lay.video_rows;
                    wg_layout.positions.reserve(prefix_end + wa_rows + (base_lay.positions.size() - audio_begin));
                    wg_layout.tags.reserve(wg_layout.positions.capacity());
                    wg_layout.positions.insert(wg_layout.positions.end(), base_lay.positions.begin(), base_lay.positions.begin() + prefix_end);
                    wg_layout.tags.insert(wg_layout.tags.end(), base_lay.tags.begin(), base_lay.tags.begin() + prefix_end);
                    for (int f : win_anchors)
                    {
                        const int src_b = prefix_end + f * hw_tok;
                        wg_layout.positions.insert(wg_layout.positions.end(),
                            base_lay.positions.begin() + src_b, base_lay.positions.begin() + src_b + hw_tok);
                        wg_layout.tags.insert(wg_layout.tags.end(), hw_tok, kVideoTag);
                    }
                    wg_layout.positions.insert(wg_layout.positions.end(), base_lay.positions.begin() + audio_begin, base_lay.positions.end());
                    wg_layout.tags.insert(wg_layout.tags.end(), base_lay.tags.begin() + audio_begin, base_lay.tags.end());

                    ncnn::Mat wg_video(video.w, active_v_base + wa_rows);
                    ncnn::Mat wg_x0_patch(video.w, new_wa * hw_tok);
                    if (wg_video.empty() || wg_x0_patch.empty())
                    {
                        error = "cannot allocate DPB GOP I-anchor buffers";
                        return false;
                    }
                    if (active_v_base > 0)
                        std::memcpy(wg_video.row(0), active_win_video.row(0), size_t(active_v_base) * video.w * sizeof(float));
                    for (int a = 0; a < num_wa; a++)
                    {
                        std::memcpy(wg_video.row(active_v_base + a * hw_tok),
                            active_win_video.row(active_v_base + win_anchors[a] * hw_tok),
                            size_t(hw_tok) * video.w * sizeof(float));
                    }

                    const int new_wa_rows = new_wa * hw_tok;
                    const size_t new_wa_cnt = size_t(new_wa_rows) * video.w;
                    std::vector<float> wg_old_v_denoised;
                    for (int i = start_step; i < start_step + win_gop_steps; i++)
                    {
                        const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                        const float pin_t = apply_str_prefix_aug(wg_video.row(active_v_base), video_sigmas[i]);
                        ncnn::Mat wg_v_vel, a_vel_w;
                        if (!transformer.predict_packed(error, wg_layout, wg_video, win_audio_mat, beat_text, i,
                                video_time, audio_time, wg_v_vel, a_vel_w, ov_l * hw_tok,
                                has_drive_audio ? win_audio : a_ov_l, true, pin_t))
                            return false;
                        const int v_off = wg_v_vel.h - wa_rows;
                        const float* v_vel_new = wg_v_vel.row(v_off + ov_l * hw_tok);
                        float* v_dst_new = wg_video.row(active_v_base + ov_l * hw_tok);

                        if (i + 1 == start_step + win_gop_steps)
                        {
                            const float sigma = video_sigmas[i];
                            float* x0_p = wg_x0_patch.row(0);
                            for (size_t k = 0; k < new_wa_cnt; k++)
                                x0_p[k] = v_dst_new[k] + sigma * v_vel_new[k];
                        }

                        if (sampler == Sampler::Lcm)
                            lcm_step(v_dst_new, v_vel_new, new_wa_cnt, video_sigmas[i], video_sigmas[i + 1], win_lcm_noise);
                        else if (sampler == Sampler::ResMultistep)
                        {
                            const float v_prev = i > start_step ? video_sigmas[i - 1] : 0.f;
                            res_multistep_step(v_dst_new, v_vel_new, new_wa_cnt, video_sigmas[i], video_sigmas[i + 1], v_prev, wg_old_v_denoised);
                        }
                        else
                            euler_step(v_dst_new, v_vel_new, new_wa_cnt, video_sigmas[i], video_sigmas[i + 1]);
                        if (!update_win_audio(a_vel_w, i))
                            return false;
                    }

                    // Write denoised I-anchors back & synthesize missing B-frames via latent MV warping.
                    std::vector<ncnn::Mat> new_anchor_x0(new_wa);
                    for (int na = 0; na < new_wa; na++)
                    {
                        const int a = ov_l + na;
                        std::memcpy(active_win_video.row(active_v_base + win_anchors[a] * hw_tok),
                            wg_video.row(active_v_base + a * hw_tok), size_t(hw_tok) * video.w * sizeof(float));
                        new_anchor_x0[na] = unpatchify_video(wg_x0_patch, na * hw_tok, latent_w, latent_h, 1);
                        if (new_anchor_x0[na].empty())
                        {
                            error = "cannot unpatchify DPB GOP I-anchor";
                            return false;
                        }
                    }
                    const float sigma_join = video_sigmas[start_step + win_gop_steps];
                    const float keep_join = 1.f - sigma_join;
                    for (int na = 0; na + 1 < new_wa; na++)
                    {
                        const int f0 = win_anchors[ov_l + na];
                        const int f1 = win_anchors[ov_l + na + 1];
                        for (int bf = f0 + 1; bf < f1; bf++)
                        {
                            ncnn::Mat b_x0 = warp_latent_bframe(new_anchor_x0[na], new_anchor_x0[na + 1], 3, nullptr);
                            ncnn::Mat b_patch(video.w, hw_tok);
                            if (b_x0.empty() || b_patch.empty())
                            {
                                error = "cannot warp DPB GOP B-frame";
                                return false;
                            }
                            patchify_video(b_x0, b_patch, 0);
                            float* dst = active_win_video.row(active_v_base + bf * hw_tok);
                            const float* x0_p = b_patch.row(0);
                            const size_t n = size_t(hw_tok) * video.w;
                            for (size_t k = 0; k < n; k++)
                                dst[k] = keep_join * x0_p[k] + sigma_join * dst[k];
                        }
                    }
                    win_old_v_denoised.clear();
                    win_refine_start = start_step + win_gop_steps;
                }

                CtuPlan gop_ctu;
                const int gop_steps = seq_end - win_refine_start;
                const bool gop_can_ctu = codec_skip > 0.f && gop_steps >= 4;
                const int gop_refresh_step = (gop_steps >= 7) ? (win_refine_start + gop_steps / 2) : -1;
                for (int i = win_refine_start; i < seq_end; i++)
                {
                    const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                    const float pin_t = apply_str_prefix_aug(active_win_video.row(active_v_base), video_sigmas[i]);
                    const bool capture_dwd = (!is_warmup) && (i + 1 == total_steps) && want_dwd;
                    const bool is_refresh = (i == gop_refresh_step);
                    const bool use_ctu_step = gop_ctu.active && (i >= win_refine_start + 2) && (i + 1 < seq_end) && !is_refresh && !capture_dwd;
                    ncnn::Mat v_vel_w, a_vel_w, hidden_w;
                    if (use_ctu_step)
                    {
                        ncnn::Mat packed_v, packed_v_vel;
                        if (!gop_ctu.pack_video(active_win_video, packed_v)
                            || !transformer.predict_packed(error, gop_ctu.layout, packed_v, win_audio_mat, beat_text, i,
                                video_time, audio_time, packed_v_vel, a_vel_w, ov_l * hw_tok,
                                has_drive_audio ? win_audio : a_ov_l, true, pin_t)
                            || !gop_ctu.unpack_velocity(packed_v_vel, v_vel_w))
                            return false;
                    }
                    else
                    {
                        if (!transformer.predict(error, active_win_video, win_audio_mat, beat_text, i, video_time, audio_time,
                                v_vel_w, a_vel_w, capture_dwd ? &hidden_w : nullptr, ov_l * hw_tok,
                                has_drive_audio ? win_audio : a_ov_l, true, pin_t))
                            return false;
                        if (gop_can_ctu && (i == win_refine_start + 1 || is_refresh))
                            gop_ctu.build(transformer.layout(), active_win_video, v_vel_w, video_sigmas[i],
                                active_v_base, ov_l, win_lat, latent_w / 2, latent_h / 2, codec_skip);
                    }

                    // Update only non-pinned new frames; keep LTP anchor and pinned clean history [0..ov_l) untouched.
                    const int v_off = v_vel_w.h - win_lat * hw_tok;
                    const int new_v_rows = (win_lat - ov_l) * hw_tok;
                    if (is_dpb && sampler == Sampler::Lcm)
                    {
                        lcm_step(active_win_video.row(active_v_base + ov_l * hw_tok), v_vel_w.row(v_off + ov_l * hw_tok),
                            size_t(new_v_rows) * video.w, video_sigmas[i], video_sigmas[i + 1], win_lcm_noise);
                    }
                    else if (is_dpb && sampler == Sampler::ResMultistep)
                    {
                        const float v_prev = i > win_refine_start ? video_sigmas[i - 1] : 0.f;
                        res_multistep_step(active_win_video.row(active_v_base + ov_l * hw_tok), v_vel_w.row(v_off + ov_l * hw_tok),
                            size_t(new_v_rows) * video.w, video_sigmas[i], video_sigmas[i + 1], v_prev, win_old_v_denoised);
                    }
                    else
                    {
                        euler_step(active_win_video.row(active_v_base + ov_l * hw_tok), v_vel_w.row(v_off + ov_l * hw_tok),
                            size_t(new_v_rows) * video.w, video_sigmas[i], video_sigmas[i + 1]);
                    }
                    if (!update_win_audio(a_vel_w, i))
                        return false;
                    if (capture_dwd)
                    {
                        const int h_off = hidden_w.h - win_lat * hw_tok;
                        std::memcpy(clip.dwd_hidden.row((t0 + ov_l) * hw_tok), hidden_w.row(h_off + ov_l * hw_tok),
                            size_t(new_v_rows) * kDiTWidth * sizeof(float));
                        clip.dwd_time = video_time;
                        clip.dwd_lw = latent_w;
                        clip.dwd_lh = latent_h;
                        clip.dwd_lt = latent_frames;
                    }
                }

                // Commit newly denoised video/audio frames into the global buffer (never overwriting committed prev-win frames).
                std::memcpy(video.row(video_start + (t0 + commit_ov_l) * hw_tok),
                    active_win_video.row(active_v_base + commit_ov_l * hw_tok),
                    size_t(win_lat - commit_ov_l) * hw_tok * video.w * sizeof(float));
                if (is_dpb)
                {
                    if (w == 0 || beat_changed)
                        record_latent_moments(video_start + (t0 + commit_ov_l) * hw_tok, (win_lat - commit_ov_l) * hw_tok);
                    else
                        anchor_latent_moments(video_start + (t0 + commit_ov_l) * hw_tok, win_lat - commit_ov_l);
                    if (idr_cut && can_roll_ltp && ltp_rows > 0)
                    {
                        const int idr_anchor_f = std::max(0, t0 + std::max(commit_ov_l, win_lat - 2));
                        if (!refresh_dpb_scene_ltp(idr_anchor_f))
                            return false;
                    }
                }
                if (!has_drive_audio)
                {
                for (int ch = 0; ch < 2; ch++)
                {
                    const int dst_base = audio_start + ch * audio_frames + a0 + commit_a_ov_l;
                    std::memcpy(audio.row(dst_base), win_audio_mat.row(ch * win_audio + commit_a_ov_l),
                        size_t(win_audio - commit_a_ov_l) * audio.w * sizeof(float));
                    // 75ms (3 audio latents) linear seam crossfade to prevent clicks.
                    if (commit_a_ov_l >= 3 && win_audio - commit_a_ov_l >= 3)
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
                }
                std::fprintf(stderr, "DiT[MD %s win %d/%d%s, beat %d/%d] %.2f s\n",
                    clip.md_blend.c_str(), w + 1, num_win, use_dpb_ltp ? " (LTP+STR)" : "",
                    b_idx + 1, beat_count, elapsed_seconds(win_start_t));
                if (w == 0 && !init_dpb_ltp())
                    return false;
                if (is_dpb && !checkpoint_dir.empty())
                {
                    const int save_w = std::max(w, done_w_ckpt);
                    if (save_dpb_checkpoint(checkpoint_dir, save_w, num_win, width, height, workload.frames, seed, video, audio, ltp_patch))
                        std::fprintf(stderr, "[DPB] Checkpoint saved: win %d/%d%s\n", w + 1, num_win, is_reroll ? " (re-rolled)" : "");
                }
                const int committed_lat = (w + 1 == num_win) ? latent_frames : (t0 + win_lat);
                if (!run_stream_vae_step(committed_lat))
                    return false;
            }
            if (stream_vae_enabled)
            {
                if (live_webm_writer.is_open())
                {
                    live_webm_writer.finish();
                    std::fprintf(stderr, "[LiveWebM] Stream completed (%d clusters, %d frames, %.1f KB)\n",
                        live_webm_writer.clusters(), live_webm_writer.written_frames(),
                        double(live_webm_writer.committed_bytes()) / 1024.0);
                }
                stream_rgb_file.close();
                models.release_sidecar_vae();
                if (stream_vae_dec.complete())
                {
                    clip.streamed_rgb_path = stream_rgb_path;
                    clip.streamed_rgb_w = width;
                    clip.streamed_rgb_h = height;
                    clip.streamed_rgb_frames = stream_vae_dec.decoded_frames();
                    std::fprintf(stderr, "[StreamVAE] Completed all %d/%d chunks live during DiT (%d frames -> %s)\n",
                        stream_vae_dec.next_chunk(), stream_vae_dec.total_chunks(), clip.streamed_rgb_frames, stream_rgb_path.c_str());
                }
                else
                {
                    std::error_code ec;
                    std::filesystem::remove(std::filesystem::u8path(stream_rgb_path), ec);
                }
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
        Transformer transformer(models, component, layout, bank, sparse_attn, ref_lora, spark_topk);
        std::vector<float> old_video_denoised, old_audio_denoised;
        GaussianNoise lcm_noise(seed ^ 0x9e3779b97f4a7c15ull);
        int refine_start_step = start_step;

        // Orthonormal 2D-DCT Spectral Tracing: run early high-noise steps on a coarse pixel-center-aligned
        // grid, then orthonormal-DCT expand & variance-align onto the full-res canvas for detail refinement.
        if (use_spectral && start_step == 0 && spectral_plan->coarse_steps > 0)
        {
            const int c_lw = spectral_plan->coarse_lw;
            const int c_lh = spectral_plan->coarse_lh;
            const int c_steps = spectral_plan->coarse_steps;
            const int c_hw_tok = (c_lw / 2) * (c_lh / 2);
            const int c_gen_rows = latent_frames * c_hw_tok;
            const auto c_layout = make_spectral_layout(layout, latent_w, latent_h, c_lw, c_lh, latent_frames);

            ncnn::Mat c_video(video.w, video_start + c_gen_rows);
            if (c_video.empty())
            {
                error = "cannot allocate spectral coarse video buffer";
                return false;
            }
            if (video_start > 0)
                std::memcpy(c_video.row(0), video.row(0), size_t(video_start) * video.w * sizeof(float));
            patchify_video(spectral_coarse_init, c_video, video_start);
            spectral_coarse_init.release();

            std::fprintf(stderr, "[Spectral %s] Stage 1 coarse %dx%d -> %dx%d lat (%d -> %d video tok, steps 1..%d/%d, r=%.3f)\n",
                spectral_plan->mode.c_str(), c_lw, c_lh, latent_w, latent_h,
                video.h - video_start, c_gen_rows, c_steps, total_steps, spectral_plan->grow_ratio);

            const int generated_audio = audio.h - audio_start;
            const size_t a_count = size_t(audio.w) * generated_audio;
            const size_t c_v_count = size_t(c_gen_rows) * video.w;

            for (int i = 0; i < c_steps; i++)
            {
                const auto step_t = Clock::now();
                ncnn::Mat c_v_vel, a_vel;
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                if (!transformer.predict_packed(error, c_layout, c_video, audio, clip.text, i,
                        video_time, audio_time, c_v_vel, a_vel, 0,
                        has_drive_audio ? audio_frames : 0, has_drive_audio))
                    return false;

                const float* v_vel = c_v_vel.row(c_v_vel.h - c_gen_rows);
                const float* a_vel_p = a_vel.row(a_vel.h - generated_audio);
                const bool is_grow = (i + 1 == c_steps);

                if (sampler == Sampler::Lcm)
                {
                    if (is_grow)
                    {
                        // Extract clean coarse x0_hat, orthonormal 2D-DCT expand with scale r, then re-noise at sigma_next
                        ncnn::Mat c_x0_patch(video.w, c_gen_rows);
                        if (c_x0_patch.empty())
                        {
                            error = "cannot allocate spectral LCM x0 buffer";
                            return false;
                        }
                        const float sigma = video_sigmas[i];
                        const float* x_ptr = c_video.row(video_start);
                        float* x0_ptr = c_x0_patch.row(0);
                        for (size_t k = 0; k < c_v_count; k++)
                            x0_ptr[k] = x_ptr[k] + sigma * v_vel[k];

                        ncnn::Mat c_x0 = unpatchify_video(c_x0_patch, 0, c_lw, c_lh, latent_frames);
                        // Spatial bilinear resize avoids zero-padded 2D-DCT Gibbs ringing (double-edge halos) on clean x0_hat.
                        ncnn::Mat full_x0 = c_x0.empty() ? ncnn::Mat() : resize_video_latent(c_x0, latent_w, latent_h);
                        if (full_x0.empty())
                        {
                            error = "cannot expand spectral LCM x0 latent";
                            return false;
                        }
                        const float sigma_next = video_sigmas[i + 1];
                        if (sigma_next > 0.f)
                        {
                            const float keep = 1.f - sigma_next;
                            const size_t plane = size_t(full_x0.w) * full_x0.h * full_x0.d;
                            std::vector<float> step_eps(plane * full_x0.c);
                            lcm_noise.fill(step_eps.data(), step_eps.size());
                            for (int ch = 0; ch < full_x0.c; ch++)
                            {
                                float* dst = full_x0.channel(ch);
                                const float* ep = step_eps.data() + size_t(ch) * plane;
                                for (size_t k = 0; k < plane; k++)
                                    dst[k] = keep * dst[k] + sigma_next * ep[k];
                            }
                        }
                        patchify_video(full_x0, video, video_start);
                    }
                    else
                    {
                        lcm_step(c_video.row(video_start), v_vel, c_v_count, video_sigmas[i], video_sigmas[i + 1], lcm_noise);
                    }
                    if (!has_drive_audio)
                        lcm_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1], lcm_noise);
                }
                else
                {
                    const float target_sigma = is_grow ? spectral_plan->base_sigma_at_grow : video_sigmas[i + 1];
                    if (sampler == Sampler::ResMultistep)
                    {
                        const float v_prev = i > 0 ? video_sigmas[i - 1] : 0.f;
                        const float a_prev = i > 0 ? audio_sigmas[i - 1] : 0.f;
                        res_multistep_step(c_video.row(video_start), v_vel, c_v_count, video_sigmas[i], target_sigma,
                            v_prev, old_video_denoised);
                        if (!has_drive_audio)
                            res_multistep_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1],
                                a_prev, old_audio_denoised);
                    }
                    else
                    {
                        euler_step(c_video.row(video_start), v_vel, c_v_count, video_sigmas[i], target_sigma);
                        if (!has_drive_audio)
                            euler_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1]);
                    }
                    if (is_grow)
                    {
                        const double t_next = double(target_sigma);
                        const double r = double(spectral_plan->grow_ratio);
                        const float scale_k = static_cast<float>(r / (1.0 + (r - 1.0) * t_next));
                        ncnn::Mat c_x = unpatchify_video(c_video, video_start, c_lw, c_lh, latent_frames);
                        ncnn::Mat full_x;
                        if (c_x.empty() || !spectral_expand_and_align(c_x, spectral_eps_dct, full_x, target_sigma, scale_k))
                        {
                            error = "cannot expand spectral latent to full resolution";
                            return false;
                        }
                        patchify_video(full_x, video, video_start);
                        old_video_denoised.clear();
                    }
                }
                std::fprintf(stderr, "DiT[spectral %dx%d] %d/%d %.2f s\n", c_lw, c_lh, i + 1, total_steps, elapsed_seconds(step_t));
            }
            spectral_eps_dct.release();
            refine_start_step = c_steps;
        }

        // Stage 1 + 2 (GOP I/B Temporal Pyramid): denoise half-rate I-frame anchors at native 3D RoPE
        // timestamps, synthesize missing B-frames via 24-ch latent bidirectional MV warping, then hand off
        // to Stage 3 full-FPS residual refinement.
        const int gop_anchor_steps = (codec_gop > 0 && latent_frames >= 7 && (total_steps - start_step) >= 3)
            ? std::min(codec_gop, total_steps - start_step - 2)
            : 0;
        if (gop_anchor_steps > 0)
        {
            const int hw_tok = (latent_h / 2) * (latent_w / 2);
            std::vector<int> anchor_frames;
            for (int f = 0; f < latent_frames; f += 2)
                anchor_frames.push_back(f);
            if (anchor_frames.back() != latent_frames - 1)
                anchor_frames.push_back(latent_frames - 1);
            const int num_anchors = (int)anchor_frames.size();
            const int anchor_rows = num_anchors * hw_tok;

            TransformerLayout gop_layout;
            gop_layout.text_rows = layout.text_rows;
            gop_layout.condition_video_rows = layout.condition_video_rows;
            gop_layout.condition_audio_rows = layout.condition_audio_rows;
            gop_layout.video_rows = layout.condition_video_rows + anchor_rows;
            gop_layout.frame_tokens = 0;
            const int prefix_end = layout.text_rows + layout.condition_video_rows;
            const int audio_begin = layout.text_rows + layout.video_rows;
            gop_layout.positions.reserve(prefix_end + anchor_rows + (layout.positions.size() - audio_begin));
            gop_layout.tags.reserve(gop_layout.positions.capacity());
            gop_layout.positions.insert(gop_layout.positions.end(), layout.positions.begin(), layout.positions.begin() + prefix_end);
            gop_layout.tags.insert(gop_layout.tags.end(), layout.tags.begin(), layout.tags.begin() + prefix_end);
            for (int f : anchor_frames)
            {
                const int src_begin = prefix_end + f * hw_tok;
                gop_layout.positions.insert(gop_layout.positions.end(),
                    layout.positions.begin() + src_begin, layout.positions.begin() + src_begin + hw_tok);
                gop_layout.tags.insert(gop_layout.tags.end(), hw_tok, kVideoTag);
            }
            gop_layout.positions.insert(gop_layout.positions.end(), layout.positions.begin() + audio_begin, layout.positions.end());
            gop_layout.tags.insert(gop_layout.tags.end(), layout.tags.begin() + audio_begin, layout.tags.end());

            ncnn::Mat gop_video(video.w, video_start + anchor_rows);
            ncnn::Mat anchor_x0_patch(video.w, anchor_rows);
            if (gop_video.empty() || anchor_x0_patch.empty())
            {
                error = "cannot allocate GOP I-anchor buffers";
                return false;
            }
            if (video_start > 0)
                std::memcpy(gop_video.row(0), video.row(0), size_t(video_start) * video.w * sizeof(float));
            for (int a = 0; a < num_anchors; a++)
            {
                std::memcpy(gop_video.row(video_start + a * hw_tok), video.row(video_start + anchor_frames[a] * hw_tok),
                    size_t(hw_tok) * video.w * sizeof(float));
            }

            std::fprintf(stderr, "[GOP] Stage 1 I-anchor pass (%d/%d latent frames, %d -> %d video tokens, steps %d..%d/%d)\n",
                num_anchors, latent_frames, latent_frames * hw_tok, anchor_rows,
                start_step + 1, start_step + gop_anchor_steps, total_steps);

            const int generated_audio = audio.h - audio_start;
            const size_t a_count = size_t(audio.w) * generated_audio;
            const size_t gop_v_count = size_t(anchor_rows) * video.w;
            for (int i = start_step; i < start_step + gop_anchor_steps; i++)
            {
                const auto step_t = Clock::now();
                ncnn::Mat gop_v_vel, a_vel;
                const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
                if (!transformer.predict_packed(error, gop_layout, gop_video, audio, clip.text, i,
                        video_time, audio_time, gop_v_vel, a_vel, 0,
                        has_drive_audio ? audio_frames : 0, has_drive_audio))
                    return false;
                const float* v_vel = gop_v_vel.row(gop_v_vel.h - anchor_rows);
                const float* a_vel_p = a_vel.row(a_vel.h - generated_audio);

                // Capture clean x0_hat of all I-anchors right before the final Stage-1 step update.
                if (i + 1 == start_step + gop_anchor_steps)
                {
                    const float sigma = video_sigmas[i];
                    const float* x_ptr = gop_video.row(video_start);
                    float* x0_ptr = anchor_x0_patch.row(0);
                    for (size_t k = 0; k < gop_v_count; k++)
                        x0_ptr[k] = x_ptr[k] + sigma * v_vel[k];
                }

                if (sampler == Sampler::ResMultistep)
                {
                    const float v_prev = i > start_step ? video_sigmas[i - 1] : 0.f;
                    const float a_prev = i > start_step ? audio_sigmas[i - 1] : 0.f;
                    res_multistep_step(gop_video.row(video_start), v_vel, gop_v_count, video_sigmas[i], video_sigmas[i + 1],
                        v_prev, old_video_denoised);
                    if (!has_drive_audio)
                        res_multistep_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1],
                            a_prev, old_audio_denoised);
                }
                else if (sampler == Sampler::Lcm)
                {
                    lcm_step(gop_video.row(video_start), v_vel, gop_v_count, video_sigmas[i], video_sigmas[i + 1], lcm_noise);
                    if (!has_drive_audio)
                        lcm_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1], lcm_noise);
                }
                else
                {
                    euler_step(gop_video.row(video_start), v_vel, gop_v_count, video_sigmas[i], video_sigmas[i + 1]);
                    if (!has_drive_audio)
                        euler_step(audio.row(audio_start), a_vel_p, a_count, audio_sigmas[i], audio_sigmas[i + 1]);
                }
                std::fprintf(stderr, "DiT[GOP-I] %d/%d %.2f s\n", i + 1, total_steps, elapsed_seconds(step_t));
            }

            // Stage 2: commit I-anchor trajectories back to full video & synthesize B-frames via latent MV warping.
            const auto warp_t = Clock::now();
            std::vector<ncnn::Mat> anchor_x0(num_anchors);
            for (int a = 0; a < num_anchors; a++)
            {
                std::memcpy(video.row(video_start + anchor_frames[a] * hw_tok), gop_video.row(video_start + a * hw_tok),
                    size_t(hw_tok) * video.w * sizeof(float));
                anchor_x0[a] = unpatchify_video(anchor_x0_patch, a * hw_tok, latent_w, latent_h, 1);
                if (anchor_x0[a].empty())
                {
                    error = "cannot unpatchify GOP I-anchor latent";
                    return false;
                }
            }
            const float sigma_join = video_sigmas[start_step + gop_anchor_steps];
            const float keep_join = 1.f - sigma_join;
            int warped_b = 0;
            double mv_acc = 0.0;
            for (int a = 0; a + 1 < num_anchors; a++)
            {
                const int f0 = anchor_frames[a];
                const int f1 = anchor_frames[a + 1];
                for (int bf = f0 + 1; bf < f1; bf++)
                {
                    float mv_mag = 0.f;
                    ncnn::Mat b_x0 = warp_latent_bframe(anchor_x0[a], anchor_x0[a + 1], /*radius=*/3, &mv_mag);
                    if (b_x0.empty())
                    {
                        error = "cannot warp GOP B-frame latent";
                        return false;
                    }
                    // Re-noise warped B-frame x0 onto the uniform Rectified Flow trajectory at sigma_join,
                    // reusing the B-frame's original initial Gaussian noise already stored in video.
                    ncnn::Mat b_patch(video.w, hw_tok);
                    if (b_patch.empty())
                    {
                        error = "cannot allocate GOP B-frame patch";
                        return false;
                    }
                    patchify_video(b_x0, b_patch, 0);
                    float* dst = video.row(video_start + bf * hw_tok);
                    const float* x0_p = b_patch.row(0);
                    const size_t n = size_t(hw_tok) * video.w;
                    for (size_t k = 0; k < n; k++)
                        dst[k] = keep_join * x0_p[k] + sigma_join * dst[k];
                    mv_acc += mv_mag;
                    warped_b++;
                }
            }
            old_video_denoised.clear();
            refine_start_step = start_step + gop_anchor_steps;
            std::fprintf(stderr, "[GOP-MV] Warped %d B-frames from %d I-anchors in %.2f ms (avg MV=%.2f lat-px, sigma_join=%.3f)\n",
                warped_b, num_anchors, elapsed_seconds(warp_t) * 1000.0,
                warped_b > 0 ? mv_acc / double(warped_b) : 0.0, sigma_join);
        }

        CtuPlan single_ctu;
        const int run_steps = total_steps - refine_start_step;
        const bool can_ctu = codec_skip > 0.f && run_steps >= 4;
        const int refresh_step = (run_steps >= 7) ? (refine_start_step + run_steps / 2) : -1;
        for (int i = refine_start_step; i < total_steps; i++)
        {
            const auto step = Clock::now();
            ncnn::Mat video_velocity, audio_velocity;
            const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
            const bool capture_dwd = (i + 1 == total_steps) && models.lora() && models.lora()->has_dwd();
            const bool is_refresh = (i == refresh_step);
            const bool use_ctu_step = single_ctu.active && (i >= refine_start_step + 2) && (i + 1 < total_steps) && !is_refresh && !capture_dwd;
            if (use_ctu_step)
            {
                ncnn::Mat packed_v, packed_v_vel;
                if (!single_ctu.pack_video(video, packed_v)
                    || !transformer.predict_packed(error, single_ctu.layout, packed_v, audio, clip.text, i,
                        video_time, audio_time, packed_v_vel, audio_velocity, 0,
                        has_drive_audio ? audio_frames : 0, has_drive_audio)
                    || !single_ctu.unpack_velocity(packed_v_vel, video_velocity))
                    return false;
            }
            else
            {
                if (!transformer.predict(error, video, audio, clip.text, i, video_time, audio_time,
                        video_velocity, audio_velocity, capture_dwd ? &clip.dwd_hidden : nullptr, 0,
                        has_drive_audio ? audio_frames : 0, has_drive_audio))
                    return false;
                if (can_ctu && (i == refine_start_step + 1 || is_refresh))
                    single_ctu.build(transformer.layout(), video, video_velocity, video_sigmas[i],
                        video_start, 0, latent_frames, latent_w / 2, latent_h / 2, codec_skip);
            }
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
                const float v_prev = i > refine_start_step ? video_sigmas[i - 1] : 0.f;
                const float a_prev = i > start_step ? audio_sigmas[i - 1] : 0.f;
                res_multistep_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1], v_prev, old_video_denoised);
                if (!has_drive_audio)
                    res_multistep_step(audio.row(audio_start), a_vel, a_count, audio_sigmas[i], audio_sigmas[i + 1], a_prev, old_audio_denoised);
            }
            else if (sampler == Sampler::Lcm)
            {
                lcm_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1], lcm_noise);
                if (!has_drive_audio)
                    lcm_step(audio.row(audio_start), a_vel, a_count, audio_sigmas[i], audio_sigmas[i + 1], lcm_noise);
            }
            else
            {
                euler_step(video.row(video_start), v_vel, count, video_sigmas[i], video_sigmas[i + 1]);
                if (!has_drive_audio)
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
        SpectralPlan spectral_plan;
        std::array<Bank, 8> banks;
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
        if (!request.spectral.empty() && request.spectral != "off")
        {
            if (request.spectral != "on" && request.spectral != "speed")
            {
                error = "--spectral expects off, on, or speed";
                return false;
            }
            if (request.md_window > 0)
            {
                error = "--spectral is incompatible with --md-window";
                return false;
            }
            if (request.codec_gop > 0)
            {
                error = "--spectral is incompatible with --codec-gop";
                return false;
            }
            if (request.draft_scale > 0.f)
            {
                error = "--spectral is incompatible with --draft-scale";
                return false;
            }
            if (item.steps - 1 < 3)
            {
                error = "--spectral requires at least 3 denoising steps";
                return false;
            }
        }

        clips.resize(item.clip_offset + item.clip_count);
        for (size_t i = 0; i < item.clip_count; i++)
        {
            const int requested = item.joined ? request.segments[i].frames : request.frames;
            const bool allow_dpb_long = !item.joined && request.md_window > 0 && request.md_blend == "dpb";
            const int frames = bake_only ? 0 : aligned_frames(error, requested, allow_dpb_long);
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
            bool has_dpb_pin_aug = false;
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

                if (!clip_request.dpb_id_image.empty())
                {
                    ncnn::Mat id_img = load_rgb_image(error, clip_request.dpb_id_image, preprocess_limit);
                    if (id_img.empty())
                        return false;
                    clip.dpb_id_frame = cover_rgb_image(error, id_img, item.width, item.height);
                    if (clip.dpb_id_frame.empty())
                        return false;
                    workload.references.push_back({ clip.dpb_id_frame.w, clip.dpb_id_frame.h, 1, 0 });
                }

                if (!clip_request.drive_audio.empty())
                {
                    if (!load_audio_samples(error, clip_request.drive_audio,
                            frames * kAudioSampleRate / kVideoFps, /*require_audio=*/true, clip.drive_audio_samples))
                        return false;
                    workload.references.push_back({ 0, 0, 0, (int)clip.drive_audio_samples[0].size() });
                    has_audio = true;
                }

                clip.vlm_drop = clip_request.vlm_drop;
                clip.taeh3_path = clip_request.taeh3_path;
                if (reference && clip_request.codec_ref_prune > 0.f)
                {
                    for (size_t ci = 0; ci < conditions.size(); ci++)
                    {
                        auto& c = conditions[ci];
                        if (c.frames.empty())
                            continue;
                        const int c_lat = c.frames.size() == 1 ? 1 : video_latent_frames((int)c.frames.size());
                        CodecPruneMasks pm = compute_codec_ref_prune_masks(
                            c.frames, c_lat, clip_request.codec_ref_prune, clip_request.vlm_drop);
                        if (!pm.keep.empty())
                        {
                            const int tot = pm.tok_t * pm.tok_h * pm.tok_w;
                            std::fprintf(stderr, "[CodecOPSD] Ref #%zu (%dx%d, %d lat): DiT %d -> %d tokens (-%.1f%%)%s\n",
                                ci + 1, c.frames[0].w, c.frames[0].h, c_lat, tot, pm.kept_dit,
                                100.0 * (1.0 - double(pm.kept_dit) / std::max(1, tot)),
                                clip_request.vlm_drop ? " + VLM drop" : "");
                            c.keep_mask = std::move(pm.keep);
                            c.vlm_keep_mask = std::move(pm.vlm_keep);
                            c.keep_tok_t = pm.tok_t;
                            c.keep_tok_h = pm.tok_h;
                            c.keep_tok_w = pm.tok_w;
                        }
                    }
                }

                prompt = prepare_prompt(error, config.model, clip_request.prompt, conditions);
                if (!error.empty())
                    return false;
                workload.text_rows = (int)prompt.ids.size();
                const bool md_cond_ok = conditions.empty()
                    || (conditions.size() == 1 && !conditions[0].frames.empty() && conditions[0].samples[0].empty()
                        && !conditions[0].last_frame && (clip.md_blend == "pin" || clip.md_blend == "dpb" || clip.md_blend == "warmup"));
                if (clip.md_window_frames > 0 && frames > clip.md_window_frames && md_cond_ok)
                {
                    if (clip.md_blend != "average")
                    {
                        has_video = true;
                        has_audio = true;
                        has_dpb_pin_aug = (clip.md_blend == "dpb");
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
                            if (b0 == std::string::npos || b1 < b0)
                            {
                                error = "empty beat segment around '||' in multi-beat prompt";
                                return false;
                            }
                            std::string seg = part.substr(b0, b1 - b0 + 1);
                            BeatSpec spec;
                            const size_t colon = seg.find(':');
                            if (colon != std::string::npos && colon >= 2 && colon <= 12)
                            {
                                std::string head = seg.substr(0, colon);
                                const size_t h1 = head.find_last_not_of(" \t");
                                if (h1 != std::string::npos)
                                    head.resize(h1 + 1);
                                const char unit = head.empty() ? '\0' : head.back();
                                if (unit == 's' || unit == 'S' || unit == 'w' || unit == 'W')
                                {
                                    std::string num = head.substr(0, head.size() - 1);
                                    const size_t n1 = num.find_last_not_of(" \t");
                                    if (n1 != std::string::npos)
                                        num.resize(n1 + 1);
                                    bool valid_chars = !num.empty();
                                    int dots = 0;
                                    for (char ch : num)
                                    {
                                        if (ch == '.') dots++;
                                        else if (ch < '0' || ch > '9') valid_chars = false;
                                    }
                                    if (valid_chars && dots <= 1)
                                    {
                                        if (unit == 'w' || unit == 'W')
                                        {
                                            if (dots > 0)
                                            {
                                                error = "invalid beat window prefix '" + head + ":' (expected positive integer windows like 1w:)";
                                                return false;
                                            }
                                            char* endp = nullptr;
                                            const long wv = std::strtol(num.c_str(), &endp, 10);
                                            if (!endp || *endp != '\0' || wv <= 0 || wv > 500)
                                            {
                                                error = "beat window prefix '" + head + ":' out of range (expected 1..500)";
                                                return false;
                                            }
                                            spec.windows = (int)wv;
                                        }
                                        else
                                        {
                                            char* endp = nullptr;
                                            const float sv = std::strtof(num.c_str(), &endp);
                                            if (!endp || *endp != '\0' || !std::isfinite(sv) || sv <= 0.f || sv > 3600.f)
                                            {
                                                error = "beat duration prefix '" + head + ":' out of range (expected >0..3600s)";
                                                return false;
                                            }
                                            spec.seconds = sv;
                                        }
                                        std::string body = seg.substr(colon + 1);
                                        const size_t t0 = body.find_first_not_of(" \t\r\n");
                                        if (t0 == std::string::npos)
                                        {
                                            error = "empty prompt body after beat prefix '" + head + ":'";
                                            return false;
                                        }
                                        seg = body.substr(t0);
                                    }
                                }
                            }
                            auto bp = prepare_prompt(error, config.model, seg, conditions);
                            if (!error.empty())
                                return false;
                            workload.text_rows = std::max(workload.text_rows, (int)bp.ids.size());
                            clip.md_prompts.push_back(std::move(bp));
                            clip.md_beat_specs.push_back(spec);
                            if (sep == std::string::npos)
                                break;
                            pos = sep + 2;
                        }
                        if (!clip.md_prompts.empty())
                        {
                            // In multi-beat mode each beat is encoded individually; don't size Text Encoder
                            // workspace or encode the full concatenated 24-beat string (~4,500+ tokens).
                            prompt = clip.md_prompts[0];
                            workload.text_rows = 0;
                            for (const auto& bp : clip.md_prompts)
                                workload.text_rows = std::max(workload.text_rows, (int)bp.ids.size());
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
            if (i == 0 && !bake_only && !request.spectral.empty() && request.spectral != "off")
            {
                const bool is_lcm = (request.sampler == "lcm");
                item.spectral_plan = make_spectral_plan(request.spectral,
                    item.width / kSpatialScale, item.height / kSpatialScale,
                    item.steps - 1, is_lcm, item.video_sigmas);
            }
            clip.bank = int(has_video) + 2 * int(has_audio) + 4 * int(has_dpb_pin_aug);
            auto& bank = item.banks[clip.bank];
            if (bank.schedule.empty())
            {
                for (int step = 0; step + 1 < item.steps; step++)
                {
                    const float pin_t = has_dpb_pin_aug ? pinned_video_timestep(kDpbPrefixNoiseAug, item.video_sigmas[step]) : -1.f;
                    bank.schedule.push_back(
                        modulation_times(1.f - item.video_sigmas[step], 1.f - item.audio_sigmas[step], has_video, has_audio, pin_t));
                }

                const bool spectral_shifted = item.spectral_plan.active && (request.sampler != "lcm");
                const bool base_schedule = !has_dpb_pin_aug && !spectral_shifted && !item.pi_steps && video_shift == default_video_shift
                    && (!lora || (!lora->simple_schedule() && lora->modulation_key().empty()));
                const bool pi_schedule = !has_dpb_pin_aug && !spectral_shifted && (item.pi_steps == 2 || item.pi_steps == 4) && item.steps == item.pi_steps + 1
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
                && !clip.conditions[0].last_frame && (clip.md_blend == "pin" || clip.md_blend == "dpb" || clip.md_blend == "warmup"));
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
            RefRowLoRA ref_lora_obj;
            const RefRowLoRA* ref_lora_ptr = nullptr;
            if (!request.ref_lora.empty())
            {
                if (!ref_lora_obj.load(error, request.ref_lora, request.ref_lora_scale))
                    return false;
#if NCNN_VULKAN
                if (device && !ref_lora_obj.upload_vk(error, device))
                    return false;
#endif
                ref_lora_ptr = &ref_lora_obj;
            }
            if (!sample_clip(error, models, component, item.banks[clip.bank].data, item.video_sigmas, item.audio_sigmas,
                    request.seed, item.joined, request.draft_scale, request.draft_steps, request.latent_upscaler,
                    request.sparse_attn, request.codec_skip, request.codec_gop, request.dpb_refresh_beat,
                    request.dpb_idr_beat, request.checkpoint_dir, request.preview_dir, sampler, clip, ref_lora_ptr,
                    request.stream_vae && request.latent_upscaler.empty() && item.clip_count == 1,
                    request.output + ".stream.rgb",
                    request.live_webm,
                    request.reroll_wins,
                    item.spectral_plan.active ? &item.spectral_plan : nullptr,
                    request.spark_topk))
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
        RelayVSRPrefetcher vsr_prefetch;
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
            if (!clip.streamed_rgb_path.empty())
            {
                clip.video.release();
                if (!use_vsr)
                {
                    std::ifstream rf(std::filesystem::u8path(clip.streamed_rgb_path), std::ios::binary);
                    ncnn::Mat f(clip.streamed_rgb_w, clip.streamed_rgb_h, (size_t)3, 3);
                    const size_t bytes = size_t(f.w) * f.h * 3;
                    for (int k = 0; k < clip.streamed_rgb_frames; k++)
                    {
                        rf.read(static_cast<char*>(f.data), std::streamsize(bytes));
                        if (!rf || !write_frame(error, f))
                            return false;
                    }
                    rf.close();
                    std::error_code ec;
                    std::filesystem::remove(std::filesystem::u8path(clip.streamed_rgb_path), ec);
                }
            }
            else if (!clip.dwd_hidden.empty() && lora && lora->has_dwd())
            {
                clip.video.release();
                if (!decode_dwd_video(error, models, *lora, clip.dwd_hidden, clip.dwd_time, clip.dwd_lw, clip.dwd_lh,
                        clip.dwd_lt, write_frame))
                    return false;
                clip.dwd_hidden.release();
            }
            else
            {
                auto on_vae_loaded = [&]() {
                    if (use_vsr)
                        vsr_prefetch.start(request.vsr_wan_path);
                };
                if (!decode_video(error, models, clip.video, write_frame, on_vae_loaded))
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
            // Chunked RelayVSR 2x: for long videos (>481 frames / >20s), process in 361-frame (15s, 25-keyframe)
            // chunks sharing 1 boundary keyframe so Wan Transformer VRAM stays strictly O(1) even for 2-3 min videos.
            constexpr size_t kVsrChunkFrames = 361;
            const std::string& streamed_vsr_path = (item.clip_count == 1) ? clips[item.clip_offset].streamed_rgb_path : std::string();
            if (!streamed_vsr_path.empty())
            {
                const auto& sc = clips[item.clip_offset];
                std::ifstream rf(std::filesystem::u8path(streamed_vsr_path), std::ios::binary);
                const size_t total_lq = size_t(sc.streamed_rgb_frames);
                const size_t fbytes = size_t(sc.streamed_rgb_w) * sc.streamed_rgb_h * 3;
                size_t chunk_idx = 0;
                for (size_t pos = 0; pos < total_lq; )
                {
                    const size_t end = std::min(total_lq, pos + kVsrChunkFrames);
                    std::vector<ncnn::Mat> sub_frames;
                    sub_frames.reserve(end - pos);
                    rf.seekg(std::streamoff(pos * fbytes), std::ios::beg);
                    for (size_t k = pos; k < end; k++)
                    {
                        ncnn::Mat f(sc.streamed_rgb_w, sc.streamed_rgb_h, (size_t)3, 3);
                        rf.read(static_cast<char*>(f.data), std::streamsize(fbytes));
                        if (!rf)
                        {
                            error = "failed reading streamed LQ RGB frame for RelayVSR";
                            return false;
                        }
                        sub_frames.push_back(std::move(f));
                    }
                    bool drop_first = (pos > 0);
                    const auto write_hr = [&](std::string& frame_error, const ncnn::Mat& hr_frame)
                    {
                        if (drop_first)
                        {
                            drop_first = false;
                            return true;
                        }
                        return video_ok(muxer.write_video(hr_frame), frame_error);
                    };
                    std::fprintf(stderr, "[RelayVSR Stream] Chunk %zu: frames [%zu..%zu) / %zu\n",
                        ++chunk_idx, pos, end, total_lq);
                    if (!run_relay_vsr_2x(error, models.device(), vsr_cfg, sub_frames, write_hr))
                        return false;
                    if (end >= total_lq)
                        break;
                    pos = end - 1;
                }
                rf.close();
                std::error_code ec;
                std::filesystem::remove(std::filesystem::u8path(streamed_vsr_path), ec);
            }
            else if (lq_frames.size() <= 481)
            {
                const auto write_hr = [&](std::string& frame_error, const ncnn::Mat& hr_frame)
                {
                    return video_ok(muxer.write_video(hr_frame), frame_error);
                };
                if (!run_relay_vsr_2x(error, models.device(), vsr_cfg, lq_frames, write_hr))
                    return false;
            }
            else
            {
                const size_t total_lq = lq_frames.size();
                size_t chunk_idx = 0;
                for (size_t pos = 0; pos < total_lq; )
                {
                    const size_t end = std::min(total_lq, pos + kVsrChunkFrames);
                    std::vector<ncnn::Mat> sub_frames(lq_frames.begin() + pos, lq_frames.begin() + end);
                    bool drop_first = (pos > 0);
                    const auto write_hr = [&](std::string& frame_error, const ncnn::Mat& hr_frame)
                    {
                        if (drop_first)
                        {
                            drop_first = false;
                            return true;
                        }
                        return video_ok(muxer.write_video(hr_frame), frame_error);
                    };
                    std::fprintf(stderr, "[RelayVSR] Chunk %zu: frames [%zu..%zu) / %zu\n",
                        ++chunk_idx, pos, end, total_lq);
                    if (!run_relay_vsr_2x(error, models.device(), vsr_cfg, sub_frames, write_hr))
                        return false;
                    // Release already-upscaled frames immediately to keep host RAM flat.
                    const size_t free_end = (end < total_lq) ? (end - 1) : end;
                    for (size_t k = pos; k < free_end; k++)
                        lq_frames[k].release();
                    if (end >= total_lq)
                        break;
                    pos = end - 1;
                }
            }
            lq_frames.clear();
        }
        if (!video_ok(muxer.finish(), error))
            return false;
    }
    std::fprintf(stderr, "VAE and media output %.2f s, total %.2f s\n", elapsed_seconds(decode_start), elapsed_seconds(start));
    return true;
}
}
