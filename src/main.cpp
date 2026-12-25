// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "filesystem_utils.h"
#include "q4sq_exporter.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#endif

namespace
{
void print_usage()
{
    std::fprintf(stderr,
        "Usage: h3-ncnn-vulkan [options]\n\n"
        "  -h                 show this help\n"
        "  -p TEXT            prompt (one for the video or one per FL2VA segment)\n"
        "  -o PATH            lossy .webm or lossless .mkv (default: output.webm)\n"
        "  -i PATH            FL2VA keyframe or Ref2VA image reference (repeat in order)\n"
        "  -s WIDTH,HEIGHT    output dimensions, multiples of 32\n"
        "  -f N               frames at 24 fps, rounded up (repeat per FL2VA segment)\n"
        "  -l N               scheduler points, including zero (default: 50 or adapter preset)\n"
        "  -r N               sampling seed (default: 42)\n"
        "  -m DIR             ncnn model directory (default: models/h3)\n"
        "  -g N               Vulkan device index (default: automatic)\n"
        "  -t TYPE            t2va, fl2va, ref2va (default: t2va)\n"
        "\n"
        "  --last-image PATH                 optional final FL2VA keyframe\n"
        "  --reference-video PATH            WebM/MKV video reference, including its audio stream\n"
        "  --reference-audio PATH            WAV or WebM/MKV audio reference for fl2va or ref2va\n"
        "  --reference-short-edge N          ref2va image short edge (default: 2048)\n"
        "  --reference-video-short-edge N    ref2va video short edge (default: 768)\n"
        "  --lora PATH                       H3 LoRA .safetensors file (repeat to combine)\n"
        "  --lora-scale VALUE                adapter strengths in --lora order (default: 1)\n"
        "  --bake-modulations TYPE           build a bank only: none, video, audio, both\n"
        "  --export-q4sq DIR                 offline bake LoRA + Q4_1 -> native Q4_SQ (0=5) model dir\n"
        "  --rough-mode 0|1|2|3              exact, alternate text, alternate full, freeze full (default: 0)\n"
        "  --draft-scale VALUE               coarse-to-fine draft scale in (0,1), 0=off (default: 0)\n"
        "  --draft-steps N                   draft denoising steps before full-res refine (default: steps/2)\n"
        "  --latent-upscaler DIR             ncnn 3D latent upscaler directory (upscaler_in/upscaler_out)\n"
        "  --upscale-size W,H                target pixel dimensions after 3D latent upscaling (multiples of 32)\n"
        "  --upscale-scale VALUE             upscale multiplier for 3D latent upscaler (e.g. 1.5, 2.0)\n"
        "  --sparse-attn N                   Radial block-sparse attention temporal window in latent frames (0=off)\n"
        "  --spark VALUE                     Spark dynamic content-adaptive Top-K sparse attention ratio in (0,1) (0=off, e.g. 0.2)\n"
        "  --spectral off|on|speed           Orthonormal 2D-DCT spectral tracing coarse-to-fine denoising (default: off)\n"
        "  --codec-skip VALUE                CTU dynamic static-token pooling ratio in (0,0.9], 0=off (default: 0)\n"
        "  --codec-gop N                     GOP I/B temporal pyramid: Stage-1 half-FPS I-anchor steps (0=off)\n"
        "  --codec-ref-prune VALUE           CodecOPSD reference token prune ratio in [0,0.9] for ref2va (0=off, e.g. 0.65)\n"
        "  --vlm-drop                        also drop redundant reference vision tokens before Qwen3-VL encoder\n"
        "  --ref-lora PATH                   optional CodecOPSD ref-row LoRA .safetensors (applied to reference rows only)\n"
        "  --ref-lora-scale VALUE            strength for --ref-lora (default: 1.0)\n"
        "  --taeh3 PATH                      optional TAEH3 tiny encoder .safetensors for fast reference encoding\n"
        "  --md-window N                     Flat-VRAM MultiDiffusion sliding window in video frames (0=off, e.g. 73)\n"
        "  --md-overlap N                    MultiDiffusion overlap in video frames (default: 22)\n"
        "  --md-blend MODE                   Window blend: pin (default, clean-history), dpb (LTP+STR), warmup, average\n"
        "  --dpb-refresh-beat                enable Dual-Slot DPB: lock Slot-0 ID-LTP + A3 beat/post-action Slot-1 Scene-LTP\n"
        "  --dpb-idr-beat                    H.265/AV1 IDR clean scene cut on beat (\"||\") transitions (flushes STR overlap)\n"
        "  --dpb-id-image PATH               optional prop-free portrait/character image locked into DPB Slot-0 ID-LTP\n"
        "  --drive-audio PATH                optional WAV/WebM audio track pinned at t=1.0 for exact lip-sync & gestures\n"
        "  --checkpoint-dir DIR              save/resume DPB GOP latent checkpoints in DIR for 1-3 min long takes\n"
        "  --reroll-wins LIST                comma-separated 1-based DPB window indices to re-roll in-place from checkpoint\n"
        "  --sampler NAME                    Sampling algorithm: res_multistep (default), euler, lcm\n"
        "  --sigmas LIST                     Manual comma-separated sigma schedule (e.g. 1.0,...,0.0)\n"
        "  --vsr-2x PATH                     RelayVSR 2x Wan int8_convrot .safetensors for 2x pixel upscale\n"
        "  --vsr-vae PATH                    RelayVSR 2x Flash VAE .safetensors (required with --vsr-2x)\n"
        "  --vsr-detail VALUE                RelayVSR 2x detail strength in [0,1] (default: 1.0)\n"
        "  --preview-dir DIR                 save 0-VAE live denoising preview PNGs after each DiT step\n"
        "  --stream-vae                      co-reside Video VAE alongside DiT to decode & preview progressively per GOP\n"
        "  --live-webm PATH                  stream decoded per-GOP WebM VP9 clusters live to PATH (zero FFmpeg, implies --stream-vae)\n"
        "  --serve                           persistent worker mode reading RUN <argc> jobs from stdin\n"
        "  --kv-cache-mib N                  Vulkan K/V cache ceiling (default: 6144)\n"
        "  --ram-budget MiB                  process RAM budget (0=auto, default)\n"
        "  --vram-budget MiB                 Vulkan memory budget (0=auto, default)\n"
        "  --strict-vram                     abort if any stage requires PCIe weight paging (100% VRAM resident only)\n"
        "  --estimate-memory                 calculate the memory plan without running inference\n");
}

template <class T> T number(std::string& error, std::string_view value, std::string_view name)
{
    T result = 0;
    const auto status = std::from_chars(value.data(), value.data() + value.size(), result);
    if (status.ec != std::errc() || status.ptr != value.data() + value.size())
        error = "invalid value for " + std::string(name);
    return result;
}

bool parse(std::string& error, int argc, char** argv, h3::RuntimeConfig& config, h3::GenerateRequest& request)
{
    const auto fail = [&](std::string message) {
        error = std::move(message);
        return false;
    };
    std::string workflow = "t2va";
    std::vector<std::string> images, prompts;
    std::vector<int> frame_counts;
    std::vector<float> lora_scales;
    for (int i = 1; i < argc; i++)
    {
        const std::string_view option = argv[i];
        if (option == "--estimate-memory")
        {
            config.estimate_memory = true;
            continue;
        }
        if (option == "--strict-vram")
        {
            config.strict_vram = true;
            continue;
        }
        if (option == "--dpb-refresh-beat")
        {
            request.dpb_refresh_beat = true;
            continue;
        }
        if (option == "--dpb-idr-beat")
        {
            request.dpb_idr_beat = true;
            continue;
        }
        if (option == "--vlm-drop")
        {
            request.vlm_drop = true;
            continue;
        }
        if (option == "--stream-vae")
        {
            request.stream_vae = true;
            continue;
        }
        if (i + 1 == argc)
            return fail("missing value for " + std::string(option));
        const std::string_view value = argv[++i];
        if (option == "--workflow" || option == "-t")
            workflow = value;
        else if (option == "--image" || option == "-i")
        {
            if (value.empty())
                return fail("-i expects a path");
            images.emplace_back(value);
            request.references.push_back({ h3::ReferenceKind::Image, std::string(value) });
        }
        else if (option == "--reference" || option == "--reference-video" || option == "--reference-audio")
        {
            const auto kind = option == "--reference-video" ? h3::ReferenceKind::Video
                : option == "--reference-audio"             ? h3::ReferenceKind::Audio
                                                            : h3::ReferenceKind::Image;
            request.references.push_back({ kind, std::string(value) });
        }
        else if (option == "--last-image")
        {
            if (!request.last_image.empty() || value.empty())
                return fail("--last-image expects one path");
            request.last_image = value;
        }
        else if (option == "--reference-short-edge")
            request.reference_short_edge = number<int>(error, value, option);
        else if (option == "--reference-video-short-edge")
            request.reference_video_short_edge = number<int>(error, value, option);
        else if (option == "--prompt" || option == "-p")
            prompts.emplace_back(value);
        else if (option == "--width" || option == "-w")
            request.width = number<int>(error, value, option);
        else if (option == "--height")
            request.height = number<int>(error, value, option);
        else if (option == "--ram-budget" || option == "--vram-budget")
        {
            const uint64_t mib = number<uint64_t>(error, value, option);
            if (mib > std::numeric_limits<uint64_t>::max() / (1024 * 1024))
                return fail("budget is out of range");
            (option == "--ram-budget" ? config.ram_budget : config.vram_budget) = mib * 1024 * 1024;
        }
        else if (option == "--frames" || option == "-f")
            frame_counts.push_back(number<int>(error, value, option));
        else if (option == "--steps" || option == "-l" || option == "-s")
        {
            const auto comma = option == "-s" ? value.find(',') : std::string_view::npos;
            if (comma != std::string_view::npos)
            {
                request.width = number<int>(error, value.substr(0, comma), option);
                request.height = number<int>(error, value.substr(comma + 1), option);
                if (error.empty() && (request.width <= 0 || request.height <= 0))
                    return fail("-s WIDTH,HEIGHT requires positive dimensions");
            }
            else
            {
                request.steps = number<int>(error, value, option);
                request.steps_explicit = true;
            }
        }
        else if (option == "--lora")
        {
            if (value.empty())
                return fail("--lora expects an adapter path");
            request.loras.push_back({std::string(value)});
        }
        else if (option == "--lora-scale")
        {
            float scale = 0.f;
            if (!h3::parse_float(std::string(value), scale))
                return fail("invalid --lora-scale value");
            lora_scales.push_back(scale);
        }
        else if (option == "--bake-modulations")
        {
            if (value == "none")
                config.bake_modulations = 0;
            else if (value == "video")
                config.bake_modulations = 1;
            else if (value == "audio")
                config.bake_modulations = 2;
            else if (value == "both")
                config.bake_modulations = 3;
            else
                return fail("invalid --bake-modulations type");
        }
        else if (option == "--rough-mode")
            config.rough_mode = number<int>(error, value, option);
        else if (option == "--draft-scale")
        {
            if (!h3::parse_float(std::string(value), request.draft_scale))
                return fail("invalid --draft-scale value");
        }
        else if (option == "--draft-steps")
            request.draft_steps = number<int>(error, value, option);
        else if (option == "--latent-upscaler")
            request.latent_upscaler = std::string(value);
        else if (option == "--upscale-size")
        {
            const auto comma = value.find(',');
            if (comma == std::string_view::npos)
                return fail("--upscale-size expects WIDTH,HEIGHT");
            request.upscale_width = number<int>(error, value.substr(0, comma), option);
            request.upscale_height = number<int>(error, value.substr(comma + 1), option);
        }
        else if (option == "--upscale-scale")
        {
            if (!h3::parse_float(std::string(value), request.upscale_scale))
                return fail("invalid --upscale-scale value");
        }
        else if (option == "--sparse-attn")
            request.sparse_attn = number<int>(error, value, option);
        else if (option == "--spark")
        {
            if (!h3::parse_float(std::string(value), request.spark_topk) || request.spark_topk < 0.f || request.spark_topk >= 1.f)
                return fail("--spark expects a ratio in [0, 1) (e.g. 0.2)");
        }
        else if (option == "--spectral")
        {
            if (value != "off" && value != "on" && value != "speed")
                return fail("--spectral expects off, on, or speed");
            request.spectral = std::string(value);
        }
        else if (option == "--codec-skip")
        {
            if (!h3::parse_float(std::string(value), request.codec_skip) || request.codec_skip < 0.f || request.codec_skip > 0.9f)
                return fail("invalid --codec-skip (expected 0..0.9)");
        }
        else if (option == "--codec-gop")
            request.codec_gop = number<int>(error, value, option);
        else if (option == "--codec-ref-prune")
        {
            if (!h3::parse_float(std::string(value), request.codec_ref_prune) || request.codec_ref_prune < 0.f || request.codec_ref_prune > 0.9f)
                return fail("invalid --codec-ref-prune (expected 0..0.9)");
        }
        else if (option == "--ref-lora")
        {
            if (value.empty())
                return fail("--ref-lora expects a safetensors path");
            request.ref_lora = std::string(value);
        }
        else if (option == "--ref-lora-scale")
        {
            if (!h3::parse_float(std::string(value), request.ref_lora_scale))
                return fail("invalid --ref-lora-scale value");
        }
        else if (option == "--taeh3")
        {
            if (value.empty())
                return fail("--taeh3 expects a safetensors path");
            request.taeh3_path = std::string(value);
        }
        else if (option == "--md-window")
            request.md_window = number<int>(error, value, option);
        else if (option == "--md-overlap")
            request.md_overlap = number<int>(error, value, option);
        else if (option == "--md-blend")
        {
            if (value != "pin" && value != "dpb" && value != "warmup" && value != "average")
                return fail("--md-blend expects pin, dpb, warmup, or average");
            request.md_blend = std::string(value);
        }
        else if (option == "--checkpoint-dir")
            request.checkpoint_dir = std::string(value);
        else if (option == "--reroll-wins")
        {
            request.reroll_wins.clear();
            std::string s(value);
            size_t pos = 0;
            while (pos < s.size())
            {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                if (!tok.empty())
                {
                    int w = number<int>(error, tok, option);
                    if (!error.empty() || w <= 0)
                        return fail("invalid --reroll-wins index (expected 1-based positive integers)");
                    request.reroll_wins.push_back(w);
                }
                if (comma == std::string::npos)
                    break;
                pos = comma + 1;
            }
        }
        else if (option == "--dpb-id-image")
        {
            if (value.empty())
                return fail("--dpb-id-image expects an image path");
            request.dpb_id_image = std::string(value);
        }
        else if (option == "--drive-audio")
        {
            if (value.empty())
                return fail("--drive-audio expects a WAV or WebM/MKV audio path");
            request.drive_audio = std::string(value);
        }
        else if (option == "--sampler")
        {
            if (value != "euler" && value != "res_multistep" && value != "lcm")
                return fail("--sampler expects euler, res_multistep, or lcm");
            request.sampler = std::string(value);
        }
        else if (option == "--sigmas")
        {
            request.manual_sigmas.clear();
            size_t pos = 0;
            while (pos < value.size())
            {
                const size_t comma = value.find(',', pos);
                std::string_view token = (comma == std::string_view::npos)
                    ? value.substr(pos)
                    : value.substr(pos, comma - pos);
                while (!token.empty() && (token.front() == ' ' || token.front() == '\t'))
                    token.remove_prefix(1);
                while (!token.empty() && (token.back() == ' ' || token.back() == '\t'))
                    token.remove_suffix(1);
                float s = 0.f;
                if (token.empty() || !h3::parse_float(std::string(token), s) || s < 0.f || s > 1.f)
                    return fail("invalid --sigmas value");
                request.manual_sigmas.push_back(s);
                if (comma == std::string_view::npos)
                    break;
                pos = comma + 1;
            }
            if (request.manual_sigmas.size() < 2)
                return fail("--sigmas requires at least 2 values");
            request.steps = static_cast<int>(request.manual_sigmas.size());
            request.steps_explicit = true;
        }
        else if (option == "--vsr-2x")
            request.vsr_wan_path = std::string(value);
        else if (option == "--vsr-vae")
            request.vsr_vae_path = std::string(value);
        else if (option == "--vsr-detail")
        {
            if (!h3::parse_float(std::string(value), request.vsr_detail) || request.vsr_detail < 0.f || request.vsr_detail > 1.f)
                return fail("invalid --vsr-detail value (expected 0..1)");
        }
        else if (option == "--preview-dir")
            request.preview_dir = std::string(value);
        else if (option == "--live-webm")
        {
            request.live_webm = std::string(value);
            request.stream_vae = true;
        }
        else if (option == "--kv-cache-mib")
            config.kv_cache_mib = number<int>(error, value, option);
        else if (option == "--seed" || option == "-r")
            request.seed = number<uint64_t>(error, value, option);
        else if (option == "--gpu" || option == "-g")
            config.gpu = number<int>(error, value, option);
        else if (option == "--model" || option == "-m")
            config.model = value;
        else if (option == "--output" || option == "-o")
            request.output = value;
        else
            return fail("unknown option " + std::string(option));
        if (!error.empty())
            return false;
    }

    if (workflow == "fl2va")
    {
        request.workflow = h3::Workflow::KeyframesToVideo;
        auto& references = request.references;
        const auto audios = std::count_if(references.begin(), references.end(), [](const auto& ref) {
            return ref.kind == h3::ReferenceKind::Audio;
        });
        if (audios > 1 || references.size() != images.size() + audios)
            return fail("fl2va accepts keyframes and one --reference-audio");
        if (images.empty() && request.last_image.empty() && audios == 0 && config.bake_modulations < 0)
            return fail("fl2va requires -i, --last-image or --reference-audio");
        if (!images.empty())
        {
            request.first_image = images.front();
            if (!request.last_image.empty())
                images.push_back(request.last_image);
            if (images.size() >= 2)
                request.last_image = images.back();
            if (images.size() > 2)
            {
                const auto count = images.size() - 1;
                if (frame_counts.size() != count)
                    return fail("fl2va requires one -f per pair of adjacent keyframes");
                if (prompts.size() != 1 && prompts.size() != count)
                    return fail("fl2va requires one shared -p or one -p per segment");
                for (size_t i = 0; i < count; i++)
                    request.segments.push_back({images[i], images[i + 1], prompts.size() == 1 ? prompts.front() : prompts[i],
                        frame_counts[i]});
            }
        }
        references.erase(std::remove_if(references.begin(), references.end(), [](const auto& ref) {
            return ref.kind == h3::ReferenceKind::Image;
        }), references.end());
    }
    else if (workflow == "ref2va")
    {
        request.workflow = h3::Workflow::ReferenceToVideo;
        if (!request.last_image.empty() || (request.references.empty() && config.bake_modulations < 0))
            return fail("ref2va requires at least one image, video or audio reference");
        int images = 0, videos = 0, audios = 0;
        for (const auto& reference : request.references)
        {
            images += reference.kind == h3::ReferenceKind::Image;
            videos += reference.kind == h3::ReferenceKind::Video;
            audios += reference.kind == h3::ReferenceKind::Audio;
        }
        if (images > 9 || videos > 3 || audios > 3)
            return fail("ref2va accepts up to 9 images, 3 videos and 3 audio files");
    }
    else if (workflow != "t2va")
        return fail("unknown workflow " + workflow);
    else if (!images.empty() || !request.references.empty() || !request.last_image.empty())
        return fail("use -t fl2va or -t ref2va to pass an image");

    if (lora_scales.size() > request.loras.size())
        return fail("too many --lora-scale values");
    for (size_t i = 0; i < lora_scales.size(); i++)
        request.loras[i].strength = lora_scales[i];

    if (request.segments.empty() && (prompts.size() > 1 || frame_counts.size() > 1))
        return fail("repeat -p and -f only for FL2VA with intermediate keyframes");
    if ((config.bake_modulations < 0 && prompts.empty()) || config.model.empty() || request.output.empty())
        return fail("prompt, model directory and output path must be nonempty");
    for (const auto& prompt : prompts)
        if (prompt.find_first_not_of(" \t\r\n") == std::string::npos)
            return fail("prompt must be nonempty");
    if (!prompts.empty())
        request.prompt = std::move(prompts.front());
    if (!frame_counts.empty())
        request.frames = frame_counts.front();
    if ((request.width == 0) != (request.height == 0) || request.width < 0 || request.height < 0 || request.width > 4096
        || request.height > 4096 || request.width % 32 || request.height % 32)
        return fail("width and height must both be positive multiples of 32 up to 4096, or omitted");
    for (const auto& reference : request.references)
        if (reference.path.empty())
            return fail("reference path must be nonempty");
    if (request.vsr_wan_path.empty() != request.vsr_vae_path.empty())
        return fail("--vsr-2x and --vsr-vae must both be specified");
    if (!request.vsr_wan_path.empty())
    {
        std::string fs_err;
        if (!h3::fsutil::exists(fs_err, std::filesystem::u8path(request.vsr_wan_path)))
            return fail("--vsr-2x file not found: " + request.vsr_wan_path);
        if (!h3::fsutil::exists(fs_err, std::filesystem::u8path(request.vsr_vae_path)))
            return fail("--vsr-vae file not found: " + request.vsr_vae_path);
    }
    if (request.frames < 1 || request.steps < 2 || request.steps > 1000
        || request.reference_short_edge < 32 || request.reference_short_edge > 4096
        || request.reference_video_short_edge < 32 || request.reference_video_short_edge > 768 || config.gpu < -1)
        return fail("invalid frame count, step count, reference short edge or GPU index");
    if (config.rough_mode < 0 || config.rough_mode > 3 || config.kv_cache_mib <= 0)
        return fail("invalid rough mode or K/V cache ceiling");
    if (request.draft_scale < 0.f || request.draft_scale >= 1.f || request.draft_steps < 0)
        return fail("invalid --draft-scale (expected 0 or (0, 1)) or --draft-steps");
    if ((request.upscale_width == 0) != (request.upscale_height == 0) || request.upscale_width < 0
        || request.upscale_height < 0 || request.upscale_width > 4096 || request.upscale_height > 4096
        || request.upscale_width % 32 || request.upscale_height % 32 || request.upscale_scale < 0.f
        || request.upscale_scale > 4.f)
        return fail("invalid --upscale-size (multiples of 32 up to 4096) or --upscale-scale");
    if (request.sparse_attn < 0)
        return fail("invalid --sparse-attn (expected >= 0)");
    if (config.bake_modulations >= 0 && (config.rough_mode || !images.empty()
            || !request.references.empty() || !request.last_image.empty()))
        return fail("modulation baking takes a workflow and condition type without media inputs");
    return true;
}
}

int main(int argc, char** argv)
{
#ifdef _WIN32
    std::vector<std::string> utf8_storage;
    std::vector<char*> utf8_argv;
    int wargc = 0;
    if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc))
    {
        utf8_storage.reserve(wargc);
        utf8_argv.reserve(wargc);
        for (int i = 0; i < wargc; i++)
        {
            const int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(len > 0 ? len - 1 : 0, '\0');
            if (len > 1)
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), len, nullptr, nullptr);
            utf8_storage.push_back(std::move(s));
        }
        LocalFree(wargv);
        for (auto& s : utf8_storage)
            utf8_argv.push_back(s.data());
        argc = wargc;
        argv = utf8_argv.data();
    }
#endif
    if (argc == 1 || (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")))
    {
        print_usage();
        return argc == 1 ? 1 : 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--serve")
    {
        std::fprintf(stdout, "H3_SERVE_READY\n");
        std::fflush(stdout);
        std::vector<h3::BatchJob> batch_jobs;
        const auto read_serve_job = [&](int n, h3::BatchJob& out, std::string& error, bool& eof) -> bool
        {
            if (n < 1 || n > 256)
            {
                error = "invalid arg count";
                return false;
            }
            std::vector<std::string> args;
            args.reserve((size_t)n + 1);
            args.emplace_back(argv[0]);
            for (int i = 0; i < n; i++)
            {
                std::string tok;
                if (!std::getline(std::cin, tok))
                {
                    eof = true;
                    return false;
                }
                while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\n'))
                    tok.pop_back();
                std::string unescaped;
                unescaped.reserve(tok.size());
                for (size_t j = 0; j < tok.size(); j++)
                {
                    if (tok[j] == '\\' && j + 1 < tok.size())
                    {
                        const char next = tok[++j];
                        if (next == 'n') unescaped.push_back('\n');
                        else if (next == 'r') unescaped.push_back('\r');
                        else unescaped.push_back(next);
                    }
                    else
                        unescaped.push_back(tok[j]);
                }
                args.push_back(std::move(unescaped));
            }
            std::vector<char*> cargv;
            cargv.reserve(args.size() + 1);
            for (auto& s : args)
                cargv.push_back(s.data());
            cargv.push_back(nullptr);
            if (!parse(error, (int)args.size(), cargv.data(), out.config, out.request))
                return false;
            out.request.persistent_cache = true;
            return true;
        };
        const auto reply_serve = [](bool ok, std::string error)
        {
            if (ok)
                std::fprintf(stdout, "H3_SERVE_OK\n");
            else
            {
                for (char& ch : error)
                    if (ch == '\r' || ch == '\n') ch = ' ';
                std::fprintf(stdout, "H3_SERVE_ERR %s\n", error.c_str());
            }
            std::fflush(stdout);
        };

        std::string line;
        while (std::getline(std::cin, line))
        {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                line.pop_back();
            if (line.empty())
                continue;
            if (line == "QUIT")
                break;
            if (line == "BATCH_BEGIN")
            {
                batch_jobs.clear();
                reply_serve(true, {});
            }
            else if (line.rfind("BATCH_ADD ", 0) == 0)
            {
                const int n = std::atoi(line.c_str() + 10);
                h3::BatchJob job;
                std::string error;
                bool eof = false;
                const bool ok = read_serve_job(n, job, error, eof);
                if (eof)
                    break;
                if (ok)
                    batch_jobs.push_back(std::move(job));
                reply_serve(ok, std::move(error));
            }
            else if (line == "BATCH_RUN")
            {
                std::string error;
                const bool ok = h3::generate_batch(error, batch_jobs);
                batch_jobs.clear();
                reply_serve(ok, std::move(error));
            }
            else if (line.rfind("RUN ", 0) == 0)
            {
                const int n = std::atoi(line.c_str() + 4);
                h3::BatchJob job;
                std::string error;
                bool eof = false;
                bool ok = read_serve_job(n, job, error, eof);
                if (eof)
                    break;
                if (ok)
                    ok = h3::generate(error, job.config, job.request);
                reply_serve(ok, std::move(error));
            }
        }
        return 0;
    }

    // Offline Q4_SQ (0=5) + LoRA baker mode: zero-Python standalone model export
    {
        std::string export_dir, model_dir = "models/h3";
        std::vector<h3::LoraInput> loras;
        std::vector<float> scales;
        for (int i = 1; i + 1 < argc; i++)
        {
            const std::string_view opt = argv[i];
            if (opt == "--export-q4sq") export_dir = argv[++i];
            else if (opt == "-m" || opt == "--model") model_dir = argv[++i];
            else if (opt == "--lora") loras.push_back({ argv[++i], 1.f });
            else if (opt == "--lora-scale") scales.push_back(std::strtof(argv[++i], nullptr));
        }
        if (!export_dir.empty())
        {
            for (size_t i = 0; i < loras.size() && i < scales.size(); i++)
                loras[i].strength = scales[i];
            std::string error;
            if (!h3::export_q4sq_model(error, model_dir, export_dir, loras))
            {
                std::fprintf(stderr, "export-q4sq failed: %s\n", error.c_str());
                return 1;
            }
            return 0;
        }
    }

    h3::RuntimeConfig config;
    h3::GenerateRequest request;
    std::string error;
    if (!parse(error, argc, argv, config, request) || !h3::generate(error, config, request))
    {
        std::fprintf(stderr, "%s\n", error.empty() ? "generation failed" : error.c_str());
        return 1;
    }
    if (config.bake_modulations < 0 && !config.estimate_memory)
        std::printf("%s\n", request.output.c_str());
    return 0;
}
