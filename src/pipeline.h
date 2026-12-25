// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "h3_config.h"
#include "lora.h"
#include "runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace h3
{
enum class Workflow
{
    TextToVideo,
    KeyframesToVideo,
    ReferenceToVideo
};

enum class ReferenceKind
{
    Image,
    Video,
    Audio
};

struct Reference
{
    ReferenceKind kind;
    std::string path;
};

struct KeyframeSegment
{
    std::string first_image, last_image;
    std::string prompt;
    int frames;
};

struct GenerateRequest
{
    Workflow workflow = Workflow::TextToVideo;
    std::string prompt;
    std::string first_image;
    std::string last_image;
    std::vector<Reference> references;
    std::vector<KeyframeSegment> segments;
    std::string output = "output.webm";
    std::vector<LoraInput> loras;
    int width = 0;
    int height = 0;
    int frames = kDefaultFrames;
    int steps = 50;
    bool steps_explicit = false;
    int reference_short_edge = 2048;
    int reference_video_short_edge = 768;
    float draft_scale = 0.f;
    int draft_steps = 0;
    std::string latent_upscaler;
    int upscale_width = 0;
    int upscale_height = 0;
    float upscale_scale = 0.f;
    int sparse_attn = 0;
    float spark_topk = 0.f;        // Spark dynamic content-adaptive Top-K sparse attention ratio in (0,1), 0=off (e.g. 0.2)
    std::string spectral = "off";  // 2D-DCT spectral tracing: off (default), on (balanced), speed
    float codec_skip = 0.f;        // CTU dynamic token skip quantile in [0, 0.9] (0=off)
    int codec_gop = 0;             // GOP I/B temporal pyramid: Stage-1 half-FPS I-anchor steps (0=off)
    float codec_ref_prune = 0.f;   // CodecOPSD-style reference token prune ratio in [0, 0.9] (0=off)
    bool vlm_drop = false;         // prune redundant reference vision tokens before Qwen3-VL text encoder
    std::string ref_lora;          // optional CodecOPSD ref-row LoRA .safetensors (applied only to reference rows)
    float ref_lora_scale = 1.f;    // strength multiplier for --ref-lora
    std::string taeh3_path;        // optional TAEH3 tiny encoder .safetensors for 4-8x faster reference encoding
    int md_window = 0;
    int md_overlap = 22;
    std::string md_blend = "pin"; // pin (default, autoregressive clean-history), dpb, warmup, or average
    bool dpb_refresh_beat = false; // refresh DPB Scene-LTP anchor on beat ("||") transitions (Dual-Slot LTP)
    bool dpb_idr_beat = false;     // H.265/AV1 IDR clean scene cut on beat ("||") transitions (flush STR ov_l=0)
    std::string dpb_id_image;      // optional prop-free portrait/character anchor locked into DPB Slot-0 (ID-LTP)
    std::string drive_audio;       // optional WAV/WebM audio track pinned at t=1.0 to drive exact lip-sync & gestures
    std::string checkpoint_dir;    // optional directory for DPB GOP-level latent checkpoint / resume
    std::vector<int> reroll_wins;  // optional 1-based DPB window indices to re-roll in-place from checkpoint
    std::string preview_dir;      // optional directory for 0-VAE live denoising preview PNGs
    bool stream_vae = false;       // decode Video VAE progressively per DPB GOP alongside resident DiT
    std::string live_webm;         // optional zero-FFmpeg live WebM Cluster stream path (implies --stream-vae)
    std::string sampler = "res_multistep"; // res_multistep (default), euler, lcm
    std::vector<float> manual_sigmas; // optional ManualSigmas (overrides scheduler & steps)
    std::string vsr_wan_path;      // optional RelayVSR 2x Wan int8_convrot .safetensors
    std::string vsr_vae_path;      // optional RelayVSR 2x Flash VAE .safetensors
    float vsr_detail = 1.0f;       // RelayVSR 2x detail strength [0..1]
    uint64_t seed = 42;
    bool persistent_cache = false;
};

struct BatchJob
{
    RuntimeConfig config;
    GenerateRequest request;
};

bool generate(std::string& error, const RuntimeConfig& config, const GenerateRequest& request);
bool generate_batch(std::string& error, const std::vector<BatchJob>& jobs);
}
