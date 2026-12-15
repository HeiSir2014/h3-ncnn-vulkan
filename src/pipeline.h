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
    int md_window = 0;
    int md_overlap = 22;
    std::string md_blend = "pin"; // pin (default, autoregressive clean-history), warmup, or average
    std::string preview_dir;      // optional directory for 0-VAE live denoising preview PNGs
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
