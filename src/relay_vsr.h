// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ncnn
{
class VulkanDevice;
}

namespace h3
{
struct RelayVSRConfig
{
    std::string wan_path; // relayvsr_x2_lightx2v_int8_convrot.safetensors
    std::string vae_path; // relayvsr_flash_vae_x2_fp32.safetensors
    float detail = 1.0f;  // [0..1] detail strength added to bicubic 2x
    uint64_t seed = 42;
};

using WriteUpscaledFrame = std::function<bool(std::string& error, const ncnn::Mat& rgb_u8_frame)>;

// Async NVMe prefetcher for RelayVSR Wan weights (overlaps 4.9 GB disk warmup with Video VAE GPU decode).
class RelayVSRPrefetcher
{
public:
    RelayVSRPrefetcher();
    ~RelayVSRPrefetcher();
    RelayVSRPrefetcher(const RelayVSRPrefetcher&) = delete;
    RelayVSRPrefetcher& operator=(const RelayVSRPrefetcher&) = delete;

    void start(const std::string& path);
    void stop();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Native zero-Python Vulkan RelayVSR 2x upscaler:
// Takes low-res RGB uint8 frames [frames][H, W, 3] (ncnn::Mat(W, H, 3, 3))
// and streams 2x upscaled RGB uint8 frames [2*H, 2*W, 3] to write_frame.
bool run_relay_vsr_2x(std::string& error, const ncnn::VulkanDevice* vkdev,
    const RelayVSRConfig& cfg, const std::vector<ncnn::Mat>& lq_frames,
    const WriteUpscaledFrame& write_frame);
} // namespace h3
