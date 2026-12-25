// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <string>

namespace ncnn
{
class Pipeline;
class VulkanDevice;
}

namespace h3
{
struct VkDeviceCaps
{
    bool supports_sg32 = false;
    bool supports_fp16_coopmat = false;
    bool supports_int8_coopmat_16x16x32 = false;
    bool supports_headgroup_qkv = false;
};

// Unified Vulkan compute/CoopMat capability query (single source of truth across QuantGemm and HeadGroupAttention).
VkDeviceCaps query_vk_device_caps(const ncnn::VulkanDevice* vkdev);

// Thread-safe per-device Vulkan pipeline cache.
// Callers should include a module prefix in `key` (e.g. "qgemm:...", "hg:...", "qffn:...", "adaln:...", "vaef:...").
ncnn::Pipeline* vk_pipeline_cache_find(const ncnn::VulkanDevice* vkdev, const std::string& key);
ncnn::Pipeline* vk_pipeline_cache_store(const ncnn::VulkanDevice* vkdev, const std::string& key,
    std::unique_ptr<ncnn::Pipeline> pipe);

// Destroy cached pipelines belonging to `vkdev` (or all devices if `vkdev == nullptr`).
void vk_clear_device_pipelines(const ncnn::VulkanDevice* vkdev);
} // namespace h3
