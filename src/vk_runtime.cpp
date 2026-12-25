// SPDX-License-Identifier: Apache-2.0
#include "vk_runtime.h"

#include <platform.h>
#if NCNN_VULKAN
#include <gpu.h>
#include <pipeline.h>
#endif

#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace h3
{
namespace
{
bool env_flag_disabled(const char* name)
{
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

#if NCNN_VULKAN
struct DeviceCache
{
    std::unordered_map<std::string, std::unique_ptr<ncnn::Pipeline>> pipelines;
};

std::mutex& cache_mutex()
{
    static std::mutex mu;
    return mu;
}

std::unordered_map<const ncnn::VulkanDevice*, DeviceCache>& device_caches()
{
    static std::unordered_map<const ncnn::VulkanDevice*, DeviceCache> map;
    return map;
}
#endif
} // namespace

VkDeviceCaps query_vk_device_caps(const ncnn::VulkanDevice* vkdev)
{
    VkDeviceCaps caps;
#if NCNN_VULKAN
    if (!vkdev)
        return caps;

    // 64x128x32 coopmat tile uses (64*40 + 128*40)*2 + 1024*4 = 19,456 bytes shared memory.
    constexpr uint32_t kRequiredCoopMatSmem = 19456;

    const auto& info = vkdev->info;
    caps.supports_sg32 = (info.subgroup_size() == 32)
        || (info.support_VK_EXT_subgroup_size_control()
            && info.min_subgroup_size() <= 32 && info.max_subgroup_size() >= 32);

    const bool allow_cm = !env_flag_disabled("H3_QUANT_GEMM_NO_COOPMAT");
    caps.supports_fp16_coopmat = allow_cm
        && info.support_VK_KHR_cooperative_matrix()
        && info.support_cooperative_matrix()
        && info.support_cooperative_matrix_16_16_16()
        && info.support_fp16_arithmetic()
        && (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
        && info.max_shared_memory_size() >= kRequiredCoopMatSmem
        && info.subgroup_size() == 32;

    if (allow_cm
        && info.support_VK_KHR_cooperative_matrix()
        && info.support_int8_cooperative_matrix()
        && info.support_int8_storage()
        && info.support_int8_arithmetic()
        && (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
        && info.max_shared_memory_size() >= kRequiredCoopMatSmem
        && caps.supports_sg32)
    {
        int cm_M = 0, cm_N = 0, cm_K = 0, cm_sg = 0;
        info.get_optimal_cooperative_matrix_mnk(
            64, 128, 32,
            VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR,
            VK_SCOPE_SUBGROUP_KHR, cm_M, cm_N, cm_K, cm_sg);
        caps.supports_int8_coopmat_16x16x32 = (cm_M == 16 && cm_N == 16 && cm_K == 32);
    }

    caps.supports_headgroup_qkv = caps.supports_int8_coopmat_16x16x32
        && !env_flag_disabled("H3_NO_HEADGROUP_QKV");
#else
    (void)vkdev;
#endif
    return caps;
}

ncnn::Pipeline* vk_pipeline_cache_find(const ncnn::VulkanDevice* vkdev, const std::string& key)
{
#if NCNN_VULKAN
    std::lock_guard<std::mutex> lock(cache_mutex());
    auto dit = device_caches().find(vkdev);
    if (dit == device_caches().end())
        return nullptr;
    auto pit = dit->second.pipelines.find(key);
    return (pit != dit->second.pipelines.end()) ? pit->second.get() : nullptr;
#else
    (void)vkdev;
    (void)key;
    return nullptr;
#endif
}

ncnn::Pipeline* vk_pipeline_cache_store(const ncnn::VulkanDevice* vkdev, const std::string& key,
    std::unique_ptr<ncnn::Pipeline> pipe)
{
#if NCNN_VULKAN
    std::lock_guard<std::mutex> lock(cache_mutex());
    auto& map = device_caches()[vkdev].pipelines;
    auto [it, inserted] = map.emplace(key, std::move(pipe));
    return it->second.get();
#else
    (void)vkdev;
    (void)key;
    (void)pipe;
    return nullptr;
#endif
}

void vk_clear_device_pipelines(const ncnn::VulkanDevice* vkdev)
{
#if NCNN_VULKAN
    std::lock_guard<std::mutex> lock(cache_mutex());
    if (!vkdev)
        device_caches().clear();
    else
        device_caches().erase(vkdev);
#else
    (void)vkdev;
#endif
}
} // namespace h3
