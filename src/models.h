// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>
#include "memory_budget.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ncnn
{
class Net;
class VulkanDevice;
}

namespace h3
{
class ReferenceKVCache;
struct AttentionKernels;
struct AttentionRuntimeConfig;
class Lora;

class H3ModelSet
{
public:
    H3ModelSet(std::string& error, const std::string& directory, int gpu, int rough_mode = 0, uint64_t kv_cache_limit = 0);
    ~H3ModelSet();

    const std::string& directory() const
    {
        return directory_;
    }
    const ncnn::VulkanDevice* device() const;
    ReferenceKVCache* reference_cache() const { return cache_.get(); }
    const AttentionKernels* attention() const { return attention_.get(); }
    AttentionRuntimeConfig* attention_runtime() const;
    ncnn::Net* prepare(std::string& error, Component component);
    ncnn::Net* prepare_sidecar_vae(std::string& error);
    void release_sidecar_vae();
    void release();
    void set_lora(const Lora* lora) { lora_ = lora; }
    const Lora* lora() const { return lora_; }
    void set_memory_plan(MemoryPlan plan);
    void set_strict_vram(bool strict) { strict_vram_ = strict; }
    bool strict_vram() const { return strict_vram_; }

private:
    std::unique_ptr<ncnn::Net> load(std::string& error, Component component, const StageMemory& plan,
        const std::string& disk_directory);

    std::string directory_;
    int gpu_;
    const Lora* lora_ = nullptr;
    MemoryPlan memory_plan_ {};
    Component loaded_ = Component::Count;
    bool released_ = false;
    bool strict_vram_ = false;
    std::unique_ptr<ReferenceKVCache> cache_;
    std::unique_ptr<AttentionKernels> attention_;
    struct MappedWeights;
    std::unique_ptr<MappedWeights> mapped_weights_;
    std::unique_ptr<ncnn::Net> net_;
    std::unique_ptr<ncnn::Net> sidecar_vae_net_;
};

struct ModelInput
{
    const char* name;
    ncnn::Mat value;
    bool fp32 = false;
};

struct ReusableWorkspace;
std::unique_ptr<ReusableWorkspace> create_reusable_workspace(const ncnn::VulkanDevice* device);
void destroy_reusable_workspace(ReusableWorkspace* workspace);
using ReusableWorkspacePtr = std::unique_ptr<ReusableWorkspace, decltype(&destroy_reusable_workspace)>;
ReusableWorkspacePtr make_reusable_workspace(const ncnn::VulkanDevice* device);

bool run_model(std::string& error, const ncnn::Net& net, const std::vector<ModelInput>& inputs,
    const std::vector<const char*>& names, std::vector<ncnn::Mat>& outputs, bool active_only = false,
    ReusableWorkspace* shared_workspace = nullptr);
ncnn::Mat unpack_float32(std::string& error, const ncnn::Mat& value);
}
