// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "h3_config.h"
#include "shape_memory.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ncnn
{
class VulkanDevice;
}

namespace h3
{
class Lora;
struct AttentionKernels;
struct MemorySnapshot;
struct StageMemoryInput;
enum class Component
{
    Vision,
    Text,
    VideoEncoder,
    TemporalVideoEncoder,
    VideoDecoder,
    AudioEncoder,
    AudioDecoder,
    TransformerCore,
    ReferenceTransformerCore,
    Modulations,
    ReferenceModulations,
    Count
};

struct StageMemory
{
    uint64_t ram = 0;
    uint64_t vram = 0;
    uint64_t load_vram = 0;
    uint64_t vram_weights = 0;
    uint64_t vram_workspace = 0;
    uint64_t host_weights = 0;
    uint64_t vram_weight_limit = 0;
    uint64_t host_weight_limit = 0;
    uint64_t host_visible = 0;
    uint64_t disk_weights = 0;
    uint64_t load_ram = 0;
    uint64_t forward_ram = 0;
    uint64_t forward_host_visible = 0;
    uint64_t shared_ram = 0;
    uint64_t forward_shared_ram = 0;
    uint64_t uploaded_bytes = 0;
    uint64_t ffn_tiles = 0;
    int ffn_rows = 1024;
    int ffn_keep_weights = 3;
    bool paged = false;
};

struct MemoryPlan
{
    struct Stage
    {
        StageMemory minimum;
        StageMemory resident;
        StageMemory selected;
        std::shared_ptr<StageMemoryInput> input;
        uint64_t full_ffn_tiles = 0;
    };

    std::array<Stage, static_cast<size_t>(Component::Count)> stages;
    uint64_t preprocessing_ram = 0;
    uint64_t ram_budget = 0;
    uint64_t vram_budget = 0;
    uint64_t kv_bytes = 0;
    bool native_attention = false;
    bool scaled_fp16 = true;
    int attention_unpack_heads = 0;
    int attention_scaled_heads = 0;
    bool feasible = true;
    bool disk_shortfall = false;
    std::string failure;
};

struct MemoryReference
{
    int width = 0;
    int height = 0;
    int frames = 0;
    int samples = 0;
};

struct MemoryWorkload
{
    int width = 0;
    int height = 0;
    int frames = 0;
    int audio_frames = 0;
    int text_rows = 0;
    int vision_patches = 0;
    int max_vision_patches = 0;
    uint64_t resized_vision_bytes = 0;
    uint64_t preprocessing_peak = 0;
    uint64_t base_ram = 0;
    int steps = 0;
    const Lora* lora = nullptr;
    int rough_mode = 0;
    int kv_cache_mib = 0;
    int modulation_rows = 0;
    std::vector<int> modulation_step_rows;
    bool prepare_modulations = false;
    bool pi_modulations = false;
    bool ref2va = false;
    bool lossless = false;
    std::vector<MemoryReference> references;
};

const char* model_path(Component component);
bool model_bf16(Component component);
bool model_subgroup_ops(Component component, const ncnn::VulkanDevice* device);
const char* component_name(Component component);
struct FlashAttentionTile
{
    int m = 0, n = 0, k = 0, subgroup = 0;
    int subgroup_m = 2, workgroup_m = 2, key_tiles = 0;
    uint32_t output_limit = 0;
};
FlashAttentionTile flash_attention_tile(const ncnn::VulkanDevice* device, bool bf16);
AllocationLayout query_allocation_layout(const ncnn::VulkanDevice* device, bool bf16, bool scaled_fp16 = true);
MemoryPlan plan_memory(std::string& error, const std::string& model, const ncnn::VulkanDevice* device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    const AttentionKernels* attention = nullptr);
bool stage_memory_fits(const MemoryPlan& plan, Component component, const MemorySnapshot& available);
StageMemory replan_stage(std::string& error, const MemoryPlan& plan, Component component,
    const ncnn::VulkanDevice* device, const MemorySnapshot& available);
bool check_stage_workspace(std::string& error, const MemoryPlan& plan, Component component,
    const StageMemory& stage, const MemorySnapshot& available);
void print_memory_plan(const MemoryPlan& plan, bool estimate);
}
