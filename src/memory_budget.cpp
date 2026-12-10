// SPDX-License-Identifier: Apache-2.0
#include "memory_budget.h"
#include "attention_tiles.h"
#include "headgroup_attention.h"
#include "runtime.h"
#include "h3_config.h"
#include "lora.h"
#include "transformer_graph.h"
#include "scheduler.h"

#include <algorithm>
#include <cstdio>
#include <gpu.h>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>

namespace h3
{
namespace
{
using Shape = std::vector<uint64_t>;

uint64_t mib(uint64_t bytes)
{
    return (bytes + kMiB - 1) / kMiB;
}

uint64_t tile_count(uint64_t extent)
{
    return 1 + (std::max<uint64_t>(extent, kVaeTile) - kVaeTile + kVaeTileStride - 1) / kVaeTileStride;
}

uint64_t audio_rows(int samples)
{
    return 2 * ((static_cast<uint64_t>(samples) + kAudioHop - 1) / kAudioHop);
}

GraphMemoryRequest call(std::initializer_list<std::pair<const char*, Shape>> inputs,
    std::initializer_list<const char*> outputs = { "out0" })
{
    GraphMemoryRequest request;
    for (const auto& it : inputs)
        request.inputs.emplace(it.first, MemoryShape { it.second });
    request.outputs.assign(outputs.begin(), outputs.end());
    return request;
}

struct StageResources
{
    std::vector<GraphMemoryUsage> graphs;
    uint64_t load_base = 0;
    uint64_t load_extra = 0;
};

StageMemory placement(const WeightMemoryUsage& usage, const StageResources& resources, bool paged, bool unified)
{
    StageMemory result;
    result.vram_weights = usage.device_resident;
    result.host_weights = usage.host_resident;
    result.load_ram = resources.load_base + resources.load_extra + usage.loading_host_peak;
    result.load_vram = result.vram_weights + (unified ? usage.loading_staging_peak : 0);
    result.shared_ram = result.load_ram + result.vram_weights;
    for (size_t i = 0; i < resources.graphs.size(); i++)
    {
        const auto& graph = resources.graphs[i];
        const auto streaming = paged ? usage.forwards[i] : StreamingMemoryUsage {};
        const uint64_t host = graph.staging + usage.host_resident + streaming.host_staging;
        const uint64_t ram = graph.retained_host + graph.host_transfer_scratch + graph.staging
            + usage.host_resident + streaming.host_peak;
        const uint64_t device = graph.retained_device + std::max(graph.device_pool, streaming.device_peak);
        result.forward_ram = std::max(result.forward_ram, ram);
        result.forward_shared_ram = std::max(result.forward_shared_ram, ram + device);
        result.forward_host_visible = std::max(result.forward_host_visible, host);
        result.vram_workspace = std::max(result.vram_workspace, device + (unified ? host : 0));
        result.shared_ram = std::max(result.shared_ram, ram + result.vram_weights + device);
    }
    result.ram = std::max(result.load_ram, result.forward_ram);
    result.vram = std::max(result.load_vram, result.vram_weights + result.vram_workspace);
    result.host_visible = std::max(usage.loading_host_visible_peak, result.forward_host_visible);
    result.paged = paged;
    result.disk_weights = usage.disk_payload;
    return result;
}

constexpr size_t kComponents = static_cast<size_t>(Component::Count);
using StageRam = std::array<uint64_t, kComponents>;

struct StageRequest
{
    std::vector<GraphMemoryRequest> graphs;
    uint64_t retained;
    uint64_t extra_host;
    uint64_t extra_device;
    bool rough;
};

StageResources stage_resources(std::string& error, Component component, const Lora* lora,
    const std::vector<StageRequest>& requests, const MemoryGraph& graph, const AllocationLayout& layout,
    const WeightPlacements& placements)
{
    StageResources resources;
    resources.load_extra = lora ? lora->loading_workspace(component) : 0;
    for (const auto& job : requests)
    {
        resources.load_base = std::max(resources.load_base, job.retained);
        for (const auto& request : job.graphs)
        {
            auto usage = plan_graph_memory(error, graph, request, layout, &placements);
            if (!error.empty())
            {
                error = std::string(component_name(component)) + ": " + error;
                return {};
            }
            uint64_t inputs = 0;
            for (const auto& input : request.inputs)
                inputs += input.second.storage_bytes(error);
            usage.retained_host = job.retained + job.extra_host + inputs;
            usage.retained_device = job.extra_device;
            resources.graphs.push_back(std::move(usage));
        }
    }
    return resources;
}

int reference_latent_frames(int frames)
{
    if (frames <= 1)
        return frames;
    const int aligned = std::max(1, (frames - kVaeTailFrames) / kVaeClipFrames) * kVaeClipFrames + kVaeTailFrames;
    const int chunks = (std::min(frames, aligned) + kVaeClipFrames - 1) / kVaeClipFrames;
    return (chunks - 1) * kVaeClipLatents + kVaeTailLatents;
}

std::pair<StageRam, StageRam> retained_clip_memory(const MemoryWorkload& w)
{
    uint64_t rgb = 0, input_audio = 0, image_latents = 0, audio_latents = 0;
    for (const auto& ref : w.references)
    {
        rgb += uint64_t(ref.width) * ref.height * ref.frames * 3;
        input_audio += uint64_t(ref.samples) * 2 * sizeof(float);
        image_latents += uint64_t(ref.width / 16) * (ref.height / 16) * reference_latent_frames(ref.frames)
            * kVideoLatentChannels * sizeof(float);
        audio_latents += audio_rows(ref.samples) * kAudioLatentChannels * sizeof(float);
    }
    const uint64_t vision = uint64_t(w.vision_patches / 4) * 5120 * 4 * sizeof(float);
    const uint64_t text = uint64_t(w.text_rows) * 5120 * sizeof(float);
    const uint64_t video = uint64_t(w.width / 16) * (w.height / 16) * video_latent_frames(w.frames)
        * kVideoLatentChannels * sizeof(float);
    const uint64_t audio = uint64_t(w.audio_frames) * 2 * kAudioLatentChannels * sizeof(float) + audio_latents;
    const uint64_t pcm = uint64_t(w.audio_frames) * kAudioHop * 2 * sizeof(float);
    const uint64_t raw = rgb + input_audio;
    const uint64_t conditioned = text + image_latents + audio_latents;

    StageRam completed {}, upcoming {};
    const auto set = [&](Component component, uint64_t before, uint64_t after)
    {
        completed[static_cast<size_t>(component)] = before;
        upcoming[static_cast<size_t>(component)] = after;
    };
    set(Component::Vision, raw + vision, raw);
    set(Component::Text, raw + text, raw + vision);
    for (auto component : {Component::VideoEncoder, Component::TemporalVideoEncoder})
        set(component, raw + text + image_latents, raw + text);
    set(Component::AudioEncoder, conditioned, text + image_latents + input_audio);
    for (auto component : {Component::Modulations, Component::ReferenceModulations})
        set(component, conditioned, conditioned);
    for (auto component : {Component::TransformerCore, Component::ReferenceTransformerCore})
        set(component, video + audio, conditioned);
    set(Component::AudioDecoder, video + pcm, video + audio);
    set(Component::VideoDecoder, 0, video + pcm);
    return {completed, upcoming};
}

std::vector<StageRam> retained_other_clips(const std::vector<MemoryWorkload>& workloads)
{
    std::vector<StageRam> result(workloads.size());
    if (workloads.size() <= 1)
        return result;

    std::vector<StageRam> upcoming(workloads.size());
    StageRam sum {};
    for (size_t i = 0; i < workloads.size(); i++)
    {
        result[i] = sum;
        const auto [completed, pending] = retained_clip_memory(workloads[i]);
        upcoming[i] = pending;
        for (size_t c = 0; c < kComponents; c++)
            sum[c] += completed[c];
    }
    sum = {};
    for (size_t i = workloads.size(); i-- > 0;)
        for (size_t c = 0; c < kComponents; c++)
        {
            result[i][c] += sum[c];
            sum[c] += upcoming[i][c];
        }
    return result;
}

bool fits(const StageMemory& stage, uint64_t ram_budget, uint64_t vram_budget, const MemorySnapshot& available)
{
    return (available.shared_heap ? stage.shared_ram : stage.ram) <= ram_budget && stage.vram <= vram_budget
        && (!stage.paged || (stage.vram_weight_limit <= SIZE_MAX && stage.host_weight_limit <= SIZE_MAX))
        && stage.host_visible <= available.host_visible_available;
}

std::string weight_disk_shortfall(Component component, uint64_t required, const MemorySnapshot& available)
{
    const auto directory = available.disk_directory.empty() ? "the system temporary directory" : "'" + available.disk_directory + "'";
    return std::string(component_name(component)) + " needs " + std::to_string(mib(required))
        + " MiB of temporary disk space for paged weights, but only " + std::to_string(available.disk_available / kMiB)
        + " MiB is available in " + directory + " (short by " + std::to_string(mib(required - available.disk_available))
        + " MiB). Set H3_WEIGHT_TMPDIR to a disk-backed directory with sufficient free space";
}
}

struct StageMemoryInput
{
    MemoryGraph inventory;
    AllocationLayout layout;
    std::vector<StageRequest> requests;
    const Lora* lora = nullptr;
    std::map<int, std::vector<WeightAllocation>> weights;

    uint64_t retained_ram = 0;
};

static uint64_t stage_ram_limit(const MemoryPlan& plan, const StageMemoryInput& input, const MemorySnapshot& available)
{
    const uint64_t retained = std::min(input.retained_ram, available.process_anonymous);
    return std::min(plan.ram_budget, available.ram_available + retained);
}

const char* component_name(Component component)
{
    switch (component)
    {
    case Component::Vision: return "Vision";
    case Component::Text: return "Text encoder";
    case Component::VideoEncoder: return "Image VAE encode";
    case Component::TemporalVideoEncoder: return "Video VAE encode";
    case Component::VideoDecoder: return "Video VAE decode + media";
    case Component::AudioEncoder: return "Audio VAE encode";
    case Component::AudioDecoder: return "Audio VAE decode";
    case Component::TransformerCore:
    case Component::ReferenceTransformerCore: return "DiT core";
    case Component::Modulations:
    case Component::ReferenceModulations: return "Modulation producer";
    case Component::Count: break;
    }
    return "";
}

static MemoryPlan::Stage place_stage(std::string& error, Component component, StageMemoryInput& input,
    const ncnn::VulkanDevice* device, uint64_t ram_budget, uint64_t vram_budget,
    const MemorySnapshot& available, bool estimate, const StageMemory* previous = nullptr)
{
    MemoryPlan::Stage candidate;
    auto inventory = input.inventory;
    const auto& layout = input.layout;
    const auto& requests = input.requests;
    const auto* lora = input.lora;
    uint64_t best_shortfall = UINT64_MAX, best_upload = UINT64_MAX, best_tiles = UINT64_MAX;
    const auto consider = [&](int cap, int keep)
    {
        for (auto& node : inventory.nodes)
            if (node.type == "H3FFN")
            {
                node.parameters[2] = std::to_string(cap);
                node.parameters[7] = std::to_string(keep);
            }

        // Cooperative fragment selection can depend on the row tile.
        auto [weight_entry, new_weights] = input.weights.try_emplace(layout.ffn_weight_layout ? cap : 0);
        auto& weights = weight_entry->second;
        if (new_weights)
        {
            weights = model_weight_allocations(error, inventory, layout);
            if (!error.empty())
                return;
        }

        // Tier limits change the workspace only when the residency of a
        // retained FFN binding changes. Reuse each distinct graph replay.
        std::map<std::vector<bool>, StageResources> traces;
        const auto make = [&](uint64_t dev, uint64_t host, bool resident)
        {
            auto placement_info = plan_weight_memory(error, weights, {}, layout, dev, host, resident);
            if (!error.empty())
                return StageMemory {};
            std::vector<bool> signature;
            if (keep && !inventory.ffn_down_layers.empty())
                for (const auto& [name, down] : inventory.ffn_down_layers)
                {
                    const auto found = placement_info.placements.find(name);
                    if (found == placement_info.placements.end())
                    {
                        error = "missing FFN weight placement at " + name;
                        return StageMemory {};
                    }
                    for (int tier : found->second)
                        signature.push_back(tier != 0);
                }
            auto [entry, fresh] = traces.try_emplace(std::move(signature));
            auto& resources = entry->second;
            if (fresh)
            {
                resources = stage_resources(error, component, lora, requests, inventory, layout, placement_info.placements);
                if (!error.empty())
                    return StageMemory {};
            }
            if (!resident)
                placement_info = plan_weight_memory(error, weights, resources.graphs, layout, dev, host, false);
            if (!error.empty())
                return StageMemory {};
            auto memory = placement(placement_info, resources, !resident, available.shared_heap);
            memory.vram_weight_limit = dev;
            memory.host_weight_limit = host;
            memory.ffn_rows = cap;
            memory.ffn_keep_weights = keep;
            memory.uploaded_bytes = placement_info.uploaded_bytes;
            for (const auto& call : resources.graphs)
                memory.ffn_tiles += call.ffn_tiles * call.executions;
            return memory;
        };
        const auto select = [&](const StageMemory& plan)
        {
            const uint64_t shortfall = plan.disk_weights - std::min(plan.disk_weights, available.disk_available);
            if (fits(plan, ram_budget, vram_budget, available)
                && std::tie(shortfall, plan.uploaded_bytes, plan.ffn_tiles, plan.disk_weights)
                    < std::tie(best_shortfall, best_upload, best_tiles, candidate.selected.disk_weights))
            {
                candidate.selected = plan;
                best_shortfall = shortfall;
                best_upload = plan.uploaded_bytes;
                best_tiles = plan.ffn_tiles;
            }
        };
        // Large mapped device-local weights can fail to upload on NVIDIA even with room in the heap.
        // For video decode, plan the device-only tier with its own block reservations.
        const bool device_weights = component == Component::VideoDecoder && device && !available.shared_heap
            && device->info.vendor_id() == 0x10de && device->info.resizable_bar_enabled();
        const auto resident = device_weights ? make(SIZE_MAX, 0, false) : make(0, 0, true);
        if (!candidate.resident.vram || resident.vram < candidate.resident.vram)
            candidate.resident = resident;
        select(resident);
        const auto minimum = make(0, 0, false);
        if (!error.empty())
            return;
        if (!candidate.minimum.vram || minimum.vram < candidate.minimum.vram)
            candidate.minimum = minimum;
        select(minimum);
        if (fits(resident, ram_budget, vram_budget, available))
            return;
        // Partial residency can remove a streaming allocation even when the
        // all-disk trial exceeds the budget. Start with the activation floor.
        const uint64_t workspace = std::min(resident.vram_workspace, minimum.vram_workspace);
        uint64_t device_limit = std::min<uint64_t>(SIZE_MAX, vram_budget - std::min(vram_budget, workspace));
        uint64_t host_limit = available.shared_heap ? 0
            : std::min({ uint64_t(SIZE_MAX), ram_budget - std::min(ram_budget, minimum.ram),
                available.host_visible_available - std::min(available.host_visible_available, minimum.host_visible) });
        for (;;)
        {
            auto plan = make(device_limit, host_limit, false);
            if (!error.empty())
                return;
            if (fits(plan, ram_budget, vram_budget, available))
            {
                select(plan);
                return;
            }
            const uint64_t shared = available.shared_heap && plan.shared_ram > ram_budget
                ? plan.shared_ram - ram_budget : 0;
            const uint64_t device_deficit = std::max(shared, plan.vram > vram_budget ? plan.vram - vram_budget : 0);
            const uint64_t host_deficit = std::max(plan.ram > ram_budget ? plan.ram - ram_budget : 0,
                plan.host_visible > available.host_visible_available ? plan.host_visible - available.host_visible_available : 0);
            const uint64_t next_device = device_limit - std::min(device_limit, device_deficit);
            const uint64_t next_host = host_limit - std::min(host_limit, host_deficit);
            if (device_limit == next_device && host_limit == next_host)
                return;
            device_limit = next_device;
            host_limit = next_host;
        }
    };

    if (previous)
        consider(previous->ffn_rows, previous->ffn_keep_weights);
    else if (inventory.ffn_down_layers.empty())
        consider(1024, 0);
    else
    {
        uint64_t rows = 0;
        for (const auto& job : requests)
            for (const auto& request : job.graphs)
            {
                const auto selector = request.inputs.find("time_selector");
                if (selector == request.inputs.end() || selector->second.dimensions.size() != 2)
                {
                    error = "missing transformer token rows for the FFN tile plan";
                    return {};
                }
                rows = std::max(rows, selector->second.dimensions[1]);
            }
        uint64_t limit = layout.max_storage_buffer_range;
        if (layout.max_buffer_size)
            limit = std::min(limit, layout.max_buffer_size);
        if (layout.max_memory_allocation)
            limit = std::min(limit, layout.max_memory_allocation);
        const uint64_t max_tile = limit / (2 * kDiTFfnWidth) / 4 * 4;
        if (!max_tile || rows > INT32_MAX - 3)
        {
            error = "no legal FFN row tile for this Vulkan device";
            return {};
        }
        const int full = int(std::min((rows + 3) / 4 * 4, max_tile));
        // First record the fully paged minimum, then compare larger tiles
        // and both one-weight choices by actual upload bytes and dispatches.
        consider(std::min(full, 1024), 0);
        const std::set<int, std::greater<int>> caps { full, 8192, 4096, 2048, 1024 };
        for (int cap : caps)
        {
            // Estimation also reports the smallest allocator footprint. A smaller
            // row tile can reduce that footprint even when the full tile fits.
            if (!error.empty() || (!estimate && !candidate.selected.paged && candidate.selected.vram
                && candidate.selected.ffn_rows == full))
                break;
            if (cap > full)
                continue;
            if (uint64_t(cap) >= rows)
            {
                if (full > 1024)
                    consider(cap, 0);
                continue;
            }
            for (int mask : { 3, 1, 2, 0 })
            {
                if (!error.empty())
                    break;
                if (cap != 1024 || mask)
                    consider(cap, mask);
            }
        }
    }
    return candidate;
}

struct ModelInventory
{
    std::array<std::optional<MemoryGraph>, kComponents> graphs;
    std::array<std::optional<MemoryPlan::Stage>, kComponents> stages;
};

static MemoryPlan plan_attention_memory(std::string& error, const std::string& model, const ncnn::VulkanDevice* device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    const AttentionKernels* attention, int heads, const MemorySnapshot& available, bool scaled_fp16, ModelInventory& models)
{
    const int scaled_heads = scaled_fp16 ? heads : 0;
    const int unpack_heads = scaled_fp16 ? 0 : heads;
    if (attention && !attention->pipeline(false, unpack_heads))
        attention = nullptr;
    MemoryPlan result;
    result.attention_unpack_heads = unpack_heads;
    result.attention_scaled_heads = scaled_heads;
    result.scaled_fp16 = scaled_fp16;
    const uint64_t total_ram = available.ram_available + available.process_anonymous;
    result.ram_budget = ram_budget ? ram_budget : total_ram;
    result.vram_budget = vram_budget ? vram_budget : available.vram_available;
    const uint64_t preprocessing_limit = estimate ? result.ram_budget : std::min(result.ram_budget, total_ram);
    const auto retained = retained_other_clips(workloads);
    std::array<std::vector<StageRequest>, kComponents> requests;
    std::array<AllocationLayout, 2> layouts = {
        query_allocation_layout(device, false), query_allocation_layout(device, true, scaled_fp16)
    };
    if (attention)
    {
        if (attention->direct.pipeline(attention->cache != nullptr))
            layouts[1].compact_attention = attention_dispatch_limits(*attention, device);
        layouts[1].direct_attention = scaled_fp16 && attention->convert_fp16
            ? scaled_attention_dispatch_limits(*attention, device, scaled_heads)
            : attention_dispatch_limits(*attention, device, unpack_heads);
    }

    for (size_t i = 0; i < workloads.size(); i++)
    {
        const auto& w = workloads[i];
        const auto& other = retained[i];
        result.preprocessing_ram = std::max(result.preprocessing_ram, w.preprocessing_peak);
        if (result.preprocessing_ram > preprocessing_limit)
        {
            result.feasible = false;
            if (result.failure.empty())
                result.failure = "reference preprocessing exceeds the RAM budget";
        }
        const auto stage = [&](Component component, std::vector<GraphMemoryRequest> graphs, uint64_t current,
                               uint64_t extra_host = 0, uint64_t extra_device = 0, bool rough = false)
        {
            const auto index = static_cast<size_t>(component);
            requests[index].push_back({std::move(graphs), w.base_ram + other[index] + current, extra_host, extra_device, rough});
        };
        const uint64_t text = w.text_rows, width = w.width, height = w.height;
        const uint64_t h = height / kSpatialScale, x = width / kSpatialScale;
        const uint64_t latent_frames = w.frames ? video_latent_frames(w.frames) : 0;
        const uint64_t generated_video = x * h * latent_frames / 4;
        const uint64_t generated_audio = 2 * w.audio_frames;
        uint64_t reference_video = 0, reference_audio = 0, rgb = 0, input_audio = 0;
        std::array<std::vector<GraphMemoryRequest>, 2> encoding;
        std::vector<GraphMemoryRequest> audio_encoding;
        for (const auto& ref : w.references)
        {
            const uint64_t rw = ref.width, rh = ref.height;
            if (ref.frames)
            {
                const bool spatial = ref.frames == 1;
                const uint64_t depth = reference_latent_frames(ref.frames);
                reference_video += (rw / 32) * (rh / 32) * depth;
                rgb += 3 * rw * rh * ref.frames;
                const uint64_t tw = std::min(rw, uint64_t(kVaeTile * kSpatialScale));
                const uint64_t th = std::min(rh, uint64_t(kVaeTile * kSpatialScale));
                auto request = call({ { "in0", spatial ? Shape { tw, th, 3 } : Shape { tw, th, kVaeClipFrames, 3 } } });
                encoding[!spatial].push_back(std::move(request));
            }
            if (ref.samples)
            {
                const uint64_t length = audio_rows(ref.samples) / 2;
                reference_audio += length * 2;
                input_audio += uint64_t(ref.samples) * 2 * sizeof(float);
                audio_encoding.push_back(call({ { "in0", {length * kAudioHop, 1, 1} }, { "in1", {length, length, 1} } }));
            }
        }
        const uint64_t image_latents = reference_video * 4 * kVideoLatentChannels * sizeof(float);
        const uint64_t audio_latents = reference_audio * kAudioLatentChannels * sizeof(float);
        const uint64_t raw = rgb + input_audio;
        const uint64_t vision = w.vision_patches, largest_vision = w.max_vision_patches;
        const uint64_t vision_output = (vision / 4) * 5120 * 4 * sizeof(float);
        const uint64_t vision_host = w.resized_vision_bytes + vision_output;

        if (largest_vision)
            stage(Component::Vision,
                { call({ { "in0", {1536, largest_vision} }, { "positions", {1152, largest_vision} },
                        { "cos", {36, largest_vision, 1} }, { "sin", {36, largest_vision, 1} } },
                    { "out0", "deepstack0", "deepstack1", "deepstack2" }) },
                raw + vision_host + 48 * 48 * 1152 * 4);

        if (text)
            stage(Component::Text,
                { call({ { "embeddings", {5120, text} }, { "mask", {text, text} }, { "cos", {64, text, 1} },
                        { "sin", {64, text, 1} }, { "deepstack0", {5120, text} }, { "deepstack1", {5120, text} },
                        { "deepstack2", {5120, text} } }) },
                raw + vision_output);
        const uint64_t text_ram = text * 5120 * sizeof(float);
        for (int i = 0; i < 2; i++)
            if (!encoding[i].empty())
                stage(i == 0 ? Component::VideoEncoder : Component::TemporalVideoEncoder,
                    std::move(encoding[i]), raw + image_latents + text_ram);
        if (!audio_encoding.empty())
            stage(Component::AudioEncoder, std::move(audio_encoding), input_audio + image_latents + audio_latents + text_ram);

        const auto producer = w.ref2va ? Component::ReferenceModulations : Component::Modulations;
        if (w.prepare_modulations && w.pi_modulations)
        {
            constexpr uint64_t width = kDiTWidth * 18;
            const uint64_t count = w.modulation_rows;
            const uint64_t tables = count * kDiTWidth * (18 * kDiTBlocks + 2);
            const uint64_t frequencies = uint64_t(w.steps - 1) * count * 256;
            const uint64_t latents = ((reference_video + generated_video) * 4 * kVideoLatentChannels
                + (reference_audio + generated_audio) * kAudioLatentChannels) * sizeof(float);
            const uint64_t peak = w.base_ram + other[static_cast<size_t>(producer)] + text_ram + latents
                + (tables + frequencies + width * 9 + 1025 * 8 + count * 8) * sizeof(float);
            result.preprocessing_ram = std::max(result.preprocessing_ram, peak);
            if (peak > preprocessing_limit)
            {
                result.feasible = false;
                if (result.failure.empty())
                    result.failure = "pi-H3 modulation tables exceed the RAM budget";
            }
        }
        else if (w.prepare_modulations)
        {
            const uint64_t count = w.modulation_rows;
            auto request = call({ { "time_features", {256, count} } }, {});
            request.raw_inputs = { "time_features" };
            for (int i = 0; i < kDiTBlocks; i++)
            {
                char name[32];
                std::snprintf(name, sizeof(name), "adaln_%02d_raw", i);
                request.outputs.emplace_back(name);
            }
            request.outputs.emplace_back("final_raw");
            stage(producer, {std::move(request)}, uint64_t(w.steps - 1) * count * 256 * 4
                + text_ram + image_latents + audio_latents);
        }

        if (w.steps == 0 || !text)
            continue;

        const auto transformer = w.ref2va ? Component::ReferenceTransformerCore : Component::TransformerCore;
        const uint64_t video = reference_video + generated_video;
        const uint64_t audio = reference_audio + generated_audio;
        const uint64_t rows = text + video + audio;
        const uint64_t times = w.modulation_rows;
        constexpr uint64_t position_stride = sizeof(double) * 3 + sizeof(int);
        const uint64_t packed = (video * 4 * kVideoLatentChannels + audio * kAudioLatentChannels) * sizeof(float);
        const uint64_t layout_bytes = rows * position_stride;
        result.preprocessing_ram = std::max(result.preprocessing_ram,
            w.base_ram + other[static_cast<size_t>(transformer)] + image_latents + audio_latents + text_ram + 3 * packed + 2 * layout_bytes);
        if (result.preprocessing_ram > preprocessing_limit)
        {
            result.feasible = false;
            if (result.failure.empty())
                result.failure = "latent packing and reference preprocessing exceed the RAM budget";
        }

        uint64_t kv_pool = 0, prefix = 0, audio_prefix = 0, kv_bytes = 0;
        const bool rough = w.rough_mode && w.steps > 2;
        if (rough)
        {
            prefix = text + (w.rough_mode >= 2 ? reference_video : 0);
            audio_prefix = w.rough_mode >= 2 ? reference_audio : 0;
            const auto& layout = layouts[1];
            AllocationPool cache(error, 16 * kMiB, layout);
            for (int block = 0; block < kDiTBlocks; block++)
                for (int operand = 0; operand < 2; operand++)
                    for (uint64_t count : {prefix, audio_prefix})
                    {
                        if (!count)
                            continue;
                        const uint64_t bytes = MemoryShape { {kDiTHeadWidth, count, kDiTHeads}, 2 }.storage_bytes(error);
                        kv_bytes += aligned_memory_bytes(error, bytes, layout.buffer_alignment);
                        cache.allocate(error, bytes);
                    }
            kv_pool = cache.allocated_bytes();
            if (!error.empty())
                return {};
            result.kv_bytes = std::max(result.kv_bytes, kv_bytes);
            if (kv_bytes > uint64_t(w.kv_cache_mib) * kMiB)
            {
                result.feasible = false;
                if (result.failure.empty())
                    result.failure = "rough K/V requires --kv-cache-mib " + std::to_string(mib(kv_bytes));
            }
        }

        std::vector<GraphMemoryRequest> dit_calls;
        std::map<std::pair<int, bool>, int> forward_shapes;
        for (int step = 0; step < w.steps - 1; step++)
        {
            const bool reuse = rough && (w.rough_mode == 3 ? step > 0 : step % 2 != 0);
            const int count = w.modulation_step_rows.empty() ? w.modulation_rows : w.modulation_step_rows[step];
            forward_shapes[{count, reuse}]++;
        }
        for (const auto& [shape, executions] : forward_shapes)
        {
            const uint64_t times = shape.first;
            const bool reuse = shape.second;
            auto dit = call({ { "video", {4 * kVideoLatentChannels, video} }, { "audio", {kAudioLatentChannels, audio} },
                { "text", {5120, text} }, { "adaln_selector", {times * 3, rows} }, { "time_selector", {times, rows} },
                { "cos", {96, rows, 1} }, { "sin", {96, rows, 1} } }, { "video_velocity", "audio_velocity" });
            dit.executions = executions;
            dit.raw_inputs = { "video", "audio" };
            for (int i = 0; i < kDiTBlocks; i++)
            {
                char name[32];
                std::snprintf(name, sizeof(name), "adaln_%02d_raw", i);
                dit.inputs.emplace(name, MemoryShape { {kDiTWidth * 6, times * 3}, 2 });
            }
            dit.inputs.emplace("final_raw", MemoryShape { {kDiTWidth * 2, times}, 2 });

            if (rough && !reuse)
            {
                dit.kv_prefix_rows = prefix;
                dit.kv_cached_audio = audio_prefix;
            }
            if (reuse)
            {
                const uint64_t active_video = video - (w.rough_mode >= 2 ? reference_video : 0);
                const uint64_t active_audio = audio - audio_prefix;
                const uint64_t active = active_video + active_audio;
                const uint64_t queries = (active + 3) / 4 * 4;
                dit.kv_full_rows = rows;
                dit.kv_active_video = active_video;
                dit.kv_active_audio = active_audio;
                dit.inputs.erase("text");
                dit.inputs.find("video")->second.dimensions[1] = active_video;
                dit.inputs.find("audio")->second.dimensions[1] = queries - active_video;
                for (const char* name : {"cos", "sin", "adaln_selector", "time_selector"})
                    dit.inputs.find(name)->second.dimensions[1] = queries;
                dit.aliases.emplace("hidden_0", "active_modalities");
            }
            dit_calls.push_back(std::move(dit));
        }

        const uint64_t rough_host = rough ? rows * (96 * 2 + times * 4) * sizeof(float) : 0;
        stage(transformer, std::move(dit_calls), packed + layout_bytes + text_ram + image_latents + audio_latents,
            packed + rough_host, kv_pool, rough);

        const uint64_t audio_frames = w.audio_frames;
        const uint64_t samples = audio_frames * kAudioHop;
        const uint64_t video_latent_bytes = generated_video * 4 * kVideoLatentChannels * sizeof(float);
        stage(Component::AudioDecoder, { call({ {"in0", {audio_frames, 1, kAudioLatentChannels}} }) },
            video_latent_bytes + audio * kAudioLatentChannels * sizeof(float) + samples * sizeof(float));

        const uint64_t tile_w = std::min(x, uint64_t(kVaeTile)), tile_h = std::min(h, uint64_t(kVaeTile));
        const uint64_t patch_rows = tile_w * tile_h * (kVaeClipLatents + kVaeTailLatents);
        const uint64_t clip_frames = (kVaeClipLatents + kVaeTailLatents) * kVaeTemporalScale;
        const uint64_t clip = 3 * width * height * clip_frames * 4;
        const uint64_t tiles = 3 * tile_w * tile_h * kSpatialScale * kSpatialScale * clip_frames * 4 * tile_count(x) * tile_count(h);
        const uint64_t decoder_inputs = video_latent_bytes + samples * 8;
        const uint64_t pixels = width * height;
        const uint64_t sampling = w.lossless ? 6 : 3;
        // libvpx's VP9 frame pool has 8 references, 3 frame references and the
        // current reconstruction. The encoder's border is 160 pixels per side.
        constexpr uint64_t vp9_frame_buffers = 8 + 3 + 1;
        constexpr uint64_t vp9_border = 160;
        const uint64_t luma_stride = (width + 2 * vp9_border + 31) / 32 * 32;
        const uint64_t luma_rows = (height + 7) / 8 * 8 + 2 * vp9_border;
        const uint64_t frame_pool = vp9_frame_buffers * luma_stride * luma_rows * sampling / 2;
        const uint64_t encoder_image = pixels * (6 + sampling) / 2 + frame_pool;
        const uint64_t encoder_audio = samples * (w.lossless ? 8 : 12);
        stage(Component::VideoDecoder,
            { call({ {"in0", {kVideoLatentChannels, patch_rows}}, {"in1", {48, patch_rows + 5, 1}},
                     {"in2", {48, patch_rows + 5, 1}} }) },
            decoder_inputs + 2 * clip + tiles + encoder_image + encoder_audio);
    }

    const auto* lora = workloads.empty() ? nullptr : workloads.front().lora;
    for (size_t i = 0; i < requests.size(); i++)
    {
        if (requests[i].empty())
            continue;
        const auto component = static_cast<Component>(i);
        const bool transformer = component == Component::TransformerCore || component == Component::ReferenceTransformerCore;
        MemoryPlan::Stage candidate;
        if (!transformer && models.stages[i])
            candidate = *models.stages[i];
        else
        {
            auto layout = layouts[model_bf16(component)];
            layout.subgroup_reductions = layout.subgroup_reductions && model_subgroup_ops(component, device);
            const std::string prefix = model + "/" + model_path(component);
            const bool inspect = !models.graphs[i];
            MemoryGraph base;
            WeightSpans spans;
            if (inspect)
            {
                auto graph = read_memory_graph(error, prefix + ".ncnn.param");
                if (!graph)
                    return {};
                base = *graph;
                inspect_weight_storage(error, prefix + ".ncnn.bin", base, layout.gemm_scaled_fp16 ? &spans : nullptr);
                if (!error.empty())
                {
                    error = std::string(component_name(component)) + ": " + error;
                    return {};
                }
            }

            auto inventory = inspect ? base : *models.graphs[i];
            if (transformer)
            {
                const bool headgroup_qkv = !requests[i].front().rough && !lora && attention && device_supports_headgroup_qkv(device);
                prepare_transformer_graph(error, inventory, requests[i].front().rough, 1024, 3, attention && attention->pipeline(true, unpack_heads),
                    attention && attention->pack_keys_values(), scaled_fp16, headgroup_qkv);
            }
            if (error.empty() && inspect && layout.gemm_scaled_fp16)
                inspect_gemm_weights(error, prefix + ".ncnn.bin", inventory, spans, layout,
                    [&](uint64_t offset, void* data) { return !lora || lora->patch_weight(component, offset, data); });
            if (error.empty() && lora)
                lora->add_live_graph(error, component, inventory, inspect && layout.gemm_scaled_fp16);
            if (!error.empty())
                return {};
            if (inspect)
            {
                base.gemm_unscaled_rows = inventory.gemm_unscaled_rows;
                models.graphs[i] = std::move(base);
            }

            auto input = std::make_shared<StageMemoryInput>();
            input->inventory = std::move(inventory);
            input->layout = std::move(layout);
            input->requests = std::move(requests[i]);
            input->lora = lora;
            input->retained_ram = input->requests.front().retained;
            for (const auto& job : input->requests)
                input->retained_ram = std::min(input->retained_ram, job.retained);
            const uint64_t ram = estimate ? result.ram_budget : stage_ram_limit(result, *input, available);
            const uint64_t vram = estimate ? result.vram_budget : std::min(result.vram_budget, available.vram_available);
            candidate = place_stage(error, component, *input, device, ram, vram, available, estimate);
            if (!error.empty())
                return {};
            if (transformer)
                for (const auto& request : input->requests)
                    for (const auto& graph : request.graphs)
                        candidate.full_ffn_tiles += input->inventory.ffn_down_layers.size() * graph.executions;
            if (!estimate)
                candidate.input = std::move(input);
            if (!transformer)
                models.stages[i] = candidate;
        }
        if (!candidate.selected.vram)
        {
            candidate.selected = candidate.minimum;
            result.feasible = false;
            if (result.failure.empty())
                result.failure = std::string(component_name(component)) + " needs at least "
                    + std::to_string(mib(candidate.minimum.ram)) + " MiB RAM and "
                    + std::to_string(mib(candidate.minimum.vram)) + " MiB VRAM with paged weights under this plan";
        }
        else if (candidate.selected.disk_weights > available.disk_available)
        {
            result.feasible = false;
            result.disk_shortfall = true;
            if (result.failure.empty())
                result.failure = weight_disk_shortfall(component, candidate.selected.disk_weights, available);
        }
        result.stages[i] = std::move(candidate);
    }

    return result;
}

static MemoryPlan plan_precision_memory(std::string& error, const std::string& model, const ncnn::VulkanDevice* device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    const AttentionKernels* attention, const MemorySnapshot& available, bool scaled_fp16, ModelInventory& models)
{
    const bool scaled_grouped = scaled_fp16 && attention && attention->convert_fp16 && attention->scaled_fp16.segmented
        && std::any_of(workloads.begin(), workloads.end(), [](const MemoryWorkload& workload)
        {
            return workload.rough_mode >= 2 && workload.steps > 2;
        });
    const bool unpacked = !scaled_fp16 && attention && attention->unpacked.pipeline(attention->cache != nullptr) != nullptr;
    const bool grouped = scaled_grouped || unpacked;
    const bool prefer_native = !scaled_fp16 && !unpacked && attention && attention->prefer_unpacked;
    if (!grouped && !prefer_native)
        return plan_attention_memory(error, model, device, workloads, ram_budget, vram_budget, estimate, attention, 0, available, scaled_fp16, models);

    MemoryPlan preferred;
    preferred.feasible = false;
    std::optional<MemoryPlan> limited;
    MemoryPlan minimums;
    std::string planning_error;
    const auto merge_minimum = [](MemoryPlan& plan, const MemoryPlan& trial)
    {
        for (size_t i = 0; i < trial.stages.size(); i++)
        {
            auto& minimum = plan.stages[i].minimum;
            const auto& other = trial.stages[i].minimum;
            if (other.vram && (!minimum.vram || other.vram < minimum.vram))
                minimum = other;
        }
    };
    for (int heads : { 16, 8, 4 })
    {
        if (heads == 16 && !scaled_grouped)
            continue;
        std::string trial_error;
        auto trial = plan_attention_memory(trial_error, model, device, workloads, ram_budget, vram_budget, estimate,
            grouped ? attention : nullptr, grouped ? heads : 0, available, scaled_fp16, models);
        if (!trial_error.empty())
        {
            planning_error = std::move(trial_error);
            if (!grouped)
                break;
            continue;
        }
        if (scaled_grouped && estimate)
            merge_minimum(minimums, trial);
        if (!trial.feasible)
        {
            if (scaled_grouped && (!limited || !limited->feasible))
                limited = std::move(trial);
            if (!grouped)
                break;
            continue;
        }

        // Larger groups suit resident weights. Use smaller groups when paging.
        const auto core = static_cast<size_t>(Component::TransformerCore);
        const auto ref = static_cast<size_t>(Component::ReferenceTransformerCore);
        if (heads == 16 && (trial.stages[core].selected.paged || trial.stages[ref].selected.paged))
        {
            limited = std::move(trial);
            continue;
        }
        trial.native_attention = prefer_native;
        if (!estimate)
            return trial;

        if (!preferred.feasible)
            preferred = std::move(trial);
        if (!scaled_grouped)
            break;
    }
    if (scaled_grouped)
    {
        if (preferred.feasible)
        {
            merge_minimum(preferred, minimums);
            return preferred;
        }
        if (limited)
        {
            merge_minimum(*limited, minimums);
            return std::move(*limited);
        }
        error = std::move(planning_error);
        return preferred;
    }
    auto compact = plan_attention_memory(error, model, device, workloads, ram_budget, vram_budget, estimate, attention, 0, available, scaled_fp16, models);
    if (!preferred.feasible)
        return compact;
    if (error.empty())
        merge_minimum(preferred, compact);
    error.clear();
    return preferred;
}

MemoryPlan plan_memory(std::string& error, const std::string& model, const ncnn::VulkanDevice* device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    const AttentionKernels* attention)
{
    auto available = query_memory(error, device);
    if (!error.empty())
        return {};
    query_weight_disk(available);
    if (estimate && (ram_budget > available.ram_available + available.process_anonymous
        || vram_budget > available.vram_available))
        std::fprintf(stderr, "Estimating the requested budgets. Current availability is RAM %llu MiB, VRAM %llu MiB.\n",
            (unsigned long long)((available.ram_available + available.process_anonymous) / kMiB),
            (unsigned long long)(available.vram_available / kMiB));

    const auto& info = device->info;
    const bool scaled_fp16 = !supports_native_bf16_cooperative_matrix(info)
        && info.support_fp16_arithmetic() && info.support_cooperative_matrix();
    ModelInventory models;
    auto preferred = plan_precision_memory(error, model, device, workloads, ram_budget, vram_budget, estimate,
        attention, available, scaled_fp16, models);
    if (!scaled_fp16)
        return preferred;

    const auto paging_cost = [](const MemoryPlan& plan)
    {
        uint64_t uploads = 0, tiles = 0, full_tiles = 0;
        for (auto component : {Component::TransformerCore, Component::ReferenceTransformerCore})
        {
            const auto& stage = plan.stages[static_cast<size_t>(component)];
            uploads += stage.selected.uploaded_bytes;
            tiles += stage.selected.ffn_tiles;
            full_tiles += stage.full_ffn_tiles;
        }
        return std::make_pair(uploads, tiles - std::min(tiles, full_tiles));
    };
    const auto preferred_cost = paging_cost(preferred);
    if (preferred.feasible && error.empty() && !estimate && !preferred_cost.first && !preferred_cost.second)
        return preferred;

    std::string compact_error;
    auto compact = plan_precision_memory(compact_error, model, device, workloads, ram_budget, vram_budget, estimate,
        attention, available, false, models);
    if (!compact_error.empty())
        return preferred;

    const bool use_compact = compact.feasible && (!preferred.feasible || !error.empty() || paging_cost(compact) < preferred_cost);
    auto& selected = use_compact ? compact : preferred;
    const auto& alternate = use_compact ? preferred : compact;
    if (estimate)
        for (size_t i = 0; i < selected.stages.size(); i++)
        {
            auto& minimum = selected.stages[i].minimum;
            const auto& other = alternate.stages[i].minimum;
            if (other.vram && other.vram < minimum.vram)
                minimum = other;
        }
    if (use_compact)
    {
        error.clear();
        return compact;
    }
    return preferred;
}

bool stage_memory_fits(const MemoryPlan& plan, Component component, const MemorySnapshot& available)
{
    const auto& stage = plan.stages[static_cast<size_t>(component)];
    const uint64_t ram = stage.input ? stage_ram_limit(plan, *stage.input, available) : plan.ram_budget;
    return fits(stage.selected, ram, std::min(plan.vram_budget, available.vram_available), available)
        && stage.selected.disk_weights <= available.disk_available;
}

StageMemory replan_stage(std::string& error, const MemoryPlan& plan, Component component,
    const ncnn::VulkanDevice* device, const MemorySnapshot& available)
{
    const auto& stage = plan.stages[static_cast<size_t>(component)];
    const uint64_t ram = stage.input ? stage_ram_limit(plan, *stage.input, available) : plan.ram_budget;
    const uint64_t vram = std::min(plan.vram_budget, available.vram_available);
    auto candidate = stage.input
        ? place_stage(error, component, *stage.input, device, ram, vram, available, false, &stage.selected)
        : stage;
    if (!error.empty())
        return {};
    if (candidate.selected.vram && fits(candidate.selected, ram, vram, available))
    {
        if (candidate.selected.disk_weights <= available.disk_available)
            return candidate.selected;
        error = weight_disk_shortfall(component, candidate.selected.disk_weights, available);
        return {};
    }

    const auto& minimum = candidate.minimum.vram ? candidate.minimum : stage.selected;
    char message[384];
    std::snprintf(message, sizeof(message),
        "%s cannot fit (available RAM %llu, VRAM %llu, host-visible %llu, disk %llu MiB"
        "; fully paged plan needs %llu, %llu, %llu, %llu MiB)",
        component_name(component), (unsigned long long)(ram / kMiB), (unsigned long long)(vram / kMiB),
        (unsigned long long)(available.host_visible_available / kMiB), (unsigned long long)(available.disk_available / kMiB),
        (unsigned long long)mib(available.shared_heap ? minimum.shared_ram : minimum.ram),
        (unsigned long long)mib(minimum.vram), (unsigned long long)mib(minimum.host_visible),
        (unsigned long long)mib(minimum.disk_weights));
    error = message;
    return {};
}

bool check_stage_workspace(std::string& error, const MemoryPlan& plan, Component component,
    const StageMemory& stage, const MemorySnapshot& available)
{
    const auto& input = plan.stages[static_cast<size_t>(component)].input;
    const uint64_t retained = (input ? std::min(input->retained_ram, available.process_anonymous) : 0)
        + stage.host_weights;
    const uint64_t forward = available.shared_heap ? stage.forward_shared_ram : stage.forward_ram;
    const uint64_t ram = forward - std::min(forward, retained);
    if (ram <= available.ram_available && stage.vram_workspace <= available.vram_available
        && stage.forward_host_visible - stage.host_weights <= available.host_visible_available)
        return true;

    char message[256];
    std::snprintf(message, sizeof(message), "%s workspace exceeds available memory (available/required MiB: RAM %llu/%llu, VRAM %llu/%llu, host-visible %llu/%llu)",
        component_name(component), (unsigned long long)(available.ram_available / kMiB), (unsigned long long)mib(ram),
        (unsigned long long)(available.vram_available / kMiB), (unsigned long long)mib(stage.vram_workspace),
        (unsigned long long)(available.host_visible_available / kMiB),
        (unsigned long long)mib(stage.forward_host_visible - stage.host_weights));
    error = message;
    return false;
}

void print_memory_plan(const MemoryPlan& plan, bool estimate)
{
    uint64_t min_ram = plan.preprocessing_ram, min_vram = 0, resident_ram = plan.preprocessing_ram, resident_vram = 0;
    uint64_t selected_ram = plan.preprocessing_ram, selected_vram = 0;
    for (size_t i = 0; i < plan.stages.size(); i++)
    {
        const auto& stage = plan.stages[i];
        if (!stage.selected.vram)
            continue;
        min_ram = std::max(min_ram, stage.minimum.ram);
        min_vram = std::max(min_vram, stage.minimum.vram);
        resident_ram = std::max(resident_ram, stage.resident.ram);
        resident_vram = std::max(resident_vram, stage.resident.vram);
        selected_ram = std::max(selected_ram, stage.selected.ram);
        selected_vram = std::max(selected_vram, stage.selected.vram);
        std::fprintf(stderr, "  %-24s RAM %llu MiB, VRAM %llu MiB (%llu workspace, %llu weights), %s, disk %llu MiB\n",
            component_name(static_cast<Component>(i)), (unsigned long long)mib(stage.selected.ram),
            (unsigned long long)mib(stage.selected.vram), (unsigned long long)mib(stage.selected.vram_workspace),
            (unsigned long long)mib(stage.selected.vram_weights), stage.selected.paged && (stage.selected.host_weights || stage.selected.disk_weights) ? "paged" : "resident",
            (unsigned long long)mib(stage.selected.disk_weights));
        if (estimate)
            std::fprintf(stderr, "    Load RAM %llu MiB, VRAM %llu MiB, forward RAM %llu MiB, VRAM %llu MiB\n",
                (unsigned long long)mib(stage.selected.load_ram), (unsigned long long)mib(stage.selected.load_vram),
                (unsigned long long)mib(stage.selected.forward_ram),
                (unsigned long long)mib(stage.selected.vram_weights + stage.selected.vram_workspace));
        if (estimate && (i == size_t(Component::TransformerCore) || i == size_t(Component::ReferenceTransformerCore)))
            std::fprintf(stderr, "    FFN tile rows %d, retain paged up/down weights %d/%d\n", stage.selected.ffn_rows,
                stage.selected.ffn_keep_weights & 1, (stage.selected.ffn_keep_weights >> 1) & 1);
    }
    std::fprintf(stderr, "Memory budget RAM %llu MiB, VRAM %llu MiB\n"
        "Estimated selected peak RAM %llu MiB, VRAM %llu MiB\n",
        (unsigned long long)mib(plan.ram_budget), (unsigned long long)mib(plan.vram_budget),
        (unsigned long long)mib(selected_ram), (unsigned long long)mib(selected_vram));
    if (estimate)
        std::fprintf(stderr, "Estimated minimum with disk paging RAM %llu MiB, VRAM %llu MiB\n"
            "Estimated resident peak RAM %llu MiB, VRAM %llu MiB\n",
            (unsigned long long)mib(min_ram), (unsigned long long)mib(min_vram),
            (unsigned long long)mib(resident_ram), (unsigned long long)mib(resident_vram));
}
}
