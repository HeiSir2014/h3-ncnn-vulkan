// SPDX-License-Identifier: Apache-2.0
#include "models.h"
#include "runtime.h"
#include "vk_runtime.h"
#include "lora.h"
#include "reference_kv.h"
#include "attention_tiles.h"
#include "headgroup_attention.h"
#include "transformer_graph.h"
#include "transformer_tiles.h"
#include "vae_fused.h"
#include "snake.h"
#include "quant_gemm.h"

#include <command.h>
#include <datareader.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

namespace h3
{
const char* model_path(Component component)
{
    switch (component)
    {
    case Component::Vision:
        return "vision/vision_encoder";
    case Component::Text:
        return "text_encoder/text_encoder";
    case Component::VideoEncoder:
        return "vae/encoder_spatial";
    case Component::TemporalVideoEncoder:
        return "vae/encoder_temporal";
    case Component::VideoDecoder:
        return "vae/decoder";
    case Component::AudioEncoder:
        return "audio_vae/encoder";
    case Component::AudioDecoder:
        return "audio_vae/decoder";
    case Component::TransformerCore:
        return "transformer/fl2va/transformer-core";
    case Component::ReferenceTransformerCore:
        return "transformer/ref2va/transformer-core";
    case Component::Modulations:
        return "transformer/fl2va/fixed-build/modulations";
    case Component::ReferenceModulations:
        return "transformer/ref2va/fixed-build/modulations";
    case Component::Count:
        break;
    }
    return "";
}

bool model_bf16(Component component)
{
    return component == Component::Text
        || component == Component::TransformerCore || component == Component::ReferenceTransformerCore
        || component == Component::Modulations || component == Component::ReferenceModulations;
}

bool model_subgroup_ops(Component component, const ncnn::VulkanDevice* device)
{
    // On NVIDIA the multi-workgroup reduction avoids long serial GroupNorm reductions on the encoder tiles.
    return component != Component::TemporalVideoEncoder || device->info.vendor_id() != 0x10de;
}

struct ReusableWorkspace
{
    explicit ReusableWorkspace(const ncnn::VulkanDevice* device)
        : blob(device)
        , staging(device)
    {
    }

    ncnn::VkBlobAllocator blob;
    ncnn::VkStagingAllocator staging;
};

void destroy_reusable_workspace(ReusableWorkspace* workspace)
{
    delete workspace;
}

ReusableWorkspacePtr make_reusable_workspace(const ncnn::VulkanDevice* device)
{
    return ReusableWorkspacePtr(new ReusableWorkspace(device), &destroy_reusable_workspace);
}

H3ModelSet::H3ModelSet(std::string& error, const std::string& directory, int gpu, int rough_mode, uint64_t kv_cache_limit)
    : directory_(directory)
    , gpu_(-1)
{
    if (ncnn::create_gpu_instance() != 0)
    {
        error = "failed to initialize Vulkan";
        return;
    }
    if (gpu == -1)
        gpu = ncnn::get_default_gpu_index();
    if (gpu < 0 || gpu >= ncnn::get_gpu_count())
    {
        ncnn::destroy_gpu_instance();
        error = "requested Vulkan device is unavailable";
        return;
    }
    gpu_ = gpu;
    if (kv_cache_limit)
        cache_ = std::make_unique<ReferenceKVCache>(rough_mode, kv_cache_limit);
    attention_ = std::make_unique<AttentionKernels>();
    attention_->runtime.cache = cache_.get();
    create_attention_kernels(*attention_, device());
}

struct H3ModelSet::MappedWeights
{
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    const unsigned char* data = nullptr;
    size_t size = 0;
    std::atomic<bool> stop_prefetch { false };
    std::thread prefetch_thread;

    struct Win32MemRangeEntry
    {
        PVOID VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, Win32MemRangeEntry*, ULONG);

    bool open(const std::string& path)
    {
        const std::wstring wpath = std::filesystem::u8path(path).wstring();
        file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            return false;
        LARGE_INTEGER li {};
        if (!GetFileSizeEx(file, &li) || li.QuadPart <= 0)
        {
            close();
            return false;
        }
        size = static_cast<size_t>(li.QuadPart);
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping)
        {
            close();
            return false;
        }
        void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if (!view)
        {
            close();
            return false;
        }
        data = static_cast<const unsigned char*>(view);

        // Asynchronously prefetch the mapped file in 256 MiB chunks at full NVMe queue depth.
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        auto prefetch_fn = k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
        if (prefetch_fn && size >= 16 * 1024 * 1024)
        {
            stop_prefetch.store(false, std::memory_order_relaxed);
            const unsigned char* base = data;
            const size_t total = size;
            prefetch_thread = std::thread([this, prefetch_fn, base, total]()
            {
                constexpr size_t kChunk = 256ull * 1024 * 1024;
                HANDLE proc = GetCurrentProcess();
                for (size_t off = 0; off < total && !stop_prefetch.load(std::memory_order_relaxed); off += kChunk)
                {
                    Win32MemRangeEntry entry { const_cast<unsigned char*>(base + off), std::min(kChunk, total - off) };
                    prefetch_fn(proc, 1, &entry, 0);
                }
            });
        }
        return true;
    }

    void close()
    {
        stop_prefetch.store(true, std::memory_order_relaxed);
        if (prefetch_thread.joinable())
            prefetch_thread.join();
        if (data)
        {
            UnmapViewOfFile(data);
            data = nullptr;
        }
        if (mapping)
        {
            CloseHandle(mapping);
            mapping = nullptr;
        }
        if (file != INVALID_HANDLE_VALUE)
        {
            CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
        }
        size = 0;
    }

    ~MappedWeights() { close(); }
#else
    const unsigned char* data = nullptr;
    size_t size = 0;
    bool open(const std::string&) { return false; }
    void close() {}
#endif
};

H3ModelSet::~H3ModelSet()
{
    release();
    if (gpu_ >= 0)
        vk_clear_device_pipelines(device());
    attention_.reset();
    cache_.reset();
    if (gpu_ >= 0)
        ncnn::destroy_gpu_instance();
}

AttentionRuntimeConfig* H3ModelSet::attention_runtime() const
{
    return attention_ ? &attention_->runtime : nullptr;
}

void H3ModelSet::set_memory_plan(MemoryPlan plan)
{
    attention_->runtime.unpack_heads = plan.attention_unpack_heads;
    attention_->runtime.scaled_heads = plan.attention_scaled_heads;
    attention_->runtime.use_scaled_fp16 = plan.scaled_fp16;
    memory_plan_ = std::move(plan);
}

const ncnn::VulkanDevice* H3ModelSet::device() const
{
    return ncnn::get_gpu_device(gpu_);
}

ncnn::Net* H3ModelSet::prepare(std::string& error, Component component)
{
    if (net_ && loaded_ == component)
        return net_.get();
    release();

    auto plan = memory_plan_.stages[static_cast<size_t>(component)].selected;
    MemorySnapshot available;
    const auto replan = [&]()
    {
        query_weight_disk(available);
        plan = replan_stage(error, memory_plan_, component, device(), available);
        if (!error.empty())
            return false;
        std::fprintf(stderr, "replanned %s weights (VRAM %llu, RAM %llu, disk %llu MiB)\n",
            component_name(component), (unsigned long long)(plan.vram_weights / kMiB),
            (unsigned long long)(plan.host_weights / kMiB), (unsigned long long)(plan.disk_weights / kMiB));
        return true;
    };
    if (plan.vram)
    {
        available = query_memory(error, device());
        const bool released = released_;
        released_ = false;
        if (!error.empty())
            return nullptr;
        if (released && !stage_memory_fits(memory_plan_, component, available))
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            available = query_memory(error, device());
            if (!error.empty())
                return nullptr;
        }
        if (plan.disk_weights)
            query_weight_disk(available);

        if (!stage_memory_fits(memory_plan_, component, available) && !replan())
            return nullptr;
    }

    for (int attempt = 0; ; attempt++)
    {
        auto net = load(error, component, plan, available.disk_directory);
        if (!net)
            return nullptr;

        const auto after_upload = plan.vram ? query_memory(error, device()) : MemorySnapshot {};
        if (!error.empty())
            return nullptr;
        if (!plan.vram || check_stage_workspace(error, memory_plan_, component, plan, after_upload))
        {
            loaded_ = component;
            net_ = std::move(net);
            return net_.get();
        }
        if (attempt || !plan.vram_weights || after_upload.vram_available >= plan.vram_workspace)
            return nullptr;

        // Preserve the live heap limit while recomputing weight placement and workspace.
        const uint64_t peak = after_upload.device_usage + plan.vram_workspace;
        const uint64_t deficit = after_upload.device_budget
            ? peak - std::min(peak, after_upload.device_budget)
            : plan.vram_workspace - after_upload.vram_available;
        const uint64_t forward = plan.vram_weights + plan.vram_workspace;
        const uint64_t vram = forward - std::min(forward, deficit);
        unregister_headgroup_attention(net.get());
        net.reset();
        mapped_weights_.reset();
        error.clear();
        available = query_memory(error, device());
        if (!error.empty())
            return nullptr;
        if (available.vram_available < vram)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            available = query_memory(error, device());
            if (!error.empty())
                return nullptr;
        }
        available.vram_available = std::min(available.vram_available, vram);
        if (!replan())
            return nullptr;
        if (strict_vram_ && plan.paged && (plan.host_weights || plan.disk_weights))
        {
            error = std::string("--strict-vram: ") + component_name(component)
                + " requires PCIe weight paging (host " + std::to_string(plan.host_weights / kMiB)
                + " MiB, disk " + std::to_string(plan.disk_weights / kMiB) + " MiB)";
            return nullptr;
        }
    }
}

std::unique_ptr<ncnn::Net> H3ModelSet::load(std::string& error, Component component, const StageMemory& plan,
    const std::string& disk_directory)
{
    const bool bf16 = model_bf16(component);
    const std::string path = directory_ + "/" + model_path(component);
    std::fprintf(stderr, "loading %s\n", model_path(component));
    auto net = std::make_unique<ncnn::Net>();
    qwenimage::register_quant_gemm_layer(*net);
    net->set_vulkan_device(gpu_);
    if ((component == Component::AudioEncoder || component == Component::AudioDecoder) && !register_snake_layer(*net))
    {
        error = "cannot register the audio VAE activations";
        return nullptr;
    }
    const bool vae_fp16 = (component == Component::VideoDecoder)
        && device()->info.support_fp16_storage()
        && device()->info.support_fp16_packed()
        && device()->info.support_fp16_arithmetic();
    net->opt.use_vulkan_compute = true;
    net->opt.use_subgroup_ops = net->opt.use_subgroup_ops && model_subgroup_ops(component, device());
    net->opt.use_fp16_packed = vae_fp16;
    net->opt.use_fp16_storage = vae_fp16;
    net->opt.use_fp16_arithmetic = vae_fp16;
    net->opt.use_bf16_packed = bf16;
    net->opt.use_bf16_storage = bf16;
    net->opt.use_cooperative_matrix = bf16 || vae_fp16;
    net->opt.use_winograd_convolution = false;
    net->opt.use_local_pool_allocator = false;
    if (plan.paged)
    {
        net->opt.use_weights_in_disk = true;
        net->opt.weight_device_memory_limit = static_cast<size_t>(plan.vram_weight_limit);
        net->opt.weight_host_memory_limit = static_cast<size_t>(plan.host_weight_limit);
        if (plan.disk_weights)
            net->set_weight_file_directory(disk_directory.c_str());
    }
    const bool transformer = component == Component::TransformerCore || component == Component::ReferenceTransformerCore;
    const bool rough = cache_ && transformer;
    const std::string param = path + ".ncnn.param";
    int load_result;
    if (component == Component::VideoDecoder && !register_vae_fused_layers(*net))
    {
        error = "cannot register fused video VAE layers";
        return nullptr;
    }
    if (transformer || (lora_ && lora_->live(component)))
    {
        const auto core = read_memory_graph(error, param);
        if (!core)
            return nullptr;
        auto graph = *core;
        if (transformer)
        {
            auto* attention = memory_plan_.native_attention ? nullptr : attention_.get();
            if (attention && !attention->pipeline(false, attention->runtime.unpack_heads))
                attention = nullptr;
            if (!register_transformer_tiles(*net, attention))
            {
                error = "cannot register transformer tiles";
                return nullptr;
            }
            const bool segmented = attention && attention->supports_segmented(attention->runtime.unpack_heads, memory_plan_.scaled_fp16);
            const bool headgroup_qkv = !rough && !lora_ && attention && device_supports_headgroup_qkv(device());
            prepare_transformer_graph(error, graph, rough, plan.ffn_rows, plan.ffn_keep_weights, segmented,
                attention && attention->pack_keys_values(), memory_plan_.scaled_fp16, headgroup_qkv);
            if (!error.empty())
                return nullptr;
        }
        if (lora_)
            lora_->add_live_graph(error, component, graph);
        if (!error.empty())
            return nullptr;
        if (rough && !cache_->register_layer(*net))
        {
            error = "cannot register the transformer K/V cache layer";
            return nullptr;
        }
        load_result = net->load_param_mem(graph_param(graph).c_str());
    }
    else if (component == Component::VideoDecoder)
    {
        const auto core = read_memory_graph(error, param);
        if (!core)
            return nullptr;
        auto graph = *core;
        fuse_video_decoder_graph(graph);
        load_result = net->load_param_mem(graph_param(graph).c_str());
    }
    else
        load_result = net->load_param(param.c_str());
    if (load_result != 0)
    {
        error = "cannot load " + param;
        return nullptr;
    }
    for (const ncnn::Layer* layer : net->layers())
    {
        if (layer->type != "Input" && !layer->support_vulkan)
        {
            error = "Vulkan implementation required for " + layer->type + " " + layer->name;
            return nullptr;
        }
    }
    if (lora_)
    {
        if (!lora_->load_model(error, *net, component, path + ".ncnn.bin"))
        {
            if (error.empty())
                error = "cannot load " + path + ".ncnn.bin";
            return nullptr;
        }
    }
    else
    {
        const std::string bin_path = path + ".ncnn.bin";
        auto mapped = std::make_unique<MappedWeights>();
        int mret = -1;
        if (mapped->open(bin_path))
        {
            const unsigned char* cursor = mapped->data;
            ncnn::DataReaderFromMemory dr(cursor, mapped->size);
            mret = net->load_model(dr);
            if (mret == 0)
                mapped_weights_ = std::move(mapped);
        }
        else
        {
            FILE* fp = std::fopen(bin_path.c_str(), "rb");
            if (!fp)
            {
                error = "cannot load " + bin_path;
                return nullptr;
            }
            std::vector<char> io_buf(16 * 1024 * 1024);
            std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());
            mret = net->load_model(fp);
            std::fclose(fp);
        }
        if (mret != 0)
        {
            error = "cannot load " + bin_path;
            return nullptr;
        }
    }

    return net;
}

ncnn::Net* H3ModelSet::prepare_sidecar_vae(std::string& error)
{
    if (sidecar_vae_net_)
        return sidecar_vae_net_.get();
    const auto& plan = memory_plan_.stages[static_cast<size_t>(Component::VideoDecoder)].selected;
    if (plan.vram)
    {
        std::string mem_err;
        const MemorySnapshot avail = query_memory(mem_err, device());
        const uint64_t need = plan.vram_weights + plan.vram_workspace + 512 * kMiB;
        if (!mem_err.empty() || avail.vram_available < need)
        {
            std::fprintf(stderr,
                "[StreamVAE] Free VRAM (%llu MiB) < required (%llu MiB with 512 MiB headroom); falling back to post-DiT VAE decode\n",
                (unsigned long long)(avail.vram_available / kMiB), (unsigned long long)(need / kMiB));
            return nullptr;
        }
    }
    auto net = load(error, Component::VideoDecoder, plan, "");
    if (!net)
    {
        std::fprintf(stderr, "[StreamVAE] Sidecar VideoDecoder load failed (%s); falling back to post-DiT VAE decode\n",
            error.c_str());
        error.clear();
        return nullptr;
    }
    sidecar_vae_net_ = std::move(net);
    std::fprintf(stderr, "[StreamVAE] Co-resident VideoDecoder active alongside DiT!\n");
    return sidecar_vae_net_.get();
}

void H3ModelSet::release_sidecar_vae()
{
    sidecar_vae_net_.reset();
}

void H3ModelSet::release()
{
    release_sidecar_vae();
    if (!net_)
        return;

    unregister_headgroup_attention(net_.get());
    net_.reset();
    mapped_weights_.reset();
    released_ = true;
    if (cache_ && (loaded_ == Component::TransformerCore || loaded_ == Component::ReferenceTransformerCore))
        cache_->clear();
    loaded_ = Component::Count;
}

ncnn::Mat unpack_float32(std::string& error, const ncnn::Mat& value)
{
    ncnn::Mat output;
    if (value.elembits() == 16)
        ncnn::cast_bfloat16_to_float32(value, output);
    else
        output = value;
    if (output.elempack != 1)
    {
        ncnn::Mat unpacked;
        ncnn::convert_packing(output, unpacked, 1);
        output = unpacked;
    }
    if (output.empty() || output.elembits() != 32 || output.elempack != 1)
    {
        error = "expected unpacked FP32 output";
        return {};
    }
    return output;
}

bool run_model(std::string& error, const ncnn::Net& net, const std::vector<ModelInput>& inputs,
    const std::vector<const char*>& names, std::vector<ncnn::Mat>& outputs, bool active_only,
    ReusableWorkspace* shared_workspace)
{
    const auto* device = net.vulkan_device();
    std::unique_ptr<ReusableWorkspace> owned_workspace;
    if (!shared_workspace)
        owned_workspace = std::make_unique<ReusableWorkspace>(device);
    ReusableWorkspace& workspace = shared_workspace ? *shared_workspace : *owned_workspace;
    ncnn::Option raw_upload = net.opt;
    raw_upload.blob_vkallocator = &workspace.blob;
    raw_upload.staging_vkallocator = &workspace.staging;
    raw_upload.use_bf16_packed = false;
    raw_upload.use_bf16_storage = false;
    ncnn::Extractor extractor = net.create_extractor();
    extractor.set_blob_vkallocator(&workspace.blob);
    extractor.set_workspace_vkallocator(&workspace.blob);
    extractor.set_staging_vkallocator(&workspace.staging);

    for (const auto& input : inputs)
    {
        int status;
        if (input.fp32)
        {
            ncnn::VkMat uploaded;
            ncnn::VkCompute command(device);
            command.record_upload(input.value, uploaded, raw_upload);
            status = command.submit_and_wait();
            if (status == 0)
                status = extractor.input(input.name, uploaded);
        }
        else
        {
            status = extractor.input(input.name, input.value);
        }
        if (status != 0)
        {
            error = std::string("cannot bind model input ") + input.name;
            return false;
        }
    }

    if (active_only)
    {
        ncnn::VkMat active;
        ncnn::VkCompute command(device);
        if (extractor.extract("active_modalities", active, command) || active.empty() || command.submit_and_wait()
            || extractor.input("hidden_0", active))
        {
            error = "cannot bind generated video and audio rows for rough mode";
            return false;
        }
    }

    outputs.clear();
    for (const char* name : names)
    {
        ncnn::Mat value;
        if (extractor.extract(name, value) != 0)
        {
            error = std::string("cannot extract model output ") + name;
            return false;
        }
        outputs.push_back(unpack_float32(error, value));
        if (outputs.back().empty())
            return false;
    }
    return true;
}
}
