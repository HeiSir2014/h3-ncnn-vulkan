// SPDX-License-Identifier: Apache-2.0
#include "h3ffn.h"
#include "h3ffn_shaders.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <modelbin.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace h3
{
namespace
{
enum class WeightLayout
{
    Rows,
    Channels4,
    Transposed,
    Cooperative
};

struct Projection
{
    std::unique_ptr<ncnn::Pipeline> pipeline;
    int tile_m = 0, tile_n = 0;
    int fragment_n = 0, fragment_k = 0;
    WeightLayout layout = WeightLayout::Channels4;
};

// Each cooperative workgroup reads a complete weight panel, including the last one.
int packed_columns(int n, int tile_n)
{
    if (n <= 0 || tile_n <= 0)
        return 0;
    const int64_t padded = ((int64_t(n) + tile_n - 1) / tile_n) * tile_n;
    return padded <= std::numeric_limits<int>::max() ? static_cast<int>(padded) : 0;
}

bool full_subgroup(const ncnn::GpuInfo& info, int sg)
{
    // SPIR-V 1.6 guarantees full subgroups with a fixed width dividing local_size_x.
    return sg && info.queryMaintenance4Features().maintenance4
        && ((int(info.min_subgroup_size()) == sg && int(info.max_subgroup_size()) == sg)
            || (info.support_subgroup_size_control()
                && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
                && sg >= int(info.min_subgroup_size()) && sg <= int(info.max_subgroup_size())));
}

struct CooperativeTile
{
    int m = 0, n = 0, k = 0, subgroup_size = 0;
    bool direct_b = false;
    static constexpr int sg_m = 2, sg_n = 2, sg_k = 2;
    static constexpr int wg_m = 2, wg_n = 2;
};

bool cooperative_tile(CooperativeTile& tile, const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, bool gate)
{
    const auto& info = device->info;
    // Narrow LoRA projections use the existing scalar or subgroup kernel.
    if (!opt.use_cooperative_matrix || !opt.use_bf16_storage || !info.support_bf16_cooperative_matrix()
        || !info.support_VK_KHR_cooperative_matrix() || info.vendor_id() == 0x5143
        || !(info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || n < 64)
        return false;

    VkComponentTypeKHR acc = VK_COMPONENT_TYPE_FLOAT32_KHR;
    info.get_optimal_cooperative_matrix_mnk(rows, n, k, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR,
        VK_SCOPE_SUBGROUP_KHR, tile.m, tile.n, tile.k, tile.subgroup_size, acc);
    const int groups = tile.wg_m * tile.wg_n;
    const auto& limits = info.physicalDeviceProperties().limits;
    const int sg = tile.subgroup_size;
    if (acc != VK_COMPONENT_TYPE_FLOAT32_KHR || sg <= 0 || (sg & (sg - 1)) || !full_subgroup(info, sg)
        || unsigned(sg) > limits.maxComputeWorkGroupInvocations / groups
        || unsigned(sg) > limits.maxComputeWorkGroupSize[0] / groups
        || unsigned(groups) > info.max_compute_workgroup_subgroups()
        || tile.m <= 0 || tile.m % 4 || tile.n <= 0 || tile.n % 4 || 64 % tile.n
        || tile.k <= 0 || tile.k % 4 || k % tile.k || (k / tile.k) % tile.sg_k)
        return false;

    const uint64_t a_fragment = uint64_t(tile.m) * tile.k * 2;
    if (a_fragment > limits.maxComputeSharedMemorySize / (tile.sg_m * tile.wg_m * tile.sg_k))
        return false;
    const uint64_t a_bytes = a_fragment * tile.sg_m * tile.wg_m * tile.sg_k;
    const uint64_t out_bytes = uint64_t(tile.m) * tile.n * groups * 4 * (gate ? 2 : 1);
    const uint64_t b_bytes = uint64_t(tile.n) * tile.k * 2 * tile.sg_n * tile.wg_n * tile.sg_k * (gate ? 2 : 1);
    tile.direct_b = a_bytes + out_bytes + b_bytes > limits.maxComputeSharedMemorySize;
    const int columns = packed_columns(n, tile.n * tile.sg_n * tile.wg_n);
    const uint64_t elements = uint64_t(k) * columns * (gate ? 2 : 1);
    return out_bytes <= limits.maxComputeSharedMemorySize - a_bytes
        && columns && elements <= std::numeric_limits<int>::max() && elements * 2 <= limits.maxStorageBufferRange;
}

bool create_projection(Projection& projection, const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, bool gate, bool live)
{
    auto options = opt;
    options.vulkan_device_index = device->info.device_index();
    const auto& info = device->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    CooperativeTile tile;
    const auto compile = [&](const char* shader, int lx, int ly, int sg, int bm, int bn, WeightLayout layout,
                             const std::vector<ncnn::vk_specialization_type>& specs = {})
    {
        if (unsigned(lx) > limits.maxComputeWorkGroupSize[0] || unsigned(ly) > limits.maxComputeWorkGroupSize[1]
            || unsigned(lx * ly) > limits.maxComputeWorkGroupInvocations)
            return false;
        std::string source(shader);
        const auto version = source.find("#version 450\n");
        if (version == std::string::npos)
            return false;
        const bool full = full_subgroup(info, sg);
        if (sg && options.use_bf16_storage && !full)
            return false;
        std::string defines = std::string("#define H3FFN_GATE ") + (gate ? "1\n" : "0\n");
        defines += std::string("#define H3FFN_LORA ") + (live ? "1\n" : "0\n");
        defines += "#define H3FFN_SUBGROUP_SIZE " + std::to_string(sg) + "\n";
        defines += std::string("#define H3FFN_FULL_SUBGROUP ") + (full ? "1\n" : "0\n");
        if (layout == WeightLayout::Cooperative && tile.direct_b)
            defines += "#define H3FFN_DIRECT_B 1\n";
        source.insert(version + std::strlen("#version 450\n"), defines);
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(source.c_str(), options, spirv) || spirv.empty())
            return false;
        auto pipeline = std::make_unique<ncnn::Pipeline>(device);
        pipeline->set_local_size_xyz(lx, ly, 1);
        if (sg)
            pipeline->set_subgroup_size(sg);
        if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
            || pipeline->shader_info().binding_count != (live ? 5 : 3)
            || pipeline->shader_info().push_constant_count != (live ? 9 : 7))
            return false;
        projection.pipeline = std::move(pipeline);
        projection.tile_m = bm;
        projection.tile_n = bn;
        projection.layout = layout;
        projection.fragment_n = specs.empty() ? 0 : specs[1].u32;
        projection.fragment_k = specs.empty() ? 0 : specs[2].u32;
        return true;
    };
    if (cooperative_tile(tile, device, opt, rows, k, n, gate))
    {
        std::vector<ncnn::vk_specialization_type> specs(9);
        specs[0].u32 = tile.m;
        specs[1].u32 = tile.n;
        specs[2].u32 = tile.k;
        specs[3].u32 = tile.subgroup_size;
        specs[4].u32 = tile.sg_m;
        specs[5].u32 = tile.sg_n;
        specs[6].u32 = tile.sg_k;
        specs[7].u32 = tile.wg_m;
        specs[8].u32 = tile.wg_n;
        if (compile(ffn_cm_shader, tile.subgroup_size * tile.wg_m * tile.wg_n, 1, tile.subgroup_size,
            tile.m * tile.sg_m * tile.wg_m, tile.n * tile.sg_n * tile.wg_n, WeightLayout::Cooperative, specs))
            return true;
    }
    if (options.use_shader_local_memory && limits.maxComputeSharedMemorySize >= (gate ? 3u : 2u) * 8 * 33 * 8
        && compile(ffn_shader, 8, 8, 0, 32, 32, WeightLayout::Channels4))
        return true;
    options.use_shader_local_memory = false;
    const auto required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const int sg = info.subgroup_size();
    const bool shuffle = info.vendor_id() != 0x5143 || info.queryMaintenance4Features().maintenance4;
    if (options.use_subgroup_ops && shuffle && (sg == 32 || sg == 64)
        && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
        && (info.support_subgroup_ops() & required) == required && compile(ffn_sg_shader, sg, 1, sg, 32, sg / 2, WeightLayout::Channels4))
        return true;
    return compile(ffn_shader, 8, 8, 0, 32, 32, WeightLayout::Transposed);
}

struct Weight
{
    ncnn::Mat host;
    ncnn::VkMat device;
    int packed_columns = 0;
    int fragment_n = 0, fragment_k = 0;
    WeightLayout layout = WeightLayout::Rows;
};

bool load_weight(Weight& weight, const ncnn::ModelBin& mb, int k, int n)
{
    if (k <= 0 || n <= 0 || uint64_t(k) * n > std::numeric_limits<int>::max())
        return false;
    const auto source = mb.load(k * n, 0);
    if (source.empty() || source.elembits() != 32)
        return false;
    weight.layout = WeightLayout::Rows;
    ncnn::cast_float32_to_bfloat16(source, weight.host);
    return !weight.host.empty();
}

bool prepare_weight(Weight& weight, const Projection& projection, int k, int n, int padded_n, bool gate, int threads)
{
    const int halves = gate ? 2 : 1;
    if (k <= 0 || n <= 0 || padded_n < n || padded_n % 4)
        return false;
    if (projection.layout == WeightLayout::Cooperative)
    {
        const int fn = projection.fragment_n, fk = projection.fragment_k;
        if (fn <= 0 || fn > 64 || 64 % fn || fk <= 0 || k % fk
            || projection.tile_n != fn * CooperativeTile::sg_n * CooperativeTile::wg_n)
            return false;
        padded_n = packed_columns(padded_n, projection.tile_n);
    }
    const uint64_t elements = uint64_t(halves) * k * padded_n;
    if (!padded_n || elements > std::numeric_limits<int>::max())
        return false;
    if (weight.layout != WeightLayout::Rows)
        return weight.layout == projection.layout && weight.fragment_n == projection.fragment_n
            && weight.fragment_k == projection.fragment_k && weight.packed_columns == padded_n;
    if (weight.host.w != halves * k * n)
        return false;
    ncnn::Mat packed(halves * k * padded_n, size_t(2u));
    if (packed.empty())
        return false;
    const unsigned short* src = weight.host;
    unsigned short* dst = packed;
    if (projection.layout == WeightLayout::Cooperative)
    {
        const int fn = projection.fragment_n, fk = projection.fragment_k;
        const int bn = projection.tile_n;
        // Pack one N workgroup per panel, with up and gate adjacent at each K step.
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
        for (int col = 0; col < padded_n; col += bn)
        {
            auto* panel = dst + size_t(col) * k * halves;
            for (int kb = 0; kb < k; kb += fk)
                for (int half = 0; half < halves; half++)
                    for (int nb = 0; nb < bn; nb += fn)
                        for (int i = 0; i < fk; i++)
                            for (int j = 0; j < fn; j++)
                            {
                                const int out = col + nb + j;
                                *panel++ = out < n ? src[size_t(half * n + out) * k + kb + i] : 0;
                            }
        }
    }
    else
    {
        for (int half = 0; half < halves; half++)
        {
            const unsigned short* bank = src + size_t(half) * n * k;
            auto* out = dst + size_t(half) * padded_n * k;
            const auto pack4 = [&](int col, int kb, int end, unsigned short* row, int stride)
            {
                if (col + 4 <= n)
                {
                    const unsigned short* in = bank + size_t(col) * k;
                    for (int i = kb; i < end; i++)
                        for (int j = 0; j < 4; j++)
                            row[size_t(i - kb) * stride + j] = in[size_t(j) * k + i];
                }
                else
                {
                    for (int i = kb; i < end; i++)
                        for (int j = 0; j < 4; j++)
                            row[size_t(i - kb) * stride + j] = col + j < n ? bank[size_t(col + j) * k + i] : 0;
                }
            };
            if (projection.layout == WeightLayout::Channels4)
            {
                // Shared and subgroup kernels read four channels per K position.
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
                for (int col = 0; col < padded_n; col += 4)
                    pack4(col, 0, k, out + size_t(col) * k, 4);
            }
            else
            {
                // Transpose in cache-sized blocks for the direct shader's contiguous N loads.
                constexpr int block = 128;
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
                for (int kb = 0; kb < k; kb += block)
                    for (int nb = 0; nb < padded_n; nb += block)
                        for (int col = nb; col < std::min(nb + block, padded_n); col += 4)
                            pack4(col, kb, std::min(kb + block, k), out + size_t(kb) * padded_n + col, padded_n);
            }
        }
    }
    weight.layout = projection.layout;
    weight.fragment_n = projection.fragment_n;
    weight.fragment_k = projection.fragment_k;
    weight.packed_columns = padded_n;
    weight.host = packed;
    return true;
}

// The live epilogue reads four consecutive rank coefficients of a channel.
bool pad_adapter_rows(Weight& weight, int rank, int channels)
{
    const int stride = (rank + 3) / 4 * 4;
    if (uint64_t(stride) * channels > std::numeric_limits<int>::max())
        return false;
    if (weight.host.w == stride * channels)
        return true;
    if (weight.host.w != rank * channels)
        return false;
    ncnn::Mat packed(stride * channels, size_t(2u));
    if (packed.empty())
        return false;
    const unsigned short* src = weight.host;
    unsigned short* dst = packed;
    for (int i = 0; i < channels; i++)
    {
        std::copy_n(src + size_t(i) * rank, rank, dst);
        std::fill_n(dst + rank, stride - rank, 0);
        dst += stride;
    }
    weight.host = packed;
    return true;
}

// Keep the allocation alive and bind only the addressed rows of this matrix.
ncnn::VkMat row_view(const ncnn::VkMat& matrix, int first, int count)
{
    auto view = matrix;
    view.offset += size_t(first / matrix.elempack) * matrix.w * matrix.elemsize;
    view.h = count / matrix.elempack;
    view.cstep = size_t(view.w) * view.h;
    view.nstep = view.cstep;
    return view;
}

struct FFNWeights
{
    Weight base, low, high;
    int rank = 0;
    float scale = 1.f;
};

class H3FFN : public ncnn::Layer
{
public:
    H3FFN()
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        width_ = pd.get(0, 0);
        hidden_ = pd.get(1, 0);
        tile_rows_ = pd.get(2, 1024);
        up_.rank = pd.get(3, 0);
        down_.rank = pd.get(4, 0);
        up_.scale = pd.get(5, 1.f);
        down_.scale = pd.get(6, 1.f);
        keep_ = pd.get(7, 3);
        const int imax = std::numeric_limits<int>::max();
        if (width_ <= 0 || hidden_ <= 0 || width_ % 4 || hidden_ % 4 || uint64_t(width_) * hidden_ * 2 > imax
            || tile_rows_ < 4 || keep_ < 0 || keep_ > 3)
            return -1;
        for (const auto* weights : { &up_, &down_ })
            if (weights->rank < 0 || weights->rank > imax - 3 || !std::isfinite(weights->scale))
                return -1;
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        const auto load = [&](FFNWeights& weights, int k, int n)
        {
            const int rank = weights.rank;
            return load_weight(weights.base, mb, k, n)
                && (!rank || (load_weight(weights.low, mb, k, rank)
                    && load_weight(weights.high, mb, rank, n)));
        };
        return load(up_, width_, 2 * hidden_) && load(down_, hidden_, width_) ? 0 : -100;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if ((!opt.use_bf16_packed && !opt.use_bf16_storage) || opt.use_fp16_packed || opt.use_fp16_storage
            || opt.use_fp16_arithmetic)
            return -1;
        if (!create_projection(gate_, vkdev, opt, tile_rows_, width_, hidden_, true, up_.rank != 0)
            || !create_projection(output_, vkdev, opt, tile_rows_, hidden_, width_, false, down_.rank != 0))
            return -1;
        const int threads = std::clamp(opt.num_threads, 1, 8);
        for (int i = 0; i < 2; i++)
        {
            auto& weights = i ? down_ : up_;
            const int k = i ? hidden_ : width_;
            const int n = i ? width_ : hidden_;
            if (!prepare_weight(weights.base, i ? output_ : gate_, k, n, n, i == 0, threads))
                return -100;
            if (weights.rank)
            {
                const int padded_rank = (weights.rank + 3) / 4 * 4;
                if (!create_projection(low_[i], vkdev, opt, tile_rows_, k, padded_rank, false, false))
                    return -1;
                if (!prepare_weight(weights.low, low_[i], k, weights.rank, padded_rank, false, threads)
                    || !pad_adapter_rows(weights.high, weights.rank, i ? width_ : 2 * hidden_))
                    return -100;
            }
        }
        return 0;
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        gate_.pipeline.reset();
        output_.pipeline.reset();
        for (auto& p : low_)
            p.pipeline.reset();
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        const auto limit = vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange;
        for (auto* group : { &up_, &down_ })
        {
            Weight* weights[] = { &group->base, &group->low, &group->high };
            for (int j = 0; j < (group->rank ? 3 : 1); j++)
            {
                auto& weight = *weights[j];
                if (weight.host.empty() || weight.host.total() * weight.host.elemsize > limit)
                    return -1;
                cmd.record_upload(weight.host, weight.device, opt);
                if (weight.device.empty() || weight.device.elembits() != 16)
                    return -100;
                if (opt.lightmode)
                    weight.host.release();
            }
        }
        return 0;
    }

    int forward(const ncnn::VkMat& x, ncnn::VkMat& result, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (x.empty() || x.dims != 2 || x.w != width_ || x.n != 1 || (x.elempack != 1 && x.elempack != 4)
            || x.elembits() != 16 || x.h <= 0 || x.h > std::numeric_limits<int>::max() / x.elempack)
            return -1;
        const int rows = x.h * x.elempack;
        const int pack = rows % 4 == 0 ? 4 : 1;
        const int max_rank = (std::max(up_.rank, down_.rank) + 3) / 4 * 4;
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        const uint64_t max_width = std::max({ width_, hidden_, max_rank });
        const int tile = ffn_tile_rows(rows, tile_rows_, max_width, limits.maxStorageBufferRange);
        if (tile <= 0)
            return -1;
        ncnn::VkMat y(width_, rows / pack, size_t(2 * pack), pack, opt.blob_vkallocator);
        ncnn::VkMat h(hidden_, tile, size_t(2u), 1, opt.workspace_vkallocator);
        ncnn::VkMat low;
        if (max_rank)
            low.create(max_rank, tile, size_t(2u), 1, opt.workspace_vkallocator);
        if (y.empty() || h.empty() || (max_rank && low.empty()))
            return -100;

        // A deferred binding is uploaded on every dispatch. Clone it once for
        // this forward when multiple row tiles and the memory plan justify it.
        auto workspace = opt;
        workspace.blob_vkallocator = opt.workspace_vkallocator;
        ncnn::VkMat weights[2][3];
        for (int i = 0; i < 2; i++)
        {
            const auto& group = i ? down_ : up_;
            const Weight* source[] = { &group.base, &group.low, &group.high };
            for (int j = 0; j < (group.rank ? 3 : 1); j++)
            {
                const auto& src = source[j]->device;
                if (src.empty())
                    return -1;
                if (tile < rows && (keep_ & (1 << i)) && src.data->storage_type != 0)
                    cmd.record_clone(src, weights[i][j], workspace);
                else
                    weights[i][j] = src;
                if (weights[i][j].empty())
                    return -100;
            }
        }

        for (int first = 0; first < rows;)
        {
            const int count = std::min(tile, rows - first);
            const int hp = count % 4 == 0 ? 4 : 1;
            const auto input = row_view(x, first, count);
            const auto output = row_view(y, first, count);
            for (int i = 0; i < 2; i++)
            {
                const auto& src = i ? h : input;
                const auto& dst = i ? output : h;
                const auto& group = i ? down_ : up_;
                const int k = i ? hidden_ : width_;
                const int n = i ? width_ : hidden_;
                const int in_pack = i ? hp : x.elempack;
                if (group.rank && !dispatch(low_[i], { src, weights[i][1], low }, k,
                    (group.rank + 3) / 4 * 4, count, in_pack, 1, 0, 1.f, cmd))
                    return -1;
                std::vector<ncnn::VkMat> bindings = { src, weights[i][0], dst };
                if (group.rank)
                {
                    bindings.push_back(low);
                    bindings.push_back(weights[i][2]);
                }
                if (!dispatch(i ? output_ : gate_, bindings, k, n, count, in_pack, i ? pack : hp,
                    group.rank, group.scale, cmd))
                    return -1;
            }
            first += count;
        }
        result = y;
        return 0;
    }

private:
    bool dispatch(const Projection& projection, const std::vector<ncnn::VkMat>& bindings, int k, int n,
        int rows, int in_pack, int out_pack, int rank, float scale, ncnn::VkCompute& cmd) const
    {
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        for (const auto& buffer : bindings)
            if (buffer.buffer_capacity() > limits.maxStorageBufferRange
                || buffer.buffer_offset() % limits.minStorageBufferOffsetAlignment)
                return false;
        const int gx = (n - 1) / projection.tile_n + 1;
        const int gy = (rows - 1) / projection.tile_m + 1;
        if (unsigned(gx) > limits.maxComputeWorkGroupCount[0] || unsigned(gy) > limits.maxComputeWorkGroupCount[1]
            || uint64_t(gx) * projection.pipeline->local_size_x() > std::numeric_limits<int>::max()
            || uint64_t(gy) * projection.pipeline->local_size_y() > std::numeric_limits<int>::max())
            return false;
        ncnn::VkMat dispatcher;
        dispatcher.w = gx * projection.pipeline->local_size_x();
        dispatcher.h = gy * projection.pipeline->local_size_y();
        dispatcher.c = 1;
        std::vector<ncnn::vk_constant_type> constants(rank ? 9 : 7);
        constants[0].i = k;
        constants[1].i = n;
        constants[2].i = rows;
        constants[3].i = 0;
        constants[4].i = 0;
        constants[5].i = in_pack;
        constants[6].i = out_pack;
        if (rank)
        {
            constants[7].i = rank;
            constants[8].f = scale;
        }
        cmd.record_pipeline(projection.pipeline.get(), bindings, constants, dispatcher);
        return true;
    }

    int width_ = 0, hidden_ = 0, tile_rows_ = 0, keep_ = 0;
    FFNWeights up_, down_;
    Projection gate_, output_, low_[2];
};

ncnn::Layer* create_ffn(void*)
{
    return new H3FFN;
}
}

int ffn_weight_columns(const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, bool gate)
{
    CooperativeTile tile;
    return cooperative_tile(tile, device, opt, rows, k, n, gate)
        ? packed_columns(n, tile.n * tile.sg_n * tile.wg_n) : n;
}

bool register_h3ffn(ncnn::Net& net)
{
    return net.register_custom_layer("H3FFN", create_ffn) == 0;
}
}
