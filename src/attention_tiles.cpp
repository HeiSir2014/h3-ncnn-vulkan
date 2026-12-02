// SPDX-License-Identifier: Apache-2.0
#include "attention_tiles.h"
#include "h3attention_shaders.h"
#include "memory_budget.h"
#include "reference_kv.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <paramdict.h>
#include <pipeline.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>

namespace h3
{
AttentionKernels::AttentionKernels() = default;
AttentionKernels::~AttentionKernels() = default;

void create_attention_kernels(AttentionKernels& kernels, const ncnn::VulkanDevice* device)
{
    const auto& info = device->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    ncnn::Option opt;
    opt.vulkan_device_index = info.device_index();
    opt.use_vulkan_compute = true;
    opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = info.support_bf16_storage();
    opt.use_bf16_packed = info.support_bf16_packed();
    if (!opt.use_bf16_storage && !opt.use_bf16_packed)
        return;

    const auto compile = [&](const char* shader, int threads, int sg, int rows, std::initializer_list<int> values)
    {
        if (unsigned(threads) > limits.maxComputeWorkGroupInvocations || unsigned(threads) > limits.maxComputeWorkGroupSize[0]
            || limits.maxPerStageDescriptorStorageBuffers < 4 || limits.maxDescriptorSetStorageBuffers < 4
            || limits.maxPushConstantsSize < 4 * (13 + 6))
            return false;

        std::vector<ncnn::vk_specialization_type> specs(values.size());
        size_t index = 0;
        for (int value : values)
            specs[index++].u32 = value;
        for (int segmented = 0; segmented <= int(kernels.cache != nullptr); segmented++)
        {
            const uint32_t buffers = segmented ? 8 : 4;
            const uint32_t words = segmented ? 24 : 13;
            if (buffers > limits.maxPerStageDescriptorStorageBuffers || buffers > limits.maxDescriptorSetStorageBuffers
                || 4 * (words + 6) > limits.maxPushConstantsSize)
                break;
            std::string source(shader);
            if (segmented)
            {
                const auto version = source.find("#version 450\n");
                if (version == std::string::npos)
                    break;
                source.insert(version + sizeof("#version 450\n") - 1, "#define H3_SEGMENTED 1\n");
            }
            std::vector<uint32_t> spirv;
            if (ncnn::compile_spirv_module(source.c_str(), opt, spirv) || spirv.empty())
                break;
            auto pipeline = std::make_unique<ncnn::Pipeline>(device);
            if (sg)
                pipeline->set_subgroup_size(sg);
            pipeline->set_local_size_xyz(threads, 1, 1);
            if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
                || pipeline->shader_info().binding_count != int(buffers) || pipeline->shader_info().push_constant_count != int(words))
                break;
            (segmented ? kernels.segmented : kernels.contiguous) = std::move(pipeline);
        }
        if (!kernels.contiguous)
            return false;
        kernels.query_tile = rows;
        kernels.threads = threads;
        return true;
    };

    const uint32_t ops = info.support_subgroup_ops();
    const uint32_t reductions = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const uint32_t cm_ops = reductions | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if (opt.use_bf16_storage && info.support_bf16_cooperative_matrix() && info.support_VK_KHR_cooperative_matrix()
        && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
        && (ops & cm_ops) == cm_ops && info.vendor_id() != 0x5143)
    {
        int m = 0, n = 0, k = 0, sg = 0;
        info.get_optimal_cooperative_matrix_mnk(1024, 1024, 1024, VK_COMPONENT_TYPE_BFLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, m, n, k, sg);
        if (m > 0 && n >= 8 && !(n % 8) && n == k && sg >= n && !(kDiTHeadWidth % n) && kDiTHeadWidth / n <= 8)
        {
            int sm = 2, wm = 2, pn = std::min(4, sg / n);
            for (;;)
            {
                const int rows = m * sm * wm;
                // Keep all 128 features of Q in shared memory during the key scan.
                const size_t shared = 2ull * rows * kDiTHeadWidth + 16ull * pn * n * (k / 8)
                    + 4ull * rows * ((pn + 1) * n + 3);
                if (shared <= limits.maxComputeSharedMemorySize && unsigned(wm) <= info.max_compute_workgroup_subgroups()
                    && compile(attention_cm_shader, sg * wm, sg, rows, { m, n, k, sg, sm, wm, kDiTHeadWidth / n, pn }))
                {
                    // Native Flash with unpacked heads is faster with shared-memory score reductions.
                    const auto has_fragment_ops = [](const auto& f)
                    {
                        return f.cooperativeMatrixReductions && f.cooperativeMatrixPerElementOperations
                            && f.cooperativeMatrixConversions;
                    };
                    const bool fragment_ops = info.support_VK_EXT_cooperative_matrix_maintenance1()
                        ? has_fragment_ops(info.queryCooperativeMatrixMaintenance1Features())
                        : info.support_VK_NV_cooperative_matrix2() && info.queryMaintenance4Features().maintenance4
                            && has_fragment_ops(info.queryCooperativeMatrix2FeaturesNV());
                    kernels.prefer_native = !fragment_ops;
                    return;
                }
                if (pn > 1)
                    pn /= 2;
                else if (wm > 1)
                    wm = 1;
                else if (sm > 1)
                    sm = 1;
                else
                    break;
            }
        }
    }

    const int sg = info.subgroup_size();
    if (sg <= 0 || sg > 128 || (sg & (sg - 1)))
        return;
    const int threads = sg * 4;
    // The subgroup kernel reuses each K/V tile across 32 query rows.
    const size_t sg_shared = 16 * (32 + 32) * 5 + 4 * 32 * (33 + 3);
    const size_t portable_shared = 16 * (4 + 32) * 5 + 4 * 4 * (33 + 3) + threads * sizeof(float);
    const bool fixed = info.min_subgroup_size() == unsigned(sg) && info.max_subgroup_size() == unsigned(sg);
    const bool can_set = info.support_subgroup_size_control()
        && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    if ((fixed || can_set) && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
        && (ops & reductions) == reductions && sg_shared <= limits.maxComputeSharedMemorySize
        && info.max_compute_workgroup_subgroups() >= 4
        && compile(attention_sg_shader, threads, sg, 32, {32, 32, 32, sg, 4, 4}))
        return;
    if (portable_shared <= limits.maxComputeSharedMemorySize)
        compile(attention_shader, threads, 0, 4, {4, 32, 32, sg, 4, 4});
}

bool direct_attention_plane(uint64_t width, uint64_t heads, uint64_t batch, size_t scalar_bytes, unsigned pack)
{
    return width == kDiTHeadWidth && heads == kDiTHeads && batch == 1 && scalar_bytes == 2 && (pack == 1 || pack == 4);
}

AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed)
{
    constexpr int max_rows = 1024;
    constexpr int group_heads = 8;
    // Flash streams K/V inside each workgroup. All query tiles can run in one dispatch.
    int rows = flash ? queries : std::min(queries, max_rows);
    // Unpack a group of Q/K/V heads once and reuse it across all query tiles.
    if (packed && (queries > max_rows || keys > max_rows))
        heads = std::min(group_heads, heads);
    if (!flash)
    {
        // The cross-attention pipeline allocates scores for every key in the tile.
        // Round up one row for ncnn's 16-byte channel alignment.
        const uint64_t score_budget = 128 * kMiB;
        const uint64_t row_bytes = (uint64_t(keys) * scalar_bytes + 15) / 16 * 16;
        const uint64_t head_rows = score_budget / row_bytes;
        if (uint64_t(rows) * heads > head_rows)
        {
            heads = static_cast<int>(std::clamp<uint64_t>(head_rows, 1, std::min(group_heads, heads)));
            if (packed)
                heads = std::max(4, heads / 4 * 4);
            rows = static_cast<int>(std::clamp<uint64_t>(head_rows / heads, 1, rows));
            if (rows >= 16)
                rows = rows / 16 * 16;
        }
    }
    return { rows, heads };
}

namespace
{
// Preserve the distance between heads and end the descriptor at the last visible row.
ncnn::VkMat attention_view(const ncnn::VkMat& tensor, int head, int heads, int row, int rows)
{
    ncnn::VkMat view = tensor;
    view.offset += (size_t(head / tensor.elempack) * tensor.cstep + size_t(row) * tensor.w) * tensor.elemsize;
    view.h = rows;
    view.c = heads / tensor.elempack;
    view.nstep = size_t(view.c - 1) * tensor.cstep + size_t(rows) * tensor.w;
    return view;
}

// Rebase a head view at an aligned descriptor offset. The shader adds the
// remaining prefix in 16-byte units. Strides still refer to the original tensor.
bool attention_binding(const ncnn::VkMat& src, int head, int count, int row, int rows, size_t alignment, uint64_t limit,
    ncnn::VkMat& view, uint32_t& base)
{
    const size_t pack = src.elempack;
    if (size_t(head) % pack || size_t(count) % pack || src.cstep > INT_MAX
        || src.cstep < uint64_t(src.w) * src.h || (src.cstep * src.elemsize) % 16)
        return false;
    const uint64_t first = (uint64_t(head / pack) * src.cstep + uint64_t(row) * src.w) * src.elemsize;
    const uint64_t bytes = ((count / pack - 1) * uint64_t(src.cstep) + uint64_t(rows) * src.w) * src.elemsize;
    if (src.offset > src.data->capacity || first > src.data->capacity - src.offset
        || bytes > src.data->capacity - src.offset - first)
        return false;
    const size_t offset = src.offset + size_t(first);
    const size_t prefix = (src.data->offset + offset) % alignment;
    if (offset < prefix || prefix % 16 || bytes + prefix > limit)
        return false;
    view = src;
    view.offset = offset - prefix;
    view.h = rows;
    view.c = count / pack;
    view.nstep = size_t(bytes + prefix) / src.elemsize;
    base = uint32_t(prefix / 16);
    return true;
}

int direct_attention(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const ncnn::VkMat& q, const ReferenceKVInputs& kv, ncnn::VkMat& output, ncnn::VkCompute& cmd,
    const ncnn::Option& opt, float scale)
{
    const bool segmented = kv.rows.prefix != 0;
    const int keys = kv.rows.prefix + kv.rows.video + kv.rows.cached_audio + kv.rows.audio;
    output.create(kDiTHeadWidth, q.h, kDiTHeads, size_t(2), 1, opt.blob_vkallocator);
    if (output.empty())
        return -100;

    const auto& limits = device->info.physicalDeviceProperties().limits;

    const ncnn::VkMat* planes[] = { &q, &kv.active[0], &kv.active[1], &output,
        &kv.prefix[0], &kv.prefix[1], &kv.reference_audio[0], &kv.reference_audio[1] };
    const size_t count_bindings = segmented ? 8 : 4;
    const size_t base_index = segmented ? 16 : 9;
    std::vector<ncnn::VkMat> bindings(count_bindings);
    std::vector<ncnn::vk_constant_type> constants(base_index + count_bindings);
    constants[0].f = scale;
    constants[1].i = q.h;
    constants[2].i = keys;
    constants[8].u32 = 0;
    if (segmented)
    {
        constants[9].i = kv.rows.prefix;
        constants[10].i = kv.rows.video;
        constants[11].i = kv.rows.cached_audio;
    }
    int pack = 1;
    for (size_t i = 0; i < count_bindings; i++)
    {
        if (planes[i]->empty())
            continue;
        pack = std::max(pack, planes[i]->elempack);
        if (planes[i]->elempack == 4)
            constants[8].u32 |= 1u << (i < 3 ? i : i - 1);
        constants[i < 4 ? 4 + i : 8 + i].i = int(planes[i]->cstep);
    }
    // Very long single dispatches can reset a display GPU. Keep all keys and
    // prefer complete query planes, then split query rows if one packed plane
    // exceeds the work of an approximately 8K-by-8K, 56-head forward.
    constexpr uint64_t max_pairs = uint64_t(1) << 32;
    const uint64_t pairs = uint64_t(q.h) * keys;
    const int head_limit = std::max(pack, int(std::min<uint64_t>(kDiTHeads, max_pairs / pairs)) / pack * pack);
    for (int head = 0; head < kDiTHeads;)
    {
        int count = std::min(head_limit, kDiTHeads - head);
        const uint64_t group_rows = std::min<uint64_t>(max_pairs / (uint64_t(count) * keys),
            uint64_t(INT_MAX / kernels.threads) * kernels.query_tile);
        int row_limit = int(std::min<uint64_t>(q.h, std::max<uint64_t>(1, group_rows)));
        if (row_limit < q.h && row_limit >= kernels.query_tile)
            row_limit = row_limit / kernels.query_tile * kernels.query_tile;
        for (int row = 0; row < q.h;)
        {
            const int rows = std::min(q.h - row, row_limit);
            for (; count >= pack; count -= pack)
            {
                bool valid = true;
                for (size_t i = 0; i < bindings.size(); i++)
                {
                    // ncnn binds its dummy buffer when the reference audio is empty.
                    if (planes[i]->empty())
                        continue;
                    const bool query_plane = i == 0 || i == 3;
                    if (!attention_binding(*planes[i], head, count, query_plane ? row : 0,
                        query_plane ? rows : planes[i]->h, size_t(limits.minStorageBufferOffsetAlignment),
                        limits.maxStorageBufferRange, bindings[i], constants[base_index + i].u32))
                    {
                        valid = false;
                        break;
                    }
                }
                if (valid)
                    break;
                // A later query slice must use the same heads as its first slice.
                if (row)
                    return -1;
            }
            if (count < pack)
                return -1;
            constants[1].i = rows;
            constants[3].i = count;
            ncnn::VkMat dispatcher;
            dispatcher.w = int((uint64_t(rows) + kernels.query_tile - 1) / kernels.query_tile * kernels.threads);
            dispatcher.h = 1;
            dispatcher.c = count;
            cmd.record_pipeline(segmented ? kernels.segmented.get() : kernels.contiguous.get(), bindings, constants, dispatcher);
            row += rows;
            if ((row < q.h || head + count < kDiTHeads) && (cmd.submit_and_wait() || cmd.reset()))
                return -1;
        }
        head += count;
    }
    return 0;
}

class AttentionTiles : public ncnn::Layer
{
public:
    explicit AttentionTiles(AttentionKernels* kernels)
        : kernels_(kernels), sdpa_(ncnn::create_layer_vulkan("SDPA"))
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& params) override
    {
        block_ = params.get(19, -1);
        if (block_ < -1 || block_ >= kDiTBlocks || (block_ >= 0 && (!kernels_ || !kernels_->cache || !kernels_->segmented)))
            return -1;
        scale_ = params.get(6, 0.f);
        if (scale_ == 0.f)
            scale_ = 1.f / std::sqrt(float(kDiTHeadWidth));
        return sdpa_ ? sdpa_->load_param(params) : -1;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (block_ >= 0)
        {
            crop_.reset(ncnn::create_layer_vulkan("Crop"));
            if (!crop_)
                return -1;
            crop_->vkdev = vkdev;
            ncnn::ParamDict params;
            params.set(3, kDiTHeadWidth);
            params.set(4, -233);
            params.set(5, kDiTHeads);
            if (crop_->load_param(params) || crop_->create_pipeline(opt))
                return -1;
        }
        sdpa_->vkdev = vkdev;
        const bool bf16 = opt.use_bf16_storage || opt.use_bf16_packed;
        flash_attention_ = flash_attention_output_limit(vkdev, bf16) >= kDiTHeadWidth;
        return sdpa_->create_pipeline(opt);
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        if (crop_)
            crop_->destroy_pipeline(opt);
        return sdpa_ ? sdpa_->destroy_pipeline(opt) : 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.size() != 3 || out.size() != 1)
            return -1;
        const auto& q = in[0];
        const auto& k = in[1];
        const auto& v = in[2];
        for (const auto& tensor : in)
            if (tensor.empty() || tensor.dims != 3 || tensor.n != 1 || tensor.h <= 0 || tensor.c <= 0)
                return -1;
        if (k.h != v.h)
            return -1;
        if (kernels_ && kernels_->contiguous && (opt.use_bf16_storage || opt.use_bf16_packed)
            && std::all_of(in.begin(), in.end(), [](const ncnn::VkMat& x)
            {
                return direct_attention_plane(x.w, uint64_t(x.c) * x.elempack, x.n, x.elemsize / x.elempack, x.elempack);
            }))
        {
            ReferenceKVInputs kv;
            if (block_ >= 0)
            {
                const int ret = kernels_->cache->prepare(block_, k, v, kv, *crop_, cmd, opt);
                if (ret)
                    return ret;
            }
            else
            {
                kv.rows.video = k.h;
                kv.active = { k, v };
            }
            return direct_attention(*kernels_, vkdev, q, kv, out[0], cmd, opt, scale_);
        }
        if (block_ >= 0)
            return -1;

        const int heads = q.c * q.elempack;
        const size_t scalar = q.elemsize / q.elempack;
        const bool packed = q.elempack != 1 || k.elempack != 1 || v.elempack != 1;
        AttentionTile tile { q.h, heads };
        if (q.w == kDiTHeadWidth && k.w == kDiTHeadWidth && v.w == kDiTHeadWidth && k.c * k.elempack == heads
            && v.c * v.elempack == heads && (q.elempack == 1 || q.elempack == 4) && (k.elempack == 1 || k.elempack == 4)
            && (v.elempack == 1 || v.elempack == 4))
            tile = attention_tile(q.h, k.h, heads, scalar, flash_attention_, packed);

        auto workspace = opt;
        workspace.blob_vkallocator = opt.workspace_vkallocator;
        auto unpack = [&](const ncnn::VkMat& src)
        {
            if (src.elempack == 1)
                return src;
            ncnn::VkMat result;
            vkdev->convert_packing(src, result, 1, cmd, workspace);
            return result;
        };

        if (tile.rows == q.h && tile.heads == heads)
        {
            std::vector<ncnn::VkMat> inputs(in.size());
            for (size_t i = 0; i < in.size(); i++)
            {
                inputs[i] = unpack(in[i]);
                if (inputs[i].empty())
                    return -100;
            }
            return sdpa_->forward(inputs, out, cmd, opt);
        }

        out[0].create(v.w, q.h, heads, scalar, opt.blob_vkallocator);
        if (out[0].empty())
            return -100;
        for (int head = 0; head < heads;)
        {
            const int count = std::min(tile.heads, heads - head);
            // Unpack complete head planes. The row views below keep their original stride.
            const auto queries = unpack(attention_view(q, head, count, 0, q.h));
            std::vector<ncnn::VkMat> inputs(3), output(1);
            inputs[1] = unpack(attention_view(k, head, count, 0, k.h));
            inputs[2] = unpack(attention_view(v, head, count, 0, v.h));
            if (queries.empty() || inputs[1].empty() || inputs[2].empty())
                return -100;
            for (int row = 0; row < q.h;)
            {
                const int rows = std::min(tile.rows, q.h - row);
                inputs[0] = attention_view(queries, 0, count, row, rows);
                // SDPA writes directly to the strided rows of the final output.
                output[0] = attention_view(out[0], head, count, row, rows);
                const int ret = sdpa_->forward(inputs, output, cmd, opt);
                if (ret != 0)
                    return ret;
                if (output[0].data != out[0].data)
                    return -100;
                row += rows;
                // Flash attention has no per-query scratch. Submit at group boundaries
                // to release the unpacked heads, or per query tile to recycle scores.
                const bool flush = row == q.h ? head + count < heads : !flash_attention_;
                if (flush && (cmd.submit_and_wait() || cmd.reset()))
                    return -1;
            }
            head += count;
        }
        return 0;
    }

private:
    AttentionKernels* kernels_;
    std::unique_ptr<ncnn::Layer> sdpa_;
    std::unique_ptr<ncnn::Layer> crop_;
    int block_ = -1;
    float scale_ = 0.f;
    bool flash_attention_ = false;
};

ncnn::Layer* create_attention_tiles(void* kernels)
{
    return new AttentionTiles(static_cast<AttentionKernels*>(kernels));
}
}

bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels)
{
    return net.register_custom_layer("H3AttentionTiles", create_attention_tiles, nullptr, kernels) == 0;
}
}
