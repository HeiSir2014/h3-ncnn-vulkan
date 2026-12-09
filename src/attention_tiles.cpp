// SPDX-License-Identifier: Apache-2.0
#include "attention_tiles.h"
#include "attention_layout.h"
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
#include <array>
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

    const auto compile = [&](const char* shader, int threads, int sg, int rows, std::initializer_list<int> values, bool unpack = false)
    {
        if (unsigned(threads) > limits.maxComputeWorkGroupInvocations || unsigned(threads) > limits.maxComputeWorkGroupSize[0]
            || limits.maxPerStageDescriptorStorageBuffers < 4 || limits.maxDescriptorSetStorageBuffers < 4
            || limits.maxPushConstantsSize < 4 * (13 + 6))
            return false;

        auto& full = unpack ? kernels.unpacked : kernels.contiguous;
        auto& split = unpack ? kernels.unpacked_segmented : kernels.segmented;
        auto& full_sp = unpack ? kernels.unpacked_sparse : kernels.contiguous_sparse;
        auto& split_sp = unpack ? kernels.unpacked_segmented_sparse : kernels.segmented_sparse;
        const bool is_cm = (shader == attention_cm_pack1_shader || shader == attention_cm_shader);
        std::vector<ncnn::vk_specialization_type> specs(values.size());
        size_t index = 0;
        for (int value : values)
            specs[index++].u32 = value;
        for (int sparse = 0; sparse <= int(is_cm); sparse++)
        for (int segmented = 0; segmented <= int(kernels.cache != nullptr); segmented++)
        {
            const uint32_t buffers = segmented ? 8 : 4;
            const uint32_t words = (segmented ? 24 : 13) + (sparse ? 5 : 0);
            if (buffers > limits.maxPerStageDescriptorStorageBuffers || buffers > limits.maxDescriptorSetStorageBuffers
                || 4 * (words + 6) > limits.maxPushConstantsSize)
                break;
            std::string source(shader);
            std::string defines;
            if (segmented)
                defines += "#define H3_SEGMENTED 1\n";
            if (sparse)
                defines += "#define H3_SPARSE 1\n";
            if (const char* pv_skip = std::getenv("H3_PV_SKIP"))
            {
                const float threshold = std::strtof(pv_skip, nullptr);
                if (threshold > 0.f)
                {
                    char buf[96];
                    std::snprintf(buf, sizeof(buf), "#define H3_PV_SKIP 1\n#define H3_PV_SKIP_THRESHOLD %.8g\n", threshold);
                    defines += buf;
                }
            }
            if (!defines.empty())
            {
                const auto version = source.find("#version 450\n");
                if (version == std::string::npos)
                    break;
                source.insert(version + sizeof("#version 450\n") - 1, defines);
            }
            std::vector<uint32_t> spirv;
            if (ncnn::compile_spirv_module(source.c_str(), opt, spirv) || spirv.empty())
                break;
            auto pipeline = std::make_unique<ncnn::Pipeline>(device);
            if (sg)
                pipeline->set_subgroup_size(sg);
            pipeline->set_local_size_xyz(threads, 1, 1);
            if (pipeline->local_size_x() != unsigned(threads) || pipeline->local_size_y() != 1 || pipeline->local_size_z() != 1)
                break;
            if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
                || pipeline->shader_info().binding_count != int(buffers) || pipeline->shader_info().push_constant_count != int(words))
                break;
            if (sparse)
                (segmented ? split_sp : full_sp) = std::move(pipeline);
            else
                (segmented ? split : full) = std::move(pipeline);
        }
        if (!full)
            return false;
        if (!kernels.permute && !kernels.concat)
            create_attention_layout(kernels, device, opt);
        if (unpack)
        {
            kernels.unpacked_tile = rows;
            kernels.unpacked_threads = threads;
        }
        else
        {
            kernels.query_tile = rows;
            kernels.threads = threads;
        }
        return true;
    };

    const uint32_t ops = info.support_subgroup_ops();
    const uint32_t reductions = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if (opt.use_bf16_storage && info.support_VK_KHR_cooperative_matrix()
        && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
    {
        const auto native = flash_attention_tile(device, true);
        const int m = native.m, n = native.n, k = native.k, sg = native.subgroup, pn = native.key_tiles;
        if (pn && !(kDiTHeadWidth % n) && kDiTHeadWidth / n <= 8)
        {
            const auto fits = [&](size_t shared, int wm)
            {
                return shared <= limits.maxComputeSharedMemorySize && unsigned(wm) <= info.max_compute_workgroup_subgroups()
                    && unsigned(sg * wm) <= limits.maxComputeWorkGroupInvocations && unsigned(sg * wm) <= limits.maxComputeWorkGroupSize[0];
            };
            bool conversions = false, reductions = false;
            const auto fragment_features = [&](const auto& f)
            {
                conversions = f.cooperativeMatrixConversions;
                reductions = f.cooperativeMatrixReductions && f.cooperativeMatrixPerElementOperations;
            };
            if (info.support_VK_EXT_cooperative_matrix_maintenance1())
                fragment_features(info.queryCooperativeMatrixMaintenance1Features());
            else if (info.support_VK_NV_cooperative_matrix2() && info.queryMaintenance4Features().maintenance4)
                fragment_features(info.queryCooperativeMatrix2FeaturesNV());
            kernels.prefer_unpacked = !conversions || !reductions;
            // One query fragment per subgroup leaves more waves resident with head-major K/V.
            for (int groups = 2; groups >= 1; groups /= 2)
            {
                const int rows = m * groups;
                size_t shared = 16ull * (rows + pn * n) * (k / 8) + 4ull * rows * n;
                if (!conversions || !reductions)
                    shared += 4ull * rows * pn * n;
                if (!reductions)
                    shared += 12ull * rows;
                if (fits(shared, groups)
                    && compile(attention_cm_pack1_shader, sg * groups, sg, rows, { m, n, k, sg, 1, groups, kDiTHeadWidth / n, pn }, true))
                    break;
            }
            int sm = native.subgroup_m, wm = native.workgroup_m;
            for (;;)
            {
                const int rows = m * sm * wm;
                // The direct pack4 kernel keeps all 128 features of Q in shared memory.
                const size_t shared = 2ull * rows * kDiTHeadWidth + 16ull * pn * n * (k / 8)
                    + 4ull * rows * ((pn + 1) * n + 3);
                if (fits(shared, wm)
                    && compile(attention_cm_shader, sg * wm, sg, rows, { m, n, k, sg, sm, wm, kDiTHeadWidth / n, pn }))
                    return;
                if (wm > 1)
                    wm = 1;
                else if (sm > 1)
                    sm = 1;
                else
                    break;
            }
        }
    }

    const int sg = info.subgroup_size();
    const bool valid_sg = sg > 0 && sg <= 128 && !(sg & (sg - 1));
    // The subgroup kernel reuses each K/V tile across 32 query rows.
    const size_t sg_shared = 16 * (32 + 32) * 5 + 4 * 32 * (33 + 3);
    const bool fixed = info.min_subgroup_size() == unsigned(sg) && info.max_subgroup_size() == unsigned(sg);
    const bool can_set = info.support_subgroup_size_control()
        && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    if (valid_sg && (fixed || can_set) && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
        && (ops & reductions) == reductions && sg_shared <= limits.maxComputeSharedMemorySize
        && info.max_compute_workgroup_subgroups() >= 4
        && compile(attention_sg_shader, sg * 4, sg, 32, {32, 32, 32, sg, 4, 4}))
        return;
    // The shared reduction only needs a power-of-two row width. It can also
    // run on devices that report no compute subgroup size.
    int width = valid_sg ? sg : 32;
    const uint32_t max_threads = std::min(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0]);
    while (width > 1 && uint32_t(width * 4) > max_threads)
        width /= 2;
    const int threads = width * 4;
    for (int rows : {32, 4})
    {
        const size_t shared = 16 * (rows + 32) * 5 + 4 * rows * (33 + 3) + threads * sizeof(float);
        if (threads >= rows && shared <= limits.maxComputeSharedMemorySize
            && compile(attention_shader, threads, 0, rows, {rows, 32, 32, width, 4, 4}))
            return;
    }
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

bool attention_plane(const ncnn::VkMat& tensor, AttentionPlane& plane)
{
    if (!tensor.data || !tensor.data->buffer || tensor.dims != 3 || tensor.n != 1 || tensor.w != kDiTHeadWidth
        || (tensor.elempack != 1 && tensor.elempack != 4) || tensor.elemsize != size_t(2 * tensor.elempack))
        return false;
    plane = { tensor.h, tensor.c, tensor.elempack, tensor.cstep, tensor.nstep,
        tensor.data->offset, tensor.offset, tensor.data->capacity };
    return true;
}

struct AttentionBinding
{
    uint64_t offset, bytes;
    uint32_t base;
    int rows;
};

// End the aligned descriptor at the final visible row, retaining padding between heads.
bool attention_binding(const AttentionPlane& src, int head, int count, int row, int rows,
    const AttentionDispatchLimits& limits, AttentionBinding& binding)
{
    const int pack = src.pack;
    if (!limits.alignment || (limits.alignment & (limits.alignment - 1)) || (pack != 1 && pack != 4) || src.rows <= 0 || src.channels <= 0 || head < 0 || count <= 0
        || head % pack || count % pack || head / pack > src.channels || count / pack > src.channels - head / pack
        || row < 0 || rows <= 0 || row > src.rows || rows > src.rows - row || src.cstep > INT_MAX)
        return false;

    const uint64_t elemsize = 2 * pack;
    const uint64_t plane = uint64_t(kDiTHeadWidth) * src.rows;
    const uint64_t stride = src.cstep * elemsize;
    if (src.cstep < plane || stride % 16 || src.nstep < uint64_t(src.channels - 1) * src.cstep + plane
        || src.offset > src.capacity || src.nstep > (src.capacity - src.offset) / elemsize
        || src.buffer_offset > SIZE_MAX || src.capacity > SIZE_MAX - src.buffer_offset)
        return false;

    const uint64_t row_bytes = kDiTHeadWidth * elemsize;
    const uint64_t offset = src.offset + (head / pack) * stride + row * row_bytes;
    const uint64_t absolute = src.buffer_offset + offset;
    const uint64_t prefix = absolute % limits.alignment;
    const uint64_t gap = uint64_t(count / pack - 1) * stride;
    if (absolute % 16 || offset < prefix || prefix / 16 > UINT32_MAX || prefix > limits.range || gap > limits.range - prefix)
        return false;

    const int visible = int(std::min<uint64_t>(rows, (limits.range - prefix - gap) / row_bytes));
    if (!visible)
        return false;
    binding = { offset - prefix, prefix + gap + visible * row_bytes, uint32_t(prefix / 16), visible };
    return true;
}

// Bound work per submission for display drivers in addition to Vulkan grid and descriptor limits.
constexpr uint64_t attention_max_pairs = uint64_t(1) << 32;

int attention_window(const std::vector<AttentionPlane>& planes, int keys, const AttentionDispatchLimits& limits,
    int head, int count, int row, std::array<AttentionBinding, 8>& bindings)
{
    const uint64_t max_groups = std::min<uint64_t>(limits.max_x, INT_MAX / limits.threads);
    const uint64_t group_rows = std::min(attention_max_pairs / (uint64_t(count) * keys), max_groups * limits.tile);
    int rows = int(std::min<uint64_t>(planes[0].rows - row, std::max<uint64_t>(1, group_rows)));
    for (size_t i = 0; i < planes.size(); i++)
    {
        if (!planes[i].rows)
            continue;
        const bool query_plane = i == 0 || i == 3;
        if (!attention_binding(planes[i], head, count, query_plane ? row : 0, query_plane ? rows : planes[i].rows,
                limits, bindings[i]))
            return 0;
        if (query_plane)
            rows = bindings[i].rows;
        else if (bindings[i].rows != planes[i].rows)
            return 0;
    }
    if (rows < planes[0].rows - row && rows >= limits.tile)
        rows = rows / limits.tile * limits.tile;
    for (size_t i : { size_t(0), size_t(3) })
    {
        bindings[i].bytes -= uint64_t(bindings[i].rows - rows) * kDiTHeadWidth * 2 * planes[i].pack;
        bindings[i].rows = rows;
    }
    return rows;
}
}

AttentionDispatchLimits attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int unpack_heads)
{
    const auto& limits = device->info.physicalDeviceProperties().limits;
    return { limits.minStorageBufferOffsetAlignment, limits.maxStorageBufferRange, limits.maxComputeWorkGroupCount[0],
        limits.maxComputeWorkGroupCount[1] ? limits.maxComputeWorkGroupCount[2] : 0,
        unpack_heads ? kernels.unpacked_tile : kernels.query_tile, unpack_heads ? kernels.unpacked_threads : kernels.threads, unpack_heads, kernels.pack_keys_values() };
}

bool attention_head_groups(const std::vector<AttentionPlane>& planes, int keys, const AttentionDispatchLimits& limits,
    std::vector<int>& head_counts)
{
    head_counts.clear();
    if ((planes.size() != 4 && planes.size() != 8) || keys <= 0 || planes[0].rows <= 0
        || planes[1].rows <= 0 || planes[1].rows != planes[2].rows || planes[0].rows != planes[3].rows || planes[3].pack != 1
        || (planes.size() == 4 && keys != planes[1].rows)
        || (planes.size() == 8 && (planes[4].rows < 0 || planes[6].rows < 0 || planes[4].rows != planes[5].rows
            || planes[6].rows != planes[7].rows || keys < int64_t(planes[4].rows) + planes[6].rows
            || keys > int64_t(planes[4].rows) + planes[6].rows + planes[1].rows))
        || !limits.alignment || (limits.alignment & (limits.alignment - 1)) || !limits.range
        || !limits.max_x || !limits.max_z || limits.threads <= 0 || limits.tile <= 0)
        return false;
    int pack = 1;
    for (const AttentionPlane& plane : planes)
    {
        if (!plane.rows)
            continue;
        if ((plane.pack != 1 && plane.pack != 4) || plane.channels != kDiTHeads / plane.pack)
            return false;
        pack = std::max(pack, plane.pack);
    }
    // Match the native head group for small inputs to avoid extra submissions.
    int heads_per_group = kDiTHeads;
    if (limits.unpack_heads)
        heads_per_group = limits.unpack_heads == 4 ? 4 : attention_tile(planes[0].rows, keys, kDiTHeads, 2, true, true).heads;
    const int max_heads = int(std::min<unsigned>(heads_per_group, limits.max_z));
    if (max_heads < pack)
        return false;
    const uint64_t pairs = uint64_t(planes[0].rows) * keys;
    const int head_limit = std::max(pack, int(std::min<uint64_t>(max_heads, attention_max_pairs / pairs)) / pack * pack);

    // Check every window up front. Its alignment prefix may change at each row start.
    std::array<AttentionBinding, 8> bindings;
    std::array<int, kDiTHeads> remaining;
    remaining.fill(head_limit);
    for (int head = 0; head < kDiTHeads;)
    {
        int count = std::min(remaining[head], kDiTHeads - head);
        for (; count >= pack; count -= pack)
        {
            // Packing reads complete source planes and writes a tight group of heads.
            if (limits.unpack_heads && std::any_of(planes.begin(), planes.end(), [&](const AttentionPlane& plane)
            {
                if (!plane.rows || plane.pack == 1)
                    return false;
                const uint64_t tight = uint64_t(plane.rows) * kDiTHeadWidth;
                if (tight * count * 2 > limits.range)
                    return true;
                const int stride = plane.cstep == tight ? count : 4;
                AttentionBinding range;
                for (int first = 0; first < count; first += stride)
                    if (!attention_binding(plane, head + first, stride, 0, plane.rows, limits, range)
                        || range.rows != plane.rows || range.base || (first * tight * 2) % limits.alignment)
                        return true;
                return false;
            }))
                continue;
            int row = 0;
            while (row < planes[0].rows)
            {
                const int rows = attention_window(planes, keys, limits, head, count, row, bindings);
                if (!rows)
                    break;
                row += rows;
                // Both query and output origins repeat when pack1 row bytes are aligned.
                // The remaining windows have the same limits, apart from the shorter tail.
                if ((uint64_t(row) * kDiTHeadWidth * 2) % limits.alignment == 0)
                {
                    row = planes[0].rows;
                    break;
                }
            }
            if (row == planes[0].rows)
                break;
        }
        if (count < pack)
        {
            // A smaller preceding group may put the next Packing view on an aligned offset.
            remaining[head] = 0;
            if (head_counts.empty())
                return false;
            head -= head_counts.back();
            head_counts.pop_back();
            continue;
        }
        remaining[head] = count - pack;
        head_counts.push_back(count);
        head += count;
    }
    return true;
}

namespace
{
int unpack_attention_heads(const ncnn::VulkanDevice* device, const ncnn::VkMat& src, ncnn::VkMat& dst,
    ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    if (src.elempack == 1)
    {
        dst = src;
        return 0;
    }
    const size_t tight = size_t(src.w) * src.h;
    if (src.cstep == tight)
    {
        device->convert_packing(src, dst, 1, cmd, opt);
        return dst.empty() ? -100 : 0;
    }
    // Packing indexes all cstep elements. Convert strided views one physical
    // plane at a time, with the logical row length used for the final plane.
    dst.create(src.w, src.h, src.c * 4, size_t(2), 1, opt.blob_vkallocator);
    if (dst.empty())
        return -100;
    for (int i = 0; i < src.c; i++)
    {
        auto from = attention_view(src, i * 4, 4, 0, src.h);
        from.cstep = tight;
        auto to = attention_view(dst, i * 4, 4, 0, dst.h);
        device->convert_packing(from, to, 1, cmd, opt);
        if (to.data != dst.data)
            return -100;
    }
    return 0;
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

    const ncnn::VkMat* planes[] = { &q, &kv.active[0], &kv.active[1], &output,
        &kv.prefix[0], &kv.prefix[1], &kv.reference_audio[0], &kv.reference_audio[1] };
    const size_t count_bindings = segmented ? 8 : 4;
    const size_t base_index = segmented ? 16 : 9;
    const size_t sparse_index = base_index + count_bindings;
    const bool use_sparse = kernels.sparse_window > 0 && kernels.sparse_frame_tokens > 0 && kernels.sparse_video_rows > 0;
    const auto* pipeline = kernels.pipeline(segmented, kernels.unpack_heads, use_sparse);
    if (!pipeline)
        return -1;
    const bool sparse_active = use_sparse && (pipeline->shader_info().push_constant_count == int(sparse_index + 5));
    std::vector<ncnn::vk_constant_type> constants(sparse_active ? sparse_index + 5 : sparse_index);
    constants[0].f = scale;
    constants[1].i = q.h;
    constants[2].i = keys;
    constants[8].u32 = 0;
    if (sparse_active)
    {
        constants[sparse_index + 0].i = kernels.sparse_text_rows;
        constants[sparse_index + 1].i = kernels.sparse_video_rows;
        constants[sparse_index + 2].i = kernels.sparse_frame_tokens;
        constants[sparse_index + 3].i = kernels.sparse_window;
        constants[sparse_index + 4].i = 0;
    }
    if (segmented)
    {
        constants[9].i = kv.rows.prefix;
        constants[10].i = kv.rows.video;
        constants[11].i = kv.rows.cached_audio;
    }
    std::vector<AttentionPlane> geometry(count_bindings);
    for (size_t i = 0; i < count_bindings; i++)
    {
        const auto& tensor = *planes[i];
        if (tensor.empty())
            continue;
        if (!attention_plane(tensor, geometry[i]))
            return -1;
    }
    auto dispatch_limits = attention_dispatch_limits(kernels, device, kernels.unpack_heads);
    std::vector<int> head_counts;
    if (!attention_head_groups(geometry, keys, dispatch_limits, head_counts))
    {
        pipeline = kernels.pipeline(segmented, 0, sparse_active);
        if (!dispatch_limits.unpack_heads || !pipeline)
            return -1;
        dispatch_limits = attention_dispatch_limits(kernels, device);
        if (!attention_head_groups(geometry, keys, dispatch_limits, head_counts))
            return -1;
    }
    auto temporary = opt;
    temporary.blob_vkallocator = opt.workspace_vkallocator;
    std::array<AttentionBinding, 8> ranges;
    int head = 0;
    for (int count : head_counts)
    {
        std::vector<ncnn::VkMat> bindings(count_bindings);
        std::vector<ncnn::VkMat> group(count_bindings);
        std::vector<AttentionPlane> group_geometry(count_bindings);
        constants[8].u32 = 0;
        for (size_t i = 0; i < count_bindings; i++)
        {
            if (!geometry[i].rows)
                continue;
            auto view = attention_view(*planes[i], head, count, 0, planes[i]->h);
            if (dispatch_limits.unpack_heads && view.elempack != 1)
            {
                const int ret = unpack_attention_heads(device, view, group[i], cmd, temporary);
                if (ret)
                    return ret;
            }
            else
                group[i] = view;
            if (!attention_plane(group[i], group_geometry[i]))
                return -1;
            if (group[i].elempack == 4)
                constants[8].u32 |= 1u << (i < 3 ? i : i - 1);
            constants[i < 4 ? 4 + i : 8 + i].i = int(group[i].cstep);
        }
        for (int row = 0; row < q.h;)
        {
            const int rows = attention_window(group_geometry, keys, dispatch_limits, 0, count, row, ranges);
            if (!rows)
                return -1;
            for (size_t i = 0; i < bindings.size(); i++)
            {
                // ncnn supplies a dummy descriptor for an absent reference span.
                if (!geometry[i].rows)
                    continue;
                auto& view = bindings[i];
                view = group[i];
                view.offset = size_t(ranges[i].offset);
                view.h = ranges[i].rows;
                view.c = count / view.elempack;
                view.nstep = size_t(ranges[i].bytes) / view.elemsize;
                constants[base_index + i].u32 = ranges[i].base;
            }
            constants[1].i = rows;
            constants[3].i = count;
            if (sparse_active)
                constants[sparse_index + 4].i = row + (segmented ? kv.rows.prefix : 0);
            ncnn::VkMat dispatcher;
            dispatcher.w = int((uint64_t(rows) + dispatch_limits.tile - 1) / dispatch_limits.tile * dispatch_limits.threads);
            dispatcher.h = 1;
            dispatcher.c = count;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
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
        if (block_ < -1 || block_ >= kDiTBlocks || (block_ >= 0 && (!kernels_ || !kernels_->cache || !kernels_->pipeline(true, kernels_->unpack_heads))))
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
        flash_attention_ = flash_attention_tile(vkdev, bf16).output_limit >= kDiTHeadWidth;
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
            if (tensor.empty() || tensor.dims != 3 || tensor.n != 1 || tensor.w <= 0 || tensor.h <= 0 || tensor.c <= 0
                || tensor.elempack <= 0 || uint64_t(tensor.c) * tensor.elempack > INT_MAX
                || !tensor.elemsize || tensor.elemsize % tensor.elempack)
                return -1;
        if (k.h != v.h)
            return -1;
        if (kernels_ && kernels_->pipeline(false, kernels_->unpack_heads) && (opt.use_bf16_storage || opt.use_bf16_packed)
            && std::all_of(in.begin(), in.end(), [](const ncnn::VkMat& x)
            {
                return direct_attention_plane(x.w, uint64_t(x.c) * x.elempack, x.n, x.elemsize / x.elempack, x.elempack);
            }))
        {
            ReferenceKVInputs kv;
            if (block_ >= 0)
            {
                const int ret = kernels_->cache->prepare(block_, k, v, kv, *crop_, cmd, opt, kernels_->unpack_heads && kernels_->unpacked_segmented, kernels_);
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

int run_direct_attention_group(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const ncnn::VkMat& q, const ncnn::VkMat& k, const ncnn::VkMat& v, ncnn::VkMat& output,
    int num_heads, ncnn::VkCompute& cmd, const ncnn::Option& opt, float scale)
{
    if (!device || num_heads <= 0 || q.elempack != 1 || k.elempack != 1 || v.elempack != 1
        || q.c != num_heads || k.c != num_heads || v.c != num_heads)
        return -1;
    if (output.empty() || output.w != kDiTHeadWidth || output.h != q.h || output.c != num_heads || output.elempack != 1)
    {
        output.create(kDiTHeadWidth, q.h, num_heads, size_t(2), 1, opt.workspace_vkallocator);
        if (output.empty())
            return -100;
    }

    const int keys = k.h;
    const bool use_sparse = kernels.sparse_window > 0 && kernels.sparse_frame_tokens > 0 && kernels.sparse_video_rows > 0;
    const auto* pipeline = kernels.pipeline(false, 1, use_sparse);
    if (!pipeline)
        return -1;
    const bool sparse_active = use_sparse && (pipeline->shader_info().push_constant_count == 18);
    std::vector<ncnn::vk_constant_type> constants(sparse_active ? 18 : 13);
    constants[0].f = scale;
    constants[1].i = q.h;
    constants[2].i = keys;
    constants[3].i = num_heads;
    constants[8].u32 = 0;
    if (sparse_active)
    {
        constants[13].i = kernels.sparse_text_rows;
        constants[14].i = kernels.sparse_video_rows;
        constants[15].i = kernels.sparse_frame_tokens;
        constants[16].i = kernels.sparse_window;
        constants[17].i = 0;
    }

    const ncnn::VkMat* planes[4] = { &q, &k, &v, &output };
    std::vector<AttentionPlane> geometry(4);
    for (int i = 0; i < 4; i++)
    {
        if (!attention_plane(*planes[i], geometry[i]))
            return -1;
        constants[4 + i].i = int(planes[i]->cstep);
    }

    auto dispatch_limits = attention_dispatch_limits(kernels, device, 1);
    std::array<AttentionBinding, 8> ranges;
    std::vector<ncnn::VkMat> bindings(4);
    for (int row = 0; row < q.h;)
    {
        const int rows = attention_window(geometry, keys, dispatch_limits, 0, num_heads, row, ranges);
        if (!rows)
            return -1;
        for (int i = 0; i < 4; i++)
        {
            auto& view = bindings[i];
            view = *planes[i];
            view.offset = size_t(ranges[i].offset);
            view.h = ranges[i].rows;
            view.c = num_heads;
            view.nstep = size_t(ranges[i].bytes) / view.elemsize;
            constants[9 + i].u32 = ranges[i].base;
        }
        constants[1].i = rows;
        if (sparse_active)
            constants[17].i = row;
        ncnn::VkMat dispatcher;
        dispatcher.w = int((uint64_t(rows) + dispatch_limits.tile - 1) / dispatch_limits.tile * dispatch_limits.threads);
        dispatcher.h = 1;
        dispatcher.c = num_heads;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        row += rows;
        if (row < q.h && (cmd.submit_and_wait() || cmd.reset()))
            return -1;
    }
    return 0;
}

bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels)
{
    return net.register_custom_layer("H3AttentionTiles", create_attention_tiles, nullptr, kernels) == 0;
}
}
