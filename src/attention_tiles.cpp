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
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace h3
{
namespace
{
enum class AttentionPrecision
{
    BF16,
    ScaledFP16,
    BF16Fallback
};

constexpr float attention_operand_scale = 32.f;
}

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

    const auto compile = [&](AttentionPipelines& pipelines, const char* const (&shaders)[2], int threads, int sg, int rows,
                             std::initializer_list<int> values, AttentionPrecision precision = AttentionPrecision::BF16)
    {
        if (unsigned(threads) > limits.maxComputeWorkGroupInvocations || unsigned(threads) > limits.maxComputeWorkGroupSize[0]
            || limits.maxPushConstantsSize < 4 * (13 + 6))
            return false;

        const bool scaled = precision == AttentionPrecision::ScaledFP16;
        const bool is_cm = (precision == AttentionPrecision::BF16)
            && (+shaders == +attention_cm_pack1_shaders || +shaders == +attention_cm_shaders);
        std::vector<ncnn::vk_specialization_type> specs(values.size() + scaled);
        size_t index = 0;
        for (int value : values)
            specs[index++].u32 = value;
        if (scaled)
            specs[index].f = attention_operand_scale;

        AttentionPipelines result;
        for (int sparse = 0; sparse <= int(is_cm); sparse++)
        for (int segmented = 0; segmented <= int(kernels.cache != nullptr); segmented++)
        {
            const uint32_t buffers = (segmented ? 8 : 4) + (precision != AttentionPrecision::BF16);
            const uint32_t words = (segmented ? 24 : 13) + (sparse ? 5 : 0);
            if (buffers > limits.maxPerStageDescriptorStorageBuffers || buffers > limits.maxDescriptorSetStorageBuffers
                || 4 * (words + 6) > limits.maxPushConstantsSize)
                break;
            std::string source(shaders[segmented]);
            std::string defines;
            if (sparse)
                defines += "#define H3_SPARSE 1\n";
            if (is_cm)
            {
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
                (segmented ? result.segmented_sparse : result.contiguous_sparse) = std::move(pipeline);
            else
                (segmented ? result.segmented : result.contiguous) = std::move(pipeline);
        }
        if (!result.contiguous || (kernels.cache && precision != AttentionPrecision::BF16 && !result.segmented))
            return false;
        result.tile = rows;
        result.threads = threads;
        pipelines = std::move(result);
        return true;
    };
    const auto create_layout = [&]()
    {
        if (!kernels.permute && !kernels.concat)
            create_attention_layout(kernels, device, opt);
    };

    const uint32_t ops = info.support_subgroup_ops();
    const uint32_t reductions = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const uint32_t shuffle = reductions | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const bool compute_subgroups = info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
    const bool can_set = info.support_subgroup_size_control()
        && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    const bool native_bf16 = supports_native_bf16_cooperative_matrix(info);
    const bool khr = info.support_VK_KHR_cooperative_matrix();
    const bool spirv_16 = info.queryMaintenance4Features().maintenance4;
    const auto supports_subgroup_size = [&](int sg)
    {
        return (int(info.min_subgroup_size()) == sg && int(info.max_subgroup_size()) == sg)
            || (can_set && sg >= int(info.min_subgroup_size()) && sg <= int(info.max_subgroup_size()));
    };
    const auto create_scaled_attention = [&]()
    {
        if (native_bf16 || !info.support_fp16_arithmetic() || (khr ? !spirv_16 : !info.support_VK_NV_cooperative_matrix())
            || !compute_subgroups || (ops & shuffle) != shuffle
            || limits.maxComputeWorkGroupSize[0] < 64 || limits.maxComputeWorkGroupInvocations < 64
            || !limits.maxComputeWorkGroupCount[0] || !limits.maxComputeWorkGroupCount[1])
            return;

        int m = 0, n = 0, k = 0, sg = 0;
        VkComponentTypeKHR acc = VK_COMPONENT_TYPE_FLOAT32_KHR;
        info.get_optimal_cooperative_matrix_mnk(1024, 1024, 1024, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, m, n, k, sg, acc);
        if (m != 16 || n != 16 || k != 16 || sg < n || (sg & (sg - 1)) || !supports_subgroup_size(sg)
            || acc != VK_COMPONENT_TYPE_FLOAT32_KHR)
            return;

        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(attention_convert_fp16_shader, opt, spirv))
            return;
        auto convert = std::make_unique<ncnn::Pipeline>(device);
        convert->set_local_size_xyz(64, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs(1);
        specs[0].f = attention_operand_scale;
        if (convert->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs))
            return;

        const int pn = 2;
        const bool nv_matrix = info.vendor_id() == 0x10de && !khr && sg == 32;
        for (int wm : {2, 1})
        {
            if (unsigned(wm) > info.max_compute_workgroup_subgroups())
                continue;
            for (int sm : {nv_matrix ? 1 : 2, nv_matrix ? 2 : 1})
            {
                const int rows = m * wm * sm;
                const uint64_t shared = 2ull * (rows + pn * n) * k + 4ull * rows * ((pn + 1) * n + 2);
                const auto create = [&](int unroll_qk)
                {
                    const uint64_t extra_key_bytes = (unroll_qk - 1) * 2ull * pn * n * k;
                    return shared + extra_key_bytes <= limits.maxComputeSharedMemorySize
                        && compile(kernels.scaled_fp16, attention_bf16s_cm_pack1_shaders, sg * wm, sg, rows,
                            {m, n, k, sg, sm, wm, kDiTHeadWidth / n, pn, unroll_qk}, AttentionPrecision::ScaledFP16);
                };
                // reuse Q across two key groups on the legacy cooperative matrix path
                if ((nv_matrix && sm == 1 && wm == 2 && create(2)) || create(1))
                {
                    kernels.convert_fp16 = std::move(convert);
                    return;
                }
            }
        }
    };
    create_scaled_attention();

    const auto create_sage_attention = [&]()
    {
        if (const char* no_sage = std::getenv("H3_NO_SAGE_ATTN"); no_sage && no_sage[0] == '1')
            return;
        if (!khr || !spirv_16 || !compute_subgroups || (ops & shuffle) != shuffle
            || !info.support_int8_cooperative_matrix() || !info.support_int8_storage() || !info.support_int8_arithmetic()
            || !info.support_fp16_arithmetic() || !supports_subgroup_size(32)
            || info.max_compute_workgroup_subgroups() < 4
            || limits.maxComputeWorkGroupInvocations < 512 || limits.maxComputeWorkGroupSize[0] < 128
            || limits.maxComputeWorkGroupSize[1] < 4
            || limits.maxComputeSharedMemorySize < 36 * 1024
            || limits.maxPerStageDescriptorStorageBuffers < 6)
            return;

        int i8_m = 0, i8_n = 0, i8_k = 0, i8_sg = 0;
        VkComponentTypeKHR i8_acc = VK_COMPONENT_TYPE_SINT32_KHR;
        info.get_optimal_cooperative_matrix_mnk(64, 64, 128, VK_COMPONENT_TYPE_SINT8_KHR,
            VK_COMPONENT_TYPE_SINT32_KHR, VK_SCOPE_SUBGROUP_KHR, i8_m, i8_n, i8_k, i8_sg, i8_acc);
        if (i8_m != 16 || i8_n != 16 || i8_k != 32 || i8_acc != VK_COMPONENT_TYPE_SINT32_KHR)
            return;

        int f16_m = 0, f16_n = 0, f16_k = 0, f16_sg = 0;
        VkComponentTypeKHR f16_acc = VK_COMPONENT_TYPE_FLOAT16_KHR;
        info.get_optimal_cooperative_matrix_mnk(64, 64, 64, VK_COMPONENT_TYPE_FLOAT16_KHR,
            VK_COMPONENT_TYPE_FLOAT16_KHR, VK_SCOPE_SUBGROUP_KHR, f16_m, f16_n, f16_k, f16_sg, f16_acc);
        bool pv_fp16_acc = (f16_m == 16 && f16_n == 16 && f16_k == 16 && f16_acc == VK_COMPONENT_TYPE_FLOAT16_KHR);
        if (const char* force_fp32 = std::getenv("H3_SAGE_PV_FP32"); force_fp32 && force_fp32[0] == '1')
            pv_fp16_acc = false;

        if (!pv_fp16_acc)
        {
            f16_m = f16_n = f16_k = f16_sg = 0;
            f16_acc = VK_COMPONENT_TYPE_FLOAT32_KHR;
            info.get_optimal_cooperative_matrix_mnk(64, 64, 64, VK_COMPONENT_TYPE_FLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, f16_m, f16_n, f16_k, f16_sg, f16_acc);
            if (f16_m != 16 || f16_n != 16 || f16_k != 16 || f16_acc != VK_COMPONENT_TYPE_FLOAT32_KHR)
                return;
        }

        auto compile_one = [&](const char* src, int lx, int ly, int sg, std::unique_ptr<ncnn::Pipeline>& out)
        {
            std::vector<uint32_t> spirv;
            if (ncnn::compile_spirv_module(src, opt, spirv) || spirv.empty())
                return false;
            auto p = std::make_unique<ncnn::Pipeline>(device);
            if (sg)
                p->set_subgroup_size(sg);
            p->set_local_size_xyz(lx, ly, 1);
            if (p->create(spirv.data(), spirv.size() * sizeof(uint32_t), {}) != 0)
                return false;
            out = std::move(p);
            return true;
        };

        std::string sage_src(attention_sage_i8_pack1_shader);
        if (!pv_fp16_acc)
        {
            const auto pos = sage_src.find("#version 450\n");
            if (pos != std::string::npos)
                sage_src.insert(pos + sizeof("#version 450\n") - 1, "#define SAGE_PV_FP16_ACC 0\n");
        }

        std::unique_ptr<ncnn::Pipeline> p_kmean, p_quant, p_v, p_attn;
        if (compile_one(attention_sage_kmean_shader, 128, 4, 0, p_kmean)
            && compile_one(attention_sage_quant_shader, 128, 1, 32, p_quant)
            && compile_one(attention_sage_v_fp16_shader, 128, 1, 0, p_v)
            && compile_one(sage_src.c_str(), 128, 1, 32, p_attn))
        {
            kernels.sage_kmean = std::move(p_kmean);
            kernels.sage_quant = std::move(p_quant);
            kernels.sage_v_fp16 = std::move(p_v);
            kernels.sage_i8 = std::move(p_attn);
            static bool logged = false;
            if (!logged)
            {
                logged = true;
                std::fprintf(stderr, "[SageAttention] Vulkan INT8 16x16x32 QK + FP16 16x16x16 PV (%s-acc) ACTIVE\n",
                    pv_fp16_acc ? "FP16" : "FP32");
            }
        }
        else
        {
            std::fprintf(stderr, "[SageAttention] shader compile failed, falling back to BF16 FlashAttention\n");
        }
    };
    create_sage_attention();

    if (native_bf16 && opt.use_bf16_storage && khr && spirv_16
        && compute_subgroups)
    {
        const auto native = flash_attention_tile(device, true);
        const int m = native.m, n = native.n, k = native.k, sg = native.subgroup, pn = native.key_tiles;
        if (pn && supports_subgroup_size(sg) && !(kDiTHeadWidth % n) && kDiTHeadWidth / n <= 8)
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
            const bool maintenance1 = info.support_VK_EXT_cooperative_matrix_maintenance1();
            if (maintenance1)
                fragment_features(info.queryCooperativeMatrixMaintenance1Features());
            else if (info.support_VK_NV_cooperative_matrix2() && info.queryMaintenance4Features().maintenance4)
                fragment_features(info.queryCooperativeMatrix2FeaturesNV());
            kernels.prefer_unpacked = !conversions || !reductions;
            const int vn = maintenance1 && conversions && reductions && m == 16 && n == 16 && k == 16 && sg == 32 ? 2 : 1;
            for (int groups = vn == 2 && pn == 2 ? 4 : 2; groups >= 1; groups /= 2)
            {
                const int rows = m * groups;
                size_t shared = 16ull * (rows + vn * pn * n) * (k / 8) + 4ull * rows * n;
                shared += groups == 4 ? 16ull * pn * n * (kDiTHeadWidth / 8 + 1) : 16;
                if (!conversions || !reductions)
                    shared += 4ull * rows * pn * n;
                if (!reductions)
                    shared += 8ull * rows;
                if (fits(shared, groups)
                    && compile(kernels.unpacked, attention_cm_pack1_shaders, sg * groups, sg, rows,
                        {m, n, k, sg, 1, groups, kDiTHeadWidth / n, pn}))
                {
                    create_layout();
                    break;
                }
            }
            int sm = native.subgroup_m, wm = native.workgroup_m;
            for (;;)
            {
                const int rows = m * sm * wm;
                // The direct pack4 kernel keeps all 128 features of Q in shared memory.
                const size_t shared = 2ull * rows * kDiTHeadWidth + 16ull * pn * n * (k / 8)
                    + 4ull * rows * ((pn + 1) * n + 3);
                if (fits(shared, wm)
                    && compile(kernels.direct, attention_cm_shaders, sg * wm, sg, rows,
                        {m, n, k, sg, sm, wm, kDiTHeadWidth / n, pn}))
                {
                    create_layout();
                    return;
                }
                if (wm > 1)
                    wm = 1;
                else if (sm > 1)
                    sm = 1;
                else
                    break;
            }
        }
    }

    const auto compile_portable = [&](const char* const (&shaders)[2], const char* const (&fallback)[2],
                                      int threads, int sg, int rows, std::initializer_list<int> specs)
    {
        if (!compile(kernels.direct, shaders, threads, sg, rows, specs))
            return false;
        create_layout();
        if (kernels.convert_fp16
            && !compile(kernels.range_fallback, fallback, threads, sg, rows, specs, AttentionPrecision::BF16Fallback))
        {
            kernels.convert_fp16.reset();
            kernels.scaled_fp16 = {};
        }
        return true;
    };
    const int sg = info.subgroup_size();
    const bool valid_sg = sg > 0 && sg <= 128 && !(sg & (sg - 1));
    // The subgroup kernel reuses each K/V tile across 32 query rows.
    const size_t sg_shared = 16 * (32 + 32) * 5 + 4 * 32 * (33 + 3);
    const bool fixed = info.min_subgroup_size() == unsigned(sg) && info.max_subgroup_size() == unsigned(sg);
    if (valid_sg && (fixed || can_set) && compute_subgroups
        && (ops & reductions) == reductions && sg_shared <= limits.maxComputeSharedMemorySize
        && info.max_compute_workgroup_subgroups() >= 4
        && compile_portable(attention_sg_shaders, attention_sg_fallback_shaders, sg * 4, sg, 32, {32, 32, 32, sg, 4, 4}))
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
            && compile_portable(attention_shaders, attention_fallback_shaders, threads, 0, rows, {rows, 32, 32, width, 4, 4}))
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

namespace
{
AttentionDispatchLimits dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const AttentionPipelines& pipelines)
{
    const auto& limits = device->info.physicalDeviceProperties().limits;
    return { limits.minStorageBufferOffsetAlignment, limits.maxStorageBufferRange, limits.maxComputeWorkGroupCount[0],
        limits.maxComputeWorkGroupCount[1] ? limits.maxComputeWorkGroupCount[2] : 0,
        pipelines.tile, pipelines.threads, 0, kernels.pack_keys_values() };
}
}

AttentionDispatchLimits attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int unpack_heads)
{
    auto result = dispatch_limits(kernels, device, unpack_heads ? kernels.unpacked : kernels.direct);
    result.unpack_heads = unpack_heads;
    return result;
}

AttentionDispatchLimits scaled_attention_dispatch_limits(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int heads)
{
    auto result = dispatch_limits(kernels, device, kernels.scaled_fp16);
    result.scaled_heads = heads;
    result.scaled_fp16 = true;
    result.max_conversion_y = device->info.physicalDeviceProperties().limits.maxComputeWorkGroupCount[1];
    return result;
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
    int heads_per_group = kDiTHeads;
    if (limits.scaled_fp16 || limits.unpack_heads)
        heads_per_group = attention_tile(planes[0].rows, keys, kDiTHeads, 2, true, true).heads;
    // Reuse steps submit more, smaller attention groups. Keep more heads
    // together when the model memory plan can pay for their conversions.
    if (limits.unpack_heads == 4 || (limits.scaled_heads == 4 && planes.size() == 8))
        heads_per_group = 4;
    else if (planes.size() == 8)
        heads_per_group = std::max(heads_per_group, std::max(limits.unpack_heads, limits.scaled_heads));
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
            if (limits.scaled_fp16)
            {
                bool valid = true;
                for (size_t i = 0; i < planes.size(); i++)
                {
                    const auto& plane = planes[i];
                    if (i == 3 || !plane.rows)
                        continue;
                    const uint64_t blocks = uint64_t(plane.rows) * kDiTHeadWidth / 8;
                    AttentionBinding range;
                    if ((blocks + 63) / 64 > limits.max_x || unsigned(count / plane.pack) > limits.max_conversion_y
                        || blocks * count * 16 > limits.range
                        || !attention_binding(plane, head, count, 0, plane.rows, limits, range)
                        || range.base || range.rows != plane.rows)
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid)
                    continue;
            }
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

int convert_attention_heads(const ncnn::Pipeline* pipeline, const std::vector<ncnn::VkMat>& input, int heads,
    std::vector<ncnn::VkMat>& converted, ncnn::VkMat& flags, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    flags.create(heads, size_t(4), opt.blob_vkallocator);
    if (flags.empty())
        return -100;

    // reset the flags before checking every Q/K/V span in the group
    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = heads;
    ncnn::VkMat dispatcher;
    dispatcher.w = heads;
    dispatcher.h = dispatcher.c = 1;
    cmd.record_pipeline(pipeline, { {}, {}, flags }, constants, dispatcher);

    converted[3] = input[3];
    for (size_t i = 0; i < input.size(); i++)
    {
        const auto& src = input[i];
        if (i == 3 || src.empty())
            continue;
        auto& dst = converted[i];
        dst.create(src.w, src.h, heads, size_t(2), 1, opt.blob_vkallocator);
        if (dst.empty())
            return -100;
        constants[0].i = src.w * src.h / 8;
        constants[1].i = int(src.cstep * src.elempack / 8);
        constants[2].i = int(dst.cstep / 8);
        constants[3].i = src.elempack;
        dispatcher.w = constants[0].i;
        dispatcher.h = src.c;
        cmd.record_pipeline(pipeline, { src, dst, flags }, constants, dispatcher);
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
    const auto* scaled = kernels.scaled_fp16.pipeline(segmented);
    const auto* fallback = kernels.range_fallback.pipeline(segmented);
    const auto scaled_limits = scaled_attention_dispatch_limits(kernels, device, kernels.scaled_heads);
    const bool emulate = !sparse_active && kernels.use_scaled_fp16 && kernels.convert_fp16 && scaled && fallback
        && attention_head_groups(geometry, keys, scaled_limits, head_counts);
    if (!emulate && !attention_head_groups(geometry, keys, dispatch_limits, head_counts))
    {
        pipeline = kernels.pipeline(segmented, 0, sparse_active);
        if (!dispatch_limits.unpack_heads || !pipeline)
            return -1;
        dispatch_limits = attention_dispatch_limits(kernels, device);
        if (!attention_head_groups(geometry, keys, dispatch_limits, head_counts))
            return -1;
    }
    const auto dispatch = [&](const ncnn::Pipeline* pass, const AttentionDispatchLimits& pass_limits,
        const std::vector<ncnn::VkMat>& input, const ncnn::VkMat& flags, int count)
    {
        std::vector<AttentionPlane> group_geometry(count_bindings);
        std::vector<ncnn::VkMat> bindings(count_bindings + !flags.empty());
        if (!flags.empty())
            bindings.back() = flags;
        constants[8].u32 = 0;
        for (size_t i = 0; i < count_bindings; i++)
        {
            if (!geometry[i].rows)
                continue;
            if (!attention_plane(input[i], group_geometry[i]))
                return -1;
            if (input[i].elempack == 4)
                constants[8].u32 |= 1u << (i < 3 ? i : i - 1);
            constants[i < 4 ? 4 + i : 8 + i].i = int(input[i].cstep);
        }
        std::array<AttentionBinding, 8> ranges;
        for (int row = 0; row < q.h;)
        {
            const int rows = attention_window(group_geometry, keys, pass_limits, 0, count, row, ranges);
            if (!rows)
                return -1;
            for (size_t i = 0; i < count_bindings; i++)
            {
                // ncnn supplies a dummy descriptor for an absent reference span.
                if (!geometry[i].rows)
                    continue;
                auto& view = bindings[i];
                view = input[i];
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
            dispatcher.w = int((uint64_t(rows) + pass_limits.tile - 1) / pass_limits.tile * pass_limits.threads);
            dispatcher.h = 1;
            dispatcher.c = count;
            cmd.record_pipeline(pass, bindings, constants, dispatcher);
            row += rows;
            if (row < q.h && (cmd.submit_and_wait() || cmd.reset()))
                return -1;
        }
        return 0;
    };

    auto temporary = opt;
    temporary.blob_vkallocator = opt.workspace_vkallocator;
    const bool use_sage = !segmented && !sparse_active && !emulate && kernels.sage_i8 != nullptr;
    int head = 0;
    for (int count : head_counts)
    {
        std::vector<ncnn::VkMat> group(count_bindings);
        for (size_t i = 0; i < count_bindings; i++)
        {
            if (!geometry[i].rows)
                continue;
            auto view = attention_view(*planes[i], head, count, 0, planes[i]->h);
            if ((!dispatch_limits.unpack_heads && !use_sage) || view.elempack == 1)
                group[i] = view;
            else
            {
                const int ret = unpack_attention_heads(device, view, group[i], cmd, temporary);
                if (ret)
                    return ret;
            }
        }
        if (emulate)
        {
            ncnn::VkMat flags;
            std::vector<ncnn::VkMat> converted(count_bindings);
            const int ret = convert_attention_heads(kernels.convert_fp16.get(), group, count, converted, flags, cmd, temporary);
            if (ret)
                return ret;
            if (dispatch(scaled, scaled_limits, converted, flags, count) || dispatch(fallback, dispatch_limits, group, flags, count))
                return -1;
        }
        else if (use_sage)
        {
            if (run_direct_attention_group(kernels, device, group[0], group[1], group[2], group[3], count, cmd, temporary, scale) != 0)
                return -1;
        }
        else if (dispatch(pipeline, dispatch_limits, group, {}, count))
            return -1;
        head += count;
        if (head < kDiTHeads && (cmd.submit_and_wait() || cmd.reset()))
            return -1;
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
                const int ret = kernels_->cache->prepare(block_, k, v, kv, *crop_, cmd, opt, kernels_->unpack_heads && kernels_->unpacked.segmented, kernels_);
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

    // Fast path: Vulkan SageAttention (INT8 16x16x32 QK + FP16 16x16x16 PV)
    if (!sparse_active && kernels.sage_i8 && kernels.sage_kmean && kernels.sage_quant && kernels.sage_v_fp16
        && q.w == kDiTHeadWidth && k.w == kDiTHeadWidth && v.w == kDiTHeadWidth && output.w == kDiTHeadWidth
        && q.elemsize == 2 && k.elemsize == 2 && v.elemsize == 2 && output.elemsize == 2)
    {
        const uint64_t align = std::max<uint64_t>(16, device->info.physicalDeviceProperties().limits.minStorageBufferOffsetAlignment);
        auto make_aligned_view = [&](const ncnn::VkMat& src, uint32_t& base_v4) -> ncnn::VkMat
        {
            ncnn::VkMat view = src;
            const uint64_t rem = uint64_t(src.offset) % align;
            view.offset = src.offset - size_t(rem);
            base_v4 = uint32_t(rem / 16);
            return view;
        };

        uint32_t q_base_v4 = 0, k_base_v4 = 0, v_base_v4 = 0, out_base_v4 = 0;
        const ncnn::VkMat q_view = make_aligned_view(q, q_base_v4);
        const ncnn::VkMat k_view = make_aligned_view(k, k_base_v4);
        const ncnn::VkMat v_view = make_aligned_view(v, v_base_v4);
        const ncnn::VkMat out_view = make_aligned_view(output, out_base_v4);

        const int T_q = q.h;
        const int T_k = k.h;
        const int num_q_blocks = (T_q + 15) / 16;
        const int num_k_blocks = (T_k + 15) / 16;
        const int T_q_pad = num_q_blocks * 16;
        const int T_k_pad = num_k_blocks * 16;

        ncnn::VkMat k_mean, q_i8, k_i8, v_f16, sq, sk;
        k_mean.create(kDiTHeadWidth, num_heads, size_t(4), 1, opt.workspace_vkallocator);
        q_i8.create(8, T_q_pad, num_heads, size_t(16), 1, opt.workspace_vkallocator);
        k_i8.create(8, T_k_pad, num_heads, size_t(16), 1, opt.workspace_vkallocator);
        v_f16.create(16, T_k, num_heads, size_t(16), 1, opt.workspace_vkallocator);
        sq.create(num_q_blocks, num_heads, size_t(4), 1, opt.workspace_vkallocator);
        sk.create(num_k_blocks, num_heads, size_t(4), 1, opt.workspace_vkallocator);
        if (!k_mean.empty() && !q_i8.empty() && !k_i8.empty() && !v_f16.empty() && !sq.empty() && !sk.empty())
        {
            // 1. K per-head per-channel mean (for Smooth K)
            {
                std::vector<ncnn::vk_constant_type> c(4);
                c[0].i = T_k;
                c[1].i = num_heads;
                c[2].i = int(k.cstep);
                c[3].u32 = k_base_v4;
                ncnn::VkMat disp;
                disp.w = 128;
                disp.h = num_heads * 4;
                disp.c = 1;
                cmd.record_pipeline(kernels.sage_kmean.get(), { k_view, k_mean }, c, disp);
            }
            // 2. Quantize Q -> INT8 per-16-row block
            {
                std::vector<ncnn::vk_constant_type> c(7);
                c[0].i = T_q;
                c[1].i = num_heads;
                c[2].i = num_q_blocks;
                c[3].i = int(q.cstep / 8);
                c[4].u32 = q_base_v4;
                c[5].i = int(q_i8.cstep);
                c[6].i = 0; // subtract_mean = false
                ncnn::VkMat disp;
                disp.w = num_q_blocks * 128;
                disp.h = num_heads;
                disp.c = 1;
                cmd.record_pipeline(kernels.sage_quant.get(), { q_view, k_mean, q_i8, sq }, c, disp);
            }
            // 3. Smooth & Quantize K -> INT8 per-16-row block
            {
                std::vector<ncnn::vk_constant_type> c(7);
                c[0].i = T_k;
                c[1].i = num_heads;
                c[2].i = num_k_blocks;
                c[3].i = int(k.cstep / 8);
                c[4].u32 = k_base_v4;
                c[5].i = int(k_i8.cstep);
                c[6].i = 1; // subtract_mean = true
                ncnn::VkMat disp;
                disp.w = num_k_blocks * 128;
                disp.h = num_heads;
                disp.c = 1;
                cmd.record_pipeline(kernels.sage_quant.get(), { k_view, k_mean, k_i8, sk }, c, disp);
            }
            // 4. Convert V BF16 -> FP16
            {
                std::vector<ncnn::vk_constant_type> c(5);
                c[0].i = T_k * 16;
                c[1].i = num_heads;
                c[2].i = int(v.cstep / 8);
                c[3].u32 = v_base_v4;
                c[4].i = int(v_f16.cstep);
                ncnn::VkMat disp;
                disp.w = T_k * 16;
                disp.h = num_heads;
                disp.c = 1;
                cmd.record_pipeline(kernels.sage_v_fp16.get(), { v_view, v_f16 }, c, disp);
            }
            // 5. SageAttention INT8 QK + FP16 PV
            {
                std::vector<ncnn::vk_constant_type> c(12);
                c[0].f = scale;
                c[1].i = T_q;
                c[2].i = T_k;
                c[3].i = num_heads;
                c[4].i = int(q_i8.cstep);
                c[5].i = int(k_i8.cstep);
                c[6].i = int(v_f16.cstep);
                c[7].i = int(output.cstep / 8);
                c[8].i = num_q_blocks;
                c[9].i = num_k_blocks;
                c[10].u32 = out_base_v4;
                c[11].i = 0;
                ncnn::VkMat disp;
                disp.w = ((T_q + 63) / 64) * 128;
                disp.h = 1;
                disp.c = num_heads;
                cmd.record_pipeline(kernels.sage_i8.get(), { q_i8, k_i8, v_f16, out_view, sq, sk }, c, disp);
            }
            return 0;
        }
    }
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
