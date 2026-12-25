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
#include <map>
#include <memory>
#include <numeric>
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

enum QueryCache
{
    StreamQuery,
    CacheQueryFragments,
    CacheQueryShared
};

enum KeyPrefetch
{
    StreamKey,
    PrefetchKeyFragment,
    PrefetchKeyTile
};

constexpr float attention_operand_scale = 32.f;

struct CooperativeAttentionTile
{
    uint32_t m, n, k, subgroup;
    int sg_m = 1;
    int wg_m = 1;
    int p_n = 1;
    int v_n = 1;
    int qk = 1;
    QueryCache cache = StreamQuery;
    KeyPrefetch prefetch = StreamKey;
    bool pack1 = false;
    bool convert_p = false;
    bool reductions = false;
};

uint64_t attention_shared_memory(const CooperativeAttentionTile& tile)
{
    const uint64_t rows = uint64_t(tile.m) * tile.sg_m * tile.wg_m;
    const uint64_t keys = uint64_t(tile.n) * tile.p_n;
    const uint64_t k = tile.k;
    const uint64_t q_tiles = (kDiTHeadWidth + k - 1) / k;
    const uint64_t pv_tiles = (keys + k - 1) / k;

    const uint64_t query = 2 * rows * k * (tile.cache == CacheQueryShared ? q_tiles : 1);
    const uint64_t kv = 2 * k * std::max(keys * tile.qk, pv_tiles * tile.n * tile.v_n);
    const uint64_t prefetch = tile.prefetch == PrefetchKeyTile ? 2 * keys * (q_tiles * k + 8) : 0;
    const uint64_t scores = tile.reductions && tile.convert_p ? 0 : 4 * rows * std::max(keys, pv_tiles * k / 2);
    const uint64_t stats = tile.reductions ? 0 : 8 * rows;
    const uint64_t output = 4 * rows * tile.n;
    return query + kv + prefetch + scores + stats + output;
}

bool can_set_subgroup_size(const ncnn::GpuInfo& info)
{
    return info.support_subgroup_size_control()
        && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
}

bool supports_subgroup_size(const ncnn::GpuInfo& info, uint32_t size)
{
    return size >= info.min_subgroup_size() && size <= info.max_subgroup_size()
        && (info.min_subgroup_size() == info.max_subgroup_size() || can_set_subgroup_size(info));
}

std::vector<CooperativeAttentionTile> cooperative_attention_tiles(const ncnn::GpuInfo& info, VkComponentTypeKHR type)
{
    std::vector<CooperativeAttentionTile> tiles;
    const auto append = [&](uint32_t m, uint32_t n, uint32_t k, uint32_t subgroup)
    {
        // row corrections use aligned fp32 loads, Q/K/V use eight 16-bit elements
        if (!m || !n || !k || m % 4 || n % 8 || k % 8 || subgroup < 8 || (subgroup & (subgroup - 1))
            || !supports_subgroup_size(info, subgroup))
            return;
        for (const auto& tile : tiles)
            if (tile.m == m && tile.n == n && tile.k == k && tile.subgroup == subgroup)
                return;
        tiles.push_back({ m, n, k, subgroup });
    };
    const auto append_flexible = [&](const auto& property, uint32_t subgroup)
    {
        const auto m = std::lcm(property.MGranularity, 4u);
        const auto n = std::lcm(property.NGranularity, 8u);
        const auto k = std::lcm(property.KGranularity, 8u);
        if (std::max({ m, n, k }) <= info.queryCooperativeMatrix2PropertiesNV().cooperativeMatrixFlexibleDimensionsMaxDimension)
            append(m, n, k, subgroup);
    };
    const auto matches = [&](const auto& property)
    {
        return property.AType == type && property.BType == type
            && property.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && property.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
    };

    if (info.support_VK_KHR_cooperative_matrix() && info.queryCooperativeMatrixFeatures().cooperativeMatrix)
    {
        const bool flexible = info.support_VK_NV_cooperative_matrix2()
            && info.queryCooperativeMatrix2FeaturesNV().cooperativeMatrixFlexibleDimensions;
        const auto& maintenance = info.queryCooperativeMatrixMaintenance1Features();
        if (maintenance.cooperativeMatrixProperties2 && ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT)
        {
            const auto query = [&](uint32_t subgroup)
            {
                if (!supports_subgroup_size(info, subgroup))
                    return;
                VkPhysicalDeviceCooperativeMatrixInfo2EXT args {};
                args.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_INFO_2_EXT;
                args.scope = VK_SCOPE_SUBGROUP_KHR;
                // SPIR-V 1.6 uses varying subgroup size unless the pipeline forces it
                args.subgroupSize = can_set_subgroup_size(info) ? subgroup : 0;
                uint32_t count = 0;
                if (ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT(info.physicalDevice(), &args, &count, nullptr) != VK_SUCCESS || !count)
                    return;
                std::vector<VkCooperativeMatrixProperties2EXT> props(count);
                for (auto& property : props)
                    property.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT;
                if (ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT(info.physicalDevice(), &args, &count, props.data()) != VK_SUCCESS)
                    return;
                for (uint32_t i = 0; i < count; i++)
                {
                    const auto& property = props[i];
                    if (!matches(property))
                        continue;
                    if (flexible)
                        append_flexible(property, subgroup);
                    else
                        append(property.MGranularity, property.NGranularity, property.KGranularity, subgroup);
                }
            };
            query(info.subgroup_size());
            for (uint32_t size = info.min_subgroup_size(); size && size <= info.max_subgroup_size(); size *= 2)
            {
                if (size != info.subgroup_size())
                    query(size);
                if (size == info.max_subgroup_size())
                    break;
            }
        }
        for (const auto& property : info.queryCooperativeMatrixSubProperties())
            if (matches(property) && property.scope == VK_SCOPE_SUBGROUP_KHR && !property.saturatingAccumulation)
                append(property.MSize, property.NSize, property.KSize, info.subgroup_size());
        if (flexible)
        {
            for (const auto& property : info.queryCooperativeMatrixFlexibleDimensionsSubPropertiesNV())
                if (matches(property) && property.scope == VK_SCOPE_SUBGROUP_KHR && !property.saturatingAccumulation)
                    append_flexible(property, info.subgroup_size());
        }
    }
    else if (type == VK_COMPONENT_TYPE_FLOAT16_KHR)
    {
        for (const auto& property : info.queryCooperativeMatrixSubPropertiesNV())
            if (property.AType == VK_COMPONENT_TYPE_FLOAT16_NV && property.BType == VK_COMPONENT_TYPE_FLOAT16_NV
                && property.CType == VK_COMPONENT_TYPE_FLOAT32_NV && property.DType == VK_COMPONENT_TYPE_FLOAT32_NV
                && property.scope == VK_SCOPE_SUBGROUP_NV)
                append(property.MSize, property.NSize, property.KSize, info.subgroup_size());
    }
    return tiles;
}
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

    // only the specialization constants change between tile candidates
    std::map<const char*, std::vector<uint32_t>> modules;
    const auto compile = [&](AttentionPipelines& pipelines, const char* const (&shaders)[2], int threads, int sg, int rows,
                             std::initializer_list<int> values, AttentionPrecision precision = AttentionPrecision::BF16)
    {
        if (unsigned(threads) > limits.maxComputeWorkGroupInvocations || unsigned(threads) > limits.maxComputeWorkGroupSize[0]
            || limits.maxPushConstantsSize < 4 * (13 + 6))
            return false;

        const bool scaled = precision == AttentionPrecision::ScaledFP16;
        std::vector<ncnn::vk_specialization_type> specs(values.size() + scaled);
        size_t index = 0;
        for (int value : values)
            specs[index++].u32 = value;
        if (scaled)
            specs[index].f = attention_operand_scale;

        AttentionPipelines result;
        bool retry_segmented = false;
        for (int segmented = 0; segmented <= int(kernels.runtime.cache != nullptr); segmented++)
        {
            const uint32_t buffers = (segmented ? 8 : 4) + (precision != AttentionPrecision::BF16);
            const uint32_t words = segmented ? 24 : 13;
            if (buffers > limits.maxPerStageDescriptorStorageBuffers || buffers > limits.maxDescriptorSetStorageBuffers
                || 4 * (words + 6) > limits.maxPushConstantsSize)
                break;
            auto entry = modules.try_emplace(shaders[segmented]);
            auto& spirv = entry.first->second;
            if (entry.second && ncnn::compile_spirv_module(shaders[segmented], opt, spirv))
                spirv.clear();
            if (spirv.empty())
                break;
            auto pipeline = std::make_unique<ncnn::Pipeline>(device);
            if (sg)
                pipeline->set_subgroup_size(sg);
            pipeline->set_local_size_xyz(threads, 1, 1);
            if (pipeline->local_size_x() != unsigned(threads) || pipeline->local_size_y() != 1 || pipeline->local_size_z() != 1)
                break;
            if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs))
            {
                retry_segmented = segmented;
                break;
            }
            if (pipeline->shader_info().binding_count != int(buffers) || pipeline->shader_info().push_constant_count != int(words))
                break;
            (segmented ? result.segmented : result.contiguous) = std::move(pipeline);
        }
        if (!result.contiguous)
            return false;
        result.tile = rows;
        result.threads = threads;
        // keep the first contiguous pipeline while looking for a matching pair
        if (!retry_segmented || !pipelines.contiguous)
            pipelines = std::move(result);
        return !retry_segmented;
    };
    const auto create_layout = [&]()
    {
        if (!kernels.permute && !kernels.concat)
            create_attention_layout(kernels, device, opt);
    };

    const uint32_t ops = info.support_subgroup_ops();
    const uint32_t reductions = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const uint32_t shuffle = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const bool compute_subgroups = info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
    const bool khr = info.support_VK_KHR_cooperative_matrix();
    const bool spirv_16 = info.queryMaintenance4Features().maintenance4;
    bool conversions = false, matrix_reductions = false;
    const auto fragment_features = [&](const auto& f)
    {
        conversions = f.cooperativeMatrixConversions;
        matrix_reductions = f.cooperativeMatrixReductions && f.cooperativeMatrixPerElementOperations;
    };
    const bool maintenance1 = info.support_VK_EXT_cooperative_matrix_maintenance1();
    if (maintenance1)
        fragment_features(info.queryCooperativeMatrixMaintenance1Features());
    else if (khr && info.support_VK_NV_cooperative_matrix2() && spirv_16)
        fragment_features(info.queryCooperativeMatrix2FeaturesNV());

    const auto compile_tile = [&](AttentionPipelines& pipelines, const CooperativeAttentionTile& tile, AttentionPrecision precision)
    {
        if (attention_shared_memory(tile) > limits.maxComputeSharedMemorySize)
            return false;

        const int m = tile.m, n = tile.n, k = tile.k, sg = tile.subgroup;
        const int threads = sg * tile.wg_m;
        const int rows = m * tile.sg_m * tile.wg_m;
        const int output_tiles = (kDiTHeadWidth + n - 1) / n;
        if (precision == AttentionPrecision::ScaledFP16)
        {
            const auto& shaders = tile.convert_p ? attention_bf16s_cm_convert_p_shaders : attention_bf16s_cm_shaders;
            return compile(pipelines, shaders, threads, sg, rows,
                { m, n, k, sg, tile.sg_m, tile.wg_m, tile.p_n, tile.v_n, tile.cache, tile.prefetch,
                    kDiTHeadWidth, output_tiles, tile.qk }, precision);
        }

        const auto& shaders = tile.convert_p ? attention_cm_convert_p_shaders : attention_cm_shaders;
        return compile(pipelines, shaders, threads, sg, rows,
            { m, n, k, sg, tile.sg_m, tile.wg_m, tile.p_n, tile.v_n, tile.cache, tile.prefetch,
                kDiTHeadWidth, output_tiles, int(tile.pack1) });
    };
    const auto try_tile = [&](AttentionPipelines& pipelines, CooperativeAttentionTile tile, AttentionPrecision precision)
    {
        const uint64_t threads = uint64_t(tile.subgroup) * tile.wg_m;
        if (unsigned(tile.wg_m) > info.max_compute_workgroup_subgroups()
            || threads > limits.maxComputeWorkGroupInvocations || threads > limits.maxComputeWorkGroupSize[0])
            return false;

        const uint64_t key_elements = uint64_t(tile.n) * tile.p_n * tile.k * tile.qk;
        if (tile.prefetch == StreamKey && !tile.reductions && key_elements <= threads * 32)
            tile.prefetch = PrefetchKeyFragment;

        for (; tile.sg_m; tile.sg_m /= 2)
        {
            if (compile_tile(pipelines, tile, precision))
                return true;
            if (tile.cache == StreamQuery)
                continue;

            auto streamed = tile;
            streamed.cache = StreamQuery;
            if (streamed.prefetch == PrefetchKeyTile)
                streamed.prefetch = StreamKey;
            if (compile_tile(pipelines, streamed, precision))
                return true;
        }
        return false;
    };

    const auto can_unroll_v = [&](const CooperativeAttentionTile& tile)
    {
        const uint32_t output_tiles = (kDiTHeadWidth + tile.n - 1) / tile.n;
        return maintenance1 && tile.reductions && tile.convert_p && tile.p_n > 1
            && uint64_t(tile.m) * tile.n <= 8ull * tile.subgroup && output_tiles % 2 == 0;
    };
    const auto create_bf16 = [&](AttentionPipelines& pipelines, const std::vector<CooperativeAttentionTile>& tiles, bool pack1)
    {
        for (auto tile : tiles)
        {
            tile.pack1 = pack1;
            tile.convert_p = tile.n == tile.k && conversions;
            tile.reductions = matrix_reductions;
            tile.sg_m = pack1 ? 1 : 2;

            // share unpacked keys across more rows on wide subgroups
            const bool wide_group = pack1 && !tile.reductions && tile.subgroup / tile.n >= 4;
            const bool cache_query = pack1 && !tile.reductions && uint64_t(tile.m) * kDiTHeadWidth <= 64ull * tile.subgroup;
            // group enough keys to fill the K dimension of PV
            const uint32_t panels = tile.k / std::gcd(tile.n, tile.k);
            const int preferred_p = std::min(std::max(tile.subgroup / tile.n, panels), pack1 ? 2u : 4u);
            for (tile.p_n = preferred_p; tile.p_n; tile.p_n /= 2)
            {
                const bool unroll_v = pack1 && can_unroll_v(tile);
                for (tile.wg_m = unroll_v || wide_group ? 4 : 2; tile.wg_m; tile.wg_m /= 2)
                {
                    tile.v_n = unroll_v && tile.wg_m > 1 ? 2 : 1;
                    // fill the next key tile during PV while Q stays in registers
                    const bool stage_keys = tile.v_n > 1 && tile.wg_m == 4;
                    tile.cache = pack1 ? StreamQuery : CacheQueryShared;
                    if (stage_keys || cache_query)
                        tile.cache = CacheQueryFragments;
                    tile.prefetch = stage_keys ? PrefetchKeyTile : StreamKey;
                    if (try_tile(pipelines, tile, AttentionPrecision::BF16))
                        return true;
                }
            }
        }
        return pipelines.contiguous != nullptr;
    };
    const auto create_sage_attention = [&]()
    {
        if (const char* no_sage = std::getenv("H3_NO_SAGE_ATTN"); no_sage && no_sage[0] == '1')
            return;
        if (!khr || !spirv_16 || !compute_subgroups || (ops & shuffle) != shuffle
            || !info.support_int8_cooperative_matrix() || !info.support_int8_storage() || !info.support_int8_arithmetic()
            || !info.support_fp16_arithmetic() || !supports_subgroup_size(info, 32)
            || info.max_compute_workgroup_subgroups() < 4
            || limits.maxComputeWorkGroupInvocations < 512 || limits.maxComputeWorkGroupSize[0] < 128
            || limits.maxComputeWorkGroupSize[1] < 4
            || limits.maxComputeSharedMemorySize < 36 * 1024
            || limits.maxPerStageDescriptorStorageBuffers < 8)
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

        // Spark Dynamic Top-K Centroid Pool: dequantize & average 64-row INT8 Q/K blocks -> [32 vec4, num_tiles, num_heads]
        static const char* k_sage_spark_pool_shader = R"GLSL(
#version 450
layout(binding = 0) readonly buffer src_i8_blob { uint src_data[]; };
layout(binding = 1) readonly buffer scale_blob { float scale_data[]; };
layout(binding = 2) writeonly buffer pool_blob { vec4 pool_data[]; };

layout(push_constant) uniform parameter
{
    int seqlen;
    int num_heads;
    int num_tiles;      // (seqlen + 63) / 64
    int num_16_blocks;  // (seqlen + 15) / 16
    int src_cstep_u32;  // src_i8.cstep * 4 (in uint32 units)
} p;

void main()
{
    const int d4 = int(gl_LocalInvocationID.x); // 0..31 (4 dims per thread -> 128 dims)
    const int tile = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    if (tile >= p.num_tiles || head >= p.num_heads)
        return;

    const int row0 = tile * 64;
    const int len = min(64, p.seqlen - row0);
    const int head_u32 = head * p.src_cstep_u32;
    const int sc_base = head * p.num_16_blocks + tile * 4;

    vec4 acc = vec4(0.0);
    for (int r = 0; r < len; r++)
    {
        const float sc = scale_data[sc_base + (r >> 4)];
        const int w = int(src_data[head_u32 + (row0 + r) * 32 + d4]);
        acc += vec4(
            float(bitfieldExtract(w, 0, 8)),
            float(bitfieldExtract(w, 8, 8)),
            float(bitfieldExtract(w, 16, 8)),
            float(bitfieldExtract(w, 24, 8))
        ) * sc;
    }
    pool_data[(head * p.num_tiles + tile) * 32 + d4] = acc * (1.0 / float(max(len, 1)));
}
)GLSL";

        // Spark Dynamic Top-K Block Router: scores all video K-tiles per (q_tile, head) via centroid dot product,
        // ALWAYS keeps 100% of text+ref+audio sink tiles + self/neighbor tiles + exact Top-K global video tiles!
        // Local size: (128, 1, 1) (4 warps of 32 lanes), Grid: (num_q_tiles, num_heads, 1).
        static const char* k_sage_spark_route_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer q_pool_blob { vec4 q_pool[]; };
layout(binding = 1) readonly buffer k_pool_blob { vec4 k_pool[]; };
layout(binding = 2) writeonly buffer tiles_blob { uint out_tiles[]; };
layout(binding = 3) writeonly buffer count_blob { uint out_count[]; };

layout(push_constant) uniform parameter
{
    int num_q_tiles;
    int num_k_tiles;
    int vid_k_begin;   // first purely-video K-tile (all tiles < vid_k_begin are text/ref sinks -> ALWAYS KEPT)
    int vid_k_end;     // one past last purely-video K-tile (all tiles >= vid_k_end are audio sinks -> ALWAYS KEPT)
    int topk;          // number of video K-tiles to retain per video Q-tile
    int stride;        // = num_k_tiles
} p;

shared vec4 s_q[32];
shared uint s_code[1024];
shared uint s_hist[256];
shared uint s_sel_hi;
shared uint s_gt_hi;

void main()
{
    const int tid = int(gl_LocalInvocationID.x); // 0..127
    const int warp = tid >> 5;                   // 0..3
    const int lane = tid & 31;
    const int qb = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    if (qb >= p.num_q_tiles)
        return;

    const int row_idx = head * p.num_q_tiles + qb;
    const int out_base = row_idx * p.stride;
    const int num_vid = p.vid_k_end - p.vid_k_begin;

    // Text, reference, and audio query tiles stay 100% dense for exact cross-modal grounding
    if (qb < p.vid_k_begin || qb >= p.vid_k_end || p.topk >= num_vid || num_vid <= 0)
    {
        for (int kb = tid; kb < p.num_k_tiles; kb += 128)
            out_tiles[out_base + kb] = uint(kb);
        if (tid == 0)
            out_count[row_idx] = uint(p.num_k_tiles);
        return;
    }

    if (tid < 32)
        s_q[tid] = q_pool[(head * p.num_q_tiles + qb) * 32 + tid];
    barrier();

    // Score all video K-tiles via 4 parallel warps (32 lanes x vec4 = 128 dims)
    const int k_head_base = head * p.num_k_tiles;
    for (int vi = warp; vi < num_vid; vi += 4)
    {
        const int kb = p.vid_k_begin + vi;
        const float d = subgroupAdd(dot(s_q[lane], k_pool[(k_head_base + kb) * 32 + lane]));
        if (lane == 0)
        {
            uint code;
            if (kb == qb || kb + 1 == qb || kb == qb + 1)
            {
                code = 0xFFFFu; // Always preserve self & immediate spatial neighbors
            }
            else
            {
                const uint u = floatBitsToUint(d);
                const uint ord = ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
                code = min(ord >> 16, 0xFFFEu);
            }
            s_code[vi] = code;
        }
    }

    // Pass 1: 256-bin histogram on high byte (code >> 8)
    s_hist[tid] = 0u;
    s_hist[tid + 128] = 0u;
    barrier();

    for (int vi = tid; vi < num_vid; vi += 128)
        atomicAdd(s_hist[s_code[vi] >> 8], 1u);
    barrier();

    if (tid == 0)
    {
        uint acc = 0u;
        uint hi = 0u;
        uint gt = 0u;
        for (int b = 255; b >= 0; b--)
        {
            const uint c = s_hist[b];
            if (acc + c >= uint(p.topk))
            {
                hi = uint(b);
                gt = acc;
                break;
            }
            acc += c;
        }
        s_sel_hi = hi;
        s_gt_hi = gt;
    }
    barrier();

    // Pass 2: 256-bin histogram on low byte (code & 255) inside s_sel_hi
    s_hist[tid] = 0u;
    s_hist[tid + 128] = 0u;
    barrier();

    const uint target_hi = s_sel_hi;
    for (int vi = tid; vi < num_vid; vi += 128)
    {
        const uint cd = s_code[vi];
        if ((cd >> 8) == target_hi)
            atomicAdd(s_hist[cd & 255u], 1u);
    }
    barrier();

    if (tid == 0)
    {
        uint acc = s_gt_hi;
        uint lo = 0u;
        uint gt = acc;
        for (int b = 255; b >= 0; b--)
        {
            const uint c = s_hist[b];
            if (acc + c >= uint(p.topk))
            {
                lo = uint(b);
                gt = acc;
                break;
            }
            acc += c;
        }
        const uint thresh = (target_hi << 8) | lo;
        const uint ties_left = (uint(p.topk) > gt) ? (uint(p.topk) - gt) : 0u;
        uint ties_taken = 0u;
        uint out_n = 0u;

        // Compact all sink tiles + selected Top-K video tiles in ascending kb order for L2 locality
        for (int kb = 0; kb < p.vid_k_begin; kb++)
            out_tiles[out_base + out_n++] = uint(kb);
        for (int vi = 0; vi < num_vid; vi++)
        {
            const uint cd = s_code[vi];
            if (cd > thresh)
            {
                out_tiles[out_base + out_n++] = uint(p.vid_k_begin + vi);
            }
            else if (cd == thresh && ties_taken < ties_left)
            {
                ties_taken++;
                out_tiles[out_base + out_n++] = uint(p.vid_k_begin + vi);
            }
        }
        for (int kb = p.vid_k_end; kb < p.num_k_tiles; kb++)
            out_tiles[out_base + out_n++] = uint(kb);

        out_count[row_idx] = out_n;
    }
}
)GLSL";

        std::unique_ptr<ncnn::Pipeline> p_kmean, p_quant, p_v, p_attn, p_spool, p_sroute;
        if (compile_one(attention_sage_kmean_shader, 128, 4, 0, p_kmean)
            && compile_one(attention_sage_quant_shader, 128, 1, 32, p_quant)
            && compile_one(attention_sage_v_fp16_shader, 128, 1, 0, p_v)
            && compile_one(sage_src.c_str(), 128, 1, 32, p_attn))
        {
            kernels.sage_kmean = std::move(p_kmean);
            kernels.sage_quant = std::move(p_quant);
            kernels.sage_v_fp16 = std::move(p_v);
            kernels.sage_i8 = std::move(p_attn);
            if (compile_one(k_sage_spark_pool_shader, 32, 1, 32, p_spool)
                && compile_one(k_sage_spark_route_shader, 128, 1, 32, p_sroute))
            {
                kernels.sage_spark_pool = std::move(p_spool);
                kernels.sage_spark_route = std::move(p_sroute);
            }
            static bool logged = false;
            if (!logged)
            {
                logged = true;
                std::fprintf(stderr, "[SageAttention] Vulkan INT8 16x16x32 QK + FP16 16x16x16 PV (%s-acc)%s ACTIVE\n",
                    pv_fp16_acc ? "FP16" : "FP32",
                    (kernels.sage_spark_pool && kernels.sage_spark_route) ? " + Spark Top-K" : "");
            }
        }
        else
        {
            std::fprintf(stderr, "[SageAttention] shader compile failed, falling back to BF16 FlashAttention\n");
        }
    };
    create_sage_attention();

    const auto create_scaled_fp16 = [&](const std::vector<CooperativeAttentionTile>& tiles)
    {
        for (auto tile : tiles)
        {
            tile.convert_p = tile.n == tile.k && (!khr || conversions);
            tile.reductions = matrix_reductions;
            tile.sg_m = khr ? 2 : 1;
            const bool unroll_qk = !khr && tile.convert_p && uint64_t(tile.m) * tile.n <= 8ull * tile.subgroup;
            for (tile.p_n = 2; tile.p_n; tile.p_n /= 2)
            {
                const bool unroll_v = can_unroll_v(tile);
                for (tile.wg_m = unroll_v ? 4 : 2; tile.wg_m; tile.wg_m /= 2)
                {
                    tile.v_n = unroll_v && tile.wg_m > 1 ? 2 : 1;
                    tile.qk = unroll_qk && tile.wg_m > 1 ? 2 : 1;
                    tile.cache = tile.qk > 1 ? CacheQueryFragments : StreamQuery;
                    if (try_tile(kernels.scaled_fp16, tile, AttentionPrecision::ScaledFP16))
                        return true;
                }
            }
        }
        return kernels.scaled_fp16.contiguous != nullptr;
    };

    const bool cooperative = compute_subgroups && (ops & shuffle) == shuffle && info.support_cooperative_matrix()
        && (khr ? spirv_16 && info.queryVulkanMemoryModelFeatures().vulkanMemoryModel : info.support_VK_NV_cooperative_matrix());
    if (cooperative && khr && opt.use_bf16_storage && info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix
        && info.vendor_id() != 0x5143)
    {
        const auto tiles = cooperative_attention_tiles(info, VK_COMPONENT_TYPE_BFLOAT16_KHR);
        create_bf16(kernels.unpacked, tiles, true);
        if (create_bf16(kernels.direct, tiles, false))
        {
            create_layout();
            return;
        }
        kernels.prefer_native = !tiles.empty() && !kernels.unpacked.contiguous && (!conversions || !matrix_reductions);
    }

    if (cooperative && !kernels.unpacked.contiguous && info.support_fp16_arithmetic()
        && limits.maxComputeWorkGroupSize[0] >= 64 && limits.maxComputeWorkGroupInvocations >= 64
        && limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupCount[1])
    {
        const auto tiles = cooperative_attention_tiles(info, VK_COMPONENT_TYPE_FLOAT16_KHR);
        std::vector<uint32_t> spirv;
        if (!tiles.empty() && !ncnn::compile_spirv_module(attention_convert_fp16_shader, opt, spirv))
        {
            auto convert = std::make_unique<ncnn::Pipeline>(device);
            convert->set_local_size_xyz(64, 1, 1);
            std::vector<ncnn::vk_specialization_type> specs(1);
            specs[0].f = attention_operand_scale;
            if (!convert->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
                && create_scaled_fp16(tiles))
                kernels.convert_fp16 = std::move(convert);
        }
    }

    const auto compile_portable = [&](const char* const (&shaders)[2], const char* const (&fallback)[2],
                                      int threads, int sg, int rows, std::initializer_list<int> specs)
    {
        AttentionPipelines direct, range;
        bool ready = compile(direct, shaders, threads, sg, rows, specs);
        if (!direct.contiguous)
            return false;
        if (kernels.convert_fp16 && !compile(range, fallback, threads, sg, rows, specs, AttentionPrecision::BF16Fallback))
            ready = false;
        if (ready || !kernels.direct.contiguous || (range.contiguous && !kernels.range_fallback.contiguous))
        {
            kernels.direct = std::move(direct);
            kernels.range_fallback = std::move(range);
        }
        return ready;
    };
    const int sg = info.subgroup_size();
    const bool valid_sg = sg > 0 && sg <= 128 && !(sg & (sg - 1));
    // The subgroup kernel reuses each K/V tile across 32 query rows.
    const size_t sg_shared = 16 * (32 + 32) * 5 + 4 * 32 * (33 + 3);
    const bool subgroup = valid_sg && supports_subgroup_size(info, sg) && compute_subgroups
        && (ops & reductions) == reductions && sg_shared <= limits.maxComputeSharedMemorySize
        && info.max_compute_workgroup_subgroups() >= 4
        && compile_portable(attention_sg_shaders, attention_sg_fallback_shaders, sg * 4, sg, 32, {32, 32, 32, sg, 4, 4});
    if (!subgroup)
    {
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
                break;
        }
    }
    if (!kernels.range_fallback.contiguous)
    {
        kernels.convert_fp16.reset();
        kernels.scaled_fp16 = {};
    }
    if (kernels.direct.contiguous || kernels.unpacked.contiguous)
        create_layout();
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
    if (limits.unpack_heads == 4 || limits.scaled_heads == 4)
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
    const auto& rt = kernels.runtime;
    const bool use_sparse = rt.sparse_window > 0 && rt.sparse_frame_tokens > 0 && rt.sparse_video_rows > 0;
    const auto* pipeline = kernels.pipeline(segmented, rt.unpack_heads, use_sparse);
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
        constants[sparse_index + 0].i = rt.sparse_text_rows;
        constants[sparse_index + 1].i = rt.sparse_video_rows;
        constants[sparse_index + 2].i = rt.sparse_frame_tokens;
        constants[sparse_index + 3].i = rt.sparse_window;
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
    auto dispatch_limits = attention_dispatch_limits(kernels, device, rt.unpack_heads);
    std::vector<int> head_counts;
    const auto* scaled = kernels.scaled_fp16.pipeline(segmented);
    const auto* fallback = kernels.range_fallback.pipeline(segmented);
    const auto scaled_limits = scaled_attention_dispatch_limits(kernels, device, rt.scaled_heads);
    const bool emulate = !sparse_active && rt.use_scaled_fp16 && kernels.convert_fp16 && scaled && fallback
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
    const bool use_sage = !segmented && !emulate && kernels.sage_i8 != nullptr;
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
        if (block_ < -1 || block_ >= kDiTBlocks)
            return -1;
        if (block_ >= 0 && (!kernels_ || !kernels_->runtime.cache || !kernels_->supports_segmented(kernels_->runtime.unpack_heads, kernels_->runtime.use_scaled_fp16)))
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
        if (kernels_ && kernels_->pipeline(false, kernels_->runtime.unpack_heads) && (opt.use_bf16_storage || opt.use_bf16_packed)
            && std::all_of(in.begin(), in.end(), [](const ncnn::VkMat& x)
            {
                return direct_attention_plane(x.w, uint64_t(x.c) * x.elempack, x.n, x.elemsize / x.elempack, x.elempack);
            }))
        {
            ReferenceKVInputs kv;
            if (block_ >= 0)
            {
                const int ret = kernels_->runtime.cache->prepare(block_, k, v, kv, *crop_, cmd, opt, kernels_->runtime.unpack_heads && kernels_->unpacked.segmented, kernels_);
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

namespace
{
// Unified SageAttention INT8 QK + FP16 PV dispatcher with optional Spark Dynamic Content-Adaptive Top-K Routing
int dispatch_sage_i8_core(const AttentionKernels& kernels, const ncnn::VkMat& q_i8, const ncnn::VkMat& sq,
    const ncnn::VkMat& k_i8, const ncnn::VkMat& sk, const ncnn::VkMat& v_f16, const ncnn::VkMat& out_view,
    int out_cstep_v4, uint32_t out_base_v4, int T_q, int T_k, int num_heads,
    ncnn::VkCompute& cmd, const ncnn::Option& opt, float scale)
{
    const int num_q_blocks = (T_q + 15) / 16;
    const int num_k_blocks = (T_k + 15) / 16;
    const int num_q_tiles = (T_q + 63) / 64;
    const int num_k_tiles = (T_k + 63) / 64;

    const auto& rt = kernels.runtime;
    const int vid_k_begin = (rt.sparse_text_rows + 63) / 64;
    const int vid_k_end = (rt.sparse_text_rows + rt.sparse_video_rows) / 64;
    const int num_vid_tiles = vid_k_end - vid_k_begin;
    const bool use_spark = (rt.spark_topk > 0.f && rt.spark_topk < 1.f)
        && kernels.sage_spark_pool && kernels.sage_spark_route
        && (T_q == T_k) && (num_k_tiles <= 1024) && (num_vid_tiles >= 16);

    ncnn::VkMat q_pool, k_pool, spark_tiles, spark_count;
    int spark_stride = 0;
    if (use_spark)
    {
        const int topk = std::clamp(int(std::lround(double(rt.spark_topk) * double(num_vid_tiles))), 4, num_vid_tiles - 1);
        q_pool.create(num_heads * num_q_tiles * 32, size_t(16), 1, opt.workspace_vkallocator);
        k_pool.create(num_heads * num_k_tiles * 32, size_t(16), 1, opt.workspace_vkallocator);
        spark_tiles.create(num_heads * num_q_tiles * num_k_tiles, size_t(4), 1, opt.workspace_vkallocator);
        spark_count.create(num_heads * num_q_tiles, size_t(4), 1, opt.workspace_vkallocator);
        if (q_pool.empty() || k_pool.empty() || spark_tiles.empty() || spark_count.empty())
            return -100;

        // 1. Pool 64-row Q & K centroids
        {
            std::vector<ncnn::vk_constant_type> c(5);
            c[0].i = T_q; c[1].i = num_heads; c[2].i = num_q_tiles; c[3].i = num_q_blocks; c[4].i = int(q_i8.cstep * 4);
            ncnn::VkMat disp; disp.w = num_q_tiles * 32; disp.h = num_heads; disp.c = 1;
            cmd.record_pipeline(kernels.sage_spark_pool.get(), { q_i8, sq, q_pool }, c, disp);
        }
        {
            std::vector<ncnn::vk_constant_type> c(5);
            c[0].i = T_k; c[1].i = num_heads; c[2].i = num_k_tiles; c[3].i = num_k_blocks; c[4].i = int(k_i8.cstep * 4);
            ncnn::VkMat disp; disp.w = num_k_tiles * 32; disp.h = num_heads; disp.c = 1;
            cmd.record_pipeline(kernels.sage_spark_pool.get(), { k_i8, sk, k_pool }, c, disp);
        }
        // 2. Content-adaptive exact Top-K routing per (q_tile, head)
        {
            std::vector<ncnn::vk_constant_type> c(6);
            c[0].i = num_q_tiles; c[1].i = num_k_tiles; c[2].i = vid_k_begin; c[3].i = vid_k_end;
            c[4].i = topk; c[5].i = num_k_tiles;
            ncnn::VkMat disp; disp.w = num_q_tiles * 128; disp.h = num_heads; disp.c = 1;
            cmd.record_pipeline(kernels.sage_spark_route.get(), { q_pool, k_pool, spark_tiles, spark_count }, c, disp);
        }
        spark_stride = num_k_tiles;
    }

    const bool use_sparse = !use_spark && (rt.sparse_window > 0 && rt.sparse_frame_tokens > 0 && rt.sparse_video_rows > 0);
    std::vector<ncnn::vk_constant_type> c(17);
    c[0].f = scale * 1.4426950408889634f;
    c[1].i = T_q;
    c[2].i = T_k;
    c[3].i = num_heads;
    c[4].i = int(q_i8.cstep);
    c[5].i = int(k_i8.cstep);
    c[6].i = int(v_f16.cstep);
    c[7].i = out_cstep_v4;
    c[8].i = num_q_blocks;
    c[9].i = num_k_blocks;
    c[10].u32 = out_base_v4;
    c[11].i = 0;
    c[12].i = use_sparse ? rt.sparse_text_rows : 0;
    c[13].i = use_sparse ? rt.sparse_video_rows : 0;
    c[14].i = use_sparse ? rt.sparse_frame_tokens : 0;
    c[15].i = use_sparse ? rt.sparse_window : 0;
    c[16].i = spark_stride;
    ncnn::VkMat disp;
    disp.w = num_q_tiles * 128;
    disp.h = 1;
    disp.c = num_heads;
    cmd.record_pipeline(kernels.sage_i8.get(),
        { q_i8, k_i8, v_f16, out_view, sq, sk, use_spark ? spark_tiles : sq, use_spark ? spark_count : sk },
        c, disp);
    return 0;
}
} // namespace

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

    const auto& rt = kernels.runtime;
    const int keys = k.h;
    const bool use_sparse = rt.sparse_window > 0 && rt.sparse_frame_tokens > 0 && rt.sparse_video_rows > 0;
    const auto* pipeline = kernels.pipeline(false, 1, use_sparse);
    if (!pipeline)
        return -1;
    const bool sparse_active = use_sparse && (pipeline->shader_info().push_constant_count == 18);

    // Fast path: Vulkan SageAttention (INT8 16x16x32 QK + FP16 16x16x16 PV + Online PV-Skip + Optional Radial Sparse)
    if (kernels.sage_i8 && kernels.sage_kmean && kernels.sage_quant && kernels.sage_v_fp16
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
            // 5. SageAttention INT8 QK + FP16 PV (exp2 + optional Spark Top-K / radial sparse)
            return dispatch_sage_i8_core(kernels, q_i8, sq, k_i8, sk, v_f16, out_view,
                int(output.cstep / 8), out_base_v4, T_q, T_k, num_heads, cmd, opt, scale);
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
        constants[13].i = rt.sparse_text_rows;
        constants[14].i = rt.sparse_video_rows;
        constants[15].i = rt.sparse_frame_tokens;
        constants[16].i = rt.sparse_window;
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

int run_direct_sage_prequant(const AttentionKernels& kernels, const ncnn::VulkanDevice* device,
    const ncnn::VkMat& q_i8, const ncnn::VkMat& sq, const ncnn::VkMat& k, const ncnn::VkMat& v_f16,
    ncnn::VkMat& output, int T_q, int num_heads, ncnn::VkCompute& cmd, const ncnn::Option& opt, float scale)
{
    if (!device || !kernels.sage_i8 || !kernels.sage_kmean || !kernels.sage_quant
        || num_heads <= 0 || k.elempack != 1 || k.c != num_heads || k.w != kDiTHeadWidth || k.elemsize != 2)
        return -1;
    if (output.empty() || output.w != kDiTHeadWidth || output.h != T_q || output.c != num_heads || output.elempack != 1)
    {
        output.create(kDiTHeadWidth, T_q, num_heads, size_t(2), 1, opt.workspace_vkallocator);
        if (output.empty())
            return -100;
    }

    const uint64_t align = std::max<uint64_t>(16, device->info.physicalDeviceProperties().limits.minStorageBufferOffsetAlignment);
    auto make_aligned_view = [&](const ncnn::VkMat& src, uint32_t& base_v4) -> ncnn::VkMat
    {
        ncnn::VkMat view = src;
        const uint64_t rem = uint64_t(src.offset) % align;
        view.offset = src.offset - size_t(rem);
        base_v4 = uint32_t(rem / 16);
        return view;
    };

    uint32_t k_base_v4 = 0, out_base_v4 = 0;
    const ncnn::VkMat k_view = make_aligned_view(k, k_base_v4);
    const ncnn::VkMat out_view = make_aligned_view(output, out_base_v4);

    const int T_k = k.h;
    const int num_k_blocks = (T_k + 15) / 16;
    const int T_k_pad = num_k_blocks * 16;

    ncnn::VkMat k_mean, k_i8, sk;
    k_mean.create(kDiTHeadWidth, num_heads, size_t(4), 1, opt.workspace_vkallocator);
    k_i8.create(8, T_k_pad, num_heads, size_t(16), 1, opt.workspace_vkallocator);
    sk.create(num_k_blocks, num_heads, size_t(4), 1, opt.workspace_vkallocator);
    if (k_mean.empty() || k_i8.empty() || sk.empty())
        return -100;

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
    // 2. Smooth & Quantize K -> INT8 per-16-row block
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
    // 3. SageAttention INT8 QK + FP16 PV (pre-quantized Q_i8 & FP16 V + optional Spark Top-K)
    return dispatch_sage_i8_core(kernels, q_i8, sq, k_i8, sk, v_f16, out_view,
        int(output.cstep / 8), out_base_v4, T_q, T_k, num_heads, cmd, opt, scale);
}
}
