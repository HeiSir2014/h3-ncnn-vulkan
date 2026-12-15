// SPDX-License-Identifier: Apache-2.0
// Embedded Vulkan GLSL compute shaders for native RelayVSR 2x (INT8_ConvRot + WindowAttention + RelayFlash).
#pragma once

namespace h3
{
namespace vsr_shaders
{

// 1. Fused Regular-Hadamard-256 (H4^kron4 / 16) + per-row symmetric INT8 quantization.
// Input:  x_f32 [M, K] (K multiple of 256)
// Output: x_i8  [M, K] packed as uvec4 (16 int8s per uvec4 -> K/16 uvec4s per row)
//         scale [M]    FP32 row scale (max_abs / 127.0)
// Local size: (64, 1, 1), Grid: (1, M, 1).
// Each thread holds 4 elements per 256-group -> 4 radix-4 H4 butterfly stages in SMEM!
static const char k_convrot256_quant_i8[] = R"GLSL(
#version 450
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer src_blob { vec4 src_data[]; };
layout(binding = 1) writeonly buffer dst_i8_blob { uvec4 dst_i8_data[]; };
layout(binding = 2) writeonly buffer scale_blob { float scale_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int K;
} p;

// 256 floats per group, processed sequentially across K/256 groups in 2 passes (or 1 pass with SMEM for max)
// For K <= 14336 (56 groups), we compute rotated values into a scratch? No: compute row_max in pass 1, quantize in pass 2!
// Even faster: K <= 14336 -> 56 groups of 256 floats in 2 passes reads X from L2 cache in < 0.05 ms!
shared float s_buf[256];
shared float s_sg_max[2];

vec4 h4(vec4 v)
{
    const float s = v.x + v.y + v.z + v.w;
    return vec4(s - 2.0 * v.w, s - 2.0 * v.z, s - 2.0 * v.y, s - 2.0 * v.x);
}

void wht256_in_smem(uint tid)
{
    // Stage 0: stride 1 (adjacent 4-tuples)
    {
        const uint i = tid * 4u;
        vec4 v = h4(vec4(s_buf[i + 0u], s_buf[i + 1u], s_buf[i + 2u], s_buf[i + 3u]));
        s_buf[i + 0u] = v.x; s_buf[i + 1u] = v.y; s_buf[i + 2u] = v.z; s_buf[i + 3u] = v.w;
    }
    barrier();
    // Stage 1: stride 4
    {
        const uint grp = tid >> 2;
        const uint rem = tid & 3u;
        const uint i = grp * 16u + rem;
        vec4 v = h4(vec4(s_buf[i + 0u], s_buf[i + 4u], s_buf[i + 8u], s_buf[i + 12u]));
        s_buf[i + 0u] = v.x; s_buf[i + 4u] = v.y; s_buf[i + 8u] = v.z; s_buf[i + 12u] = v.w;
    }
    barrier();
    // Stage 2: stride 16
    {
        const uint grp = tid >> 4;
        const uint rem = tid & 15u;
        const uint i = grp * 64u + rem;
        vec4 v = h4(vec4(s_buf[i + 0u], s_buf[i + 16u], s_buf[i + 32u], s_buf[i + 48u]));
        s_buf[i + 0u] = v.x; s_buf[i + 16u] = v.y; s_buf[i + 32u] = v.z; s_buf[i + 48u] = v.w;
    }
    barrier();
    // Stage 3: stride 64 + normalize by 1/16
    {
        const uint i = tid;
        vec4 v = h4(vec4(s_buf[i + 0u], s_buf[i + 64u], s_buf[i + 128u], s_buf[i + 192u])) * 0.0625;
        s_buf[i + 0u] = v.x; s_buf[i + 64u] = v.y; s_buf[i + 128u] = v.z; s_buf[i + 192u] = v.w;
    }
    barrier();
}

void main()
{
    const uint tid = gl_LocalInvocationID.x; // 0..63
    const uint m = gl_WorkGroupID.y;
    if (m >= uint(p.M))
        return;

    const uint num_groups = uint(p.K) >> 8;
    const uint row_v4 = m * (uint(p.K) >> 2);

    // Pass 1: find global row max_abs of WHT256(x)
    float local_max = 0.0;
    for (uint g = 0u; g < num_groups; g++)
    {
        const vec4 x4 = src_data[row_v4 + g * 64u + tid];
        s_buf[tid * 4u + 0u] = x4.x;
        s_buf[tid * 4u + 1u] = x4.y;
        s_buf[tid * 4u + 2u] = x4.z;
        s_buf[tid * 4u + 3u] = x4.w;
        barrier();
        wht256_in_smem(tid);
        const vec4 r4 = abs(vec4(s_buf[tid * 4u + 0u], s_buf[tid * 4u + 1u], s_buf[tid * 4u + 2u], s_buf[tid * 4u + 3u]));
        local_max = max(local_max, max(max(r4.x, r4.y), max(r4.z, r4.w)));
        barrier();
    }

    const float sg_m = subgroupMax(local_max);
    if (gl_SubgroupInvocationID == 0u)
        s_sg_max[gl_SubgroupID] = sg_m;
    barrier();
    const float row_max = max(max(s_sg_max[0], s_sg_max[1]), 1e-7);
    const float inv_max = 1.0 / row_max;
    if (tid == 0u)
        scale_data[m] = row_max * (1.0 / 127.0);

    // Pass 2: rotate & quantize directly to INT8 uvec4 (16 int8s per uvec4 -> 16 threads write per group)
    const uint dst_row_v4 = m * (uint(p.K) >> 4);
    for (uint g = 0u; g < num_groups; g++)
    {
        const vec4 x4 = src_data[row_v4 + g * 64u + tid];
        s_buf[tid * 4u + 0u] = x4.x;
        s_buf[tid * 4u + 1u] = x4.y;
        s_buf[tid * 4u + 2u] = x4.z;
        s_buf[tid * 4u + 3u] = x4.w;
        barrier();
        wht256_in_smem(tid);

        if (tid < 16u)
        {
            const uint b = tid * 16u;
            uvec4 pk;
            pk.x = packSnorm4x8(vec4(s_buf[b + 0u],  s_buf[b + 1u],  s_buf[b + 2u],  s_buf[b + 3u])  * inv_max);
            pk.y = packSnorm4x8(vec4(s_buf[b + 4u],  s_buf[b + 5u],  s_buf[b + 6u],  s_buf[b + 7u])  * inv_max);
            pk.z = packSnorm4x8(vec4(s_buf[b + 8u],  s_buf[b + 9u],  s_buf[b + 10u], s_buf[b + 11u]) * inv_max);
            pk.w = packSnorm4x8(vec4(s_buf[b + 12u], s_buf[b + 13u], s_buf[b + 14u], s_buf[b + 15u]) * inv_max);
            dst_i8_data[dst_row_v4 + g * 16u + tid] = pk;
        }
        barrier();
    }
}
)GLSL";

// 2. INT8 16x16x32 Cooperative Matrix GEMM: act_i8 [M, K] * w_i8 [N, K]^T -> out_f32 [M, N]
// Tile 64x128x64, 4 subgroups (128 threads), supports optional bias (p.has_bias != 0) and optional GELU-tanh (p.act == 1).
static const char k_gemm_i8_cm[] = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(binding = 0) readonly buffer act_i8_blob { uvec4 act_i8_data[]; };
layout(binding = 1) readonly buffer act_scale_blob { float act_scale_data[]; };
layout(binding = 2) readonly buffer w_i8_blob { uvec4 w_i8_data[]; };
layout(binding = 3) readonly buffer w_scale_blob { float w_scale_data[]; };
layout(binding = 4) readonly buffer bias_blob { float bias_data[]; };
layout(binding = 5) writeonly buffer out_blob { float out_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int has_bias;
    int act; // 0=none, 1=gelu_tanh
} p;

shared uint A_tile[64 * 20];
shared uint B_tile[128 * 20];
shared int C_scratch[4 * 256];

float gelu_tanh(float x)
{
    const float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(c));
}

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1;
    const int sg_n = sg_id & 1;

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);

    const int k_v4_stride = p.K >> 4;
    for (int k_base = 0; k_base < p.K; k_base += 64)
    {
        const int k_v4_base = k_base >> 4;
        for (int i = 0; i < 2; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 2;
            const int vcol = idx & 3;
            const int gm = block_m + row;
            const int dst = row * 20 + (vcol << 2);
            const uvec4 v = (gm < p.M) ? act_i8_data[gm * k_v4_stride + k_v4_base + vcol] : uvec4(0u);
            A_tile[dst + 0] = v.x; A_tile[dst + 1] = v.y; A_tile[dst + 2] = v.z; A_tile[dst + 3] = v.w;
        }
        for (int i = 0; i < 4; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 2;
            const int vcol = idx & 3;
            const int gn = block_n + row;
            const int dst = row * 20 + (vcol << 2);
            const uvec4 v = (gn < p.N) ? w_i8_data[gn * k_v4_stride + k_v4_base + vcol] : uvec4(0u);
            B_tile[dst + 0] = v.x; B_tile[dst + 1] = v.y; B_tile[dst + 2] = v.z; B_tile[dst + 3] = v.w;
        }
        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 8;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a0, a1;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b0, b1, b2, b3;
            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            acc00 = coopMatMulAdd(a0, b0, acc00); acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02); acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10); acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12); acc13 = coopMatMulAdd(a1, b3, acc13);
        }
        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

    #define STORE_VSR_I8(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) { \
                float val = float(C_scratch[sg_base + li]) * act_scale_data[gm] * w_scale_data[gn]; \
                if (p.has_bias != 0) val += bias_data[gn]; \
                if (p.act == 1) val = gelu_tanh(val); \
                out_data[gm * p.N + gn] = val; \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_VSR_I8(acc00, 0,  0)
    STORE_VSR_I8(acc01, 0,  16)
    STORE_VSR_I8(acc02, 0,  32)
    STORE_VSR_I8(acc03, 0,  48)
    STORE_VSR_I8(acc10, 16, 0)
    STORE_VSR_I8(acc11, 16, 16)
    STORE_VSR_I8(acc12, 16, 32)
    STORE_VSR_I8(acc13, 16, 48)
    #undef STORE_VSR_I8
}
)GLSL";

// 3. FP16 16x16x16 Cooperative Matrix GEMM (for RelayFlash & non-quantized Wan linear layers).
// Input: x_f32 [M, K], w_f16 [N, K] (stored as float16_t), bias [N] -> out_f32 [M, N].
// Tile 64x64x32, 4 subgroups (128 threads), supports optional bias and SiLU (p.act == 2).
static const char k_gemm_f16_cm[] = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(binding = 0) readonly buffer x_blob { float x_data[]; };
layout(binding = 1) readonly buffer w_blob { float16_t w_data[]; };
layout(binding = 2) readonly buffer bias_blob { float bias_data[]; };
layout(binding = 3) writeonly buffer out_blob { float out_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int has_bias;
    int act; // 0=none, 1=gelu_tanh, 2=silu
} p;

shared float16_t A_tile[64 * 40];
shared float16_t B_tile[64 * 40];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1;
    const int sg_n = sg_id & 1;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    for (int k_base = 0; k_base < p.K; k_base += 32)
    {
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            const int gk = k_base + col;
            A_tile[row * 40 + col] = (gm < p.M && gk < p.K) ? float16_t(clamp(x_data[gm * p.K + gk], -65504.0, 65504.0)) : float16_t(0.0);
            const int gn = block_n + row;
            B_tile[row * 40 + col] = (gn < p.N && gk < p.K) ? w_data[gn * p.K + gk] : float16_t(0.0);
        }
        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0, a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0, b1;
            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
        }
        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 32;

    #define STORE_VSR_F16(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) { \
                float val = C_scratch[sg_base + li]; \
                if (p.has_bias != 0) val += bias_data[gn]; \
                if (p.act == 2) val = val / (1.0 + exp(-val)); \
                out_data[gm * p.N + gn] = val; \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    STORE_VSR_F16(acc00, 0,  0)
    STORE_VSR_F16(acc01, 0,  16)
    STORE_VSR_F16(acc10, 16, 0)
    STORE_VSR_F16(acc11, 16, 16)
    #undef STORE_VSR_F16
}
)GLSL";

// 4. 2D/3D Sliding Window FlashAttention (supports both Wan D=128 clamp=1 temporal_window=4
//    and RelayFlash D=64 clamp=0 GQA with separate cond/video window sizes).
// Layout: Q [Tq, H, W, nh, D], K [Tk, H, W, kv_h, D], V [Tk, H, W, kv_h, D], O [Tq, H, W, nh, D] (contiguous FP32).
// Local size: (32, 1, 1) -> 1 subgroup per (q_t, q_y, q_x, head). Each lane holds D/32 floats (4 for D=128, 2 for D=64).
static const char k_window_attn[] = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer Q_blob { float Q_data[]; };
layout(binding = 1) readonly buffer K_blob { float K_data[]; };
layout(binding = 2) readonly buffer V_blob { float V_data[]; };
layout(binding = 3) writeonly buffer O_blob { float O_data[]; };

layout(push_constant) uniform parameter
{
    int Tq;
    int Tk;
    int H;
    int W;
    int nh;
    int kv_h;
    int D;               // 64 or 128
    int temporal_window; // e.g. 4 for Wan, Tk for RelayFlash
    int kh_cond;         // window height for planes < cond_planes (or all planes if cond_planes == 0)
    int kw_cond;
    int kh_vid;          // window height for planes >= cond_planes
    int kw_vid;
    int cond_planes;     // 0 for Wan (all planes use kh_cond/kw_cond), 2 for RelayFlash video
    int clamp_win;       // 1 for Wan, 0 for RelayFlash
    float scale;         // 1 / sqrt(D)
} p;

void main()
{
    const int lane = int(gl_SubgroupInvocationID);
    const int q_idx = int(gl_WorkGroupID.x); // 0 .. Tq*H*W - 1
    const int head = int(gl_WorkGroupID.y);  // 0 .. nh - 1
    const int hw = p.H * p.W;
    if (q_idx >= p.Tq * hw || head >= p.nh)
        return;

    const int qt = q_idx / hw;
    const int rem = q_idx % hw;
    const int qy = rem / p.W;
    const int qx = rem % p.W;

    const int kv_head = head / (p.nh / p.kv_h);
    const int d_per_lane = p.D >> 5; // 2 or 4
    const int q_base = (q_idx * p.nh + head) * p.D + lane * d_per_lane;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float qv[4];
    float ov[4];
    for (int i = 0; i < d_per_lane; i++)
    {
        qv[i] = Q_data[q_base + i] * scale_log2e;
        ov[i] = 0.0;
    }

    float row_max = -3.402823e+38f;
    float row_sum = 0.0;

    const int last_plane = qt + p.Tk - p.Tq;
    const int first_plane = max(0, last_plane - p.temporal_window + 1);

    for (int pl = first_plane; pl <= last_plane; pl++)
    {
        const bool is_vid = (p.cond_planes > 0) && (pl >= p.cond_planes);
        int wh = is_vid ? p.kh_vid : p.kh_cond;
        int ww = is_vid ? p.kw_vid : p.kw_cond;
        if (p.clamp_win != 0)
        {
            wh = min(wh, p.H);
            ww = min(ww, p.W);
        }
        int y0 = qy - (wh >> 1);
        int x0 = qx - (ww >> 1);
        if (p.clamp_win != 0)
        {
            y0 = clamp(y0, 0, p.H - wh);
            x0 = clamp(x0, 0, p.W - ww);
        }
        const int y_start = max(y0, 0);
        const int y_end   = min(y0 + wh, p.H);
        const int x_start = max(x0, 0);
        const int x_end   = min(x0 + ww, p.W);

        const int pl_base = pl * hw;
        for (int ky = y_start; ky < y_end; ky++)
        {
            const int row_base = pl_base + ky * p.W;
            for (int kx = x_start; kx < x_end; kx++)
            {
                const int k_off = ((row_base + kx) * p.kv_h + kv_head) * p.D + lane * d_per_lane;
                float dot = 0.0;
                for (int i = 0; i < d_per_lane; i++)
                    dot += qv[i] * K_data[k_off + i];
                const float score = subgroupAdd(dot);

                const float new_max = max(row_max, score);
                const float corr = exp2(row_max - new_max);
                const float prob = exp2(score - new_max);
                row_sum = row_sum * corr + prob;
                row_max = new_max;
                for (int i = 0; i < d_per_lane; i++)
                    ov[i] = ov[i] * corr + prob * V_data[k_off + i];
            }
        }
    }

    const float inv_sum = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
    for (int i = 0; i < d_per_lane; i++)
        O_data[q_base + i] = ov[i] * inv_sum;
}
)GLSL";

// 5. Cross-Attention (Wan 30 blocks: Q [Sq, nh, D], K/V [Sk, nh, D], Sk=512).
// Local size: (32, 1, 1), Grid: (Sq, nh, 1).
static const char k_cross_attn[] = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer Q_blob { float Q_data[]; };
layout(binding = 1) readonly buffer K_blob { float K_data[]; };
layout(binding = 2) readonly buffer V_blob { float V_data[]; };
layout(binding = 3) writeonly buffer O_blob { float O_data[]; };

layout(push_constant) uniform parameter
{
    int Sq;
    int Sk;
    int nh;
    int D;
    float scale;
} p;

void main()
{
    const int lane = int(gl_SubgroupInvocationID);
    const int q_idx = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    if (q_idx >= p.Sq || head >= p.nh)
        return;

    const int d_per_lane = p.D >> 5;
    const int q_base = (q_idx * p.nh + head) * p.D + lane * d_per_lane;
    float qv[4];
    float ov[4];
    for (int i = 0; i < d_per_lane; i++)
    {
        qv[i] = Q_data[q_base + i] * p.scale;
        ov[i] = 0.0;
    }

    float row_max = -3.402823e+38f;
    float row_sum = 0.0;
    for (int k = 0; k < p.Sk; k++)
    {
        const int k_off = (k * p.nh + head) * p.D + lane * d_per_lane;
        float dot = 0.0;
        for (int i = 0; i < d_per_lane; i++)
            dot += qv[i] * K_data[k_off + i];
        const float score = subgroupAdd(dot);
        const float new_max = max(row_max, score);
        const float corr = exp(row_max - new_max);
        const float prob = exp(score - new_max);
        row_sum = row_sum * corr + prob;
        row_max = new_max;
        for (int i = 0; i < d_per_lane; i++)
            ov[i] = ov[i] * corr + prob * V_data[k_off + i];
    }
    const float inv_sum = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
    for (int i = 0; i < d_per_lane; i++)
        O_data[q_base + i] = ov[i] * inv_sum;
}
)GLSL";

// 6. LayerNorm (optional affine, optional AdaLN modulate: y = shift + norm(x) * (1 + scale)).
// Local size: (128, 1, 1), Grid: (1, M, 1).
static const char k_layernorm_mod[] = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(binding = 0) readonly buffer x_blob { float x_data[]; };
layout(binding = 1) readonly buffer w_blob { float w_data[]; };
layout(binding = 2) readonly buffer b_blob { float b_data[]; };
layout(binding = 3) readonly buffer shift_blob { float shift_data[]; };
layout(binding = 4) readonly buffer scale_blob { float scale_data[]; };
layout(binding = 5) writeonly buffer y_blob { float y_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int D;
    float eps;
    int mode; // 0=LN_no_affine+modulate, 1=LN_affine, 2=RMSNorm_affine, 3=RMSNorm_affine+SiLU
} p;

shared float s_red[4];

void main()
{
    const uint tid = gl_LocalInvocationID.x;
    const uint m = gl_WorkGroupID.y;
    if (m >= uint(p.M))
        return;

    const uint base = m * uint(p.D);
    float sum = 0.0;
    float sq = 0.0;
    for (uint d = tid; d < uint(p.D); d += 128u)
    {
        const float v = x_data[base + d];
        sum += v;
        sq += v * v;
    }

    float sg_s = subgroupAdd(sum);
    if (gl_SubgroupInvocationID == 0u) s_red[gl_SubgroupID] = sg_s;
    barrier();
    const float mean = (p.mode < 2) ? ((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.D)) : 0.0;
    barrier();

    float var_sum = 0.0;
    if (p.mode < 2)
    {
        for (uint d = tid; d < uint(p.D); d += 128u)
        {
            const float diff = x_data[base + d] - mean;
            var_sum += diff * diff;
        }
    }
    else
    {
        var_sum = sq;
    }
    float sg_v = subgroupAdd(var_sum);
    if (gl_SubgroupInvocationID == 0u) s_red[gl_SubgroupID] = sg_v;
    barrier();
    const float inv_std = inversesqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.D) + p.eps);

    for (uint d = tid; d < uint(p.D); d += 128u)
    {
        float v = (x_data[base + d] - mean) * inv_std;
        if (p.mode == 0)
            v = shift_data[d] + v * (1.0 + scale_data[d]);
        else if (p.mode == 1)
            v = v * w_data[d] + b_data[d];
        else if (p.mode == 2)
            v = v * w_data[d];
        else
        {
            v = v * w_data[d];
            v = v / (1.0 + exp(-v));
        }
        y_data[base + d] = v;
    }
}
)GLSL";

// 7. Apply 2x2 RoPE (matching comfy.ldm.flux.math._apply_rope1).
// x: [S, nh, D] (in-place), freqs: [S, D/2, 4] (cos, -sin, sin, cos).
// Local size: (128, 1, 1), Grid: (ceil(S*nh*(D/2)/128), 1, 1).
static const char k_apply_rope[] = R"GLSL(
#version 450
layout(binding = 0) buffer x_blob { float x_data[]; };
layout(binding = 1) readonly buffer f_blob { vec4 f_data[]; };

layout(push_constant) uniform parameter
{
    int S;
    int nh;
    int D;
} p;

void main()
{
    const uint idx = gl_GlobalInvocationID.x;
    const uint half_d = uint(p.D) >> 1;
    const uint total = uint(p.S) * uint(p.nh) * half_d;
    if (idx >= total)
        return;

    const uint d2 = idx % half_d;
    const uint tmp = idx / half_d;
    const uint s = tmp / uint(p.nh);
    const vec4 rot = f_data[s * half_d + d2]; // (c, -s, s, c)
    const uint x_off = idx * 2u;
    const float x0 = x_data[x_off + 0u];
    const float x1 = x_data[x_off + 1u];
    x_data[x_off + 0u] = rot.x * x0 + rot.y * x1;
    x_data[x_off + 1u] = rot.z * x0 + rot.w * x1;
}
)GLSL";

// 8. Residual add with optional per-channel gate: x[m, d] += y[m, d] * (has_gate ? gate[d] : 1.0)
// Or SwiGLU: out[m, d] = silu(in[m, d]) * in[m, d + H] (mode == 2).
static const char k_elem_op[] = R"GLSL(
#version 450
layout(binding = 0) buffer a_blob { float a_data[]; };
layout(binding = 1) readonly buffer b_blob { float b_data[]; };
layout(binding = 2) readonly buffer g_blob { float g_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int D;
    int mode; // 0: a += b, 1: a += b * g[d], 2: a[m,d] = silu(b[m,d]) * b[m,d+D] (SwiGLU), 3: a += g[d] (broadcast bias)
} p;

void main()
{
    const uint idx = gl_GlobalInvocationID.x;
    const uint total = uint(p.M) * uint(p.D);
    if (idx >= total)
        return;
    const uint m = idx / uint(p.D);
    const uint d = idx % uint(p.D);
    if (p.mode == 0)
        a_data[idx] += b_data[idx];
    else if (p.mode == 1)
        a_data[idx] += b_data[idx] * g_data[d];
    else if (p.mode == 2)
    {
        const uint row2 = m * uint(p.D * 2);
        const float gate = b_data[row2 + d];
        const float up = b_data[row2 + uint(p.D) + d];
        a_data[idx] = (gate / (1.0 + exp(-gate))) * up;
    }
    else
        a_data[idx] += g_data[d];
}
)GLSL";

// 9. GPU float buffer slice copy (for 0-roundtrip GPU-resident K/V plane concatenation & history update).
static const char k_copy_f32[] = R"GLSL(
#version 450
layout(binding = 0) readonly buffer src_blob { float src_data[]; };
layout(binding = 1) writeonly buffer dst_blob { float dst_data[]; };

layout(push_constant) uniform parameter
{
    int count;
    int src_off;
    int dst_off;
} p;

void main()
{
    const uint idx = gl_GlobalInvocationID.x;
    if (idx < uint(p.count))
        dst_data[uint(p.dst_off) + idx] = src_data[uint(p.src_off) + idx];
}
)GLSL";

// 10. Direct GPU 3x3 stride-2 pad-1 Conv2d + bias + SiLU (for RelayFlash lr_encoder.layers.{0,2,4}).
static const char k_conv2d_3x3_s2_silu[] = R"GLSL(
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(binding = 0) readonly buffer src_blob { float src_data[]; };
layout(binding = 1) readonly buffer w_blob { float16_t w_data[]; };
layout(binding = 2) readonly buffer bias_blob { float bias_data[]; };
layout(binding = 3) writeonly buffer dst_blob { float dst_data[]; };

layout(push_constant) uniform parameter
{
    int inC;
    int inH;
    int inW;
    int outC;
    int out_hwc; // 0=CHW, 1=HWC
} p;

void main()
{
    const int oH = p.inH >> 1;
    const int oW = p.inW >> 1;
    const int hw = oH * oW;
    const int idx = int(gl_GlobalInvocationID.x);
    if (idx >= p.outC * hw)
        return;

    const int oc = idx / hw;
    const int rem = idx % hw;
    const int oy = rem / oW;
    const int ox = rem % oW;

    float sum = bias_data[oc];
    const int w_oc_base = oc * p.inC * 9;
    const int in_hw = p.inH * p.inW;
    for (int ic = 0; ic < p.inC; ic++)
    {
        const int src_c = ic * in_hw;
        const int w_c = w_oc_base + ic * 9;
        for (int ky = 0; ky < 3; ky++)
        {
            const int iy = oy * 2 - 1 + ky;
            if (iy < 0 || iy >= p.inH) continue;
            const int src_y = src_c + iy * p.inW;
            const int w_y = w_c + ky * 3;
            for (int kx = 0; kx < 3; kx++)
            {
                const int ix = ox * 2 - 1 + kx;
                if (ix < 0 || ix >= p.inW) continue;
                sum += src_data[src_y + ix] * float(w_data[w_y + kx]);
            }
        }
    }
    const float val = sum / (1.0 + exp(-sum));
    if (p.out_hwc == 0)
        dst_data[idx] = val;
    else
        dst_data[rem * p.outC + oc] = val;
}
)GLSL";

// 11. Fused GPU 2x Bicubic upscale + detail * pixel_shuffle(16) + RGB uint8 packing (4 pixels -> 3 uint32s).
// Input:  lr_chw [3, pH, pW] in [-1, 1], res [lat_h * lat_w, 768]
// Output: out_u32 [(out_h * out_w * 3) / 4] (out_w multiple of 4).
static const char k_bicubic2x_ps16[] = R"GLSL(
#version 450
layout(binding = 0) readonly buffer lr_blob { float lr_data[]; };
layout(binding = 1) readonly buffer res_blob { float res_data[]; };
layout(binding = 2) writeonly buffer dst_blob { uint dst_data[]; };

layout(push_constant) uniform parameter
{
    int pH;
    int pW;
    int lat_w;
    int out_h;
    int out_w;
    float detail;
} p;

float bic_w(float x)
{
    x = abs(x);
    if (x <= 1.0) return ((1.25 * x - 2.25) * x) * x + 1.0;
    if (x < 2.0)  return ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0;
    return 0.0;
}

uint eval_ch(int y, int x, int c)
{
    const float gy = (float(y) + 0.5) * 0.5 - 0.5;
    const float gx = (float(x) + 0.5) * 0.5 - 0.5;
    const int iy = int(floor(gy));
    const int ix = int(floor(gx));

    float wy[4], wx[4];
    int sy[4], sx[4];
    float wysum = 0.0, wxsum = 0.0;
    for (int k = 0; k < 4; k++)
    {
        sy[k] = clamp(iy + k - 1, 0, p.pH - 1);
        sx[k] = clamp(ix + k - 1, 0, p.pW - 1);
        wy[k] = bic_w(gy - float(iy + k - 1));
        wx[k] = bic_w(gx - float(ix + k - 1));
        wysum += wy[k];
        wxsum += wx[k];
    }
    const int c_off = c * p.pH * p.pW;
    float acc = 0.0;
    for (int ky = 0; ky < 4; ky++)
    {
        const int row_off = c_off + sy[ky] * p.pW;
        float row_acc = 0.0;
        for (int kx = 0; kx < 4; kx++)
            row_acc += lr_data[row_off + sx[kx]] * wx[kx];
        acc += row_acc * wy[ky];
    }
    const float bic = acc / (wysum * wxsum);
    const int ly = y >> 4;
    const int py = y & 15;
    const int lx = x >> 4;
    const int px_ = x & 15;
    const float r = res_data[(ly * p.lat_w + lx) * 768 + (c * 16 + py) * 16 + px_] * p.detail;
    const float v = clamp((bic + r + 1.0) * 0.5, 0.0, 1.0);
    return uint(clamp(floor(v * 255.0 + 0.5), 0.0, 255.0));
}

void main()
{
    const int qx = int(gl_GlobalInvocationID.x);
    const int y = int(gl_GlobalInvocationID.y);
    const int w4 = p.out_w >> 2;
    if (qx >= w4 || y >= p.out_h)
        return;

    const int x0 = qx << 2;
    const uint r0 = eval_ch(y, x0 + 0, 0), g0 = eval_ch(y, x0 + 0, 1), b0 = eval_ch(y, x0 + 0, 2);
    const uint r1 = eval_ch(y, x0 + 1, 0), g1 = eval_ch(y, x0 + 1, 1), b1 = eval_ch(y, x0 + 1, 2);
    const uint r2 = eval_ch(y, x0 + 2, 0), g2 = eval_ch(y, x0 + 2, 1), b2 = eval_ch(y, x0 + 2, 2);
    const uint r3 = eval_ch(y, x0 + 3, 0), g3 = eval_ch(y, x0 + 3, 1), b3 = eval_ch(y, x0 + 3, 2);

    const int out_base = (y * w4 + qx) * 3;
    dst_data[out_base + 0] = r0 | (g0 << 8) | (b0 << 16) | (r1 << 24);
    dst_data[out_base + 1] = g1 | (b1 << 8) | (r2 << 16) | (g2 << 24);
    dst_data[out_base + 2] = b2 | (r3 << 8) | (g3 << 16) | (b3 << 24);
}
)GLSL";

// 12. Tensor-Core FP16 16x16x16 CoopMat Tiled Window FlashAttention for RelayFlash (Tq=1, D=64, nh=4*kv_h, clamp=0).
// 128 threads (4 subgroups): each workgroup processes a 4x4=16 spatial query tile across ALL 4 Q heads of 1 KV group!
// All 64 queries (16 spatial x 4 Q heads) share 1 single K/V tile load -> 64x less VRAM bandwidth + Tensor Cores!
static const char k_window_attn_flash_cm[] = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(binding = 0) readonly buffer Q_blob { float Q_data[]; };
layout(binding = 1) readonly buffer K_blob { float K_data[]; };
layout(binding = 2) readonly buffer V_blob { float V_data[]; };
layout(binding = 3) writeonly buffer O_blob { float O_data[]; };

layout(push_constant) uniform parameter
{
    int Tk;
    int H;
    int W;
    int nh;
    int kv_h;
    int kh_cond;
    int kw_cond;
    int kh_vid;
    int kw_vid;
    int cond_planes;
    float scale; // 1 / sqrt(64) = 0.125
} p;

shared float16_t Q_smem[4 * 16 * 72];
shared float16_t K_tile[16 * 72];
shared float16_t V_tile[16 * 72];
shared float S_smem[4 * 256];
shared float16_t P_tile[4 * 256];
shared float O_smem[4 * 16 * 64];
shared float s_corr[4 * 16];
shared float s_rsum[4 * 16];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;

    const int tiles_w = (p.W + 3) >> 2;
    const int tile_idx = int(gl_WorkGroupID.x);
    const int kv_head = int(gl_WorkGroupID.y);
    const int ty = tile_idx / tiles_w;
    const int tx = tile_idx % tiles_w;
    const int qy0 = ty * 4;
    const int qx0 = tx * 4;
    const int q_head = kv_head * 4 + sg_id;
    const int hw = p.H * p.W;

    // Load 16 spatial Q vectors (D=64) for this subgroup's Q head into Q_smem, scaled by p.scale
    const int q_smem_base = sg_id * (16 * 72);
    for (int i = 0; i < 32; i++)
    {
        const int elem = lane + i * 32; // 0..1023
        const int r = elem >> 6;        // 0..15
        const int d = elem & 63;        // 0..63
        const int qy = qy0 + (r >> 2);
        const int qx = qx0 + (r & 3);
        float v = 0.0;
        if (qy < p.H && qx < p.W)
            v = Q_data[(((qy * p.W + qx) * p.nh) + q_head) * 64 + d] * p.scale;
        Q_smem[q_smem_base + r * 72 + d] = float16_t(clamp(v, -65504.0, 65504.0));
        O_smem[sg_id * 1024 + elem] = 0.0;
    }
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qm0, qm1, qm2, qm3;
    coopMatLoad(qm0, Q_smem, q_smem_base + 0,  72, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(qm1, Q_smem, q_smem_base + 16, 72, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(qm2, Q_smem, q_smem_base + 32, 72, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(qm3, Q_smem, q_smem_base + 48, 72, gl_CooperativeMatrixLayoutRowMajor);

    float row_max = -3.402823e+38f;
    float row_sum = 0.0;
    const float LOG2E = 1.4426950408889634f;
    const int s_base = sg_id * 256;
    const int o_base = sg_id * 1024;

    for (int pl = 0; pl < p.Tk; pl++)
    {
        const bool is_vid = (p.cond_planes > 0) && (pl >= p.cond_planes);
        const int wh = is_vid ? p.kh_vid : p.kh_cond;
        const int ww = is_vid ? p.kw_vid : p.kw_cond;
        const int half_h = wh >> 1;
        const int half_w = ww >> 1;

        const int ky_min = max(0, qy0 - half_h);
        const int ky_max = min(p.H, qy0 + 3 - half_h + wh);
        const int kx_min = max(0, qx0 - half_w);
        const int kx_max = min(p.W, qx0 + 3 - half_w + ww);
        const int pl_base = pl * hw;

        for (int ky = ky_min; ky < ky_max; ky++)
        {
            const int row_base = pl_base + ky * p.W;
            for (int kx_blk = kx_min; kx_blk < kx_max; kx_blk += 16)
            {
                // Cooperative load of 16 K and 16 V vectors (16x64 = 1024 elems, 128 threads -> 8 elems/thread)
                for (int i = 0; i < 8; i++)
                {
                    const int elem = tid + i * 128;
                    const int j = elem >> 6;
                    const int d = elem & 63;
                    const int kx = kx_blk + j;
                    if (kx < kx_max)
                    {
                        const int off = ((row_base + kx) * p.kv_h + kv_head) * 64 + d;
                        K_tile[j * 72 + d] = float16_t(clamp(K_data[off], -65504.0, 65504.0));
                        V_tile[j * 72 + d] = float16_t(clamp(V_data[off], -65504.0, 65504.0));
                    }
                    else
                    {
                        K_tile[j * 72 + d] = float16_t(0.0);
                        V_tile[j * 72 + d] = float16_t(0.0);
                    }
                }
                barrier();

                // S = Q * K^T (16x16 FP32 acc)
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s_acc =
                    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> km;
                coopMatLoad(km, K_tile, 0,  72, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm0, km, s_acc);
                coopMatLoad(km, K_tile, 16, 72, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm1, km, s_acc);
                coopMatLoad(km, K_tile, 32, 72, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm2, km, s_acc);
                coopMatLoad(km, K_tile, 48, 72, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm3, km, s_acc);
                coopMatStore(s_acc, S_smem, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

                // Per-query exact window mask + online softmax (lanes 0..15 own rows 0..15)
                if (lane < 16)
                {
                    const int r = lane;
                    const int qy = qy0 + (r >> 2);
                    const int qx = qx0 + (r & 3);
                    const int y_lo = qy - half_h;
                    const int x_lo = qx - half_w;
                    const bool y_ok = (ky >= y_lo) && (ky < y_lo + wh);

                    float tmax = -3.402823e+38f;
                    if (y_ok)
                    {
                        for (int j = 0; j < 16; j++)
                        {
                            const int kx = kx_blk + j;
                            if (kx < kx_max && kx >= x_lo && kx < x_lo + ww)
                                tmax = max(tmax, S_smem[s_base + r * 16 + j]);
                        }
                    }

                    if (tmax > -1.0e30f)
                    {
                        const float new_max = max(row_max, tmax);
                        const float corr = exp2((row_max - new_max) * LOG2E);
                        float tsum = 0.0;
                        for (int j = 0; j < 16; j++)
                        {
                            const int kx = kx_blk + j;
                            float pr = 0.0;
                            if (kx < kx_max && kx >= x_lo && kx < x_lo + ww)
                                pr = exp2((S_smem[s_base + r * 16 + j] - new_max) * LOG2E);
                            P_tile[s_base + r * 16 + j] = float16_t(pr);
                            tsum += pr;
                        }
                        row_sum = row_sum * corr + tsum;
                        row_max = new_max;
                        s_corr[sg_id * 16 + r] = corr;
                    }
                    else
                    {
                        for (int j = 0; j < 16; j++)
                            P_tile[s_base + r * 16 + j] = float16_t(0.0);
                        s_corr[sg_id * 16 + r] = 1.0;
                    }
                }
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

                // O = corr * O + P * V (4 tiles of 16x16 along D=64)
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pm;
                coopMatLoad(pm, P_tile, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                for (int d_blk = 0; d_blk < 4; d_blk++)
                {
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vm;
                    coopMatLoad(vm, V_tile, d_blk * 16, 72, gl_CooperativeMatrixLayoutRowMajor);
                    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> pv =
                        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
                    pv = coopMatMulAdd(pm, vm, pv);
                    coopMatStore(pv, S_smem, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                    for (int e = 0; e < 8; e++)
                    {
                        const int li = lane + e * 32;
                        const int r = li >> 4;
                        const int dc = d_blk * 16 + (li & 15);
                        const float c = s_corr[sg_id * 16 + r];
                        O_smem[o_base + r * 64 + dc] = O_smem[o_base + r * 64 + dc] * c + S_smem[s_base + li];
                    }
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                }
                barrier();
            }
        }
    }

    if (lane < 16)
        s_rsum[sg_id * 16 + lane] = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    for (int i = 0; i < 32; i++)
    {
        const int elem = lane + i * 32;
        const int r = elem >> 6;
        const int d = elem & 63;
        const int qy = qy0 + (r >> 2);
        const int qx = qx0 + (r & 3);
        if (qy < p.H && qx < p.W)
            O_data[(((qy * p.W + qx) * p.nh) + q_head) * 64 + d] = O_smem[o_base + elem] * s_rsum[sg_id * 16 + r];
    }
}
)GLSL";

// 13. Tensor-Core FP16 16x16x16 CoopMat Tiled 3D Window FlashAttention for RelayVSR Wan (D=128, nh=kv_h, clamp=1).
// 128 threads (4 subgroups) per (qt, 8x8 spatial block, head): 4 subgroups each own a 4x4=16 spatial tile
// and SHARE a single K/V tile load -> 64x less VRAM bandwidth + 4x better load latency hiding + Tensor Cores!
static const char k_window_attn_wan_cm[] = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(binding = 0) readonly buffer Q_blob { float Q_data[]; };
layout(binding = 1) readonly buffer K_blob { float K_data[]; };
layout(binding = 2) readonly buffer V_blob { float V_data[]; };
layout(binding = 3) writeonly buffer O_blob { float O_data[]; };

layout(push_constant) uniform parameter
{
    int Tq;
    int Tk;
    int H;
    int W;
    int nh;
    int temporal_window;
    int kh;
    int kw;
    float scale; // 1 / sqrt(128)
} p;

shared float16_t K_tile[16 * 136];
shared float16_t V_tile[16 * 136];
shared float S_smem[4 * 256];
shared float16_t P_tile[4 * 256];
shared float O_smem[4 * 16 * 128];
shared float s_corr[4 * 16];
shared float s_rsum[4 * 16];

void main()
{
    const int tid = int(gl_LocalInvocationID.x); // 0..127
    const int sg_id = tid >> 5;                  // 0..3 -> 2x2 layout of 4x4 tiles inside 8x8 block
    const int lane = tid & 31;

    const int blocks_w = (p.W + 7) >> 3;
    const int blocks_h = (p.H + 7) >> 3;
    const int blocks_per_frame = blocks_h * blocks_w;

    const int wg_x = int(gl_WorkGroupID.x);
    const int head = int(gl_WorkGroupID.y);
    const int qt = wg_x / blocks_per_frame;
    const int blk_idx = wg_x % blocks_per_frame;
    const int by = blk_idx / blocks_w;
    const int bx = blk_idx % blocks_w;
    const int blk_y0 = by * 8;
    const int blk_x0 = bx * 8;
    const int qy0 = blk_y0 + (sg_id >> 1) * 4;
    const int qx0 = blk_x0 + (sg_id & 1) * 4;
    const int hw = p.H * p.W;
    const int s_base = sg_id * 256;
    const int o_base = sg_id * 2048;

    // Load each subgroup's 4x4 Q tile into registers sequentially via K_tile (only once at startup)
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qm0, qm1, qm2, qm3, qm4, qm5, qm6, qm7;
    for (int s = 0; s < 4; s++)
    {
        if (sg_id == s)
        {
            for (int i = 0; i < 64; i++)
            {
                const int elem = lane + i * 32;
                const int r = elem >> 7;
                const int d = elem & 127;
                const int qy = qy0 + (r >> 2);
                const int qx = qx0 + (r & 3);
                float v = 0.0;
                if (qy < p.H && qx < p.W)
                    v = Q_data[((((qt * hw + qy * p.W + qx) * p.nh) + head) * 128) + d] * p.scale;
                K_tile[r * 136 + d] = float16_t(clamp(v, -65504.0, 65504.0));
                O_smem[o_base + elem] = 0.0;
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            coopMatLoad(qm0, K_tile, 0,   136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm1, K_tile, 16,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm2, K_tile, 32,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm3, K_tile, 48,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm4, K_tile, 64,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm5, K_tile, 80,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm6, K_tile, 96,  136, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(qm7, K_tile, 112, 136, gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
    }

    const int wh = min(p.kh, p.H);
    const int ww = min(p.kw, p.W);
    const int half_h = wh >> 1;
    const int half_w = ww >> 1;

    const int ky_min = clamp(blk_y0 - half_h, 0, p.H - wh);
    const int ky_max = clamp(min(blk_y0 + 7, p.H - 1) - half_h, 0, p.H - wh) + wh;
    const int kx_min = clamp(blk_x0 - half_w, 0, p.W - ww);
    const int kx_max = clamp(min(blk_x0 + 7, p.W - 1) - half_w, 0, p.W - ww) + ww;

    const int last_plane = qt + p.Tk - p.Tq;
    const int first_plane = max(0, last_plane - p.temporal_window + 1);

    float row_max = -3.402823e+38f;
    float row_sum = 0.0;
    const float LOG2E = 1.4426950408889634f;

    for (int pl = first_plane; pl <= last_plane; pl++)
    {
        const int pl_base = pl * hw;
        for (int ky = ky_min; ky < ky_max; ky++)
        {
            const int row_base = pl_base + ky * p.W;
            for (int kx_blk = kx_min; kx_blk < kx_max; kx_blk += 16)
            {
                // Cooperative load of 16 K and 16 V vectors (2048 elems / 128 threads = 16 elems/thread!)
                for (int i = 0; i < 16; i++)
                {
                    const int elem = tid + i * 128;
                    const int j = elem >> 7;
                    const int d = elem & 127;
                    const int kx = kx_blk + j;
                    if (kx < kx_max)
                    {
                        const int off = ((row_base + kx) * p.nh + head) * 128 + d;
                        K_tile[j * 136 + d] = float16_t(clamp(K_data[off], -65504.0, 65504.0));
                        V_tile[j * 136 + d] = float16_t(clamp(V_data[off], -65504.0, 65504.0));
                    }
                    else
                    {
                        K_tile[j * 136 + d] = float16_t(0.0);
                        V_tile[j * 136 + d] = float16_t(0.0);
                    }
                }
                barrier();

                // S = Q * K^T (16x16 FP32 acc, K=128 = 8 steps)
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s_acc =
                    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> km;
                coopMatLoad(km, K_tile, 0,   136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm0, km, s_acc);
                coopMatLoad(km, K_tile, 16,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm1, km, s_acc);
                coopMatLoad(km, K_tile, 32,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm2, km, s_acc);
                coopMatLoad(km, K_tile, 48,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm3, km, s_acc);
                coopMatLoad(km, K_tile, 64,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm4, km, s_acc);
                coopMatLoad(km, K_tile, 80,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm5, km, s_acc);
                coopMatLoad(km, K_tile, 96,  136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm6, km, s_acc);
                coopMatLoad(km, K_tile, 112, 136, gl_CooperativeMatrixLayoutColumnMajor); s_acc = coopMatMulAdd(qm7, km, s_acc);
                coopMatStore(s_acc, S_smem, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

                // Per-query exact clamped window mask + online softmax
                if (lane < 16)
                {
                    const int r = lane;
                    const int qy = min(qy0 + (r >> 2), p.H - 1);
                    const int qx = min(qx0 + (r & 3), p.W - 1);
                    const int y_lo = clamp(qy - half_h, 0, p.H - wh);
                    const int x_lo = clamp(qx - half_w, 0, p.W - ww);
                    const bool y_ok = (ky >= y_lo) && (ky < y_lo + wh);

                    float tmax = -3.402823e+38f;
                    if (y_ok)
                    {
                        for (int j = 0; j < 16; j++)
                        {
                            const int kx = kx_blk + j;
                            if (kx < kx_max && kx >= x_lo && kx < x_lo + ww)
                                tmax = max(tmax, S_smem[s_base + r * 16 + j]);
                        }
                    }

                    if (tmax > -1.0e30f)
                    {
                        const float new_max = max(row_max, tmax);
                        const float corr = exp2((row_max - new_max) * LOG2E);
                        float tsum = 0.0;
                        for (int j = 0; j < 16; j++)
                        {
                            const int kx = kx_blk + j;
                            float pr = 0.0;
                            if (kx < kx_max && kx >= x_lo && kx < x_lo + ww)
                                pr = exp2((S_smem[s_base + r * 16 + j] - new_max) * LOG2E);
                            P_tile[s_base + r * 16 + j] = float16_t(pr);
                            tsum += pr;
                        }
                        row_sum = row_sum * corr + tsum;
                        row_max = new_max;
                        s_corr[sg_id * 16 + r] = corr;
                    }
                    else
                    {
                        for (int j = 0; j < 16; j++)
                            P_tile[s_base + r * 16 + j] = float16_t(0.0);
                        s_corr[sg_id * 16 + r] = 1.0;
                    }
                }
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

                // O = corr * O + P * V (8 tiles of 16x16 along D=128)
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pm;
                coopMatLoad(pm, P_tile, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                for (int d_blk = 0; d_blk < 8; d_blk++)
                {
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vm;
                    coopMatLoad(vm, V_tile, d_blk * 16, 136, gl_CooperativeMatrixLayoutRowMajor);
                    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> pv =
                        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
                    pv = coopMatMulAdd(pm, vm, pv);
                    coopMatStore(pv, S_smem, s_base, 16, gl_CooperativeMatrixLayoutRowMajor);
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                    for (int e = 0; e < 8; e++)
                    {
                        const int li = lane + e * 32;
                        const int r = li >> 4;
                        const int dc = d_blk * 16 + (li & 15);
                        const float c = s_corr[sg_id * 16 + r];
                        O_smem[o_base + r * 128 + dc] = O_smem[o_base + r * 128 + dc] * c + S_smem[s_base + li];
                    }
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                }
                barrier();
            }
        }
    }

    if (lane < 16)
        s_rsum[sg_id * 16 + lane] = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

    for (int i = 0; i < 64; i++)
    {
        const int elem = lane + i * 32;
        const int r = elem >> 7;
        const int d = elem & 127;
        const int qy = qy0 + (r >> 2);
        const int qx = qx0 + (r & 3);
        if (qy < p.H && qx < p.W)
            O_data[((((qt * hw + qy * p.W + qx) * p.nh) + head) * 128) + d] = O_smem[o_base + elem] * s_rsum[sg_id * 16 + r];
    }
}
)GLSL";

} // namespace vsr_shaders
} // namespace h3
