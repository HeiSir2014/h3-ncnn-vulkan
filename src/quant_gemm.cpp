// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#include "quant_gemm.h"
#include "vk_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "gpu.h"
#include "pipeline.h"
#endif

namespace qwenimage {

namespace {

constexpr int kQTypeQ8_0 = 1;
constexpr int kQTypeQ4_1 = 3;
constexpr int kQTypeQ2_1 = 4;
constexpr int kQTypeQ4_SQ = 5; // SmoothQuant Q4_INT (4-bit symmetric [-7..7] * uint8 sub_scale[G=32] -> int8)
constexpr int kQTypeQ8_SQ = 6; // SmoothQuant Q8_PC  (per-channel int8 + smooth_inv_s[K])

inline float fp16_bits_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (mant == 0)
        {
            bits = sign;
        }
        else
        {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0)
            {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    }
    else if (exp == 31)
    {
        bits = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

#if NCNN_VULKAN

// High-throughput SIMT Q8_0 GEMM (group_size = 32):
// 64x128x32 tile, 16x16 workgroup (256 threads), 4x8 register tile, f16vec4 SMEM (12.8 KB),
// concurrent A/B loading across warps, outer-product FP16 FMA with FP32 accumulation.
static const char k_quant_gemm_q8_shader[] = R"glsl(
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uvec4 qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared f16vec4 A_tile[32][17];
shared float16_t B_tile[32][136];

f16vec4 unpack_i8x4_sc(uint w, float16_t sc)
{
    const int s = int(w);
    return f16vec4(
        float16_t(bitfieldExtract(s, 0, 8)),
        float16_t(bitfieldExtract(s, 8, 8)),
        float16_t(bitfieldExtract(s, 16, 8)),
        float16_t(bitfieldExtract(s, 24, 8))
    ) * sc;
}

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    vec4 acc0[4];
    vec4 acc1[4];
    for (int i = 0; i < 4; i++)
    {
        acc0[i] = vec4(0.0);
        acc1[i] = vec4(0.0);
    }

    const int k_v4_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        if (tid < 128)
        {
            const int rb = tid >> 3;
            const int kg = tid & 7;
            const int kl = kg << 2;
            const int gmb = (block_m >> 2) + rb;
            const int M4 = p.M >> 2;
            if (gmb < M4)
            {
                const int row_base = gmb * p.K + k_base + kl;
                A_tile[kl + 0][rb] = f16vec4(buffer_ld4(bottom_blob_data, row_base + 0));
                A_tile[kl + 1][rb] = f16vec4(buffer_ld4(bottom_blob_data, row_base + 1));
                A_tile[kl + 2][rb] = f16vec4(buffer_ld4(bottom_blob_data, row_base + 2));
                A_tile[kl + 3][rb] = f16vec4(buffer_ld4(bottom_blob_data, row_base + 3));
            }
            else
            {
                A_tile[kl + 0][rb] = f16vec4(0.0);
                A_tile[kl + 1][rb] = f16vec4(0.0);
                A_tile[kl + 2][rb] = f16vec4(0.0);
                A_tile[kl + 3][rb] = f16vec4(0.0);
            }
        }
        else
        {
            const int row = tid - 128;
            const int gn = block_n + row;
            if (gn < p.N)
            {
                const int s_idx = gn * p.groups_per_row + g;
                const vec2 sp = unpackHalf2x16(scales_data[s_idx >> 1]);
                const float16_t sc = float16_t(((s_idx & 1) == 0) ? sp.x : sp.y);
                const int base = gn * k_v4_stride + (g << 1);
                const uvec4 qv0 = qdata_data[base + 0];
                const uvec4 qv1 = qdata_data[base + 1];
                f16vec4 t;
                t = unpack_i8x4_sc(qv0.x, sc); B_tile[0][row]=t.x; B_tile[1][row]=t.y; B_tile[2][row]=t.z; B_tile[3][row]=t.w;
                t = unpack_i8x4_sc(qv0.y, sc); B_tile[4][row]=t.x; B_tile[5][row]=t.y; B_tile[6][row]=t.z; B_tile[7][row]=t.w;
                t = unpack_i8x4_sc(qv0.z, sc); B_tile[8][row]=t.x; B_tile[9][row]=t.y; B_tile[10][row]=t.z; B_tile[11][row]=t.w;
                t = unpack_i8x4_sc(qv0.w, sc); B_tile[12][row]=t.x; B_tile[13][row]=t.y; B_tile[14][row]=t.z; B_tile[15][row]=t.w;
                t = unpack_i8x4_sc(qv1.x, sc); B_tile[16][row]=t.x; B_tile[17][row]=t.y; B_tile[18][row]=t.z; B_tile[19][row]=t.w;
                t = unpack_i8x4_sc(qv1.y, sc); B_tile[20][row]=t.x; B_tile[21][row]=t.y; B_tile[22][row]=t.z; B_tile[23][row]=t.w;
                t = unpack_i8x4_sc(qv1.z, sc); B_tile[24][row]=t.x; B_tile[25][row]=t.y; B_tile[26][row]=t.z; B_tile[27][row]=t.w;
                t = unpack_i8x4_sc(qv1.w, sc); B_tile[28][row]=t.x; B_tile[29][row]=t.y; B_tile[30][row]=t.z; B_tile[31][row]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][row] = float16_t(0.0);
            }
        }
#else
        for (int i = 0; i < 2; i++)
        {
            const int idx = tid + i * 256;
            const int rb = idx >> 5;
            const int kl = idx & 31;
            const int gm0 = block_m + (rb << 2);
            const int k = k_base + kl;
            A_tile[kl][rb] = f16vec4(
                (gm0 + 0 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 0) * p.K + k)) : 0.0,
                (gm0 + 1 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 1) * p.K + k)) : 0.0,
                (gm0 + 2 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 2) * p.K + k)) : 0.0,
                (gm0 + 3 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 3) * p.K + k)) : 0.0
            );
        }
        if (tid < 128)
        {
            const int gn = block_n + tid;
            if (gn < p.N)
            {
                const int s_idx = gn * p.groups_per_row + g;
                const vec2 sp = unpackHalf2x16(scales_data[s_idx >> 1]);
                const float16_t sc = float16_t(((s_idx & 1) == 0) ? sp.x : sp.y);
                const int base = gn * k_v4_stride + (g << 1);
                const uvec4 qv0 = qdata_data[base + 0];
                const uvec4 qv1 = qdata_data[base + 1];
                f16vec4 t;
                t = unpack_i8x4_sc(qv0.x, sc); B_tile[0][tid]=t.x; B_tile[1][tid]=t.y; B_tile[2][tid]=t.z; B_tile[3][tid]=t.w;
                t = unpack_i8x4_sc(qv0.y, sc); B_tile[4][tid]=t.x; B_tile[5][tid]=t.y; B_tile[6][tid]=t.z; B_tile[7][tid]=t.w;
                t = unpack_i8x4_sc(qv0.z, sc); B_tile[8][tid]=t.x; B_tile[9][tid]=t.y; B_tile[10][tid]=t.z; B_tile[11][tid]=t.w;
                t = unpack_i8x4_sc(qv0.w, sc); B_tile[12][tid]=t.x; B_tile[13][tid]=t.y; B_tile[14][tid]=t.z; B_tile[15][tid]=t.w;
                t = unpack_i8x4_sc(qv1.x, sc); B_tile[16][tid]=t.x; B_tile[17][tid]=t.y; B_tile[18][tid]=t.z; B_tile[19][tid]=t.w;
                t = unpack_i8x4_sc(qv1.y, sc); B_tile[20][tid]=t.x; B_tile[21][tid]=t.y; B_tile[22][tid]=t.z; B_tile[23][tid]=t.w;
                t = unpack_i8x4_sc(qv1.z, sc); B_tile[24][tid]=t.x; B_tile[25][tid]=t.y; B_tile[26][tid]=t.z; B_tile[27][tid]=t.w;
                t = unpack_i8x4_sc(qv1.w, sc); B_tile[28][tid]=t.x; B_tile[29][tid]=t.y; B_tile[30][tid]=t.z; B_tile[31][tid]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][tid] = float16_t(0.0);
            }
        }
#endif

        barrier();

        const int n0 = lx << 3;
        f16vec4 kacc0[4];
        f16vec4 kacc1[4];
        for (int i = 0; i < 4; i++)
        {
            kacc0[i] = f16vec4(0.0);
            kacc1[i] = f16vec4(0.0);
        }
        for (int k = 0; k < 32; k++)
        {
            const f16vec4 a = A_tile[k][ly];
            const f16vec4 b0 = f16vec4(B_tile[k][n0 + 0], B_tile[k][n0 + 1], B_tile[k][n0 + 2], B_tile[k][n0 + 3]);
            const f16vec4 b1 = f16vec4(B_tile[k][n0 + 4], B_tile[k][n0 + 5], B_tile[k][n0 + 6], B_tile[k][n0 + 7]);
            kacc0[0] = fma(f16vec4(a.x), b0, kacc0[0]);
            kacc1[0] = fma(f16vec4(a.x), b1, kacc1[0]);
            kacc0[1] = fma(f16vec4(a.y), b0, kacc0[1]);
            kacc1[1] = fma(f16vec4(a.y), b1, kacc1[1]);
            kacc0[2] = fma(f16vec4(a.z), b0, kacc0[2]);
            kacc1[2] = fma(f16vec4(a.z), b1, kacc1[2]);
            kacc0[3] = fma(f16vec4(a.w), b0, kacc0[3]);
            kacc1[3] = fma(f16vec4(a.w), b1, kacc1[3]);
        }
        for (int i = 0; i < 4; i++)
        {
            acc0[i] += vec4(kacc0[i]);
            acc1[i] += vec4(kacc1[i]);
        }

        barrier();
    }

    const int gn0 = block_n + (lx << 3);
#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    if (gmb < M4)
    {
        if (gn0 + 0 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 0, afpvec4(acc0[0].x, acc0[1].x, acc0[2].x, acc0[3].x));
        if (gn0 + 1 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 1, afpvec4(acc0[0].y, acc0[1].y, acc0[2].y, acc0[3].y));
        if (gn0 + 2 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 2, afpvec4(acc0[0].z, acc0[1].z, acc0[2].z, acc0[3].z));
        if (gn0 + 3 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 3, afpvec4(acc0[0].w, acc0[1].w, acc0[2].w, acc0[3].w));
        if (gn0 + 4 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 4, afpvec4(acc1[0].x, acc1[1].x, acc1[2].x, acc1[3].x));
        if (gn0 + 5 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 5, afpvec4(acc1[0].y, acc1[1].y, acc1[2].y, acc1[3].y));
        if (gn0 + 6 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 6, afpvec4(acc1[0].z, acc1[1].z, acc1[2].z, acc1[3].z));
        if (gn0 + 7 < p.N) buffer_st4(top_blob_data, gmb * p.N + gn0 + 7, afpvec4(acc1[0].w, acc1[1].w, acc1[2].w, acc1[3].w));
    }
#else
    const int gm0 = block_m + (ly << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        if (gn0 + 0 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 0, afp(acc0[i].x));
        if (gn0 + 1 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 1, afp(acc0[i].y));
        if (gn0 + 2 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 2, afp(acc0[i].z));
        if (gn0 + 3 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 3, afp(acc0[i].w));
        if (gn0 + 4 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 4, afp(acc1[i].x));
        if (gn0 + 5 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 5, afp(acc1[i].y));
        if (gn0 + 6 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 6, afp(acc1[i].z));
        if (gn0 + 7 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 7, afp(acc1[i].w));
    }
#endif
}
)glsl";

// Tiled 64x64x32 Shared-Memory Q4_1 GEMM (group_size = 32, 16x16 workgroup, 4x4 thread tile)
static const char k_quant_gemm_q4_1_shader[] = R"glsl(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float A_tile[64][33];
shared float B_tile[64][33];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;

    const int k_u32_stride = p.K >> 3;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

        // Cooperative load A_tile[64][32]
#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 2; i++)
            {
                const int idx = tid + i * 256;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col));
                    A_tile[r0 + 0][col] = v.x;
                    A_tile[r0 + 1][col] = v.y;
                    A_tile[r0 + 2][col] = v.z;
                    A_tile[r0 + 3][col] = v.w;
                }
                else
                {
                    A_tile[r0 + 0][col] = 0.0;
                    A_tile[r0 + 1][col] = 0.0;
                    A_tile[r0 + 2][col] = 0.0;
                    A_tile[r0 + 3][col] = 0.0;
                }
            }
        }
#else
        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            if (gm < p.M)
                A_tile[row][col] = float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col));
            else
                A_tile[row][col] = 0.0;
        }
#endif

        // Cooperative load + dequant B_tile[64][32] (1 uint32 = 8 nibbles per thread)
        {
            const int row = tid >> 2;
            const int ucol = tid & 3;
            const int gn = block_n + row;
            const int c0 = ucol << 3;
            if (gn < p.N)
            {
                const vec2 sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = sm.x;
                const float mn = sm.y;
                const uint packed = qdata_data[gn * k_u32_stride + (g << 2) + ucol];
                B_tile[row][c0 + 0] = float((packed >> 0)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 1] = float((packed >> 4)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 2] = float((packed >> 8)  & 0xFu) * sc + mn;
                B_tile[row][c0 + 3] = float((packed >> 12) & 0xFu) * sc + mn;
                B_tile[row][c0 + 4] = float((packed >> 16) & 0xFu) * sc + mn;
                B_tile[row][c0 + 5] = float((packed >> 20) & 0xFu) * sc + mn;
                B_tile[row][c0 + 6] = float((packed >> 24) & 0xFu) * sc + mn;
                B_tile[row][c0 + 7] = float((packed >> 28) & 0xFu) * sc + mn;
            }
            else
            {
                for (int j = 0; j < 8; j++)
                    B_tile[row][c0 + j] = 0.0;
            }
        }

        barrier();

        const int m0 = ly << 2;
        const int n0 = lx << 2;
        for (int k = 0; k < 32; k++)
        {
            const float a0 = A_tile[m0 + 0][k];
            const float a1 = A_tile[m0 + 1][k];
            const float a2 = A_tile[m0 + 2][k];
            const float a3 = A_tile[m0 + 3][k];

            const float b0 = B_tile[n0 + 0][k];
            const float b1 = B_tile[n0 + 1][k];
            const float b2 = B_tile[n0 + 2][k];
            const float b3 = B_tile[n0 + 3][k];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        barrier();
    }

#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    const int gn0 = block_n + (lx << 2);
    if (gmb < M4)
    {
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]));
        }
    }
#else
    const int gm0 = block_m + (ly << 2);
    const int gn0 = block_n + (lx << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st1(top_blob_data, gm * p.N + gn, afp(acc[i][j]));
        }
    }
#endif
}
)glsl";

// Stage 2+: Autotuned Winner VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q8_0 GEMM
// 4 Subgroups (128 threads) per 64x128x32 tile -> 2x2 subgroups, each owning 2x4 (32x64) = 8 coopmats
// 19.5 KB SMEM + padded stride=40 maximizes Ada Lovelace SM occupancy while keeping 16 MMA/barrier
static const char k_quant_gemm_q8_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 40];
shared float16_t B_tile[128 * 40];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1; // 0..1 (2 rows of 32 = 64)
    const int sg_n = sg_id & 1;  // 0..1 (2 cols of 64 = 128)

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int k_u32_stride = p.K >> 2;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 40 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row * 40 + col] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 3;
            const int ucol = idx & 7;
            const int gn = block_n + row;
            const int c0 = row * 40 + (ucol << 2);
            if (gn < p.N)
            {
                float sc = 0.0;
                if (ucol == 0)
                {
                    const int s_idx = gn * p.groups_per_row + g;
                    const vec2 sp = unpackHalf2x16(scales_data[s_idx >> 1]);
                    sc = ((s_idx & 1) == 0) ? sp.x : sp.y;
                }
                sc = subgroupShuffle(sc, uint(lane & ~7));
                const int packed = int(qdata_data[gn * k_u32_stride + (g << 3) + ucol]);
                B_tile[c0 + 0] = float16_t(float(bitfieldExtract(packed, 0, 8)) * sc);
                B_tile[c0 + 1] = float16_t(float(bitfieldExtract(packed, 8, 8)) * sc);
                B_tile[c0 + 2] = float16_t(float(bitfieldExtract(packed, 16, 8)) * sc);
                B_tile[c0 + 3] = float16_t(float(bitfieldExtract(packed, 24, 8)) * sc);
            }
            else
            {
                B_tile[c0 + 0] = float16_t(0.0);
                B_tile[c0 + 1] = float16_t(0.0);
                B_tile[c0 + 2] = float16_t(0.0);
                B_tile[c0 + 3] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b2;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, afp(C_scratch[sg_base + li])); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE(acc00, 0,  0)
    STORE_TILE(acc01, 0,  16)
    STORE_TILE(acc02, 0,  32)
    STORE_TILE(acc03, 0,  48)
    STORE_TILE(acc10, 16, 0)
    STORE_TILE(acc11, 16, 16)
    STORE_TILE(acc12, 16, 32)
    STORE_TILE(acc13, 16, 48)
    #undef STORE_TILE
}
)glsl";

// Stage 2+: Autotuned Winner VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q4_1 GEMM
// 4 Subgroups (128 threads) per 64x128x32 tile -> 2x2 subgroups, 8 coopmats/subgroup, 19.5 KB SMEM
static const char k_quant_gemm_q4_1_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 40];
shared float16_t B_tile[128 * 40];
shared float C_scratch[4 * 256];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1; // 0..1 (2 rows of 32 = 64)
    const int sg_n = sg_id & 1;  // 0..1 (2 cols of 64 = 128)

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    const int k_u32_stride = p.K >> 3;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 40 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 40 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 40 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row * 40 + col] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        for (int i = 0; i < 4; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 2;
            const int ucol = idx & 3;
            const int gn = block_n + row;
            const int c0 = row * 40 + (ucol << 3);
            if (gn < p.N)
            {
                vec2 sm = vec2(0.0);
                if (ucol == 0)
                    sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = subgroupShuffle(sm.x, uint(lane & ~3));
                const float mn = subgroupShuffle(sm.y, uint(lane & ~3));
                const f16vec2 sc2 = f16vec2(float16_t(sc));
                const f16vec2 mn2 = f16vec2(float16_t(mn));
                const uint packed = qdata_data[gn * k_u32_stride + (g << 2) + ucol];
                const f16vec2 w0 = fma(f16vec2(float16_t(packed & 0xFu),         float16_t((packed >> 4)  & 0xFu)), sc2, mn2);
                const f16vec2 w1 = fma(f16vec2(float16_t((packed >> 8)  & 0xFu), float16_t((packed >> 12) & 0xFu)), sc2, mn2);
                const f16vec2 w2 = fma(f16vec2(float16_t((packed >> 16) & 0xFu), float16_t((packed >> 20) & 0xFu)), sc2, mn2);
                const f16vec2 w3 = fma(f16vec2(float16_t((packed >> 24) & 0xFu), float16_t((packed >> 28) & 0xFu)), sc2, mn2);
                B_tile[c0 + 0] = w0.x; B_tile[c0 + 1] = w0.y;
                B_tile[c0 + 2] = w1.x; B_tile[c0 + 3] = w1.y;
                B_tile[c0 + 4] = w2.x; B_tile[c0 + 5] = w2.y;
                B_tile[c0 + 6] = w3.x; B_tile[c0 + 7] = w3.y;
            }
            else
            {
                for (int j = 0; j < 8; j++)
                    B_tile[c0 + j] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b2;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 40 + k_off, 40, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, afp(C_scratch[sg_base + li])); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE(acc00, 0,  0)
    STORE_TILE(acc01, 0,  16)
    STORE_TILE(acc02, 0,  32)
    STORE_TILE(acc03, 0,  48)
    STORE_TILE(acc10, 16, 0)
    STORE_TILE(acc11, 16, 16)
    STORE_TILE(acc12, 16, 32)
    STORE_TILE(acc13, 16, 48)
    #undef STORE_TILE
}
)glsl";

// Stage 2: VK_KHR_cooperative_matrix (fp16 16x16x16 -> fp32 acc) Q2_1 GEMM
// 128 threads, 64x64x32 tile -> 64 rows x 2 uint32/row = EXACTLY 1 uint32 (16 x 2-bit weights) per thread!
static const char k_quant_gemm_q2_1_coopmat_shader[] = R"glsl(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_cooperative_matrix : require

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float16_t A_tile[64 * 32];
shared float16_t B_tile[64 * 32];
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

    const int k_u32_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 4; i++)
            {
                const int idx = tid + i * 128;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = clamp(vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col)), -65504.0, 65504.0);
                    A_tile[(r0 + 0) * 32 + col] = float16_t(v.x);
                    A_tile[(r0 + 1) * 32 + col] = float16_t(v.y);
                    A_tile[(r0 + 2) * 32 + col] = float16_t(v.z);
                    A_tile[(r0 + 3) * 32 + col] = float16_t(v.w);
                }
                else
                {
                    A_tile[(r0 + 0) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 1) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 2) * 32 + col] = float16_t(0.0);
                    A_tile[(r0 + 3) * 32 + col] = float16_t(0.0);
                }
            }
        }
#else
        for (int i = 0; i < 16; i++)
        {
            const int idx = tid + i * 128;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[idx] = (gm < p.M) ? float16_t(clamp(float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)), -65504.0, 65504.0)) : float16_t(0.0);
        }
#endif

        // Exactly 1 uint32 (= 16 x 2-bit weights) per thread across 128 threads -> covers 64 x 32!
        {
            const int row = tid >> 1;
            const int ucol = tid & 1;
            const int gn = block_n + row;
            const int c0 = (row << 5) + (ucol << 4);
            if (gn < p.N)
            {
                const vec2 sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = sm.x;
                const float mn = sm.y;
                const uint packed = qdata_data[gn * k_u32_stride + (g << 1) + ucol];
                for (int j = 0; j < 16; j++)
                    B_tile[c0 + j] = float16_t(float((packed >> (j * 2)) & 3u) * sc + mn);
            }
            else
            {
                for (int j = 0; j < 16; j++)
                    B_tile[c0 + j] = float16_t(0.0);
            }
        }

        barrier();

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 16;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a1;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b1;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 32 + k_off, 32, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 32 + k_off, 32, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 32 + 0)  * 32 + k_off, 32, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 32 + 16) * 32 + k_off, 32, gl_CooperativeMatrixLayoutColumnMajor);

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

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    #define STORE_Q2(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(C_scratch[c_off], C_scratch[c_off + 16], C_scratch[c_off + 32], C_scratch[c_off + 48])); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_Q2(ACC, MOFF, NOFF) \
        coopMatStore(ACC, C_scratch, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) buffer_st1(top_blob_data, gm * p.N + gn, afp(C_scratch[sg_base + li])); \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif
    STORE_Q2(acc00, 0,  0)
    STORE_Q2(acc01, 0,  16)
    STORE_Q2(acc10, 16, 0)
    STORE_Q2(acc11, 16, 16)
    #undef STORE_Q2
}
)glsl";

// Stage 1 fallback SIMT shader for Q2_1 (256 threads, 64x64x32 tile)
static const char k_quant_gemm_q2_1_shader[] = R"glsl(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uint qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { uint scales_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared float A_tile[64][33];
shared float B_tile[64][33];

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 64;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0;

    const int k_u32_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        {
            const int block_mb = block_m >> 2;
            const int M4 = p.M >> 2;
            for (int i = 0; i < 2; i++)
            {
                const int idx = tid + i * 256;
                const int rb = idx >> 5;
                const int col = idx & 31;
                const int gmb = block_mb + rb;
                const int r0 = rb << 2;
                if (gmb < M4)
                {
                    const vec4 v = vec4(buffer_ld4(bottom_blob_data, gmb * p.K + k_base + col));
                    A_tile[r0 + 0][col] = v.x;
                    A_tile[r0 + 1][col] = v.y;
                    A_tile[r0 + 2][col] = v.z;
                    A_tile[r0 + 3][col] = v.w;
                }
                else
                {
                    A_tile[r0 + 0][col] = 0.0;
                    A_tile[r0 + 1][col] = 0.0;
                    A_tile[r0 + 2][col] = 0.0;
                    A_tile[r0 + 3][col] = 0.0;
                }
            }
        }
#else
        for (int i = 0; i < 8; i++)
        {
            const int idx = tid + i * 256;
            const int row = idx >> 5;
            const int col = idx & 31;
            const int gm = block_m + row;
            A_tile[row][col] = (gm < p.M) ? float(buffer_ld1(bottom_blob_data, gm * p.K + k_base + col)) : 0.0;
        }
#endif

        if (tid < 128)
        {
            const int row = tid >> 1;
            const int ucol = tid & 1;
            const int gn = block_n + row;
            const int c0 = ucol << 4;
            if (gn < p.N)
            {
                const vec2 sm = unpackHalf2x16(scales_data[gn * p.groups_per_row + g]);
                const float sc = sm.x;
                const float mn = sm.y;
                const uint packed = qdata_data[gn * k_u32_stride + (g << 1) + ucol];
                for (int j = 0; j < 16; j++)
                    B_tile[row][c0 + j] = float((packed >> (j * 2)) & 3u) * sc + mn;
            }
            else
            {
                for (int j = 0; j < 16; j++)
                    B_tile[row][c0 + j] = 0.0;
            }
        }

        barrier();

        const int m0 = ly << 2;
        const int n0 = lx << 2;
        for (int k = 0; k < 32; k++)
        {
            const float a0 = A_tile[m0 + 0][k];
            const float a1 = A_tile[m0 + 1][k];
            const float a2 = A_tile[m0 + 2][k];
            const float a3 = A_tile[m0 + 3][k];

            const float b0 = B_tile[n0 + 0][k];
            const float b1 = B_tile[n0 + 1][k];
            const float b2 = B_tile[n0 + 2][k];
            const float b3 = B_tile[n0 + 3][k];

            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }

        barrier();
    }

#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    const int gn0 = block_n + (lx << 2);
    if (gmb < M4)
    {
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st4(top_blob_data, gmb * p.N + gn, afpvec4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]));
        }
    }
#else
    const int gm0 = block_m + (ly << 2);
    const int gn0 = block_n + (lx << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        for (int j = 0; j < 4; j++)
        {
            const int gn = gn0 + j;
            if (gn < p.N)
                buffer_st1(top_blob_data, gm * p.N + gn, afp(acc[i][j]));
        }
    }
#endif
}
)glsl";

// Dynamic per-token INT8 activation quantizer (with optional SmoothQuant inv_s[K]).
static const char* k_quant_act_i8_shader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifdef QUANT_GEMM_PACK4
layout (binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
#else
layout (binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
#endif
layout (binding = 1) writeonly buffer act_i8 { uint act_i8_data[]; };
layout (binding = 2) writeonly buffer act_scale { float act_scale_data[]; };
#ifdef QUANT_ACT_SMOOTH
layout (binding = 3) readonly buffer smooth_inv_s { float smooth_inv_s_data[]; };
#endif

layout (push_constant) uniform parameter
{
    int M;
    int K;
} p;

#ifdef QUANT_GEMM_PACK4
shared vec4 sg_max[4];
#else
shared float sg_max[4];
#endif

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int k_u32 = p.K >> 2;

#ifdef QUANT_GEMM_PACK4
    const int mb = int(gl_WorkGroupID.x);
    if (mb >= (p.M >> 2))
        return;

    const int row_base = mb * p.K;
    vec4 lmax = vec4(0.0);
    for (int k = tid; k < p.K; k += 128)
    {
        vec4 v = vec4(buffer_ld4(bottom_blob_data, row_base + k));
#ifdef QUANT_ACT_SMOOTH
        v *= smooth_inv_s_data[k];
#endif
        lmax = max(lmax, abs(v));
    }
    lmax = subgroupMax(lmax);
    if (lane == 0)
        sg_max[sg_id] = lmax;
    barrier();

    const vec4 rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const vec4 scale = rmax * (1.0 / 127.0);
    const vec4 inv_scale = vec4(
        rmax.x > 0.0 ? (127.0 / rmax.x) : 0.0,
        rmax.y > 0.0 ? (127.0 / rmax.y) : 0.0,
        rmax.z > 0.0 ? (127.0 / rmax.z) : 0.0,
        rmax.w > 0.0 ? (127.0 / rmax.w) : 0.0
    );

    const int m0 = mb << 2;
    if (tid == 0)
    {
        act_scale_data[m0 + 0] = scale.x;
        act_scale_data[m0 + 1] = scale.y;
        act_scale_data[m0 + 2] = scale.z;
        act_scale_data[m0 + 3] = scale.w;
    }

    for (int u = tid; u < k_u32; u += 128)
    {
        const int k0 = u << 2;
        vec4 v0 = vec4(buffer_ld4(bottom_blob_data, row_base + k0 + 0)) * inv_scale;
        vec4 v1 = vec4(buffer_ld4(bottom_blob_data, row_base + k0 + 1)) * inv_scale;
        vec4 v2 = vec4(buffer_ld4(bottom_blob_data, row_base + k0 + 2)) * inv_scale;
        vec4 v3 = vec4(buffer_ld4(bottom_blob_data, row_base + k0 + 3)) * inv_scale;
#ifdef QUANT_ACT_SMOOTH
        v0 *= smooth_inv_s_data[k0 + 0];
        v1 *= smooth_inv_s_data[k0 + 1];
        v2 *= smooth_inv_s_data[k0 + 2];
        v3 *= smooth_inv_s_data[k0 + 3];
#endif

        const ivec4 q0 = clamp(ivec4(round(v0)), ivec4(-127), ivec4(127));
        const ivec4 q1 = clamp(ivec4(round(v1)), ivec4(-127), ivec4(127));
        const ivec4 q2 = clamp(ivec4(round(v2)), ivec4(-127), ivec4(127));
        const ivec4 q3 = clamp(ivec4(round(v3)), ivec4(-127), ivec4(127));

        act_i8_data[(m0 + 0) * k_u32 + u] = (uint(q0.x) & 0xFFu) | ((uint(q1.x) & 0xFFu) << 8) | ((uint(q2.x) & 0xFFu) << 16) | ((uint(q3.x) & 0xFFu) << 24);
        act_i8_data[(m0 + 1) * k_u32 + u] = (uint(q0.y) & 0xFFu) | ((uint(q1.y) & 0xFFu) << 8) | ((uint(q2.y) & 0xFFu) << 16) | ((uint(q3.y) & 0xFFu) << 24);
        act_i8_data[(m0 + 2) * k_u32 + u] = (uint(q0.z) & 0xFFu) | ((uint(q1.z) & 0xFFu) << 8) | ((uint(q2.z) & 0xFFu) << 16) | ((uint(q3.z) & 0xFFu) << 24);
        act_i8_data[(m0 + 3) * k_u32 + u] = (uint(q0.w) & 0xFFu) | ((uint(q1.w) & 0xFFu) << 8) | ((uint(q2.w) & 0xFFu) << 16) | ((uint(q3.w) & 0xFFu) << 24);
    }
#else
    const int m = int(gl_WorkGroupID.x);
    if (m >= p.M)
        return;

    const int row_base = m * p.K;
    float lmax = 0.0;
    for (int k = tid; k < p.K; k += 128)
    {
        float v = float(buffer_ld1(bottom_blob_data, row_base + k));
#ifdef QUANT_ACT_SMOOTH
        v *= smooth_inv_s_data[k];
#endif
        lmax = max(lmax, abs(v));
    }
    lmax = subgroupMax(lmax);
    if (lane == 0)
        sg_max[sg_id] = lmax;
    barrier();

    const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const float scale = rmax * (1.0 / 127.0);
    const float inv_scale = (rmax > 0.0) ? (127.0 / rmax) : 0.0;

    if (tid == 0)
        act_scale_data[m] = scale;

    for (int u = tid; u < k_u32; u += 128)
    {
        const int k0 = u << 2;
        float v0 = float(buffer_ld1(bottom_blob_data, row_base + k0 + 0)) * inv_scale;
        float v1 = float(buffer_ld1(bottom_blob_data, row_base + k0 + 1)) * inv_scale;
        float v2 = float(buffer_ld1(bottom_blob_data, row_base + k0 + 2)) * inv_scale;
        float v3 = float(buffer_ld1(bottom_blob_data, row_base + k0 + 3)) * inv_scale;
#ifdef QUANT_ACT_SMOOTH
        v0 *= smooth_inv_s_data[k0 + 0];
        v1 *= smooth_inv_s_data[k0 + 1];
        v2 *= smooth_inv_s_data[k0 + 2];
        v3 *= smooth_inv_s_data[k0 + 3];
#endif
        const int q0 = clamp(int(round(v0)), -127, 127);
        const int q1 = clamp(int(round(v1)), -127, 127);
        const int q2 = clamp(int(round(v2)), -127, 127);
        const int q3 = clamp(int(round(v3)), -127, 127);
        act_i8_data[m * k_u32 + u] = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8) | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
    }
#endif
}
)GLSL";

// GPU per-channel activation max-abs collector for SmoothQuant calibration (H3_CALIB_OUT).
static const char* k_calib_act_max_shader = R"GLSL(
#version 450

#ifdef QUANT_GEMM_PACK4
layout (binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
#else
layout (binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
#endif
layout (binding = 1) buffer calib_max { float calib_max_data[]; };

layout (push_constant) uniform parameter
{
    int M;
    int K;
} p;

void main()
{
    const int k = int(gl_GlobalInvocationID.x);
    if (k >= p.K)
        return;

    float cur = calib_max_data[k];
#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    for (int mb = 0; mb < M4; mb++)
    {
        vec4 v = abs(vec4(buffer_ld4(bottom_blob_data, mb * p.K + k)));
        cur = max(cur, max(max(v.x, v.y), max(v.z, v.w)));
    }
#else
    for (int m = 0; m < p.M; m++)
    {
        cur = max(cur, abs(float(buffer_ld1(bottom_blob_data, m * p.K + k))));
    }
#endif
    calib_max_data[k] = cur;
}
)GLSL";

// W8A8-INT8 Cooperative Matrix GEMM: int8 x int8 -> int32 (16x16x32 Tensor Core), tile 64x128x64.
static const char* k_quant_gemm_w8a8_coopmat_shader = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout (binding = 0) readonly buffer act_i8 { uvec4 act_i8_data[]; };
layout (binding = 1) readonly buffer act_scale { float act_scale_data[]; };
#ifdef QUANT_GEMM_PACK4
layout (binding = 2) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout (binding = 2) writeonly buffer top_blob { sfp top_blob_data[]; };
#endif
layout (binding = 3) readonly buffer qdata { uvec4 qdata_data[]; };
layout (binding = 4) readonly buffer w_scale { float w_scale_data[]; };

layout (push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int n_offset;
    int a_m_offset;
    int out_m_offset;
} p;

shared int A_tile[64 * 20];
shared uint B_tile[128 * 20];

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1;
    const int sg_n = sg_id & 1;

    // 8-wide M-major L2 block swizzle (matches CUTLASS/tela Swizzle<8>)
    const int GROUP_M = 8;
    const int grid_m = int(gl_NumWorkGroups.y);
    const int grid_n = int(gl_NumWorkGroups.x);
    const int linear_id = int(gl_WorkGroupID.y) * grid_n + int(gl_WorkGroupID.x);
    const int group_size = GROUP_M * grid_n;
    const int group_id = linear_id / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_group_m = min(grid_m - first_m, GROUP_M);
    const int in_group = linear_id - group_id * group_size;
    const int block_m = (first_m + (in_group % cur_group_m)) * 64;
    const int block_n = (in_group / cur_group_m) * 128;

    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);

    const int k_v4_stride = p.K >> 4;

    const int a_row0 = tid >> 2;
    const int a_vcol = tid & 3;
    const int a_row1 = (tid + 128) >> 2;
    const int gm0_a = block_m + a_row0;
    const int gm1_a = block_m + a_row1;
    const int a_dst0 = a_row0 * 20 + (a_vcol << 2);
    const int a_dst1 = a_row1 * 20 + (a_vcol << 2);

    const int b_row0 = tid >> 2;
    const int b_vcol = tid & 3;
    const int b_row1 = (tid + 128) >> 2;
    const int b_row2 = (tid + 256) >> 2;
    const int b_row3 = (tid + 384) >> 2;
    const int gn0_b = block_n + b_row0;
    const int gn1_b = block_n + b_row1;
    const int gn2_b = block_n + b_row2;
    const int gn3_b = block_n + b_row3;
    const int b_dst0 = b_row0 * 20 + (b_vcol << 2);
    const int b_dst1 = b_row1 * 20 + (b_vcol << 2);
    const int b_dst2 = b_row2 * 20 + (b_vcol << 2);
    const int b_dst3 = b_row3 * 20 + (b_vcol << 2);

    // Software-pipelined prefetch of k_base = 0
    uvec4 pa0 = (gm0_a < p.M) ? act_i8_data[(p.a_m_offset + gm0_a) * k_v4_stride + a_vcol] : uvec4(0u);
    uvec4 pa1 = (gm1_a < p.M) ? act_i8_data[(p.a_m_offset + gm1_a) * k_v4_stride + a_vcol] : uvec4(0u);
    uvec4 pb0 = (gn0_b < p.N) ? qdata_data[(p.n_offset + gn0_b) * k_v4_stride + b_vcol] : uvec4(0u);
    uvec4 pb1 = (gn1_b < p.N) ? qdata_data[(p.n_offset + gn1_b) * k_v4_stride + b_vcol] : uvec4(0u);
    uvec4 pb2 = (gn2_b < p.N) ? qdata_data[(p.n_offset + gn2_b) * k_v4_stride + b_vcol] : uvec4(0u);
    uvec4 pb3 = (gn3_b < p.N) ? qdata_data[(p.n_offset + gn3_b) * k_v4_stride + b_vcol] : uvec4(0u);

    for (int k_base = 0; k_base < p.K; k_base += 64)
    {
        A_tile[a_dst0 + 0] = int(pa0.x); A_tile[a_dst0 + 1] = int(pa0.y); A_tile[a_dst0 + 2] = int(pa0.z); A_tile[a_dst0 + 3] = int(pa0.w);
        A_tile[a_dst1 + 0] = int(pa1.x); A_tile[a_dst1 + 1] = int(pa1.y); A_tile[a_dst1 + 2] = int(pa1.z); A_tile[a_dst1 + 3] = int(pa1.w);
        B_tile[b_dst0 + 0] = pb0.x; B_tile[b_dst0 + 1] = pb0.y; B_tile[b_dst0 + 2] = pb0.z; B_tile[b_dst0 + 3] = pb0.w;
        B_tile[b_dst1 + 0] = pb1.x; B_tile[b_dst1 + 1] = pb1.y; B_tile[b_dst1 + 2] = pb1.z; B_tile[b_dst1 + 3] = pb1.w;
        B_tile[b_dst2 + 0] = pb2.x; B_tile[b_dst2 + 1] = pb2.y; B_tile[b_dst2 + 2] = pb2.z; B_tile[b_dst2 + 3] = pb2.w;
        B_tile[b_dst3 + 0] = pb3.x; B_tile[b_dst3 + 1] = pb3.y; B_tile[b_dst3 + 2] = pb3.z; B_tile[b_dst3 + 3] = pb3.w;

        barrier();

        const int next_k = k_base + 64;
        if (next_k < p.K)
        {
            const int nk_v4 = next_k >> 4;
            pa0 = (gm0_a < p.M) ? act_i8_data[(p.a_m_offset + gm0_a) * k_v4_stride + nk_v4 + a_vcol] : uvec4(0u);
            pa1 = (gm1_a < p.M) ? act_i8_data[(p.a_m_offset + gm1_a) * k_v4_stride + nk_v4 + a_vcol] : uvec4(0u);
            pb0 = (gn0_b < p.N) ? qdata_data[(p.n_offset + gn0_b) * k_v4_stride + nk_v4 + b_vcol] : uvec4(0u);
            pb1 = (gn1_b < p.N) ? qdata_data[(p.n_offset + gn1_b) * k_v4_stride + nk_v4 + b_vcol] : uvec4(0u);
            pb2 = (gn2_b < p.N) ? qdata_data[(p.n_offset + gn2_b) * k_v4_stride + nk_v4 + b_vcol] : uvec4(0u);
            pb3 = (gn3_b < p.N) ? qdata_data[(p.n_offset + gn3_b) * k_v4_stride + nk_v4 + b_vcol] : uvec4(0u);
        }

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 8;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a0;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a1;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b0;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b1;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b2;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    const int out_mb_off = p.out_m_offset >> 2;
    #define STORE_TILE_I8(ACC, MOFF, NOFF) \
        coopMatStore(ACC, A_tile, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                const int gm0 = (gmb << 2) + p.a_m_offset; \
                const float sw = w_scale_data[p.n_offset + gn]; \
                const float v0 = float(A_tile[c_off])      * act_scale_data[gm0 + 0] * sw; \
                const float v1 = float(A_tile[c_off + 16]) * act_scale_data[gm0 + 1] * sw; \
                const float v2 = float(A_tile[c_off + 32]) * act_scale_data[gm0 + 2] * sw; \
                const float v3 = float(A_tile[c_off + 48]) * act_scale_data[gm0 + 3] * sw; \
                buffer_st4(top_blob_data, (out_mb_off + gmb) * p.N + gn, afpvec4(v0, v1, v2, v3)); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE_I8(ACC, MOFF, NOFF) \
        coopMatStore(ACC, A_tile, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) { \
                const float val = float(A_tile[sg_base + li]) * act_scale_data[p.a_m_offset + gm] * w_scale_data[p.n_offset + gn]; \
                buffer_st1(top_blob_data, (p.out_m_offset + gm) * p.N + gn, afp(val)); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE_I8(acc00, 0,  0)
    STORE_TILE_I8(acc01, 0,  16)
    STORE_TILE_I8(acc02, 0,  32)
    STORE_TILE_I8(acc03, 0,  48)
    STORE_TILE_I8(acc10, 16, 0)
    STORE_TILE_I8(acc11, 16, 16)
    STORE_TILE_I8(acc12, 16, 32)
    STORE_TILE_I8(acc13, 16, 48)
    #undef STORE_TILE_I8
}
)GLSL";

// W4A8-INT8 Cooperative Matrix GEMM: Q4_INT (4.26 bpw) x INT8 -> INT32 (16x16x32 Tensor Core).
static const char* k_quant_gemm_w4a8_coopmat_shader = R"GLSL(
#version 450
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout (binding = 0) readonly buffer act_i8 { uvec4 act_i8_data[]; };
layout (binding = 1) readonly buffer act_scale { float act_scale_data[]; };
#ifdef QUANT_GEMM_PACK4
layout (binding = 2) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout (binding = 2) writeonly buffer top_blob { sfp top_blob_data[]; };
#endif
layout (binding = 3) readonly buffer qdata { uvec4 qdata_data[]; };
layout (binding = 4) readonly buffer w_scale { float w_scale_data[]; };
layout (binding = 5) readonly buffer sub_scales { uint sub_scales_data[]; };

layout (push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int n_offset;
    int a_m_offset;
    int out_m_offset;
} p;

#ifdef QUANT_GEMM_BM128
shared int A_tile[128 * 20];
#else
shared int A_tile[64 * 20];
#endif
shared uint B_tile[128 * 20];

void unpack_q4_to_i8x8(uint word, uint u_ss, uint bias2, out uint lo, out uint hi)
{
    const uint e02 = (word & 0x000Fu) | ((word & 0x0F00u) << 8);
    const uint o13 = ((word >> 4) & 0x000Fu) | ((word & 0xF000u) << 4);
    const uint ve02 = e02 * u_ss + bias2;
    const uint vo13 = o13 * u_ss + bias2;
    lo = (ve02 & 0x00FF00FFu) | ((vo13 & 0x00FF00FFu) << 8);

    const uint w_hi = word >> 16;
    const uint e46 = (w_hi & 0x000Fu) | ((w_hi & 0x0F00u) << 8);
    const uint o57 = ((w_hi >> 4) & 0x000Fu) | ((w_hi & 0xF000u) << 4);
    const uint ve46 = e46 * u_ss + bias2;
    const uint vo57 = o57 * u_ss + bias2;
    hi = (ve46 & 0x00FF00FFu) | ((vo57 & 0x00FF00FFu) << 8);
}

void main()
{
    const int tid = int(gl_LocalInvocationID.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id >> 1;
    const int sg_n = sg_id & 1;

    // 8-wide M-major L2 block swizzle (matches CUTLASS/tela Swizzle<8>)
    const int GROUP_M = 8;
    const int grid_m = int(gl_NumWorkGroups.y);
    const int grid_n = int(gl_NumWorkGroups.x);
    const int linear_id = int(gl_WorkGroupID.y) * grid_n + int(gl_WorkGroupID.x);
    const int group_size = GROUP_M * grid_n;
    const int group_id = linear_id / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_group_m = min(grid_m - first_m, GROUP_M);
    const int in_group = linear_id - group_id * group_size;
#ifdef QUANT_GEMM_BM128
    const int block_m = (first_m + (in_group % cur_group_m)) * 128;
#else
    const int block_m = (first_m + (in_group % cur_group_m)) * 64;
#endif
    const int block_n = (in_group / cur_group_m) * 128;

    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc02 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc03 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc12 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc13 = coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);

    const int k_v4_stride = p.K >> 4;
    const int groups_per_row = p.K >> 5;

    const int a_row0 = tid >> 2;
    const int a_vcol = tid & 3;
#ifdef QUANT_GEMM_BM128
    const int a_row1 = (tid + 256) >> 2;
#else
    const int a_row1 = (tid + 128) >> 2;
#endif
    const int gm0_a = block_m + a_row0;
    const int gm1_a = block_m + a_row1;
    const int a_dst0 = a_row0 * 20 + (a_vcol << 2);
    const int a_dst1 = a_row1 * 20 + (a_vcol << 2);

    const int b_row0 = tid >> 1;
    const int b_gloc = tid & 1;
    const int gn0_b = block_n + b_row0;
    const int b_dst0 = b_row0 * 20 + (b_gloc << 3);
#ifndef QUANT_GEMM_BM128
    const int b_row1 = (tid + 128) >> 1;
    const int gn1_b = block_n + b_row1;
    const int b_dst1 = b_row1 * 20 + (b_gloc << 3);
#endif

    // Software-pipelined prefetch of k_base = 0
    uvec4 pa0 = (gm0_a < p.M) ? act_i8_data[(p.a_m_offset + gm0_a) * k_v4_stride + a_vcol] : uvec4(0u);
    uvec4 pa1 = (gm1_a < p.M) ? act_i8_data[(p.a_m_offset + gm1_a) * k_v4_stride + a_vcol] : uvec4(0u);
    uvec4 pq0 = uvec4(0u);
    int pss0 = 0;
    if (gn0_b < p.N)
    {
        const int g_idx0 = (p.n_offset + gn0_b) * groups_per_row + b_gloc;
        pq0 = qdata_data[g_idx0];
        pss0 = int((sub_scales_data[g_idx0 >> 2] >> ((g_idx0 & 3) * 8)) & 0xFFu);
    }
#ifndef QUANT_GEMM_BM128
    uvec4 pq1 = uvec4(0u);
    int pss1 = 0;
    if (gn1_b < p.N)
    {
        const int g_idx1 = (p.n_offset + gn1_b) * groups_per_row + b_gloc;
        pq1 = qdata_data[g_idx1];
        pss1 = int((sub_scales_data[g_idx1 >> 2] >> ((g_idx1 & 3) * 8)) & 0xFFu);
    }
#endif

    for (int k_base = 0; k_base < p.K; k_base += 64)
    {
        A_tile[a_dst0 + 0] = int(pa0.x); A_tile[a_dst0 + 1] = int(pa0.y); A_tile[a_dst0 + 2] = int(pa0.z); A_tile[a_dst0 + 3] = int(pa0.w);
        A_tile[a_dst1 + 0] = int(pa1.x); A_tile[a_dst1 + 1] = int(pa1.y); A_tile[a_dst1 + 2] = int(pa1.z); A_tile[a_dst1 + 3] = int(pa1.w);

        if (gn0_b < p.N)
        {
            const uint u_ss0 = uint(pss0);
            const uint b16_0 = 2048u - (u_ss0 << 3);
            const uint bias2_0 = b16_0 | (b16_0 << 16);
            uint lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            unpack_q4_to_i8x8(pq0.x, u_ss0, bias2_0, lo0, hi0);
            unpack_q4_to_i8x8(pq0.y, u_ss0, bias2_0, lo1, hi1);
            unpack_q4_to_i8x8(pq0.z, u_ss0, bias2_0, lo2, hi2);
            unpack_q4_to_i8x8(pq0.w, u_ss0, bias2_0, lo3, hi3);
            B_tile[b_dst0 + 0] = lo0; B_tile[b_dst0 + 1] = hi0;
            B_tile[b_dst0 + 2] = lo1; B_tile[b_dst0 + 3] = hi1;
            B_tile[b_dst0 + 4] = lo2; B_tile[b_dst0 + 5] = hi2;
            B_tile[b_dst0 + 6] = lo3; B_tile[b_dst0 + 7] = hi3;
        }
        else
        {
            B_tile[b_dst0 + 0] = 0u; B_tile[b_dst0 + 1] = 0u; B_tile[b_dst0 + 2] = 0u; B_tile[b_dst0 + 3] = 0u;
            B_tile[b_dst0 + 4] = 0u; B_tile[b_dst0 + 5] = 0u; B_tile[b_dst0 + 6] = 0u; B_tile[b_dst0 + 7] = 0u;
        }

#ifndef QUANT_GEMM_BM128
        if (gn1_b < p.N)
        {
            const uint u_ss1 = uint(pss1);
            const uint b16_1 = 2048u - (u_ss1 << 3);
            const uint bias2_1 = b16_1 | (b16_1 << 16);
            uint lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
            unpack_q4_to_i8x8(pq1.x, u_ss1, bias2_1, lo0, hi0);
            unpack_q4_to_i8x8(pq1.y, u_ss1, bias2_1, lo1, hi1);
            unpack_q4_to_i8x8(pq1.z, u_ss1, bias2_1, lo2, hi2);
            unpack_q4_to_i8x8(pq1.w, u_ss1, bias2_1, lo3, hi3);
            B_tile[b_dst1 + 0] = lo0; B_tile[b_dst1 + 1] = hi0;
            B_tile[b_dst1 + 2] = lo1; B_tile[b_dst1 + 3] = hi1;
            B_tile[b_dst1 + 4] = lo2; B_tile[b_dst1 + 5] = hi2;
            B_tile[b_dst1 + 6] = lo3; B_tile[b_dst1 + 7] = hi3;
        }
        else
        {
            B_tile[b_dst1 + 0] = 0u; B_tile[b_dst1 + 1] = 0u; B_tile[b_dst1 + 2] = 0u; B_tile[b_dst1 + 3] = 0u;
            B_tile[b_dst1 + 4] = 0u; B_tile[b_dst1 + 5] = 0u; B_tile[b_dst1 + 6] = 0u; B_tile[b_dst1 + 7] = 0u;
        }
#endif

        barrier();

        const int next_k = k_base + 64;
        if (next_k < p.K)
        {
            const int nk_v4 = next_k >> 4;
            const int ng_base = next_k >> 5;
            pa0 = (gm0_a < p.M) ? act_i8_data[(p.a_m_offset + gm0_a) * k_v4_stride + nk_v4 + a_vcol] : uvec4(0u);
            pa1 = (gm1_a < p.M) ? act_i8_data[(p.a_m_offset + gm1_a) * k_v4_stride + nk_v4 + a_vcol] : uvec4(0u);
            if (gn0_b < p.N)
            {
                const int g_idx0 = (p.n_offset + gn0_b) * groups_per_row + ng_base + b_gloc;
                pq0 = qdata_data[g_idx0];
                pss0 = int((sub_scales_data[g_idx0 >> 2] >> ((g_idx0 & 3) * 8)) & 0xFFu);
            }
#ifndef QUANT_GEMM_BM128
            if (gn1_b < p.N)
            {
                const int g_idx1 = (p.n_offset + gn1_b) * groups_per_row + ng_base + b_gloc;
                pq1 = qdata_data[g_idx1];
                pss1 = int((sub_scales_data[g_idx1 >> 2] >> ((g_idx1 & 3) * 8)) & 0xFFu);
            }
#endif
        }

        for (int ks = 0; ks < 2; ks++)
        {
            const int k_off = ks * 8;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a0;
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a1;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b0;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b1;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b2;
            coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> b3;

            coopMatLoad(a0, A_tile, (sg_m * 32 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(a1, A_tile, (sg_m * 32 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, B_tile, (sg_n * 64 + 0)  * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, B_tile, (sg_n * 64 + 16) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b2, B_tile, (sg_n * 64 + 32) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b3, B_tile, (sg_n * 64 + 48) * 20 + k_off, 20, gl_CooperativeMatrixLayoutColumnMajor);

            acc00 = coopMatMulAdd(a0, b0, acc00);
            acc01 = coopMatMulAdd(a0, b1, acc01);
            acc02 = coopMatMulAdd(a0, b2, acc02);
            acc03 = coopMatMulAdd(a0, b3, acc03);
            acc10 = coopMatMulAdd(a1, b0, acc10);
            acc11 = coopMatMulAdd(a1, b1, acc11);
            acc12 = coopMatMulAdd(a1, b2, acc12);
            acc13 = coopMatMulAdd(a1, b3, acc13);
        }

        barrier();
    }

    const int sg_base = sg_id * 256;
    const int base_m = block_m + sg_m * 32;
    const int base_n = block_n + sg_n * 64;

#ifdef QUANT_GEMM_PACK4
    const int M4 = p.M >> 2;
    const int out_mb_off = p.out_m_offset >> 2;
    #define STORE_TILE_W4(ACC, MOFF, NOFF) \
        coopMatStore(ACC, A_tile, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 2; e++) { \
            const int li = lane + e * 32; \
            const int rb = li >> 4; \
            const int col = li & 15; \
            const int gmb = ((base_m + (MOFF)) >> 2) + rb; \
            const int gn = base_n + (NOFF) + col; \
            if (gmb < M4 && gn < p.N) { \
                const int c_off = sg_base + (rb << 6) + col; \
                const int gm0 = (gmb << 2) + p.a_m_offset; \
                const float sw = w_scale_data[p.n_offset + gn]; \
                const float v0 = float(A_tile[c_off])      * act_scale_data[gm0 + 0] * sw; \
                const float v1 = float(A_tile[c_off + 16]) * act_scale_data[gm0 + 1] * sw; \
                const float v2 = float(A_tile[c_off + 32]) * act_scale_data[gm0 + 2] * sw; \
                const float v3 = float(A_tile[c_off + 48]) * act_scale_data[gm0 + 3] * sw; \
                buffer_st4(top_blob_data, (out_mb_off + gmb) * p.N + gn, afpvec4(v0, v1, v2, v3)); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#else
    #define STORE_TILE_W4(ACC, MOFF, NOFF) \
        coopMatStore(ACC, A_tile, sg_base, 16, gl_CooperativeMatrixLayoutRowMajor); \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); \
        for (int e = 0; e < 8; e++) { \
            const int li = lane + e * 32; \
            const int gm = base_m + (MOFF) + (li >> 4); \
            const int gn = base_n + (NOFF) + (li & 15); \
            if (gm < p.M && gn < p.N) { \
                const float val = float(A_tile[sg_base + li]) * act_scale_data[p.a_m_offset + gm] * w_scale_data[p.n_offset + gn]; \
                buffer_st1(top_blob_data, (p.out_m_offset + gm) * p.N + gn, afp(val)); \
            } \
        } \
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
#endif

    STORE_TILE_W4(acc00, 0,  0)
    STORE_TILE_W4(acc01, 0,  16)
    STORE_TILE_W4(acc02, 0,  32)
    STORE_TILE_W4(acc03, 0,  48)
    STORE_TILE_W4(acc10, 16, 0)
    STORE_TILE_W4(acc11, 16, 16)
    STORE_TILE_W4(acc12, 16, 32)
    STORE_TILE_W4(acc13, 16, 48)
    #undef STORE_TILE_W4
}
)GLSL";

// High-throughput SIMT fallback for Q4_SQ (kQTypeQ4_SQ = 5) on GPUs without INT8 CoopMat (e.g. Apple Silicon / MoltenVK):
// 64x128x32 tile, 16x16 workgroup (256 threads), 4x8 register tile, FP32 SMEM (25.5 KB) & FP32 FMA
// to preserve full BF16 activation dynamic range (no FP16 overflow in Video VAE / DiT FFN).
static const char* k_quant_gemm_q4_sq_simt_shader = R"GLSL(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uvec4 qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { float scales_data[]; };
layout(binding = 4) readonly buffer sub_scales_blob { uint sub_scales_data[]; };
layout(binding = 5) readonly buffer smooth_blob { float smooth_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared vec4 A_tile[32][17];
shared float B_tile[32][136];

vec4 unpack_q4_lo(uint w, float ss)
{
    return vec4(
        float(int(w & 0xFu) - 8),
        float(int((w >> 4) & 0xFu) - 8),
        float(int((w >> 8) & 0xFu) - 8),
        float(int((w >> 12) & 0xFu) - 8)
    ) * ss;
}

vec4 unpack_q4_hi(uint w, float ss)
{
    return vec4(
        float(int((w >> 16) & 0xFu) - 8),
        float(int((w >> 20) & 0xFu) - 8),
        float(int((w >> 24) & 0xFu) - 8),
        float(int((w >> 28) & 0xFu) - 8)
    ) * ss;
}

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    vec4 acc0[4];
    vec4 acc1[4];
    for (int i = 0; i < 4; i++)
    {
        acc0[i] = vec4(0.0);
        acc1[i] = vec4(0.0);
    }

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        if (tid < 128)
        {
            const int rb = tid >> 3;
            const int kg = tid & 7;
            const int kl = kg << 2;
            const int gmb = (block_m >> 2) + rb;
            const int M4 = p.M >> 2;
            if (gmb < M4)
            {
                const int k0 = k_base + kl;
                const int row_base = gmb * p.K + k0;
                A_tile[kl + 0][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 0)) * smooth_data[k0 + 0];
                A_tile[kl + 1][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 1)) * smooth_data[k0 + 1];
                A_tile[kl + 2][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 2)) * smooth_data[k0 + 2];
                A_tile[kl + 3][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 3)) * smooth_data[k0 + 3];
            }
            else
            {
                A_tile[kl + 0][rb] = vec4(0.0);
                A_tile[kl + 1][rb] = vec4(0.0);
                A_tile[kl + 2][rb] = vec4(0.0);
                A_tile[kl + 3][rb] = vec4(0.0);
            }
        }
        else
        {
            const int row = tid - 128;
            const int gn = block_n + row;
            if (gn < p.N)
            {
                const int g_idx = gn * p.groups_per_row + g;
                const uvec4 qv = qdata_data[g_idx];
                const float ss = float(int((sub_scales_data[g_idx >> 2] >> ((g_idx & 3) * 8)) & 0xFFu));
                vec4 t;
                t = unpack_q4_lo(qv.x, ss); B_tile[0][row]=t.x; B_tile[1][row]=t.y; B_tile[2][row]=t.z; B_tile[3][row]=t.w;
                t = unpack_q4_hi(qv.x, ss); B_tile[4][row]=t.x; B_tile[5][row]=t.y; B_tile[6][row]=t.z; B_tile[7][row]=t.w;
                t = unpack_q4_lo(qv.y, ss); B_tile[8][row]=t.x; B_tile[9][row]=t.y; B_tile[10][row]=t.z; B_tile[11][row]=t.w;
                t = unpack_q4_hi(qv.y, ss); B_tile[12][row]=t.x; B_tile[13][row]=t.y; B_tile[14][row]=t.z; B_tile[15][row]=t.w;
                t = unpack_q4_lo(qv.z, ss); B_tile[16][row]=t.x; B_tile[17][row]=t.y; B_tile[18][row]=t.z; B_tile[19][row]=t.w;
                t = unpack_q4_hi(qv.z, ss); B_tile[20][row]=t.x; B_tile[21][row]=t.y; B_tile[22][row]=t.z; B_tile[23][row]=t.w;
                t = unpack_q4_lo(qv.w, ss); B_tile[24][row]=t.x; B_tile[25][row]=t.y; B_tile[26][row]=t.z; B_tile[27][row]=t.w;
                t = unpack_q4_hi(qv.w, ss); B_tile[28][row]=t.x; B_tile[29][row]=t.y; B_tile[30][row]=t.z; B_tile[31][row]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][row] = 0.0;
            }
        }
#else
        for (int i = 0; i < 2; i++)
        {
            const int idx = tid + i * 256;
            const int rb = idx >> 5;
            const int kl = idx & 31;
            const int gm0 = block_m + (rb << 2);
            const int k = k_base + kl;
            const float sm = smooth_data[k];
            A_tile[kl][rb] = vec4(
                (gm0 + 0 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 0) * p.K + k)) * sm : 0.0,
                (gm0 + 1 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 1) * p.K + k)) * sm : 0.0,
                (gm0 + 2 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 2) * p.K + k)) * sm : 0.0,
                (gm0 + 3 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 3) * p.K + k)) * sm : 0.0
            );
        }
        if (tid < 128)
        {
            const int gn = block_n + tid;
            if (gn < p.N)
            {
                const int g_idx = gn * p.groups_per_row + g;
                const uvec4 qv = qdata_data[g_idx];
                const float ss = float(int((sub_scales_data[g_idx >> 2] >> ((g_idx & 3) * 8)) & 0xFFu));
                vec4 t;
                t = unpack_q4_lo(qv.x, ss); B_tile[0][tid]=t.x; B_tile[1][tid]=t.y; B_tile[2][tid]=t.z; B_tile[3][tid]=t.w;
                t = unpack_q4_hi(qv.x, ss); B_tile[4][tid]=t.x; B_tile[5][tid]=t.y; B_tile[6][tid]=t.z; B_tile[7][tid]=t.w;
                t = unpack_q4_lo(qv.y, ss); B_tile[8][tid]=t.x; B_tile[9][tid]=t.y; B_tile[10][tid]=t.z; B_tile[11][tid]=t.w;
                t = unpack_q4_hi(qv.y, ss); B_tile[12][tid]=t.x; B_tile[13][tid]=t.y; B_tile[14][tid]=t.z; B_tile[15][tid]=t.w;
                t = unpack_q4_lo(qv.z, ss); B_tile[16][tid]=t.x; B_tile[17][tid]=t.y; B_tile[18][tid]=t.z; B_tile[19][tid]=t.w;
                t = unpack_q4_hi(qv.z, ss); B_tile[20][tid]=t.x; B_tile[21][tid]=t.y; B_tile[22][tid]=t.z; B_tile[23][tid]=t.w;
                t = unpack_q4_lo(qv.w, ss); B_tile[24][tid]=t.x; B_tile[25][tid]=t.y; B_tile[26][tid]=t.z; B_tile[27][tid]=t.w;
                t = unpack_q4_hi(qv.w, ss); B_tile[28][tid]=t.x; B_tile[29][tid]=t.y; B_tile[30][tid]=t.z; B_tile[31][tid]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][tid] = 0.0;
            }
        }
#endif

        barrier();

        const int n0 = lx << 3;
        for (int k = 0; k < 32; k++)
        {
            const vec4 a = A_tile[k][ly];
            const vec4 b0 = vec4(B_tile[k][n0 + 0], B_tile[k][n0 + 1], B_tile[k][n0 + 2], B_tile[k][n0 + 3]);
            const vec4 b1 = vec4(B_tile[k][n0 + 4], B_tile[k][n0 + 5], B_tile[k][n0 + 6], B_tile[k][n0 + 7]);
            acc0[0] = fma(vec4(a.x), b0, acc0[0]);
            acc1[0] = fma(vec4(a.x), b1, acc1[0]);
            acc0[1] = fma(vec4(a.y), b0, acc0[1]);
            acc1[1] = fma(vec4(a.y), b1, acc1[1]);
            acc0[2] = fma(vec4(a.z), b0, acc0[2]);
            acc1[2] = fma(vec4(a.z), b1, acc1[2]);
            acc0[3] = fma(vec4(a.w), b0, acc0[3]);
            acc1[3] = fma(vec4(a.w), b1, acc1[3]);
        }

        barrier();
    }

    const int gn0 = block_n + (lx << 3);
#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    if (gmb < M4)
    {
        if (gn0 + 0 < p.N) { float sw = scales_data[gn0 + 0]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 0, afpvec4(acc0[0].x*sw, acc0[1].x*sw, acc0[2].x*sw, acc0[3].x*sw)); }
        if (gn0 + 1 < p.N) { float sw = scales_data[gn0 + 1]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 1, afpvec4(acc0[0].y*sw, acc0[1].y*sw, acc0[2].y*sw, acc0[3].y*sw)); }
        if (gn0 + 2 < p.N) { float sw = scales_data[gn0 + 2]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 2, afpvec4(acc0[0].z*sw, acc0[1].z*sw, acc0[2].z*sw, acc0[3].z*sw)); }
        if (gn0 + 3 < p.N) { float sw = scales_data[gn0 + 3]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 3, afpvec4(acc0[0].w*sw, acc0[1].w*sw, acc0[2].w*sw, acc0[3].w*sw)); }
        if (gn0 + 4 < p.N) { float sw = scales_data[gn0 + 4]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 4, afpvec4(acc1[0].x*sw, acc1[1].x*sw, acc1[2].x*sw, acc1[3].x*sw)); }
        if (gn0 + 5 < p.N) { float sw = scales_data[gn0 + 5]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 5, afpvec4(acc1[0].y*sw, acc1[1].y*sw, acc1[2].y*sw, acc1[3].y*sw)); }
        if (gn0 + 6 < p.N) { float sw = scales_data[gn0 + 6]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 6, afpvec4(acc1[0].z*sw, acc1[1].z*sw, acc1[2].z*sw, acc1[3].z*sw)); }
        if (gn0 + 7 < p.N) { float sw = scales_data[gn0 + 7]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 7, afpvec4(acc1[0].w*sw, acc1[1].w*sw, acc1[2].w*sw, acc1[3].w*sw)); }
    }
#else
    const int gm0 = block_m + (ly << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        if (gn0 + 0 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 0, afp(acc0[i].x * scales_data[gn0 + 0]));
        if (gn0 + 1 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 1, afp(acc0[i].y * scales_data[gn0 + 1]));
        if (gn0 + 2 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 2, afp(acc0[i].z * scales_data[gn0 + 2]));
        if (gn0 + 3 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 3, afp(acc0[i].w * scales_data[gn0 + 3]));
        if (gn0 + 4 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 4, afp(acc1[i].x * scales_data[gn0 + 4]));
        if (gn0 + 5 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 5, afp(acc1[i].y * scales_data[gn0 + 5]));
        if (gn0 + 6 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 6, afp(acc1[i].z * scales_data[gn0 + 6]));
        if (gn0 + 7 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 7, afp(acc1[i].w * scales_data[gn0 + 7]));
    }
#endif
}
)GLSL";

// High-throughput SIMT fallback for Q8_SQ (kQTypeQ8_SQ = 6) on GPUs without INT8 CoopMat:
// 64x128x32 tile, 16x16 workgroup (256 threads), 4x8 register tile, FP32 SMEM (25.5 KB) & FP32 FMA
// to preserve full BF16 activation dynamic range (no FP16 overflow in Video VAE / DiT FFN).
static const char* k_quant_gemm_q8_sq_simt_shader = R"GLSL(
#version 450

#ifdef QUANT_GEMM_PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_blob_data[]; };
layout(binding = 1) writeonly buffer top_blob { sfp top_blob_data[]; };
#endif
layout(binding = 2) readonly buffer qdata_blob { uvec4 qdata_data[]; };
layout(binding = 3) readonly buffer scales_blob { float scales_data[]; };
layout(binding = 4) readonly buffer smooth_blob { float smooth_data[]; };

layout(push_constant) uniform parameter
{
    int M;
    int N;
    int K;
    int groups_per_row;
} p;

shared vec4 A_tile[32][17];
shared float B_tile[32][136];

vec4 unpack_i8x4(uint w)
{
    const int s = int(w);
    return vec4(
        float(bitfieldExtract(s, 0, 8)),
        float(bitfieldExtract(s, 8, 8)),
        float(bitfieldExtract(s, 16, 8)),
        float(bitfieldExtract(s, 24, 8))
    );
}

void main()
{
    const int lx = int(gl_LocalInvocationID.x);
    const int ly = int(gl_LocalInvocationID.y);
    const int tid = ly * 16 + lx;

    const int block_n = int(gl_WorkGroupID.x) * 128;
    const int block_m = int(gl_WorkGroupID.y) * 64;

    vec4 acc0[4];
    vec4 acc1[4];
    for (int i = 0; i < 4; i++)
    {
        acc0[i] = vec4(0.0);
        acc1[i] = vec4(0.0);
    }

    const int k_v4_stride = p.K >> 4;

    for (int g = 0; g < p.groups_per_row; g++)
    {
        const int k_base = g << 5;

#ifdef QUANT_GEMM_PACK4
        if (tid < 128)
        {
            const int rb = tid >> 3;
            const int kg = tid & 7;
            const int kl = kg << 2;
            const int gmb = (block_m >> 2) + rb;
            const int M4 = p.M >> 2;
            if (gmb < M4)
            {
                const int k0 = k_base + kl;
                const int row_base = gmb * p.K + k0;
                A_tile[kl + 0][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 0)) * smooth_data[k0 + 0];
                A_tile[kl + 1][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 1)) * smooth_data[k0 + 1];
                A_tile[kl + 2][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 2)) * smooth_data[k0 + 2];
                A_tile[kl + 3][rb] = vec4(buffer_ld4(bottom_blob_data, row_base + 3)) * smooth_data[k0 + 3];
            }
            else
            {
                A_tile[kl + 0][rb] = vec4(0.0);
                A_tile[kl + 1][rb] = vec4(0.0);
                A_tile[kl + 2][rb] = vec4(0.0);
                A_tile[kl + 3][rb] = vec4(0.0);
            }
        }
        else
        {
            const int row = tid - 128;
            const int gn = block_n + row;
            if (gn < p.N)
            {
                const int base = gn * k_v4_stride + (g << 1);
                const uvec4 qv0 = qdata_data[base + 0];
                const uvec4 qv1 = qdata_data[base + 1];
                vec4 t;
                t = unpack_i8x4(qv0.x); B_tile[0][row]=t.x; B_tile[1][row]=t.y; B_tile[2][row]=t.z; B_tile[3][row]=t.w;
                t = unpack_i8x4(qv0.y); B_tile[4][row]=t.x; B_tile[5][row]=t.y; B_tile[6][row]=t.z; B_tile[7][row]=t.w;
                t = unpack_i8x4(qv0.z); B_tile[8][row]=t.x; B_tile[9][row]=t.y; B_tile[10][row]=t.z; B_tile[11][row]=t.w;
                t = unpack_i8x4(qv0.w); B_tile[12][row]=t.x; B_tile[13][row]=t.y; B_tile[14][row]=t.z; B_tile[15][row]=t.w;
                t = unpack_i8x4(qv1.x); B_tile[16][row]=t.x; B_tile[17][row]=t.y; B_tile[18][row]=t.z; B_tile[19][row]=t.w;
                t = unpack_i8x4(qv1.y); B_tile[20][row]=t.x; B_tile[21][row]=t.y; B_tile[22][row]=t.z; B_tile[23][row]=t.w;
                t = unpack_i8x4(qv1.z); B_tile[24][row]=t.x; B_tile[25][row]=t.y; B_tile[26][row]=t.z; B_tile[27][row]=t.w;
                t = unpack_i8x4(qv1.w); B_tile[28][row]=t.x; B_tile[29][row]=t.y; B_tile[30][row]=t.z; B_tile[31][row]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][row] = 0.0;
            }
        }
#else
        for (int i = 0; i < 2; i++)
        {
            const int idx = tid + i * 256;
            const int rb = idx >> 5;
            const int kl = idx & 31;
            const int gm0 = block_m + (rb << 2);
            const int k = k_base + kl;
            const float sm = smooth_data[k];
            A_tile[kl][rb] = vec4(
                (gm0 + 0 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 0) * p.K + k)) * sm : 0.0,
                (gm0 + 1 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 1) * p.K + k)) * sm : 0.0,
                (gm0 + 2 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 2) * p.K + k)) * sm : 0.0,
                (gm0 + 3 < p.M) ? float(buffer_ld1(bottom_blob_data, (gm0 + 3) * p.K + k)) * sm : 0.0
            );
        }
        if (tid < 128)
        {
            const int gn = block_n + tid;
            if (gn < p.N)
            {
                const int base = gn * k_v4_stride + (g << 1);
                const uvec4 qv0 = qdata_data[base + 0];
                const uvec4 qv1 = qdata_data[base + 1];
                vec4 t;
                t = unpack_i8x4(qv0.x); B_tile[0][tid]=t.x; B_tile[1][tid]=t.y; B_tile[2][tid]=t.z; B_tile[3][tid]=t.w;
                t = unpack_i8x4(qv0.y); B_tile[4][tid]=t.x; B_tile[5][tid]=t.y; B_tile[6][tid]=t.z; B_tile[7][tid]=t.w;
                t = unpack_i8x4(qv0.z); B_tile[8][tid]=t.x; B_tile[9][tid]=t.y; B_tile[10][tid]=t.z; B_tile[11][tid]=t.w;
                t = unpack_i8x4(qv0.w); B_tile[12][tid]=t.x; B_tile[13][tid]=t.y; B_tile[14][tid]=t.z; B_tile[15][tid]=t.w;
                t = unpack_i8x4(qv1.x); B_tile[16][tid]=t.x; B_tile[17][tid]=t.y; B_tile[18][tid]=t.z; B_tile[19][tid]=t.w;
                t = unpack_i8x4(qv1.y); B_tile[20][tid]=t.x; B_tile[21][tid]=t.y; B_tile[22][tid]=t.z; B_tile[23][tid]=t.w;
                t = unpack_i8x4(qv1.z); B_tile[24][tid]=t.x; B_tile[25][tid]=t.y; B_tile[26][tid]=t.z; B_tile[27][tid]=t.w;
                t = unpack_i8x4(qv1.w); B_tile[28][tid]=t.x; B_tile[29][tid]=t.y; B_tile[30][tid]=t.z; B_tile[31][tid]=t.w;
            }
            else
            {
                for (int k = 0; k < 32; k++)
                    B_tile[k][tid] = 0.0;
            }
        }
#endif

        barrier();

        const int n0 = lx << 3;
        for (int k = 0; k < 32; k++)
        {
            const vec4 a = A_tile[k][ly];
            const vec4 b0 = vec4(B_tile[k][n0 + 0], B_tile[k][n0 + 1], B_tile[k][n0 + 2], B_tile[k][n0 + 3]);
            const vec4 b1 = vec4(B_tile[k][n0 + 4], B_tile[k][n0 + 5], B_tile[k][n0 + 6], B_tile[k][n0 + 7]);
            acc0[0] = fma(vec4(a.x), b0, acc0[0]);
            acc1[0] = fma(vec4(a.x), b1, acc1[0]);
            acc0[1] = fma(vec4(a.y), b0, acc0[1]);
            acc1[1] = fma(vec4(a.y), b1, acc1[1]);
            acc0[2] = fma(vec4(a.z), b0, acc0[2]);
            acc1[2] = fma(vec4(a.z), b1, acc1[2]);
            acc0[3] = fma(vec4(a.w), b0, acc0[3]);
            acc1[3] = fma(vec4(a.w), b1, acc1[3]);
        }

        barrier();
    }

    const int gn0 = block_n + (lx << 3);
#ifdef QUANT_GEMM_PACK4
    const int gmb = (block_m >> 2) + ly;
    const int M4 = p.M >> 2;
    if (gmb < M4)
    {
        if (gn0 + 0 < p.N) { float sw = scales_data[gn0 + 0]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 0, afpvec4(acc0[0].x*sw, acc0[1].x*sw, acc0[2].x*sw, acc0[3].x*sw)); }
        if (gn0 + 1 < p.N) { float sw = scales_data[gn0 + 1]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 1, afpvec4(acc0[0].y*sw, acc0[1].y*sw, acc0[2].y*sw, acc0[3].y*sw)); }
        if (gn0 + 2 < p.N) { float sw = scales_data[gn0 + 2]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 2, afpvec4(acc0[0].z*sw, acc0[1].z*sw, acc0[2].z*sw, acc0[3].z*sw)); }
        if (gn0 + 3 < p.N) { float sw = scales_data[gn0 + 3]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 3, afpvec4(acc0[0].w*sw, acc0[1].w*sw, acc0[2].w*sw, acc0[3].w*sw)); }
        if (gn0 + 4 < p.N) { float sw = scales_data[gn0 + 4]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 4, afpvec4(acc1[0].x*sw, acc1[1].x*sw, acc1[2].x*sw, acc1[3].x*sw)); }
        if (gn0 + 5 < p.N) { float sw = scales_data[gn0 + 5]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 5, afpvec4(acc1[0].y*sw, acc1[1].y*sw, acc1[2].y*sw, acc1[3].y*sw)); }
        if (gn0 + 6 < p.N) { float sw = scales_data[gn0 + 6]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 6, afpvec4(acc1[0].z*sw, acc1[1].z*sw, acc1[2].z*sw, acc1[3].z*sw)); }
        if (gn0 + 7 < p.N) { float sw = scales_data[gn0 + 7]; buffer_st4(top_blob_data, gmb * p.N + gn0 + 7, afpvec4(acc1[0].w*sw, acc1[1].w*sw, acc1[2].w*sw, acc1[3].w*sw)); }
    }
#else
    const int gm0 = block_m + (ly << 2);
    for (int i = 0; i < 4; i++)
    {
        const int gm = gm0 + i;
        if (gm >= p.M)
            break;
        if (gn0 + 0 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 0, afp(acc0[i].x * scales_data[gn0 + 0]));
        if (gn0 + 1 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 1, afp(acc0[i].y * scales_data[gn0 + 1]));
        if (gn0 + 2 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 2, afp(acc0[i].z * scales_data[gn0 + 2]));
        if (gn0 + 3 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 3, afp(acc0[i].w * scales_data[gn0 + 3]));
        if (gn0 + 4 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 4, afp(acc1[i].x * scales_data[gn0 + 4]));
        if (gn0 + 5 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 5, afp(acc1[i].y * scales_data[gn0 + 5]));
        if (gn0 + 6 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 6, afp(acc1[i].z * scales_data[gn0 + 6]));
        if (gn0 + 7 < p.N) buffer_st1(top_blob_data, gm * p.N + gn0 + 7, afp(acc1[i].w * scales_data[gn0 + 7]));
    }
#endif
}
)GLSL";

static bool env_flag_on(const char* name)
{
    const char* v = std::getenv(name);
    return v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T');
}

static bool env_h3_w4a8_enabled()
{
    return env_flag_on("H3_W4A8_INT8") || env_flag_on("H3_INT8_COOPMAT");
}

static bool env_h3_w8a8_enabled()
{
    return env_flag_on("H3_W8A8_INT8") || env_flag_on("H3_INT8_COOPMAT");
}

static const char* env_calib_out_path()
{
    const char* v = std::getenv("H3_CALIB_OUT");
    return (v && v[0] != '\0') ? v : nullptr;
}

static const char* env_smooth_calib_path()
{
    const char* v = std::getenv("H3_SMOOTH_CALIB");
    return (v && v[0] != '\0') ? v : nullptr;
}

static const std::unordered_map<std::string, std::vector<float>>& get_smooth_calib_map()
{
    static std::mutex s_mu;
    static std::string s_loaded_path;
    static std::unordered_map<std::string, std::vector<float>> s_map;
    std::lock_guard<std::mutex> lk(s_mu);
    const char* p = env_smooth_calib_path();
    std::string path = p ? std::string(p) : std::string();
    if (path != s_loaded_path)
    {
        s_map.clear();
        s_loaded_path = path;
        if (!path.empty())
        {
            FILE* fp = std::fopen(path.c_str(), "rb");
            if (fp)
            {
                while (true)
                {
                    uint32_t nlen = 0;
                    if (std::fread(&nlen, 4, 1, fp) != 1 || nlen > 1024)
                        break;
                    std::string lname(nlen, '\0');
                    if (std::fread(&lname[0], 1, nlen, fp) != nlen)
                        break;
                    uint32_t k = 0;
                    if (std::fread(&k, 4, 1, fp) != 1 || k > 131072)
                        break;
                    std::vector<float> vals(k);
                    if (std::fread(vals.data(), 4, k, fp) != k)
                        break;
                    auto it = s_map.find(lname);
                    if (it == s_map.end())
                        s_map.emplace(std::move(lname), std::move(vals));
                    else if (it->second.size() == k)
                    {
                        for (uint32_t i = 0; i < k; i++)
                            if (vals[i] > it->second[i]) it->second[i] = vals[i];
                    }
                }
                std::fclose(fp);
                fprintf(stderr, "[QuantGemm] Loaded SmoothQuant calib (%zu layers) from %s\n", s_map.size(), path.c_str());
            }
        }
    }
    return s_map;
}

static void append_calib_record(const char* path, const std::string& layer_name, int K, const float* data)
{
    static std::mutex s_mu;
    static bool s_truncated = false;
    std::lock_guard<std::mutex> lk(s_mu);
    FILE* fp = std::fopen(path, s_truncated ? "ab" : "wb");
    if (!fp)
        return;
    s_truncated = true;
    const uint32_t nlen = (uint32_t)layer_name.size();
    const uint32_t k_u32 = (uint32_t)K;
    std::fwrite(&nlen, 4, 1, fp);
    std::fwrite(layer_name.data(), 1, nlen, fp);
    std::fwrite(&k_u32, 4, 1, fp);
    std::fwrite(data, 4, (size_t)K, fp);
    std::fclose(fp);
}

#endif // NCNN_VULKAN

} // namespace

QuantGemm::QuantGemm()
    : qtype_(0), N_(0), K_(0), group_size_(32)
#if NCNN_VULKAN
    , pipeline_(nullptr), pipeline_pack4_(nullptr)
    , pipeline_bm128_(nullptr), pipeline_bm128_pack4_(nullptr)
    , pipeline_quant_act_(nullptr), pipeline_quant_act_pack4_(nullptr)
    , pipeline_calib_(nullptr), pipeline_calib_pack4_(nullptr)
    , use_coopmat_(false), use_w8a8_int8_(false), use_w4a8_int8_(false)
    , has_smooth_(false), calib_enabled_(false)
#endif
{
    one_blob_only = true;
    support_inplace = false;
    support_packing = false;
    support_bf16_storage = true;
    support_fp16_storage = false;
    support_int8_storage = false;

    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = false;
}

int QuantGemm::load_param(const ncnn::ParamDict& pd)
{
    qtype_ = pd.get(0, 0);
    N_ = pd.get(1, 0);
    K_ = pd.get(2, 0);
    group_size_ = pd.get(3, 32);

    if ((qtype_ != kQTypeQ8_0 && qtype_ != kQTypeQ4_1 && qtype_ != kQTypeQ2_1
         && qtype_ != kQTypeQ4_SQ && qtype_ != kQTypeQ8_SQ)
        || N_ <= 0 || K_ <= 0 || group_size_ != 32
        || (N_ % 2) != 0 || (K_ % 32) != 0)
    {
        fprintf(stderr, "QuantGemm invalid params: qtype=%d N=%d K=%d G=%d\n", qtype_, N_, K_, group_size_);
        return -1;
    }
    return 0;
}

int QuantGemm::load_model(const ncnn::ModelBin& mb)
{
    const int groups_per_row = K_ / group_size_;
    if (qtype_ == kQTypeQ8_0)
    {
        qdata_ = mb.load(N_ * (K_ / 4), 1);
        scales_ = mb.load((N_ * groups_per_row) / 2, 1);
    }
    else if (qtype_ == kQTypeQ4_1)
    {
        qdata_ = mb.load(N_ * (K_ / 8), 1);
        scales_ = mb.load(N_ * groups_per_row, 1);
    }
    else if (qtype_ == kQTypeQ2_1)
    {
        qdata_ = mb.load(N_ * (K_ / 16), 1);
        scales_ = mb.load(N_ * groups_per_row, 1);
    }
    else if (qtype_ == kQTypeQ4_SQ)
    {
        qdata_ = mb.load(N_ * (K_ / 8), 1);
        sub_scales_ = mb.load((N_ * groups_per_row) / 4, 1);
        scales_ = mb.load(N_, 1);
        smooth_inv_s_ = mb.load(K_, 1);
        if (sub_scales_.empty() || smooth_inv_s_.empty())
            return -100;
    }
    else if (qtype_ == kQTypeQ8_SQ)
    {
        qdata_ = mb.load(N_ * (K_ / 4), 1);
        scales_ = mb.load(N_, 1);
        smooth_inv_s_ = mb.load(K_, 1);
        if (smooth_inv_s_.empty())
            return -100;
    }
    else
    {
        return -1;
    }

    if (qdata_.empty() || scales_.empty())
        return -100;

    // Detect unit smooth_inv_s (all 1.0) and hash smooth_inv_s for safe Q/K/V activation sharing
    unit_smooth_ = true;
    smooth_hash_ = 0;
    if (!smooth_inv_s_.empty() && smooth_inv_s_.w == K_)
    {
        const float* p = reinterpret_cast<const float*>(smooth_inv_s_.data);
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < K_; i++)
        {
            if (std::fabs(p[i] - 1.0f) > 1e-6f)
                unit_smooth_ = false;
            uint32_t bits = 0;
            std::memcpy(&bits, &p[i], 4);
            h = (h ^ bits) * 1099511628211ULL;
        }
        smooth_hash_ = unit_smooth_ ? 0ULL : h;
    }
    return 0;
}

bool QuantGemm::shares_smooth_with(const QuantGemm& other) const
{
    if (K_ != other.K_)
        return false;
    if (!has_smooth_ && !other.has_smooth_)
        return true;
    if (has_smooth_ != other.has_smooth_)
        return false;
    if (unit_smooth_ && other.unit_smooth_)
        return true;
    if (smooth_hash_ != other.smooth_hash_)
        return false;
    if (!smooth_inv_s_.empty() && !other.smooth_inv_s_.empty())
        return std::memcmp(smooth_inv_s_.data, other.smooth_inv_s_.data, size_t(K_) * sizeof(float)) == 0;
    return true;
}

inline float bf16_bits_to_f32(uint16_t b)
{
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_bits(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

int QuantGemm::forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.w != K_ || bottom_blob.elempack != 1
        || (bottom_blob.elemsize != 4u && bottom_blob.elemsize != 2u))
        return -1;

    const bool is_bf16 = (bottom_blob.elemsize == 2u);
    const int M = bottom_blob.h;
    top_blob.create(N_, M, bottom_blob.elemsize, 1, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const int groups_per_row = K_ / group_size_;
    const uint8_t* qbytes = static_cast<const uint8_t*>(qdata_.data);
    const uint16_t* s_u16 = static_cast<const uint16_t*>(scales_.data);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int m = 0; m < M; m++)
    {
        std::vector<float> a_tmp;
        const float* a_row = nullptr;
        if (is_bf16)
        {
            a_tmp.resize(K_);
            const uint16_t* src_bf16 = bottom_blob.row<const uint16_t>(m);
            for (int k = 0; k < K_; k++)
                a_tmp[k] = bf16_bits_to_f32(src_bf16[k]);
            a_row = a_tmp.data();
        }
        else
        {
            a_row = bottom_blob.row(m);
        }

        float* c_row_f32 = is_bf16 ? nullptr : top_blob.row(m);
        uint16_t* c_row_bf16 = is_bf16 ? top_blob.row<uint16_t>(m) : nullptr;
        for (int n = 0; n < N_; n++)
        {
            float sum = 0.f;
            if (qtype_ == kQTypeQ8_0)
            {
                const int8_t* b_q = reinterpret_cast<const int8_t*>(qbytes) + (size_t)n * K_;
                const uint16_t* b_s = s_u16 + (size_t)n * groups_per_row;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_s[g]);
                    const int base = g * 32;
                    float gsum = 0.f;
                    for (int i = 0; i < 32; i++)
                        gsum += a_row[base + i] * (float)b_q[base + i];
                    sum += gsum * sc;
                }
            }
            else if (qtype_ == kQTypeQ4_1)
            {
                const uint8_t* b_q = qbytes + (size_t)n * (K_ / 2);
                const uint16_t* b_sm = s_u16 + (size_t)n * groups_per_row * 2;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_sm[g * 2]);
                    const float mn = fp16_bits_to_f32(b_sm[g * 2 + 1]);
                    const int abase = g * 32;
                    const int qbase = g * 16;
                    for (int p = 0; p < 16; p++)
                    {
                        const uint8_t packed = b_q[qbase + p];
                        const float w0 = (float)(packed & 0x0Fu) * sc + mn;
                        const float w1 = (float)((packed >> 4) & 0x0Fu) * sc + mn;
                        sum += a_row[abase + p * 2] * w0 + a_row[abase + p * 2 + 1] * w1;
                    }
                }
            }
            else if (qtype_ == kQTypeQ8_SQ)
            {
                const int8_t* b_q = reinterpret_cast<const int8_t*>(qbytes) + (size_t)n * K_;
                const float row_sc = reinterpret_cast<const float*>(scales_.data)[n];
                const float* inv_s = smooth_inv_s_.empty() ? nullptr : reinterpret_cast<const float*>(smooth_inv_s_.data);
                float rsum = 0.f;
                for (int k = 0; k < K_; k++)
                {
                    const float a = inv_s ? (a_row[k] * inv_s[k]) : a_row[k];
                    rsum += a * (float)b_q[k];
                }
                sum = rsum * row_sc;
            }
            else if (qtype_ == kQTypeQ4_SQ)
            {
                const uint8_t* b_q = qbytes + (size_t)n * (K_ / 2);
                const uint8_t* b_ss = static_cast<const uint8_t*>(sub_scales_.data) + (size_t)n * groups_per_row;
                const float row_sc = reinterpret_cast<const float*>(scales_.data)[n];
                const float* inv_s = smooth_inv_s_.empty() ? nullptr : reinterpret_cast<const float*>(smooth_inv_s_.data);
                float rsum = 0.f;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float ss = (float)b_ss[g];
                    const int abase = g * 32;
                    const int qbase = g * 16;
                    float gsum = 0.f;
                    for (int p = 0; p < 16; p++)
                    {
                        const uint8_t packed = b_q[qbase + p];
                        const float q0 = (float)((int)(packed & 0x0Fu) - 8);
                        const float q1 = (float)((int)((packed >> 4) & 0x0Fu) - 8);
                        const float a0 = inv_s ? (a_row[abase + p * 2] * inv_s[abase + p * 2]) : a_row[abase + p * 2];
                        const float a1 = inv_s ? (a_row[abase + p * 2 + 1] * inv_s[abase + p * 2 + 1]) : a_row[abase + p * 2 + 1];
                        gsum += a0 * q0 + a1 * q1;
                    }
                    rsum += gsum * ss;
                }
                sum = rsum * row_sc;
            }
            else
            {
                const uint8_t* b_q = qbytes + (size_t)n * (K_ / 4);
                const uint16_t* b_sm = s_u16 + (size_t)n * groups_per_row * 2;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(b_sm[g * 2]);
                    const float mn = fp16_bits_to_f32(b_sm[g * 2 + 1]);
                    const int abase = g * 32;
                    const int qbase = g * 8;
                    for (int b = 0; b < 8; b++)
                    {
                        const uint8_t packed = b_q[qbase + b];
                        for (int j = 0; j < 4; j++)
                        {
                            const float w = (float)((packed >> (j * 2)) & 0x03u) * sc + mn;
                            sum += a_row[abase + b * 4 + j] * w;
                        }
                    }
                }
            }
            if (is_bf16)
                c_row_bf16[n] = f32_to_bf16_bits(sum);
            else
                c_row_f32[n] = sum;
        }
    }
    return 0;
}

#if NCNN_VULKAN

namespace {
thread_local const QuantGemmRowPatchHook* g_active_row_patch_hook = nullptr;
} // namespace

QuantGemmRowPatchHook::QuantGemmRowPatchHook(HasLayerFn has_fn, ApplyVkFn apply_fn, void* c, int start, int count)
    : has_layer(has_fn), apply_vk(apply_fn), ctx(c), row_start(start), row_count(count), prev_(g_active_row_patch_hook)
{
    g_active_row_patch_hook = this;
}

QuantGemmRowPatchHook::~QuantGemmRowPatchHook()
{
    g_active_row_patch_hook = prev_;
}

const QuantGemmRowPatchHook* QuantGemmRowPatchHook::current()
{
    return g_active_row_patch_hook;
}

int QuantGemm::create_pipeline(const ncnn::Option& opt)
{
    if (!opt.use_vulkan_compute)
        return 0;

    pipeline_ = nullptr;
    pipeline_pack4_ = nullptr;
    pipeline_bm128_ = nullptr;
    pipeline_bm128_pack4_ = nullptr;
    pipeline_quant_act_ = nullptr;
    pipeline_quant_act_pack4_ = nullptr;
    pipeline_calib_ = nullptr;
    pipeline_calib_pack4_ = nullptr;
    use_w8a8_int8_ = false;
    use_w4a8_int8_ = false;
    has_smooth_ = ((qtype_ == kQTypeQ4_SQ || qtype_ == kQTypeQ8_SQ) && !unit_smooth_)
                  || (qtype_ == kQTypeQ4_1 && env_h3_w4a8_enabled() && env_smooth_calib_path() != nullptr);
    calib_enabled_ = (env_calib_out_path() != nullptr);

    const h3::VkDeviceCaps caps = h3::query_vk_device_caps(vkdev);
    use_coopmat_ = caps.supports_fp16_coopmat;

    auto build_shader = [&](const char* src, bool pack4, bool smooth, int lx, int ly, ncnn::Pipeline*& out_pipe) -> int {
        char key_buf[128];
        std::snprintf(key_buf, sizeof(key_buf), "qgemm:%p|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d",
            (const void*)src, int(pack4), int(smooth),
            int(opt.use_bf16_storage), int(opt.use_bf16_packed),
            int(opt.use_fp16_storage), int(opt.use_fp16_packed), int(opt.use_fp16_arithmetic),
            int(opt.use_int8_storage), lx, ly);
        const std::string cache_key(key_buf);

        if (auto* cached = h3::vk_pipeline_cache_find(vkdev, cache_key))
        {
            out_pipe = cached;
            return 0;
        }
        std::string shader_src(src);
        std::string defs;
        if (pack4) defs += "#define QUANT_GEMM_PACK4 1\n";
        if (smooth) defs += "#define QUANT_ACT_SMOOTH 1\n";
        if (lx == 256 && src == k_quant_gemm_w4a8_coopmat_shader) defs += "#define QUANT_GEMM_BM128 1\n";
        if (!defs.empty())
        {
            const auto pos = shader_src.find("#version 450\n");
            if (pos == std::string::npos)
                return -1;
            shader_src.insert(pos + std::strlen("#version 450\n"), defs);
        }
        std::vector<uint32_t> spirv;
        int ret = ncnn::compile_spirv_module(shader_src.c_str(), opt, spirv);
        if (ret != 0)
            return ret;
        auto pipe = std::make_unique<ncnn::Pipeline>(vkdev);
        if ((src == k_quant_gemm_w4a8_coopmat_shader || src == k_quant_gemm_w8a8_coopmat_shader) && caps.supports_sg32)
            pipe->set_subgroup_size(32);
        pipe->set_local_size_xyz(lx, ly, 1);
        ret = pipe->create(
            spirv.data(), spirv.size() * sizeof(uint32_t),
            std::vector<ncnn::vk_specialization_type>());
        if (ret != 0)
            return ret;
        out_pipe = h3::vk_pipeline_cache_store(vkdev, cache_key, std::move(pipe));
        return 0;
    };

    if (calib_enabled_)
    {
        if (build_shader(k_calib_act_max_shader, false, false, 128, 1, pipeline_calib_) != 0
            || (opt.use_packing_layout && build_shader(k_calib_act_max_shader, true, false, 128, 1, pipeline_calib_pack4_) != 0))
        {
            calib_enabled_ = false;
        }
    }

    const bool want_w4 = (qtype_ == kQTypeQ4_SQ) || (qtype_ == kQTypeQ4_1 && env_h3_w4a8_enabled());
    const bool want_w8 = (qtype_ == kQTypeQ8_SQ) || (qtype_ == kQTypeQ8_0 && env_h3_w8a8_enabled());
    if ((want_w4 || want_w8) && (K_ % 64) == 0 && caps.supports_int8_coopmat_16x16x32)
    {
        {
            const char* gemm_src = want_w4 ? k_quant_gemm_w4a8_coopmat_shader : k_quant_gemm_w8a8_coopmat_shader;
            int ret = build_shader(k_quant_act_i8_shader, false, has_smooth_, 128, 1, pipeline_quant_act_);
            if (ret == 0)
                ret = build_shader(gemm_src, false, false, 128, 1, pipeline_);
            if (ret == 0 && opt.use_packing_layout)
            {
                ret = build_shader(k_quant_act_i8_shader, true, has_smooth_, 128, 1, pipeline_quant_act_pack4_);
                if (ret == 0)
                    ret = build_shader(gemm_src, true, false, 128, 1, pipeline_pack4_);
            }
            if (ret == 0)
            {
                // Optional 128x128x64 8-warp big-tile W4A8 kernel (2x B-weight reuse & 2x less Q4 unpack per FLOP)
                const auto& limits = vkdev->info.physicalDeviceProperties().limits;
                if (want_w4
                    && vkdev->info.max_shared_memory_size() >= 24576
                    && limits.maxComputeWorkGroupInvocations >= 256
                    && limits.maxComputeWorkGroupSize[0] >= 256
                    && vkdev->info.max_compute_workgroup_subgroups() >= 8)
                {
                    if (build_shader(k_quant_gemm_w4a8_coopmat_shader, false, false, 256, 1, pipeline_bm128_) == 0)
                    {
                        if (opt.use_packing_layout)
                            build_shader(k_quant_gemm_w4a8_coopmat_shader, true, false, 256, 1, pipeline_bm128_pack4_);
                    }
                }
                use_coopmat_ = true;
                use_w4a8_int8_ = want_w4;
                use_w8a8_int8_ = want_w8;
                static bool logged_w4 = false;
                static bool logged_w8 = false;
                if (want_w4 && !logged_w4)
                {
                    logged_w4 = true;
                    fprintf(stderr, "[QuantGemm] H3 W4A8-INT8 16x16x32 CoopMat ACTIVE (Q4_INT 4.26 bpw%s%s)\n",
                            pipeline_bm128_ ? " + 128x128 8-warp" : "",
                            has_smooth_ ? " + SmoothQuant" : "");
                }
                else if (want_w8 && !logged_w8)
                {
                    logged_w8 = true;
                    fprintf(stderr, "[QuantGemm] H3 W8A8-INT8 16x16x32 CoopMat ACTIVE (%s)\n",
                            has_smooth_ ? "SmoothQuant" : "per-token x per-channel");
                }
                return 0;
            }
            fprintf(stderr, "[QuantGemm] H3 INT8 CoopMat pipeline failed (ret=%d), falling back\n", ret);
            pipeline_ = nullptr;
            pipeline_pack4_ = nullptr;
            pipeline_quant_act_ = nullptr;
            pipeline_quant_act_pack4_ = nullptr;
        }
    }

    if (qtype_ == kQTypeQ4_SQ || qtype_ == kQTypeQ8_SQ)
    {
        // SIMT GPU fallback for SmoothQuant formats on GPUs without INT8 16x16x32 CoopMat (e.g. Apple Silicon / MoltenVK)
        use_coopmat_ = false;
        const bool is_w4 = (qtype_ == kQTypeQ4_SQ);
        const char* simt_src = is_w4 ? k_quant_gemm_q4_sq_simt_shader : k_quant_gemm_q8_sq_simt_shader;
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        int ret = -1;
        if (vkdev->info.max_shared_memory_size() >= 28672
            && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeWorkGroupSize[0] >= 16
            && limits.maxComputeWorkGroupSize[1] >= 16)
        {
            ret = build_shader(simt_src, false, false, 16, 16, pipeline_);
            if (ret == 0 && opt.use_packing_layout)
            {
                ret = build_shader(simt_src, true, false, 16, 16, pipeline_pack4_);
                if (ret != 0)
                {
                    pipeline_ = nullptr;
                }
            }
        }
        if (ret == 0)
        {
            static bool logged_sq_simt_w4 = false;
            static bool logged_sq_simt_w8 = false;
            if (is_w4 && !logged_sq_simt_w4)
            {
                logged_sq_simt_w4 = true;
                fprintf(stderr, "[QuantGemm] H3 Q4_SQ SIMT 64x128x32 FP32-FMA (4x8) ACTIVE (4.26 bpw, fused SmoothQuant)\n");
            }
            else if (!is_w4 && !logged_sq_simt_w8)
            {
                logged_sq_simt_w8 = true;
                fprintf(stderr, "[QuantGemm] H3 Q8_SQ SIMT 64x128x32 FP32-FMA (4x8) ACTIVE (fused SmoothQuant)\n");
            }
            return 0;
        }
        static bool logged_cpu_fb = false;
        if (!logged_cpu_fb)
        {
            logged_cpu_fb = true;
            fprintf(stderr, "[QuantGemm] SmoothQuant qtype=%d GPU pipeline unavailable (ret=%d); falling back to CPU\n", qtype_, ret);
        }
        support_vulkan = false;
        return 0;
    }

    auto pick_shader = [&](bool coop) -> const char* {
        if (qtype_ == kQTypeQ8_0)
            return coop ? k_quant_gemm_q8_coopmat_shader : k_quant_gemm_q8_shader;
        if (qtype_ == kQTypeQ4_1)
            return coop ? k_quant_gemm_q4_1_coopmat_shader : k_quant_gemm_q4_1_shader;
        return coop ? k_quant_gemm_q2_1_coopmat_shader : k_quant_gemm_q2_1_shader;
    };

    auto try_build = [&](bool coop) -> int {
        const int lx = coop ? 128 : 16;
        const int ly = coop ? 1 : 16;
        int ret = build_shader(pick_shader(coop), false, false, lx, ly, pipeline_);
        if (ret != 0)
            return ret;
        if (opt.use_packing_layout)
        {
            ret = build_shader(pick_shader(coop), true, false, lx, ly, pipeline_pack4_);
            if (ret != 0)
            {
                pipeline_ = nullptr;
                return ret;
            }
        }
        return 0;
    };

    int ret = try_build(use_coopmat_);
    if (ret != 0 && use_coopmat_)
    {
        fprintf(stderr, "QuantGemm coopmat pipeline failed (ret=%d), falling back to SIMT\n", ret);
        use_coopmat_ = false;
        ret = try_build(false);
    }
    if (ret != 0)
    {
        fprintf(stderr, "QuantGemm failed to build Vulkan pipeline (qtype=%d, ret=%d)\n", qtype_, ret);
        return ret;
    }
    return 0;
}

int QuantGemm::destroy_pipeline(const ncnn::Option& opt)
{
    if (calib_enabled_ && !calib_max_vk_.empty() && vkdev)
    {
        const char* path = env_calib_out_path();
        if (path)
        {
            ncnn::Option dl_opt = opt;
            dl_opt.use_bf16_storage = false;
            dl_opt.use_bf16_packed = false;
            dl_opt.use_fp16_storage = false;
            dl_opt.use_fp16_packed = false;
            dl_opt.use_packing_layout = false;
            ncnn::VkAllocator* staging = vkdev->acquire_staging_allocator();
            dl_opt.staging_vkallocator = staging;
            ncnn::Mat host_max;
            ncnn::VkCompute cmd(vkdev);
            cmd.record_download(calib_max_vk_, host_max, dl_opt);
            cmd.submit_and_wait();
            vkdev->reclaim_staging_allocator(staging);
            if (!host_max.empty() && host_max.w == K_)
            {
                append_calib_record(path, name, K_, reinterpret_cast<const float*>(host_max.data));
            }
        }
    }
    // Pipelines are owned by the per-device vk_runtime pipeline cache.
    pipeline_ = nullptr;
    pipeline_pack4_ = nullptr;
    pipeline_bm128_ = nullptr;
    pipeline_bm128_pack4_ = nullptr;
    pipeline_quant_act_ = nullptr;
    pipeline_quant_act_pack4_ = nullptr;
    pipeline_calib_ = nullptr;
    pipeline_calib_pack4_ = nullptr;
    qdata_vk_.release();
    scales_vk_.release();
    sub_scales_vk_.release();
    smooth_inv_s_vk_.release();
    calib_max_vk_.release();
    return 0;
}

int QuantGemm::upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt)
{
    // CRITICAL: disable bf16/fp16/packing conversion so raw uint32 quantized bytes upload bit-exact!
    ncnn::Option raw_opt = opt;
    raw_opt.use_bf16_storage = false;
    raw_opt.use_bf16_packed = false;
    raw_opt.use_fp16_storage = false;
    raw_opt.use_fp16_packed = false;
    raw_opt.use_packing_layout = false;

    const int groups_per_row = K_ / group_size_;

    if (use_w4a8_int8_ && qtype_ == kQTypeQ4_1)
    {
        // Convert existing Q4_1 (group=32) -> Q4_INT (4.26 bpw) + optional SmoothQuant in parallel on CPU
        const uint8_t* src_q = reinterpret_cast<const uint8_t*>(qdata_.data);
        const uint16_t* src_sm = reinterpret_cast<const uint16_t*>(scales_.data);

        std::vector<float> smooth_s((size_t)K_, 1.0f);
        ncnn::Mat smooth_inv_mat(K_, (size_t)4);
        float* inv_ptr = reinterpret_cast<float*>(smooth_inv_mat.data);
        for (int c = 0; c < K_; c++) inv_ptr[c] = 1.0f;

        if (has_smooth_)
        {
            const auto& cmap = get_smooth_calib_map();
            auto it = cmap.find(name);
            if (it != cmap.end() && (int)it->second.size() == K_)
            {
                const std::vector<float>& amax = it->second;
                std::vector<float> w_col_max((size_t)K_, 0.0f);
                for (int n = 0; n < N_; n++)
                {
                    const uint8_t* q_row = src_q + (size_t)n * (K_ / 2);
                    const uint16_t* sm_row = src_sm + (size_t)n * groups_per_row * 2;
                    for (int g = 0; g < groups_per_row; g++)
                    {
                        const float sc = fp16_bits_to_f32(sm_row[g * 2]);
                        const float mn = fp16_bits_to_f32(sm_row[g * 2 + 1]);
                        const int cbase = g * 32;
                        const int qbase = g * 16;
                        for (int p = 0; p < 16; p++)
                        {
                            const uint8_t pk = q_row[qbase + p];
                            const float a0 = std::fabs(float(pk & 0x0Fu) * sc + mn);
                            const float a1 = std::fabs(float((pk >> 4) & 0x0Fu) * sc + mn);
                            if (a0 > w_col_max[cbase + p * 2]) w_col_max[cbase + p * 2] = a0;
                            if (a1 > w_col_max[cbase + p * 2 + 1]) w_col_max[cbase + p * 2 + 1] = a1;
                        }
                    }
                }
                for (int c = 0; c < K_; c++)
                {
                    if (amax[c] > 1e-6f && w_col_max[c] > 1e-6f)
                    {
                        float s = std::sqrt(amax[c] / w_col_max[c]);
                        if (s < 1e-3f) s = 1e-3f;
                        if (s > 1e3f) s = 1e3f;
                        smooth_s[c] = s;
                        inv_ptr[c] = 1.0f / s;
                    }
                }
            }
        }

        ncnn::Mat dst_qdata(N_ * (K_ / 8), (size_t)4);
        ncnn::Mat dst_sub((N_ * groups_per_row) / 4, (size_t)4);
        ncnn::Mat dst_scales(N_, (size_t)4);
        if (dst_qdata.empty() || dst_sub.empty() || dst_scales.empty())
            return -100;

        uint8_t* dq_all = reinterpret_cast<uint8_t*>(dst_qdata.data);
        uint8_t* ds_all = reinterpret_cast<uint8_t*>(dst_sub.data);
        float* dsc_all = reinterpret_cast<float*>(dst_scales.data);

        auto convert_rows = [&](int n_begin, int n_end) {
            std::vector<float> row_vals((size_t)K_);
            for (int n = n_begin; n < n_end; n++)
            {
                const uint8_t* q_row = src_q + (size_t)n * (K_ / 2);
                const uint16_t* sm_row = src_sm + (size_t)n * groups_per_row * 2;
                float rmax = 0.0f;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(sm_row[g * 2]);
                    const float mn = fp16_bits_to_f32(sm_row[g * 2 + 1]);
                    const int cbase = g * 32;
                    const int qbase = g * 16;
                    for (int p = 0; p < 16; p++)
                    {
                        const uint8_t pk = q_row[qbase + p];
                        const float v0 = (float(pk & 0x0Fu) * sc + mn) * smooth_s[cbase + p * 2];
                        const float v1 = (float((pk >> 4) & 0x0Fu) * sc + mn) * smooth_s[cbase + p * 2 + 1];
                        row_vals[cbase + p * 2] = v0;
                        row_vals[cbase + p * 2 + 1] = v1;
                        const float a0 = std::fabs(v0);
                        const float a1 = std::fabs(v1);
                        if (a0 > rmax) rmax = a0;
                        if (a1 > rmax) rmax = a1;
                    }
                }
                const float row_sc = (rmax > 0.0f) ? (rmax / 126.0f) : 0.0f;
                dsc_all[n] = row_sc;
                uint8_t* dq_row = dq_all + (size_t)n * (K_ / 2);
                uint8_t* ds_row = ds_all + (size_t)n * groups_per_row;

                for (int g = 0; g < groups_per_row; g++)
                {
                    const int gbase = g * 32;
                    float gmax = 0.0f;
                    for (int i = 0; i < 32; i++)
                    {
                        const float a = std::fabs(row_vals[gbase + i]);
                        if (a > gmax) gmax = a;
                    }
                    int best_ss = 0;
                    if (row_sc > 0.0f && gmax > 0.0f)
                    {
                        int init_ss = (int)std::ceil(gmax / (7.0f * row_sc));
                        if (init_ss < 1) init_ss = 1;
                        if (init_ss > 18) init_ss = 18;
                        int lo = std::max(1, init_ss - 1);
                        int hi = std::min(18, init_ss + 1);
                        best_ss = init_ss;
                        double best_err = 1e30;
                        for (int cand = lo; cand <= hi; cand++)
                        {
                            const float gsc = row_sc * float(cand);
                            const float inv_gsc = 1.0f / gsc;
                            double err = 0.0;
                            for (int i = 0; i < 32; i++)
                            {
                                const float v = row_vals[gbase + i];
                                float q = std::round(v * inv_gsc);
                                if (q < -7.0f) q = -7.0f;
                                if (q > 7.0f) q = 7.0f;
                                const double d = double(v - q * gsc);
                                err += d * d;
                            }
                            if (err < best_err) { best_err = err; best_ss = cand; }
                        }
                    }
                    ds_row[g] = (uint8_t)best_ss;
                    const float gsc = row_sc * float(best_ss);
                    const float inv_gsc = (gsc > 0.0f) ? (1.0f / gsc) : 0.0f;
                    const int qbase = g * 16;
                    for (int p = 0; p < 16; p++)
                    {
                        int q0 = (int)std::lrintf(row_vals[gbase + p * 2] * inv_gsc);
                        int q1 = (int)std::lrintf(row_vals[gbase + p * 2 + 1] * inv_gsc);
                        if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                        if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                        dq_row[qbase + p] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
                    }
                }
            }
        };

        const int num_threads = std::max(1, std::min((int)std::thread::hardware_concurrency(), (N_ + 127) / 128));
        if (num_threads <= 1) convert_rows(0, N_);
        else
        {
            std::vector<std::thread> workers;
            const int chunk = (N_ + num_threads - 1) / num_threads;
            for (int t = 1; t < num_threads; t++)
            {
                const int b = t * chunk, e = std::min(N_, b + chunk);
                if (b < e) workers.emplace_back(convert_rows, b, e);
            }
            convert_rows(0, std::min(N_, chunk));
            for (auto& w : workers) w.join();
        }

        cmd.record_upload(dst_qdata, qdata_vk_, raw_opt);
        cmd.record_upload(dst_sub, sub_scales_vk_, raw_opt);
        cmd.record_upload(dst_scales, scales_vk_, raw_opt);
        if (has_smooth_)
            cmd.record_upload(smooth_inv_mat, smooth_inv_s_vk_, raw_opt);
    }
    else if (use_w8a8_int8_ && qtype_ == kQTypeQ8_0)
    {
        const int k_u32 = K_ / 4;
        const int8_t* src_q = reinterpret_cast<const int8_t*>(qdata_.data);
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(scales_.data);
        ncnn::Mat pc_qdata(N_ * k_u32, (size_t)4);
        ncnn::Mat pc_scales(N_, (size_t)4);
        if (pc_qdata.empty() || pc_scales.empty())
            return -100;
        int8_t* dst_q = reinterpret_cast<int8_t*>(pc_qdata.data);
        float* dst_s = reinterpret_cast<float*>(pc_scales.data);

        auto convert_rows = [&](int n_begin, int n_end) {
            for (int n = n_begin; n < n_end; n++)
            {
                const int8_t* q_row = src_q + (size_t)n * K_;
                const uint16_t* s_row = src_s + (size_t)n * groups_per_row;
                float row_max = 0.0f;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float sc = fp16_bits_to_f32(s_row[g]);
                    const int8_t* qg = q_row + g * 32;
                    int gmax = 0;
                    for (int i = 0; i < 32; i++)
                    {
                        int v = qg[i] < 0 ? -int(qg[i]) : int(qg[i]);
                        if (v > gmax) gmax = v;
                    }
                    const float abs_v = float(gmax) * std::fabs(sc);
                    if (abs_v > row_max) row_max = abs_v;
                }
                const float w_scale = (row_max > 0.0f) ? (row_max / 127.0f) : 0.0f;
                const float inv_w_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                dst_s[n] = w_scale;
                int8_t* dq_row = dst_q + (size_t)n * K_;
                for (int g = 0; g < groups_per_row; g++)
                {
                    const float ratio = fp16_bits_to_f32(s_row[g]) * inv_w_scale;
                    const int8_t* qg = q_row + g * 32;
                    int8_t* dqg = dq_row + g * 32;
                    for (int i = 0; i < 32; i++)
                    {
                        int q = (int)std::lrintf(float(qg[i]) * ratio);
                        if (q < -127) q = -127; else if (q > 127) q = 127;
                        dqg[i] = (int8_t)q;
                    }
                }
            }
        };
        const int num_threads = std::max(1, std::min((int)std::thread::hardware_concurrency(), (N_ + 255) / 256));
        if (num_threads <= 1) convert_rows(0, N_);
        else
        {
            std::vector<std::thread> workers;
            const int chunk = (N_ + num_threads - 1) / num_threads;
            for (int t = 1; t < num_threads; t++)
            {
                const int b = t * chunk, e = std::min(N_, b + chunk);
                if (b < e) workers.emplace_back(convert_rows, b, e);
            }
            convert_rows(0, std::min(N_, chunk));
            for (auto& w : workers) w.join();
        }
        cmd.record_upload(pc_qdata, qdata_vk_, raw_opt);
        cmd.record_upload(pc_scales, scales_vk_, raw_opt);
    }
    else
    {
        cmd.record_upload(qdata_, qdata_vk_, raw_opt);
        cmd.record_upload(scales_, scales_vk_, raw_opt);
        if (qtype_ == kQTypeQ4_SQ)
            cmd.record_upload(sub_scales_, sub_scales_vk_, raw_opt);
        if (qtype_ == kQTypeQ4_SQ || qtype_ == kQTypeQ8_SQ)
            cmd.record_upload(smooth_inv_s_, smooth_inv_s_vk_, raw_opt);
    }

    if (calib_enabled_)
    {
        ncnn::Mat zeros(K_, (size_t)4);
        if (!zeros.empty())
        {
            std::memset(zeros.data, 0, (size_t)K_ * 4);
            cmd.record_upload(zeros, calib_max_vk_, raw_opt);
        }
    }

    if (qdata_vk_.empty() || scales_vk_.empty()
        || ((use_w4a8_int8_ || qtype_ == kQTypeQ4_SQ) && sub_scales_vk_.empty())
        || (((has_smooth_ && (use_w4a8_int8_ || use_w8a8_int8_)) || qtype_ == kQTypeQ4_SQ || qtype_ == kQTypeQ8_SQ) && smooth_inv_s_vk_.empty()))
    {
        qdata_vk_.release();
        scales_vk_.release();
        sub_scales_vk_.release();
        smooth_inv_s_vk_.release();
        return -100;
    }
    if (opt.lightmode)
    {
        qdata_.release();
        scales_.release();
        sub_scales_.release();
        smooth_inv_s_.release();
    }
    return 0;
}

int QuantGemm::forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    const int elempack = bottom_blob.elempack;
    if (bottom_blob.empty() || bottom_blob.dims != 2 || bottom_blob.w != K_ || bottom_blob.h <= 0
        || (elempack != 1 && elempack != 4))
        return -1;

    const ncnn::Pipeline* pipe = (elempack == 4) ? pipeline_pack4_ : pipeline_;
    if (!pipe)
        return -1;

    const int M = bottom_blob.h * elempack;
    const size_t out_elemsize = bottom_blob.elemsize;
    if (top_blob.empty() || top_blob.dims != 2 || top_blob.w != N_ || top_blob.h != bottom_blob.h
        || top_blob.elemsize != out_elemsize || top_blob.elempack != elempack)
    {
        top_blob.create(N_, bottom_blob.h, out_elemsize, elempack, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;
    }

    if (calib_enabled_ && !calib_max_vk_.empty())
    {
        const ncnn::Pipeline* cpipe = (elempack == 4) ? pipeline_calib_pack4_ : pipeline_calib_;
        if (cpipe)
        {
            std::vector<ncnn::VkMat> c_bindings(2);
            c_bindings[0] = bottom_blob;
            c_bindings[1] = calib_max_vk_;
            std::vector<ncnn::vk_constant_type> c_constants(2);
            c_constants[0].i = M;
            c_constants[1].i = K_;
            ncnn::VkMat c_dispatcher;
            c_dispatcher.w = K_;
            c_dispatcher.h = 1;
            c_dispatcher.c = 1;
            cmd.record_pipeline(cpipe, c_bindings, c_constants, c_dispatcher);
        }
    }

    if (use_w8a8_int8_ || use_w4a8_int8_)
    {
        const ncnn::Pipeline* qpipe = (elempack == 4) ? pipeline_quant_act_pack4_ : pipeline_quant_act_;
        if (!qpipe)
            return -1;

        ncnn::VkMat act_i8;
        act_i8.create(M * (K_ / 4), 4u, 1, opt.workspace_vkallocator);
        ncnn::VkMat act_scale;
        act_scale.create(M, 4u, 1, opt.workspace_vkallocator);
        if (act_i8.empty() || act_scale.empty())
            return -100;

        std::vector<ncnn::VkMat> q_bindings(has_smooth_ ? 4 : 3);
        q_bindings[0] = bottom_blob;
        q_bindings[1] = act_i8;
        q_bindings[2] = act_scale;
        if (has_smooth_)
            q_bindings[3] = smooth_inv_s_vk_;

        std::vector<ncnn::vk_constant_type> q_constants(2);
        q_constants[0].i = M;
        q_constants[1].i = K_;

        ncnn::VkMat q_dispatcher;
        q_dispatcher.w = ((elempack == 4) ? (M / 4) : M) * 128;
        q_dispatcher.h = 1;
        q_dispatcher.c = 1;
        cmd.record_pipeline(qpipe, q_bindings, q_constants, q_dispatcher);

        std::vector<ncnn::VkMat> bindings(use_w4a8_int8_ ? 6 : 5);
        bindings[0] = act_i8;
        bindings[1] = act_scale;
        bindings[2] = top_blob;
        bindings[3] = qdata_vk_;
        bindings[4] = scales_vk_;
        if (use_w4a8_int8_)
            bindings[5] = sub_scales_vk_;

        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = M;
        constants[1].i = N_;
        constants[2].i = K_;
        constants[3].i = 0;
        constants[4].i = 0;
        constants[5].i = 0;

        const ncnn::Pipeline* bm128 = (elempack == 4) ? pipeline_bm128_pack4_ : pipeline_bm128_;
        const bool use_bm128 = use_w4a8_int8_ && bm128 && (M >= 128);
        ncnn::VkMat dispatcher;
        dispatcher.w = ((N_ + 127) / 128) * (use_bm128 ? 256 : 128);
        dispatcher.h = use_bm128 ? ((M + 127) / 128) : ((M + 63) / 64);
        dispatcher.c = 1;
        cmd.record_pipeline(use_bm128 ? bm128 : pipe, bindings, constants, dispatcher);
        if (const auto* hook = QuantGemmRowPatchHook::current(); hook && hook->active())
            hook->apply_vk(hook->ctx, name, bottom_blob, top_blob, M, hook->row_start, hook->row_count, 0, N_, cmd, opt);
        return 0;
    }

    if (qtype_ == kQTypeQ4_SQ || qtype_ == kQTypeQ8_SQ)
    {
        const bool is_w4 = (qtype_ == kQTypeQ4_SQ);
        std::vector<ncnn::VkMat> bindings(is_w4 ? 6 : 5);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;
        bindings[2] = qdata_vk_;
        bindings[3] = scales_vk_;
        if (is_w4)
        {
            bindings[4] = sub_scales_vk_;
            bindings[5] = smooth_inv_s_vk_;
        }
        else
        {
            bindings[4] = smooth_inv_s_vk_;
        }

        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = M;
        constants[1].i = N_;
        constants[2].i = K_;
        constants[3].i = K_ / group_size_;

        // Workgroup covers 64x128 with local_size 16x16
        ncnn::VkMat dispatcher;
        dispatcher.w = ((N_ + 127) / 128) * 16;
        dispatcher.h = ((M + 63) / 64) * 16;
        dispatcher.c = 1;
        cmd.record_pipeline(pipe, bindings, constants, dispatcher);
        if (const auto* hook = QuantGemmRowPatchHook::current(); hook && hook->active())
            hook->apply_vk(hook->ctx, name, bottom_blob, top_blob, M, hook->row_start, hook->row_count, 0, N_, cmd, opt);
        return 0;
    }

    std::vector<ncnn::VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;
    bindings[2] = qdata_vk_;
    bindings[3] = scales_vk_;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = M;
    constants[1].i = N_;
    constants[2].i = K_;
    constants[3].i = K_ / group_size_;

    ncnn::VkMat dispatcher;
    if (use_coopmat_)
    {
        if (qtype_ == kQTypeQ8_0 || qtype_ == kQTypeQ4_1)
        {
            // local_size = (128, 1, 1), each workgroup covers 64x128 -> gx = ceil(N/128), gy = ceil(M/64)
            dispatcher.w = ((N_ + 127) / 128) * 128;
            dispatcher.h = (M + 63) / 64;
            dispatcher.c = 1;
        }
        else
        {
            // local_size = (128, 1, 1), each workgroup covers 64x64 -> gx = ceil(N/64), gy = ceil(M/64)
            dispatcher.w = ((N_ + 63) / 64) * 128;
            dispatcher.h = (M + 63) / 64;
            dispatcher.c = 1;
        }
    }
    else if (qtype_ == kQTypeQ8_0)
    {
        // Workgroup covers 64x128 with local_size 16x16
        dispatcher.w = ((N_ + 127) / 128) * 16;
        dispatcher.h = ((M + 63) / 64) * 16;
        dispatcher.c = 1;
    }
    else
    {
        // Workgroup covers 64x64 with local_size 16x16 -> dispatcher size is ceil(N/4) x ceil(M/4)
        dispatcher.w = (N_ + 3) / 4;
        dispatcher.h = (M + 3) / 4;
        dispatcher.c = 1;
    }

    cmd.record_pipeline(pipe, bindings, constants, dispatcher);
    if (const auto* hook = QuantGemmRowPatchHook::current(); hook && hook->active())
        hook->apply_vk(hook->ctx, name, bottom_blob, top_blob, M, hook->row_start, hook->row_count, 0, N_, cmd, opt);
    return 0;
}

int QuantGemm::quantize_activation(const ncnn::VkMat& bottom_blob, ncnn::VkMat& act_i8, ncnn::VkMat& act_scale,
    ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    if (!use_w8a8_int8_ && !use_w4a8_int8_)
        return -1;
    const int elempack = bottom_blob.elempack;
    const int M = bottom_blob.h * elempack;
    const ncnn::Pipeline* qpipe = (elempack == 4) ? pipeline_quant_act_pack4_ : pipeline_quant_act_;
    if (!qpipe)
        return -1;

    if (act_i8.empty() || act_i8.w != M * (K_ / 4))
    {
        act_i8.create(M * (K_ / 4), 4u, 1, opt.workspace_vkallocator);
        if (act_i8.empty())
            return -100;
    }
    if (act_scale.empty() || act_scale.w != M)
    {
        act_scale.create(M, 4u, 1, opt.workspace_vkallocator);
        if (act_scale.empty())
            return -100;
    }

    std::vector<ncnn::VkMat> q_bindings(has_smooth_ ? 4 : 3);
    q_bindings[0] = bottom_blob;
    q_bindings[1] = act_i8;
    q_bindings[2] = act_scale;
    if (has_smooth_)
        q_bindings[3] = smooth_inv_s_vk_;

    std::vector<ncnn::vk_constant_type> q_constants(2);
    q_constants[0].i = M;
    q_constants[1].i = K_;

    ncnn::VkMat q_dispatcher;
    q_dispatcher.w = ((elempack == 4) ? (M / 4) : M) * 128;
    q_dispatcher.h = 1;
    q_dispatcher.c = 1;
    cmd.record_pipeline(qpipe, q_bindings, q_constants, q_dispatcher);
    return 0;
}

int QuantGemm::retain_weights(RetainedWeights& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    auto ws = opt;
    ws.blob_vkallocator = opt.workspace_vkallocator;
    auto clone_if_paged = [&](const ncnn::VkMat& src, ncnn::VkMat& dst)
    {
        if (src.empty())
        {
            dst.release();
            return;
        }
        if (src.data && src.data->storage_type != 0)
        {
            cmd.record_clone(src, dst, ws);
            if (dst.empty())
                dst = src;
        }
        else
        {
            dst = src;
        }
    };
    clone_if_paged(qdata_vk_, out.qdata);
    clone_if_paged(scales_vk_, out.scales);
    clone_if_paged(sub_scales_vk_, out.sub_scales);
    clone_if_paged(smooth_inv_s_vk_, out.smooth_inv_s);
    return 0;
}

int QuantGemm::forward_slice_quantized(const ncnn::VkMat& act_i8, const ncnn::VkMat& act_scale, ncnn::VkMat& top_blob,
    int M, int elempack, int n_offset, int n_count, ncnn::VkCompute& cmd, const ncnn::Option& opt,
    const RetainedWeights* rw) const
{
    if ((!use_w8a8_int8_ && !use_w4a8_int8_) || n_offset < 0 || n_count <= 0 || n_offset + n_count > N_)
        return -1;
    const ncnn::Pipeline* pipe = (elempack == 4) ? pipeline_pack4_ : pipeline_;
    if (!pipe)
        return -1;

    const int h_packed = M / elempack;
    const size_t elemsize = (opt.use_fp16_storage || opt.use_bf16_storage) ? (size_t)2 * elempack : (size_t)4 * elempack;
    if (top_blob.empty() || top_blob.w != n_count || top_blob.h != h_packed || top_blob.elempack != elempack)
    {
        top_blob.create(n_count, h_packed, elemsize, elempack, opt.workspace_vkallocator);
        if (top_blob.empty())
            return -100;
    }

    std::vector<ncnn::VkMat> bindings(use_w4a8_int8_ ? 6 : 5);
    bindings[0] = act_i8;
    bindings[1] = act_scale;
    bindings[2] = top_blob;
    bindings[3] = (rw && !rw->qdata.empty()) ? rw->qdata : qdata_vk_;
    bindings[4] = (rw && !rw->scales.empty()) ? rw->scales : scales_vk_;
    if (use_w4a8_int8_)
        bindings[5] = (rw && !rw->sub_scales.empty()) ? rw->sub_scales : sub_scales_vk_;

    std::vector<ncnn::vk_constant_type> constants(6);
    constants[0].i = M;
    constants[1].i = n_count;
    constants[2].i = K_;
    constants[3].i = n_offset;
    constants[4].i = 0;
    constants[5].i = 0;

    const ncnn::Pipeline* bm128 = (elempack == 4) ? pipeline_bm128_pack4_ : pipeline_bm128_;
    const bool use_bm128 = use_w4a8_int8_ && bm128 && (M >= 128);
    ncnn::VkMat dispatcher;
    dispatcher.w = ((n_count + 127) / 128) * (use_bm128 ? 256 : 128);
    dispatcher.h = use_bm128 ? ((M + 127) / 128) : ((M + 63) / 64);
    dispatcher.c = 1;
    cmd.record_pipeline(use_bm128 ? bm128 : pipe, bindings, constants, dispatcher);
    return 0;
}

int QuantGemm::forward_row_slice_quantized(const ncnn::VkMat& act_i8, const ncnn::VkMat& act_scale, ncnn::VkMat& top_blob,
    int count, int elempack, int a_m_offset, int out_m_offset, ncnn::VkCompute& cmd, const ncnn::Option& opt,
    const RetainedWeights* rw) const
{
    if ((!use_w8a8_int8_ && !use_w4a8_int8_) || count <= 0 || a_m_offset < 0 || out_m_offset < 0)
        return -1;
    if (elempack == 4 && ((count & 3) != 0 || (out_m_offset & 3) != 0))
        return -1;
    const ncnn::Pipeline* pipe = (elempack == 4) ? pipeline_pack4_ : pipeline_;
    if (!pipe)
        return -1;

    if (out_m_offset == 0)
    {
        const int h_packed = count / elempack;
        const size_t elemsize = (opt.use_fp16_storage || opt.use_bf16_storage) ? (size_t)2 * elempack : (size_t)4 * elempack;
        if (top_blob.empty() || top_blob.w != N_ || top_blob.h < h_packed || top_blob.elempack != elempack)
        {
            top_blob.create(N_, h_packed, elemsize, elempack, opt.workspace_vkallocator);
            if (top_blob.empty())
                return -100;
        }
    }
    else if (top_blob.empty() || top_blob.w != N_ || top_blob.elempack != elempack
             || (out_m_offset + count) > top_blob.h * elempack)
    {
        return -1;
    }

    std::vector<ncnn::VkMat> bindings(use_w4a8_int8_ ? 6 : 5);
    bindings[0] = act_i8;
    bindings[1] = act_scale;
    bindings[2] = top_blob;
    bindings[3] = (rw && !rw->qdata.empty()) ? rw->qdata : qdata_vk_;
    bindings[4] = (rw && !rw->scales.empty()) ? rw->scales : scales_vk_;
    if (use_w4a8_int8_)
        bindings[5] = (rw && !rw->sub_scales.empty()) ? rw->sub_scales : sub_scales_vk_;

    std::vector<ncnn::vk_constant_type> constants(6);
    constants[0].i = count;
    constants[1].i = N_;
    constants[2].i = K_;
    constants[3].i = 0;
    constants[4].i = a_m_offset;
    constants[5].i = out_m_offset;

    const ncnn::Pipeline* bm128 = (elempack == 4) ? pipeline_bm128_pack4_ : pipeline_bm128_;
    const bool use_bm128 = use_w4a8_int8_ && bm128 && (count >= 128);
    ncnn::VkMat dispatcher;
    dispatcher.w = ((N_ + 127) / 128) * (use_bm128 ? 256 : 128);
    dispatcher.h = use_bm128 ? ((count + 127) / 128) : ((count + 63) / 64);
    dispatcher.c = 1;
    cmd.record_pipeline(use_bm128 ? bm128 : pipe, bindings, constants, dispatcher);
    return 0;
}

#endif // NCNN_VULKAN

static ncnn::Layer* quant_gemm_layer_creator(void*)
{
    return new QuantGemm;
}

void register_quant_gemm_layer(ncnn::Net& net)
{
    net.register_custom_layer("QuantGemm", quant_gemm_layer_creator);
}

} // namespace qwenimage
