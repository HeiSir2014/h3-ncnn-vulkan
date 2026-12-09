// SPDX-License-Identifier: Apache-2.0
#include "dwd_decoder.h"
#include "h3_config.h"
#include "safetensors.h"

#include <datareader.h>
#include <gpu.h>
#include <net.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace h3
{
namespace
{
constexpr int kDwdDim = 2048;
constexpr int kDwdHeads = 32;
constexpr int kDwdHeadDim = 64;
constexpr int kDwdFfnHidden = 8192;
constexpr int kDwdLayers = 8;
constexpr int kDwdWindow = 16;
constexpr int kDwdBlock = 5;
constexpr int kDwdTimeShift = 2;
constexpr int kDwdNumGlobal = 5; // 4 register_tokens + 1 zero token
constexpr int kDwdPatch = 16;
constexpr int kDwdPatchT = 4;
constexpr int kDwdFirstT = 1; // PATCH_T - FRAMES_TO_TRIM (4 - 3 = 1)
constexpr uint32_t kF16Tag = 0x01306b47u;

constexpr float kColorMean[3] = { -0.03f, -0.088f, -0.188f };
constexpr float kColorStd[3] = { 0.458f, 0.448f, 0.45f };

// In-memory ncnn::DataReader backed by a flat byte buffer for programmatic ncnn::Net creation.
class MemoryDataReader : public ncnn::DataReader
{
public:
    explicit MemoryDataReader(const std::vector<uint8_t>& data)
        : data_(data)
    {
    }

    size_t read(void* buf, size_t size) const override
    {
        if (pos_ >= data_.size())
            return 0;
        const size_t avail = std::min(size, data_.size() - pos_);
        std::memcpy(buf, data_.data() + pos_, avail);
        pos_ += avail;
        return avail;
    }

private:
    const std::vector<uint8_t>& data_;
    mutable size_t pos_ = 0;
};

void append_f32_raw(std::vector<uint8_t>& bin, const std::vector<float>& vals)
{
    const size_t bytes = vals.size() * sizeof(float);
    const size_t old = bin.size();
    bin.resize(old + bytes);
    std::memcpy(bin.data() + old, vals.data(), bytes);
}

void append_f32_tagged(std::vector<uint8_t>& bin, const std::vector<float>& vals)
{
    const uint32_t zero_tag = 0u;
    const size_t bytes = vals.size() * sizeof(float);
    const size_t old = bin.size();
    bin.resize(old + 4 + bytes);
    std::memcpy(bin.data() + old, &zero_tag, 4);
    std::memcpy(bin.data() + old + 4, vals.data(), bytes);
}

void append_f16_tagged(std::vector<uint8_t>& bin, const std::vector<float>& vals)
{
    const size_t old = bin.size();
    const size_t payload = ((vals.size() * 2 + 3) & ~size_t(3));
    bin.resize(old + 4 + payload, 0);
    std::memcpy(bin.data() + old, &kF16Tag, 4);
    uint16_t* dst = reinterpret_cast<uint16_t*>(bin.data() + old + 4);
    for (size_t i = 0; i < vals.size(); i++)
        dst[i] = ncnn::float32_to_float16(vals[i]);
}

bool read_tensor_f32(std::string& error, const SafeTensors& st, const std::string& name,
    const std::vector<int>& shape, std::vector<float>& out)
{
    const auto* t = st.tensor(error, name, shape);
    if (!t)
        return false;
    out.resize(t->elements);
    if (!st.read(*t, 0, out.size(), out.data()))
    {
        error = "cannot read DWD tensor: " + name;
        return false;
    }
    return true;
}

bool init_vulkan_net(std::string& error, ncnn::Net& net, int gpu, const std::string& param,
    const std::vector<uint8_t>& bin)
{
    net.set_vulkan_device(gpu);
    net.opt.use_vulkan_compute = true;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = true;
    net.opt.use_bf16_storage = true;
    net.opt.use_cooperative_matrix = true;
    net.opt.use_winograd_convolution = false;
    net.opt.use_local_pool_allocator = false;
    if (net.load_param_mem(param.c_str()) != 0)
    {
        error = "failed to load DWD ncnn param";
        return false;
    }
    MemoryDataReader reader(bin);
    if (net.load_model(reader) != 0)
    {
        error = "failed to load DWD ncnn weights";
        return false;
    }
    return true;
}

// Build a single Linear (Gemm with bias) ncnn::Net: [cols, M] -> [rows, M]
bool build_linear_net(std::string& error, ncnn::Net& net, int gpu, int out_rows, int in_cols,
    const std::vector<float>& weight, const std::vector<float>& bias)
{
    const std::string param = "7767517\n2 2\nInput in0 0 1 in0\nGemm gemm0 1 1 in0 out0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8="
        + std::to_string(out_rows) + " 9=" + std::to_string(in_cols) + "\n";
    std::vector<uint8_t> bin;
    bin.reserve(weight.size() * 2 + bias.size() * 4 + 16);
    append_f16_tagged(bin, weight);
    append_f32_tagged(bin, bias);
    return init_vulkan_net(error, net, gpu, param, bin);
}

// Build QKV projection + QK-RMSNorm + partial 3D RoPE net for one SolH3DWDHead block.
// Inputs: in0 [2048, L], cos [48, L, 1], sin [48, L, 1]
// Outputs: q [64, L, 32], k [64, L, 32], v [64, L, 32]
bool build_qkv_net(std::string& error, ncnn::Net& net, int gpu, const SafeTensors& st, int block_idx)
{
    const std::string pfx = "dwd_pixel_refiner.blocks." + std::to_string(block_idx) + ".";
    std::vector<float> norm1, qkv_w, qkv_b;
    if (!read_tensor_f32(error, st, pfx + "norm1.weight", { kDwdDim }, norm1)
        || !read_tensor_f32(error, st, pfx + "attn.to_qkv.weight", { kDwdDim * 3, kDwdDim }, qkv_w)
        || !read_tensor_f32(error, st, pfx + "attn.to_qkv.bias", { kDwdDim * 3 }, qkv_b))
        return false;

    // De-interleave per-head [heads=32, 3, dh=64] into separate Q, K, V [2048, 2048] + bias [2048]
    std::vector<float> qw(size_t(kDwdDim) * kDwdDim), kw(size_t(kDwdDim) * kDwdDim), vw(size_t(kDwdDim) * kDwdDim);
    std::vector<float> qb(kDwdDim), kb(kDwdDim), vb(kDwdDim);
    for (int h = 0; h < kDwdHeads; h++)
    {
        for (int d = 0; d < kDwdHeadDim; d++)
        {
            const int dst_row = h * kDwdHeadDim + d;
            const int rq = h * 3 * kDwdHeadDim + d;
            const int rk = h * 3 * kDwdHeadDim + kDwdHeadDim + d;
            const int rv = h * 3 * kDwdHeadDim + 2 * kDwdHeadDim + d;
            qb[dst_row] = qkv_b[rq];
            kb[dst_row] = qkv_b[rk];
            vb[dst_row] = qkv_b[rv];
            std::memcpy(&qw[size_t(dst_row) * kDwdDim], &qkv_w[size_t(rq) * kDwdDim], size_t(kDwdDim) * sizeof(float));
            std::memcpy(&kw[size_t(dst_row) * kDwdDim], &qkv_w[size_t(rk) * kDwdDim], size_t(kDwdDim) * sizeof(float));
            std::memcpy(&vw[size_t(dst_row) * kDwdDim], &qkv_w[size_t(rv) * kDwdDim], size_t(kDwdDim) * sizeof(float));
        }
    }

    const std::string param_fixed =
        "7767517\n24 30\n"
        "Input in0 0 1 in0\n"
        "Input cos 0 1 cos\n"
        "Input sin 0 1 sin\n"
        "Split sp_cos 1 2 cos cos_q cos_k\n"
        "Split sp_sin 1 2 sin sin_q sin_k\n"
        "RMSNorm norm1 1 1 in0 n1 0=2048 1=1e-5 2=1\n"
        "Split sp_n1 1 3 n1 n1_q n1_k n1_v\n"
        "Gemm q_proj 1 1 n1_q q0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=2048 9=2048\n"
        "Reshape q_res 1 1 q0 q1 6=\"64,32,0h\"\n"
        "RMSNorm q_norm 1 1 q1 q2 0=64 1=1e-5 2=0\n"
        "Permute q_perm 1 1 q2 q3 0=2\n"
        "Slice q_sl 1 2 q3 q_rot q_pass -23300=2,48,-233 1=2\n"
        "RotaryEmbed q_rope 3 1 q_rot cos_q sin_q q_roted 0=0\n"
        "Concat q_cat 2 1 q_roted q_pass q_out 0=2\n"
        "Gemm k_proj 1 1 n1_k k0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=2048 9=2048\n"
        "Reshape k_res 1 1 k0 k1 6=\"64,32,0h\"\n"
        "RMSNorm k_norm 1 1 k1 k2 0=64 1=1e-5 2=0\n"
        "Permute k_perm 1 1 k2 k3 0=2\n"
        "Slice k_sl 1 2 k3 k_rot k_pass -23300=2,48,-233 1=2\n"
        "RotaryEmbed k_rope 3 1 k_rot cos_k sin_k k_roted 0=0\n"
        "Concat k_cat 2 1 k_roted k_pass k_out 0=2\n"
        "Gemm v_proj 1 1 n1_v v0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=2048 9=2048\n"
        "Reshape v_res 1 1 v0 v1 6=\"64,32,0h\"\n"
        "Permute v_perm 1 1 v1 v_out 0=2\n";
    std::vector<uint8_t> bin;
    append_f32_raw(bin, norm1);
    append_f16_tagged(bin, qw);
    append_f32_tagged(bin, qb);
    append_f16_tagged(bin, kw);
    append_f32_tagged(bin, kb);
    append_f16_tagged(bin, vw);
    append_f32_tagged(bin, vb);
    return init_vulkan_net(error, net, gpu, param_fixed, bin);
}

// Build post-attention (to_out + scale1 residual + norm2 + SwiGLU FFN + scale2 residual) net for one block.
// Inputs: attn_in [2048, L], x_in [2048, L] -> Output: x_out [2048, L]
bool build_post_net(std::string& error, ncnn::Net& net, int gpu, const SafeTensors& st, int block_idx)
{
    const std::string pfx = "dwd_pixel_refiner.blocks." + std::to_string(block_idx) + ".";
    std::vector<float> out_w, out_b, scale1, norm2, w1_w, w1_b, w2_w, w2_b, scale2;
    if (!read_tensor_f32(error, st, pfx + "attn.to_out.weight", { kDwdDim, kDwdDim }, out_w)
        || !read_tensor_f32(error, st, pfx + "attn.to_out.bias", { kDwdDim }, out_b)
        || !read_tensor_f32(error, st, pfx + "scale1", { kDwdDim }, scale1)
        || !read_tensor_f32(error, st, pfx + "norm2.weight", { kDwdDim }, norm2)
        || !read_tensor_f32(error, st, pfx + "ff.w1.weight", { kDwdFfnHidden * 2, kDwdDim }, w1_w)
        || !read_tensor_f32(error, st, pfx + "ff.w1.bias", { kDwdFfnHidden * 2 }, w1_b)
        || !read_tensor_f32(error, st, pfx + "ff.w2.weight", { kDwdDim, kDwdFfnHidden }, w2_w)
        || !read_tensor_f32(error, st, pfx + "ff.w2.bias", { kDwdDim }, w2_b)
        || !read_tensor_f32(error, st, pfx + "scale2", { kDwdDim }, scale2))
        return false;

    // SwiGLU in LakonLab/ComfyUI: gate = first half [0..8192), value = second half [8192..16384)
    const std::string param_fixed =
        "7767517\n18 20\n"
        "Input attn_in 0 1 attn_in\n"
        "Input x_in 0 1 x_in\n"
        "MemoryData s1_raw 0 1 s1_0 0=2048\n"
        "Reshape s1_res 1 1 s1_0 s1 0=2048 1=1\n"
        "MemoryData s2_raw 0 1 s2_0 0=2048\n"
        "Reshape s2_res 1 1 s2_0 s2 0=2048 1=1\n"
        "Gemm to_out 1 1 attn_in o0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=2048 9=2048\n"
        "BinaryOp mul1 2 1 o0 s1 o1 0=2\n"
        "BinaryOp add1 2 1 x_in o1 x1 0=0\n"
        "Split sp_x1 1 2 x1 x1_res x1_ff\n"
        "RMSNorm norm2 1 1 x1_ff n2 0=2048 1=1e-5 2=1\n"
        "Gemm ff_w1 1 1 n2 f0 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=16384 9=2048\n"
        "Slice ff_sl 1 2 f0 f_gate f_val -23300=2,-233,-233 1=1\n"
        "Swish ff_silu 1 1 f_gate f_gact\n"
        "BinaryOp ff_mul 2 1 f_gact f_val f_mid 0=2\n"
        "Gemm ff_w2 1 1 f_mid f1 10=4 2=0 3=1 4=0 5=1 6=1 7=0 8=2048 9=8192\n"
        "BinaryOp mul2 2 1 f1 s2 f2 0=2\n"
        "BinaryOp add2 2 1 x1_res f2 x_out 0=0\n";
    std::vector<uint8_t> bin;
    append_f32_raw(bin, scale1);
    append_f32_raw(bin, scale2);
    append_f16_tagged(bin, out_w);
    append_f32_tagged(bin, out_b);
    append_f32_raw(bin, norm2);
    append_f16_tagged(bin, w1_w);
    append_f32_tagged(bin, w1_b);
    append_f16_tagged(bin, w2_w);
    append_f32_tagged(bin, w2_b);
    return init_vulkan_net(error, net, gpu, param_fixed, bin);
}

// Build single SDPA + Permute + Reshape net: q [64, Lq, 32], k [64, Lk, 32], v [64, Lk, 32] -> out [2048, Lq]
bool build_sdpa_net(std::string& error, ncnn::Net& net, int gpu)
{
    const std::string param =
        "7767517\n6 6\n"
        "Input q 0 1 q\n"
        "Input k 0 1 k\n"
        "Input v 0 1 v\n"
        "SDPA sdpa 3 1 q k v a0 5=0\n"
        "Permute perm 1 1 a0 a1 0=2\n"
        "Reshape res 1 1 a1 out0 6=\"2048,0c\"\n";
    std::vector<uint8_t> empty;
    return init_vulkan_net(error, net, gpu, param, empty);
}

// Build 3D RoPE cos/sin tables [48, L, 1] from (t, y, x) coordinates in [-1, 1]
void build_dwd_rope(const std::vector<std::array<float, 3>>& ids, int r0, int r1, ncnn::Mat& cos_mat, ncnn::Mat& sin_mat)
{
    const int n = r1 - r0;
    cos_mat.create(48, n, 1);
    sin_mat.create(48, n, 1);
    float freq[8];
    for (int f = 0; f < 8; f++)
        freq[f] = 1.f / std::pow(100.f, float(f) / 8.f);
    for (int i = 0; i < n; i++)
    {
        float* c_row = cos_mat.channel(0).row(i);
        float* s_row = sin_mat.channel(0).row(i);
        const auto& pos = ids[r0 + i];
        for (int axis = 0; axis < 3; axis++)
            for (int f = 0; f < 8; f++)
            {
                const int j = axis * 8 + f;
                const float angle = 6.28318530717958647692f * pos[axis] * freq[f];
                c_row[j] = c_row[j + 24] = std::cos(angle);
                s_row[j] = s_row[j + 24] = std::sin(angle);
            }
    }
}

struct WindowSpan
{
    int lo, hi;
};

std::vector<WindowSpan> make_spans(int n, int shift, int size)
{
    std::vector<WindowSpan> out;
    const int count = (n + shift + size - 1) / size;
    for (int i = 0; i < count; i++)
    {
        const int lo = std::max(i * size - shift, 0);
        const int hi = std::min((i + 1) * size - shift, n);
        if (hi > lo)
            out.push_back({ lo, hi });
    }
    return out;
}

// Gather head-major rows [64, L_all, 32] by index list -> [64, idx.size(), 32]
ncnn::Mat gather_heads(const ncnn::Mat& src, const std::vector<int>& indices)
{
    const int n = int(indices.size());
    ncnn::Mat dst(kDwdHeadDim, n, kDwdHeads);
    for (int h = 0; h < kDwdHeads; h++)
    {
        const ncnn::Mat sc = src.channel(h);
        ncnn::Mat dc = dst.channel(h);
        for (int i = 0; i < n; i++)
            std::memcpy(dc.row(i), sc.row(indices[i]), size_t(kDwdHeadDim) * sizeof(float));
    }
    return dst;
}
} // namespace

bool decode_dwd_video(std::string& error, H3ModelSet& models, const Lora& lora, const ncnn::Mat& final_hidden,
    float final_time, int latent_w, int latent_h, int latent_t, const WriteFrame& write_frame)
{
    const auto t0 = std::chrono::steady_clock::now();
    const SafeTensors* st = lora.dwd_file();
    if (!st)
    {
        error = "missing DWD safetensors file";
        return false;
    }
    // Release DiT core first so we have ~15 GiB free VRAM for the tiny 8-layer DWD head!
    models.release();
    if (!models.device())
    {
        error = "DWD decoder requires a Vulkan GPU device";
        return false;
    }
    const int gpu = models.device()->info.device_index();
    auto workspace = make_reusable_workspace(models.device());

    if ((latent_h % 2) != 0 || (latent_w % 2) != 0)
    {
        error = "DWD decoder requires even latent spatial dimensions";
        return false;
    }
    const int h_tok = latent_h / 2;
    const int w_tok = latent_w / 2;
    const int hw_tok = h_tok * w_tok;
    if (final_hidden.dims != 2 || final_hidden.w != kDiTWidth || final_hidden.h != latent_t * hw_tok)
    {
        error = "unexpected final_hidden shape for DWD decoder";
        return false;
    }

    // 1. dwd_norm_out: affine-free LayerNorm(final_hidden) * (1 + scale) + shift
    std::vector<float> norm_scale, norm_shift;
    if (!lora.dwd_norm_params(error, final_time, norm_scale, norm_shift))
        return false;
    ncnn::Mat normed(kDiTWidth, final_hidden.h);
    if (normed.empty())
    {
        error = "cannot allocate DWD normed buffer";
        return false;
    }
    for (int r = 0; r < final_hidden.h; r++)
    {
        const float* src = final_hidden.row(r);
        float* dst = normed.row(r);
        double mean = 0.0;
        for (int c = 0; c < kDiTWidth; c++)
            mean += src[c];
        mean /= kDiTWidth;
        double var = 0.0;
        for (int c = 0; c < kDiTWidth; c++)
        {
            const double d = src[c] - mean;
            var += d * d;
        }
        const float inv_std = 1.f / std::sqrt(float(var / kDiTWidth) + 1e-5f);
        for (int c = 0; c < kDiTWidth; c++)
            dst[c] = (src[c] - float(mean)) * inv_std * (1.f + norm_scale[c]) + norm_shift[c];
    }

    // 2. feature_expand: [5376, T*h_tok*w_tok] -> [8192, T*h_tok*w_tok] -> block-major x [2048, total_rows]
    std::vector<float> exp_w, exp_b, reg_tok;
    if (!read_tensor_f32(error, *st, "dwd_pixel_refiner.feature_expand.weight", { kDwdDim * 4, kDiTWidth }, exp_w)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.feature_expand.bias", { kDwdDim * 4 }, exp_b)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.register_tokens", { 1, 4, kDwdDim }, reg_tok))
        return false;

    const int T = latent_t, H = latent_h, W = latent_w, HW = H * W;
    const int nb = (T + kDwdBlock - 1) / kDwdBlock;
    std::vector<int> starts(nb + 1, 0);
    for (int b = 0; b <= nb; b++)
        starts[b] = std::min(b * kDwdBlock, T) * HW + b * kDwdNumGlobal;
    const int total_rows = starts[nb];
    const int slot_rows = kDwdBlock * HW + kDwdNumGlobal;

    ncnn::Mat x(kDwdDim, total_rows);
    if (x.empty())
    {
        error = "cannot allocate DWD feature buffer";
        return false;
    }
    x.fill(0.f);
    {
        ncnn::Net expand_net;
        if (!build_linear_net(error, expand_net, gpu, kDwdDim * 4, kDiTWidth, exp_w, exp_b))
            return false;
        for (int b = 0; b < nb; b++)
        {
            const int t_lo = b * kDwdBlock;
            const int t_hi = std::min((b + 1) * kDwdBlock, T);
            const int n_frames = t_hi - t_lo;
            ncnn::Mat sub = normed.row_range(t_lo * hw_tok, n_frames * hw_tok);
            std::vector<ncnn::Mat> outs;
            if (!run_model(error, expand_net, { { "in0", sub } }, { "out0" }, outs, false, workspace.get()))
                return false;
            const ncnn::Mat& exp_out = outs[0]; // [8192, n_frames * h_tok * w_tok]
            const int r0 = starts[b];
            for (int f = 0; f < n_frames; f++)
                for (int hy = 0; hy < h_tok; hy++)
                    for (int wx = 0; wx < w_tok; wx++)
                    {
                        const float* src = exp_out.row((f * h_tok + hy) * w_tok + wx);
                        for (int ey = 0; ey < 2; ey++)
                            for (int ex = 0; ex < 2; ex++)
                            {
                                const int dst_r = r0 + f * HW + (hy * 2 + ey) * W + (wx * 2 + ex);
                                std::memcpy(x.row(dst_r), src + (ey * 2 + ex) * kDwdDim, size_t(kDwdDim) * sizeof(float));
                            }
                    }
            // Initialize 4 register tokens + 1 zero token at end of block
            const int g0 = starts[b + 1] - kDwdNumGlobal;
            for (int g = 0; g < 4; g++)
                std::memcpy(x.row(g0 + g), &reg_tok[size_t(g) * kDwdDim], size_t(kDwdDim) * sizeof(float));
        }
    }
    normed.release();

    // 3. Precompute shifted-window geometry for shift parity 0 and 1 (exact NonCausalViT3DDecoder)
    struct ShiftGeo
    {
        std::vector<std::array<float, 3>> ids;
        // windows_at[b] = list of (qi, ki) index vectors in ring slot coordinates
        std::vector<std::vector<std::pair<std::vector<int>, std::vector<int>>>> windows_at;
        std::vector<std::vector<int>> blocks_at;
    };
    auto row_of = [&](int t, int y, int wx) {
        const int b = t / kDwdBlock;
        return starts[b] + (t - b * kDwdBlock) * HW + y * W + wx;
    };
    auto slot_of = [&](int t, int y, int wx) {
        const int b = t / kDwdBlock;
        return (b % 2) * slot_rows + (t - b * kDwdBlock) * HW + y * W + wx;
    };
    std::vector<std::vector<int>> gslot(nb, std::vector<int>(kDwdNumGlobal));
    for (int b = 0; b < nb; b++)
    {
        const int base = (b % 2) * slot_rows + (starts[b + 1] - starts[b]) - kDwdNumGlobal;
        for (int g = 0; g < kDwdNumGlobal; g++)
            gslot[b][g] = base + g;
    }

    std::array<ShiftGeo, 2> shifts;
    const int s_vals[2] = { 0, kDwdWindow / 2 };
    const int st_vals[2] = { 0, kDwdTimeShift };
    for (int p = 0; p < 2; p++)
    {
        auto& sh = shifts[p];
        sh.ids.assign(total_rows, { 0.f, 0.f, 0.f });
        for (int t = 0; t < T; t++)
        {
            const float pt = 2.f * (((t + st_vals[p]) % kDwdBlock) + 0.5f) / kDwdBlock - 1.f;
            for (int y = 0; y < H; y++)
            {
                const float py = 2.f * (((y + s_vals[p]) % kDwdWindow) + 0.5f) / kDwdWindow - 1.f;
                for (int wx = 0; wx < W; wx++)
                {
                    const float px = 2.f * (((wx + s_vals[p]) % kDwdWindow) + 0.5f) / kDwdWindow - 1.f;
                    sh.ids[row_of(t, y, wx)] = { pt, py, px };
                }
            }
        }
        sh.windows_at.resize(nb);
        std::vector<int> done_at(nb, 0);
        for (const auto& ts : make_spans(T, st_vals[p], kDwdBlock))
        {
            const int b0 = ts.lo / kDwdBlock;
            const int b1 = (ts.hi - 1) / kDwdBlock;
            std::vector<int> gk;
            for (int b = b0; b <= b1; b++)
                gk.insert(gk.end(), gslot[b].begin(), gslot[b].end());
            for (const auto& ys : make_spans(H, s_vals[p], kDwdWindow))
                for (const auto& xs : make_spans(W, s_vals[p], kDwdWindow))
                {
                    std::vector<int> qi;
                    qi.reserve(size_t(ts.hi - ts.lo) * (ys.hi - ys.lo) * (xs.hi - xs.lo));
                    for (int t = ts.lo; t < ts.hi; t++)
                        for (int y = ys.lo; y < ys.hi; y++)
                            for (int wx = xs.lo; wx < xs.hi; wx++)
                                qi.push_back(slot_of(t, y, wx));
                    std::vector<int> ki = qi;
                    ki.insert(ki.end(), gk.begin(), gk.end());
                    sh.windows_at[b1].push_back({ std::move(qi), std::move(ki) });
                }
            for (int b = b0; b <= b1; b++)
                done_at[b] = std::max(done_at[b], b1);
        }
        sh.blocks_at.resize(nb);
        for (int c = 0; c < nb; c++)
            sh.blocks_at[done_at[c]].push_back(c);
    }

    // 4. Run 8 shifted-window ViT blocks on Vulkan GPU (ring buffer of 2 blocks)
    ncnn::Net sdpa_net;
    if (!build_sdpa_net(error, sdpa_net, gpu))
        return false;

    ncnn::Mat q_ring(kDwdHeadDim, 2 * slot_rows, kDwdHeads);
    ncnn::Mat k_ring(kDwdHeadDim, 2 * slot_rows, kDwdHeads);
    ncnn::Mat v_ring(kDwdHeadDim, 2 * slot_rows, kDwdHeads);
    ncnn::Mat attn_ring(kDwdDim, 2 * slot_rows);
    if (q_ring.empty() || k_ring.empty() || v_ring.empty() || attn_ring.empty())
    {
        error = "cannot allocate DWD attention ring buffers";
        return false;
    }

    for (int li = 0; li < kDwdLayers; li++)
    {
        ncnn::Net qkv_net, post_net;
        if (!build_qkv_net(error, qkv_net, gpu, *st, li) || !build_post_net(error, post_net, gpu, *st, li))
            return false;
        const auto& sh = shifts[li % 2];
        for (int b = 0; b < nb; b++)
        {
            const int r0 = starts[b], r1 = starts[b + 1], len = r1 - r0;
            const int s0 = (b % 2) * slot_rows;
            ncnn::Mat cos_m, sin_m;
            build_dwd_rope(sh.ids, r0, r1, cos_m, sin_m);
            ncnn::Mat x_blk = x.row_range(r0, len);
            std::vector<ncnn::Mat> qkv_outs;
            if (!run_model(error, qkv_net, { { "in0", x_blk }, { "cos", cos_m }, { "sin", sin_m } },
                    { "q_out", "k_out", "v_out" }, qkv_outs, false, workspace.get()))
                return false;
            // Store Q/K/V into ring slot s0..s0+len
            for (int h = 0; h < kDwdHeads; h++)
            {
                std::memcpy(q_ring.channel(h).row(s0), qkv_outs[0].channel(h).data, size_t(len) * kDwdHeadDim * sizeof(float));
                std::memcpy(k_ring.channel(h).row(s0), qkv_outs[1].channel(h).data, size_t(len) * kDwdHeadDim * sizeof(float));
                std::memcpy(v_ring.channel(h).row(s0), qkv_outs[2].channel(h).data, size_t(len) * kDwdHeadDim * sizeof(float));
            }
            // Local shifted windows ready at block b
            for (const auto& [qi, ki] : sh.windows_at[b])
            {
                ncnn::Mat qw = gather_heads(q_ring, qi);
                ncnn::Mat kw = gather_heads(k_ring, ki);
                ncnn::Mat vw = gather_heads(v_ring, ki);
                std::vector<ncnn::Mat> a_out;
                if (!run_model(error, sdpa_net, { { "q", qw }, { "k", kw }, { "v", vw } }, { "out0" }, a_out, false,
                        workspace.get()))
                    return false;
                for (size_t i = 0; i < qi.size(); i++)
                    std::memcpy(attn_ring.row(qi[i]), a_out[0].row(int(i)), size_t(kDwdDim) * sizeof(float));
            }
            // Global rows of block b attend to the whole block b
            {
                ncnn::Mat qg = gather_heads(q_ring, gslot[b]);
                ncnn::Mat kb(kDwdHeadDim, len, kDwdHeads), vb(kDwdHeadDim, len, kDwdHeads);
                for (int h = 0; h < kDwdHeads; h++)
                {
                    std::memcpy(kb.channel(h).data, k_ring.channel(h).row(s0), size_t(len) * kDwdHeadDim * sizeof(float));
                    std::memcpy(vb.channel(h).data, v_ring.channel(h).row(s0), size_t(len) * kDwdHeadDim * sizeof(float));
                }
                std::vector<ncnn::Mat> g_out;
                if (!run_model(error, sdpa_net, { { "q", qg }, { "k", kb }, { "v", vb } }, { "out0" }, g_out, false,
                        workspace.get()))
                    return false;
                for (int g = 0; g < kDwdNumGlobal; g++)
                    std::memcpy(attn_ring.row(gslot[b][g]), g_out[0].row(g), size_t(kDwdDim) * sizeof(float));
            }
            // Run post-attention (to_out + FFN) for blocks finished at b
            for (int c : sh.blocks_at[b])
            {
                const int c0 = starts[c], c1 = starts[c + 1], clen = c1 - c0;
                const int cs = (c % 2) * slot_rows;
                ncnn::Mat a_blk = attn_ring.row_range(cs, clen);
                ncnn::Mat xc_blk = x.row_range(c0, clen);
                std::vector<ncnn::Mat> p_out;
                if (!run_model(error, post_net, { { "attn_in", a_blk }, { "x_in", xc_blk } }, { "x_out" }, p_out, false,
                        workspace.get()))
                    return false;
                std::memcpy(x.row(c0), p_out[0].data, size_t(clen) * kDwdDim * sizeof(float));
            }
        }
        std::fprintf(stderr, "DWD refiner %d/%d\n", li + 1, kDwdLayers);
    }
    q_ring.release();
    k_ring.release();
    v_ring.release();
    attn_ring.release();

    // 5. Final LayerNorm + first_frame_proj_out / proj_out -> RGB8 frames
    std::vector<float> no_w, no_b, fp_w, fp_b, po_w, po_b;
    if (!read_tensor_f32(error, *st, "dwd_pixel_refiner.norm_out.weight", { kDwdDim }, no_w)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.norm_out.bias", { kDwdDim }, no_b)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.first_frame_proj_out.weight", { 3 * kDwdFirstT * kDwdPatch * kDwdPatch, kDwdDim }, fp_w)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.first_frame_proj_out.bias", { 3 * kDwdFirstT * kDwdPatch * kDwdPatch }, fp_b)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.proj_out.weight", { 3 * kDwdPatchT * kDwdPatch * kDwdPatch, kDwdDim }, po_w)
        || !read_tensor_f32(error, *st, "dwd_pixel_refiner.proj_out.bias", { 3 * kDwdPatchT * kDwdPatch * kDwdPatch }, po_b))
        return false;

    ncnn::Net first_proj_net, main_proj_net;
    if (!build_linear_net(error, first_proj_net, gpu, 3 * kDwdFirstT * kDwdPatch * kDwdPatch, kDwdDim, fp_w, fp_b)
        || !build_linear_net(error, main_proj_net, gpu, 3 * kDwdPatchT * kDwdPatch * kDwdPatch, kDwdDim, po_w, po_b))
        return false;

    const int out_w = W * kDwdPatch, out_h = H * kDwdPatch;
    ncnn::Mat frame(out_w, out_h, (size_t)3, 3);
    if (frame.empty())
    {
        error = "cannot allocate DWD output frame";
        return false;
    }
    const auto emit_patches = [&](const ncnn::Mat& patches, int n_lat, int pt_count) -> bool
    {
        for (int f = 0; f < n_lat; f++)
            for (int pt = 0; pt < pt_count; pt++)
            {
                auto* dst = static_cast<unsigned char*>(frame.data);
                for (int hy = 0; hy < H; hy++)
                    for (int wx = 0; wx < W; wx++)
                    {
                        const float* p = patches.row(f * HW + hy * W + wx);
                        // Layout: [OUT_CH=3, pt_count, PATCH=16, PATCH=16]
                        for (int c = 0; c < 3; c++)
                        {
                            const float* ch = p + (c * pt_count + pt) * (kDwdPatch * kDwdPatch);
                            for (int py = 0; py < kDwdPatch; py++)
                            {
                                const int iy = hy * kDwdPatch + py;
                                for (int px = 0; px < kDwdPatch; px++)
                                {
                                    const int ix = wx * kDwdPatch + px;
                                    const float raw = ch[py * kDwdPatch + px] * kColorStd[c] + kColorMean[c];
                                    if (!std::isfinite(raw))
                                    {
                                        error = "non-finite DWD decoder output";
                                        return false;
                                    }
                                    const float val = std::clamp(raw, -1.f, 1.f);
                                    dst[(iy * out_w + ix) * 3 + c] = static_cast<unsigned char>(std::lround((val + 1.f) * 127.5f));
                                }
                            }
                        }
                    }
                if (!write_frame(error, frame))
                    return false;
            }
        return true;
    };

    for (int b = 0; b < nb; b++)
    {
        const int r0 = starts[b];
        const int n_tok = (starts[b + 1] - r0) - kDwdNumGlobal;
        const int n_lat = n_tok / HW;
        ncnn::Mat y(kDwdDim, n_tok);
        for (int i = 0; i < n_tok; i++)
        {
            const float* src = x.row(r0 + i);
            float* dst = y.row(i);
            double mean = 0.0;
            for (int c = 0; c < kDwdDim; c++)
                mean += src[c];
            mean /= kDwdDim;
            double var = 0.0;
            for (int c = 0; c < kDwdDim; c++)
            {
                const double d = src[c] - mean;
                var += d * d;
            }
            const float inv_std = 1.f / std::sqrt(float(var / kDwdDim) + 1e-5f);
            for (int c = 0; c < kDwdDim; c++)
                dst[c] = (src[c] - float(mean)) * inv_std * no_w[c] + no_b[c];
        }
        // First latent frame of block -> 1 RGB frame
        {
            ncnn::Mat y0 = y.row_range(0, HW);
            std::vector<ncnn::Mat> out0;
            if (!run_model(error, first_proj_net, { { "in0", y0 } }, { "out0" }, out0, false, workspace.get())
                || !emit_patches(out0[0], 1, kDwdFirstT))
                return false;
        }
        // Remaining latent frames of block -> 4 RGB frames each
        if (n_lat > 1)
        {
            ncnn::Mat y1 = y.row_range(HW, (n_lat - 1) * HW);
            std::vector<ncnn::Mat> out1;
            if (!run_model(error, main_proj_net, { { "in0", y1 } }, { "out0" }, out1, false, workspace.get())
                || !emit_patches(out1[0], n_lat - 1, kDwdPatchT))
                return false;
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "DWD pixel refiner decoded %d blocks in %.2f s (36-layer Video VAE skipped!)\n", nb, secs);
    return true;
}
}
