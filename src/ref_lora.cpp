// SPDX-License-Identifier: Apache-2.0
#include "ref_lora.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace h3
{
namespace
{
thread_local const ActiveRefRowLoRA* g_active_ref_lora = nullptr;

// Map diffusers CodecOPSD LoRA target key to ncnn transformer-core QuantGemm layer name.
// Block b (0..49) -> stage s{6+b}:
//   attn.to_q      -> s{6+b}_gemm_0
//   attn.to_k      -> s{6+b}_gemm_1
//   attn.to_v      -> s{6+b}_gemm_2
//   attn.to_out.0  -> s{6+b}_gemm_3
//   ff.net.0.proj  -> s{6+b}_gemm_4
//   ff.net.2       -> s{6+b}_gemm_5
bool map_diffusers_key(const std::string& key, std::string& out_ncnn_name, bool& is_a, bool& is_alpha)
{
    is_a = false;
    is_alpha = false;
    const char* prefix = "transformer_blocks.";
    size_t pos = key.find(prefix);
    if (pos == std::string::npos)
        return false;
    pos += std::strlen(prefix);
    size_t dot = key.find('.', pos);
    if (dot == std::string::npos)
        return false;
    char* endp = nullptr;
    const long block = std::strtol(key.substr(pos, dot - pos).c_str(), &endp, 10);
    if (!endp || *endp != '\0' || block < 0 || block >= 50)
        return false;

    const std::string rest = key.substr(dot + 1);
    int gemm_idx = -1;
    size_t suffix_pos = 0;
    if (rest.rfind("attn.to_q.", 0) == 0) { gemm_idx = 0; suffix_pos = 10; }
    else if (rest.rfind("attn.to_k.", 0) == 0) { gemm_idx = 1; suffix_pos = 10; }
    else if (rest.rfind("attn.to_v.", 0) == 0) { gemm_idx = 2; suffix_pos = 10; }
    else if (rest.rfind("attn.to_out.0.", 0) == 0) { gemm_idx = 3; suffix_pos = 14; }
    else if (rest.rfind("ff.net.0.proj.", 0) == 0) { gemm_idx = 4; suffix_pos = 14; }
    else if (rest.rfind("ff.net.2.", 0) == 0) { gemm_idx = 5; suffix_pos = 9; }
    else return false;

    const std::string suffix = rest.substr(suffix_pos);
    if (suffix == "lora_A.weight" || suffix == "lora_down.weight")
        is_a = true;
    else if (suffix == "lora_B.weight" || suffix == "lora_up.weight")
        is_a = false;
    else if (suffix == "alpha")
        is_alpha = true;
    else
        return false;

    out_ncnn_name = "s" + std::to_string(6 + block) + "_gemm_" + std::to_string(gemm_idx);
    return true;
}

#if NCNN_VULKAN
// tmp[m, r] = sum_k bottom[ref_start + m, k] * A[r, k]
static const char k_ref_lora_down_glsl[] = R"glsl(
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#ifdef PACK4
layout(binding = 0) readonly buffer bottom_blob { sfpvec4 bottom_data[]; };
#else
layout(binding = 0) readonly buffer bottom_blob { sfp bottom_data[]; };
#endif
layout(binding = 1) readonly buffer a_blob { float a_data[]; };
layout(binding = 2) writeonly buffer tmp_blob { float tmp_data[]; };

layout(push_constant) uniform parameter
{
    int ref_start;
    int ref_count;
    int K;
    int R;
} p;

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

void main()
{
    int r = int(gl_GlobalInvocationID.x);
    int m = int(gl_GlobalInvocationID.y);
    if (r >= p.R || m >= p.ref_count)
        return;

    int row = p.ref_start + m;
    float acc = 0.0;
    int a_base = r * p.K;
#ifdef PACK4
    int row_blk = row >> 2;
    int lane = row & 3;
    int b_base = row_blk * p.K;
    for (int k = 0; k < p.K; k++)
    {
        vec4 v = buffer_ld4(bottom_data, b_base + k);
        float x = (lane == 0) ? v.x : ((lane == 1) ? v.y : ((lane == 2) ? v.z : v.w));
        acc += x * a_data[a_base + k];
    }
#else
    int b_base = row * p.K;
    for (int k = 0; k < p.K; k++)
        acc += float(buffer_ld1(bottom_data, b_base + k)) * a_data[a_base + k];
#endif
    tmp_data[m * p.R + r] = acc;
}
)glsl";

// top[ref_start + m, n_local] += scale * sum_r tmp[m, r] * B[(n_offset + n_local), r]
// PACK4 mode dispatches 1 thread per (n, row_blk) to avoid read-modify-write races across lanes.
static const char k_ref_lora_up_glsl[] = R"glsl(
#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(binding = 0) readonly buffer tmp_blob { float tmp_data[]; };
layout(binding = 1) readonly buffer b_blob { float b_data[]; };
#ifdef PACK4
layout(binding = 2) buffer top_blob { sfpvec4 top_data[]; };
#else
layout(binding = 2) buffer top_blob { sfp top_data[]; };
#endif

layout(push_constant) uniform parameter
{
    int ref_start;
    int ref_count;
    int n_offset;
    int n_count;
    int R;
    float scale;
    int blk_start;
    int blk_count;
} p;

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

void main()
{
    int n = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (n >= p.n_count)
        return;

    int b_base = (p.n_offset + n) * p.R;
#ifdef PACK4
    if (y >= p.blk_count)
        return;
    int row_blk = p.blk_start + y;
    int idx = row_blk * p.n_count + n;
    vec4 v = buffer_ld4(top_data, idx);
    for (int lane = 0; lane < 4; lane++)
    {
        int row = (row_blk << 2) + lane;
        int m = row - p.ref_start;
        if (m >= 0 && m < p.ref_count)
        {
            int t_base = m * p.R;
            float acc = 0.0;
            for (int r = 0; r < p.R; r++)
                acc += tmp_data[t_base + r] * b_data[b_base + r];
            float delta = acc * p.scale;
            if (lane == 0) v.x += delta;
            else if (lane == 1) v.y += delta;
            else if (lane == 2) v.z += delta;
            else v.w += delta;
        }
    }
    buffer_st4(top_data, idx, v);
#else
    if (y >= p.ref_count)
        return;
    int t_base = y * p.R;
    float acc = 0.0;
    for (int r = 0; r < p.R; r++)
        acc += tmp_data[t_base + r] * b_data[b_base + r];
    int row = p.ref_start + y;
    int idx = row * p.n_count + n;
    float v = float(buffer_ld1(top_data, idx)) + acc * p.scale;
    buffer_st1(top_data, idx, v);
#endif
}
)glsl";
#endif
} // namespace

#if NCNN_VULKAN
static bool ref_lora_has_layer(void* ctx, const std::string& layer_name)
{
    return static_cast<const RefRowLoRA*>(ctx)->find(layer_name) != nullptr;
}

static int ref_lora_apply_vk(void* ctx, const std::string& layer_name, const ncnn::VkMat& bottom, ncnn::VkMat& top,
    int M_total, int row_start, int row_count, int n_offset, int n_count,
    ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    return static_cast<const RefRowLoRA*>(ctx)->apply_vk(
        layer_name, bottom, top, M_total, row_start, row_count, n_offset, n_count, cmd, opt);
}
#endif

ActiveRefRowLoRA::ActiveRefRowLoRA(const RefRowLoRA* l, int start, int count)
    : lora(l), ref_start(start), ref_count(count), prev_(g_active_ref_lora)
#if NCNN_VULKAN
    , gemm_hook_(l ? &ref_lora_has_layer : nullptr, l ? &ref_lora_apply_vk : nullptr,
          const_cast<RefRowLoRA*>(l), start, count)
#endif
{
    g_active_ref_lora = this;
}

ActiveRefRowLoRA::~ActiveRefRowLoRA()
{
    g_active_ref_lora = prev_;
}

const ActiveRefRowLoRA* ActiveRefRowLoRA::current()
{
    return g_active_ref_lora;
}

RefRowLoRA::~RefRowLoRA()
{
#if NCNN_VULKAN
    release_vk();
#endif
}

bool RefRowLoRA::load(std::string& error, const std::string& safetensors_path, float strength)
{
    layers_.clear();
    SafeTensors st(error, safetensors_path);
    if (!error.empty())
        return false;

    float global_alpha = 0.f;
    auto mit = st.metadata.find("lora_alpha");
    if (mit != st.metadata.end())
    {
        char* endp = nullptr;
        const float v = std::strtof(mit->second.c_str(), &endp);
        if (endp && *endp == '\0' && std::isfinite(v) && v > 0.f)
            global_alpha = v;
    }

    std::unordered_map<std::string, float> alphas;
    for (const auto& kv : st.tensors)
    {
        std::string ncnn_name;
        bool is_a = false, is_alpha = false;
        if (!map_diffusers_key(kv.first, ncnn_name, is_a, is_alpha))
            continue;
        const SafeTensor& t = kv.second;
        if (is_alpha)
        {
            float av = 0.f;
            if (t.elements == 1 && st.read(t, 0, 1, &av) && std::isfinite(av) && av > 0.f)
                alphas[ncnn_name] = av;
            continue;
        }
        if (t.shape.size() != 2)
            continue;
        auto& lw = layers_[ncnn_name];
        if (is_a)
        {
            lw.rank = t.shape[0];
            lw.in_dim = t.shape[1];
            lw.A_cpu.create(lw.in_dim, lw.rank);
            if (lw.A_cpu.empty() || !st.read(t, 0, t.elements, lw.A_cpu))
            {
                error = "failed reading ref-lora A weight: " + kv.first;
                return false;
            }
        }
        else
        {
            lw.out_dim = t.shape[0];
            if (lw.rank == 0)
                lw.rank = t.shape[1];
            lw.B_cpu.create(t.shape[1], lw.out_dim);
            if (lw.B_cpu.empty() || !st.read(t, 0, t.elements, lw.B_cpu))
            {
                error = "failed reading ref-lora B weight: " + kv.first;
                return false;
            }
        }
    }

    for (auto it = layers_.begin(); it != layers_.end();)
    {
        auto& lw = it->second;
        if (lw.A_cpu.empty() || lw.B_cpu.empty() || lw.rank <= 0 || lw.A_cpu.h != lw.B_cpu.w)
        {
            it = layers_.erase(it);
            continue;
        }
        float alpha = float(lw.rank);
        auto ait = alphas.find(it->first);
        if (ait != alphas.end())
            alpha = ait->second;
        else if (global_alpha > 0.f)
            alpha = global_alpha;
        lw.scale = (alpha / float(lw.rank)) * strength;
        ++it;
    }

    if (layers_.empty())
    {
        error = "no compatible H3 transformer_blocks LoRA weights found in " + safetensors_path;
        return false;
    }
    std::fprintf(stderr, "[CodecOPSD] Ref-Row LoRA loaded: %zu DiT layer patches (strength=%.2f) from %s\n",
        layers_.size(), strength, safetensors_path.c_str());
    return true;
}

const RefRowLoRA::LayerWeights* RefRowLoRA::find(const std::string& ncnn_layer_name) const
{
    auto it = layers_.find(ncnn_layer_name);
    return it == layers_.end() ? nullptr : &it->second;
}

void RefRowLoRA::apply_cpu(const std::string& layer_name, const ncnn::Mat& bottom, ncnn::Mat& top,
    int ref_start, int ref_count) const
{
    const auto* lw = find(layer_name);
    if (!lw || ref_count <= 0 || ref_start < 0 || ref_start + ref_count > bottom.h || ref_start + ref_count > top.h)
        return;
    if (bottom.w != lw->in_dim || top.w != lw->out_dim)
        return;
    std::vector<float> tmp(size_t(lw->rank), 0.f);
    for (int m = 0; m < ref_count; m++)
    {
        const float* x = bottom.row(ref_start + m);
        for (int r = 0; r < lw->rank; r++)
        {
            const float* a = lw->A_cpu.row(r);
            float s = 0.f;
            for (int k = 0; k < lw->in_dim; k++)
                s += x[k] * a[k];
            tmp[r] = s;
        }
        float* y = top.row(ref_start + m);
        for (int n = 0; n < lw->out_dim; n++)
        {
            const float* b = lw->B_cpu.row(n);
            float s = 0.f;
            for (int r = 0; r < lw->rank; r++)
                s += tmp[r] * b[r];
            y[n] += s * lw->scale;
        }
    }
}

#if NCNN_VULKAN
bool RefRowLoRA::ensure_pipelines(const ncnn::Option& opt) const
{
    if (!vkdev_)
        return false;
    const bool want_bf16 = opt.use_bf16_storage;
    const bool want_fp16 = !want_bf16 && opt.use_fp16_storage;
    if (pipe_down_ && pipe_bf16_ == want_bf16 && pipe_fp16_ == want_fp16)
        return true;

    delete pipe_down_; pipe_down_ = nullptr;
    delete pipe_down_p4_; pipe_down_p4_ = nullptr;
    delete pipe_up_; pipe_up_ = nullptr;
    delete pipe_up_p4_; pipe_up_p4_ = nullptr;

    ncnn::Option compile_opt = opt;
    compile_opt.use_vulkan_compute = true;
    compile_opt.use_bf16_storage = want_bf16;
    compile_opt.use_fp16_storage = want_fp16;

    auto build_pipe = [&](const char* glsl, bool pack4) -> ncnn::Pipeline*
    {
        std::vector<uint32_t> spirv;
        std::string src = glsl;
        if (pack4)
            src = "#define PACK4 1\n" + src;
        if (ncnn::compile_spirv_module(src.c_str(), (int)src.size(), compile_opt, spirv) != 0)
            return nullptr;
        auto* p = new ncnn::Pipeline(vkdev_);
        p->set_local_size_xyz(16, 16, 1);
        std::vector<ncnn::vk_specialization_type> spec;
        if (p->create(spirv.data(), spirv.size() * 4, spec) != 0)
        {
            delete p;
            return nullptr;
        }
        return p;
    };

    pipe_down_ = build_pipe(k_ref_lora_down_glsl, false);
    pipe_down_p4_ = build_pipe(k_ref_lora_down_glsl, true);
    pipe_up_ = build_pipe(k_ref_lora_up_glsl, false);
    pipe_up_p4_ = build_pipe(k_ref_lora_up_glsl, true);
    pipe_bf16_ = want_bf16;
    pipe_fp16_ = want_fp16;
    return pipe_down_ && pipe_down_p4_ && pipe_up_ && pipe_up_p4_;
}

bool RefRowLoRA::upload_vk(std::string& error, const ncnn::VulkanDevice* vkdev)
{
    if (!vkdev || layers_.empty())
        return true;
    release_vk();
    vkdev_ = vkdev;
    blob_alloc_ = vkdev->acquire_blob_allocator();
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;
    opt.blob_vkallocator = blob_alloc_;
    opt.workspace_vkallocator = blob_alloc_;

    ncnn::VkTransfer cmd(vkdev);
    for (auto& kv : layers_)
    {
        cmd.record_upload(kv.second.A_cpu, kv.second.A_vk, opt);
        cmd.record_upload(kv.second.B_cpu, kv.second.B_vk, opt);
    }
    cmd.submit_and_wait();
    return true;
}

void RefRowLoRA::release_vk()
{
    delete pipe_down_; pipe_down_ = nullptr;
    delete pipe_down_p4_; pipe_down_p4_ = nullptr;
    delete pipe_up_; pipe_up_ = nullptr;
    delete pipe_up_p4_; pipe_up_p4_ = nullptr;
    for (auto& kv : layers_)
    {
        kv.second.A_vk.release();
        kv.second.B_vk.release();
    }
    if (vkdev_ && blob_alloc_)
        vkdev_->reclaim_blob_allocator(blob_alloc_);
    blob_alloc_ = nullptr;
    vkdev_ = nullptr;
}

int RefRowLoRA::apply_vk(const std::string& layer_name, const ncnn::VkMat& bottom, ncnn::VkMat& top,
    int M_total, int ref_start, int ref_count, int n_offset, int n_count,
    ncnn::VkCompute& cmd, const ncnn::Option& opt) const
{
    const auto* lw = find(layer_name);
    if (!lw || ref_count <= 0 || ref_start < 0 || ref_start + ref_count > M_total)
        return 0;
    if (lw->A_vk.empty() || lw->B_vk.empty() || bottom.w != lw->in_dim || n_offset + n_count > lw->out_dim)
        return 0;

    if (!ensure_pipelines(opt))
        return 0;
    const bool p4_in = (bottom.elempack == 4);
    const bool p4_out = (top.elempack == 4);
    const ncnn::Pipeline* p_down = p4_in ? pipe_down_p4_ : pipe_down_;
    const ncnn::Pipeline* p_up = p4_out ? pipe_up_p4_ : pipe_up_;
    if (!p_down || !p_up)
        return 0;

    ncnn::VkMat tmp;
    tmp.create(lw->rank, ref_count, 4u, 1, opt.workspace_vkallocator);
    if (tmp.empty())
        return -100;

    {
        std::vector<ncnn::VkMat> b(3);
        b[0] = bottom;
        b[1] = lw->A_vk;
        b[2] = tmp;
        std::vector<ncnn::vk_constant_type> c(4);
        c[0].i = ref_start;
        c[1].i = ref_count;
        c[2].i = lw->in_dim;
        c[3].i = lw->rank;
        ncnn::VkMat disp;
        disp.w = lw->rank;
        disp.h = ref_count;
        disp.c = 1;
        cmd.record_pipeline(p_down, b, c, disp);
    }
    {
        const int blk_start = ref_start >> 2;
        const int blk_end = (ref_start + ref_count - 1) >> 2;
        const int blk_count = blk_end - blk_start + 1;
        std::vector<ncnn::VkMat> b(3);
        b[0] = tmp;
        b[1] = lw->B_vk;
        b[2] = top;
        std::vector<ncnn::vk_constant_type> c(8);
        c[0].i = ref_start;
        c[1].i = ref_count;
        c[2].i = n_offset;
        c[3].i = n_count;
        c[4].i = lw->rank;
        c[5].f = lw->scale;
        c[6].i = blk_start;
        c[7].i = blk_count;
        ncnn::VkMat disp;
        disp.w = n_count;
        disp.h = p4_out ? blk_count : ref_count;
        disp.c = 1;
        cmd.record_pipeline(p_up, b, c, disp);
    }
    return 0;
}
#endif
} // namespace h3
