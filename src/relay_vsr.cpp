// SPDX-License-Identifier: Apache-2.0
// Native zero-Python Vulkan RelayVSR 2x (RelayVSRWanModel INT8_ConvRot + RelayFlash x2 decoder).
#include "relay_vsr.h"
#include "relay_vsr_kernels.h"
#include "scheduler.h"

#include <allocator.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>
#include <option.h>
#include <pipeline.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace h3
{
namespace
{
inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = uint32_t(b) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float f)
{
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = int((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0)
        return uint16_t(sign);
    if (exp >= 31)
        return uint16_t(sign | 0x7bffu);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// Fast zero-copy memory-mapped SafeTensors reader (supports I8, U8, BF16, F16, F32).
struct TensorDesc
{
    enum Dtype { F32, BF16, F16, I8, U8 } dtype = F32;
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

class MappedSafeTensors
{
public:
    ~MappedSafeTensors() { close(); }

    bool open(std::string& error, const std::string& path)
    {
        close();
#ifdef _WIN32
        const std::wstring wpath = std::filesystem::u8path(path).wstring();
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE)
        {
            error = "cannot open safetensors: " + path;
            return false;
        }
        LARGE_INTEGER li {};
        if (!GetFileSizeEx(file_, &li) || li.QuadPart <= 8)
        {
            close();
            error = "invalid safetensors size: " + path;
            return false;
        }
        size_ = static_cast<size_t>(li.QuadPart);
        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_)
        {
            close();
            error = "cannot map safetensors: " + path;
            return false;
        }
        data_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!data_)
        {
            close();
            error = "cannot view safetensors: " + path;
            return false;
        }
        // Async NVMe prefetch
        struct MemRange { PVOID addr; SIZE_T bytes; };
        using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, MemRange*, ULONG);
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        auto pfn = k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
        if (pfn && size_ >= 16 * 1024 * 1024)
        {
            stop_prefetch_.store(false, std::memory_order_relaxed);
            const uint8_t* base = data_;
            const size_t total = size_;
            prefetch_thread_ = std::thread([this, pfn, base, total]()
            {
                constexpr size_t kChunk = 256ull * 1024 * 1024;
                HANDLE proc = GetCurrentProcess();
                for (size_t off = 0; off < total && !stop_prefetch_.load(std::memory_order_relaxed); off += kChunk)
                {
                    MemRange r { const_cast<uint8_t*>(base + off), std::min(kChunk, total - off) };
                    pfn(proc, 1, &r, 0);
                }
            });
        }
#else
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            error = "cannot open safetensors: " + path;
            return false;
        }
        size_ = size_t(f.tellg());
        f.seekg(0);
        owned_.resize(size_);
        f.read(reinterpret_cast<char*>(owned_.data()), std::streamsize(size_));
        data_ = owned_.data();
#endif
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, data_, 8);
        if (hdr_len == 0 || 8 + hdr_len > size_)
        {
            error = "corrupt safetensors header: " + path;
            return false;
        }
        data_base_ = 8 + size_t(hdr_len);
        const std::string hdr(reinterpret_cast<const char*>(data_ + 8), size_t(hdr_len));
        return parse_header(error, hdr);
    }

    void close()
    {
#ifdef _WIN32
        stop_prefetch_.store(true, std::memory_order_relaxed);
        if (prefetch_thread_.joinable())
            prefetch_thread_.join();
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_ != INVALID_HANDLE_VALUE) { CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; }
#else
        owned_.clear();
        data_ = nullptr;
#endif
        size_ = 0;
        tensors.clear();
    }

    const TensorDesc* find(std::string& error, const std::string& name) const
    {
        auto it = tensors.find(name);
        if (it == tensors.end())
        {
            error = "missing RelayVSR tensor: " + name;
            return nullptr;
        }
        return &it->second;
    }

    const uint8_t* ptr(const TensorDesc& t) const { return data_ + data_base_ + t.offset; }

    bool read_f32(std::string& error, const std::string& name, std::vector<float>& out, std::vector<int>* shape = nullptr) const
    {
        const TensorDesc* t = find(error, name);
        if (!t)
            return false;
        if (shape)
            *shape = t->shape;
        size_t n = 1;
        for (int s : t->shape) n *= size_t(s);
        out.resize(n);
        const uint8_t* p = ptr(*t);
        if (t->dtype == TensorDesc::F32)
            std::memcpy(out.data(), p, n * 4);
        else if (t->dtype == TensorDesc::BF16)
        {
            const uint16_t* b = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; i++) out[i] = bf16_to_f32(b[i]);
        }
        else
        {
            error = "unsupported f32 read dtype for " + name;
            return false;
        }
        return true;
    }

    bool read_fp16(std::string& error, const std::string& name, std::vector<uint16_t>& out, std::vector<int>* shape = nullptr) const
    {
        std::vector<float> tmp;
        if (!read_f32(error, name, tmp, shape))
            return false;
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++)
            out[i] = f32_to_fp16(tmp[i]);
        return true;
    }

    std::map<std::string, TensorDesc> tensors;

private:
    // Minimal JSON parser for safetensors header
    bool parse_header(std::string& error, const std::string& s)
    {
        size_t pos = 0;
        auto skip_ws = [&]() { while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) pos++; };
        auto parse_str = [&]() -> std::string {
            skip_ws();
            if (pos >= s.size() || s[pos] != '"') return {};
            pos++;
            std::string out;
            while (pos < s.size() && s[pos] != '"')
            {
                if (s[pos] == '\\' && pos + 1 < s.size()) { pos++; out.push_back(s[pos++]); }
                else out.push_back(s[pos++]);
            }
            if (pos < s.size()) pos++;
            return out;
        };
        auto parse_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') { v = v * 10 + uint64_t(s[pos++] - '0'); }
            return v;
        };
        auto skip_val = [&](auto& self) -> void {
            skip_ws();
            if (pos >= s.size()) return;
            if (s[pos] == '"') { parse_str(); return; }
            if (s[pos] == '{')
            {
                pos++;
                while (pos < s.size())
                {
                    skip_ws();
                    if (s[pos] == '}') { pos++; return; }
                    parse_str();
                    skip_ws(); if (pos < s.size() && s[pos] == ':') pos++;
                    self(self);
                    skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
                }
                return;
            }
            if (s[pos] == '[')
            {
                pos++;
                while (pos < s.size())
                {
                    skip_ws();
                    if (s[pos] == ']') { pos++; return; }
                    self(self);
                    skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
                }
                return;
            }
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') pos++;
        };

        skip_ws();
        if (pos >= s.size() || s[pos] != '{') { error = "invalid safetensors json"; return false; }
        pos++;
        while (pos < s.size())
        {
            skip_ws();
            if (s[pos] == '}') break;
            const std::string key = parse_str();
            skip_ws(); if (pos >= s.size() || s[pos] != ':') { error = "malformed json"; return false; }
            pos++;
            if (key == "__metadata__")
            {
                skip_val(skip_val);
            }
            else
            {
                skip_ws(); if (pos >= s.size() || s[pos] != '{') { error = "expected tensor object"; return false; }
                pos++;
                TensorDesc desc;
                uint64_t start_off = 0, end_off = 0;
                while (pos < s.size())
                {
                    skip_ws();
                    if (s[pos] == '}') { pos++; break; }
                    const std::string field = parse_str();
                    skip_ws(); if (pos < s.size() && s[pos] == ':') pos++;
                    if (field == "dtype")
                    {
                        const std::string dt = parse_str();
                        if (dt == "F32") desc.dtype = TensorDesc::F32;
                        else if (dt == "BF16") desc.dtype = TensorDesc::BF16;
                        else if (dt == "F16") desc.dtype = TensorDesc::F16;
                        else if (dt == "I8") desc.dtype = TensorDesc::I8;
                        else desc.dtype = TensorDesc::U8;
                    }
                    else if (field == "shape")
                    {
                        skip_ws(); if (pos < s.size() && s[pos] == '[') pos++;
                        while (pos < s.size())
                        {
                            skip_ws();
                            if (s[pos] == ']') { pos++; break; }
                            desc.shape.push_back(int(parse_u64()));
                            skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
                        }
                    }
                    else if (field == "data_offsets")
                    {
                        skip_ws(); if (pos < s.size() && s[pos] == '[') pos++;
                        start_off = parse_u64();
                        skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
                        end_off = parse_u64();
                        skip_ws(); if (pos < s.size() && s[pos] == ']') pos++;
                    }
                    else
                    {
                        skip_val(skip_val);
                    }
                    skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
                }
                desc.offset = start_off;
                desc.bytes = end_off - start_off;
                tensors.emplace(key, std::move(desc));
            }
            skip_ws(); if (pos < s.size() && s[pos] == ',') pos++;
        }
        return !tensors.empty();
    }

#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
    std::atomic<bool> stop_prefetch_ { false };
    std::thread prefetch_thread_;
#else
    std::vector<uint8_t> owned_;
#endif
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t data_base_ = 0;
};

// GPU Pipeline bundle for RelayVSR
struct VsrEngine
{
    const ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::Option opt;
    std::unique_ptr<ncnn::VkBlobAllocator> blob_alloc;
    std::unique_ptr<ncnn::VkStagingAllocator> staging_alloc;

    std::unique_ptr<ncnn::Pipeline> p_convrot_q;
    std::unique_ptr<ncnn::Pipeline> p_gemm_i8;
    std::unique_ptr<ncnn::Pipeline> p_gemm_f16;
    std::unique_ptr<ncnn::Pipeline> p_win_attn;
    std::unique_ptr<ncnn::Pipeline> p_win_attn_flash_cm;
    std::unique_ptr<ncnn::Pipeline> p_win_attn_wan_cm;
    std::unique_ptr<ncnn::Pipeline> p_cross_attn;
    std::unique_ptr<ncnn::Pipeline> p_ln_mod;
    std::unique_ptr<ncnn::Pipeline> p_rope;
    std::unique_ptr<ncnn::Pipeline> p_elem;
    std::unique_ptr<ncnn::Pipeline> p_copy_f32;
    std::unique_ptr<ncnn::Pipeline> p_conv3x3_s2;
    std::unique_ptr<ncnn::Pipeline> p_im2col_3x3_s2;
    std::unique_ptr<ncnn::Pipeline> p_bicubic_ps16;

    ncnn::VkMat dummy_f32;

    bool init(std::string& error, const ncnn::VulkanDevice* dev)
    {
        if (!dev)
        {
            error = "RelayVSR requires a Vulkan GPU device";
            return false;
        }
        const auto& info = dev->info;
        const bool sg32 = (info.subgroup_size() == 32)
            || (info.support_VK_EXT_subgroup_size_control()
                && info.min_subgroup_size() <= 32 && info.max_subgroup_size() >= 32);
        if (!info.support_VK_KHR_cooperative_matrix() || !info.support_int8_cooperative_matrix()
            || !info.support_fp16_arithmetic() || !sg32)
        {
            error = "RelayVSR 2x requires Vulkan VK_KHR_cooperative_matrix (INT8 + FP16) with subgroup_size=32";
            return false;
        }
        vkdev = dev;
        opt.use_vulkan_compute = true;
        opt.vulkan_device_index = dev->info.device_index();
        opt.use_fp16_storage = false;
        opt.use_fp16_packed = false;
        opt.use_fp16_arithmetic = true;
        opt.use_bf16_storage = false;
        opt.use_bf16_packed = false;
        opt.use_packing_layout = false;

        blob_alloc = std::make_unique<ncnn::VkBlobAllocator>(dev);
        staging_alloc = std::make_unique<ncnn::VkStagingAllocator>(dev);
        opt.blob_vkallocator = blob_alloc.get();
        opt.workspace_vkallocator = blob_alloc.get();
        opt.staging_vkallocator = staging_alloc.get();

        auto build = [&](const char* src, int lx, int sg, std::unique_ptr<ncnn::Pipeline>& out, const char* label) -> bool {
            std::vector<uint32_t> spirv;
            if (ncnn::compile_spirv_module(src, opt, spirv) != 0 || spirv.empty())
            {
                error = std::string("RelayVSR shader compile failed: ") + label;
                return false;
            }
            auto pipe = std::make_unique<ncnn::Pipeline>(dev);
            if (sg > 0) pipe->set_subgroup_size(sg);
            pipe->set_local_size_xyz(lx, 1, 1);
            if (pipe->create(spirv.data(), spirv.size() * 4, {}) != 0)
            {
                error = std::string("RelayVSR pipeline create failed: ") + label;
                return false;
            }
            out = std::move(pipe);
            return true;
        };

        if (!build(vsr_shaders::k_convrot256_quant_i8, 64, 32, p_convrot_q, "convrot256_quant_i8")
            || !build(vsr_shaders::k_gemm_i8_cm, 128, 32, p_gemm_i8, "gemm_i8_cm")
            || !build(vsr_shaders::k_gemm_f16_cm, 128, 32, p_gemm_f16, "gemm_f16_cm")
            || !build(vsr_shaders::k_window_attn, 32, 32, p_win_attn, "window_attn")
            || !build(vsr_shaders::k_window_attn_flash_cm, 128, 32, p_win_attn_flash_cm, "window_attn_flash_cm")
            || !build(vsr_shaders::k_window_attn_wan_cm, 128, 32, p_win_attn_wan_cm, "window_attn_wan_cm")
            || !build(vsr_shaders::k_cross_attn, 128, 32, p_cross_attn, "cross_attn")
            || !build(vsr_shaders::k_layernorm_mod, 128, 32, p_ln_mod, "layernorm_mod")
            || !build(vsr_shaders::k_apply_rope, 128, 0, p_rope, "apply_rope")
            || !build(vsr_shaders::k_elem_op, 128, 0, p_elem, "elem_op")
            || !build(vsr_shaders::k_copy_f32, 128, 0, p_copy_f32, "copy_f32")
            || !build(vsr_shaders::k_conv2d_3x3_s2_silu, 128, 0, p_conv3x3_s2, "conv2d_3x3_s2_silu")
            || !build(vsr_shaders::k_im2col_3x3_s2_hwc, 64, 0, p_im2col_3x3_s2, "im2col_3x3_s2_hwc")
            || !build(vsr_shaders::k_bicubic2x_ps16, 16, 0, p_bicubic_ps16, "bicubic2x_ps16"))
            return false;

        std::vector<float> z(4, 0.f);
        upload_f32(z.data(), 4, dummy_f32);
        return !dummy_f32.empty();
    }

    bool upload_f32(const float* src, size_t count, ncnn::VkMat& dst)
    {
        ncnn::Mat host(int(count), (void*)src, size_t(4), 1);
        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(host, dst, opt);
        return cmd.submit_and_wait() == 0;
    }

    bool upload_fp16(const uint16_t* src, size_t count, ncnn::VkMat& dst)
    {
        ncnn::Mat host(int(count), (void*)src, size_t(2), 1);
        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(host, dst, opt);
        return cmd.submit_and_wait() == 0;
    }

    bool upload_i8_v4(const uint8_t* src, size_t bytes, ncnn::VkMat& dst)
    {
        ncnn::Mat host(int(bytes / 4), (void*)src, size_t(4), 1);
        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(host, dst, opt);
        return cmd.submit_and_wait() == 0;
    }

    bool download_f32(const ncnn::VkMat& src, std::vector<float>& dst)
    {
        ncnn::Mat host;
        ncnn::VkCompute cmd(vkdev);
        cmd.record_download(src, host, opt);
        if (cmd.submit_and_wait() != 0 || host.empty())
            return false;
        const size_t n = host.total();
        dst.resize(n);
        std::memcpy(dst.data(), host.data, n * sizeof(float));
        return true;
    }

    ncnn::VkMat alloc_f32(size_t count)
    {
        ncnn::VkMat m;
        m.create(int(count), size_t(4), 1, blob_alloc.get());
        return m;
    }

    ncnn::VkMat alloc_v4(size_t v4_count)
    {
        ncnn::VkMat m;
        m.create(int(v4_count * 4), size_t(4), 1, blob_alloc.get());
        return m;
    }

    void record_convrot_quant(ncnn::VkCompute& cmd, const ncnn::VkMat& x, int M, int K,
        ncnn::VkMat& x_i8, ncnn::VkMat& x_scale)
    {
        std::vector<ncnn::vk_constant_type> c(2);
        c[0].i = M; c[1].i = K;
        ncnn::VkMat disp; disp.w = 64; disp.h = M; disp.c = 1;
        cmd.record_pipeline(p_convrot_q.get(), { x, x_i8, x_scale }, c, disp);
    }

    void record_gemm_i8(ncnn::VkCompute& cmd, const ncnn::VkMat& x_i8, const ncnn::VkMat& x_sc,
        const ncnn::VkMat& w_i8, const ncnn::VkMat& w_sc, const ncnn::VkMat& bias,
        ncnn::VkMat& out, int M, int N, int K, int has_bias = 1, int act = 0)
    {
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = M; c[1].i = N; c[2].i = K; c[3].i = has_bias; c[4].i = act;
        ncnn::VkMat disp; disp.w = ((N + 127) / 128) * 128; disp.h = (M + 63) / 64; disp.c = 1;
        cmd.record_pipeline(p_gemm_i8.get(), { x_i8, x_sc, w_i8, w_sc, has_bias ? bias : dummy_f32, out }, c, disp);
    }

    void record_gemm_f16(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& w_f16,
        const ncnn::VkMat& bias, ncnn::VkMat& out, int M, int N, int K, int has_bias = 1, int act = 0)
    {
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = M; c[1].i = N; c[2].i = K; c[3].i = has_bias; c[4].i = act;
        ncnn::VkMat disp; disp.w = ((N + 63) / 64) * 128; disp.h = (M + 63) / 64; disp.c = 1;
        cmd.record_pipeline(p_gemm_f16.get(), { x, w_f16, has_bias ? bias : dummy_f32, out }, c, disp);
    }

    void record_ln_mod(ncnn::VkCompute& cmd, const ncnn::VkMat& x, const ncnn::VkMat& w, const ncnn::VkMat& b,
        const ncnn::VkMat& shift, const ncnn::VkMat& scale, ncnn::VkMat& y, int M, int D, float eps, int mode)
    {
        std::vector<ncnn::vk_constant_type> c(4);
        c[0].i = M; c[1].i = D; c[2].f = eps; c[3].i = mode;
        ncnn::VkMat disp; disp.w = 128; disp.h = M; disp.c = 1;
        cmd.record_pipeline(p_ln_mod.get(), { x, w, b, shift, scale, y }, c, disp);
    }

    void record_rope(ncnn::VkCompute& cmd, ncnn::VkMat& x, const ncnn::VkMat& freqs, int S, int nh, int D)
    {
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = S; c[1].i = nh; c[2].i = D;
        ncnn::VkMat disp; disp.w = S * nh * (D / 2); disp.h = 1; disp.c = 1;
        cmd.record_pipeline(p_rope.get(), { x, freqs }, c, disp);
    }

    void record_elem(ncnn::VkCompute& cmd, ncnn::VkMat& a, const ncnn::VkMat& b, const ncnn::VkMat& g, int M, int D, int mode)
    {
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = M; c[1].i = D; c[2].i = mode;
        ncnn::VkMat disp; disp.w = M * D; disp.h = 1; disp.c = 1;
        cmd.record_pipeline(p_elem.get(), { a, b, g }, c, disp);
    }

    void record_win_attn(ncnn::VkCompute& cmd, const ncnn::VkMat& q, const ncnn::VkMat& k, const ncnn::VkMat& v,
        ncnn::VkMat& o, int Tq, int Tk, int H, int W, int nh, int kv_h, int D,
        int temporal_window, int kh_cond, int kw_cond, int kh_vid, int kw_vid, int cond_planes, int clamp_win)
    {
        if (Tq == 1 && D == 64 && clamp_win == 0 && nh == kv_h * 4 && temporal_window >= Tk)
        {
            std::vector<ncnn::vk_constant_type> c(11);
            c[0].i = Tk; c[1].i = H; c[2].i = W; c[3].i = nh; c[4].i = kv_h;
            c[5].i = kh_cond; c[6].i = kw_cond; c[7].i = kh_vid; c[8].i = kw_vid;
            c[9].i = cond_planes; c[10].f = 1.f / std::sqrt(float(D));
            const int tiles_h = (H + 3) / 4;
            const int tiles_w = (W + 3) / 4;
            ncnn::VkMat disp; disp.w = tiles_h * tiles_w * 128; disp.h = kv_h; disp.c = 1;
            cmd.record_pipeline(p_win_attn_flash_cm.get(), { q, k, v, o }, c, disp);
            return;
        }
        if (D == 128 && clamp_win == 1 && nh == kv_h && cond_planes == 0)
        {
            std::vector<ncnn::vk_constant_type> c(9);
            c[0].i = Tq; c[1].i = Tk; c[2].i = H; c[3].i = W; c[4].i = nh;
            c[5].i = temporal_window; c[6].i = kh_cond; c[7].i = kw_cond;
            c[8].f = 1.f / std::sqrt(float(D));
            const int blocks_h = (H + 7) / 8;
            const int blocks_w = (W + 7) / 8;
            ncnn::VkMat disp; disp.w = Tq * blocks_h * blocks_w * 128; disp.h = nh; disp.c = 1;
            cmd.record_pipeline(p_win_attn_wan_cm.get(), { q, k, v, o }, c, disp);
            return;
        }
        std::vector<ncnn::vk_constant_type> c(15);
        c[0].i = Tq; c[1].i = Tk; c[2].i = H; c[3].i = W;
        c[4].i = nh; c[5].i = kv_h; c[6].i = D; c[7].i = temporal_window;
        c[8].i = kh_cond; c[9].i = kw_cond; c[10].i = kh_vid; c[11].i = kw_vid;
        c[12].i = cond_planes; c[13].i = clamp_win; c[14].f = 1.f / std::sqrt(float(D));
        ncnn::VkMat disp; disp.w = Tq * H * W * 32; disp.h = nh; disp.c = 1;
        cmd.record_pipeline(p_win_attn.get(), { q, k, v, o }, c, disp);
    }

    void record_cross_attn(ncnn::VkCompute& cmd, const ncnn::VkMat& q, const ncnn::VkMat& k, const ncnn::VkMat& v,
        ncnn::VkMat& o, int Sq, int Sk, int nh, int D)
    {
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = Sq; c[1].i = Sk; c[2].i = nh; c[3].i = D; c[4].f = 1.f / std::sqrt(float(D));
        ncnn::VkMat disp; disp.w = ((Sq + 63) / 64) * 128; disp.h = nh; disp.c = 1;
        cmd.record_pipeline(p_cross_attn.get(), { q, k, v, o }, c, disp);
    }

    void record_copy_f32(ncnn::VkCompute& cmd, const ncnn::VkMat& src, ncnn::VkMat& dst, int count, int src_off = 0, int dst_off = 0)
    {
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = count; c[1].i = src_off; c[2].i = dst_off;
        ncnn::VkMat disp; disp.w = count; disp.h = 1; disp.c = 1;
        cmd.record_pipeline(p_copy_f32.get(), { src, dst }, c, disp);
    }

    void record_conv3x3_s2(ncnn::VkCompute& cmd, const ncnn::VkMat& src, const ncnn::VkMat& w_f16,
        const ncnn::VkMat& bias, ncnn::VkMat& dst, int inC, int inH, int inW, int outC, int out_hwc)
    {
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = inC; c[1].i = inH; c[2].i = inW; c[3].i = outC; c[4].i = out_hwc;
        ncnn::VkMat disp; disp.w = outC * (inH / 2) * (inW / 2); disp.h = 1; disp.c = 1;
        cmd.record_pipeline(p_conv3x3_s2.get(), { src, w_f16, bias, dst }, c, disp);
    }

    void record_im2col_3x3_s2(ncnn::VkCompute& cmd, const ncnn::VkMat& src_hwc, ncnn::VkMat& dst_col,
        int inH, int inW, int C, int oH, int oW)
    {
        std::vector<ncnn::vk_constant_type> c(5);
        c[0].i = inH; c[1].i = inW; c[2].i = C; c[3].i = oH; c[4].i = oW;
        ncnn::VkMat disp; disp.w = C; disp.h = oH * oW; disp.c = 1;
        cmd.record_pipeline(p_im2col_3x3_s2.get(), { src_hwc, dst_col }, c, disp);
    }

    void record_bicubic_ps16(ncnn::VkCompute& cmd, const ncnn::VkMat& lr_chw, const ncnn::VkMat& res,
        ncnn::VkMat& dst_u32, int pH, int pW, int lat_w, int out_h, int out_w, float detail)
    {
        std::vector<ncnn::vk_constant_type> c(6);
        c[0].i = pH; c[1].i = pW; c[2].i = lat_w; c[3].i = out_h; c[4].i = out_w; c[5].f = detail;
        ncnn::VkMat disp; disp.w = out_w / 4; disp.h = out_h; disp.c = 1;
        cmd.record_pipeline(p_bicubic_ps16.get(), { lr_chw, res, dst_u32 }, c, disp);
    }
};

// Build 3D RoPE 2x2 rotation matrices [S, D/2, 4] matching comfy.ldm.flux.layers.EmbedND
void build_rope_3d(int F, int H, int W, int t_start, const int axes_dim[3], float theta, std::vector<float>& out)
{
    const int D = axes_dim[0] + axes_dim[1] + axes_dim[2];
    const int half_d = D / 2;
    const int S = F * H * W;
    out.resize(size_t(S) * half_d * 4);

    std::vector<double> omegas[3];
    for (int a = 0; a < 3; a++)
    {
        const int ad = axes_dim[a];
        omegas[a].resize(ad / 2);
        for (int i = 0; i < ad / 2; i++)
            omegas[a][i] = 1.0 / std::pow(double(theta), double(2 * i) / double(ad));
    }

    for (int f = 0; f < F; f++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                const int s = (f * H + y) * W + x;
                float* dst = out.data() + size_t(s) * half_d * 4;
                const double pos[3] = { double(t_start + f), double(y), double(x) };
                int off = 0;
                for (int a = 0; a < 3; a++)
                {
                    for (double w : omegas[a])
                    {
                        const double ang = pos[a] * w;
                        const float c = float(std::cos(ang));
                        const float sn = float(std::sin(ang));
                        dst[off * 4 + 0] = c;
                        dst[off * 4 + 1] = -sn;
                        dst[off * 4 + 2] = sn;
                        dst[off * 4 + 3] = c;
                        off++;
                    }
                }
            }
}

// CPU im2col for 2D Conv (used for tiny 4-layer lr_encoder and lq_proj_in.conv2)
void im2col_2d(const float* src, int C, int H, int W, int k, int stride, int pad, std::vector<float>& dst)
{
    const int oH = (H + 2 * pad - k) / stride + 1;
    const int oW = (W + 2 * pad - k) / stride + 1;
    const int col_dim = C * k * k;
    dst.assign(size_t(oH) * oW * col_dim, 0.f);
    for (int oy = 0; oy < oH; oy++)
    {
        for (int ox = 0; ox < oW; ox++)
        {
            float* row = dst.data() + size_t(oy * oW + ox) * col_dim;
            for (int c = 0; c < C; c++)
            {
                for (int ky = 0; ky < k; ky++)
                {
                    const int iy = oy * stride - pad + ky;
                    if (iy < 0 || iy >= H) continue;
                    for (int kx = 0; kx < k; kx++)
                    {
                        const int ix = ox * stride - pad + kx;
                        if (ix < 0 || ix >= W) continue;
                        row[(c * k + ky) * k + kx] = src[(c * H + iy) * W + ix];
                    }
                }
            }
        }
    }
}

struct I8Linear
{
    ncnn::VkMat w_i8, w_sc, bias;
    int N = 0, K = 0;
    bool has_bias = false;
    void release()
    {
        w_i8.release();
        w_sc.release();
        bias.release();
        N = K = 0;
        has_bias = false;
    }
};

struct F16Linear
{
    ncnn::VkMat w_f16, bias;
    int N = 0, K = 0;
    bool has_bias = false;
};

template <typename Cmd>
bool record_load_i8_linear(std::string& error, const ncnn::Option& up_opt, Cmd& cmd,
    const MappedSafeTensors& st, const std::string& prefix, I8Linear& out,
    std::vector<std::vector<float>>& keep_f32)
{
    const TensorDesc* wt = st.find(error, prefix + ".weight");
    if (!wt || wt->dtype != TensorDesc::I8 || wt->shape.size() != 2)
    {
        if (error.empty()) error = "expected I8 2D weight: " + prefix;
        return false;
    }
    out.N = wt->shape[0];
    out.K = wt->shape[1];
    {
        ncnn::Mat host(int(wt->bytes / 4), (void*)st.ptr(*wt), size_t(4), 1);
        cmd.record_upload(host, out.w_i8, up_opt);
    }
    keep_f32.emplace_back();
    if (!st.read_f32(error, prefix + ".weight_scale", keep_f32.back()))
        return false;
    {
        auto& sc = keep_f32.back();
        ncnn::Mat host(int(sc.size()), (void*)sc.data(), size_t(4), 1);
        cmd.record_upload(host, out.w_sc, up_opt);
    }
    if (st.tensors.count(prefix + ".bias"))
    {
        keep_f32.emplace_back();
        if (!st.read_f32(error, prefix + ".bias", keep_f32.back()))
            return false;
        auto& b = keep_f32.back();
        ncnn::Mat host(int(b.size()), (void*)b.data(), size_t(4), 1);
        cmd.record_upload(host, out.bias, up_opt);
        out.has_bias = true;
    }
    return true;
}

bool load_f16_linear(std::string& error, VsrEngine& eng, const MappedSafeTensors& st, const std::string& prefix, F16Linear& out)
{
    std::vector<uint16_t> w16;
    std::vector<int> shape;
    if (!st.read_fp16(error, prefix + ".weight", w16, &shape) || shape.size() < 2)
        return false;
    out.N = shape[0];
    out.K = 1;
    for (size_t i = 1; i < shape.size(); i++) out.K *= shape[i];
    if (!eng.upload_fp16(w16.data(), w16.size(), out.w_f16))
        return false;
    if (st.tensors.count(prefix + ".bias"))
    {
        std::vector<float> b;
        if (!st.read_f32(error, prefix + ".bias", b) || !eng.upload_f32(b.data(), b.size(), out.bias))
            return false;
        out.has_bias = true;
    }
    return true;
}

// Run Stage 1: RelayVSRWanModel (30 Wan blocks, 1 step on keyframes -> denoised latents [F_kf, 48, lat_h, lat_w])
bool run_wan_keyframes(std::string& error, VsrEngine& eng, const std::string& wan_path,
    const std::vector<ncnn::Mat>& lq_frames, const std::vector<int>& keyframes, uint64_t seed,
    int lat_h, int lat_w, std::vector<std::vector<float>>& kf_latents)
{
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    MappedSafeTensors st;
    if (!st.open(error, wan_path))
        return false;

    const int F_kf = int(keyframes.size());
    const int H_lq = lq_frames[0].h, W_lq = lq_frames[0].w;
    const int pH = lat_h * 8, pW = lat_w * 8; // padded LQ size (latent_stride=8)
    const int gH = lat_h / 2, gW = lat_w / 2; // patch grid (patch_size=2)
    const int S_frame = gH * gW;
    const int S_total = F_kf * S_frame;
    constexpr int D = 3072, NH = 24, HD = 128, FFN = 14336, C_LAT = 48, NUM_BLOCKS = 30;
    constexpr float kEps = 1e-6f;

    // 1. Generate 1-step Gaussian noise x [F_kf, 48, lat_h, lat_w]
    const size_t lat_frame_elems = size_t(C_LAT) * lat_h * lat_w;
    std::vector<float> x_noise(size_t(F_kf) * lat_frame_elems);
    GaussianNoise rng(seed);
    rng.fill(x_noise.data(), x_noise.size());

    // 2. Compute time_embedding(1000.0) -> e [3072] and e0 [6, 3072]
    std::vector<float> t_sin(256);
    for (int i = 0; i < 128; i++)
    {
        const double ang = 1000.0 * std::pow(10000.0, -double(i) / 128.0);
        t_sin[i] = float(std::cos(ang));
        t_sin[128 + i] = float(std::sin(ang));
    }
    F16Linear te0, te2, tp1, tx0, tx2, lq_c1, lq_c2, lq_lin, patch_emb, head_lin;
    if (!load_f16_linear(error, eng, st, "time_embedding.0", te0)
        || !load_f16_linear(error, eng, st, "time_embedding.2", te2)
        || !load_f16_linear(error, eng, st, "time_projection.1", tp1)
        || !load_f16_linear(error, eng, st, "text_embedding.0", tx0)
        || !load_f16_linear(error, eng, st, "text_embedding.2", tx2)
        || !load_f16_linear(error, eng, st, "lq_proj_in.conv1", lq_c1)
        || !load_f16_linear(error, eng, st, "lq_proj_in.conv2", lq_c2)
        || !load_f16_linear(error, eng, st, "lq_proj_in.linear", lq_lin)
        || !load_f16_linear(error, eng, st, "patch_embedding", patch_emb)
        || !load_f16_linear(error, eng, st, "head.head", head_lin))
        return false;

    std::vector<float> lq_n1_v, lq_n2_v, pos_cond_v, head_mod_v;
    if (!st.read_f32(error, "lq_proj_in.norm1.weight", lq_n1_v)
        || !st.read_f32(error, "lq_proj_in.norm2.weight", lq_n2_v)
        || !st.read_f32(error, "positive_conditioning", pos_cond_v)
        || !st.read_f32(error, "head.modulation", head_mod_v))
        return false;

    ncnn::VkMat vk_tsin, vk_e1 = eng.alloc_f32(D), vk_e = eng.alloc_f32(D), vk_e_silu = eng.alloc_f32(D), vk_e0 = eng.alloc_f32(6 * D);
    eng.upload_f32(t_sin.data(), 256, vk_tsin);
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_gemm_f16(cmd, vk_tsin, te0.w_f16, te0.bias, vk_e1, 1, D, 256, 1, 2); // SiLU
        eng.record_gemm_f16(cmd, vk_e1, te2.w_f16, te2.bias, vk_e, 1, D, D, 1, 0);
        // time_projection: SiLU -> Linear(3072->18432)
        // Compute e_silu on CPU for 3072 floats (trivial) or right here via gemm_f16
        if (cmd.submit_and_wait() != 0) { error = "Wan time_embedding failed"; return false; }
    }
    std::vector<float> e_cpu, e0_cpu;
    eng.download_f32(vk_e, e_cpu);
    std::vector<float> e_silu_cpu(D);
    for (int i = 0; i < D; i++) e_silu_cpu[i] = e_cpu[i] / (1.f + std::exp(-e_cpu[i]));
    eng.upload_f32(e_silu_cpu.data(), D, vk_e_silu);
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_gemm_f16(cmd, vk_e_silu, tp1.w_f16, tp1.bias, vk_e0, 1, 6 * D, D, 1, 0);
        if (cmd.submit_and_wait() != 0) { error = "Wan time_projection failed"; return false; }
    }
    eng.download_f32(vk_e0, e0_cpu);

    // 3. Project positive_conditioning [512, 4096] -> context [512, 3072]
    ncnn::VkMat vk_pc, vk_ctx1 = eng.alloc_f32(512 * D), vk_ctx = eng.alloc_f32(512 * D);
    eng.upload_f32(pos_cond_v.data(), pos_cond_v.size(), vk_pc);
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_gemm_f16(cmd, vk_pc, tx0.w_f16, tx0.bias, vk_ctx1, 512, D, 4096, 1, 0);
        if (cmd.submit_and_wait() != 0) { error = "Wan text_embedding.0 failed"; return false; }
    }
    std::vector<float> ctx1_cpu;
    eng.download_f32(vk_ctx1, ctx1_cpu);
    for (float& v : ctx1_cpu)
        v = 0.5f * v * (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
    eng.upload_f32(ctx1_cpu.data(), ctx1_cpu.size(), vk_ctx1);
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_gemm_f16(cmd, vk_ctx1, tx2.w_f16, tx2.bias, vk_ctx, 512, D, D, 1, 0);
        if (cmd.submit_and_wait() != 0) { error = "Wan text_embedding.2 failed"; return false; }
    }
    vk_pc.release(); vk_ctx1.release();

    // 4. Build initial hidden = lq_proj_in(lq_keyframes) + patch_embedding(x_noise) [S_total, 3072] 100% on GPU!
    const auto t_lq0 = Clock::now();
    ncnn::VkMat vk_lq_n1, vk_lq_n2;
    eng.upload_f32(lq_n1_v.data(), lq_n1_v.size(), vk_lq_n1);
    eng.upload_f32(lq_n2_v.data(), lq_n2_v.size(), vk_lq_n2);

    ncnn::VkMat vk_hidden = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_c1 = eng.alloc_f32(size_t(lat_h) * lat_w * 768);
    ncnn::VkMat vk_n1 = eng.alloc_f32(size_t(lat_h) * lat_w * 768);
    ncnn::VkMat vk_col2 = eng.alloc_f32(size_t(S_frame) * 768 * 9);
    ncnn::VkMat vk_c2 = eng.alloc_f32(size_t(S_frame) * D);
    ncnn::VkMat vk_n2 = eng.alloc_f32(size_t(S_frame) * D);
    ncnn::VkMat vk_lq_out = eng.alloc_f32(size_t(S_frame) * D);
    ncnn::VkMat vk_pe = eng.alloc_f32(size_t(S_frame) * D);

    for (int fi = 0; fi < F_kf; fi++)
    {
        const ncnn::Mat& rgb = lq_frames[keyframes[fi]];
        const uint8_t* px = static_cast<const uint8_t*>(rgb.data);
        // Pixel unshuffle by 8 on replicate-padded [3, pH, pW] -> [lat_h * lat_w, 192]
        std::vector<float> unshuf(size_t(lat_h) * lat_w * 192);
        for (int ly = 0; ly < lat_h; ly++)
            for (int lx = 0; lx < lat_w; lx++)
            {
                float* dst = unshuf.data() + size_t(ly * lat_w + lx) * 192;
                for (int c = 0; c < 3; c++)
                    for (int dy = 0; dy < 8; dy++)
                    {
                        const int sy = std::min(ly * 8 + dy, H_lq - 1);
                        for (int dx = 0; dx < 8; dx++)
                        {
                            const int sx = std::min(lx * 8 + dx, W_lq - 1);
                            const float v = float(px[(sy * W_lq + sx) * 3 + c]) * (2.f / 255.f) - 1.f;
                            dst[(c * 8 + dy) * 8 + dx] = v;
                        }
                    }
            }
        // Patchify x_noise[fi] [48, lat_h, lat_w] -> [S_frame, 192]
        const float* xf = x_noise.data() + size_t(fi) * lat_frame_elems;
        std::vector<float> x_patch(size_t(S_frame) * 192);
        for (int gy = 0; gy < gH; gy++)
            for (int gx = 0; gx < gW; gx++)
            {
                float* dst = x_patch.data() + size_t(gy * gW + gx) * 192;
                for (int c = 0; c < C_LAT; c++)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            dst[c * 4 + dy * 2 + dx] = xf[(size_t(c) * lat_h + gy * 2 + dy) * lat_w + gx * 2 + dx];
            }

        ncnn::VkCompute cmd(eng.vkdev);
        ncnn::VkMat vk_u, vk_xp;
        {
            ncnn::Mat hu(int(unshuf.size()), (void*)unshuf.data(), size_t(4), 1);
            ncnn::Mat hx(int(x_patch.size()), (void*)x_patch.data(), size_t(4), 1);
            cmd.record_upload(hu, vk_u, eng.opt);
            cmd.record_upload(hx, vk_xp, eng.opt);
        }
        eng.record_gemm_f16(cmd, vk_u, lq_c1.w_f16, lq_c1.bias, vk_c1, lat_h * lat_w, 768, 192, 1, 0);
        eng.record_ln_mod(cmd, vk_c1, vk_lq_n1, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_n1, lat_h * lat_w, 768, kEps, 3);
        eng.record_im2col_3x3_s2(cmd, vk_n1, vk_col2, lat_h, lat_w, 768, gH, gW);
        eng.record_gemm_f16(cmd, vk_col2, lq_c2.w_f16, lq_c2.bias, vk_c2, S_frame, D, 768 * 9, 1, 0);
        eng.record_ln_mod(cmd, vk_c2, vk_lq_n2, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_n2, S_frame, D, kEps, 3);
        eng.record_gemm_f16(cmd, vk_n2, lq_lin.w_f16, lq_lin.bias, vk_lq_out, S_frame, D, D, 1, 0);
        eng.record_gemm_f16(cmd, vk_xp, patch_emb.w_f16, patch_emb.bias, vk_pe, S_frame, D, 192, 1, 0);
        eng.record_elem(cmd, vk_lq_out, vk_pe, eng.dummy_f32, S_frame, D, 0);
        eng.record_copy_f32(cmd, vk_lq_out, vk_hidden, S_frame * D, 0, fi * S_frame * D);
        if (cmd.submit_and_wait() != 0) { error = "lq_proj_in + patch_emb failed"; return false; }
    }
    vk_c1.release(); vk_n1.release(); vk_col2.release(); vk_c2.release(); vk_n2.release(); vk_lq_out.release(); vk_pe.release();
    const double lq_proj_s = std::chrono::duration<double>(Clock::now() - t_lq0).count();

    // 5. Build 3D RoPE for Wan [S_total, 64, 4]
    const int wan_axes[3] = { 44, 42, 42 };
    std::vector<float> wan_rope_cpu;
    build_rope_3d(F_kf, gH, gW, 0, wan_axes, 10000.f, wan_rope_cpu);
    ncnn::VkMat vk_rope;
    eng.upload_f32(wan_rope_cpu.data(), wan_rope_cpu.size(), vk_rope);

    // Reusable scratch buffers for all 30 blocks
    ncnn::VkMat vk_norm = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_act_i8 = eng.alloc_v4(size_t(S_total) * (FFN / 16));
    ncnn::VkMat vk_act_sc = eng.alloc_f32(S_total);
    ncnn::VkMat vk_q = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_k = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_v = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_qn = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_kn = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_ao = eng.alloc_f32(size_t(S_total) * D);
    ncnn::VkMat vk_ck = eng.alloc_f32(512 * D);
    ncnn::VkMat vk_ckn = eng.alloc_f32(512 * D);
    ncnn::VkMat vk_cv = eng.alloc_f32(512 * D);
    ncnn::VkMat vk_ctx_i8 = eng.alloc_v4(512 * (D / 16));
    ncnn::VkMat vk_ctx_sc = eng.alloc_f32(512);
    ncnn::VkMat vk_ffn = eng.alloc_f32(size_t(S_total) * FFN);

    // Pre-rotate context once for all 30 blocks' cross-attention K/V!
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_convrot_quant(cmd, vk_ctx, 512, D, vk_ctx_i8, vk_ctx_sc);
        if (cmd.submit_and_wait() != 0) { error = "Wan ctx quant failed"; return false; }
    }

    // 6. Async double-buffered DMA streaming for 30 Wan blocks (dedicated VkTransfer queue overlaps block N+1 PCIe upload with block N GPU compute!)
    struct WanBlockSlot
    {
        I8Linear sa_q, sa_k, sa_v, sa_o, ca_q, ca_k, ca_v, ca_o, ffn0, ffn2;
        ncnn::VkMat vk_e_blk[6];
        ncnn::VkMat vk_n3w, vk_n3b, vk_sqn, vk_skn, vk_cqn, vk_ckn;
        void release()
        {
            sa_q.release(); sa_k.release(); sa_v.release(); sa_o.release();
            ca_q.release(); ca_k.release(); ca_v.release(); ca_o.release();
            ffn0.release(); ffn2.release();
            for (int m = 0; m < 6; m++) vk_e_blk[m].release();
            vk_n3w.release(); vk_n3b.release(); vk_sqn.release(); vk_skn.release(); vk_cqn.release(); vk_ckn.release();
        }
    };
    WanBlockSlot slots[2];
    std::unique_ptr<ncnn::VkBlobAllocator> slot_blob[2];
    std::unique_ptr<ncnn::VkStagingAllocator> slot_stage[2];
    ncnn::Option slot_opt[2];
    for (int s = 0; s < 2; s++)
    {
        slot_blob[s] = std::make_unique<ncnn::VkBlobAllocator>(eng.vkdev);
        slot_stage[s] = std::make_unique<ncnn::VkStagingAllocator>(eng.vkdev);
        slot_opt[s] = eng.opt;
        slot_opt[s].blob_vkallocator = slot_blob[s].get();
        slot_opt[s].workspace_vkallocator = slot_blob[s].get();
        slot_opt[s].staging_vkallocator = slot_stage[s].get();
    }

    std::mutex slot_mtx;
    std::condition_variable slot_cv;
    int slot_state[2] = { 0, 0 }; // 0=free for upload, 1=ready for compute
    bool abort_upload = false;
    std::string upload_err;

    std::thread upload_thread([&]()
    {
        ncnn::VkTransfer tr(eng.vkdev);
        for (int bi = 0; bi < NUM_BLOCKS; bi++)
        {
            const int s = bi & 1;
            {
                std::unique_lock<std::mutex> lk(slot_mtx);
                slot_cv.wait(lk, [&]() { return slot_state[s] == 0 || abort_upload; });
                if (abort_upload)
                    return;
            }
            slots[s].release();
            if (bi > 0)
                tr.reset();

            const std::string pfx = "blocks." + std::to_string(bi);
            std::vector<std::vector<float>> keep_f32;
            keep_f32.reserve(32);
            std::string err;

            bool ok = record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".self_attn.q", slots[s].sa_q, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".self_attn.k", slots[s].sa_k, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".self_attn.v", slots[s].sa_v, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".self_attn.o", slots[s].sa_o, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".cross_attn.q", slots[s].ca_q, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".cross_attn.k", slots[s].ca_k, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".cross_attn.v", slots[s].ca_v, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".cross_attn.o", slots[s].ca_o, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".ffn.0", slots[s].ffn0, keep_f32)
                && record_load_i8_linear(err, slot_opt[s], tr, st, pfx + ".ffn.2", slots[s].ffn2, keep_f32);

            std::vector<float> mod_v, n3w_v, n3b_v, sqn_v, skn_v, cqn_v, ckn_v;
            if (ok)
            {
                ok = st.read_f32(err, pfx + ".modulation", mod_v)
                    && st.read_f32(err, pfx + ".norm3.weight", n3w_v)
                    && st.read_f32(err, pfx + ".norm3.bias", n3b_v)
                    && st.read_f32(err, pfx + ".self_attn.norm_q.weight", sqn_v)
                    && st.read_f32(err, pfx + ".self_attn.norm_k.weight", skn_v)
                    && st.read_f32(err, pfx + ".cross_attn.norm_q.weight", cqn_v)
                    && st.read_f32(err, pfx + ".cross_attn.norm_k.weight", ckn_v);
            }

            std::vector<float> e_blk_cpu[6];
            if (ok)
            {
                auto rec_up = [&](const std::vector<float>& v, ncnn::VkMat& dst) {
                    ncnn::Mat host(int(v.size()), (void*)v.data(), size_t(4), 1);
                    tr.record_upload(host, dst, slot_opt[s]);
                };
                for (int m = 0; m < 6; m++)
                {
                    e_blk_cpu[m].resize(D);
                    for (int d = 0; d < D; d++) e_blk_cpu[m][d] = mod_v[m * D + d] + e0_cpu[m * D + d];
                    rec_up(e_blk_cpu[m], slots[s].vk_e_blk[m]);
                }
                rec_up(n3w_v, slots[s].vk_n3w);
                rec_up(n3b_v, slots[s].vk_n3b);
                rec_up(sqn_v, slots[s].vk_sqn);
                rec_up(skn_v, slots[s].vk_skn);
                rec_up(cqn_v, slots[s].vk_cqn);
                rec_up(ckn_v, slots[s].vk_ckn);

                if (tr.submit_and_wait() != 0)
                {
                    ok = false;
                    err = "RelayVSR Wan DMA upload block " + std::to_string(bi) + " failed";
                }
            }

            {
                std::lock_guard<std::mutex> lk(slot_mtx);
                if (!ok)
                {
                    upload_err = err;
                    abort_upload = true;
                }
                else
                {
                    slot_state[s] = 1;
                }
            }
            slot_cv.notify_all();
            if (!ok)
                return;
        }
    });

    double wait_dma_s = 0.0, gpu_blk_s = 0.0;
    bool compute_ok = true;
    for (int bi = 0; bi < NUM_BLOCKS; bi++)
    {
        const int s = bi & 1;
        const auto tw0 = Clock::now();
        {
            std::unique_lock<std::mutex> lk(slot_mtx);
            slot_cv.wait(lk, [&]() { return slot_state[s] == 1 || abort_upload; });
            if (abort_upload)
            {
                error = upload_err.empty() ? "RelayVSR Wan upload aborted" : upload_err;
                compute_ok = false;
                break;
            }
        }
        wait_dma_s += std::chrono::duration<double>(Clock::now() - tw0).count();

        const auto tg0 = Clock::now();
        auto& blk = slots[s];
        ncnn::VkCompute cmd(eng.vkdev);

        // Self-Attention: modulate(x, norm1, e[0], e[1])
        eng.record_ln_mod(cmd, vk_hidden, eng.dummy_f32, eng.dummy_f32, blk.vk_e_blk[0], blk.vk_e_blk[1], vk_norm, S_total, D, kEps, 0);
        eng.record_convrot_quant(cmd, vk_norm, S_total, D, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.sa_q.w_i8, blk.sa_q.w_sc, blk.sa_q.bias, vk_q, S_total, D, D, blk.sa_q.has_bias, 0);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.sa_k.w_i8, blk.sa_k.w_sc, blk.sa_k.bias, vk_k, S_total, D, D, blk.sa_k.has_bias, 0);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.sa_v.w_i8, blk.sa_v.w_sc, blk.sa_v.bias, vk_v, S_total, D, D, blk.sa_v.has_bias, 0);
        eng.record_ln_mod(cmd, vk_q, blk.vk_sqn, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_qn, S_total, D, kEps, 2);
        eng.record_ln_mod(cmd, vk_k, blk.vk_skn, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_kn, S_total, D, kEps, 2);
        eng.record_rope(cmd, vk_qn, vk_rope, S_total, NH, HD);
        eng.record_rope(cmd, vk_kn, vk_rope, S_total, NH, HD);
        eng.record_win_attn(cmd, vk_qn, vk_kn, vk_v, vk_ao, F_kf, F_kf, gH, gW, NH, NH, HD, 4, 22, 40, 22, 40, 0, 1);
        eng.record_convrot_quant(cmd, vk_ao, S_total, D, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.sa_o.w_i8, blk.sa_o.w_sc, blk.sa_o.bias, vk_norm, S_total, D, D, blk.sa_o.has_bias, 0);
        eng.record_elem(cmd, vk_hidden, vk_norm, blk.vk_e_blk[2], S_total, D, 1);

        // Cross-Attention: norm3(x)
        eng.record_ln_mod(cmd, vk_hidden, blk.vk_n3w, blk.vk_n3b, eng.dummy_f32, eng.dummy_f32, vk_norm, S_total, D, kEps, 1);
        eng.record_convrot_quant(cmd, vk_norm, S_total, D, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.ca_q.w_i8, blk.ca_q.w_sc, blk.ca_q.bias, vk_q, S_total, D, D, blk.ca_q.has_bias, 0);
        eng.record_gemm_i8(cmd, vk_ctx_i8, vk_ctx_sc, blk.ca_k.w_i8, blk.ca_k.w_sc, blk.ca_k.bias, vk_ck, 512, D, D, blk.ca_k.has_bias, 0);
        eng.record_gemm_i8(cmd, vk_ctx_i8, vk_ctx_sc, blk.ca_v.w_i8, blk.ca_v.w_sc, blk.ca_v.bias, vk_cv, 512, D, D, blk.ca_v.has_bias, 0);
        eng.record_ln_mod(cmd, vk_q, blk.vk_cqn, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_qn, S_total, D, kEps, 2);
        eng.record_ln_mod(cmd, vk_ck, blk.vk_ckn, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_ckn, 512, D, kEps, 2);
        eng.record_cross_attn(cmd, vk_qn, vk_ckn, vk_cv, vk_ao, S_total, 512, NH, HD);
        eng.record_convrot_quant(cmd, vk_ao, S_total, D, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.ca_o.w_i8, blk.ca_o.w_sc, blk.ca_o.bias, vk_norm, S_total, D, D, blk.ca_o.has_bias, 0);
        eng.record_elem(cmd, vk_hidden, vk_norm, eng.dummy_f32, S_total, D, 0);

        // FFN: modulate(x, norm2, e[3], e[4]) -> Linear(3072->14336) + GELU-tanh -> Linear(14336->3072)
        eng.record_ln_mod(cmd, vk_hidden, eng.dummy_f32, eng.dummy_f32, blk.vk_e_blk[3], blk.vk_e_blk[4], vk_norm, S_total, D, kEps, 0);
        eng.record_convrot_quant(cmd, vk_norm, S_total, D, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.ffn0.w_i8, blk.ffn0.w_sc, blk.ffn0.bias, vk_ffn, S_total, FFN, D, blk.ffn0.has_bias, 1);
        eng.record_convrot_quant(cmd, vk_ffn, S_total, FFN, vk_act_i8, vk_act_sc);
        eng.record_gemm_i8(cmd, vk_act_i8, vk_act_sc, blk.ffn2.w_i8, blk.ffn2.w_sc, blk.ffn2.bias, vk_norm, S_total, D, FFN, blk.ffn2.has_bias, 0);
        eng.record_elem(cmd, vk_hidden, vk_norm, blk.vk_e_blk[5], S_total, D, 1);

        if (cmd.submit_and_wait() != 0)
        {
            error = "RelayVSR Wan block " + std::to_string(bi) + " failed";
            compute_ok = false;
            {
                std::lock_guard<std::mutex> lk(slot_mtx);
                abort_upload = true;
            }
            slot_cv.notify_all();
            break;
        }
        gpu_blk_s += std::chrono::duration<double>(Clock::now() - tg0).count();

        {
            std::lock_guard<std::mutex> lk(slot_mtx);
            slot_state[s] = 0;
        }
        slot_cv.notify_all();
    }
    upload_thread.join();
    slots[0].release();
    slots[1].release();
    if (!compute_ok)
        return false;

    // 7. Head: modulate(hidden, LN, head_mod[0]+e, head_mod[1]+e) -> Linear(3072->192) -> unpatchify
    std::vector<float> hm0(D), hm1(D);
    for (int d = 0; d < D; d++) { hm0[d] = head_mod_v[d] + e_cpu[d]; hm1[d] = head_mod_v[D + d] + e_cpu[d]; }
    ncnn::VkMat vk_hm0, vk_hm1, vk_head_out = eng.alloc_f32(size_t(S_total) * 192);
    eng.upload_f32(hm0.data(), D, vk_hm0);
    eng.upload_f32(hm1.data(), D, vk_hm1);
    {
        ncnn::VkCompute cmd(eng.vkdev);
        eng.record_ln_mod(cmd, vk_hidden, eng.dummy_f32, eng.dummy_f32, vk_hm0, vk_hm1, vk_norm, S_total, D, kEps, 0);
        eng.record_gemm_f16(cmd, vk_norm, head_lin.w_f16, head_lin.bias, vk_head_out, S_total, 192, D, 1, 0);
        if (cmd.submit_and_wait() != 0) { error = "RelayVSR Wan head failed"; return false; }
    }
    std::vector<float> head_cpu;
    eng.download_f32(vk_head_out, head_cpu);

    // Unpatchify (dy, dx, c) and apply 1-step Flow Matching: denoised = x_noise - 1.0 * pred
    kf_latents.resize(F_kf);
    for (int fi = 0; fi < F_kf; fi++)
    {
        kf_latents[fi].resize(lat_frame_elems);
        const float* xf = x_noise.data() + size_t(fi) * lat_frame_elems;
        for (int gy = 0; gy < gH; gy++)
            for (int gx = 0; gx < gW; gx++)
            {
                const float* src = head_cpu.data() + size_t(fi * S_frame + gy * gW + gx) * 192;
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++)
                        for (int c = 0; c < C_LAT; c++)
                        {
                            const size_t idx = (size_t(c) * lat_h + gy * 2 + dy) * lat_w + gx * 2 + dx;
                            kf_latents[fi][idx] = xf[idx] - src[(dy * 2 + dx) * C_LAT + c];
                        }
            }
    }

    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::fprintf(stderr, "[RelayVSR] Wan 1-step (%d keyframes, %dx%d grid) %.2f s (lq_proj %.2f, wait_dma %.2f, gpu_blk %.2f)\n",
        F_kf, gW, gH, sec, lq_proj_s, wait_dma_s, gpu_blk_s);
    return true;
}

// Stage 2: RelayFlash 2x decoder (10 layers, dim=512, 8 heads / 2 kv_groups, head_dim=64)
struct FlashBlockWeights
{
    ncnn::VkMat attn_norm, q_w, q_b, k_w, k_b, v_w, v_b, ck_w, ck_b, cv_w, cv_b;
    ncnn::VkMat k_norm, v_norm, o_w, o_b, ffn_norm, gate_up_w, down_w;
};

bool run_flash_decoder(std::string& error, VsrEngine& eng, const std::string& vae_path,
    const std::vector<ncnn::Mat>& lq_frames, const std::vector<int>& keyframes,
    const std::vector<std::vector<float>>& kf_latents, int lat_h, int lat_w, float detail,
    const WriteUpscaledFrame& write_frame)
{
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    MappedSafeTensors st;
    if (!st.open(error, vae_path))
        return false;

    const int num_frames = int(lq_frames.size());
    const int H_lq = lq_frames[0].h, W_lq = lq_frames[0].w;
    const int pH = lat_h * 8, pW = lat_w * 8;
    const int S = lat_h * lat_w;
    constexpr int D = 512, NH = 8, KVH = 2, HD = 64, FFN = 1408, DEPTH = 10;
    constexpr float kEps = 1e-5f;

    // Load encoder/head weights
    F16Linear lr_c0, lr_c2, lr_c4, lr_c6, cond_proj, sp_head, res_proj;
    if (!load_f16_linear(error, eng, st, "lr_encoder.layers.0", lr_c0)
        || !load_f16_linear(error, eng, st, "lr_encoder.layers.2", lr_c2)
        || !load_f16_linear(error, eng, st, "lr_encoder.layers.4", lr_c4)
        || !load_f16_linear(error, eng, st, "lr_encoder.layers.6", lr_c6)
        || !load_f16_linear(error, eng, st, "condition_encoder.projection", cond_proj)
        || !load_f16_linear(error, eng, st, "spatial_head.0", sp_head)
        || !load_f16_linear(error, eng, st, "residual_projection", res_proj))
        return false;

    std::vector<float> lr_nw, cond_nw, vtype, ctype;
    if (!st.read_f32(error, "lr_encoder.norm.weight", lr_nw)
        || !st.read_f32(error, "condition_encoder.norm.weight", cond_nw)
        || !st.read_f32(error, "video_type_embedding", vtype)
        || !st.read_f32(error, "condition_type_embedding", ctype))
        return false;
    ncnn::VkMat vk_lr_nw, vk_cond_nw, vk_vtype, vk_ctype;
    eng.upload_f32(lr_nw.data(), D, vk_lr_nw);
    eng.upload_f32(cond_nw.data(), D, vk_cond_nw);
    eng.upload_f32(vtype.data(), D, vk_vtype);
    eng.upload_f32(ctype.data(), D, vk_ctype);

    std::vector<FlashBlockWeights> blocks(DEPTH);
    for (int bi = 0; bi < DEPTH; bi++)
    {
        const std::string pfx = "backbone.blocks." + std::to_string(bi);
        auto& b = blocks[bi];
        F16Linear q, k, v, ck, cv, o, gu, dn;
        if (!load_f16_linear(error, eng, st, pfx + ".attention.query", q)
            || !load_f16_linear(error, eng, st, pfx + ".attention.key", k)
            || !load_f16_linear(error, eng, st, pfx + ".attention.value", v)
            || !load_f16_linear(error, eng, st, pfx + ".attention.condition_key", ck)
            || !load_f16_linear(error, eng, st, pfx + ".attention.condition_value", cv)
            || !load_f16_linear(error, eng, st, pfx + ".attention.output", o)
            || !load_f16_linear(error, eng, st, pfx + ".feed_forward.gate_up_proj", gu)
            || !load_f16_linear(error, eng, st, pfx + ".feed_forward.down", dn))
            return false;
        b.q_w = q.w_f16; b.q_b = q.bias; b.k_w = k.w_f16; b.k_b = k.bias;
        b.v_w = v.w_f16; b.v_b = v.bias; b.ck_w = ck.w_f16; b.ck_b = ck.bias;
        b.cv_w = cv.w_f16; b.cv_b = cv.bias; b.o_w = o.w_f16; b.o_b = o.bias;
        b.gate_up_w = gu.w_f16; b.down_w = dn.w_f16;

        std::vector<float> an, kn, vn, fn;
        if (!st.read_f32(error, pfx + ".attention_norm.weight", an)
            || !st.read_f32(error, pfx + ".attention.key_norm.weight", kn)
            || !st.read_f32(error, pfx + ".attention.value_norm.weight", vn)
            || !st.read_f32(error, pfx + ".feed_forward_norm.weight", fn))
            return false;
        eng.upload_f32(an.data(), D, b.attn_norm);
        eng.upload_f32(kn.data(), HD, b.k_norm);
        eng.upload_f32(vn.data(), HD, b.v_norm);
        eng.upload_f32(fn.data(), D, b.ffn_norm);
    }

    // Build Flash RoPE (t=0 and t=-1), axes=[16, 24, 24]
    const int flash_axes[3] = { 16, 24, 24 };
    std::vector<float> rope0_cpu, ropem1_cpu;
    build_rope_3d(1, lat_h, lat_w, 0, flash_axes, 10000.f, rope0_cpu);
    build_rope_3d(1, lat_h, lat_w, -1, flash_axes, 10000.f, ropem1_cpu);
    ncnn::VkMat vk_rope0, vk_ropem1;
    eng.upload_f32(rope0_cpu.data(), rope0_cpu.size(), vk_rope0);
    eng.upload_f32(ropem1_cpu.data(), ropem1_cpu.size(), vk_ropem1);

    // Scratch buffers
    ncnn::VkMat vk_x = eng.alloc_f32(size_t(S) * D);
    ncnn::VkMat vk_xn = eng.alloc_f32(size_t(S) * D);
    ncnn::VkMat vk_q = eng.alloc_f32(size_t(S) * D);
    ncnn::VkMat vk_k = eng.alloc_f32(size_t(S) * KVH * HD);
    ncnn::VkMat vk_v = eng.alloc_f32(size_t(S) * KVH * HD);
    ncnn::VkMat vk_kn = eng.alloc_f32(size_t(S) * KVH * HD);
    ncnn::VkMat vk_vn = eng.alloc_f32(size_t(S) * KVH * HD);
    ncnn::VkMat vk_ao = eng.alloc_f32(size_t(S) * D);
    ncnn::VkMat vk_o = eng.alloc_f32(size_t(S) * D);
    ncnn::VkMat vk_gu = eng.alloc_f32(size_t(S) * 2 * FFN);
    ncnn::VkMat vk_sw = eng.alloc_f32(size_t(S) * FFN);
    ncnn::VkMat vk_sh = eng.alloc_f32(size_t(S) * 1024);
    ncnn::VkMat vk_res = eng.alloc_f32(size_t(S) * 768);

    const size_t plane_elems = size_t(S) * KVH * HD;
    struct CondKV { ncnn::VkMat k[DEPTH], v[DEPTH]; };
    auto alloc_cond_kv = [&](CondKV& c) {
        for (int bi = 0; bi < DEPTH; bi++)
        {
            c.k[bi] = eng.alloc_f32(plane_elems);
            c.v[bi] = eng.alloc_f32(plane_elems);
        }
    };

    auto prepare_cond = [&](int kf_idx, CondKV& out) -> bool {
        // Transpose [48, lat_h, lat_w] -> [S, 48]
        std::vector<float> lat_hwc(size_t(S) * 48);
        const auto& lat = kf_latents[kf_idx];
        for (int p = 0; p < S; p++)
            for (int c = 0; c < 48; c++)
                lat_hwc[size_t(p) * 48 + c] = lat[size_t(c) * S + p];
        ncnn::VkCompute cmd(eng.vkdev);
        ncnn::VkMat vk_lat;
        {
            ncnn::Mat host_lat(int(lat_hwc.size()), (void*)lat_hwc.data(), size_t(4), 1);
            cmd.record_upload(host_lat, vk_lat, eng.opt);
        }
        eng.record_gemm_f16(cmd, vk_lat, cond_proj.w_f16, cond_proj.bias, vk_xn, S, D, 48, 1, 0);
        eng.record_ln_mod(cmd, vk_xn, vk_cond_nw, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_x, S, D, kEps, 2);
        eng.record_elem(cmd, vk_x, eng.dummy_f32, vk_ctype, S, D, 3);
        for (int bi = 0; bi < DEPTH; bi++)
        {
            const auto& b = blocks[bi];
            eng.record_ln_mod(cmd, vk_x, b.attn_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_xn, S, D, kEps, 2);
            eng.record_gemm_f16(cmd, vk_xn, b.q_w, b.q_b, vk_q, S, D, D, 1, 0);
            eng.record_gemm_f16(cmd, vk_xn, b.ck_w, b.ck_b, vk_k, S, KVH * HD, D, 1, 0);
            eng.record_gemm_f16(cmd, vk_xn, b.cv_w, b.cv_b, vk_v, S, KVH * HD, D, 1, 0);
            eng.record_rope(cmd, vk_q, vk_rope0, S, NH, HD);
            eng.record_ln_mod(cmd, vk_k, b.k_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, out.k[bi], S * KVH, HD, kEps, 2);
            eng.record_ln_mod(cmd, vk_v, b.v_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, out.v[bi], S * KVH, HD, kEps, 2);
            eng.record_rope(cmd, out.k[bi], vk_rope0, S, KVH, HD);
            eng.record_win_attn(cmd, vk_q, out.k[bi], out.v[bi], vk_ao, 1, 1, lat_h, lat_w, NH, KVH, HD, 1, 48, 48, 48, 48, 0, 0);
            eng.record_gemm_f16(cmd, vk_ao, b.o_w, b.o_b, vk_o, S, D, D, 1, 0);
            eng.record_elem(cmd, vk_x, vk_o, eng.dummy_f32, S, D, 0);
            eng.record_ln_mod(cmd, vk_x, b.ffn_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_xn, S, D, kEps, 2);
            eng.record_gemm_f16(cmd, vk_xn, b.gate_up_w, eng.dummy_f32, vk_gu, S, 2 * FFN, D, 0, 0);
            eng.record_elem(cmd, vk_sw, vk_gu, eng.dummy_f32, S, FFN, 2);
            eng.record_gemm_f16(cmd, vk_sw, b.down_w, eng.dummy_f32, vk_o, S, D, FFN, 0, 0);
            eng.record_elem(cmd, vk_x, vk_o, eng.dummy_f32, S, D, 0);
        }
        return cmd.submit_and_wait() == 0;
    };

    // Per-block persistent 4-plane KV buffers: start_cond (slot 0) and end_cond (slot 1) are populated
    // ONCE per 15-frame window instead of copied 2,920+ times per clip!
    ncnn::VkMat vk_cat_k[DEPTH], vk_cat_v[DEPTH];
    for (int bi = 0; bi < DEPTH; bi++)
    {
        vk_cat_k[bi] = eng.alloc_f32(4 * plane_elems);
        vk_cat_v[bi] = eng.alloc_f32(4 * plane_elems);
    }
    ncnn::VkMat vk_past_k = eng.alloc_f32(plane_elems);
    ncnn::VkMat vk_c0 = eng.alloc_f32(size_t(64) * (pH / 2) * (pW / 2));
    ncnn::VkMat vk_c2 = eng.alloc_f32(size_t(128) * (pH / 4) * (pW / 4));
    ncnn::VkMat vk_c4 = eng.alloc_f32(size_t(S) * 128);
    const int out_h = H_lq * 2, out_w = W_lq * 2;
    ncnn::VkMat vk_out_u32 = eng.alloc_f32(size_t(out_h) * (out_w / 4) * 3);

    CondKV start_cond, end_cond, hist_kv;
    alloc_cond_kv(start_cond);
    alloc_cond_kv(end_cond);
    alloc_cond_kv(hist_kv);
    if (!prepare_cond(0, start_cond)) { error = "RelayFlash prepare_cond(0) failed"; return false; }

    // Bounded async writer thread: overlaps CPU VP9 WebM encoding with GPU RelayFlash 2x decoding.
    struct AsyncFrameWriter
    {
        const WriteUpscaledFrame& write_fn;
        std::mutex mu;
        std::condition_variable cv_not_full;
        std::condition_variable cv_not_empty;
        std::deque<ncnn::Mat> queue;
        bool done = false;
        bool failed = false;
        std::string err;
        std::thread worker;

        explicit AsyncFrameWriter(const WriteUpscaledFrame& fn)
            : write_fn(fn)
            , worker([this]() {
                while (true)
                {
                    ncnn::Mat frame;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_not_empty.wait(lk, [this]() { return !queue.empty() || done; });
                        if (queue.empty())
                            break;
                        frame = queue.front();
                        queue.pop_front();
                    }
                    cv_not_full.notify_one();
                    std::string local_err;
                    if (!write_fn(local_err, frame))
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        failed = true;
                        err = std::move(local_err);
                        break;
                    }
                }
            })
        {
        }

        bool push(ncnn::Mat&& frame, std::string& out_err)
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_not_full.wait(lk, [this]() { return queue.size() < 4 || failed; });
            if (failed)
            {
                out_err = err;
                return false;
            }
            queue.push_back(std::move(frame));
            lk.unlock();
            cv_not_empty.notify_one();
            return true;
        }

        bool finish(std::string& out_err)
        {
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv_not_empty.notify_one();
            if (worker.joinable())
                worker.join();
            if (failed)
            {
                out_err = err;
                return false;
            }
            return true;
        }

        ~AsyncFrameWriter()
        {
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv_not_empty.notify_one();
            if (worker.joinable())
                worker.join();
        }
    };

    AsyncFrameWriter async_writer(write_frame);
    std::vector<float> lr_chw(size_t(3) * pH * pW);
    const int num_windows = std::max(1, int(keyframes.size()) - 1);
    for (int win = 0; win < num_windows; win++)
    {
        const int first = keyframes[win];
        const int last = keyframes[std::min(win + 1, int(keyframes.size()) - 1)];
        if (!prepare_cond(std::min(win + 1, int(keyframes.size()) - 1), end_cond))
        {
            error = "RelayFlash prepare_cond failed";
            return false;
        }
        // Populate persistent slots 0 (start_cond) and 1 (end_cond) ONCE for all frames in this window
        {
            ncnn::VkCompute init_cmd(eng.vkdev);
            const int pe = int(plane_elems);
            for (int bi = 0; bi < DEPTH; bi++)
            {
                eng.record_copy_f32(init_cmd, start_cond.k[bi], vk_cat_k[bi], pe, 0, 0);
                eng.record_copy_f32(init_cmd, start_cond.v[bi], vk_cat_v[bi], pe, 0, 0);
                eng.record_copy_f32(init_cmd, end_cond.k[bi], vk_cat_k[bi], pe, 0, pe);
                eng.record_copy_f32(init_cmd, end_cond.v[bi], vk_cat_v[bi], pe, 0, pe);
            }
            if (init_cmd.submit_and_wait() != 0)
            {
                error = "RelayFlash window cond KV copy failed";
                return false;
            }
        }
        bool has_past = false;

        for (int f = first; f <= last; f++)
        {
            // Build padded LR CHW [-1, 1] [3, pH, pW] and upload once
            const ncnn::Mat& rgb = lq_frames[f];
            const uint8_t* px = static_cast<const uint8_t*>(rgb.data);
            for (int y = 0; y < pH; y++)
            {
                const int sy = std::min(y, H_lq - 1);
                for (int x = 0; x < pW; x++)
                {
                    const int sx = std::min(x, W_lq - 1);
                    const uint8_t* p3 = px + (sy * W_lq + sx) * 3;
                    lr_chw[(size_t(0) * pH + y) * pW + x] = float(p3[0]) * (2.f / 255.f) - 1.f;
                    lr_chw[(size_t(1) * pH + y) * pW + x] = float(p3[1]) * (2.f / 255.f) - 1.f;
                    lr_chw[(size_t(2) * pH + y) * pW + x] = float(p3[2]) * (2.f / 255.f) - 1.f;
                }
            }
            const bool emit = !(win > 0 && f == first);
            const int tk = has_past ? 4 : 3;
            const int pe = int(plane_elems);

            // Single GPU command buffer for entire frame: upload + lr_encoder + 10 Flash blocks + spatial_head + bicubic2x_ps16!
            ncnn::VkCompute cmd(eng.vkdev);
            ncnn::VkMat vk_lr;
            {
                ncnn::Mat host_lr(int(lr_chw.size()), (void*)lr_chw.data(), size_t(4), 1);
                cmd.record_upload(host_lr, vk_lr, eng.opt);
            }
            eng.record_conv3x3_s2(cmd, vk_lr, lr_c0.w_f16, lr_c0.bias, vk_c0, 3, pH, pW, 64, 0);
            eng.record_conv3x3_s2(cmd, vk_c0, lr_c2.w_f16, lr_c2.bias, vk_c2, 64, pH / 2, pW / 2, 128, 0);
            eng.record_conv3x3_s2(cmd, vk_c2, lr_c4.w_f16, lr_c4.bias, vk_c4, 128, pH / 4, pW / 4, 128, 1); // HWC
            eng.record_gemm_f16(cmd, vk_c4, lr_c6.w_f16, lr_c6.bias, vk_xn, S, D, 128, 1, 0);
            eng.record_ln_mod(cmd, vk_xn, vk_lr_nw, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_x, S, D, kEps, 2);
            eng.record_elem(cmd, vk_x, eng.dummy_f32, vk_vtype, S, D, 3);

            for (int bi = 0; bi < DEPTH; bi++)
            {
                const auto& b = blocks[bi];
                eng.record_ln_mod(cmd, vk_x, b.attn_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_xn, S, D, kEps, 2);
                eng.record_gemm_f16(cmd, vk_xn, b.q_w, b.q_b, vk_q, S, D, D, 1, 0);
                eng.record_gemm_f16(cmd, vk_xn, b.k_w, b.k_b, vk_k, S, KVH * HD, D, 1, 0);
                eng.record_gemm_f16(cmd, vk_xn, b.v_w, b.v_b, vk_v, S, KVH * HD, D, 1, 0);
                eng.record_rope(cmd, vk_q, vk_rope0, S, NH, HD);
                eng.record_ln_mod(cmd, vk_k, b.k_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_kn, S * KVH, HD, kEps, 2);
                eng.record_ln_mod(cmd, vk_v, b.v_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_vn, S * KVH, HD, kEps, 2);

                int idx_cur = 2;
                if (has_past)
                {
                    eng.record_copy_f32(cmd, hist_kv.k[bi], vk_past_k, pe, 0, 0);
                    eng.record_rope(cmd, vk_past_k, vk_ropem1, S, KVH, HD);
                    eng.record_copy_f32(cmd, vk_past_k, vk_cat_k[bi], pe, 0, 2 * pe);
                    eng.record_copy_f32(cmd, hist_kv.v[bi], vk_cat_v[bi], pe, 0, 2 * pe);
                    idx_cur = 3;
                }
                // Save unrotated (k, v) to history before rotating cur_k in-place
                eng.record_copy_f32(cmd, vk_kn, hist_kv.k[bi], pe, 0, 0);
                eng.record_copy_f32(cmd, vk_vn, hist_kv.v[bi], pe, 0, 0);
                eng.record_rope(cmd, vk_kn, vk_rope0, S, KVH, HD);
                eng.record_copy_f32(cmd, vk_kn, vk_cat_k[bi], pe, 0, idx_cur * pe);
                eng.record_copy_f32(cmd, vk_vn, vk_cat_v[bi], pe, 0, idx_cur * pe);

                eng.record_win_attn(cmd, vk_q, vk_cat_k[bi], vk_cat_v[bi], vk_ao, 1, tk, lat_h, lat_w, NH, KVH, HD, tk, 48, 48, 24, 24, 2, 0);
                eng.record_gemm_f16(cmd, vk_ao, b.o_w, b.o_b, vk_o, S, D, D, 1, 0);
                eng.record_elem(cmd, vk_x, vk_o, eng.dummy_f32, S, D, 0);
                eng.record_ln_mod(cmd, vk_x, b.ffn_norm, eng.dummy_f32, eng.dummy_f32, eng.dummy_f32, vk_xn, S, D, kEps, 2);
                eng.record_gemm_f16(cmd, vk_xn, b.gate_up_w, eng.dummy_f32, vk_gu, S, 2 * FFN, D, 0, 0);
                eng.record_elem(cmd, vk_sw, vk_gu, eng.dummy_f32, S, FFN, 2);
                eng.record_gemm_f16(cmd, vk_sw, b.down_w, eng.dummy_f32, vk_o, S, D, FFN, 0, 0);
                eng.record_elem(cmd, vk_x, vk_o, eng.dummy_f32, S, D, 0);
            }
            has_past = true;

            if (emit)
            {
                eng.record_gemm_f16(cmd, vk_x, sp_head.w_f16, sp_head.bias, vk_sh, S, 1024, D, 1, 2); // SiLU
                eng.record_gemm_f16(cmd, vk_sh, res_proj.w_f16, res_proj.bias, vk_res, S, 768, 1024, 1, 0);
                eng.record_bicubic_ps16(cmd, vk_lr, vk_res, vk_out_u32, pH, pW, lat_w, out_h, out_w, detail);
                ncnn::Mat host_u32;
                cmd.record_download(vk_out_u32, host_u32, eng.opt);
                if (cmd.submit_and_wait() != 0 || host_u32.empty())
                {
                    error = "RelayFlash GPU frame decode failed";
                    return false;
                }
                ncnn::Mat out_rgb(out_w, out_h, size_t(3), 3);
                if (out_rgb.empty())
                {
                    error = "RelayFlash cannot allocate output frame";
                    return false;
                }
                std::memcpy(out_rgb.data, host_u32.data, size_t(out_w) * out_h * 3);
                if (!async_writer.push(std::move(out_rgb), error))
                    return false;
            }
            else
            {
                if (cmd.submit_and_wait() != 0)
                {
                    error = "RelayFlash GPU history seed failed";
                    return false;
                }
            }
        }
        std::swap(start_cond, end_cond);
    }

    if (!async_writer.finish(error))
        return false;
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::fprintf(stderr, "[RelayVSR] Flash 2x decode (%d frames -> %dx%d) %.2f s\n", num_frames, W_lq * 2, H_lq * 2, sec);
    return true;
}
} // namespace

struct RelayVSRPrefetcher::Impl
{
    MappedSafeTensors mapped;
};

RelayVSRPrefetcher::RelayVSRPrefetcher() = default;
RelayVSRPrefetcher::~RelayVSRPrefetcher() { stop(); }

void RelayVSRPrefetcher::start(const std::string& path)
{
    stop();
#ifdef _WIN32
    if (path.empty())
        return;
    impl_ = new Impl();
    std::string ignored;
    if (!impl_->mapped.open(ignored, path))
    {
        delete impl_;
        impl_ = nullptr;
    }
#else
    (void)path; // On POSIX/macOS MappedSafeTensors owns a heap buffer; avoid duplicating 4.9 GB RAM.
#endif
}

void RelayVSRPrefetcher::stop()
{
    if (impl_)
    {
        impl_->mapped.close();
        delete impl_;
        impl_ = nullptr;
    }
}

bool run_relay_vsr_2x(std::string& error, const ncnn::VulkanDevice* vkdev,
    const RelayVSRConfig& cfg, const std::vector<ncnn::Mat>& lq_frames,
    const WriteUpscaledFrame& write_frame)
{
    if (!vkdev || lq_frames.empty())
    {
        error = "RelayVSR requires a valid Vulkan device and non-empty frames";
        return false;
    }
    const int num_frames = int(lq_frames.size());
    const int H = lq_frames[0].h, W = lq_frames[0].w;
    if (H <= 0 || W <= 0 || (W % 2) != 0)
    {
        error = "RelayVSR requires positive dimensions with even input width";
        return false;
    }
    const int lat_h = ((H + 15) / 16) * 2;
    const int lat_w = ((W + 15) / 16) * 2;

    std::vector<int> keyframes;
    for (int i = 0; i < num_frames - 1; i += 15)
        keyframes.push_back(i);
    keyframes.push_back(num_frames - 1);

    VsrEngine eng;
    if (!eng.init(error, vkdev))
        return false;

    std::vector<std::vector<float>> kf_latents;
    if (!run_wan_keyframes(error, eng, cfg.wan_path, lq_frames, keyframes, cfg.seed, lat_h, lat_w, kf_latents))
        return false;

    return run_flash_decoder(error, eng, cfg.vae_path, lq_frames, keyframes, kf_latents, lat_h, lat_w, cfg.detail, write_frame);
}
} // namespace h3
