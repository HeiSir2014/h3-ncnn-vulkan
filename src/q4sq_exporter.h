// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "lora.h"
#include "shape_memory.h"
#include "transformer_graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace h3
{
namespace q4sq_detail
{
inline float fp16_to_f32(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0)
    {
        if (mant != 0)
        {
            float v = float(mant) * (1.0f / float(1 << 24));
            std::memcpy(&bits, &v, 4);
            bits |= sign;
        }
        else
        {
            bits = sign;
        }
    }
    else if (exp == 31)
    {
        bits = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline void convert_q4_1_to_q4_sq(const uint8_t* src_q, const uint16_t* src_sm, int N, int K,
    std::vector<uint8_t>& dst_q, std::vector<uint8_t>& dst_sub, std::vector<float>& dst_scales,
    std::vector<float>& dst_inv_s)
{
    const int groups_per_row = K / 32;
    dst_q.resize(size_t(N) * (K / 2));
    dst_sub.resize(size_t(N) * groups_per_row);
    dst_scales.resize(size_t(N));
    dst_inv_s.assign(size_t(K), 1.0f);

    auto worker = [&](int n_begin, int n_end)
    {
        std::vector<float> row_vals(static_cast<size_t>(K));
        for (int n = n_begin; n < n_end; n++)
        {
            const uint8_t* q_row = src_q + size_t(n) * (K / 2);
            const uint16_t* sm_row = src_sm + size_t(n) * groups_per_row * 2;
            float rmax = 0.0f;
            for (int g = 0; g < groups_per_row; g++)
            {
                const float sc = fp16_to_f32(sm_row[g * 2]);
                const float mn = fp16_to_f32(sm_row[g * 2 + 1]);
                const int cbase = g * 32;
                const int qbase = g * 16;
                for (int p = 0; p < 16; p++)
                {
                    const uint8_t pk = q_row[qbase + p];
                    const float v0 = float(pk & 0x0Fu) * sc + mn;
                    const float v1 = float((pk >> 4) & 0x0Fu) * sc + mn;
                    row_vals[cbase + p * 2] = v0;
                    row_vals[cbase + p * 2 + 1] = v1;
                    rmax = std::max(rmax, std::max(std::fabs(v0), std::fabs(v1)));
                }
            }
            const float row_sc = (rmax > 0.0f) ? (rmax / 126.0f) : 0.0f;
            dst_scales[n] = row_sc;
            uint8_t* dq_row = dst_q.data() + size_t(n) * (K / 2);
            uint8_t* ds_row = dst_sub.data() + size_t(n) * groups_per_row;
            for (int g = 0; g < groups_per_row; g++)
            {
                const int gbase = g * 32;
                float gmax = 0.0f;
                for (int i = 0; i < 32; i++)
                    gmax = std::max(gmax, std::fabs(row_vals[gbase + i]));
                int best_ss = 0;
                if (row_sc > 0.0f && gmax > 0.0f)
                {
                    int init_ss = std::clamp(int(std::ceil(gmax / (7.0f * row_sc))), 1, 18);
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
                            float q = std::clamp(std::round(v * inv_gsc), -7.0f, 7.0f);
                            const double d = double(v - q * gsc);
                            err += d * d;
                        }
                        if (err < best_err) { best_err = err; best_ss = cand; }
                    }
                }
                ds_row[g] = uint8_t(best_ss);
                const float gsc = row_sc * float(best_ss);
                const float inv_gsc = (gsc > 0.0f) ? (1.0f / gsc) : 0.0f;
                const int qbase = g * 16;
                for (int p = 0; p < 16; p++)
                {
                    const int q0 = std::clamp(int(std::round(row_vals[gbase + p * 2] * inv_gsc)), -7, 7) + 8;
                    const int q1 = std::clamp(int(std::round(row_vals[gbase + p * 2 + 1] * inv_gsc)), -7, 7) + 8;
                    dq_row[qbase + p] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    };

    const unsigned hw = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), 8u));
    std::vector<std::thread> threads;
    const int chunk = (N + int(hw) - 1) / int(hw);
    for (unsigned t = 0; t < hw; t++)
    {
        const int b = int(t) * chunk;
        const int e = std::min(N, b + chunk);
        if (b < e)
            threads.emplace_back(worker, b, e);
    }
    for (auto& th : threads)
        th.join();
}

inline bool read_text_file(std::string& error, const std::filesystem::path& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "cannot open " + path.string(); return false; }
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return true;
}

inline bool bake_net_to_q4sq(std::string& error, const std::filesystem::path& in_param, const std::filesystem::path& in_bin,
    const std::filesystem::path& out_param, const std::filesystem::path& out_bin,
    const Lora* lora, Component component, bool convert_q4_1)
{
    std::string param_text;
    if (!read_text_file(error, in_param, param_text))
        return false;
    auto parsed = parse_memory_graph(error, param_text);
    if (!parsed)
        return false;
    MemoryGraph graph = *parsed;
    WeightSpans spans;
    inspect_weight_storage(error, in_bin.string(), graph, &spans);
    if (!error.empty())
        return false;

    std::ifstream fin(in_bin, std::ios::binary);
    if (!fin) { error = "cannot open " + in_bin.string(); return false; }
    std::filesystem::create_directories(out_bin.parent_path());
    std::ofstream fout(out_bin, std::ios::binary | std::ios::trunc);
    if (!fout) { error = "cannot create " + out_bin.string(); return false; }

    struct OrderedSpan
    {
        uint64_t offset;
        uint64_t bytes;
        uint32_t tag;
        size_t node_idx;
        bool is_quant_q4_1;
        int N, K;
    };
    std::vector<OrderedSpan> ordered;
    for (size_t i = 0; i < graph.nodes.size(); i++)
    {
        const auto& node = graph.nodes[i];
        auto it = spans.find(node.name);
        if (it == spans.end())
            continue;
        const bool is_qg = (node.type == "QuantGemm");
        int qtype = 0, N = 0, K = 0;
        if (is_qg)
        {
            qtype = int(node.integer(error, 0, 0));
            N = int(node.integer(error, 1, 0));
            K = int(node.integer(error, 2, 0));
            if (!error.empty()) return false;
        }
        for (const auto& sp : it->second)
            ordered.push_back({ sp.offset, sp.bytes, sp.tag, i, is_qg && qtype == 3 && (K % 64) == 0, N, K });
    }
    std::sort(ordered.begin(), ordered.end(), [](const OrderedSpan& a, const OrderedSpan& b) { return a.offset < b.offset; });

    uint64_t cursor = 0;
    std::vector<uint8_t> buf, dst_q, dst_sub;
    std::vector<float> dst_scales, dst_inv_s;
    int converted = 0, patched = 0;

    auto copy_raw = [&](uint64_t target_end) -> bool
    {
        while (cursor < target_end)
        {
            const size_t n = size_t(std::min<uint64_t>(target_end - cursor, 4 * 1024 * 1024));
            buf.resize(n);
            fin.seekg(std::streamoff(cursor), std::ios::beg);
            if (!fin.read(reinterpret_cast<char*>(buf.data()), std::streamsize(n)))
            {
                error = "unexpected EOF reading " + in_bin.string();
                return false;
            }
            fout.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(n));
            cursor += n;
        }
        return true;
    };

    for (size_t idx = 0; idx < ordered.size(); idx++)
    {
        const auto& sp = ordered[idx];
        if (!copy_raw(sp.offset))
            return false;
        buf.resize(size_t(sp.bytes));
        fin.seekg(std::streamoff(sp.offset), std::ios::beg);
        if (!fin.read(reinterpret_cast<char*>(buf.data()), std::streamsize(sp.bytes)))
        {
            error = "failed reading span in " + in_bin.string();
            return false;
        }
        cursor = sp.offset + sp.bytes;

        if (lora && !lora->patch_weight(component, sp.offset, buf.data()))
        {
            error = "failed patching LoRA weight at offset " + std::to_string(sp.offset);
            return false;
        }
        if (lora)
            patched++;

        if (convert_q4_1 && sp.is_quant_q4_1)
        {
            const size_t q_bytes = size_t(sp.N) * (sp.K / 2);
            const uint8_t* src_q = buf.data();
            const uint16_t* src_sm = reinterpret_cast<const uint16_t*>(buf.data() + q_bytes);
            convert_q4_1_to_q4_sq(src_q, src_sm, sp.N, sp.K, dst_q, dst_sub, dst_scales, dst_inv_s);
            fout.write(reinterpret_cast<const char*>(dst_q.data()), std::streamsize(dst_q.size()));
            fout.write(reinterpret_cast<const char*>(dst_sub.data()), std::streamsize(dst_sub.size()));
            fout.write(reinterpret_cast<const char*>(dst_scales.data()), std::streamsize(dst_scales.size() * sizeof(float)));
            fout.write(reinterpret_cast<const char*>(dst_inv_s.data()), std::streamsize(dst_inv_s.size() * sizeof(float)));
            graph.nodes[sp.node_idx].parameters[0] = "5";
            converted++;
            if (converted % 50 == 0)
                std::fprintf(stderr, "  [export-q4sq] %s: converted %d layers...\n", out_bin.filename().string().c_str(), converted);
        }
        else
        {
            fout.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
        }
    }

    fin.seekg(0, std::ios::end);
    const uint64_t total_size = uint64_t(fin.tellg());
    if (!copy_raw(total_size))
        return false;
    fout.flush();
    if (!fout) { error = "write failed on " + out_bin.string(); return false; }

    std::ofstream fp(out_param, std::ios::binary | std::ios::trunc);
    const std::string new_param = graph_param(graph);
    fp.write(new_param.data(), std::streamsize(new_param.size()));
    if (!fp) { error = "write failed on " + out_param.string(); return false; }

    std::fprintf(stderr, "[export-q4sq] wrote %s (converted=%d Q4_SQ layers)\n", out_bin.string().c_str(), converted);
    return true;
}

inline bool link_or_copy_tree(std::string& error, const std::filesystem::path& src, const std::filesystem::path& dst)
{
    std::error_code ec;
    if (!std::filesystem::exists(src, ec))
        return true;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(src, ec))
    {
        const auto rel = std::filesystem::relative(entry.path(), src, ec);
        const auto target = dst / rel;
        if (entry.is_directory())
        {
            std::filesystem::create_directories(target, ec);
            continue;
        }
        std::filesystem::create_directories(target.parent_path(), ec);
        if (std::filesystem::exists(target, ec))
            std::filesystem::remove(target, ec);
        std::filesystem::create_hard_link(entry.path(), target, ec);
        if (ec)
        {
            ec.clear();
            std::filesystem::copy_file(entry.path(), target, std::filesystem::copy_options::overwrite_existing, ec);
            if (ec)
            {
                error = "failed copying " + entry.path().string() + ": " + ec.message();
                return false;
            }
        }
    }
    return true;
}
} // namespace q4sq_detail

inline bool export_q4sq_model(std::string& error, const std::string& src_model_dir, const std::string& dst_model_dir,
    const std::vector<LoraInput>& lora_inputs)
{
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const std::filesystem::path src(src_model_dir), dst(dst_model_dir);
    std::filesystem::create_directories(dst);

    std::unique_ptr<Lora> lora;
    if (!lora_inputs.empty())
    {
        lora = std::make_unique<Lora>(error, lora_inputs);
        if (!error.empty())
            return false;
        if (!lora->configure(error, src_model_dir, true))
            return false;
    }

    // 1. Hardlink unchanged subdirectories (zero extra disk space!)
    for (const char* sub : { "processor", "tokenizer", "text_encoder", "vision", "audio_vae" })
        if (!q4sq_detail::link_or_copy_tree(error, src / sub, dst / sub))
            return false;
    // Copy VAE encoders (decoder will be baked to Q4_SQ)
    std::error_code ec;
    std::filesystem::create_directories(dst / "vae", ec);
    for (const char* f : { "encoder_spatial.ncnn.param", "encoder_spatial.ncnn.bin", "encoder_temporal.ncnn.param", "encoder_temporal.ncnn.bin" })
    {
        if (std::filesystem::exists(src / "vae" / f, ec))
        {
            if (std::filesystem::exists(dst / "vae" / f, ec)) std::filesystem::remove(dst / "vae" / f, ec);
            std::filesystem::create_hard_link(src / "vae" / f, dst / "vae" / f, ec);
            if (ec) { ec.clear(); std::filesystem::copy_file(src / "vae" / f, dst / "vae" / f, std::filesystem::copy_options::overwrite_existing, ec); }
        }
    }
    // Copy adaln_t_table.bin and modulation files
    const auto ref_src = src / "transformer" / "ref2va";
    const auto ref_dst = dst / "transformer" / "ref2va";
    std::filesystem::create_directories(ref_dst / "fixed-build", ec);
    if (std::filesystem::exists(ref_src / "fixed-build" / "adaln_t_table.bin", ec))
        std::filesystem::copy_file(ref_src / "fixed-build" / "adaln_t_table.bin",
            ref_dst / "fixed-build" / "adaln_t_table.bin", std::filesystem::copy_options::overwrite_existing, ec);

    // 2. Bake ReferenceModulations (with LoRA if any)
    if (std::filesystem::exists(ref_src / "fixed-build" / "modulations.ncnn.bin", ec))
    {
        if (!q4sq_detail::bake_net_to_q4sq(error,
                ref_src / "fixed-build" / "modulations.ncnn.param",
                ref_src / "fixed-build" / "modulations.ncnn.bin",
                ref_dst / "fixed-build" / "modulations.ncnn.param",
                ref_dst / "fixed-build" / "modulations.ncnn.bin",
                lora.get(), Component::ReferenceModulations, false))
            return false;
    }

    // 3. Bake ReferenceTransformerCore (merge LoRA + convert all Q4_1 -> Q4_SQ 0=5!)
    std::fprintf(stderr, "[export-q4sq] baking transformer/ref2va/transformer-core (LoRA=%s -> Q4_SQ 0=5)...\n",
        lora ? "yes" : "none");
    if (!q4sq_detail::bake_net_to_q4sq(error,
            ref_src / "transformer-core.ncnn.param",
            ref_src / "transformer-core.ncnn.bin",
            ref_dst / "transformer-core.ncnn.param",
            ref_dst / "transformer-core.ncnn.bin",
            lora.get(), Component::ReferenceTransformerCore, true))
        return false;

    // 4. Bake Video VAE Decoder (convert all Q4_1 -> Q4_SQ 0=5!)
    std::fprintf(stderr, "[export-q4sq] baking vae/decoder (Q4_1 -> Q4_SQ 0=5)...\n");
    if (!q4sq_detail::bake_net_to_q4sq(error,
            src / "vae" / "decoder.ncnn.param",
            src / "vae" / "decoder.ncnn.bin",
            dst / "vae" / "decoder.ncnn.param",
            dst / "vae" / "decoder.ncnn.bin",
            nullptr, Component::VideoDecoder, true))
        return false;

    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::fprintf(stderr, "[export-q4sq] DONE in %.1f s -> %s\n", sec, dst_model_dir.c_str());
    return true;
}
} // namespace h3
