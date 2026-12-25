// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / Vulkan Ref-Row LoRA (CodecOPSD-compatible).
// Applies LoRA delta ONLY to reference token rows [ref_start .. ref_start + ref_count)
// without modifying or dequantizing quantized Q4_SQ base weights.
#pragma once

#include <mat.h>
#include <string>
#include <unordered_map>
#include <vector>

#if NCNN_VULKAN
#include "quant_gemm.h"
#include <command.h>
#include <gpu.h>
#include <pipeline.h>
#endif

namespace h3
{
class RefRowLoRA
{
public:
    struct LayerWeights
    {
        int rank = 0;
        int in_dim = 0;
        int out_dim = 0;
        float scale = 1.f;
        ncnn::Mat A_cpu; // (in_dim, rank) float32
        ncnn::Mat B_cpu; // (rank, out_dim) float32
#if NCNN_VULKAN
        ncnn::VkMat A_vk;
        ncnn::VkMat B_vk;
#endif
    };

    RefRowLoRA() = default;
    ~RefRowLoRA();

    bool load(std::string& error, const std::string& safetensors_path, float strength = 1.f);
    bool empty() const { return layers_.empty(); }
    size_t layer_count() const { return layers_.size(); }
    const LayerWeights* find(const std::string& ncnn_layer_name) const;

    // CPU fallback: top[ref_start..ref_start+ref_count) += scale * (bottom[ref] @ A^T) @ B^T
    void apply_cpu(const std::string& layer_name, const ncnn::Mat& bottom, ncnn::Mat& top,
        int ref_start, int ref_count) const;

#if NCNN_VULKAN
    bool upload_vk(std::string& error, const ncnn::VulkanDevice* vkdev);
    void release_vk();
    // GPU path recorded directly into the active ncnn::VkCompute command buffer (zero CPU sync).
    // Supports full output [0..N) or sliced output [n_offset..n_offset+n_count).
    int apply_vk(const std::string& layer_name, const ncnn::VkMat& bottom, ncnn::VkMat& top,
        int M_total, int ref_start, int ref_count, int n_offset, int n_count,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
#endif

private:
    std::unordered_map<std::string, LayerWeights> layers_;
#if NCNN_VULKAN
    const ncnn::VulkanDevice* vkdev_ = nullptr;
    ncnn::VkAllocator* blob_alloc_ = nullptr;
    mutable ncnn::Pipeline* pipe_down_ = nullptr;
    mutable ncnn::Pipeline* pipe_down_p4_ = nullptr;
    mutable ncnn::Pipeline* pipe_up_ = nullptr;
    mutable ncnn::Pipeline* pipe_up_p4_ = nullptr;
    mutable bool pipe_bf16_ = false;
    mutable bool pipe_fp16_ = false;
    bool ensure_pipelines(const ncnn::Option& opt) const;
#endif
};

// Thread-local active RefRowLoRA scope used during Transformer::predict / predict_packed.
// Bridges cleanly to qwenimage::QuantGemmRowPatchHook so QuantGemm stays decoupled from H3 LoRA types.
struct ActiveRefRowLoRA
{
    const RefRowLoRA* lora = nullptr;
    int ref_start = 0;
    int ref_count = 0;

    ActiveRefRowLoRA(const RefRowLoRA* l, int start, int count);
    ~ActiveRefRowLoRA();

    static const ActiveRefRowLoRA* current();

private:
    const ActiveRefRowLoRA* prev_ = nullptr;
#if NCNN_VULKAN
    qwenimage::QuantGemmRowPatchHook gemm_hook_;
#endif
};
} // namespace h3
