// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#pragma once

#include "layer.h"
#include "net.h"

#include <string>

namespace qwenimage {

#if NCNN_VULKAN
// Generic thread-local post-GEMM row-range patch hook (keeps QuantGemm decoupled from model-specific LoRA adapters).
struct QuantGemmRowPatchHook
{
    using HasLayerFn = bool (*)(void* ctx, const std::string& layer_name);
    using ApplyVkFn = int (*)(void* ctx, const std::string& layer_name, const ncnn::VkMat& bottom, ncnn::VkMat& top,
        int M_total, int row_start, int row_count, int n_offset, int n_count,
        ncnn::VkCompute& cmd, const ncnn::Option& opt);

    HasLayerFn has_layer = nullptr;
    ApplyVkFn apply_vk = nullptr;
    void* ctx = nullptr;
    int row_start = 0;
    int row_count = 0;

    QuantGemmRowPatchHook(HasLayerFn has_fn, ApplyVkFn apply_fn, void* c, int start, int count);
    ~QuantGemmRowPatchHook();

    bool active() const { return apply_vk != nullptr && ctx != nullptr && row_count > 0; }
    bool targets(const std::string& layer_name) const
    {
        return active() && (!has_layer || has_layer(ctx, layer_name));
    }

    static const QuantGemmRowPatchHook* current();

private:
    const QuantGemmRowPatchHook* prev_ = nullptr;
};
#endif

class QuantGemm : public ncnn::Layer
{
public:
    QuantGemm();

    int load_param(const ncnn::ParamDict& pd) override;
    int load_model(const ncnn::ModelBin& mb) override;
    int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const override;

#if NCNN_VULKAN
    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;
    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override;
    int forward(const ncnn::VkMat& bottom_blob, ncnn::VkMat& top_blob, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;
    bool supports_headgroup_slice() const
    {
        if (const auto* hook = QuantGemmRowPatchHook::current(); hook && hook->active())
            return false; // Route q/k/v through QuantGemm::forward() so row-patch hooks apply to all projections.
        return use_w4a8_int8_ || use_w8a8_int8_;
    }
    bool supports_quant_ffn() const { return use_w4a8_int8_ || use_w8a8_int8_; }
    bool has_smooth() const { return has_smooth_; }
    const ncnn::VkMat& smooth_inv_s_vk() const { return smooth_inv_s_vk_; }
    int output_width() const { return N_; }
    int input_width() const { return K_; }
    bool is_unit_smooth() const { return unit_smooth_; }
    bool shares_smooth_with(const QuantGemm& other) const;
    struct RetainedWeights
    {
        ncnn::VkMat qdata;
        ncnn::VkMat scales;
        ncnn::VkMat sub_scales;
        ncnn::VkMat smooth_inv_s;
    };

    int retain_weights(RetainedWeights& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
    int quantize_activation(const ncnn::VkMat& bottom_blob, ncnn::VkMat& act_i8, ncnn::VkMat& act_scale,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
    int forward_slice_quantized(const ncnn::VkMat& act_i8, const ncnn::VkMat& act_scale, ncnn::VkMat& top_blob,
        int M, int elempack, int n_offset, int n_count, ncnn::VkCompute& cmd, const ncnn::Option& opt,
        const RetainedWeights* rw = nullptr) const;
    int forward_row_slice_quantized(const ncnn::VkMat& act_i8, const ncnn::VkMat& act_scale, ncnn::VkMat& top_blob,
        int count, int elempack, int a_m_offset, int out_m_offset, ncnn::VkCompute& cmd, const ncnn::Option& opt,
        const RetainedWeights* rw = nullptr) const;
#endif

private:
    int qtype_;
    int N_;
    int K_;
    int group_size_;

    ncnn::Mat qdata_;
    ncnn::Mat scales_;
    ncnn::Mat sub_scales_;
    ncnn::Mat smooth_inv_s_;
    bool unit_smooth_ = true;
    uint64_t smooth_hash_ = 0;

#if NCNN_VULKAN
    ncnn::VkMat qdata_vk_;
    ncnn::VkMat scales_vk_;
    ncnn::VkMat sub_scales_vk_;
    ncnn::VkMat smooth_inv_s_vk_;
    ncnn::VkMat calib_max_vk_;
    ncnn::Pipeline* pipeline_;
    ncnn::Pipeline* pipeline_pack4_;
    ncnn::Pipeline* pipeline_bm128_;
    ncnn::Pipeline* pipeline_bm128_pack4_;
    ncnn::Pipeline* pipeline_quant_act_;
    ncnn::Pipeline* pipeline_quant_act_pack4_;
    ncnn::Pipeline* pipeline_calib_;
    ncnn::Pipeline* pipeline_calib_pack4_;
    bool use_coopmat_;
    bool use_w8a8_int8_;
    bool use_w4a8_int8_;
    bool has_smooth_;
    bool calib_enabled_;
#endif
};

void register_quant_gemm_layer(ncnn::Net& net);

} // namespace qwenimage
