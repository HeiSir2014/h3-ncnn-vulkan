// Weight-only quantized Gemm custom layer (Q8_0 / Q4_1, group_size=32) for ncnn Vulkan.

#pragma once

#include "layer.h"
#include "net.h"
#include "ref_lora.h"

namespace qwenimage {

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
        if (const auto* rl = h3::ActiveRefRowLoRA::current(); rl && rl->lora && rl->ref_count > 0)
            return false; // Route q/k/v through QuantGemm::forward() so RefRowLoRA applies identically to all 6 projections.
        return use_w4a8_int8_ || use_w8a8_int8_;
    }
    int output_width() const { return N_; }
    int input_width() const { return K_; }
    int quantize_activation(const ncnn::VkMat& bottom_blob, ncnn::VkMat& act_i8, ncnn::VkMat& act_scale,
        ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
    int forward_slice_quantized(const ncnn::VkMat& act_i8, const ncnn::VkMat& act_scale, ncnn::VkMat& top_blob,
        int M, int elempack, int n_offset, int n_count, ncnn::VkCompute& cmd, const ncnn::Option& opt) const;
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

#if NCNN_VULKAN
    ncnn::VkMat qdata_vk_;
    ncnn::VkMat scales_vk_;
    ncnn::VkMat sub_scales_vk_;
    ncnn::VkMat smooth_inv_s_vk_;
    ncnn::VkMat calib_max_vk_;
    ncnn::Pipeline* pipeline_;
    ncnn::Pipeline* pipeline_pack4_;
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
#if NCNN_VULKAN
void clear_quant_gemm_pipeline_cache();
#endif

} // namespace qwenimage
