// SPDX-License-Identifier: Apache-2.0
#include "attention_layout.h"
#include "attention_tiles.h"
#include "h3attention_layout_shader.h"
#include "h3_config.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <climits>

namespace h3
{
void create_attention_layout(AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::Option& opt)
{
    const auto& limits = device->info.physicalDeviceProperties().limits;
    if ((!opt.use_bf16_storage && !opt.use_bf16_packed) || limits.maxComputeWorkGroupInvocations < 64
        || limits.maxComputeWorkGroupSize[0] < 16 || limits.maxComputeWorkGroupSize[1] < 4)
        return;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(attention_layout_shader, opt, spirv) || spirv.empty())
        return;

    for (unsigned permute = 0; permute < 2; permute++)
    {
        auto pipeline = std::make_unique<ncnn::Pipeline>(device);
        std::vector<ncnn::vk_specialization_type> specs(1);
        specs[0].u32 = permute;
        pipeline->set_local_size_xyz(16, 4, 1);
        if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
            || pipeline->local_size_x() != 16 || pipeline->local_size_y() != 4 || pipeline->local_size_z() != 1
            || pipeline->shader_info().binding_count != 3 || pipeline->shader_info().push_constant_count != 11)
            return;
        (permute ? kernels.permute : kernels.concat) = std::move(pipeline);
    }
}

namespace
{
bool layout_tensor(const ncnn::VkMat& x)
{
    return x.dims == 3 && x.n == 1 && (x.elempack == 1 || x.elempack == 4) && x.elemsize == size_t(2 * x.elempack)
        && x.w > 0 && x.h > 0 && x.c > 0 && x.cstep <= INT_MAX && !(x.cstep % 8);
}

bool layout_binding(ncnn::VkMat& x, uint32_t& base, const VkPhysicalDeviceLimits& limits)
{
    if (!x.data || !x.data->buffer || x.offset > x.data->capacity || x.data->offset > SIZE_MAX - x.offset
        || x.nstep > (x.data->capacity - x.offset) / x.elemsize)
        return false;
    const size_t prefix = (x.data->offset + x.offset) % limits.minStorageBufferOffsetAlignment;
    const size_t bytes = x.buffer_capacity();
    if (prefix % 16 || prefix > x.offset || prefix > limits.maxStorageBufferRange || bytes > limits.maxStorageBufferRange - prefix)
        return false;
    base = uint32_t(prefix / 16);
    x.offset -= prefix;
    x.nstep += prefix / x.elemsize;
    return true;
}

int write_layout(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, bool permute, const ncnn::VkMat& a,
    const ncnn::VkMat& b, int first_row, int rows, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    out.create(kDiTHeadWidth, rows, kDiTHeads, size_t(2), 1, opt.blob_vkallocator);
    if (out.empty())
        return -100;
    const auto& limits = device->info.physicalDeviceProperties().limits;
    ncnn::VkMat dispatch;
    dispatch.w = kDiTHeadWidth / 8;
    dispatch.c = permute ? kDiTHeads : kDiTHeads / 4;

    std::vector<ncnn::VkMat> bindings = { a, b, out };
    std::vector<ncnn::vk_constant_type> constants(11);
    constants[0].u32 = rows;
    constants[1].u32 = a.w;
    constants[2].u32 = uint32_t(a.cstep);
    constants[3].u32 = uint32_t(b.cstep);
    constants[4].u32 = uint32_t(out.cstep);
    constants[5].u32 = a.elempack;
    constants[6].u32 = b.elempack;
    for (size_t i = 0; i < bindings.size(); i++)
        if (!layout_binding(bindings[i], constants[7 + i].u32, limits))
            return -1;
    if (first_row)
        constants[7].u32 += uint32_t(size_t(first_row) * a.w * a.elempack / 8);
    const int grid_rows = permute ? a.c : rows;
    const int max_rows = int(std::min<uint64_t>(uint64_t(limits.maxComputeWorkGroupCount[1]) * 4, INT_MAX));
    for (int y = 0; y < grid_rows; y += dispatch.h)
    {
        dispatch.h = std::min(grid_rows - y, max_rows);
        constants[10].u32 = y;
        cmd.record_pipeline((permute ? kernels.permute : kernels.concat).get(), bindings, constants, dispatch);
    }
    return 0;
}

class AttentionLayout : public ncnn::Layer
{
public:
    explicit AttentionLayout(AttentionKernels* kernels) : kernels_(kernels)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        permute_ = pd.get(1, 0) != 0;
        return pd.get(0, -1) == 2 && kernels_ && kernels_->permute && kernels_->concat ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.size() != size_t(permute_ ? 1 : 2) || out.size() != 1 || !layout_tensor(in[0]))
            return -1;
        const auto& a = in[0];
        const auto& b = permute_ ? a : in[1];
        const int rows = permute_ ? a.c * a.elempack : a.h;
        if (permute_ ? a.w != kDiTHeadWidth || a.h != kDiTHeads
                     : !layout_tensor(b) || a.w != 96 || b.w != 32
                         || a.c * a.elempack != kDiTHeads || b.c * b.elempack != kDiTHeads || b.h != rows)
            return -1;
        return write_layout(*kernels_, vkdev, permute_, a, b, 0, rows, out[0], cmd, opt);
    }

private:
    AttentionKernels* kernels_;
    bool permute_ = false;
};

ncnn::Layer* create_layout(void* kernels)
{
    return new AttentionLayout(static_cast<AttentionKernels*>(kernels));
}
}

bool store_attention_rows(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::VkMat& input,
    int first, int rows, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    return layout_tensor(input) && input.w == kDiTHeadWidth && input.c * input.elempack == kDiTHeads
        && first >= 0 && rows > 0 && first <= input.h - rows
        && write_layout(kernels, device, false, input, input, first, rows, out, cmd, opt) == 0;
}

bool register_attention_layout(ncnn::Net& net, AttentionKernels* kernels)
{
    return net.register_custom_layer("H3AttentionLayout", create_layout, nullptr, kernels) == 0;
}
}
