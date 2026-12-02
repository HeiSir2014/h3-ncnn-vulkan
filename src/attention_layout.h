// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ncnn
{
class Net;
class Option;
class VkCompute;
class VkMat;
class VulkanDevice;
}
namespace h3
{
struct AttentionKernels;
void create_attention_layout(AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::Option& opt);
bool register_attention_layout(ncnn::Net& net, AttentionKernels* kernels);
bool store_attention_rows(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::VkMat& input,
    int first, int rows, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt);
}
