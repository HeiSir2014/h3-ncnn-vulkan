// SPDX-License-Identifier: Apache-2.0
#include "transformer_tiles.h"
#include "attention_layout.h"
#include "attention_tiles.h"
#include "headgroup_attention.h"
#include "h3_adaln.h"
#include "h3_quant_ffn.h"
#include "h3ffn.h"

#include <blob.h>
#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>

#include <algorithm>

namespace h3
{
namespace
{
// Retain the allocation and expose only this aligned range to Vulkan.
ncnn::VkMat row_view(const ncnn::VkMat& matrix, int first, int rows)
{
    ncnn::VkMat view = matrix;
    view.offset += size_t(first / matrix.elempack) * matrix.w * matrix.elemsize;
    view.h = rows / matrix.elempack;
    view.cstep = ncnn::alignSize(size_t(view.w) * view.h * view.elemsize, 16) / view.elemsize;
    view.nstep = view.cstep;
    return view;
}

class TransformerTiles : public ncnn::Layer
{
public:
    explicit TransformerTiles(ncnn::Net* net)
        : net_(net)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int create_pipeline(const ncnn::Option&) override
    {
        const auto& blobs = net_->blobs();
        const auto find_blob = [&](const std::string& port)
        {
            for (size_t i = 0; i < blobs.size(); i++)
                if (blobs[i].name == port)
                    return static_cast<int>(i);
            return -1;
        };
        inputs_.resize(bottoms.size());
        for (size_t i = 0; i < inputs_.size(); i++)
        {
            inputs_[i] = find_blob(tile_input_name(name, i));
            if (inputs_[i] < 0)
                return -1;
        }
        outputs_.resize(tops.size());
        for (size_t i = 0; i < outputs_.size(); i++)
        {
            outputs_[i] = find_blob(tile_output_name(name, i));
            if (outputs_[i] < 0)
                return -1;
        }
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.empty() || in[0].dims != 2 || in[0].n != 1 || in[0].empty())
            return -1;
        const int rows = in[0].h * in[0].elempack;
        const int pack = rows % 4 == 0 ? 4 : 1;
        for (int first = 0; first < rows;)
        {
            const int count = std::min(kTransformerTileRows, rows - first);
            auto ex = net_->create_extractor();
            ex.set_blob_vkallocator(opt.blob_vkallocator);
            ex.set_workspace_vkallocator(opt.workspace_vkallocator);
            ex.set_staging_vkallocator(opt.staging_vkallocator);
            for (size_t i = 0; i < in.size(); i++)
                if (ex.input(inputs_[i], i == 0 ? row_view(in[i], first, count) : in[i]) != 0)
                    return -1;
            for (size_t i = 0; i < out.size(); i++)
            {
                ncnn::VkMat tile;
                if (ex.extract(outputs_[i], tile, cmd) != 0 || tile.dims != 2 || tile.h * tile.elempack != count)
                    return -1;
                if (count == rows)
                {
                    out[i] = tile;
                    continue;
                }
                if (first == 0)
                    out[i].create(
                        tile.w, rows / pack, tile.elemsize / tile.elempack * pack, pack, opt.blob_vkallocator);
                if (out[i].empty())
                    return -100;
                if (tile.elempack != pack)
                {
                    ncnn::VkMat converted;
                    vkdev->convert_packing(tile, converted, pack, cmd, opt);
                    if (converted.empty())
                        return -100;
                    tile = converted;
                }
                auto dest = row_view(out[i], first, count);
                cmd.record_clone(tile, dest, opt);
                if (dest.data != out[i].data)
                    return -100;
            }
            first += count;
        }
        return 0;
    }

private:
    ncnn::Net* net_;
    std::vector<int> inputs_, outputs_;
};

ncnn::Layer* create_tiles(void* net)
{
    return new TransformerTiles(static_cast<ncnn::Net*>(net));
}
}

bool register_transformer_tiles(ncnn::Net& net, AttentionKernels* kernels)
{
    return register_h3ffn(net) && register_attention_tiles(net, kernels) && register_attention_layout(net, kernels)
        && register_headgroup_attention(net, kernels) && register_h3_adaln(net) && register_h3_quant_ffn(net)
        && net.register_custom_layer("H3TransformerTiles", create_tiles, nullptr, &net) == 0;
}
}
