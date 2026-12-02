// SPDX-License-Identifier: Apache-2.0
#include "attention_tiles.h"
#include "memory_budget.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <paramdict.h>

#include <algorithm>
#include <memory>

namespace h3
{
AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed)
{
    constexpr int max_rows = 1024;
    constexpr int group_heads = 8;
    // Flash streams K/V inside each workgroup. All query tiles can run in one dispatch.
    int rows = flash ? queries : std::min(queries, max_rows);
    // Unpack a group of Q/K/V heads once and reuse it across all query tiles.
    if (packed && (queries > max_rows || keys > max_rows))
        heads = std::min(group_heads, heads);
    if (!flash)
    {
        // The cross-attention pipeline allocates scores for every key in the tile.
        // Round up one row for ncnn's 16-byte channel alignment.
        const uint64_t score_budget = 128 * kMiB;
        const uint64_t row_bytes = (uint64_t(keys) * scalar_bytes + 15) / 16 * 16;
        const uint64_t head_rows = score_budget / row_bytes;
        if (uint64_t(rows) * heads > head_rows)
        {
            heads = static_cast<int>(std::clamp<uint64_t>(head_rows, 1, std::min(group_heads, heads)));
            if (packed)
                heads = std::max(4, heads / 4 * 4);
            rows = static_cast<int>(std::clamp<uint64_t>(head_rows / heads, 1, rows));
            if (rows >= 16)
                rows = rows / 16 * 16;
        }
    }
    return { rows, heads };
}

namespace
{
// Preserve the distance between heads and end the descriptor at the last visible row.
ncnn::VkMat attention_view(const ncnn::VkMat& tensor, int head, int heads, int row, int rows)
{
    ncnn::VkMat view = tensor;
    view.offset += (size_t(head / tensor.elempack) * tensor.cstep + size_t(row) * tensor.w) * tensor.elemsize;
    view.h = rows;
    view.c = heads / tensor.elempack;
    view.nstep = size_t(view.c - 1) * tensor.cstep + size_t(rows) * tensor.w;
    return view;
}

class AttentionTiles : public ncnn::Layer
{
public:
    AttentionTiles()
        : sdpa_(ncnn::create_layer_vulkan("SDPA"))
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& params) override
    {
        return sdpa_ ? sdpa_->load_param(params) : -1;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        sdpa_->vkdev = vkdev;
        const bool bf16 = opt.use_bf16_storage || opt.use_bf16_packed;
        flash_attention_ = flash_attention_output_limit(vkdev, bf16) >= kDiTHeadWidth;
        return sdpa_->create_pipeline(opt);
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        return sdpa_ ? sdpa_->destroy_pipeline(opt) : 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.size() != 3 || out.size() != 1)
            return -1;
        const auto& q = in[0];
        const auto& k = in[1];
        const auto& v = in[2];
        for (const auto& tensor : in)
            if (tensor.empty() || tensor.dims != 3 || tensor.n != 1 || tensor.h <= 0 || tensor.c <= 0)
                return -1;
        if (k.h != v.h)
            return -1;
        const int heads = q.c * q.elempack;
        const size_t scalar = q.elemsize / q.elempack;
        const bool packed = q.elempack != 1 || k.elempack != 1 || v.elempack != 1;
        AttentionTile tile { q.h, heads };
        if (q.w == kDiTHeadWidth && k.w == kDiTHeadWidth && v.w == kDiTHeadWidth && k.c * k.elempack == heads
            && v.c * v.elempack == heads && (q.elempack == 1 || q.elempack == 4) && (k.elempack == 1 || k.elempack == 4)
            && (v.elempack == 1 || v.elempack == 4))
            tile = attention_tile(q.h, k.h, heads, scalar, flash_attention_, packed);

        auto workspace = opt;
        workspace.blob_vkallocator = opt.workspace_vkallocator;
        auto unpack = [&](const ncnn::VkMat& src)
        {
            if (src.elempack == 1)
                return src;
            ncnn::VkMat result;
            vkdev->convert_packing(src, result, 1, cmd, workspace);
            return result;
        };

        if (tile.rows == q.h && tile.heads == heads)
        {
            std::vector<ncnn::VkMat> inputs(in.size());
            for (size_t i = 0; i < in.size(); i++)
            {
                inputs[i] = unpack(in[i]);
                if (inputs[i].empty())
                    return -100;
            }
            return sdpa_->forward(inputs, out, cmd, opt);
        }

        out[0].create(v.w, q.h, heads, scalar, opt.blob_vkallocator);
        if (out[0].empty())
            return -100;
        for (int head = 0; head < heads;)
        {
            const int count = std::min(tile.heads, heads - head);
            // Unpack complete head planes. The row views below keep their original stride.
            const auto queries = unpack(attention_view(q, head, count, 0, q.h));
            std::vector<ncnn::VkMat> inputs(3), output(1);
            inputs[1] = unpack(attention_view(k, head, count, 0, k.h));
            inputs[2] = unpack(attention_view(v, head, count, 0, v.h));
            if (queries.empty() || inputs[1].empty() || inputs[2].empty())
                return -100;
            for (int row = 0; row < q.h;)
            {
                const int rows = std::min(tile.rows, q.h - row);
                inputs[0] = attention_view(queries, 0, count, row, rows);
                // SDPA writes directly to the strided rows of the final output.
                output[0] = attention_view(out[0], head, count, row, rows);
                const int ret = sdpa_->forward(inputs, output, cmd, opt);
                if (ret != 0)
                    return ret;
                if (output[0].data != out[0].data)
                    return -100;
                row += rows;
                // Flash attention has no per-query scratch. Submit at group boundaries
                // to release the unpacked heads, or per query tile to recycle scores.
                const bool flush = row == q.h ? head + count < heads : !flash_attention_;
                if (flush && (cmd.submit_and_wait() || cmd.reset()))
                    return -1;
            }
            head += count;
        }
        return 0;
    }

private:
    std::unique_ptr<ncnn::Layer> sdpa_;
    bool flash_attention_ = false;
};

ncnn::Layer* create_attention_tiles(void*)
{
    return new AttentionTiles;
}
}

bool register_attention_tiles(ncnn::Net& net)
{
    return net.register_custom_layer("H3AttentionTiles", create_attention_tiles) == 0;
}
}
