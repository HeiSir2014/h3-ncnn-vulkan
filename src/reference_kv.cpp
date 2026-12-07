// SPDX-License-Identifier: Apache-2.0
#include "reference_kv.h"
#include "attention_layout.h"
#include "attention_tiles.h"

#include <command.h>
#include <layer.h>
#include <net.h>
#include <paramdict.h>

#include <algorithm>
#include <cstdio>
#include <limits>

namespace h3
{
namespace
{
class CacheLayer : public ncnn::Layer
{
public:
    explicit CacheLayer(ReferenceKVCache* cache)
        : cache_(cache)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& params) override
    {
        index_ = params.get(0, -1);
        return index_ >= 0 && index_ < kDiTBlocks ? 0 : -1;
    }

    int create_pipeline(const ncnn::Option& options) override
    {
        crop_.reset(ncnn::create_layer_vulkan("Crop"));
        concat_.reset(ncnn::create_layer_vulkan("Concat"));
        if (!crop_ || !concat_)
            return -1;
        crop_->vkdev = vkdev;
        concat_->vkdev = vkdev;
        ncnn::ParamDict crop_params;
        crop_params.set(3, kDiTHeadWidth);
        crop_params.set(4, -233);
        crop_params.set(5, kDiTHeads);
        ncnn::ParamDict concat_params;
        concat_params.set(0, 1);
        if (crop_->load_param(crop_params) || concat_->load_param(concat_params)
            || crop_->create_pipeline(options) || concat_->create_pipeline(options))
            return -1;
        return 0;
    }

    int destroy_pipeline(const ncnn::Option& options) override
    {
        if (crop_)
            crop_->destroy_pipeline(options);
        if (concat_)
            concat_->destroy_pipeline(options);
        crop_.reset();
        concat_.reset();
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.size() != 2 || out.size() != 2)
            return -1;
        ReferenceKVInputs kv;
        const int ret = cache_->prepare(index_, in[0], in[1], kv, *crop_, cmd, opt);
        if (ret != 0)
            return ret;
        return materialize_reference_kv(kv, out, *crop_, *concat_, cmd, opt);
    }

private:
    ReferenceKVCache* cache_;
    int index_ = -1;
    std::unique_ptr<ncnn::Layer> crop_;
    std::unique_ptr<ncnn::Layer> concat_;
};

ncnn::Layer* create_cache_layer(void* cache)
{
    return new CacheLayer(static_cast<ReferenceKVCache*>(cache));
}

bool slice_rows(ncnn::Layer& crop, const ncnn::VkMat& source, int start, int count, ncnn::VkMat& target,
    ncnn::VkCompute& command, const ncnn::Option& options)
{
    ncnn::ParamDict params;
    params.set(1, start);
    params.set(3, kDiTHeadWidth);
    params.set(4, count);
    params.set(5, kDiTHeads);
    return crop.load_param(params) == 0 && crop.forward(source, target, command, options) == 0 && !target.empty();
}

bool capture_rows(ncnn::Layer& crop, const ncnn::VkMat& source, int start, int count, ncnn::VkMat& target,
    bool pack_reference, const AttentionKernels* layout, ncnn::VkCompute& command, const ncnn::Option& options)
{
    if (source.elempack == 1 && layout && layout->pack_keys_values())
        return store_attention_rows(*layout, crop.vkdev, source, start, count, target, command, options);

    if (!pack_reference)
        return slice_rows(crop, source, start, count, target, command, options);

    auto scratch = options;
    scratch.blob_vkallocator = options.workspace_vkallocator;
    ncnn::VkMat rows;
    if (!slice_rows(crop, source, start, count, rows, command, scratch))
        return false;
    crop.vkdev->convert_packing(rows, target, 1, command, options);
    return !target.empty();
}
}

ReferenceKVCache::ReferenceKVCache(int mode, uint64_t limit)
    : mode_(mode)
    , limit_(limit)
{
}

bool ReferenceKVCache::register_layer(ncnn::Net& net)
{
    return net.register_custom_layer("H3ReferenceKV", create_cache_layer, nullptr, this) == 0;
}

bool ReferenceKVCache::begin(std::string& error, const ncnn::VulkanDevice* device, int step, int prefix_rows,
    int active_video, int cached_audio, int active_audio)
{
    const int refresh_step = mode_ == 3 ? 0 : step - step % 2;
    reuse_ = step != refresh_step;
    const bool complete = ready_;
    ready_ = false;
    visited_ = -1;
    const std::array<int, 4> shape = { prefix_rows, active_video, cached_audio, active_audio };
    if (step < 0 || prefix_rows <= 0 || active_video <= 0 || active_audio <= 0 || cached_audio < 0
        || int64_t(prefix_rows) + active_video + cached_audio + active_audio > std::numeric_limits<int>::max()
        || int64_t(active_video) + active_audio + 3 > std::numeric_limits<int>::max()
        || (reuse_ && (!complete || refreshed_ != refresh_step || shape != shape_)))
    {
        error = "rough K/V cache shape or refresh step mismatch";
        return false;
    }
    if (!reuse_)
    {
        const uint64_t payload = uint64_t(prefix_rows + cached_audio) * kDiTBlocks * (2 * kDiTHeads * kDiTHeadWidth * 2);
        if (payload > limit_)
        {
            error = "rough K/V needs at least " + std::to_string((payload + kMiB - 1) / kMiB)
                + " MiB. Increase --kv-cache-mib or use --rough-mode 0";
            return false;
        }
        entries_ = {};
        bytes_ = 0;
        if (!allocator_)
            allocator_ = std::make_unique<ncnn::VkBlobAllocator>(device);
        shape_ = shape;
        refreshed_ = step;
    }
    visited_ = 0;
    const int active_rows = active_video + active_audio;
    const int total = prefix_rows + active_rows + cached_audio;
    std::fprintf(stderr, "rough K/V step %d %s, computed rows %d/%d\n", step + 1, reuse_ ? "reuse" : "refresh",
        reuse_ ? active_rows : total, total);
    return true;
}

void ReferenceKVCache::clear()
{
    entries_ = {};
    allocator_.reset();
    visited_ = -1;
    bytes_ = 0;
    ready_ = false;
}

bool ReferenceKVCache::finish(std::string& error)
{
    if (visited_ != kDiTBlocks)
    {
        visited_ = -1;
        ready_ = false;
        error = "rough K/V graph did not visit all transformer blocks";
        return false;
    }
    visited_ = -1;
    ready_ = true;
    if (!reuse_)
        std::fprintf(stderr, "rough K/V reserved %.1f MiB of tensor buffers\n", (double)bytes_ / kMiB);
    return true;
}

int ReferenceKVRows::spans(std::array<ReferenceKVSpan, 4>& spans) const
{
    const int64_t active = int64_t(video) + audio;
    if (prefix < 0 || video < 0 || cached_audio < 0 || audio < 0 || active <= 0
        || int64_t(prefix) + active + cached_audio > std::numeric_limits<int>::max()
        || (cached_audio && (!prefix || !video || !audio)))
        return 0;
    int count = 0;
    if (prefix)
        spans[count++] = { ReferenceKVSource::Prefix, 0, prefix };
    if (cached_audio)
    {
        spans[count++] = { ReferenceKVSource::Active, 0, video };
        spans[count++] = { ReferenceKVSource::Audio, 0, cached_audio };
        spans[count++] = { ReferenceKVSource::Active, video, audio };
    }
    else
        spans[count++] = { ReferenceKVSource::Active, 0, video + audio };
    return count;
}

int ReferenceKVCache::prepare(int index, const ncnn::VkMat& key, const ncnn::VkMat& value,
    ReferenceKVInputs& kv, ncnn::Layer& crop, ncnn::VkCompute& command, const ncnn::Option& options, bool pack_reference,
    const AttentionKernels* layout)
{
    if (index != visited_ || index < 0 || index >= kDiTBlocks || !allocator_)
    {
        visited_ = -1;
        return -1;
    }
    visited_ = -1;
    const auto [prefix, video, reference_audio, audio] = shape_;
    const int total = prefix + video + reference_audio + audio;
    const int rows = reuse_ ? query_rows(video + audio) : total;

    kv = {};
    kv.active = { key, value };
    auto& entry = entries_[index];
    for (int i = 0; i < 2; i++)
    {
        const auto& input = kv.active[i];
        if (input.empty() || input.dims != 3 || input.n != 1 || input.w != kDiTHeadWidth || input.h != rows
            || input.c * input.elempack != kDiTHeads || input.elembits() != 16)
            return -1;
        if (!reuse_)
        {
            auto store = options;
            store.blob_vkallocator = allocator_.get();
            if (!capture_rows(crop, input, 0, prefix, entry.prefix[i], pack_reference, layout, command, store)
                || (reference_audio && !capture_rows(crop, input, prefix + video, reference_audio,
                                           entry.reference_audio[i], pack_reference, layout, command, store)))
                return -100;
            bytes_ += entry.prefix[i].buffer_capacity();
            if (reference_audio)
                bytes_ += entry.reference_audio[i].buffer_capacity();
            if (bytes_ > limit_)
            {
                std::fprintf(stderr, "rough K/V buffers exceeded --kv-cache-mib after allocation\n");
                return -100;
            }
        }
        else if (entry.prefix[i].empty() || (reference_audio && entry.reference_audio[i].empty()))
            return -1;
    }
    if (reuse_)
    {
        kv.rows = { prefix, video, reference_audio, audio };
        kv.prefix = entry.prefix;
        kv.reference_audio = entry.reference_audio;
    }
    else
        kv.rows.video = total;
    visited_ = index + 1;
    return 0;
}

int materialize_reference_kv(const ReferenceKVInputs& kv, std::vector<ncnn::VkMat>& outputs,
    ncnn::Layer& crop, ncnn::Layer& concat, ncnn::VkCompute& command, const ncnn::Option& options)
{
    std::array<ReferenceKVSpan, 4> spans;
    const int count = kv.rows.spans(spans);
    if (!count || outputs.size() != 2)
        return -1;
    if (count == 1)
    {
        outputs[0] = kv.active[0];
        outputs[1] = kv.active[1];
        return 0;
    }

    for (int i = 0; i < 2; i++)
    {
        ncnn::VkMat active = kv.active[i];
        const int pack = std::max(active.elempack, kv.prefix[i].elempack);
        if (active.elempack != pack)
        {
            ncnn::VkMat packed;
            concat.vkdev->convert_packing(active, packed, pack, command, options);
            if (packed.empty())
                return -100;
            active = packed;
        }
        std::vector<ncnn::VkMat> parts(count);
        for (int j = 0; j < count; j++)
        {
            const auto& span = spans[j];
            if (span.source == ReferenceKVSource::Prefix)
                parts[j] = kv.prefix[i];
            else if (span.source == ReferenceKVSource::Audio)
                parts[j] = kv.reference_audio[i];
            else if (kv.rows.cached_audio)
            {
                if (!slice_rows(crop, active, span.first, span.rows, parts[j], command, options))
                    return -100;
            }
            else
            {
                // Concat reads h rows per head using the original channel stride.
                parts[j] = active;
                if (span.rows != active.h)
                {
                    parts[j].h = span.rows;
                    parts[j].nstep = (size_t(active.c) - 1) * active.cstep + size_t(span.rows) * active.w;
                }
            }
            if (parts[j].elempack != pack)
            {
                ncnn::VkMat packed;
                concat.vkdev->convert_packing(parts[j], packed, pack, command, options);
                if (packed.empty())
                    return -100;
                parts[j] = packed;
            }
        }
        std::vector<ncnn::VkMat> joined(1);
        if (concat.forward(parts, joined, command, options) || joined[0].empty())
            return -100;
        outputs[i] = joined[0];
    }
    return 0;
}
}
