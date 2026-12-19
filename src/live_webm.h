// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vpx_video.h"

#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3
{
// Zero-FFmpeg, zero-lag fragmented WebM Cluster writer for live MSE streaming.
// Writes an EBML Init Segment (unknown-size Segment + Info + V_VP9 Track) on open(),
// then emits a complete, known-size, keyframe-aligned Cluster on every flush_cluster()
// and atomically updates <path>.meta.json with committedBytes so concurrent HTTP/MSE
// readers never observe partial clusters or stale bytes.
class LiveWebmWriter
{
public:
    ~LiveWebmWriter();

    int open(const std::filesystem::path& path, int width, int height);
    int write_frame(const ncnn::Mat& rgb);
    int flush_cluster();
    int finish();

    bool is_open() const { return file_ != nullptr; }
    uint64_t committed_bytes() const { return committed_bytes_; }
    int written_frames() const { return written_frames_; }
    int clusters() const { return clusters_; }

private:
    bool write_bytes(const void* data, size_t size);
    void write_meta(bool completed);

    std::filesystem::path path_;
    std::filesystem::path meta_path_;
    std::FILE* file_ = nullptr;
    VpxVideoEncoder encoder_;
    int width_ = 0;
    int height_ = 0;
    int written_frames_ = 0;
    int cluster_frames_ = 0;
    int clusters_ = 0;
    uint64_t cluster_start_ms_ = 0;
    uint64_t committed_bytes_ = 0;
    std::vector<uint8_t> cluster_blocks_;
};
}
