// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "models.h"

#include <functional>
#include <string>

namespace h3
{
using WriteFrame = std::function<bool(std::string&, const ncnn::Mat&)>;

bool decode_video(std::string& error, H3ModelSet& models, ncnn::Mat& video, const WriteFrame& write_frame,
    const std::function<void()>& on_loaded = {});

// Per-GOP progressive streaming Video VAE decoder (stateless across chunks except `previous` blend clip).
class StreamingVideoVae
{
public:
    bool init(std::string& error, H3ModelSet& models, int latent_w, int latent_h, int total_latents);
    bool decode_ready(std::string& error, const ncnn::Mat& video_patch, int video_start, int committed_latents,
        const WriteFrame& write_frame, const std::string& preview_dir = "");
    bool active() const { return net_ != nullptr; }
    bool complete() const { return net_ != nullptr && next_chunk_ >= total_chunks_; }
    int decoded_frames() const { return decoded_frames_; }
    int next_chunk() const { return next_chunk_; }
    int total_chunks() const { return total_chunks_; }

private:
    const ncnn::Net* net_ = nullptr;
    ReusableWorkspacePtr workspace_ { nullptr, destroy_reusable_workspace };
    int latent_w_ = 0, latent_h_ = 0, total_latents_ = 0;
    int width_ = 0, height_ = 0;
    int total_chunks_ = 0, next_chunk_ = 0, decoded_frames_ = 0;
    double gpu_s_ = 0.0, enc_s_ = 0.0;
    ncnn::Mat previous_;
    ncnn::Mat frame_;
};
}
