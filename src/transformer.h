// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "models.h"

#include <array>

namespace h3
{
constexpr int kVideoTag = 0;
constexpr int kTextTag = 1;
constexpr int kAudioTag = 2;
class ModulationBank;
class RefRowLoRA;
struct Condition;

struct TransformerLayout
{
    std::vector<std::array<double, 3>> positions;
    std::vector<int> tags;
    int text_rows = 0;
    int condition_video_rows = 0;
    int video_rows = 0;
    int condition_audio_rows = 0;
    int frame_tokens = 0;
};

TransformerLayout make_transformer_layout(std::vector<int> tags, const std::vector<Condition>& conditions, int width,
    int height, int frames, int audio_frames, bool reference);
void patchify_video(const ncnn::Mat& video, ncnn::Mat& rows, int start);
ncnn::Mat unpatchify_video(const ncnn::Mat& rows, int start, int width, int height, int frames);

class Transformer
{
public:
    Transformer(H3ModelSet& models, Component component, const TransformerLayout& layout, ModulationBank& bank,
        int sparse_window = 0, const RefRowLoRA* ref_lora = nullptr, float spark_topk = 0.f);
    bool predict(std::string& error, const ncnn::Mat& video, const ncnn::Mat& audio, const ncnn::Mat& text, int step,
        float video_time, float audio_time, ncnn::Mat& video_velocity, ncnn::Mat& audio_velocity,
        ncnn::Mat* final_hidden = nullptr, int pin_video_rows = 0, int pin_audio_frames = 0,
        bool bank_has_pin = false, float pin_video_time = -1.f);
    bool predict_packed(std::string& error, const TransformerLayout& packed_layout, const ncnn::Mat& video,
        const ncnn::Mat& audio, const ncnn::Mat& text, int step, float video_time, float audio_time,
        ncnn::Mat& video_velocity, ncnn::Mat& audio_velocity, int pin_video_rows = 0, int pin_audio_frames = 0,
        bool bank_has_pin = false, float pin_video_time = -1.f);
    const TransformerLayout& layout() const { return layout_; }

private:
    H3ModelSet& models_;
    Component component_;
    ModulationBank& bank_;
    const TransformerLayout& layout_;
    int sparse_window_ = 0;
    float spark_topk_ = 0.f;
    const RefRowLoRA* ref_lora_ = nullptr;
    ncnn::Mat cos_;
    ncnn::Mat sin_;
};
}
