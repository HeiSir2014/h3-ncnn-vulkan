// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace h3
{
int video_latent_frames(int frames);
int audio_latent_frames(int frames);

class GaussianNoise
{
public:
    explicit GaussianNoise(uint64_t seed);
    void fill(float* values, size_t count);

private:
    std::mt19937 generator_;
};

enum class Sampler
{
    Euler,
    ResMultistep,
    Lcm
};

float pinned_video_timestep(float prefix_noise_aug, float sigma_v);
std::vector<float> modulation_times(float video, float audio, bool reference_video, bool reference_audio,
    float pin_video_time = -1.f);
std::vector<float> sigma_schedule(int steps, float shift);
std::vector<float> simple_sigma_schedule(int steps, float shift);
std::vector<float> pi_sigma_schedule(int steps, float shift, int adapter_steps, bool v15 = false);
void euler_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next);
void res_multistep_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next,
    float sigma_prev, std::vector<float>& old_denoised);
void lcm_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next, GaussianNoise& noise);
}
