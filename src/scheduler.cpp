// SPDX-License-Identifier: Apache-2.0
#include "scheduler.h"
#include "h3_config.h"

#include <algorithm>
#include <cmath>

namespace h3
{
int video_latent_frames(int frames)
{
    return (frames - kVaeTailFrames) / kVaeClipFrames * kVaeClipLatents + kVaeTailLatents;
}

int audio_latent_frames(int frames)
{
    constexpr int denominator = kVideoFps * kAudioHop;
    return (frames * kAudioSampleRate + denominator / 2) / denominator;
}

GaussianNoise::GaussianNoise(uint64_t seed)
    : generator_(static_cast<uint32_t>(seed))
{
}

void GaussianNoise::fill(float* values, size_t count)
{
    // Match the reference CPU generator's uniform draws and 8-pair Box-Muller layout.
    const auto uniform = [this]() { return (generator_() & 0xffffffu) * (1.f / 16777216.f); };
    const auto transform = [](float* data)
    {
        for (int i = 0; i < 8; i++)
        {
            const float radius = std::sqrt(-2.f * std::log(1.f - data[i]));
            const float angle = 6.28318530717958647692f * data[i + 8];
            data[i] = radius * std::cos(angle);
            data[i + 8] = radius * std::sin(angle);
        }
    };
    // H3's smallest latent tensor has at least 24 values.
    for (size_t i = 0; i < count; i++)
        values[i] = uniform();
    for (size_t i = 0; i + 16 <= count; i += 16)
        transform(values + i);
    if (count % 16 != 0)
    {
        float* tail = values + count - 16;
        for (int i = 0; i < 16; i++)
            tail[i] = uniform();
        transform(tail);
    }
}

float pinned_video_timestep(float prefix_noise_aug, float sigma_v)
{
    const float sv = std::max(sigma_v, 1e-6f);
    const float t_v = 1.f - sv;
    if (!(prefix_noise_aug > 0.f))
        return std::max(t_v, kConditionTime);
    const float sigma_pin = std::min(prefix_noise_aug, sv);
    return std::max(t_v, std::min(kConditionTime, 1.f - sigma_pin));
}

std::vector<float> modulation_times(float video, float audio, bool reference_video, bool reference_audio,
    float pin_video_time)
{
    std::vector<float> times = { video, audio };
    if (reference_video)
        times.push_back(std::max(video, kConditionTime));
    if (pin_video_time >= 0.f)
        times.push_back(pin_video_time);
    if (reference_audio)
        times.push_back(1.f);
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    return times;
}

std::vector<float> sigma_schedule(int steps, float shift)
{
    std::vector<float> sigmas(steps);
    const float step = -1.f / (steps - 1);
    for (int i = 0; i < steps; i++)
    {
        const float base = i < steps / 2 ? std::fma(step, (float)i, 1.f) : -step * (steps - 1 - i);
        sigmas[i] = shift * base / (1.f + (shift - 1.f) * base);
    }
    return sigmas;
}

std::vector<float> simple_sigma_schedule(int steps, float shift)
{
    constexpr int training_steps = 1000;
    std::vector<float> sigmas(steps);
    for (int i = 0; i < steps - 1; i++)
    {
        const float base = (training_steps - (i * training_steps) / (steps - 1)) / float(training_steps);
        sigmas[i] = shift * base / (1.f + (shift - 1.f) * base);
    }
    return sigmas;
}

std::vector<float> pi_sigma_schedule(int steps, float shift, int adapter_steps, bool v15)
{
    const float maximum = v15 ? 1.0f : (adapter_steps == 2 ? 0.93f : 0.96f);
    const float final_scale = v15 ? 0.5f : 0.6f;
    const float stride = maximum / (steps - 2 + final_scale);
    std::vector<float> sigmas(steps);
    for (int i = 0; i < steps - 1; i++)
    {
        const float base = std::fma(-stride, float(i), maximum);
        sigmas[i] = shift * base / (1.f + (shift - 1.f) * base);
    }
    return sigmas;
}

void euler_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next)
{
    const float ratio = sigma_next / sigma;
    const float sigma_from_timestep = 1.f - (1.f - sigma);
    for (size_t i = 0; i < count; i++)
    {
        const float denoised = samples[i] + sigma_from_timestep * velocity[i];
        samples[i] = ratio * samples[i] + (1.f - ratio) * denoised;
    }
}

void res_multistep_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next,
    float sigma_prev, std::vector<float>& old_denoised)
{
    const float sigma_from_timestep = 1.f - (1.f - sigma);
    if (old_denoised.size() != count || sigma_next <= 0.f || sigma_prev <= 0.f)
    {
        const float ratio = sigma_next / sigma;
        if (sigma_next > 0.f)
            old_denoised.resize(count);
        for (size_t i = 0; i < count; i++)
        {
            const float denoised = samples[i] + sigma_from_timestep * velocity[i];
            samples[i] = ratio * samples[i] + (1.f - ratio) * denoised;
            if (sigma_next > 0.f)
                old_denoised[i] = denoised;
        }
        return;
    }

    // Second-order deterministic exponential integrator (eta=0), matching ComfyUI sample_res_multistep.
    const double t = -std::log(double(sigma));
    const double t_next = -std::log(double(sigma_next));
    const double t_prev = -std::log(double(sigma_prev));
    const double h = t_next - t;
    const double c2 = (t_prev - t) / h;
    const double phi1 = std::expm1(-h) / (-h);
    const double phi2 = (phi1 - 1.0) / (-h);
    const double b2_d = (std::isfinite(phi2 / c2) ? (phi2 / c2) : 0.0);
    const double b1_d = (std::isfinite(phi1 - b2_d) ? (phi1 - b2_d) : 0.0);
    const float exp_neg_h = static_cast<float>(std::exp(-h));
    const float hb1 = static_cast<float>(h * b1_d);
    const float hb2 = static_cast<float>(h * b2_d);

    for (size_t i = 0; i < count; i++)
    {
        const float denoised = samples[i] + sigma_from_timestep * velocity[i];
        const float prev = old_denoised[i];
        samples[i] = exp_neg_h * samples[i] + hb1 * denoised + hb2 * prev;
        old_denoised[i] = denoised;
    }
}

void lcm_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next, GaussianNoise& noise)
{
    const float sigma_from_timestep = 1.f - (1.f - sigma);
    if (sigma_next <= 0.f)
    {
        for (size_t i = 0; i < count; i++)
            samples[i] = samples[i] + sigma_from_timestep * velocity[i];
        return;
    }
    const float keep = 1.f - sigma_next;
    // Generate Gaussian noise in fixed-size chunks (multiple of 16 for Box-Muller alignment).
    float eps[4096];
    for (size_t base = 0; base < count; base += 4096)
    {
        const size_t n = std::min<size_t>(4096, count - base);
        noise.fill(eps, n);
        for (size_t j = 0; j < n; j++)
        {
            const float denoised = samples[base + j] + sigma_from_timestep * velocity[base + j];
            samples[base + j] = keep * denoised + sigma_next * eps[j];
        }
    }
}
}
