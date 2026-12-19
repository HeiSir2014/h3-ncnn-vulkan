// SPDX-License-Identifier: Apache-2.0
#include "live_webm.h"
#include "h3_config.h"

#include <algorithm>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <share.h>
#endif

namespace h3
{
namespace
{
void append_be(std::vector<uint8_t>& out, uint64_t value, int bytes)
{
    for (int i = bytes - 1; i >= 0; --i)
        out.push_back(static_cast<uint8_t>((value >> (i * 8)) & 0xFF));
}

void append_id(std::vector<uint8_t>& out, uint32_t id)
{
    if (id > 0xFFFFFFu)
        append_be(out, id, 4);
    else if (id > 0xFFFFu)
        append_be(out, id, 3);
    else if (id > 0xFFu)
        append_be(out, id, 2);
    else
        append_be(out, id, 1);
}

void append_vint_size(std::vector<uint8_t>& out, uint64_t size)
{
    // EBML VINT length: avoid all-1s data bits (reserved for unknown size)
    int len = 1;
    while (len < 8)
    {
        const uint64_t max_val = (1ULL << (7 * len)) - 2ULL;
        if (size <= max_val)
            break;
        ++len;
    }
    const uint64_t marker = 1ULL << (7 * len);
    append_be(out, marker | size, len);
}

void append_uint_elem(std::vector<uint8_t>& out, uint32_t id, uint64_t value)
{
    int bytes = 1;
    while (bytes < 8 && (value >> (bytes * 8)) != 0)
        ++bytes;
    append_id(out, id);
    append_vint_size(out, bytes);
    append_be(out, value, bytes);
}

void append_str_elem(std::vector<uint8_t>& out, uint32_t id, const char* str)
{
    const size_t len = std::strlen(str);
    append_id(out, id);
    append_vint_size(out, len);
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(str), reinterpret_cast<const uint8_t*>(str) + len);
}

void append_master_elem(std::vector<uint8_t>& out, uint32_t id, const std::vector<uint8_t>& payload)
{
    append_id(out, id);
    append_vint_size(out, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
}
}

LiveWebmWriter::~LiveWebmWriter()
{
    if (file_)
    {
        flush_cluster();
        std::fclose(file_);
        file_ = nullptr;
        write_meta(true);
    }
}

bool LiveWebmWriter::write_bytes(const void* data, size_t size)
{
    if (!file_ || size == 0)
        return file_ != nullptr;
    if (std::fwrite(data, 1, size, file_) != size)
        return false;
    committed_bytes_ += size;
    return true;
}

void LiveWebmWriter::write_meta(bool completed)
{
    if (meta_path_.empty())
        return;
    std::filesystem::path tmp = meta_path_;
    tmp += ".tmp";
    std::FILE* mf = nullptr;
#ifdef _WIN32
    mf = _wfsopen(tmp.c_str(), L"wb", _SH_DENYNO);
#else
    mf = std::fopen(tmp.c_str(), "wb");
#endif
    if (!mf)
        return;
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf),
        "{\"width\":%d,\"height\":%d,\"fps\":%d,\"codec\":\"vp09.00.10.08\",\"frames\":%d,\"clusters\":%d,\"committedBytes\":%llu,\"completed\":%s}\n",
        width_, height_, kVideoFps, written_frames_, clusters_,
        static_cast<unsigned long long>(committed_bytes_),
        completed ? "true" : "false");
    if (n > 0)
        std::fwrite(buf, 1, static_cast<size_t>(n), mf);
    std::fflush(mf);
    std::fclose(mf);
    std::error_code ec;
    std::filesystem::rename(tmp, meta_path_, ec);
    if (ec)
    {
        // Windows fallback if reader briefly holds target
        std::filesystem::remove(meta_path_, ec);
        std::filesystem::rename(tmp, meta_path_, ec);
    }
}

int LiveWebmWriter::open(const std::filesystem::path& path, int width, int height)
{
    if (width <= 0 || height <= 0 || width % 2 || height % 2)
        return VideoInvalidFrame;
    const int enc_status = encoder_.open(width, height, /*lossless=*/false, /*realtime=*/true);
    if (enc_status != VideoOk)
        return enc_status;

    path_ = path;
    meta_path_ = path;
    meta_path_ += ".meta.json";
    if (!path_.parent_path().empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(path_.parent_path(), ec);
    }

#ifdef _WIN32
    file_ = _wfsopen(path_.c_str(), L"wb", _SH_DENYNO);
#else
    file_ = std::fopen(path_.c_str(), "wb");
#endif
    if (!file_)
        return VideoFileError;

    width_ = width;
    height_ = height;
    written_frames_ = 0;
    cluster_frames_ = 0;
    clusters_ = 0;
    cluster_start_ms_ = 0;
    committed_bytes_ = 0;
    cluster_blocks_.clear();

    // 1. EBML Header (DocType = "webm", v4/r2)
    std::vector<uint8_t> ebml_body;
    append_uint_elem(ebml_body, 0x4286, 1); // EBMLVersion
    append_uint_elem(ebml_body, 0x42F7, 1); // EBMLReadVersion
    append_uint_elem(ebml_body, 0x42F2, 4); // EBMLMaxIDLength
    append_uint_elem(ebml_body, 0x42F3, 8); // EBMLMaxSizeLength
    append_str_elem(ebml_body, 0x4282, "webm"); // DocType
    append_uint_elem(ebml_body, 0x4287, 4); // DocTypeVersion
    append_uint_elem(ebml_body, 0x4285, 2); // DocTypeReadVersion

    // 2. Segment Info (TimestampScale = 1,000,000 ns = 1 ms)
    std::vector<uint8_t> info_body;
    append_uint_elem(info_body, 0x2AD7B1, 1000000ULL);
    append_str_elem(info_body, 0x4D80, "h3-ncnn-live");
    append_str_elem(info_body, 0x5741, "h3-ncnn-vulkan");

    // 3. Tracks -> TrackEntry #1 (V_VP9)
    std::vector<uint8_t> video_body;
    append_uint_elem(video_body, 0xB0, static_cast<uint64_t>(width));  // PixelWidth
    append_uint_elem(video_body, 0xBA, static_cast<uint64_t>(height)); // PixelHeight

    std::vector<uint8_t> track_body;
    append_uint_elem(track_body, 0xD7, 1); // TrackNumber
    append_uint_elem(track_body, 0x73C5, 1); // TrackUID
    append_uint_elem(track_body, 0x83, 1); // TrackType = video
    append_uint_elem(track_body, 0x9C, 0); // FlagLacing = 0
    append_uint_elem(track_body, 0x23E383, (1000000000ULL + kVideoFps / 2) / kVideoFps); // DefaultDuration
    append_str_elem(track_body, 0x86, "V_VP9"); // CodecID
    append_master_elem(track_body, 0xE0, video_body); // Video

    std::vector<uint8_t> tracks_body;
    append_master_elem(tracks_body, 0xAE, track_body); // TrackEntry

    // Assemble Init Segment: EBML + Segment(unknown size) + Info + Tracks
    std::vector<uint8_t> init_seg;
    init_seg.reserve(256);
    append_master_elem(init_seg, 0x1A45DFA3, ebml_body);
    append_id(init_seg, 0x18538067); // Segment ID
    append_be(init_seg, 0x01FFFFFFFFFFFFFFULL, 8); // Unknown size (live stream)
    append_master_elem(init_seg, 0x1549A966, info_body);
    append_master_elem(init_seg, 0x1654AE6B, tracks_body);

    if (!write_bytes(init_seg.data(), init_seg.size()))
    {
        std::fclose(file_);
        file_ = nullptr;
        return VideoFileError;
    }
    std::fflush(file_);
    write_meta(false);
    return VideoOk;
}

int LiveWebmWriter::write_frame(const ncnn::Mat& rgb)
{
    if (!file_)
        return VideoFileError;

    const uint64_t frame_ms = (static_cast<uint64_t>(written_frames_) * 1000ULL) / kVideoFps;
    // Guard int16 relative timestamp limit (32.7s) just in case caller never flushes
    if (cluster_frames_ > 0 && frame_ms - cluster_start_ms_ >= 20000ULL)
    {
        const int fs = flush_cluster();
        if (fs != VideoOk)
            return fs;
    }

    const bool force_key = (cluster_frames_ == 0);
    if (force_key)
        cluster_start_ms_ = frame_ms;

    const int16_t rel_ms = static_cast<int16_t>(frame_ms - cluster_start_ms_);
    const int status = encoder_.encode(
        rgb, written_frames_,
        [&](const uint8_t* bytes, size_t size, bool key) -> int
        {
            // SimpleBlock (0xA3): track_vint(0x81) + rel_ms(2B BE) + flags(1B) + frame payload
            const size_t block_size = 4 + size;
            append_id(cluster_blocks_, 0xA3);
            append_vint_size(cluster_blocks_, block_size);
            cluster_blocks_.push_back(0x81); // track #1 VINT
            cluster_blocks_.push_back(static_cast<uint8_t>((rel_ms >> 8) & 0xFF));
            cluster_blocks_.push_back(static_cast<uint8_t>(rel_ms & 0xFF));
            cluster_blocks_.push_back(key ? 0x80 : 0x00);
            cluster_blocks_.insert(cluster_blocks_.end(), bytes, bytes + size);
            return VideoOk;
        },
        force_key);
    if (status != VideoOk)
        return status;

    ++written_frames_;
    ++cluster_frames_;
    return VideoOk;
}

int LiveWebmWriter::flush_cluster()
{
    if (!file_ || cluster_frames_ == 0)
        return VideoOk;

    std::vector<uint8_t> cluster_body;
    cluster_body.reserve(16 + cluster_blocks_.size());
    append_uint_elem(cluster_body, 0xE7, cluster_start_ms_); // Cluster Timestamp (ms)
    cluster_body.insert(cluster_body.end(), cluster_blocks_.begin(), cluster_blocks_.end());

    std::vector<uint8_t> cluster_elem;
    cluster_elem.reserve(12 + cluster_body.size());
    append_master_elem(cluster_elem, 0x1F43B675, cluster_body); // Known-size Cluster

    if (!write_bytes(cluster_elem.data(), cluster_elem.size()))
        return VideoFileError;
    std::fflush(file_);

    cluster_blocks_.clear();
    cluster_frames_ = 0;
    ++clusters_;
    write_meta(false);
    return VideoOk;
}

int LiveWebmWriter::finish()
{
    if (!file_)
        return VideoOk;
    const int status = flush_cluster();
    std::fclose(file_);
    file_ = nullptr;
    write_meta(true);
    return status;
}
}
