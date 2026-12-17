//
// Created by eszdman on 22.11.2026.
//

#pragma once
#include "PostPass.hpp"
#include <cstring>
#include <exception>
#include <future>
#include <thread>
#include <type_traits>
#include <vector>

namespace photon { class GpuTimings; }
namespace photon::post {
using Scalar = Plane<Format::r16f>;
using Sdr = Plane<Format::rgba8>;
using Sdr10 = Plane<Format::rgba10>;

// The longest AMaZE stencil chain reaches at most 30 pixels into the tile
// border. The gradient pass mirrors whole-image CFA coordinates within this skirt.
inline constexpr int amazeSkirt = 32;
Size amazeWindow(Size image, const LinearSettings& settings);

enum class HistogramSource { rgb, sdr, gainMap };
struct HistogramSamples {
    HistogramSource source;
    Size size;
    int rowBytes;
    std::shared_ptr<kp::TensorT<uint32_t>> words;
};

struct PostState {
    kp::Manager& gpu;
    // Current recording sequence. Chunked submission swaps this between
    // segments (see submitChunk); submitted sequences stay alive in
    // outstandingChunks until awaitChunks.
    std::shared_ptr<kp::Sequence> sequence;
    Size image;
    const LinearSettings& settings;
    Scalar cfa;
    Rgba rgb;
    Rgba destination;
    Scalar mergedBayer{};
    Rgba alternate{};
    Sdr display8{};
    Sdr10 display10{};
    FramePasses passes{gpu, *sequence};

    RgbaImage freshKernelMap{};
    Rgba inferredTexture{};
    Size freshKernelOrigin{};
    const RgbaImage* mergeKernelMap = nullptr;
    const DenoiseSupport* denoiseSupport = nullptr;
    Rgba kernelTexture{};
    float kernelSigma = 0;
    int kernelExtentY = image.y;
    Size kernelOrigin{}; // Raw pixel offset into the packed, CFA-aligned guide.
    GpuTimings* gpuTimings = nullptr;
    CaptureTimings* wallTimings = nullptr;
    Rgba resolveKernelMap();
    Rgba resolveFreshKernelMap();
    Size captureSize = image;
    Scalar sceneLuma{}, exposureCurve{};
    Rgba gainMap{};
    float sharpenScale = 1.f;
    float adaptiveWhitePoint = 1, rawClipLevel = 1;

    // Submitted chunk sequences awaiting their fence (fresh per chunk; see
    // submitChunk in PostState.cpp for why sequences are never reused).
    std::vector<std::shared_ptr<kp::Sequence>> outstandingChunks;
    ~PostState();

    // Submit the current recording sequence without waiting, then swap to a
    // fresh sequence so recording continues while the GPU runs.
    void submitChunk();
    // Wait for every submitted chunk. Called by download() before host reads
    // and by the destructor so buffers never die under in-flight GPU work.
    void awaitChunks();

    // CPU-facing half data is tightly packed. Optimal-tiled images use a single transfer at the boundary.
    std::shared_ptr<kp::Image> uploadHalf(const void* data, Size size, unsigned channels) const;
    Rgba uploadRgba(const RgbaImage& data) const {
        return {uploadHalf(data.pixels.data(), data.size, 4), data.size};
    }
    Scalar uploadCalibrated(const std::vector<float>& values, Size size) const;
    Sdr sdr(Size size) const;
    Sdr10 sdr10(Size size) const;
    Sdr uploadSdr(const SdrImage& image) const;
    Plane<Format::r32f> uploadR32f(const std::vector<float>& values, Size size) const;
    Plane<Format::rgba32f> uploadRgba32f(const std::vector<float>& values, Size size) const;
    Plane<Format::r32ui> uintImage(Size size) const;
    Plane<Format::r32f> fullFloat(Size size) const;
    void upload(const Resources& buffers) const;
    SampledR16f uploadLinearR16f(const std::vector<uint16_t>& texels, Size size) const;
    void download(const Resources& buffers, bool resumeStage = true);
    std::shared_ptr<kp::TensorT<uint32_t>> readbackSdr(const Sdr& plane, bool resumeStage = true);
    std::shared_ptr<kp::TensorT<uint32_t>> readbackSdr10(const Sdr10& plane, bool resumeStage = true);
    std::vector<uint32_t> readbackRgba(const Rgba& plane);

    Sdr displayOutput{};
    std::shared_ptr<kp::TensorT<uint32_t>> outputReadback;
    HistogramSamples histogramSamples{};
    void finishGather(const HistogramSamples& samples);
    HistogramSamples takeHistogramSamples(HistogramSource source);

    const DenoiseSupport* validDenoiseSupport() const;
    const DenoiseSupport* denoiseSupportMeta() const;
    void sparseNlm(const DenoiseSupport& support, const std::array<float, 3>& gains);

    Rgba nextRgb() {
        if (rgb.memory != destination.memory) return destination;
        if (!alternate.memory) alternate = rgba(image);
        return alternate;
    }

    // TangentDetail scratch pre-allocated on a background thread at render
    // entry (alternate/guide/scratch); joined at first use. On allocation
    // failure the members are cleared and TangentDetail allocates inline.
    Rgba tangentScratch{};
    Rgba tangentGuide{};
    std::thread tangentAllocator_;
    std::exception_ptr tangentAllocError_;
    void joinTangentAllocator();

    // Scratch planes come from the context plane pool when available (see
    // ComputeContext.cpp); the pool is keyed by storage kind and size.
    Scalar scalar(Size size) const;
    Plane<Format::rg16f> rg(Size size) const;
    Rgba rgba(Size size) const;

  private:
    std::shared_ptr<kp::Image> postImage(Size size, unsigned channels,
        kp::Memory::DataTypes type = kp::Memory::DataTypes::eUnsignedShort) const;
    template <class T> void uploadImage(const std::vector<T>& values, const std::shared_ptr<kp::Image>& image) const {
        // Pooled host staging for the common payloads (mirrors uploadHalf):
        // avoids a fresh host-tensor allocation + copy per upload. The bytes
        // copied are identical to tensorT(values), so results are unchanged.
        if constexpr (std::is_same_v<T, float>) {
            auto staging = std::static_pointer_cast<kp::TensorT<float>>(
                gpu::pooledHostFloats(gpu, values.size()));
            std::memcpy(staging->data(), values.data(), values.size() * sizeof(float));
            sequence->record<kp::OpCopy>(Resources{staging, image});
        } else if constexpr (std::is_same_v<T, std::uint32_t>) {
            auto staging = std::static_pointer_cast<kp::TensorT<std::uint32_t>>(
                gpu::pooledHostWords(gpu, values.size()));
            std::memcpy(staging->data(), values.data(), values.size() * sizeof(std::uint32_t));
            sequence->record<kp::OpCopy>(Resources{staging, image});
        } else {
            auto host = gpu.tensorT(values, kp::Memory::MemoryTypes::eHost);
            sequence->record<kp::OpCopy>(Resources{host, image});
        }
    }
    template <class T> std::shared_ptr<kp::TensorT<T>> readbackImage(const std::shared_ptr<kp::Image>& image,
                                                                   size_t elements, bool resumeStage);
    void submitReadback(bool resumeStage);
};
} // namespace photon::post
