//
// Created by eszdman on 22.11.2026.
//

#pragma once
#include "PostPass.hpp"
#include <cstring>
#include <future>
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
    // Device-resident gather buffer (before the host copy), for GPU-side
    // histogram consumers that must not sync. Null when unavailable.
    std::shared_ptr<kp::Memory> deviceWords;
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
    Rgba resolveKernelMap();
    Rgba resolveFreshKernelMap();
    Size captureSize = image;
    Scalar sceneLuma{};
    Plane<Format::rgba16f> exposureCurve{};
    Plane<Format::rgba16f> adaptiveWhitePointPlane{};
    Rgba gainMap{};
    // 1x1 chroma/presence plane from Bayer2Float (DeconvolutionSharpening
    // clip level). Empty when Bayer2Float did not publish one.
    Rgba chromaPlane{};
    // Max 1/whitePoint over channels, published by Bayer2Float's
    // constrained highlight path (kept for upstream parity; production
    // clip derivation is in-shader from whitePoint + chromaPlane).
    float rawClipLevel = 1.f;
    float sharpenScale = 1.f;
    float adaptiveWhitePoint = 1;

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
    Plane<Format::r32f> fullFloat(Size size, bool preferLinear = false) const;
    Plane<Format::rgba32f> fullRgba(Size size) const {
        return {postImage(size, 4, kp::Memory::DataTypes::eFloat), size};
    }
    void upload(const Resources& buffers) const;
    SampledR16f uploadLinearR16f(const std::vector<uint16_t>& texels, Size size) const;
    void submitBatch(bool resumeStage);
    // Submits the recorded chunk without draining: the next segment keeps
    // recording while the GPU works, and the next submitBatch() still
    // awaits every outstanding chunk before any host data is read.
    void submitDeferred();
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
    void sparseNlm(const DenoiseSupport& support, const std::array<float, 3>& gains);

    Rgba nextRgb() {
        if (rgb.memory != destination.memory) return destination;
        if (!alternate.memory) alternate = rgba(image);
        return alternate;
    }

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
};
} // namespace photon::post
