//
// Created by eszdman on 22.11.2026.
//

#include "PostState.hpp"
#include "framework/kompute/GpuTimings.hpp"
#include <algorithm>
#include <cstring>

namespace photon::post {
namespace {
using DataType = kp::Memory::DataTypes;
using MemoryType = kp::Memory::MemoryTypes;

// Leave a copied texture ready for the graph's next sampled/storage binding.
class CopyTextureToHost final : public kp::OpBase {
  public:
    CopyTextureToHost(std::shared_ptr<kp::Image> image, std::shared_ptr<kp::Tensor> host)
        : image_(std::move(image)), host_(std::move(host)) {}
    void record(const vk::CommandBuffer& cmd) override {
        using Access = vk::AccessFlagBits;
        using Stage = vk::PipelineStageFlagBits;
        image_->recordPrimaryImageBarrier(cmd, Access::eMemoryWrite, Access::eTransferRead,
            Stage::eAllCommands, Stage::eTransfer, vk::ImageLayout::eTransferSrcOptimal);
        const vk::BufferImageCopy region(0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                                        {0, 0, 0}, {image_->getX(), image_->getY(), 1});
        cmd.copyImageToBuffer(*image_->getPrimaryImage(), vk::ImageLayout::eTransferSrcOptimal,
                              *host_->getPrimaryBuffer(), region);
        image_->recordPrimaryImageBarrier(cmd, Access::eTransferRead,
            static_cast<Access>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
            Stage::eTransfer, Stage::eComputeShader, vk::ImageLayout::eGeneral);
        host_->recordPrimaryMemoryBarrier(cmd, Access::eTransferWrite, Access::eHostRead,
                                         Stage::eTransfer, Stage::eHost);
    }
    void preEval(const vk::CommandBuffer&) override {}
    void postEval(const vk::CommandBuffer&) override {}
  private:
    std::shared_ptr<kp::Image> image_;
    std::shared_ptr<kp::Tensor> host_;
};
}

std::shared_ptr<kp::Image> PostState::postImage(Size size, unsigned channels, DataType type, bool preferLinearR32f) const {
    if (!fitsPostImage(gpu.getDeviceProperties().limits, size))
        throw std::length_error("Post image exceeds Vulkan image dimensions");
    return gpu.postImage(size.x, size.y, channels, type, false, preferLinearR32f);
}

Sdr PostState::sdr(Size size) const {
    // Keep packed RGBA8 exact in an R32_UINT image until CPU readback; pooled
    // across shots (the pool key is the exact size, retention is capped).
    return {std::static_pointer_cast<kp::Image>(gpu::pooledWordsImage(gpu, size.x, size.y)), size};
}

Sdr10 PostState::sdr10(Size size) const {
    // Keep packed RGBA1010102 exact in an R32_UINT image until CPU readback;
    // same pool/key as sdr() (identical backing format).
    return {std::static_pointer_cast<kp::Image>(gpu::pooledWordsImage(gpu, size.x, size.y)), size};
}

Sdr PostState::uploadSdr(const SdrImage& data) const {
    const auto size = data.size;
    if (size.x <= 0 || size.y <= 0 || data.pixels.size() != uint64_t(size.x) * size.y)
        throw std::invalid_argument("Invalid RGBA8 pixel data");
    auto plane = sdr(size);
    uploadImage(data.pixels, plane.memory);
    return plane;
}

Plane<Format::r32ui> PostState::uintImage(Size size) const {
    // Same R32_UINT backing as sdr()/sdr10(): share the pooled words pool.
    return {std::static_pointer_cast<kp::Image>(gpu::pooledWordsImage(gpu, size.x, size.y)), size};
}

Plane<Format::r32f> PostState::fullFloat(Size size, bool preferLinear) const {
    // Linear-tiling requests (KernelDenoiseV3 grid) stay unpooled; the
    // common optimal-tiling path pools like the other float planes.
    if (preferLinear) return {postImage(size, 1, DataType::eFloat, true), size};
    return {std::static_pointer_cast<kp::Image>(gpu::pooledFloatImage(gpu, size.x, size.y, 1)), size};
}

Plane<Format::r32f> PostState::uploadR32f(const std::vector<float>& values, Size size) const {
    if (size.x <= 0 || size.y <= 0 || values.size() != uint64_t(size.x) * size.y)
        throw std::invalid_argument("Invalid R32F pixel data");
    auto plane = fullFloat(size);
    uploadImage(values, plane.memory);
    return plane;
}

Plane<Format::rgba32f> PostState::uploadRgba32f(const std::vector<float>& values, Size size) const {
    if (size.x <= 0 || size.y <= 0 || values.size() % 4 || values.size() / 4 != uint64_t(size.x) * size.y)
        throw std::invalid_argument("Invalid RGBA32F pixel data");
    auto image = std::static_pointer_cast<kp::Image>(gpu::pooledFloatImage(gpu, size.x, size.y, 4));
    uploadImage(values, image);
    return {image, size};
}

const DenoiseSupport* PostState::validDenoiseSupport() const {
    if (!denoiseSupport || denoiseSupport->frames < 2 || denoiseSupport->width < 1 || denoiseSupport->height < 1)
        return nullptr;
    const auto samples = std::uint64_t(denoiseSupport->width) * denoiseSupport->height;
    return denoiseSupport->effective.size() == samples ? denoiseSupport : nullptr;
}

std::shared_ptr<kp::Image> PostState::uploadHalf(const void* data, Size size, unsigned channels) const {
    if (!fitsPostImage(gpu.getDeviceProperties().limits, size))
        throw std::length_error("Post image exceeds Vulkan image dimensions");
    // Single-channel uploads are read-only lookup tables, never storage images.
    auto image = channels == 1 ? gpu.sampledR16f(size.x, size.y)
                               : std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(gpu, size.x, size.y, channels));
    const size_t elements = size_t(size.x) * size.y * channels;
    auto staging = std::static_pointer_cast<kp::TensorT<uint16_t>>(
        gpu::pooledHostHalfs(gpu, elements));
    std::memcpy(staging->data(), data, elements * sizeof(uint16_t));
    sequence->record<kp::OpCopy>(Resources{staging, image});
    return image;
}

template <class T> PackedScalar PostState::uploadPacked(const T* samples, Size size) const {
    // The calibrated checkpoint uses FP32; the capture path preserves the original FP16 bits.
    constexpr auto type = std::is_same_v<T, float> ? DataType::eFloat : DataType::eUnsignedShort;
    const auto extent = packedExtent(size);
    auto image = postImage(extent, 4, type);
    const size_t stride = size_t(extent.x) * 4;
    auto staging = gpu.tensorT<T>(stride * size.y, MemoryType::eHost);
    T* dst = staging->data();
    if (stride == size_t(size.x)) {
        std::memcpy(dst, samples, stride * size.y * sizeof(T));
    } else {
        for (int y = 0; y < size.y; ++y) {
            std::copy_n(samples, size.x, dst);
            std::fill(dst + size.x, dst + stride, T{});
            samples += size.x;
            dst += stride;
        }
    }
    sequence->record<kp::OpCopy>(Resources{staging, image});
    return {image, size};
}
template PackedScalar PostState::uploadPacked(const uint16_t*, Size) const;
template PackedScalar PostState::uploadPacked(const float*, Size) const;

void PostState::upload(const Resources& buffers) const {
    sequence->record<kp::OpSyncDevice>(buffers);
    constexpr auto readWrite =
        static_cast<vk::AccessFlagBits>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    sequence->record<kp::OpMemoryBarrier>(buffers, vk::AccessFlagBits::eTransferWrite, readWrite,
                                         vk::PipelineStageFlagBits::eTransfer,
                                         vk::PipelineStageFlagBits::eComputeShader);
}

SampledR32f PostState::uploadSampledR32f(const std::vector<float>& texels, Size size) const {
    if (size.x <= 0 || size.y <= 0 || texels.size() != uint64_t(size.x) * size.y)
        throw std::invalid_argument("Invalid R32F texture dimensions");
    if (!fitsPostImage(gpu.getDeviceProperties().limits, size))
        throw std::length_error("Post image exceeds Vulkan image dimensions");
    auto image = gpu.sampledR32f(size.x, size.y);
    uploadImage(texels, image);
    return {image, size};
}

template <class T>
std::shared_ptr<kp::TensorT<T>> PostState::readbackImage(const std::shared_ptr<kp::Image>& image,
                                                       size_t elements, bool resumeStage) {
    auto host = gpu.tensorT<T>(elements, MemoryType::eHostRead);
    sequence->record(std::make_shared<CopyTextureToHost>(image, host));
    submitBatch(resumeStage);
    return host;
}

std::shared_ptr<kp::TensorT<uint32_t>> PostState::readbackSdr(const Sdr& plane, bool resumeStage) {
    return readbackImage<uint32_t>(plane.memory, size_t(plane.size.x) * plane.size.y, resumeStage);
}

std::shared_ptr<kp::TensorT<uint32_t>> PostState::readbackSdr10(const Sdr10& plane, bool resumeStage) {
    return readbackImage<uint32_t>(plane.memory, size_t(plane.size.x) * plane.size.y, resumeStage);
}

std::vector<uint32_t> PostState::readbackRgba(const Rgba& plane) {
    const size_t pixels = size_t(plane.size.x) * plane.size.y;
    auto host = readbackImage<uint16_t>(plane.memory, pixels * 4, false);
    std::vector<uint32_t> packed(pixels * 2);
    std::memcpy(packed.data(), host->data(), packed.size() * sizeof(uint32_t));
    return packed;
}

void PostState::finishGather(const HistogramSamples& samples) {
    using Access = vk::AccessFlagBits;
    using Stage = vk::PipelineStageFlagBits;
    // The shader writes storage; the cached host buffer is a transfer destination only.
    auto host = gpu.tensorT<uint32_t>(samples.words->size(), MemoryType::eHostRead);
    sequence->record<kp::OpMemoryBarrier>(Resources{samples.words}, Access::eShaderWrite,
                                         Access::eTransferRead, Stage::eComputeShader, Stage::eTransfer);
    sequence->record<kp::OpCopy>(Resources{samples.words, host});
    sequence->record<kp::OpMemoryBarrier>(Resources{host}, Access::eTransferWrite,
                                         Access::eHostRead, Stage::eTransfer, Stage::eHost);
    if (samples.source == HistogramSource::gainMap) {
        // The base uses every pixel. Copy it once, alongside scene samples, and retain it for delivery.
        outputReadback = readbackSdr(displayOutput, false);
    } else {
        submitBatch(false);
    }
    histogramSamples = {samples.source, samples.size, samples.rowBytes, std::move(host)};
}

HistogramSamples PostState::takeHistogramSamples(HistogramSource source) {
    if (!histogramSamples.words || histogramSamples.source != source)
        throw std::logic_error("Missing histogram gather for this stage");
    return std::move(histogramSamples);
}

PostState::~PostState() {
    try {
        awaitChunks();
    } catch (...) {
        // Device-lost teardown must not terminate during unwinding.
    }
}

void PostState::submitChunk() {
    if (gpuTimings) gpuTimings->endBatch();
    if (!sequence->isRecording()) sequence->begin();
    sequence->evalAsync();
    outstandingChunks.push_back(sequence);
    // Fresh sequence per chunk: never re-record a submitted command buffer.
    // Implicit-reset reuse semantics differ across drivers and are a known
    // watchdog hazard; sequences are released at the next awaitChunks().
    sequence = gpu.sequence();
    passes.setSequence(*sequence);
    if (gpuTimings) gpuTimings->setSequence(*sequence);
}

void PostState::awaitChunks() {
    for (auto& chunk : outstandingChunks) {
        if (chunk->isRunning()) chunk->evalAwait();
    }
    outstandingChunks.clear();
}

Scalar PostState::scalar(Size size) const {
    return {std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(gpu, size.x, size.y, 1)), size};
}

Plane<Format::rg16f> PostState::rg(Size size) const {
    return {std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(gpu, size.x, size.y, 2)), size};
}

Rgba PostState::rgba(Size size) const {
    return {std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(gpu, size.x, size.y, 4)), size};
}

void PostState::download(const Resources& buffers, bool resumeStage) {
    sequence->record<kp::OpMemoryBarrier>(
        buffers, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eTransferRead,
        vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer);
    sequence->record<kp::OpSyncLocal>(buffers);
    submitBatch(resumeStage);
}

void PostState::submitBatch(bool resumeStage) {
    const char* stage = gpuTimings ? gpuTimings->stage() : nullptr;
    submitChunk();
    awaitChunks();
    sequence->clear();
    // The pass cache is segment-scoped: retaining it across downloads would
    // keep every intermediate plane of the shot alive until teardown.
    passes.clear();
    if (resumeStage && stage) gpuTimings->begin(stage);
}

} // namespace photon::post
