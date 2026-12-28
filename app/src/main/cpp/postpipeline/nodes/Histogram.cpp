#include "Histogram.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include "histogram_bin.hpp"
#include "photon_histogram.hpp"
#include <stdexcept>

namespace photon::post {
namespace {
void checkBins(int bins) {
    if (bins < 16 || bins > 16384) throw std::invalid_argument("Invalid post histogram size");
}
} // namespace

std::vector<uint32_t> rgbHistogram(PostState& frame, int bins, std::array<float, 3> exposure, float offset) {
    checkBins(bins);
    const auto samples = frame.takeHistogramSamples(HistogramSource::rgb);
    std::vector<uint32_t> counts(3 * bins);
    if (photon::histogram::rgba16f(samples.words->data(), samples.size.x, samples.size.y, samples.rowBytes,
                                   bins, exposure, offset, counts.data()) != 0)
        throw std::runtime_error("Halide RGBA16F histogram failed");
    return counts;
}

std::vector<uint32_t> sdrHistogram(PostState& frame, int bins) {
    checkBins(bins);
    const auto samples = frame.takeHistogramSamples(HistogramSource::sdr);
    std::vector<uint32_t> counts(3 * bins);
    if (photon::histogram::rgba8Dense(samples.words->data(), samples.size.x, samples.size.y, samples.rowBytes,
                                      bins, counts.data()) != 0)
        throw std::runtime_error("Halide RGBA8 histogram failed");
    return counts;
}

std::shared_ptr<kp::Memory> binHistogramGpu(PostState& frame, const HistogramSamples& samples,
                                            int bins, const std::array<float, 3>& scale, float offset) {
    auto binsBuf = std::static_pointer_cast<kp::TensorT<uint32_t>>(
            gpu::pooledTensorWords(frame.gpu, size_t(3 * bins)));
    auto wordsTensor = std::static_pointer_cast<kp::TensorT<uint32_t>>(samples.deviceWords);
    auto barrier = [&](const std::shared_ptr<kp::Memory>& buf, vk::AccessFlagBits srcA,
                       vk::AccessFlagBits dstA, vk::PipelineStageFlagBits srcS,
                       vk::PipelineStageFlagBits dstS) {
        frame.sequence->record<kp::OpMemoryBarrier>(Resources{buf}, srcA, dstA, srcS, dstS);
    };
    constexpr auto cs = vk::PipelineStageFlagBits::eComputeShader;
    constexpr auto sw = vk::AccessFlagBits::eShaderWrite;
    constexpr auto sr = vk::AccessFlagBits::eShaderRead;
    auto clearProg = frame.passes.useProgram<shaders::histogram_bin>(Size{3 * bins, 1});
    clearProg.setVar(shaders::histogram_bin::uMode, 0);
    clearProg.setVar(shaders::histogram_bin::uBins, bins);
    clearProg.bindInputs(shaders::histogram_bin::Samples({wordsTensor, samples.size}))
             .writeTo(shaders::histogram_bin::Bins({binsBuf, {3 * bins, 1}}));
    barrier(binsBuf, sw, sw, cs, cs);
    auto binProg = frame.passes.useProgram<shaders::histogram_bin>(samples.size);
    binProg.setVar(shaders::histogram_bin::uMode, 1);
    binProg.setVar(shaders::histogram_bin::uBins, bins);
    binProg.setVar(shaders::histogram_bin::uScale, scale);
    binProg.setVar(shaders::histogram_bin::uOffset, offset);
    binProg.setVar(shaders::histogram_bin::uExtentX, samples.size.x);
    binProg.setVar(shaders::histogram_bin::uExtentY, samples.size.y);
    binProg.setVar(shaders::histogram_bin::uRowWords, samples.rowBytes / 4);
    binProg.bindInputs(shaders::histogram_bin::Samples({wordsTensor, samples.size}))
           .writeTo(shaders::histogram_bin::Bins({binsBuf, {3 * bins, 1}}));
    barrier(binsBuf, sw, sr, cs, cs);
    return binsBuf;
}

std::array<uint32_t, 512> gainmapHistogram(PostState& frame) {
    const auto scene = frame.takeHistogramSamples(HistogramSource::gainMap);
    const Size base = frame.displayOutput.size;
    std::array<uint32_t, 512> counts;
    if (photon::histogram::gainmap(frame.outputReadback->data(), base.x * 4, scene.words->data(), scene.rowBytes,
                                   base.x, base.y, scene.size.x, scene.size.y, counts.data()) != 0)
        throw std::runtime_error("Halide gain-map histogram failed");
    return counts;
}
} // namespace photon::post
