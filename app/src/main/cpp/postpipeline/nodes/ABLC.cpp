//
// Created by eszdman on 21.11.2026.
//

#ifndef PHOTON_POST_ABLC_SETTINGS
#define PHOTON_POST_ABLC_SETTINGS
#include "framework/tuning/Annotations.hpp"

namespace photon::post::settings {
struct ABLC {
    TUNABLE_OPTION("ABLC", "Enable auto black level", "")
    bool enable = true;

    TUNABLE("ABLC", "Histogram size", "Histogram bin count", 64, 16384, 32)
    int histSize = 256;

    TUNABLE("ABLC", "Noise exposure compensation EV",
            "Multiply black-point noise sigma for ABL search by selected power of 2",
            -10.0f, 10.0f, 0.5f)
    double noiseEV = 0.0f;

    TUNABLE("ABLC", "Max black level (noise sigmas)",
            "Black level search upper bound in black-noise sigmas; caps the correction so scenes without blacks cannot over-correct",
            1.0f, 32.0f, 1.0f)
    double minExposureMpy = 4.0f;

    TUNABLE("ABLC", "Max exposure compensation",
            "Max possible exposure compensation to search dark regions if noise is low",
            1.0f, 16.0f, 1.0f)
    double maxEV = 10.0f;
};
} // namespace photon::post::settings
#endif

#ifndef PHOTON_DISCOVER_TUNABLES
#include "postpipeline/PostGraph.hpp"
#include "Histogram.hpp"
#include "ablc_analyze.hpp"
#include "halfConvert.h"
#include "histogram_bin.hpp"
#include "levelcorrection.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace photon::post {
using namespace shaders;
namespace {
class ABLC final : public PostNode {
    void run(PostState&) override;
};
} // namespace

void ABLC::run(PostState& s) {
    const auto& t = s.settings.blackLevels;
    const int bins = t.histSize;
    const double noise = std::sqrt(s.settings.noiseO) * std::exp2(t.noiseEV);
    const double floor = std::exp2(-t.maxEV), gain = 1 / (16 * noise + floor);
    const float g = float(gain);
    const float offset = float(4 * noise * gain * (bins - 1));
    Plane<Format::rgba16f> blackPlane;
    const bool gpuPath = bins == 256 && s.histogramSamples.source == HistogramSource::rgb &&
                         s.histogramSamples.deviceWords;
    if (gpuPath) {
        // GPU binning + black-level search in-sequence: no host sync.
        // Consume the samples like takeHistogramSamples, without awaiting.
        const auto samples = s.histogramSamples;
        s.histogramSamples = {};
        auto binsBuf = std::static_pointer_cast<kp::TensorT<uint32_t>>(
                gpu::pooledTensorWords(s.gpu, size_t(3 * bins)));
        auto wordsTensor = std::static_pointer_cast<kp::TensorT<uint32_t>>(samples.deviceWords);
        blackPlane = {std::static_pointer_cast<kp::Image>(gpu::pooledHalfImage(s.gpu, 3, 1, 4)), {3, 1}};
        auto barrier = [&](const std::shared_ptr<kp::Memory>& buf, vk::AccessFlagBits srcA,
                           vk::AccessFlagBits dstA, vk::PipelineStageFlagBits srcS,
                           vk::PipelineStageFlagBits dstS) {
            s.sequence->record<kp::OpMemoryBarrier>(Resources{buf}, srcA, dstA, srcS, dstS);
        };
        constexpr auto cs = vk::PipelineStageFlagBits::eComputeShader;
        constexpr auto sw = vk::AccessFlagBits::eShaderWrite;
        constexpr auto sr = vk::AccessFlagBits::eShaderRead;
        // Clear bins.
        auto clearProg = s.passes.useProgram<shaders::histogram_bin>(Size{3 * bins, 1});
        clearProg.setVar(shaders::histogram_bin::uMode, 0);
        clearProg.setVar(shaders::histogram_bin::uBins, bins);
        clearProg.bindInputs(shaders::histogram_bin::Samples({wordsTensor, samples.size}))
                 .writeTo(shaders::histogram_bin::Bins({binsBuf, {3 * bins, 1}}));
        barrier(binsBuf, sw, sw, cs, cs);
        // Bin gathered samples (same quantize as the Halide path).
        auto binProg = s.passes.useProgram<shaders::histogram_bin>(samples.size);
        binProg.setVar(shaders::histogram_bin::uMode, 1);
        binProg.setVar(shaders::histogram_bin::uBins, bins);
        binProg.setVar(shaders::histogram_bin::uScale, std::array<float, 3>{g * (bins - 1), g * (bins - 1), g * (bins - 1)});
        binProg.setVar(shaders::histogram_bin::uOffset, offset);
        binProg.setVar(shaders::histogram_bin::uExtentX, samples.size.x);
        binProg.setVar(shaders::histogram_bin::uExtentY, samples.size.y);
        binProg.setVar(shaders::histogram_bin::uRowWords, samples.rowBytes / 4);
        binProg.bindInputs(shaders::histogram_bin::Samples({wordsTensor, samples.size}))
               .writeTo(shaders::histogram_bin::Bins({binsBuf, {3 * bins, 1}}));
        barrier(binsBuf, sw, sr, cs, cs);
        // Black-level search (replicates the CPU math below in-shader).
        auto analyzeProg = s.passes.useProgram<shaders::ablc_analyze>(Size{256, 1});
        analyzeProg.setVar(shaders::ablc_analyze::uNoiseTerm, float((4 - 2.326) * noise * gain));
        analyzeProg.setVar(shaders::ablc_analyze::uClampMax, float(t.minExposureMpy * (noise + floor) * gain));
        analyzeProg.setVar(shaders::ablc_analyze::uScale, 1.0f / g);
        analyzeProg.bindInputs(shaders::ablc_analyze::Bins({binsBuf, {3 * bins, 1}}))
                   .writeTo(shaders::ablc_analyze::BlackLevels(blackPlane));
        barrier(blackPlane.memory, sw, sr, cs, vk::PipelineStageFlagBits::eFragmentShader);
    } else {
        auto hist = rgbHistogram(s, bins, {g, g, g}, offset);
        float blackLevel[3] = {0, 0, 0};
        for (int c = 0; c < 3; ++c) {
            auto begin = hist.begin() + c * bins;
            auto target = std::accumulate(begin, begin + bins, uint64_t(0)) / 100;
            uint64_t sum = 0;
            for (int i = 0; i < bins; ++i) {
                sum += begin[i];
                if (sum >= target) {
                    double black = float(i) / float(bins - 1) - (4 - 2.326) * noise * gain;
                    blackLevel[c] = float(std::clamp(black, 0., t.minExposureMpy * (noise + floor) * gain)) / g;
                    break;
                }
            }
        }
        uint16_t halfs[12] = {};
        for (int c = 0; c < 3; ++c) halfs[c] = f32ToF16(blackLevel[c]);
        blackPlane = {s.uploadHalf(halfs, {3, 1}, 4), {3, 1}};
    }
    auto output = s.nextRgb();
    auto program = s.passes.useProgram<levelcorrection>();
    program.bindInputs(levelcorrection::InputBuffer(s.rgb),
                       levelcorrection::BlackLevels(blackPlane)).writeTo(output);
    s.rgb = output;
}

PHOTON_NODE(ABLC, ());
} // namespace photon::post
#endif // PHOTON_DISCOVER_TUNABLES
