#pragma once
#include "postpipeline/PostState.hpp"

namespace photon::post {
// Consume the dense samples from the immediately preceding GatherHistogram node.
std::vector<uint32_t> rgbHistogram(PostState& frame, int bins, std::array<float, 3> exposure, float offset = 0);
std::vector<uint32_t> sdrHistogram(PostState& frame, int bins);
std::array<uint32_t, 512> gainmapHistogram(PostState& frame);
// GPU binning of gathered samples into a storage buffer (3*bins uint32),
// recorded in-sequence; no host sync. Mirrors the Halide quantize:
// bin = clamp(int(clamp(isnan?0 : v*scale[c]+offset, 0, bins-1)), 0, bins-1)
// with scale already multiplied by (bins-1) by the caller.
std::shared_ptr<kp::Memory> binHistogramGpu(PostState& frame, const HistogramSamples& samples,
                                            int bins, const std::array<float, 3>& scale, float offset);
} // namespace photon::post
