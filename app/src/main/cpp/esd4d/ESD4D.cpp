#ifndef PHOTON_ESD4D_PIPELINE_SETTINGS
#define PHOTON_ESD4D_PIPELINE_SETTINGS

#include "Esd4dFeatures.hpp"
#include "framework/tuning/Annotations.hpp"

namespace photon::esd4d {

enum class AlignerSelect {
    halide TUNABLE_LABEL("Halide CPU neon"),
#if ESD4D_FLOWNET
    flownet TUNABLE_LABEL("FlowNet optical flow"),
#endif
    off TUNABLE_LABEL("Off"),
};

struct Esd4dPipelineSettings {
    TUNABLE_OPTION("Alignment", "Aligner",
            "Choose the local alignment method or turn it off")
    AlignerSelect alignerSelect = AlignerSelect::halide;

    TUNABLE_OPTION("Alignment", "Gyroscope prealignment",
            "Prewarp Halide input using timestamped gyro motion and available OIS telemetry; off uses "
            "local alignment only")
    bool gyroPrealignment = false;

    TUNABLE_OPTION("Alignment", "Gyroscope only",
            "Test mergeAlign with gyro/OIS warping and no local matcher. Overrides Aligner and enables "
            "gyro prealignment; missing gyro data uses identity")
    bool gyroOnly = false;
};

} // namespace photon::esd4d
#endif

#ifndef PHOTON_DISCOVER_TUNABLES
#include "BurstPipeline.hpp"
#include "MergeQueue.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

namespace photon::esd4d {

bool usesHalideAlignment(const BurstOptions& options, std::size_t frameCount) {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    // The AOT matcher vectorizes four tiles at raw/4 (tile 16, stride 8).
    return frameCount > 1 && !options.motion && !options.tunables.gyroOnly &&
           options.tunables.alignerSelect == AlignerSelect::halide &&
           options.sensor.width / 4 >= 16 + 3 * 8 && options.sensor.height >= 32;
#else
    return false;
#endif
}

BurstResult processBurst(const BurstOptions& options, std::vector<BurstFrame> frames) {
    return processBurst(options, std::move(frames), gpu::ComputeContext::shared(options.pipelineCacheDirectory));
}

BurstResult processBurst(const BurstOptions& options, std::vector<BurstFrame> frames,
                         std::shared_ptr<gpu::ComputeContext> context) {
    if (!context) throw std::invalid_argument("Missing compute context");
    BurstState state{*context, options, frames, usesHalideAlignment(options, frames.size())};
    state.result.appliedNoise = options.sensorNoise;

    // Pre-allocate the merge planes on a background thread so their
    // allocation overlaps NormalizeFrames/PackReference/EstimateNoise instead
    // of serializing at MergeFrames. Allocation needs only the sensor
    // geometry and tunables; staging stays on the merge thread. Any failure
    // to launch falls back to synchronous construction in MergeFrames.
    try {
        const auto& settings = options.tunables;
        const bool phasedMode = settings.mergeType == MergeType::phased;
        const bool rapidMode = phasedMode || settings.mergeType == MergeType::rapid;
        const auto mode = phasedMode ? CombineMode::phased : rapidMode ? CombineMode::rapid :
            combineMode(settings.cfaResidualRobustness, settings.mergeType == MergeType::cfaCoverage);
        const bool track = supportsCounts(mode) && settings.exportDenoiseSupport && frames.size() > 1 &&
            std::all_of(frames.begin(), frames.end(), [&](const BurstFrame& f) {
                return f.layerMultiplier == frames.front().layerMultiplier;
            });
        const auto geometry = geometryFor(options.sensor);
        state.mergeAllocator = std::thread([&state, context, geometry, mode, track]() {
            try {
                state.mergeQueue = MergeQueue::allocatePlanes(*context, geometry, mode, track,
                                                              bool(state.options.inspectMerge));
            } catch (...) {
                state.mergeAllocationError = std::current_exception();
            }
        });
    } catch (...) {
        if (state.mergeAllocator.joinable()) state.mergeAllocator.join();
        state.mergeQueue.reset();
        state.mergeAllocationError = nullptr;
    }

    BurstGraph nodes;
    nodes.add(node::NormalizeFrames);
    nodes.add(node::PrebuildPyramid);
    nodes.add(node::PackReference);
    if (options.tunables.enableAdaptiveNoise) nodes.add(node::EstimateNoise);
    if (options.tunables.enableHotPixelCorrection) nodes.add(node::RepairHotPixels);
    nodes.add(node::StartAlignment);
    nodes.add(node::MergeFrames);
    try {
        nodes.forEachNode([&](const char* name, auto& node) {
            node.run(state);
            state.mark(name);
        });
    } catch (...) {
        // Never let a joinable allocator thread outlive the state.
        if (state.mergeAllocator.joinable()) state.mergeAllocator.join();
        throw;
    }
    // Freeing the frame/reference planes costs tens of ms after the last
    // node; the result is already extracted, so destroy them off the
    // caller's critical path (the alignment worker is joined first, while
    // it can no longer touch the frames being moved).
    state.alignment.reset();
    try {
        std::thread([frames = std::move(frames), reference = std::move(state.reference)]() mutable {}).detach();
    } catch (...) {
        // Destruction falls back to this thread via the captured locals.
    }
    return std::move(state.result);
}

} // namespace photon::esd4d
#endif // PHOTON_DISCOVER_TUNABLES
