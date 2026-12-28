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

    // Internal defaults; only native tests vary the pool size and prefetch mode.
    int frameBuffers = 3;
    bool prefetchCraw = false;
};

} // namespace photon::esd4d
#endif

#ifndef PHOTON_DISCOVER_TUNABLES
#include "BurstPipeline.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include <map>
#include <mutex>
#include <optional>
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

    BurstGraph nodes;
    nodes.add(node::NormalizeFrames);
    nodes.add(node::PackReference);
    if (options.tunables.enableAdaptiveNoise) nodes.add(node::EstimateNoise);
    if (options.tunables.enableHotPixelCorrection) nodes.add(node::RepairHotPixels);
    nodes.add(node::StartAlignment);
    nodes.add(node::MergeFrames);
    nodes.forEachNode([&](const char* name, auto& node) {
        node.run(state);
        state.mark(name);
    });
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

namespace {
struct FusedHolder {
    BurstResult result;
    std::string stages;
};
std::mutex fusedMutex;
std::map<long, FusedHolder> fusedResults;
long nextFusedHandle = 1;
} // namespace

long registerFusedResult(BurstResult&& result, std::string stages) {
    std::lock_guard lock(fusedMutex);
    const long handle = nextFusedHandle++;
    fusedResults.emplace(handle, FusedHolder{std::move(result), std::move(stages)});
    return handle;
}

std::optional<BurstResult> takeFusedResult(long handle) {
    std::lock_guard lock(fusedMutex);
    auto it = fusedResults.find(handle);
    if (it == fusedResults.end()) return std::nullopt;
    auto result = std::move(it->second.result);
    fusedResults.erase(it);
    return result;
}

std::string fusedResultStages(long handle) {
    std::lock_guard lock(fusedMutex);
    auto it = fusedResults.find(handle);
    return it == fusedResults.end() ? std::string() : it->second.stages;
}

void releaseFusedResult(long handle) {
    std::optional<FusedHolder> holder;
    {
        std::lock_guard lock(fusedMutex);
        auto it = fusedResults.find(handle);
        if (it == fusedResults.end()) return;
        holder.emplace(std::move(it->second));
        fusedResults.erase(it);
    }
    // Freeing the result vectors costs tens of ms; do it off the caller's path.
    try {
        std::thread([holder = std::move(*holder)]() mutable {}).detach();
    } catch (...) {
    }
}

} // namespace photon::esd4d
#endif // PHOTON_DISCOVER_TUNABLES
