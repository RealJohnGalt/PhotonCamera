#include "BurstPipeline.hpp"
#include "Alignment.hpp"
#include "normalizeRaw.hpp"
#include <chrono>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace photon::esd4d {

#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
namespace {
// Neither the detector nor the merge may see provisional repairs. Reuse the
// private RAW10 decode for the merge by restoring just the touched samples.
Warp matchPreview(const PreciseAlignment& matcher, const BurstOptions& options, NoiseModel noise,
                  const AlignmentPreview& preview, BurstFrame& frame, std::vector<std::uint16_t>& decoded) {
    if (decoded.empty() && !frame.pixels.empty()) {
        // Already-normalized frame: apply provisional repairs in place, estimate, then
        // restore the touched samples (same pattern as the decoded branch below) instead
        // of copying the whole plane.
        std::vector<std::uint16_t> original;
        original.reserve(preview.sites.size());
        for (auto site : preview.sites) original.push_back(frame.pixels[site]);
        preview.applyHistory(frame);
        auto warp = matcher.estimate(frame, options, noise);
        for (size_t j = 0; j < original.size(); ++j) frame.pixels[preview.sites[j]] = original[j];
        return warp;
    }
    if (decoded.empty()) {
        auto copy = frame;
        preview.applyHistory(copy);
        return matcher.estimate(copy, options, noise);
    }
    BurstFrame first;
    first.layerMultiplier = frame.layerMultiplier;
    first.exposureNs = frame.exposureNs;
    first.homography = frame.homography;
    first.useDecodedRaw10(std::move(decoded));
    std::vector<std::uint16_t> original;
    original.reserve(preview.sites.size());
    for (auto site : preview.sites) original.push_back(first.pixels[site]);
    preview.applyHistory(first);
    auto warp = matcher.estimate(first, options, noise);
    decoded = std::move(first.pixels);
    for (size_t j = 0; j < original.size(); ++j) decoded[preview.sites[j]] = original[j];
    return warp;
}
} // namespace
#endif

BurstAlignment::BurstAlignment(BurstState& state, std::vector<std::size_t> order, AlignmentPreview preview,
                               bool launchBuilderNow)
    : motion_(state.options.motion), frames_(state.frames), order_(std::move(order)) {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    if (!state.useHalide) return;

    std::vector<std::promise<Warp>> slots(order_.size());
    for (auto& slot : slots) fields_.push_back(slot.get_future());
    sharedSlots_ = std::make_shared<std::vector<std::promise<Warp>>>(std::move(slots));
    sharedPreview_ = std::make_shared<AlignmentPreview>(std::move(preview));
    // The builder may outlive releaseReferenceForMerge()'s clearing of the
    // reference frame, so it reads this copy (the preview's repaired plane
    // when staging a hot-pixel preview).
    reference_ = sharedPreview_->repairs.valid() ? sharedPreview_->reference
                                                  : frames_.front().pixels;
    alignmentTimings_ = state.options.alignmentWorkerTimings;
    if (launchBuilderNow) launchBuilder(state.options, state.result.appliedNoise);
#endif
}

#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
void BurstAlignment::launchBuilder(const BurstOptions& options, NoiseModel noise) {
    if (builderLaunched_.exchange(true)) return;
    noise.s *= options.alignmentNoiseScale;
    noise.o *= options.alignmentNoiseScale;
    builderNoiseAware_ = noise.s > 0 || noise.o > 0;
    // Build the shared matcher (reference pyramid) on its own thread.
    // Building on one thread initializes the Halide runtime serially before
    // any estimate() call. Only the noise *boolean* baked into the pyramid
    // variant depends on the model passed here; estimate() itself always
    // receives the final noise from startWorkers(). If the two booleans
    // disagree, the worker rebuilds with the final model (same result as
    // building late, just without the overlap).
    builder_ = std::thread([this, &options, noise, reference = reference_]() mutable {
        const auto buildStart = CaptureTimings::Clock::now();
        try {
            matcher_ = std::make_unique<PreciseAlignment>(options, reference, noise);
        } catch (...) {
            std::lock_guard lock(readyMutex_);
            buildError_ = std::current_exception();
        }
        pyramidNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                             CaptureTimings::Clock::now() - buildStart)
                             .count();
        {
            std::lock_guard lock(readyMutex_);
            matcherReady_ = true;
        }
        readyCv_.notify_all();
    });
}
#endif

void BurstAlignment::startWorkers(const BurstOptions& options, NoiseModel noise, FrameRepair repair) {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    if (workersLaunched_ || !sharedSlots_) return;
    workersLaunched_ = true;
    launchBuilder(options, noise);
    noise.s *= options.alignmentNoiseScale;
    noise.o *= options.alignmentNoiseScale;
    const bool finalNoiseAware = noise.s > 0 || noise.o > 0;

    worker_ = std::thread([this, &options, noise, finalNoiseAware, repair = std::move(repair),
                           sharedSlots = sharedSlots_, sharedPreview = sharedPreview_]() mutable {
        normalizeRowThreads() = 1;
        auto& slots = *sharedSlots;
        auto& preview = *sharedPreview;
        std::size_t i = 0;
        try {
            {
                std::unique_lock lock(readyMutex_);
                readyCv_.wait(lock, [&] { return matcherReady_ || stop_.load(); });
                if (buildError_) std::rethrow_exception(buildError_);
                if (!matcher_) throw std::runtime_error("Alignment stopped before matcher was ready");
            }
            std::unique_ptr<PreciseAlignment> rebuilt;
            const PreciseAlignment* matcher = matcher_.get();
            if (builderNoiseAware_ != finalNoiseAware) {
                // Early build used the sensor-noise boolean; the final model
                // disagrees, so rebuild exactly as the late path would have.
                const auto rebuildStart = CaptureTimings::Clock::now();
                rebuilt = std::make_unique<PreciseAlignment>(options, reference_, noise);
                pyramidNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     CaptureTimings::Clock::now() - rebuildStart)
                                     .count();
                matcher = rebuilt.get();
            }
            const auto loopStart = CaptureTimings::Clock::now();
            CaptureTimings::Duration decodeTime{}, repairWait{};
            const bool overlap = preview.repairs.valid();
            for (; i < order_.size() && !stop_.load(); ++i) {
                auto& frame = frames_[order_[i]];
                auto decodeStart = CaptureTimings::Clock::now();
                // Unpack into private storage. The verifier may still be reading
                // the original packed bytes or normalized plane until get().
                std::vector<std::uint16_t> decoded;
                if (frame.hasPacked()) decoded = frame.unpackRaw10(options.sensor);
                std::optional<Warp> early;
                if (preview.repairs.valid()) {
                    decodeTime += CaptureTimings::Clock::now() - decodeStart;
                    early = matchPreview(*matcher, options, noise, preview, frame, decoded);
                    const auto waitStart = CaptureTimings::Clock::now();
                    repair = preview.repairs.get();
                    decodeStart = CaptureTimings::Clock::now();
                    repairWait = decodeStart - waitStart;
                    preview = {};
                }
                if (!decoded.empty()) frame.useDecodedRaw10(std::move(decoded));
                if (repair) repair(frame, order_[i]);
                decodeTime += CaptureTimings::Clock::now() - decodeStart;
                // Publishing the field hands the Bayer frame over to the merge thread.
                slots[i].set_value(early ? std::move(*early) : matcher->estimate(frame, options, noise));
            }
            if (auto* timings = options.alignmentWorkerTimings) {
                const auto done = CaptureTimings::Clock::now();
                if (overlap) timings->add("hotPixelWait", repairWait);
                timings->add("decodeRaw10", decodeTime);
                timings->add("matchFrames", done - loopStart - decodeTime - repairWait);
            }
        } catch (...) {
            if (i < slots.size()) {
                try {
                    slots[i].set_exception(std::current_exception());
                } catch (...) {
                }
            }
        }
    });
#else
    (void)options;
    (void)noise;
    (void)repair;
#endif
}

BurstAlignment::~BurstAlignment() {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    stop_.store(true);
    readyCv_.notify_all();
    if (builder_.joinable()) builder_.join();
    if (worker_.joinable()) worker_.join();
    if (alignmentTimings_)
        alignmentTimings_->add("referencePyramid", CaptureTimings::Duration(pyramidNanos_.load()));
#endif
}

void BurstAlignment::releaseReferenceForMerge() {
    // An external motion provider can read the reference on every invocation.
    if (!motion_) std::vector<std::uint16_t>().swap(frames_.front().pixels);
}

std::optional<MatchedFrame> BurstAlignment::awaitNextFrame() {
    if (nextPosition_ == order_.size()) return std::nullopt;
    const auto index = order_[nextPosition_];
    auto& frame = frames_[index];
    Warp warp;
    if (motion_) warp = motion_(index, frames_.front(), frame);
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    else if (workersLaunched_) warp = fields_[nextPosition_].get();
#endif
    ++nextPosition_;
    return MatchedFrame{index, std::move(frame), std::move(warp)};
}

} // namespace photon::esd4d
