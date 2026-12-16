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

BurstAlignment::BurstAlignment(BurstState& state, std::vector<std::size_t> order, AlignmentPreview preview)
    : motion_(state.options.motion), frames_(state.frames), order_(std::move(order)) {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    if (!state.useHalide) return;

    const auto& options = state.options;
    auto noise = state.result.appliedNoise;
    noise.s *= options.alignmentNoiseScale;
    noise.o *= options.alignmentNoiseScale;
    alignmentTimings_ = options.alignmentWorkerTimings;
    previewOverlap_ = preview.repairs.valid();

    std::vector<std::promise<Warp>> slots(order_.size());
    for (auto& slot : slots) fields_.push_back(slot.get_future());
    auto sharedSlots = std::make_shared<std::vector<std::promise<Warp>>>(std::move(slots));
    auto sharedPreview = std::make_shared<AlignmentPreview>(std::move(preview));
    {
        std::lock_guard lock(repairMutex_);
        repairFrame_ = std::move(state.repairFrame);
        repairReady_ = !previewOverlap_;
    }

    // Build the one shared matcher (reference pyramid) on a builder thread.
    // estimate() only reads the finished pyramid and its scratch buffers are
    // thread-local, so workers may match concurrently once it is published;
    // building on one thread also initializes the Halide runtime serially.
    // Workers decode their claimed frames first and wait for the matcher, so
    // the build overlaps decode and the merge-thread queue setup. The
    // reference is moved/copied here because releaseReferenceForMerge may
    // clear frames_.front().pixels while the builder is still running.
    std::vector<std::uint16_t> reference;
    if (previewOverlap_) reference = std::move(sharedPreview->reference);
    else reference = std::move(frames_.front().pixels);
    builder_ = std::thread([this, &options, noise, reference = std::move(reference)]() mutable {
        normalizeRowThreads() = 1;
        const auto buildStart = CaptureTimings::Clock::now();
        try {
            matcher_ = std::make_unique<PreciseAlignment>(options, reference, noise);
        } catch (...) {
            std::lock_guard lock(readyMutex_);
            buildError_ = std::current_exception();
        }
        pyramidNanos_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            CaptureTimings::Clock::now() - buildStart)
                            .count();
        {
            std::lock_guard lock(readyMutex_);
            matcherReady_ = true;
        }
        readyCv_.notify_all();
    });

    // Trial: two workers, not the old four. Each claims frames dynamically,
    // decodes its own frame, applies the authoritative repair gate, estimates,
    // and publishes into the indexed slots; merge consumption order and all
    // kernels/parameters are unchanged. refineNet's shared network object is
    // not assumed reentrant, so that configuration stays serial.
    const std::size_t workerCount = options.tunables.refineNet ? 1 : 2;
    for (std::size_t w = 0; w < workerCount; ++w) {
        workers_.emplace_back([this, &options, noise, sharedSlots, sharedPreview]() {
            // Workers already parallelize across frames; row-parallel decode
            // inside a worker would oversubscribe the cores.
            normalizeRowThreads() = 1;
            auto& slots = *sharedSlots;
            while (!stop_.load()) {
                const std::size_t i = nextClaim_.fetch_add(1);
                if (i >= order_.size()) break;
                bool published = false;
                try {
                    auto waitForMatcher = [&]() {
                        std::unique_lock lock(readyMutex_);
                        readyCv_.wait(lock, [&] { return matcherReady_ || stop_.load(); });
                        if (buildError_) std::rethrow_exception(buildError_);
                        if (!matcher_) throw std::runtime_error("Alignment stopped before matcher was ready");
                    };
                    auto waitForRepair = [&]() {
                        std::unique_lock lock(repairMutex_);
                        repairCv_.wait(lock, [&] { return repairReady_ || repairError_ || stop_.load(); });
                        if (repairError_) std::rethrow_exception(repairError_);
                        if (!repairReady_) throw std::runtime_error("Alignment stopped before repairs were ready");
                        return repairFrame_;
                    };

                    auto& frame = frames_[order_[i]];
                    const auto decodeStart = CaptureTimings::Clock::now();
                    // Unpack into private storage. The verifier may still be reading
                    // the original packed bytes or normalized plane until get().
                    std::vector<std::uint16_t> decoded;
                    if (frame.hasPacked()) decoded = frame.unpackRaw10(options.sensor);
                    decodeNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        CaptureTimings::Clock::now() - decodeStart)
                                        .count();

                    std::optional<Warp> early;
                    FrameRepair repair;
                    if (previewOverlap_ && i == 0) {
                        // Exactly the first claimed frame keeps the old preview
                        // semantics: provisional repairs + early estimate, then
                        // wait for the authoritative repair plan. Other workers
                        // decode meanwhile but cannot estimate past the gate.
                        waitForMatcher();
                        const auto matchStart = CaptureTimings::Clock::now();
                        early = matchPreview(*matcher_, options, noise, *sharedPreview, frame, decoded);
                        matchNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           CaptureTimings::Clock::now() - matchStart)
                                           .count();
                        const auto waitStart = CaptureTimings::Clock::now();
                        FrameRepair authoritative = sharedPreview->repairs.get();
                        repairWaitNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                CaptureTimings::Clock::now() - waitStart)
                                                .count();
                        {
                            std::lock_guard lock(repairMutex_);
                            repairFrame_ = std::move(authoritative);
                            repairReady_ = true;
                            repairError_ = nullptr;
                        }
                        repairCv_.notify_all();
                        *sharedPreview = {};
                        repair = waitForRepair();
                    } else {
                        repair = waitForRepair();
                    }
                    if (!decoded.empty()) frame.useDecodedRaw10(std::move(decoded));
                    if (repair) repair(frame, order_[i]);
                    if (!early) {
                        waitForMatcher();
                        const auto matchStart = CaptureTimings::Clock::now();
                        early = matcher_->estimate(frame, options, noise);
                        matchNanos_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           CaptureTimings::Clock::now() - matchStart)
                                           .count();
                    }
                    // Publishing the field hands the Bayer frame over to the merge thread.
                    slots[i].set_value(std::move(*early));
                    published = true;
                } catch (...) {
                    if (!published) {
                        try {
                            slots[i].set_exception(std::current_exception());
                        } catch (...) {
                        }
                    }
                    {
                        std::lock_guard lock(repairMutex_);
                        if (i == 0 && previewOverlap_ && !repairReady_)
                            repairError_ = std::current_exception();
                    }
                    stop_.store(true);
                    readyCv_.notify_all();
                    repairCv_.notify_all();
                    break;
                }
            }
        });
    }
#endif
}

BurstAlignment::~BurstAlignment() {
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
    stop_.store(true);
    readyCv_.notify_all();
    repairCv_.notify_all();
    if (builder_.joinable()) builder_.join();
    for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    if (alignmentTimings_) {
        alignmentTimings_->add("referencePyramid", CaptureTimings::Duration(pyramidNanos_));
        if (previewOverlap_)
            alignmentTimings_->add("hotPixelWait", CaptureTimings::Duration(repairWaitNanos_.load()));
        alignmentTimings_->add("decodeRaw10", CaptureTimings::Duration(decodeNanos_.load()));
        alignmentTimings_->add("matchFrames", CaptureTimings::Duration(matchNanos_.load()));
    }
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
    else if (!workers_.empty()) warp = fields_[nextPosition_].get();
#endif
    ++nextPosition_;
    return MatchedFrame{index, std::move(frame), std::move(warp)};
}

} // namespace photon::esd4d
