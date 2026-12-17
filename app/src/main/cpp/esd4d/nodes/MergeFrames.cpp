#ifndef PHOTON_ESD4D_MERGEFRAMES_NODE
#define PHOTON_ESD4D_MERGEFRAMES_NODE

#include "framework/tuning/Annotations.hpp"

namespace photon::esd4d {

enum class HalideMergeSampling {
    cubic TUNABLE_LABEL("CFA cubic (sharp subpixel)"),
    bilinear TUNABLE_LABEL("CFA bilinear (subpixel)"),
    lanczos2 TUNABLE_LABEL("CFA Lanczos-2"),
    nearest TUNABLE_LABEL("Texel nearest (rounded)"),
    texel TUNABLE_LABEL("Texel legacy (floor)"),
};

enum class MergeType {
    current TUNABLE_LABEL("Current"),
    cfaCoverage TUNABLE_LABEL("CFA coverage"),
    rapid TUNABLE_LABEL("Rapid"),
    phased TUNABLE_LABEL("Phased"),
};

struct MergeFramesSettings {
    TUNABLE_OPTION("Alignment", "Halide merge sampling",
            "Without gyro: cubic and Lanczos preserve fine detail; bilinear smooths more. Interpolated "
            "greens share their physical quincunx lattice while retaining distinct CFA positions. "
            "Residual fusion uses the matching sampling model")
    HalideMergeSampling halideMergeSampling = HalideMergeSampling::lanczos2;

    TUNABLE_OPTION("Alignment", "Halide interpolate motion",
            "Experimental: interpolate vectors at their patch centers and sample the CFA once, instead of "
            "blending four warped samples")
    bool halideInterpolateMotion = false;

    TUNABLE("Merge", "CFA residual fusion",
            "Experimental Halide merge without gyro: 0 keeps the selected sampler; 0.5 tests regularized "
            "CFA residual reconstruction at 1x. Uses one interpolated motion vector and retains robust "
            "merge rejection. Higher values can amplify noise and ringing",
            0, 1, 0.05)
    float cfaResidualFusion = 0.0f;

    TUNABLE_OPTION("Merge", "Merge type",
            "Vulkan burst merge. Current uses the configured sampler and robustness settings. "
            "CFA coverage weights same-color samples by coverage and agreement. "
            "Rapid reconstructs directly from subpixel Bayer samples along edges. "
            "Phased combines Rapid detail with a steadier merge in noisy areas. Uses more GPU time and memory")
    MergeType mergeType = MergeType::phased;

    TUNABLE_OPTION("Merge", "CFA residual robustness",
            "Track locally accepted frame weights to reduce unmerged blotches, independently of CFA "
            "residual fusion strength. Off restores the original robustness for comparison")
    bool cfaResidualRobustness = true;

    TUNABLE_OPTION("Merge", "Export denoiser support",
            "Pass local frame counts from equal-exposure bursts to Tangent Detail and other supported denoisers. "
            "This lets them adjust noise reduction where fewer frames contributed to the merge")
    bool exportDenoiseSupport = true;

    TUNABLE_OPTION("Merge", "Mapped Vulkan Bayer input (legacy)",
            "Retained for replay compatibility. Image-based merge always stages Bayer uploads")
    bool mappedBayerInput = false;

    TUNABLE("Merge", "Network merge noise multiplier",
            "Scales the noise model fed to the kernel network",
            0.1, 20.0, 0.05)
    float noiseMpy = 1.0f;
};

} // namespace photon::esd4d
#endif

#ifndef PHOTON_DISCOVER_TUNABLES
#include "BurstPipeline.hpp"
#include "EsdShaders.hpp"
#include "KernelMap.hpp"
#include "esd4d/MergeQueue.hpp"
#include <algorithm>
#include <cmath>
#include <thread>
#include <utility>

namespace photon::esd4d {
namespace {
class MergeFrames final : public BurstNode {
    void run(BurstState&) override;
};

using WarpShader = shaders::warp;
using CombineShader = shaders::combine;

gpu::ShaderAsset<shaders::warp> warpShader(const Warp& warp, bool cfaCoverage) {
    using namespace assets;
    if (warp.motionModel == MotionModel::flowNet) return cfaCoverage ? warp_coverage_flow : warp_flow;
    if (warp.motionModel == MotionModel::gyro) return cfaCoverage ? warp_coverage_gyro : warp_gyro;
    if (cfaCoverage) return warp_coverage;

    auto fieldVariant = [&](auto tiles, auto interpolated, auto residual) {
        if (warp.residualStrength > 0) return residual;
        return warp.interpolateMotion ? interpolated : tiles;
    };
    switch (warp.sampling) {
    case HalideMergeSampling::texel: return warp_floor;
    case HalideMergeSampling::nearest: return fieldVariant(warp_1_0, warp_1_1, warp_1_residual);
    case HalideMergeSampling::bilinear: return fieldVariant(warp_2_0, warp_2_1, warp_2_residual);
    case HalideMergeSampling::cubic: return fieldVariant(warp_3_0, warp_3_1, warp_3_residual);
    case HalideMergeSampling::lanczos2: return fieldVariant(warp_4_0, warp_4_1, warp_4_residual);
    }
    throw std::invalid_argument("Unknown CFA sampler");
}

gpu::ShaderAsset<CombineShader> combineShader(CombineMode mode) {
    // CFA coverage uses combine_pooled.comp with CFA_COVERAGE enabled.
    if (mode == CombineMode::coverage) return assets::combine_coverage;
    if (mode == CombineMode::scheduled) return assets::combine_scheduled;
    // The robust shader is combine_pooled.comp on Android and combine.comp on desktop.
    return assets::combine;
}

template <class Parameters>
void setMotion(Parameters& p, const Geometry& g, const Warp& field, float exposure) {
    p.rawHalf = {g.rawHalfWidth, g.rawHalfHeight};
    p.cfaShift = {g.shiftX, g.shiftY};
    p.alignmentSize = {field.fieldWidth, field.fieldHeight};
    p.tileSize = field.tile;
    p.exposure = exposure;
    p.cfaNoiseS = field.sensorNoiseS;
    p.cfaNoiseO = field.sensorNoiseO;
    for (int col = 0; col < 3; ++col)
        std::copy_n(field.homography.data() + 3 * col, 3, p.gyroHomography[col].begin());
}

template <class Program>
void setWarpParameters(Program& warp, const Geometry& g, const Warp& field, float exposure) {
    WarpShader::Parameters p{};
    setMotion(p, g, field, exposure);
    p.cfaResidualStrength = field.residualStrength;
    warp.setVars(p);
}

template <class Program>
void setCombineParameters(Program& combine, const MergeQueue::Recording& frame, float noiseS, float noiseO,
                          float exposure) {
    const auto& g = frame.geometry;
    combine.setVar(CombineShader::rawHalf, {g.rawHalfWidth, g.rawHalfHeight});
    combine.setVar(CombineShader::cfaShift, {g.shiftX, g.shiftY});
    combine.setVar(CombineShader::kernelSize, {g.kernelWidth, g.kernelHeight});
    combine.setVar(CombineShader::noiseS, noiseS);
    combine.setVar(CombineShader::noiseO, noiseO);
    combine.setVar(CombineShader::exposure, exposure);
    combine.setVar(CombineShader::frameIndex, frame.frameIndex);
    combine.setVar(CombineShader::squaredSupportEnabled, uint32_t(frame.trackSupport));
    combine.setVar(CombineShader::weight, 1.f / frame.exposureCount);
}
void recordRapid(MergeQueue::Recording& gpu, const Warp& field, float noiseS, float noiseO, float exposure) {
    gpu.mark("rapid");
    using T = shaders::rapid;
    const auto asset = field.motionModel == MotionModel::flowNet ? assets::rapid_flow :
                       field.motionModel == MotionModel::gyro ? assets::rapid_gyro : assets::rapid;
    T::Parameters p{};
    setMotion(p, gpu.geometry, field, exposure);
    p.noiseS = noiseS;
    p.noiseO = noiseO;
    p.frameIndex = gpu.frameIndex;
    p.squaredSupportEnabled = gpu.trackSupport;
    const auto w = gpu.previous->getX(), h = gpu.previous->getY();
    auto dispatch = [&](TensorPass& pass, const MergeImage& output) {
        auto program = pass.useWorkgroups(gpu.gpu, *gpu.sequence, asset, {(w+15)/16, (h+7)/8, 1});
        program.setVars(p);
        program.bindInputs(T::Base(gpu.previous), T::Source(gpu.source), T::Motion(gpu.motion),
                           T::Reference(gpu.rapid.reference), T::Stencil(gpu.rapid.stencil),
                           T::Support(gpu.support), T::SquaredSupport(gpu.squaredSupport))
               .writeTo(T::Output(output));
    };
    dispatch(gpu.combinePass, gpu.next);
    if (gpu.aligned && !gpu.guardNext) { // Phased inspects the actual guarded warp instead.
        p.inspectProxy = 1;
        dispatch(gpu.warpPass, gpu.aligned);
    }
}

void recordWarpAndCombine(MergeQueue::Recording& gpu, CombineMode mode, const Warp* field,
                          float noiseS, float noiseO, float exposure) {
    auto samples = gpu.source;
    if (field) {
        gpu.mark("warp");
        auto warp = gpu.useProgram(gpu.warpPass, warpShader(*field, mode == CombineMode::coverage));
        setWarpParameters(warp, gpu.geometry, *field, exposure);
        // Packed replay can supply just the merge noise model, including for an identity warp.
        if (mode == CombineMode::coverage && field->sensorNoiseS == 0 && field->sensorNoiseO == 0) {
            warp.setVar(WarpShader::cfaNoiseS, noiseS);
            warp.setVar(WarpShader::cfaNoiseO, noiseO);
        }
        warp.bindInputs(WarpShader::Source(gpu.source), WarpShader::Accumulator(gpu.guardNext ? gpu.guardPrevious : gpu.previous),
                        WarpShader::Motion(gpu.motion), WarpShader::DestinationCoverage(gpu.alignedCoverage))
            .writeTo(WarpShader::Destination(gpu.aligned));
        gpu.publishWarp();
        samples = gpu.aligned;
    }
    if (mode == CombineMode::phased) {
        gpu.mark("phasedGuard");
        using Guard = shaders::phased_guard;
        auto guard = gpu.useProgram(gpu.guardPass, assets::phased_guard);
        guard.setVar(Guard::rawHalf, {gpu.geometry.rawHalfWidth, gpu.geometry.rawHalfHeight});
        guard.setVar(Guard::cfaShift, {gpu.geometry.shiftX, gpu.geometry.shiftY});
        guard.setVar(Guard::noiseS, noiseS);
        guard.setVar(Guard::noiseO, noiseO);
        guard.setVar(Guard::exposure, exposure);
        guard.setVar(Guard::frameIndex, gpu.frameIndex);
        guard.bindInputs(Guard::Base(gpu.guardPrevious), Guard::Aligned(samples),
                         Guard::Stencil(gpu.rapid.stencil), Guard::Support(gpu.guardSupport),
                         Guard::SquaredSupport(gpu.guardSquares)).writeTo(Guard::Output(gpu.guardNext));
        return;
    }
    gpu.mark("combine");
    auto combine = gpu.useProgram(gpu.combinePass, combineShader(mode));
    setCombineParameters(combine, gpu, noiseS, noiseO, exposure);
    combine.bindInputs(CombineShader::Base(gpu.previous), CombineShader::Aligned(samples),
                       CombineShader::Support(gpu.support), CombineShader::KernelMap(gpu.kernelMap),
                       CombineShader::AlignedCoverage(gpu.alignedCoverage), CombineShader::LaneSupport(gpu.laneSupport),
                       CombineShader::SquaredSupport(gpu.squaredSupport))
           .writeTo(CombineShader::Output(gpu.next));
}
} // namespace

void MergeFrames::run(BurstState& state) {
    const auto& options = state.options;
    const auto& settings = options.tunables;
    const auto& geometry = state.result.geometry;
    const auto noise = state.result.appliedNoise;
    const bool phased = settings.mergeType == MergeType::phased;
    const bool useRapid = phased || settings.mergeType == MergeType::rapid;
    const auto mode = phased ? CombineMode::phased : useRapid ? CombineMode::rapid :
        combineMode(settings.cfaResidualRobustness, settings.mergeType == MergeType::cfaCoverage);
    if (!useRapid) {
        state.result.kernelSigma = settings.noiseMpy * std::sqrt(.5 * noise.s + noise.o);
        state.result.kernelMap = inferKernelMap(state.context, state.reference.guide, kernelLumaWidth(geometry),
                                                geometry.rawHalfHeight + geometry.shiftY, state.result.kernelSigma);
        state.mark("GenerateKernelMap");
    }
    std::exchange(state.reference.guide, {});

    auto& alignment = state.alignment.value();
    const bool track = supportsCounts(mode) && settings.exportDenoiseSupport && state.frames.size() > 1 &&
        std::all_of(state.frames.begin(), state.frames.end(), [&](const BurstFrame& f) {
            return f.layerMultiplier == state.frames.front().layerMultiplier;
        });
    if (state.mergeAllocator.joinable()) state.mergeAllocator.join();
    if (state.mergeAllocationError) std::rethrow_exception(state.mergeAllocationError);
    std::shared_ptr<MergeQueue> queue;
    if (state.mergeQueue && state.mergeQueue->mode() == mode &&
        state.mergeQueue->mergeGeometry().rawHalfWidth == geometry.rawHalfWidth &&
        state.mergeQueue->mergeGeometry().rawHalfHeight == geometry.rawHalfHeight &&
        state.mergeQueue->mergeGeometry().shiftX == geometry.shiftX &&
        state.mergeQueue->mergeGeometry().shiftY == geometry.shiftY &&
        state.mergeQueue->mergeGeometry().kernelWidth == geometry.kernelWidth &&
        state.mergeQueue->mergeGeometry().kernelHeight == geometry.kernelHeight) {
        queue = std::move(state.mergeQueue);
        if (useRapid && options.timings) state.mark("allocateMergeImages");
        queue->stageReference(std::exchange(state.reference.quads, {}), state.result.kernelMap,
                              float(noise.s), float(noise.o), options.timings, options.mergeGpuTimings);
    } else {
        state.mergeQueue.reset();
        queue = std::make_shared<MergeQueue>(state.context, geometry, std::exchange(state.reference.quads, {}),
                         state.result.kernelMap, mode, track, float(noise.s), float(noise.o), bool(options.inspectMerge),
                         options.timings, options.mergeGpuTimings);
    }
    state.mark(useRapid ? "submitAndWaitRapidCache" : "referenceUpload");
    alignment.releaseReferenceForMerge();
    const float strength = std::exp2(options.mergeStrength);
    const float noiseS = float(std::max(noise.s * strength, 1e-10));
    const float noiseO = float(std::max(noise.o * strength, 1e-10));
    state.mark("releaseReference");

    while (auto matched = alignment.awaitNextFrame()) {
        state.mark("alignmentWait");
        const auto& frame = matched->frame;
        queue->packBayer(options.sensor, frame.pixels, frame.format, state.reference.exposure, options.timings);
        auto& field = matched->warp;
        if (phased) {
            // The stable branch blends four warped samples, not four vectors.
            field.sampling = HalideMergeSampling::lanczos2;
            field.interpolateMotion = false;
            field.residualStrength = 0;
        } else if (state.useHalide) {
            field.sampling = settings.halideMergeSampling;
            field.interpolateMotion = settings.halideInterpolateMotion;
            field.residualStrength = settings.cfaResidualFusion;
        }
        if (!options.motion && frame.homography) {
            field.motionModel = MotionModel::gyro;
            field.homography = *frame.homography;
        }
        field.sensorNoiseS = float(noise.s);
        field.sensorNoiseO = float(noise.o);
        const float exposure = frame.exposure();
        if (options.inspectMotion) options.inspectMotion(matched->index, field);
        auto gpu = queue->beginFrame(&field, noiseS, noiseO, exposure, options.mergeGpuTimings);

        if (useRapid) recordRapid(gpu, field, noiseS, noiseO, exposure);
        if (!useRapid || phased) recordWarpAndCombine(gpu, mode, &field, noiseS, noiseO, exposure);
        const float weight = 1.f / gpu.exposureCount;
        queue->submit(gpu);
        if (options.inspectMerge) {
            auto planes = queue->inspect(gpu);
            options.inspectMerge(matched->index, weight, noiseS, noiseO,
                                 planes[0]->data(), planes[1]->data(), planes[2]->data());
        }
        state.mark("recordAndSubmit");
        // Freeing the ~25 MB frame plane (munmap) serialized on the merge
        // thread for ~4 ms/frame. The pixels are already packed into slot
        // staging and submitted, so destroy off-loop like queue teardown;
        // thread-creation failure falls back to immediate destruction.
        try {
            std::thread([owned = std::move(matched)]() mutable {}).detach();
        } catch (...) {
        }
        state.mark("releaseFrame");
    }
    state.mark("alignmentWait");
    if (phased && state.frames.size() > 1) {
        queue->finishPhased(float(noise.s), float(noise.o), options.timings, options.mergeGpuTimings);
        state.mark("phasedSelect");
    }
    if (options.normalizedBayerDst)
        queue->normalizedBayerInto(options.timings, options.normalizedBayerDst);
    else
        state.result.normalizedBayer = queue->normalizedBayer(options.timings);
    state.mark("unpackOutput");
    if (track) {
        auto info = std::make_shared<DenoiseSupport>();
        info->width = geometry.rawHalfWidth + geometry.shiftX;
        info->height = geometry.rawHalfHeight + geometry.shiftY;
        info->frames = int(state.frames.size());
        info->singleFrameNoise = {float(noise.s), float(noise.o)};
        // Defer the support download: the resolver keeps the queue alive and
        // runs at first post use (TangentDetail / sparse NLM), overlapping
        // already-submitted post GPU work instead of stalling the merge tail.
        info->resolveEffective = [queue](const DenoiseSupport& self) {
            self.effective = queue->effectiveCounts();
            // Clearing the resolver below would destroy this lambda (and its
            // queue capture) on the post thread, stalling first post use on
            // queue teardown (fence waits + plane frees, ~40 ms). Hand the
            // queue to a detached destroyer first, like burst teardown;
            // thread-creation failure falls back to immediate destruction.
            auto owned = queue;
            try {
                std::thread([owned = std::move(owned)]() mutable {}).detach();
            } catch (...) {
            }
            self.resolveEffective = nullptr;
        };
        state.result.denoiseSupport = std::move(info);
        state.mark("exportDenoiseSupport");
    }
    // Destroying the queue waits slot fences and frees its tensors. The
    // merged output is already read back above, so do that off the burst
    // critical path instead of stalling the next stages on teardown.
    try {
        std::thread([owned = std::move(queue)]() mutable {}).detach();
    } catch (...) {
    }
}

// Packed replay may supply samples that are already aligned.
void mergeStagedFrame(MergeQueue& queue, CombineMode mode, const Warp* field, float noiseS, float noiseO,
                      float exposure, CaptureTimings* gpuTimings) {
    auto gpu = queue.beginFrame(field, noiseS, noiseO, exposure, gpuTimings);
    recordWarpAndCombine(gpu, mode, field, noiseS, noiseO, exposure);
    queue.submit(gpu);
}

PHOTON_NODE(MergeFrames, ());
} // namespace photon::esd4d
#endif // PHOTON_DISCOVER_TUNABLES
