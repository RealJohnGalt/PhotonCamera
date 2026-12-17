#include "postpipeline/PostGraph.hpp"
#include "framework/kompute/GpuTimings.hpp"
#include "tangent_impulse.hpp"
#include "tangent_gradient.hpp"
#include "tangent_tensor.hpp"
#include "tangent_guide.hpp"
#include "tangent_line.hpp"
#include "tangent_near.hpp"
#include "tangent_far.hpp"
#include "tangent_reconstruct.hpp"
#include <array>

namespace photon::post {
namespace {
class TangentDetail final : public PostNode {
    void run(PostState& s) override;
};
} // namespace

void TangentDetail::run(PostState& s) {
    using namespace shaders;
    if (s.settings.noiseS <= 0 && s.settings.noiseO <= 0) return;
    // The scalar model already describes the merge. With per-quad support,
    // each noise estimate divides the single-frame variance by its local count.
    // Diagnostic sub-marks (log-only): partition this node's CPU wall between
    // support resolution, counts upload, impulse dispatch, scratch allocation
    // and the remaining dispatches. The renderer's TangentDetail mark keeps
    // only the remainder after the last sub-mark.
    auto subMark = [&s](const char* stage) {
        if (s.wallTimings) s.wallTimings->mark(stage);
    };
    const auto* support = s.validDenoiseSupport();
    subMark("TangentResolve");
    const auto noise = s.settings.denoiseVariance(support);
    const auto counts = support ? s.uploadR32f(support->effective, {support->width, support->height})
                                : s.uploadR32f({1.f}, {1, 1});
    subMark("TangentCounts");

    // Background pre-allocation (alternate/scratch/guide) finishes here at
    // the latest; TangentClean measures any remaining exposed wait.
    s.joinTangentAllocator();
    const auto clean = s.nextRgb();
    subMark("TangentClean");
    auto impulse = s.passes.useProgram<tangent_impulse>();
    impulse.setVar(tangent_impulse::NoiseModel, noise);
    impulse.setVar(tangent_impulse::SensorGain, s.settings.sensorGains());
    impulse.setVar(tangent_impulse::Shift, s.kernelOrigin);
    subMark("TangentImpulseSetup");
    impulse.bindInputs(tangent_impulse::Source(s.rgb), tangent_impulse::Counts(counts)).writeTo(clean);
    s.rgb = clean;
    // Submit counts+impulse now: the scratch/guide allocations below take
    // ~70 ms of CPU, during which the GPU would otherwise drain the AMaZE
    // backlog and idle. Same queue, same dispatch order - only the chunk
    // boundary moves. Re-open the GPU timing span for the remainder.
    s.submitChunk();
    if (s.gpuTimings) s.gpuTimings->begin("TangentDetail");
    subMark("TangentImpulse");

    // Keep clean for the final two-band reconstruction. Reuse the other RGB
    // buffer for the gradient, near pass and final output. Allocate scratch
    // first, record gradient+tensor and submit, then allocate guide: the
    // ~40 ms guide allocation then overlaps the queued AMaZE/impulse/tensor
    // GPU work instead of serializing before submission. Same buffers, peak
    // memory and dispatch order - only the chunk boundary moves.
    const auto output = s.nextRgb();
    const auto scratch = s.tangentScratch.memory ? s.tangentScratch : s.rgba(s.image);
    subMark("TangentAllocScratch");
    s.passes.useProgram<tangent_gradient>().bindInputs(tangent_gradient::Source(clean)).writeTo(output);
    s.passes.useProgram<tangent_tensor>().bindInputs(tangent_tensor::Source(output)).writeTo(scratch);
    subMark("TangentTensorRecord");
    s.submitChunk();
    if (s.gpuTimings) s.gpuTimings->begin("TangentDetail");
    const auto guide = s.tangentGuide.memory ? s.tangentGuide : s.rgba(s.image);
    subMark("TangentAllocGuide");
    s.passes.useProgram<tangent_guide>().bindInputs(tangent_guide::Source(scratch)).writeTo(guide);

    s.passes.useProgram<tangent_line>()
        .bindInputs(tangent_line::Source(clean), tangent_line::Guide(guide)).writeTo(scratch);
    s.passes.useProgram<tangent_near>()
        .bindInputs(tangent_near::Source(scratch), tangent_near::Guide(guide)).writeTo(output);
    s.passes.useProgram<tangent_far>()
        .bindInputs(tangent_far::Source(output), tangent_far::Guide(guide)).writeTo(scratch);
    auto reconstruct = s.passes.useProgram<tangent_reconstruct>();
    reconstruct.setVar(tangent_reconstruct::LumaAlpha, s.settings.esd3d.luma);
    reconstruct.bindInputs(tangent_reconstruct::Source(scratch), tangent_reconstruct::Guide(guide),
                           tangent_reconstruct::Original(clean)).writeTo(output);
    s.rgb = output;
    subMark("TangentRecord");
}

PHOTON_NODE(TangentDetail, ());
} // namespace photon::post
