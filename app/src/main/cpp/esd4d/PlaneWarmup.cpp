// Best-effort scratch-plane pre-warm: run one dummy post render and
// construct the merge queue once so a later capture's plane checkouts
// hit the pool. Failures leave the pool partially warm; captures
// allocate the rest exactly as before.
#include "Burst.hpp"
#include "MergeQueue.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include "postpipeline/PostPipeline.hpp"
#include <vector>

namespace photon::esd4d {

void warmPlanePool(gpu::ComputeContext& context, const Geometry& geometry,
                   int rawWidth, int rawHeight, int cfa) {
    // Order matters under the retention cap: planes returned first win
    // space, later ones are destroyed. Warm the post graph first (it has
    // the most distinct planes), then the merge queue, single precision
    // (the tunable default); anything beyond the cap simply stays cold.
    try {
        post::PostPipelineSettings settings;
        settings.bayer.cfaPattern = cfa;
        std::vector<uint16_t> zeros(size_t(rawWidth) * rawHeight);
        (void)post::renderPostPipeline(context, {rawWidth, rawHeight}, zeros, settings, nullptr, 0);
    } catch (...) {
    }
    PackedQuads dummy(size_t(geometry.rawHalfWidth + geometry.shiftX) *
                      (geometry.rawHalfHeight + geometry.shiftY) * 2);
    MergeQueue queue(context, geometry, dummy, {}, CombineMode::phased, true, 0.f, 0.f,
                     nullptr, nullptr, false);
}

} // namespace photon::esd4d
