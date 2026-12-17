#include "BurstPipeline.hpp"

namespace photon::esd4d {
namespace {
// Starts only the reference-pyramid builder (right after NormalizeFrames
// decoded the reference), so the ~40 ms build overlaps
// PackReference/EstimateNoise instead of the MergeFrames window. The worker
// still starts at StartAlignment with the final noise model; if the early
// noise boolean disagrees with the final one, the worker rebuilds the
// pyramid with the final model (see BurstAlignment::startWorkers), so
// estimates are identical either way. Skipped when hot-pixel repair is
// enabled: repair may rewrite the reference before matching.
class PrebuildPyramid final : public BurstNode {
    void run(BurstState& state) override {
        if (!state.useHalide || state.options.tunables.enableHotPixelCorrection) return;
        state.alignment.emplace(state, mergeOrder(state.frames), AlignmentPreview{}, true);
    }
};
} // namespace

PHOTON_NODE(PrebuildPyramid, ());
} // namespace photon::esd4d
