#include "BurstPipeline.hpp"

namespace photon::esd4d {
namespace {
class StartAlignment final : public BurstNode {
    void run(BurstState& state) override {
        startAlignment(state);
    }
};
} // namespace

void startAlignment(BurstState& state, AlignmentPreview preview) {
    if (!state.alignment)
        state.alignment.emplace(state, mergeOrder(state.frames), std::move(preview));
    state.alignment->startWorkers(state.options, state.result.appliedNoise, std::move(state.repairFrame));
}

PHOTON_NODE(StartAlignment, ());
} // namespace photon::esd4d
