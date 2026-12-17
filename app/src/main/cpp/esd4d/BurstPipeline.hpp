#pragma once

#include "BurstAlignment.hpp"
#include "framework/kompute/KomputePipeline.hpp"
#include <exception>
#include <memory>
#include <thread>

namespace photon::esd4d {

class MergeQueue;

struct PackedReference {
    float exposure = 1;
    PackedQuads quads;
    std::vector<float> guide;
};

// Merge order: shortest-exposure alternate first, then the rest in burst
// order (reference frame 0 excluded).
inline std::vector<std::size_t> mergeOrder(const std::vector<BurstFrame>& frames) {
    std::size_t shortest = 0;
    float minimum = 1;
    for (std::size_t i = 1; i < frames.size(); ++i) {
        float exposure = frames[i].exposure();
        if (exposure < minimum) {
            shortest = i;
            minimum = exposure;
        }
    }
    std::vector<std::size_t> order;
    order.reserve(frames.size() - 1);
    if (shortest) order.push_back(shortest);
    for (std::size_t i = 1; i < frames.size(); ++i)
        if (i != shortest) order.push_back(i);
    return order;
}

struct BurstState {
    gpu::ComputeContext& context;
    const BurstOptions& options;
    std::vector<BurstFrame>& frames;
    bool useHalide;
    BurstResult result{};
    PackedReference reference;
    // The Halide worker repairs alternates after decode and before matching.
    FrameRepair repairFrame;
    std::optional<BurstAlignment> alignment;
    // Merge planes pre-allocated on a background thread at burst entry
    // (joined by MergeFrames or by processBurst's exception path).
    std::shared_ptr<MergeQueue> mergeQueue;
    std::thread mergeAllocator;
    std::exception_ptr mergeAllocationError;

    void mark(const char* name) const {
        if (options.timings) options.timings->mark(name);
    }
};

using BurstGraph = gpu::KomputePipeline<BurstState>;
using BurstNode = gpu::KomputeNode<BurstState>;

namespace node {
#include "BurstNodeCatalog.inc"
}

void refreshRepairedReference(PackedReference&, const Sensor&, const Geometry&, const BurstFrame&,
                             const std::vector<std::size_t>& repairedSites);

} // namespace photon::esd4d
