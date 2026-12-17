#pragma once

#include <array>
#include <functional>
#include <vector>

namespace photon {
// Effective independent-frame count at each packed Bayer quad of an equal-exposure burst.
struct DenoiseSupport {
    int width = 0, height = 0, frames = 0;
    std::array<float, 2> singleFrameNoise{};
    // Mutable: filled lazily by resolveEffective (see below) when the support
    // traveled from the merge to post as a shared_ptr<const>. Consumers that
    // need the values must resolve first (PostState::validDenoiseSupport does).
    mutable std::vector<float> effective;
    // Deferred effective-counts resolver installed by MergeFrames: keeps the
    // merge queue alive until post actually needs the counts, so the merge
    // tail does not wait on the support download. Clears itself when run.
    mutable std::function<void(const DenoiseSupport&)> resolveEffective;
};
} // namespace photon
