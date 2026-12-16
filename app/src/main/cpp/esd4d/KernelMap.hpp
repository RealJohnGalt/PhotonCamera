//
// Created by eszdman on 19.11.2026.
//

#pragma once
#include "Merge.hpp"
namespace photon::esd4d {
// Optional prefetch for the first capture. Returns true if it ran an extraction.
bool warmKernelMap(const Geometry& geometry);
// Construct+destruct a MergeQueue for this geometry so its pooled planes are
// allocated during warmup instead of on the first shot. Best-effort.
void warmMergePlanes(const Geometry& geometry);
PackedQuads inferKernelMap(gpu::ComputeContext&, const std::vector<float>& brightness, int width, int height,
                           float sigma);
}
