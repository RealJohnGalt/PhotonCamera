#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace photon::gpu {
class ComputeContext;
}

namespace photon::esd4d {
// GPU compute quad remosaic (zero-copy on unified memory): unpack +
// prefilter + block means, coarse/residual planes, soft-clip composite —
// stage-for-stage mirror of the CPU nativeRemosaicQuad kernel (fp16
// planes, same axis math; <=1 DN delta from GPU tanh/FMA rounding).
// packedMode: 0 = u16 samples, 1 = fp16 samples, 2 = packed10 bitstream.
// srcBytes bounds sigma sampling reads. dst receives w*h u16 mosaic
// samples in sensor coordinates. Serialized internally (one GPU queue).
// Returns false on any failure; caller falls back to the CPU kernel.
bool remosaicQuadGpu(gpu::ComputeContext& context, const uint8_t* src, size_t srcBytes,
                     uint32_t packedMode, uint16_t* dst, int w, int h, int phase,
                     float gainR, float gainG, float gainB);

// Pipelined variant: submitAB records+submits stages A+B into one of two
// burst-scoped sessions (slot 0/1) without waiting; finishC awaits them,
// scans the residual sigma and runs stage C; copyOut copies the finished
// mosaic to dst. Slots must be used in order and finished before reuse.
bool remosaicQuadSubmitAB(gpu::ComputeContext& context, int slot, const uint8_t* src, size_t srcBytes,
                          uint32_t packedMode, int w, int h, int phase);
bool remosaicQuadFinishC(gpu::ComputeContext& context, int slot, int phase,
                         float gainR, float gainG, float gainB);
bool remosaicQuadCopyOut(int slot, uint16_t* dst, size_t pixels);

// Release the burst-scoped tensor cache (call at burst end; see .cpp).
void releaseRemosaicQuadTensorCache();

// Diagnostic: per-phase wall times accumulated since the last call
// (reset on read). Empty when no remosaic ran.
std::string takeRemosaicPhaseSummary();
} // namespace photon::esd4d
