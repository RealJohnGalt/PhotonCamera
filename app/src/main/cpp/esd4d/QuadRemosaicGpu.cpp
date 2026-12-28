//
// GPU compute quad remosaic: stage-for-stage port of natível
// nativeRemosaicQuad (HwBufferTex.cpp) onto the shared ESD4D Vulkan
// context. Zero-copy on unified memory (host-coherent tensors); the
// mosaic never round-trips through CPU compute. Serialized by a mutex —
// Kompute sequences are not safe for concurrent submission.
#include "QuadRemosaicGpu.hpp"
#include "EsdShaders.hpp"
#include "Shader.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace photon::esd4d {
namespace {
using Memory = kp::Memory::MemoryTypes;
using Access = vk::AccessFlagBits;
using Stage = vk::PipelineStageFlagBits;
using Buffers = std::vector<std::shared_ptr<kp::Memory>>;

uint32_t sampleHost(const uint8_t* src, size_t idx, uint32_t packedMode) {
    if (packedMode == 2u) {
        const size_t bit = idx * 10;
        const size_t word = bit >> 5;
        const uint32_t off = uint32_t(bit & 31);
        uint32_t v;
        std::memcpy(&v, src + word * 4, 4);
        if (off > 22) {
            uint32_t v2;
            std::memcpy(&v2, src + (word + 1) * 4, 4);
            v |= v2 << (32 - off);
        }
        return (v >> off) & 1023u;
    }
    uint16_t hw;
    std::memcpy(&hw, src + idx * 2, 2);
    if (packedMode == 1u) {
        const uint32_t raw = (uint32_t(hw & 0x8000) << 16) | (uint32_t(((hw >> 10) & 31) + 112) << 23) |
                             (uint32_t(hw & 1023) << 13);
        float f;
        std::memcpy(&f, &raw, 4);
        f = f * 1023.f;
        if (f <= 0.f) return 0;
        if (f >= 1023.f) return 1023;
        return uint32_t(f + 0.5f);
    }
    return hw;
}

// Prefilter threshold from strided intra-block diffs (CPU kernel parity).
float prefilterThresh(const uint8_t* src, int w, int h, uint32_t packedMode) {
    // Parallel fill (row segments keep the serial order, so the median is
    // bit-identical); ~16ms serial at 50MP otherwise.
    int perRow = 0;
    for (int x = 0; x + 1 < w; x += 8) if ((x & 1) == 0) perRow++;
    const int rows = (h + 3) / 4;
    std::vector<float> diffs(size_t(rows) * size_t(perRow));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        float* dst = diffs.data() + size_t(r) * size_t(perRow);
        int n = 0;
        for (int x = 0; x + 1 < w; x += 8) {
            if ((x & 1) != 0) continue;
            const size_t i0 = size_t(r * 4) * size_t(w) + size_t(x);
            dst[n++] = std::abs(float(sampleHost(src, i0 + 1, packedMode)) -
                                float(sampleHost(src, i0, packedMode)));
        }
    }
    if (diffs.empty()) return 4.f;
    const size_t mid = diffs.size() / 2;
    std::nth_element(diffs.begin(), diffs.begin() + mid, diffs.end());
    const float sigma = diffs[mid] / 0.6745f / 1.41421f;
    return std::max(8.f * sigma, 4.f);
}

float halfBitsToFloat(uint32_t hw) {
    const uint32_t raw = (hw & 0x8000u) << 16 | ((hw >> 10 & 31u) + 112u) << 23 | ((hw & 1023u) << 13);
    float f;
    std::memcpy(&f, &raw, 4);
    return f;
}

// Residual sigma: strided |resid| median / 0.6745, capped at 32 (CPU parity).
float residSigmaOf(const uint32_t* words, int w, int h) {
    std::vector<float> samples;
    for (int y = 0; y < h; y += 16)
        for (int x = 0; x < w; x += 16) {
            const size_t idx = size_t(y) * size_t(w) + size_t(x);
            const uint32_t hw = (words[idx >> 1] >> (16u * unsigned(idx & 1))) & 0xFFFFu;
            samples.push_back(std::abs(halfBitsToFloat(hw)));
        }
    if (samples.empty()) return 0.f;
    const size_t mid = samples.size() / 2;
    std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
    return std::min(samples[mid] / 0.6745f, 32.f);
}

// Burst-scoped tensor sets (two slots for frame pipelining): allocated on
// a burst's first frames, released between bursts by
// releaseRemosaicQuadTensorCache() so nothing is retained at app level.
// All state is guarded by remosaicMutex(); remosaicQuadGpu calls are
// serialized, but GPU work is pipelined across frames: frame N+1's
// memcpy-in + A/B submission and frame N-1's memcpy-out overlap GPU
// execution instead of draining the queue every frame.
struct TensorSet {
    size_t inWords = 0, planeWords = 0, meanWords = 0;
    std::shared_ptr<kp::TensorT<uint32_t>> input, unpacked, means, coarseG, resid, outT;
};
TensorSet& tensorSet(int slot) {
    static TensorSet sets[2];
    return sets[slot];
}
struct PendingFrame {
    int slot = 0;
    uint16_t* dst = nullptr;
    int w = 0, h = 0;
    int phase = 0;
    float gainR = 0.f, gainG = 0.f, gainB = 0.f;
    std::shared_ptr<kp::Sequence> seqAB, seqC;
    bool cSubmitted = false;
};
std::vector<PendingFrame>& pendingFrames() {
    static std::vector<PendingFrame> pending;
    return pending;
}
int& nextSlotIndex() {
    static int next = 0;
    return next;
}
kp::Manager*& savedGpu() {
    static kp::Manager* gpu = nullptr;
    return gpu;
}
std::mutex& remosaicMutex() {
    static std::mutex mutex;
    return mutex;
}
TensorPass& passAFor(int slot) { static TensorPass passes[2]; return passes[slot]; }
TensorPass& passBFor(int slot) { static TensorPass passes[2]; return passes[slot]; }
TensorPass& passCFor(int slot) { static TensorPass passes[2]; return passes[slot]; }

void ensureTensors(kp::Manager& gpu, TensorSet& tc, size_t inWords, size_t pixels,
                   unsigned mw, unsigned mh) {
    if (tc.inWords != inWords) {
        tc.input = gpu.tensorT<uint32_t>(inWords, Memory::eHost);
        tc.inWords = inWords;
    }
    if (tc.planeWords != pixels / 2) {
        tc.unpacked = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        tc.coarseG = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        tc.resid = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        tc.outT = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        tc.planeWords = pixels / 2;
    }
    if (tc.meanWords != size_t(mw) * mh) {
        tc.means = gpu.tensorT<uint32_t>(size_t(mw) * mh, Memory::eHost);
        tc.meanWords = size_t(mw) * mh;
    }
}

// Advance the oldest pending frame one stage: submit its C composite if
// only A/B ran, otherwise await C and copy out to the caller's buffer.
void advanceOldest(kp::Manager& gpu) {
    PendingFrame& pf = pendingFrames().front();
    TensorSet& tc = tensorSet(pf.slot);
    if (!pf.cSubmitted) {
        pf.seqAB->evalAwait();
        const float sigma = residSigmaOf(tc.resid->data(), pf.w, pf.h);
        auto seqC = gpu.sequence();
        const unsigned mw = unsigned(pf.w / 2), mh = unsigned(pf.h / 2);
        {
            using ShaderC = shaders::quad_remosaic_c;
            auto prog = passCFor(pf.slot).useProgram(gpu, *seqC, assets::quad_remosaic_c, mw, mh);
            prog.setVar(ShaderC::rawSize, {pf.w, pf.h});
            prog.setVar(ShaderC::phaseXY, {pf.phase & 1, (pf.phase >> 1) & 1});
            prog.setVar(ShaderC::gains, {pf.gainR, pf.gainG, pf.gainB});
            prog.setVar(ShaderC::residSigma, sigma);
            prog.bindInputs(ShaderC::Means(tc.means), ShaderC::CoarseG(tc.coarseG), ShaderC::Resid(tc.resid))
                .writeTo(ShaderC::Output(tc.outT));
        }
        seqC->record<kp::OpMemoryBarrier>(Buffers{tc.outT}, Access::eShaderWrite, Access::eHostRead,
                                          Stage::eComputeShader, Stage::eHost);
        seqC->evalAsync();
        pf.seqC = seqC;
        pf.seqAB.reset();
        pf.cSubmitted = true;
        return;
    }
    pf.seqC->evalAwait();
    std::memcpy(pf.dst, tc.outT->data(), size_t(pf.w) * size_t(pf.h) * 2);
    pendingFrames().erase(pendingFrames().begin());
}

void flushPending(kp::Manager& gpu) {
    while (!pendingFrames().empty()) advanceOldest(gpu);
}
} // namespace

bool remosaicQuadGpu(gpu::ComputeContext& context, const uint8_t* src, size_t srcBytes,
                     uint32_t packedMode, uint16_t* dst, int w, int h, int phase,
                     float gainR, float gainG, float gainB) {
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1) || !src || !dst) return false;
        std::lock_guard<std::mutex> lock(remosaicMutex());
        auto& gpu = context.device();
        savedGpu() = &gpu;
        if (gpu.getDeviceProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu)
            return false;
        const size_t pixels = size_t(w) * size_t(h);
        const unsigned mw = unsigned(w / 2), mh = unsigned(h / 2);
        const int slot = 0; // TEMP-BISECT: single slot
        // A slot's tensors may only be overwritten once its previous frame
        // has been fully copied out.
        while (!pendingFrames().empty() && pendingFrames().front().slot == slot)
            advanceOldest(gpu);
        const float thresh = prefilterThresh(src, w, h, packedMode);
        const size_t inWords = (srcBytes + 3) / 4;
        TensorSet& tc = tensorSet(slot);
        ensureTensors(gpu, tc, inWords, pixels, mw, mh);
        std::memcpy(tc.input->data(), src, srcBytes);
        auto seq = gpu.sequence();
        {
            using ShaderA = shaders::quad_remosaic_a;
            auto prog = passAFor(slot).useProgram(gpu, *seq, assets::quad_remosaic_a, mw, mh);
            prog.setVar(ShaderA::rawSize, {w, h});
            prog.setVar(ShaderA::packedMode, packedMode);
            prog.setVar(ShaderA::planeMode, 0u);
            prog.setVar(ShaderA::thresh, thresh);
            prog.bindInputs(ShaderA::Input(tc.input), ShaderA::Means(tc.means)).writeTo(ShaderA::Unpacked(tc.unpacked));
        }
        // Means are fused into the unpack dispatch (same thread holds the
        // filtered 2x2 block), so one barrier covers both planes before B.
        seq->record<kp::OpMemoryBarrier>(Buffers{tc.unpacked, tc.means}, Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eComputeShader);
        {
            using ShaderB = shaders::quad_remosaic_b;
            const std::array<int, 2> phaseXY{phase & 1, (phase >> 1) & 1};
            // Single multi-output dispatch writes CoarseG + Resid; resid
            // uses the in-register coarse values.
            auto prog = passBFor(slot).useProgram(gpu, *seq, assets::quad_remosaic_b, mw, mh);
            prog.setVar(ShaderB::rawSize, {w, h});
            prog.setVar(ShaderB::phaseXY, phaseXY);
            prog.bindInputs(ShaderB::Means(tc.means), ShaderB::Unpacked(tc.unpacked))
                .writeTo(ShaderB::CoarseG(tc.coarseG), ShaderB::Resid(tc.resid));
        }
        seq->record<kp::OpMemoryBarrier>(Buffers{tc.coarseG, tc.resid},
                                         Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eHost);
        seq->evalAsync();
        PendingFrame pf;
        pf.slot = slot;
        pf.dst = dst;
        pf.w = w;
        pf.h = h;
        pf.phase = phase;
        pf.gainR = gainR;
        pf.gainG = gainG;
        pf.gainB = gainB;
        pf.seqAB = seq;
        pendingFrames().push_back(std::move(pf));
        // Keep at most the current frame unsubmitted-to-C: submit the
        // oldest frame's composite and copy out the one before it. The
        // copy runs on CPU while this frame's A/B executes on the GPU.
        while (pendingFrames().size() > 1) advanceOldest(gpu);
        flushPending(gpu); // TEMP-BISECT: synchronous completion per call
        return true;
    } catch (const std::exception&) {
        // Best-effort: complete already-submitted frames so their caller
        // buffers are valid; the failing frame's buffer is rewritten by
        // the caller's CPU fallback. Device-lost here is fatal regardless.
        try {
            std::lock_guard<std::mutex> lock2(remosaicMutex());
            if (savedGpu()) flushPending(*savedGpu());
        } catch (...) {
        }
        return false;
    }
}

// Burst end: complete any pipelined frames (their Java dst buffers must
// be filled before merge reads them), then free the tensor sets. In-flight
// remosaic calls hold their own shared_ptr copies, so the lock makes this
// safe under concurrent bursts; the next call reallocates. No-op when
// nothing is pending or cached.
void releaseRemosaicQuadTensorCache() {
    std::lock_guard<std::mutex> lock(remosaicMutex());
    if (savedGpu()) {
        try {
            flushPending(*savedGpu());
        } catch (...) {
        }
    }
    tensorSet(0) = TensorSet{};
    tensorSet(1) = TensorSet{};
    nextSlotIndex() = 0;
}
} // namespace photon::esd4d
