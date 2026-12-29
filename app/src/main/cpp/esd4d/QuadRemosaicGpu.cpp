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
#include <chrono>
#include <cmath>
#include <cstdio>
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

// Burst-scoped tensor caches: allocated on a burst's first frame, released
// between bursts by releaseRemosaicQuadTensorCache() so ~700MB of host
// tensors per set is not retained at app level. Two sessions let the
// producer submit frame i+1's A+B stages while frame i's C/copy-out is
// still completing. All access under remosaicMutex().
struct TensorCache {
    size_t inWords = 0, planeWords = 0, meanWords = 0;
    std::shared_ptr<kp::TensorT<uint32_t>> input, unpacked, means, coarseG, resid, outT;
};
struct Session {
    TensorCache tensors;
    std::shared_ptr<kp::Sequence> seqAB;
    std::shared_ptr<kp::Sequence> seqC;
    int w = 0, h = 0;
};
Session sessions[2];
TensorPass remosaicPassA, remosaicPassB, remosaicPassC;
std::mutex& remosaicMutex() {
    static std::mutex mutex;
    return mutex;
}

// Diagnostic per-phase wall accumulation (all access under remosaicMutex).
struct PhaseAccum {
    uint64_t frames = 0;
    double memcpyIn = 0, thresh = 0, evalAB = 0, residScan = 0, evalC = 0, memcpyOut = 0;
};
PhaseAccum& phaseAccum() {
    static PhaseAccum a;
    return a;
}
using PhaseClock = std::chrono::steady_clock;
double msSince(PhaseClock::time_point t0) {
    return std::chrono::duration<double, std::milli>(PhaseClock::now() - t0).count();
}
} // namespace

bool remosaicQuadSubmitAB(gpu::ComputeContext& context, int slot, const uint8_t* src, size_t srcBytes,
                          uint32_t packedMode, int w, int h, int phase) {
    if (slot < 0 || slot > 1) return false;
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1) || !src) return false;
        std::lock_guard<std::mutex> lock(remosaicMutex());
        auto& session = sessions[slot];
        if (session.seqAB) return false; // Slot busy: caller must finish it first.
        auto& gpu = context.device();
        if (gpu.getDeviceProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu)
            return false;
        const size_t pixels = size_t(w) * size_t(h);
        const unsigned mw = unsigned(w / 2), mh = unsigned(h / 2);
        auto phaseT0 = PhaseClock::now();
        const float thresh = prefilterThresh(src, w, h, packedMode);
        phaseAccum().thresh += msSince(phaseT0);
        const size_t inWords = (srcBytes + 3) / 4;
        // Burst-scoped tensor cache (see TensorCache above): reuse one set
        // across the burst's frames; fresh allocations cost ~230ms at 50MP.
        TensorCache& tcache = session.tensors;
        if (tcache.inWords != inWords) {
            tcache.input = gpu.tensorT<uint32_t>(inWords, Memory::eHost);
            tcache.inWords = inWords;
        }
        auto input = tcache.input;
        phaseT0 = PhaseClock::now();
        std::memcpy(input->data(), src, srcBytes);
        phaseAccum().memcpyIn += msSince(phaseT0);
        if (tcache.planeWords != pixels / 2) {
            tcache.unpacked = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
            tcache.coarseG = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
            tcache.resid = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
            tcache.outT = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
            tcache.planeWords = pixels / 2;
        }
        if (tcache.meanWords != size_t(mw) * mh) {
            tcache.means = gpu.tensorT<uint32_t>(size_t(mw) * mh, Memory::eHost);
            tcache.meanWords = size_t(mw) * mh;
        }
        auto unpacked = tcache.unpacked;
        auto means = tcache.means;
        auto coarseG = tcache.coarseG;
        auto resid = tcache.resid;
        phaseT0 = PhaseClock::now();
        auto seq = gpu.sequence();
        {
            using ShaderA = shaders::quad_remosaic_a;
            auto prog = remosaicPassA.useProgram(gpu, *seq, assets::quad_remosaic_a, mw, mh);
            prog.setVar(ShaderA::rawSize, {w, h});
            prog.setVar(ShaderA::packedMode, packedMode);
            prog.setVar(ShaderA::planeMode, 0u);
            prog.setVar(ShaderA::thresh, thresh);
            prog.bindInputs(ShaderA::Input(input), ShaderA::Means(means)).writeTo(ShaderA::Unpacked(unpacked));
        }
        // Means are fused into the unpack dispatch (same thread holds the
        // filtered 2x2 block), so one barrier covers both planes before B.
        seq->record<kp::OpMemoryBarrier>(Buffers{unpacked, means}, Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eComputeShader);
        {
            using ShaderB = shaders::quad_remosaic_b;
            const std::array<int, 2> phaseXY{phase & 1, (phase >> 1) & 1};
            // Single dispatch writes all four planes (multi-output
            // TensorPass); resid uses the in-register coarse values.
            auto prog = remosaicPassB.useProgram(gpu, *seq, assets::quad_remosaic_b, mw, mh);
            prog.setVar(ShaderB::rawSize, {w, h});
            prog.setVar(ShaderB::phaseXY, phaseXY);
            prog.bindInputs(ShaderB::Means(means), ShaderB::Unpacked(unpacked))
                .writeTo(ShaderB::CoarseG(coarseG), ShaderB::Resid(resid));
        }
        seq->record<kp::OpMemoryBarrier>(Buffers{coarseG, resid},
                                         Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eHost);
        seq->evalAsync();
        phaseAccum().evalAB += msSince(phaseT0); // Record+submit; wait charged in finishC.
        session.seqAB = seq;
        session.w = w;
        session.h = h;
        return true;
    } catch (const std::exception&) {
        sessions[slot].seqAB.reset();
        return false;
    }
}

bool remosaicQuadFinishC(gpu::ComputeContext& context, int slot, int phase,
                         float gainR, float gainG, float gainB) {
    if (slot < 0 || slot > 1) return false;
    try {
        std::lock_guard<std::mutex> lock(remosaicMutex());
        auto& session = sessions[slot];
        if (!session.seqAB) return false;
        auto& gpu = context.device();
        const int w = session.w, h = session.h;
        const unsigned mw = unsigned(w / 2), mh = unsigned(h / 2);
        auto& tcache = session.tensors;
        auto phaseT0 = PhaseClock::now();
        session.seqAB->evalAwait();
        phaseAccum().evalAB += msSince(phaseT0); // GPU wait for A+B.
        session.seqAB.reset();
        phaseT0 = PhaseClock::now();
        const float residSigma = residSigmaOf(tcache.resid->data(), w, h);
        phaseAccum().residScan += msSince(phaseT0);
        phaseT0 = PhaseClock::now();
        auto seq2 = gpu.sequence();
        {
            using ShaderC = shaders::quad_remosaic_c;
            auto prog = remosaicPassC.useProgram(gpu, *seq2, assets::quad_remosaic_c, mw, mh);
            prog.setVar(ShaderC::rawSize, {w, h});
            prog.setVar(ShaderC::phaseXY, {phase & 1, (phase >> 1) & 1});
            prog.setVar(ShaderC::gains, {gainR, gainG, gainB});
            prog.setVar(ShaderC::residSigma, residSigma);
            prog.bindInputs(ShaderC::Means(tcache.means), ShaderC::CoarseG(tcache.coarseG),
                            ShaderC::Resid(tcache.resid))
                .writeTo(ShaderC::Output(tcache.outT));
        }
        seq2->record<kp::OpMemoryBarrier>(Buffers{tcache.outT}, Access::eShaderWrite, Access::eHostRead,
                                          Stage::eComputeShader, Stage::eHost);
        // Async C: the caller (copy-out) awaits it, so the producer can
        // stay ahead submitting the next frame's A+B instead of draining
        // the GPU queue on a synchronous eval here.
        seq2->evalAsync();
        phaseAccum().evalC += msSince(phaseT0); // Record+submit; wait charged in copyOut.
        session.seqC = seq2;
        return true;
    } catch (const std::exception&) {
        sessions[slot].seqAB.reset();
        sessions[slot].seqC.reset();
        return false;
    }
}

bool remosaicQuadCopyOut(int slot, uint16_t* dst, size_t pixels) {
    if (slot < 0 || slot > 1 || !dst) return false;
    std::shared_ptr<kp::TensorT<uint32_t>> outT;
    std::shared_ptr<kp::Sequence> seqC;
    {
        std::lock_guard<std::mutex> lock(remosaicMutex());
        outT = sessions[slot].tensors.outT;
        seqC = sessions[slot].seqC;
        sessions[slot].seqC.reset();
    }
    if (!outT || !seqC) return false;
    auto t0 = PhaseClock::now();
    seqC->evalAwait(); // GPU completion of stage C for this frame.
    const double waitMs = msSince(t0);
    t0 = PhaseClock::now();
    std::memcpy(dst, outT->data(), pixels * 2);
    const double copyMs = msSince(t0);
    std::lock_guard<std::mutex> lock(remosaicMutex());
    phaseAccum().evalC += waitMs;
    phaseAccum().memcpyOut += copyMs;
    phaseAccum().frames++;
    return true;
}

bool remosaicQuadGpu(gpu::ComputeContext& context, const uint8_t* src, size_t srcBytes,
                     uint32_t packedMode, uint16_t* dst, int w, int h, int phase,
                     float gainR, float gainG, float gainB) {
    if (w < 4 || h < 4 || (w & 1) || (h & 1) || !src || !dst) return false;
    return remosaicQuadSubmitAB(context, 0, src, srcBytes, packedMode, w, h, phase) &&
           remosaicQuadFinishC(context, 0, phase, gainR, gainG, gainB) &&
           remosaicQuadCopyOut(0, dst, size_t(w) * size_t(h));
}

// Free the burst-scoped tensor cache. In-flight remosaic calls hold their
// own shared_ptr copies, so this is safe under concurrent bursts; the next
// call reallocates. No-op when the cache is empty.
void releaseRemosaicQuadTensorCache() {
    std::lock_guard<std::mutex> lock(remosaicMutex());
    sessions[0] = Session{};
    sessions[1] = Session{};
}

std::string takeRemosaicPhaseSummary() {
    std::lock_guard<std::mutex> lock(remosaicMutex());
    auto& a = phaseAccum();
    if (!a.frames) return {};
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  " frames=%llu memcpyIn=%.1f thresh=%.1f evalAB=%.1f residScan=%.1f evalC=%.1f memcpyOut=%.1f",
                  (unsigned long long)a.frames, a.memcpyIn, a.thresh, a.evalAB, a.residScan, a.evalC,
                  a.memcpyOut);
    a = PhaseAccum{};
    return buf;
}
} // namespace photon::esd4d
