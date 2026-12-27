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
    std::vector<float> diffs;
    for (int y = 0; y < h; y += 4) {
        for (int x = 0; x + 1 < w; x += 8) {
            if ((x & 1) != 0) continue;
            const size_t i0 = size_t(y) * size_t(w) + size_t(x);
            diffs.push_back(std::abs(float(sampleHost(src, i0 + 1, packedMode)) -
                                     float(sampleHost(src, i0, packedMode))));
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
} // namespace

bool remosaicQuadGpu(gpu::ComputeContext& context, const uint8_t* src, size_t srcBytes,
                     uint32_t packedMode, uint16_t* dst, int w, int h, int phase,
                     float gainR, float gainG, float gainB) {
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1) || !src || !dst) return false;
        static std::mutex gpuMutex;
        std::lock_guard<std::mutex> lock(gpuMutex);
        auto& gpu = context.device();
        if (gpu.getDeviceProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu)
            return false;
        const size_t pixels = size_t(w) * size_t(h);
        const unsigned mw = unsigned(w / 2), mh = unsigned(h / 2);
        const float thresh = prefilterThresh(src, w, h, packedMode);
        const size_t inWords = (srcBytes + 3) / 4;
        auto input = gpu.tensorT<uint32_t>(inWords, Memory::eHost);
        std::memcpy(input->data(), src, srcBytes);
        auto unpacked = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        auto means = gpu.tensorT<uint32_t>(size_t(mw) * mh, Memory::eHost);
        auto coarseR = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        auto coarseG = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        auto coarseB = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        auto resid = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        auto outT = gpu.tensorT<uint32_t>(pixels / 2, Memory::eHost);
        static TensorPass passA, passB, passC;
        auto seq = gpu.sequence();
        {
            using ShaderA = shaders::quad_remosaic_a;
            auto prog = passA.useProgram(gpu, *seq, assets::quad_remosaic_a, mw, mh);
            prog.setVar(ShaderA::rawSize, {w, h});
            prog.setVar(ShaderA::packedMode, packedMode);
            prog.setVar(ShaderA::planeMode, 0u);
            prog.setVar(ShaderA::thresh, thresh);
            prog.bindInputs(ShaderA::Input(input), ShaderA::Means(means)).writeTo(ShaderA::Unpacked(unpacked));
        }
        seq->record<kp::OpMemoryBarrier>(Buffers{unpacked}, Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eComputeShader);
        {
            using ShaderA = shaders::quad_remosaic_a;
            auto prog = passA.useProgram(gpu, *seq, assets::quad_remosaic_a, mw, mh);
            prog.setVar(ShaderA::rawSize, {w, h});
            prog.setVar(ShaderA::packedMode, packedMode);
            prog.setVar(ShaderA::planeMode, 1u);
            prog.setVar(ShaderA::thresh, thresh);
            prog.bindInputs(ShaderA::Input(input), ShaderA::Unpacked(unpacked)).writeTo(ShaderA::Means(means));
        }
        seq->record<kp::OpMemoryBarrier>(Buffers{unpacked, means}, Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eComputeShader);
        {
            using ShaderB = shaders::quad_remosaic_b;
            const std::array<int, 2> phaseXY{phase & 1, (phase >> 1) & 1};
            for (uint32_t mode = 0; mode < 4; mode++) {
                auto prog = passB.useProgram(gpu, *seq, assets::quad_remosaic_b, mw, mh);
                prog.setVar(ShaderB::rawSize, {w, h});
                prog.setVar(ShaderB::phaseXY, phaseXY);
                prog.setVar(ShaderB::planeMode, mode);
                // Every port bound exactly once: inputs are the planes other
                // than this pass's output.
                if (mode == 0) {
                    prog.bindInputs(ShaderB::Means(means), ShaderB::Unpacked(unpacked),
                                    ShaderB::CoarseG(coarseG), ShaderB::CoarseB(coarseB),
                                    ShaderB::Resid(resid))
                        .writeTo(ShaderB::CoarseR(coarseR));
                } else if (mode == 1) {
                    prog.bindInputs(ShaderB::Means(means), ShaderB::Unpacked(unpacked),
                                    ShaderB::CoarseR(coarseR), ShaderB::CoarseB(coarseB),
                                    ShaderB::Resid(resid))
                        .writeTo(ShaderB::CoarseG(coarseG));
                } else if (mode == 2) {
                    prog.bindInputs(ShaderB::Means(means), ShaderB::Unpacked(unpacked),
                                    ShaderB::CoarseR(coarseR), ShaderB::CoarseG(coarseG),
                                    ShaderB::Resid(resid))
                        .writeTo(ShaderB::CoarseB(coarseB));
                } else {
                    prog.bindInputs(ShaderB::Means(means), ShaderB::Unpacked(unpacked),
                                    ShaderB::CoarseR(coarseR), ShaderB::CoarseG(coarseG),
                                    ShaderB::CoarseB(coarseB))
                        .writeTo(ShaderB::Resid(resid));
                }
            }
        }
        seq->record<kp::OpMemoryBarrier>(Buffers{coarseR, coarseG, coarseB, resid},
                                         Access::eShaderWrite, Access::eShaderRead,
                                         Stage::eComputeShader, Stage::eHost)->eval();
        const float residSigma = residSigmaOf(resid->data(), w, h);
        auto seq2 = gpu.sequence();
        {
            using ShaderC = shaders::quad_remosaic_c;
            auto prog = passC.useProgram(gpu, *seq2, assets::quad_remosaic_c, mw, mh);
            prog.setVar(ShaderC::rawSize, {w, h});
            prog.setVar(ShaderC::phaseXY, {phase & 1, (phase >> 1) & 1});
            prog.setVar(ShaderC::gains, {gainR, gainG, gainB});
            prog.setVar(ShaderC::residSigma, residSigma);
            prog.bindInputs(ShaderC::CoarseR(coarseR), ShaderC::CoarseG(coarseG), ShaderC::CoarseB(coarseB),
                            ShaderC::Resid(resid))
                .writeTo(ShaderC::Output(outT));
        }
        seq2->record<kp::OpMemoryBarrier>(Buffers{outT}, Access::eShaderWrite, Access::eHostRead,
                                          Stage::eComputeShader, Stage::eHost)->eval();
        std::memcpy(dst, outT->data(), pixels * 2);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
} // namespace photon::esd4d
