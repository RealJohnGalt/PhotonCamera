//
// Created by eszdman on 19.11.2026.
//

#include "esd4d/Alignment.hpp"
#include "esd4d/HotPixelMap.hpp"
#include "noise/NoiseNetwork.hpp"
#include "KernelSupportOwner.hpp"
#include "esd4d/Tunables.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include "QuadRemosaicGpu.hpp"
#include <algorithm>
#include <cstring>
#include <jni.h>
#include <thread>
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
#include "halide/refineNet/refine_net.h"
#endif
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <stdexcept>

using namespace photon::esd4d;

namespace {
// This handle exists only during the synchronous Java collect() callback.
struct Capture {
    BurstOptions options;
    std::vector<BurstFrame> frames;
};
Capture& capture(jlong handle) {
    if (!handle)
        throw std::invalid_argument("Missing burst");
    return *reinterpret_cast<Capture*>(handle);
}

void checkJava(JNIEnv* env) {
    if (env->ExceptionCheck())
        throw std::runtime_error("Camera callback failed");
}
void report(JNIEnv* env, const std::exception& error) {
    if (!env->ExceptionCheck())
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
}
void* buffer(JNIEnv* env, jobject object, std::size_t bytes) {
    if (object && env->GetDirectBufferCapacity(object) >= static_cast<jlong>(bytes)) {
        if (void* address = env->GetDirectBufferAddress(object))
            return address;
    }
    throw std::invalid_argument("Invalid direct camera buffer");
}
void readTunables(JNIEnv* env, jdoubleArray tunables, Esd4dTunables& settings) {
    std::array<double, Esd4dSchema::packedSize> values;
    if (!tunables || env->GetArrayLength(tunables) != static_cast<jsize>(values.size()))
        throw std::invalid_argument("Wrong ESD4D tunables array size");
    env->GetDoubleArrayRegion(tunables, 0, values.size(), values.data());
    checkJava(env);
    photon::tuning::inject(settings, values);
}
std::filesystem::path directory(JNIEnv* env, jstring value) {
    if (!value) throw std::invalid_argument("Missing directory");
    auto path = env->GetStringUTFChars(value, nullptr);
    checkJava(env);
    try {
        std::filesystem::path result(path);
        env->ReleaseStringUTFChars(value, path);
        return result;
    } catch (...) {
        env->ReleaseStringUTFChars(value, path);
        throw;
    }
}
} // namespace

extern "C" JNIEXPORT void JNICALL Java_com_particlesdevs_photoncamera_settings_HotPixelStore_repairStack(
        JNIEnv* env, jclass, jstring path, jint width, jint height, jint cfa, jlong exposureNs,
        jdouble s, jdouble o, jdoubleArray tunables, jobject output) {
    try {
        BurstOptions opt;
        readTunables(env, tunables, opt.tunables);
        if (!opt.tunables.enableHotPixelCorrection) return;
        if (width <= 0 || height <= 0 || int64_t(width) * height > INT32_MAX / 2)
            throw std::invalid_argument("Invalid Unlimited RAW dimensions");
        opt.sensor = {width, height, cfa};
        opt.sensorNoise = {s, o};
        opt.hotPixelDirectory = directory(env, path);
        auto* pixels = static_cast<uint16_t*>(buffer(env, output, size_t(width) * height * 2));
        repairMappedStack(opt, exposureNs, pixels);
    } catch (const std::exception& e) { report(env, e); }
}

// Snapshot once per recording, under the same lock as live merges and reset.
extern "C" JNIEXPORT jlongArray JNICALL Java_com_particlesdevs_photoncamera_settings_HotPixelStore_snapshot(
        JNIEnv* env, jclass, jstring path, jint width, jint height, jint cfa, jint x, jint y, jboolean bin) {
    try {
        BurstOptions opt;
        opt.sensor = {width, height, cfa};
        opt.hotPixelDirectory = directory(env, path);
        BurstFrame frame;
        frame.cropOrigin = {x, y};
        frame.binned = bin;
        HotPixelMap map;
        {
            std::lock_guard lock(hotPixelStorageMutex);
            map = loadHotPixels(opt, frame);
        }
        std::vector<jlong> entries;
        entries.reserve(3 * map.size());
        for (const auto& p : map) {
            if (p.trusted()) entries.insert(entries.end(), {p.x, p.y, p.minExposureNs()});
        }
        auto array = env->NewLongArray(entries.size());
        checkJava(env);
        if (!entries.empty()) env->SetLongArrayRegion(array, 0, entries.size(), entries.data());
        return array;
    } catch (const std::exception& e) { report(env, e); }
    return nullptr;
}

extern "C" JNIEXPORT jlong JNICALL Java_com_particlesdevs_photoncamera_settings_HotPixelStore_savedHotPixels(
    JNIEnv* env, jclass, jstring root, jboolean reset) {
    try {
        auto path = directory(env, root);
        if (!reset) return static_cast<jlong>(countSavedHotPixels(path));
        resetHotPixelMaps(path);
    } catch (const std::exception& e) {
        report(env, e);
    }
    return 0;
}

#ifdef PHOTON_BURST_REPLAY
#include "replayDiagnostics.hpp"
#endif

extern "C" JNIEXPORT void JNICALL Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_add(
    JNIEnv* env, jclass, jlong handle, jobject raw, jint bits, jboolean fp16, jfloat exposure, jint iso,
    jlong exposureNs, jint x, jint y, jboolean binned, jfloatArray matrix) {
    try {
        auto& shot = capture(handle);
        auto& sensor = shot.options.sensor;
        const auto count = size_t(sensor.width) * sensor.height;
        BurstFrame frame;
        frame.layerMultiplier = exposure;
        frame.iso = iso;
        frame.exposureNs = exposureNs;
        frame.cropOrigin = {x, y};
        frame.binned = binned;
        if (matrix) {
            frame.homography.emplace();
            env->GetFloatArrayRegion(matrix, 0, 9, frame.homography->data());
            checkJava(env);
        }
        if (bits) {
            if (bits < 1 || bits > 16 || fp16)
                throw std::invalid_argument("Invalid packed RAW format");
            size_t bytes = (uint64_t(count) * bits + 7) / 8;
            const auto* data = static_cast<const uint8_t*>(buffer(env, raw, bytes));
            if (bits == 10) {
                // Zero-copy: borrow the caller's buffer. Java keeps it alive
                // until the burst has been processed (merge() finally-close).
                frame.packedBits = bits;
                frame.packedSpan = data;
                frame.packedSpanBytes = bytes;
            } else {
                frame.pixels = unpackSensorBits(sensor, data, bytes, bits);
            }
        } else {
            auto* data = buffer(env, raw, count * 2);
            frame.pixels.resize(count);
            std::memcpy(frame.pixels.data(), data, count * 2);
            if (fp16)
                frame.format = SampleFormat::NormalizedF16;
        }
        shot.frames.push_back(std::move(frame));
    } catch (const std::exception& e) {
        report(env, e);
    }
}

static jstring mergeImpl(JNIEnv* env, jobject self, jint w, jint h, jint cfa, jint white, jfloatArray black,
                         jdouble s, jdouble o, jboolean binned, jdoubleArray tunables, jstring cache,
                         jobject assets, jobject replay, bool fused, bool skipHost, long* handleOut) {
    if (handleOut) *handleOut = 0;
    try {
        photon::CaptureTimings timing, gpu, alignmentWorker;
        const auto poolBefore = photon::gpu::poolDiagnostics();
        Capture shot;
        auto& opt = shot.options;
        opt.timings = &timing;
        opt.mergeGpuTimings = &gpu;
        opt.alignmentWorkerTimings = &alignmentWorker;
        opt.sensor = {w, h, cfa, {}, float(white)};
        if (!black || !cache)
            throw std::invalid_argument("Missing capture metadata");
        env->GetFloatArrayRegion(black, 0, 4, opt.sensor.black.data());
        checkJava(env);
        auto geometry = geometryFor(opt.sensor);
        if (int64_t(w) * h * 2 > INT32_MAX ||
            int64_t(geometry.kernelWidth) * geometry.kernelHeight * 8 > INT32_MAX)
            throw std::invalid_argument("Burst exceeds Java buffer size");
        opt.binned = binned;
        opt.fusedPostInput = fused;
        opt.fusedSkipHost = skipHost;
        opt.sensorNoise = {s, o};
        readTunables(env, tunables, opt.tunables);
        opt.pipelineCacheDirectory = directory(env, cache);
#if ESD4D_FLOWNET
        if (opt.tunables.alignerSelect == AlignerSelect::flownet && !opt.tunables.gyroOnly)
            opt.motion = makeFlowNetMotion(opt.sensor, AAssetManager_fromJava(env, assets));
#endif
        auto ctx = photon::gpu::ComputeContext::shared(opt.pipelineCacheDirectory);
        checkMergeLimits(*ctx, geometry, opt.tunables.mergeType != MergeType::current);
        auto cls = env->GetObjectClass(self);
        auto method = [&](const char* name, const char* signature) {
            auto id = env->GetMethodID(cls, name, signature);
            checkJava(env);
            return id;
        };
        if (opt.tunables.enableHotPixelCorrection && !replay) {
            auto dir = static_cast<jstring>(env->CallObjectMethod(self, method("hotPixelDirectory", "()Ljava/lang/String;")));
            checkJava(env);
            if (dir) opt.hotPixelDirectory = directory(env, dir);
        }
        auto collect = method("collect", "(JZ)V");
        auto calibration = method("calibration", "(ZDDF)[D");
        auto bayer = method("allocateBayer", "(I)Ljava/nio/ByteBuffer;");
        auto kernels = method("allocateKernels", "(IIF)Ljava/nio/ByteBuffer;");
        auto noise = method("appliedNoise", "(DD)V");
        HotPixelStats hotPixelStats;
        if (opt.tunables.enableHotPixelCorrection) opt.hotPixelStats = &hotPixelStats;
#ifdef PHOTON_BURST_REPLAY
        if (replay) configureReplay(env, replay, opt);
#else
        if (replay) throw std::invalid_argument("Replay diagnostics require a debug build");
#endif
        timing.mark("contextAndMetadata");
        if (opt.tunables.enableAdaptiveNoise)
            noise::networkConfig(AAssetManager_fromJava(env, assets));
        const bool useGyro = opt.tunables.gyroOnly ||
                (opt.tunables.gyroPrealignment && opt.tunables.alignerSelect == AlignerSelect::halide);
        env->CallVoidMethod(self, collect, reinterpret_cast<jlong>(&shot), jboolean(useGyro));
        checkJava(env);
        timing.mark("collectAndUnpackRaw");
#ifdef ESD4D_HAS_PRECISE_ALIGNMENT
        if (opt.tunables.refineNet && usesHalideAlignment(opt, shot.frames.size()) &&
            !refine_net_load(AAssetManager_fromJava(env, assets)))
            throw std::runtime_error("Could not load refineNet model assets");
#endif
        auto estimate = [&](bool commit, NoiseModel n, float confidence) -> std::optional<NoiseModel> {
            auto values = static_cast<jdoubleArray>(
                env->CallObjectMethod(self, calibration, static_cast<jboolean>(commit), n.s, n.o, static_cast<jdouble>(confidence)));
            checkJava(env);
            if (!values)
                return {};
            double v[2];
            env->GetDoubleArrayRegion(values, 0, 2, v);
            checkJava(env);
            return NoiseModel{v[0], v[1]};
        };
        if (opt.tunables.enableAdaptiveNoise && opt.tunables.enableNoiseStore) {
            opt.calibration.prior = estimate(false, {}, 0);
            // Empty history or no sample within one stop: use a narrow-range
            // guide for this shot only. It is never eligible for commit.
            opt.calibration.allowLowCoverage = !opt.calibration.prior;
            opt.calibration.commit = [&](NoiseModel n, float confidence) { return estimate(true, n, confidence); };
        }
        timing.mark("noiseHistory");
        {
            // Pre-allocate the Java Bayer buffer so the merge can unpack
            // directly into it, skipping the result-vector memcpy below.
            // Fused mode skips this (GPU image retained for post instead);
            // the host vector path below still fills the Java buffer when
            // not skipping host materialization.
            jobject directBuffer = nullptr;
            uint16_t* directDst = nullptr;
            if (!fused) {
                const size_t directBytes =
                    size_t(2 * geometry.rawHalfWidth) * (2 * geometry.rawHalfHeight) * sizeof(uint16_t);
                directBuffer = env->CallObjectMethod(self, bayer, static_cast<jint>(directBytes));
                checkJava(env);
                if (directBuffer) {
                    directDst = static_cast<uint16_t*>(buffer(env, directBuffer, directBytes));
                    opt.normalizedBayerDst = directDst;
                }
            }
            auto result = processBurst(opt, std::move(shot.frames), std::move(ctx));
#ifdef PHOTON_BURST_REPLAY
            if (replay && opt.tunables.enableHotPixelCorrection)
                reportDefects(env, replay, result.hotPixelSites, hotPixelStats);
#endif
            timing.mark("burstTeardown");
            if (!skipHost) {
                jobject output = directBuffer;
                void* bayerAddress = directDst;
                if (!directDst) {
                    const size_t bytes = result.normalizedBayer.size() * 2;
                    output = env->CallObjectMethod(self, bayer, static_cast<jint>(bytes));
                    checkJava(env);
                    bayerAddress = buffer(env, output, bytes);
                    std::memcpy(bayerAddress, result.normalizedBayer.data(), bytes);
                }
                if (result.denoiseSupport) {
                    // Fused mode still needs the support in the holder for
                    // post; keep a shared copy before handing one to Java.
                    auto supportKeep = result.denoiseSupport;
                    photon::attachKernelSupport(bayerAddress, std::move(result.denoiseSupport));
                    if (fused) result.denoiseSupport = supportKeep;
                }
                timing.mark("copyBayerOutput");
                if (!result.kernelMap.empty()) {
                    if (result.kernelMap.size() != size_t(geometry.kernelWidth) * geometry.kernelHeight * 2)
                        throw std::runtime_error("Invalid burst kernel map size");
                    auto map = env->CallObjectMethod(self, kernels, geometry.kernelWidth, geometry.kernelHeight,
                                                     static_cast<jdouble>(result.kernelSigma));
                    checkJava(env);
                    const size_t mapBytes = result.kernelMap.size() * sizeof(uint32_t);
                    std::memcpy(buffer(env, map, mapBytes), result.kernelMap.data(), mapBytes);
                }
            }
            if (opt.tunables.enableAdaptiveNoise)
                env->CallVoidMethod(self, noise, result.appliedNoise.s, result.appliedNoise.o);
            checkJava(env);
            timing.mark("copyKernelOutput");
            timing.mark("releaseNativeOutput");
            auto summary = timing.summary();
            if (opt.hotPixelStats) {
                const auto& counts = hotPixelStats.correctedPerFrame;
                summary += "\n HotPixels: detection=" + std::to_string(opt.tunables.enableHotPixelDetection) +
                           " candidates=" + std::to_string(hotPixelStats.candidates) +
                           " checked=" + std::to_string(hotPixelStats.verifiedCandidates) +
                           " overfull=" + std::to_string(hotPixelStats.rejectedOverfull) +
                           " correctedRef=" + std::to_string(counts.empty() ? 0 : counts.front()) +
                           " sensorS=" + std::to_string(opt.sensorNoise.s) + " sensorO=" + std::to_string(opt.sensorNoise.o);
            }
            const auto gpuStages = gpu.summary();
            if (!gpuStages.empty()) summary += "\n VulkanMergeGpuMs=" + gpuStages;
            const auto worker = alignmentWorker.summary();
            if (!worker.empty()) summary += "\n HalideWorkerOverlapMs=" + worker;
            summary += "\n PoolDiagMs=" + photon::gpu::poolDiagnosticsDelta(poolBefore);
            if (auto remPhases = photon::esd4d::takeRemosaicPhaseSummary(); !remPhases.empty())
                summary += "\n RemosaicPhasesMs=" + remPhases;
            if (fused) {
                if (handleOut) *handleOut = photon::esd4d::registerFusedResult(std::move(result), summary);
                return env->NewStringUTF(summary.c_str());
            }
            // Freeing the result vectors (normalized Bayer + kernel map)
            // costs ~100 ms in allocator teardown on this thread; the data
            // is already copied out, so destroy it on a detached thread
            // instead of blocking the capture path.
            try {
                std::thread([owned = std::move(result)]() mutable {}).detach();
            } catch (...) {
            }
            return env->NewStringUTF(summary.c_str());
        }
    } catch (const std::exception& e) {
        report(env, e);
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_mergeWithTunables(
    JNIEnv* env, jobject self, jint w, jint h, jint cfa, jint white, jfloatArray black, jdouble s, jdouble o,
    jboolean binned, jdoubleArray tunables, jstring cache, jobject assets, jobject replay) {
    long unused = 0;
    return mergeImpl(env, self, w, h, cfa, white, black, s, o, binned, tunables, cache, assets, replay,
                     false, false, &unused);
}

extern "C" JNIEXPORT jlong JNICALL Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_mergeFused(
    JNIEnv* env, jobject self, jint w, jint h, jint cfa, jint white, jfloatArray black, jdouble s, jdouble o,
    jboolean binned, jdoubleArray tunables, jstring cache, jobject assets, jobject replay, jboolean skipHost) {
    long handle = 0;
    jstring stages = mergeImpl(env, self, w, h, cfa, white, black, s, o, binned, tunables, cache, assets,
                               replay, true, skipHost, &handle);
    if (stages) env->DeleteLocalRef(stages);
    return handle;
}

extern "C" JNIEXPORT jstring JNICALL Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_fusedStages(
    JNIEnv* env, jclass, jlong handle) {
    return env->NewStringUTF(photon::esd4d::fusedResultStages(handle).c_str());
}

extern "C" JNIEXPORT void JNICALL Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_releaseFused(
    JNIEnv* env, jclass, jlong handle) {
    photon::esd4d::releaseFusedResult(handle);
}

// GPU compute quad remosaic (zero-copy on unified memory): unpack +
// prefilter + block means (dispatch A), coarse/residual planes (B),
// soft-clip composite (C). Mirrors nativeRemosaicQuad stage-for-stage;
// output is the same sensor-domain u16 Bayer mosaic. Returns false on any
// failure so the caller falls back to the CPU kernel. Serialized by a
// mutex (Kompute sequences are not safe for concurrent submission).
extern "C" JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeRemosaicQuadGpu(
        JNIEnv* env, jclass, jobject in, jint bits, jboolean fp16, jobject out,
        jint w, jint h, jint phase, jfloat gainR, jfloat gainG, jfloat gainB, jstring cacheDir) {
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1)) return JNI_FALSE;
        const bool packed10 = bits == 10;
        if ((bits != 0 && !packed10) || (packed10 && fp16)) return JNI_FALSE;
        const size_t pixels = size_t(w) * size_t(h);
        const size_t inBytes = packed10 ? (pixels * 10 + 7) / 8 : pixels * 2;
        const uint8_t* src = static_cast<const uint8_t*>(buffer(env, in, inBytes));
        auto* dst = static_cast<uint16_t*>(buffer(env, out, pixels * 2));
        auto ctx = photon::gpu::ComputeContext::shared(directory(env, cacheDir));
        const uint32_t mode = packed10 ? 2u : (fp16 ? 1u : 0u);
        return remosaicQuadGpu(*ctx, src, inBytes, mode, dst, w, h, phase, gainR, gainG, gainB)
                ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "ESD4D", "GPU remosaic failed: %s", e.what());
        return JNI_FALSE;
    }
}

// Pipelined remosaic stages (see QuadRemosaicGpu.hpp): submitAB records
// and submits stages A+B into a slot without waiting.
extern "C" JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeRemosaicQuadSubmitAB(
        JNIEnv* env, jclass, jint slot, jobject in, jint bits, jboolean fp16,
        jint w, jint h, jint phase, jstring cacheDir) {
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1)) return JNI_FALSE;
        const bool packed10 = bits == 10;
        if ((bits != 0 && !packed10) || (packed10 && fp16)) return JNI_FALSE;
        const size_t pixels = size_t(w) * size_t(h);
        const size_t inBytes = packed10 ? (pixels * 10 + 7) / 8 : pixels * 2;
        const uint8_t* src = static_cast<const uint8_t*>(buffer(env, in, inBytes));
        auto ctx = photon::gpu::ComputeContext::shared(directory(env, cacheDir));
        const uint32_t mode = packed10 ? 2u : (fp16 ? 1u : 0u);
        return photon::esd4d::remosaicQuadSubmitAB(*ctx, slot, src, inBytes, mode, w, h, phase)
                ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "ESD4D", "GPU remosaic submit failed: %s", e.what());
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeRemosaicQuadFinishC(
        JNIEnv* env, jclass, jint slot, jint phase, jfloat gainR, jfloat gainG, jfloat gainB,
        jstring cacheDir) {
    try {
        auto ctx = photon::gpu::ComputeContext::shared(directory(env, cacheDir));
        return photon::esd4d::remosaicQuadFinishC(*ctx, slot, phase, gainR, gainG, gainB)
                ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "ESD4D", "GPU remosaic finish failed: %s", e.what());
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeRemosaicQuadCopyOut(
        JNIEnv* env, jclass, jobject out, jint slot, jint w, jint h) {
    try {
        if (w < 4 || h < 4 || (w & 1) || (h & 1)) return JNI_FALSE;
        const size_t pixels = size_t(w) * size_t(h);
        auto* dst = static_cast<uint16_t*>(buffer(env, out, pixels * 2));
        return photon::esd4d::remosaicQuadCopyOut(slot, dst, pixels) ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, "ESD4D", "GPU remosaic copy-out failed: %s", e.what());
        return JNI_FALSE;
    }
}

// Burst end: free the GPU remosaic tensor cache (no cross-shot retention).
extern "C" JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeReleaseRemosaicQuadTensors(
        JNIEnv*, jclass) {
    photon::esd4d::releaseRemosaicQuadTensorCache();
}
