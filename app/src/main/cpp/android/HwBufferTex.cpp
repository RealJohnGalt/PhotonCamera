// Zero-copy AHardwareBuffer -> GL texture for the RAW quad viewfinder.
// Called on the GL thread; the returned texture is owned by the caller.
#include <jni.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <android/hardware_buffer.h>
#include <android/log.h>
#include <dlfcn.h>
#include "../packedRaw.hpp"
#include <vector>
#include <memory>
#include <mutex>
#include <atomic>
#include <cstring>
#include <cmath>
#include <omp.h>
#include <unordered_map>

// Declared in hardware_buffer.h only for newer API levels; resolve directly.
extern "C" AHardwareBuffer* AHardwareBuffer_fromHardwareBuffer(JNIEnv* env, jobject hardwareBuffer);

#define LOG_TAG "HwBufferTex"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// EGLImage cache: the ImageReader pool recycles a bounded set of
// AHardwareBuffers, so create/destroy per frame is wasted driver work on
// the GL thread. One texture (already targeted at its EGLImage) is kept
// per buffer; content updates flow through the gralloc memory itself.
// Textures are cache-owned — callers must not delete returned names.
// GL-thread only (sole caller is the renderer GL thread).
namespace {
struct ImageCacheEntry {
    EGLImageKHR image = EGL_NO_IMAGE_KHR;
    GLuint tex = 0;
    uint64_t lastUse = 0;
};
std::unordered_map<AHardwareBuffer*, ImageCacheEntry> gImageCache;
EGLDisplay gCacheDisplay = EGL_NO_DISPLAY;
EGLContext gCacheContext = EGL_NO_CONTEXT;
uint64_t gCacheTick = 0;
constexpr size_t kMaxCachedImages = 32;

PFNEGLDESTROYIMAGEKHRPROC cachedDestroyImage() {
    static auto proc = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(
            eglGetProcAddress("eglDestroyImageKHR"));
    return proc;
}

// Drops all entries. With destroyObjects=false (context/display changed:
// old objects are dead with the old context) only our AHardwareBuffer
// references are released and no GL/EGL calls are made.
void clearImageCache(bool destroyObjects) {
    auto pDestroyImage = cachedDestroyImage();
    for (auto& kv : gImageCache) {
        if (destroyObjects) {
            if (pDestroyImage && kv.second.image != EGL_NO_IMAGE_KHR)
                pDestroyImage(gCacheDisplay, kv.second.image);
            if (kv.second.tex) glDeleteTextures(1, &kv.second.tex);
        }
        AHardwareBuffer_release(kv.first);
    }
    gImageCache.clear();
}

void evictLruIfNeeded() {
    while (gImageCache.size() > kMaxCachedImages) {
        auto victim = gImageCache.begin();
        for (auto it = gImageCache.begin(); it != gImageCache.end(); ++it) {
            if (it->second.lastUse < victim->second.lastUse) victim = it;
        }
        auto pDestroyImage = cachedDestroyImage();
        if (pDestroyImage && victim->second.image != EGL_NO_IMAGE_KHR)
            pDestroyImage(gCacheDisplay, victim->second.image);
        if (victim->second.tex) glDeleteTextures(1, &victim->second.tex);
        AHardwareBuffer_release(victim->first);
        gImageCache.erase(victim);
    }
}
} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_MainRenderer_nativeTextureFromHardwareBuffer(
        JNIEnv* env, jobject /*thiz*/, jobject hardwareBuffer, jint /*existingTex*/) {
    if (!hardwareBuffer) return 0;
    AHardwareBuffer* buffer = AHardwareBuffer_fromHardwareBuffer(env, hardwareBuffer);
    if (!buffer) {
        LOGE("AHardwareBuffer_fromHardwareBuffer failed");
        return 0;
    }
    EGLDisplay display = eglGetCurrentDisplay();
    if (display == EGL_NO_DISPLAY) {
        LOGE("no current EGL display");
        return 0;
    }
    EGLContext context = eglGetCurrentContext();
    if (!gImageCache.empty() && (display != gCacheDisplay || context != gCacheContext)) {
        clearImageCache(false);
    }
    gCacheDisplay = display;
    gCacheContext = context;
    auto hit = gImageCache.find(buffer);
    if (hit != gImageCache.end()) {
        hit->second.lastUse = ++gCacheTick;
        return static_cast<jint>(hit->second.tex);
    }
    auto pGetNativeClientBuffer = reinterpret_cast<PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC>(
            eglGetProcAddress("eglGetNativeClientBufferANDROID"));
    auto pCreateImage = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(
            eglGetProcAddress("eglCreateImageKHR"));
    auto pDestroyImage = cachedDestroyImage();
    if (!pGetNativeClientBuffer || !pCreateImage || !pDestroyImage) {
        LOGE("EGL extensions missing");
        return 0;
    }
    EGLClientBuffer nativeBuf = pGetNativeClientBuffer(buffer);
    if (!nativeBuf) {
        LOGE("eglGetNativeClientBufferANDROID failed");
        return 0;
    }
    const EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    EGLImageKHR image = pCreateImage(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
                                     nativeBuf, attrs);
    if (!image || image == EGL_NO_IMAGE_KHR) {
        // Some drivers (Mali/PowerVR variants) reject the PRESERVED attribute;
        // retry once without it before giving up.
        eglGetError();
        const EGLint attrsPlain[] = {EGL_NONE};
        image = pCreateImage(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
                             nativeBuf, attrsPlain);
    }
    if (!image || image == EGL_NO_IMAGE_KHR) {
        LOGE("eglCreateImageKHR failed: 0x%x", eglGetError());
        return 0;
    }
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    auto pTarget = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
            eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    if (!pTarget) {
        pTarget = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
                eglGetProcAddress("glEGLImageTargetTexture2D"));
    }
    if (!pTarget) {
        void* h = dlopen("libGLESv2.so", RTLD_NOW);
        if (h) pTarget = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
                dlsym(h, "glEGLImageTargetTexture2DOES"));
    }
    if (!pTarget) {
        static bool logged = false;
        if (!logged) { logged = true; LOGE("glEGLImageTargetTexture2D missing"); }
        pDestroyImage(display, image);
        glDeleteTextures(1, &tex);
        return 0;
    }
    pTarget(GL_TEXTURE_2D, image);
    const GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        LOGE("glEGLImageTargetTexture2D failed: 0x%x", err);
        pDestroyImage(display, image);
        glDeleteTextures(1, &tex);
        return 0;
    }
    AHardwareBuffer_acquire(buffer);
    gImageCache[buffer] = ImageCacheEntry{image, tex, ++gCacheTick};
    evictLruIfNeeded();
    return static_cast<jint>(tex);
}

// Pre-flight for the RAW viewfinder GPU reader: test-allocate one buffer
// with the exact gralloc format (0x20 for RAW10/RAW_SENSOR streams) and
// usage the ImageReader will request. Some MTK/Mali gralloc builds reject
// RAW10+HW_TEXTURE outright (lapis: "unsupported format 0x20 and usage
// ...HW_TEXTURE"), which otherwise configures fine and then fails every
// frame allocation, leaving a dead viewfinder.
// Drop every cached EGLImage (releasing the AHardwareBuffer refs the
// cache pins). GL-thread only, like the cache itself. Called on session
// teardown before the RAW reader closes: pinned gralloc buffers delay
// HAL device re-registration after close (open retries then fail with
// "unknown device" for seconds).
extern "C" JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_MainRenderer_nativeClearRawHwImportCache(
        JNIEnv* /*env*/, jobject /*thiz*/) {
    clearImageCache(true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeProbeRawGpuAlloc(
        JNIEnv* /*env*/, jclass /*clazz*/, jint w, jint h, jint ahbFormat, jint usage) {
    if (w <= 0 || h <= 0) return JNI_FALSE;
    AHardwareBuffer_Desc desc{};
    desc.width = static_cast<uint32_t>(w);
    desc.height = static_cast<uint32_t>(h);
    desc.layers = 1;
    desc.format = static_cast<uint32_t>(ahbFormat);
    desc.usage = static_cast<uint64_t>(usage);
    AHardwareBuffer* buf = nullptr;
    if (AHardwareBuffer_allocate(&desc, &buf) != 0 || buf == nullptr) return JNI_FALSE;
    AHardwareBuffer_release(buf);
    return JNI_TRUE;
}

static inline float halfToFloatH(uint16_t h) {
    int exp = (h >> 10) & 31;
    if (!exp) return float(h & 1023) * 0x1p-24f;
    uint32_t raw = (uint32_t(h & 0x8000) << 16) | (uint32_t(exp + 112) << 23) | (uint32_t(h & 1023) << 13);
    float v;
    std::memcpy(&v, &raw, sizeof(v));
    return v;
}

static inline uint16_t floatToHalfH(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = int((x >> 23) & 0xff) - 112;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000;
        return static_cast<uint16_t>(sign | (mant >> (14 - exp)));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00);
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

// Per-call scratch for nativeRemosaicQuad, pooled and reused across calls.
// Plain statics were shared by all callers (unsafe once collect() remosaics
// frames in parallel); thread_local is WRONG here because OpenMP workers
// would each see their own empty instance. A checked-out instance is
// shared by the caller's OpenMP team via reference capture.
struct RemosaicScratch {
    std::vector<uint16_t> unpacked;
    std::vector<float> Mblk;
    // Coarse/residual planes stored as fp16: they dominate the kernel's
    // memory traffic (4 full-res planes); values are smooth means/detail
    // where fp16's ~1DN quantization at 10-bit magnitudes is invisible.
    std::vector<uint16_t> coarseR, coarseG, coarseB, resid;
};
static std::mutex gRemosaicScratchMutex;
static std::atomic<int> gRemosaicActive{0};
static std::vector<std::unique_ptr<RemosaicScratch>> gRemosaicScratchPool;
struct RemosaicScratchGuard {
    RemosaicScratch* s = nullptr;
    RemosaicScratchGuard() {
        std::lock_guard<std::mutex> lock(gRemosaicScratchMutex);
        if (!gRemosaicScratchPool.empty()) {
            s = gRemosaicScratchPool.back().release();
            gRemosaicScratchPool.pop_back();
        } else {
            s = new RemosaicScratch();
        }
        gRemosaicActive.fetch_add(1);
    }
    ~RemosaicScratchGuard() {
        if (!s) return;
        gRemosaicActive.fetch_sub(1);
        std::lock_guard<std::mutex> lock(gRemosaicScratchMutex);
        gRemosaicScratchPool.emplace_back(s);
    }
    RemosaicScratchGuard(const RemosaicScratchGuard&) = delete;
    RemosaicScratchGuard& operator=(const RemosaicScratchGuard&) = delete;
};

extern "C" JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_processing_processor_KomputeBurst_nativeRemosaicQuad(
        JNIEnv* env, jclass /*clazz*/, jobject inBuffer, jint bits, jboolean fp16,
        jobject outBuffer, jint w, jint h, jint phase, jfloat gainR, jfloat gainG, jfloat gainB) {
    const uint8_t* src = static_cast<const uint8_t*>(env->GetDirectBufferAddress(inBuffer));
    uint16_t* out = static_cast<uint16_t*>(env->GetDirectBufferAddress(outBuffer));
    if (!src || !out || w < 4 || h < 4) return;
    const int pixels = w * h;
    // Explicit thread count: the global libomp pin is owned by the ncnn
    // nets (2-4 threads) and must not throttle this compute/memory-heavy
    // kernel (50MP frames took >100s under the inherited pin). Static
    // scratch below assumes the serial caller in KomputeBurst.collect()
    // (same contract as `unpacked`).
    RemosaicScratchGuard scratchGuard;
    RemosaicScratch& scratch = *scratchGuard.s;
    // Cap concurrent OpenMP teams: parallel collect() callers each spawn a
    // team; 2 hosts x 8 workers on 8 cores thrashes. First caller keeps the
    // full team, concurrent callers share the core budget.
    const int activeCalls = std::max(1, gRemosaicActive.load());
    const int nThreads = std::max(2, std::min(8, 8 / activeCalls));
    auto& unpacked = scratch.unpacked;
    unpacked.resize(pixels);
    if (fp16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        #pragma omp parallel for schedule(static) num_threads(nThreads)
        for (int p = 0; p < pixels; p++) {
            float v = halfToFloatH(s16[p]) * 1023.f;
            unpacked[p] = static_cast<uint16_t>(v <= 0.f ? 0 : v >= 1023.f ? 1023 : int(v + 0.5f));
        }
    } else if (bits > 0) {
        photon::unpackSensorSamples(src, unpacked.data(), pixels, bits);
    } else {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        std::memcpy(unpacked.data(), s16, pixels * sizeof(uint16_t));
    }
    const int mw = w / 2, mh = h / 2;
    const int px = phase & 1, py = (phase >> 1) & 1;
    auto macroColor = [&](int mx, int my) {
        int fx = (mx & 1) ^ px, fy = (my & 1) ^ py;
        return (fx + fy == 1) ? 1 : (fx == 0 ? 0 : 2);
    };
    // Macro block-mean plane, filled by the prefilter pass below (fused:
    // same 2x2 blocks, reads the just-replaced samples).
    auto& Mblk = scratch.Mblk;
    Mblk.resize(mw * mh);
    // Hot/dead-pixel prefilter within each 2x2 same-color block: replace a
    // sample deviating from the median of its 3 block neighbors by > 8 sigma
    // (sigma from intra-block diff MAD) with that median. Prevents single
    // outliers from smearing into coarse means and detail residuals.
    {
        std::vector<float> diffs;
        diffs.reserve(1u << 18);
        for (int y = 0; y < h; y += 4) {
            for (int x = 0; x + 1 < w; x += 8) {
                if ((x & 1) != 0) continue;
                diffs.push_back(std::abs(float(unpacked[y * w + x + 1]) - float(unpacked[y * w + x])));
            }
        }
        float sigma = 1.f;
        if (!diffs.empty()) {
            size_t mid = diffs.size() / 2;
            std::nth_element(diffs.begin(), diffs.begin() + mid, diffs.end());
            sigma = diffs[mid] / 0.6745f / 1.41421f;
        }
        const float thresh = std::max(8.f * sigma, 4.f);
        #pragma omp parallel for schedule(static) num_threads(nThreads)
        for (int by = 0; by < h / 2; by++) {
            for (int bx = 0; bx < w / 2; bx++) {
                int p00 = (2 * by) * w + 2 * bx;
                uint16_t* blk[4] = {&unpacked[p00], &unpacked[p00 + 1], &unpacked[p00 + w], &unpacked[p00 + w + 1]};
                for (int i = 0; i < 4; i++) {
                    float o[3]; int n = 0;
                    for (int j = 0; j < 4; j++) if (j != i) o[n++] = float(*blk[j]);
                    // median of 3
                    float med = o[0] + o[1] + o[2] - std::min({o[0], o[1], o[2]}) - std::max({o[0], o[1], o[2]});
                    if (std::abs(float(*blk[i]) - med) > thresh)
                        *blk[i] = static_cast<uint16_t>(med + 0.5f);
                }
                Mblk[by * mw + bx] = 0.25f * (float(unpacked[p00]) + float(unpacked[p00 + 1]) +
                                              float(unpacked[p00 + w]) + float(unpacked[p00 + w + 1]));
            }
        }
    }
    // Coarse+detail remosaic (two-scale, cf. patent claim-10 structure):
    // coarse RGB from macro block-mean planes bilinearly upsampled; detail =
    // per-sample residuals (quad - coarse) interpolated over each channel's
    // sample lattice. Output Bayer samples from the reconstructed RGB.
    const int gw = mw / 2, gh = mh / 2;
    // Separable axis tables: the per-axis index/weight pairs used by
    // upsampleSub/interpResid depend only on x (offset ox) or y (oy), never
    // on the other axis, so the per-pixel floor/divide collapses to two
    // table lookups. Built with the identical expressions and clamps as
    // the inline math they replace.
    struct AxisW { int i; float f; };
    std::vector<AxisW> upX[2], upY[2], resX[2], resY[2];
    for (int o = 0; o < 2; o++) {
        upX[o].resize(w); upY[o].resize(h);
        resX[o].resize(w); resY[o].resize(h);
        for (int t = 0; t < w; t++) {
            float u = (float(t) - (2.f * float(o) + 0.5f)) * 0.25f;
            int iu = int(std::floor(u));
            iu = iu < 0 ? 0 : (iu > gw - 2 ? gw - 2 : iu);
            float fu = u - iu;
            if (fu < 0.f) fu = 0.f; else if (fu > 1.f) fu = 1.f;
            upX[o][t] = {iu, fu};
            float tt = float(t);
            int si = int(std::floor((tt - 2.f * float(o)) / 4.f));
            float d = tt - (4.f * float(si) + 2.f * float(o));
            float sc = 2.f * float(si) + (d <= 0.f ? 0.f : d <= 1.f ? d : 1.f + (d - 1.f) / 3.f);
            int ri = int(std::floor(sc));
            ri = ri < 0 ? 0 : (ri > mw - 2 ? mw - 2 : ri);
            float rf = sc - ri;
            if (rf < 0.f) rf = 0.f; else if (rf > 1.f) rf = 1.f;
            resX[o][t] = {ri, rf};
        }
        for (int t = 0; t < h; t++) {
            float v = (float(t) - (2.f * float(o) + 0.5f)) * 0.25f;
            int iv = int(std::floor(v));
            iv = iv < 0 ? 0 : (iv > gh - 2 ? gh - 2 : iv);
            float fv = v - iv;
            if (fv < 0.f) fv = 0.f; else if (fv > 1.f) fv = 1.f;
            upY[o][t] = {iv, fv};
            float tt = float(t);
            int si = int(std::floor((tt - 2.f * float(o)) / 4.f));
            float d = tt - (4.f * float(si) + 2.f * float(o));
            float sc = 2.f * float(si) + (d <= 0.f ? 0.f : d <= 1.f ? d : 1.f + (d - 1.f) / 3.f);
            int ri = int(std::floor(sc));
            ri = ri < 0 ? 0 : (ri > mh - 2 ? mh - 2 : ri);
            float rf = sc - ri;
            if (rf < 0.f) rf = 0.f; else if (rf > 1.f) rf = 1.f;
            resY[o][t] = {ri, rf};
        }
    }
    auto upsampleSub = [&](int ox, int oy, float x, float y) -> float {
        const AxisW& ax = upX[ox][int(x)];
        const AxisW& ay = upY[oy][int(y)];
        int iu = ax.i, iv = ay.i;
        float fu = ax.f, fv = ay.f;
        auto at = [&](int i, int j) -> float {
            i = i < 0 ? 0 : (i >= gh ? gh - 1 : i);
            j = j < 0 ? 0 : (j >= gw ? gw - 1 : j);
            return Mblk[(2 * i + oy) * mw + (2 * j + ox)];
        };
        float top = at(iv, iu) * (1 - fu) + at(iv, iu + 1) * fu;
        float bot = at(iv + 1, iu) * (1 - fu) + at(iv + 1, iu + 1) * fu;
        return top * (1 - fv) + bot * fv;
    };
    // Coarse RGB planes + per-sample residuals in one pass: the residual
    // at p needs only p's own coarse value, so the separate sweep over
    // three full-res planes is redundant. Static scratch is reused across
    // frames (every element is written before read), avoiding per-frame
    // mmap + zero-fill of ~800MB at 50MP.
    auto& coarseR = scratch.coarseR;
    auto& coarseG = scratch.coarseG;
    auto& coarseB = scratch.coarseB;
    auto& resid = scratch.resid;
    coarseR.resize(pixels); coarseG.resize(pixels);
    coarseB.resize(pixels); resid.resize(pixels);
    #pragma omp parallel for schedule(static) num_threads(nThreads)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int p = y * w + x;
            coarseR[p] = floatToHalfH(upsampleSub(px, py, float(x), float(y)));
            coarseB[p] = floatToHalfH(upsampleSub(px ^ 1, py ^ 1, float(x), float(y)));
            coarseG[p] = floatToHalfH(0.5f * (upsampleSub(px ^ 1, py, float(x), float(y)) +
                                 upsampleSub(px, py ^ 1, float(x), float(y))));
            int ch = macroColor(x >> 1, y >> 1);
            float c0 = ch == 0 ? halfToFloatH(coarseR[p]) : (ch == 1 ? halfToFloatH(coarseG[p]) : halfToFloatH(coarseB[p]));
            resid[p] = floatToHalfH(float(unpacked[p]) - c0);
        }
    }
    auto interpResid = [&](int ox, int oy, float x, float y) -> float {
        const AxisW& ax = resX[ox][int(x)];
        const AxisW& ay = resY[oy][int(y)];
        int iu = ax.i, iv = ay.i;
        float fu = ax.f, fv = ay.f;
        auto at = [&](int si, int sj) -> float {
            int bx = 4 * (si >> 1) + 2 * ox + (si & 1);
            int by = 4 * (sj >> 1) + 2 * oy + (sj & 1);
            bx = bx < 0 ? 0 : (bx >= w ? w - 1 : bx);
            by = by < 0 ? 0 : (by >= h ? h - 1 : by);
            return halfToFloatH(resid[by * w + bx]);
        };
        float top = at(iu, iv) * (1 - fu) + at(iu + 1, iv) * fu;
        float bot = at(iu, iv + 1) * (1 - fu) + at(iu + 1, iv + 1) * fu;
        return top * (1 - fv) + bot * fv;
    };
    // Residual soft-clipping: limit detail to a multiple of the frame noise
    // sigma plus local coarse gradient, so isolated outlier residuals at
    // hard edges cannot stamp dark/light pixels into the mosaic.
    float residSigma = 0.f;
    {
        std::vector<float> samples;
        samples.reserve(1u << 18);
        for (int y = 0; y < h; y += 16)
            for (int x = 0; x < w; x += 16)
                samples.push_back(std::abs(halfToFloatH(resid[y * w + x])));
        if (!samples.empty()) {
            size_t mid = samples.size() / 2;
            std::nth_element(samples.begin(), samples.begin() + mid, samples.end());
            residSigma = samples[mid] / 0.6745f;
            if (residSigma > 32.f) residSigma = 32.f;
        }
    }
    auto clipDetail = [&](float d, int x, int y) -> float {
        int xm = x > 0 ? x - 1 : 0, xp = x < w - 1 ? x + 1 : w - 1;
        int ym = y > 0 ? y - 1 : 0, yp = y < h - 1 ? y + 1 : h - 1;
        float gx = std::abs(halfToFloatH(coarseG[y * w + xp]) - halfToFloatH(coarseG[y * w + xm]));
        float gy = std::abs(halfToFloatH(coarseG[yp * w + x]) - halfToFloatH(coarseG[ym * w + x]));
        float L = 3.f * residSigma + 0.75f * std::max(gx, gy);
        if (L < 1e-3f) return d;
        return L * std::tanh(d / L);
    };
    #pragma omp parallel for schedule(static) num_threads(nThreads)
    for (int y = 0; y < h; y++) {
        const int fy = (y & 1) ^ py;
        uint16_t* orow = &out[y * w];
        for (int x = 0; x < w; x++) {
            int fx = (x & 1) ^ px;
            int ch = (fx + fy == 1) ? 1 : (fx == 0 ? 0 : 2);
            float v;
            if (ch == 0) v = halfToFloatH(coarseR[y * w + x]) + clipDetail(gainR * interpResid(px, py, float(x), float(y)), x, y);
            else if (ch == 2) v = halfToFloatH(coarseB[y * w + x]) + clipDetail(gainB * interpResid(px ^ 1, py ^ 1, float(x), float(y)), x, y);
            else v = halfToFloatH(coarseG[y * w + x]) + clipDetail(gainG * 0.5f * (interpResid(px ^ 1, py, float(x), float(y)) +
                                                  interpResid(px, py ^ 1, float(x), float(y))), x, y);
            int ivv = int(v + 0.5f);
            orow[x] = static_cast<uint16_t>(ivv <= 0 ? 0 : ivv >= 65535 ? 65535 : ivv);
        }
    }
}
