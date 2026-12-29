// Gainmap premultiplication for gallery HDR tiles.
//
// The framework applies a bitmap's gainmap at draw time (HWUI
// DrawGainmapBitmap per tile, with a fresh Vulkan image upload per tile —
// measured at seconds of RenderThread time per swipe session on this
// device). Instead we bake the gain into FP16 tiles once at decode time:
// HDR = (SDRlinear + epsSdr) * recoveredGain - epsHdr, where
// recoveredGain = exp2(lerp(log2(ratioMin), log2(ratioMax),
//                            pow(stored01, 1/gamma)))
// per channel (UltraHDR gainmap recovery; validated against framework
// ImageDecoder output). Tiles carry no gainmap metadata, so HWUI draws
// them as ordinary extended-range FP16 bitmaps.
#include <android/bitmap.h>
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

float srgbToLinearLut[256];
bool lutReady = false;

void initLut() {
    if (lutReady) return;
    for (int i = 0; i < 256; i++) {
        float v = i / 255.0f;
        srgbToLinearLut[i] = v <= 0.04045f ? v / 12.92f
                                           : std::pow((v + 0.055f) / 1.055f, 2.4f);
    }
    lutReady = true;
}

uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000);
    int exp = static_cast<int>((x >> 23) & 0xff) - 112;
    uint32_t mant = x & 0x7fffff;
    if (exp >= 31) return sign | 0x7c00;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000;
        uint32_t m = mant >> (14 - exp);
        if ((m & 0x1000) && ((m & 0xfff) || (m & 1))) m++;
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t m = mant >> 13;
    if ((mant & 0x1000) && ((mant & 0xfff) || (m & 1))) {
        m++;
        if (m >= 0x400) { m = 0; exp++; }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | m);
}

float halfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Denormal: normalize.
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3ff;
            bits = sign | ((e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float sampleSto01(const uint8_t* px, int fmt, int c) {
    // fmt: AndroidBitmapFormat values. copyPixelsToBuffer layout:
    // RGBA_8888 -> B,G,R,A bytes (LE ARGB_8888); RGBA_F16 -> R,G,B,A halfs.
    if (fmt == ANDROID_BITMAP_FORMAT_A_8) return px[0] / 255.0f;
    if (fmt == ANDROID_BITMAP_FORMAT_RGBA_F16) {
        uint16_t hv;
        std::memcpy(&hv, px + c * 2, 2);
        return halfToFloat(hv);
    }
    // copyPixelsToBuffer writes R,G,B,A byte order for 8888 bitmaps.
    return px[c] / 255.0f;
}

int bytesPerPixelFor(int fmt) {
    if (fmt == ANDROID_BITMAP_FORMAT_A_8) return 1;
    if (fmt == ANDROID_BITMAP_FORMAT_RGBA_F16) return 8;
    return 4;
}

} // namespace

// Expands stored gainmap contents into per-channel linear gains.
// Pixels come from Bitmap.copyPixelsToBuffer (valid for hardware bitmaps,
// which cannot be locked or drawn to software canvases); the bitmap
// argument is only used for format/dimension query.
// outGain: direct FloatBuffer of gw*gh*3 floats (R,G,B per pixel).
extern "C" JNIEXPORT jint JNICALL
Java_com_particlesdevs_photoncamera_gallery_helper_GainmapTileDecoder_nativeExpandGainmap(
    JNIEnv* env, jclass, jobject gainmapBitmap, jbyteArray pixelsArr, jfloatArray ratioMin,
    jfloatArray ratioMax, jfloatArray gamma, jboolean invert, jobject outBuffer) {
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, gainmapBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) return 0;
    const int fmt = static_cast<int>(info.format);
    if (fmt != ANDROID_BITMAP_FORMAT_RGBA_8888 && fmt != ANDROID_BITMAP_FORMAT_A_8
            && fmt != ANDROID_BITMAP_FORMAT_RGBA_F16) return 0;
    const int bpp = bytesPerPixelFor(fmt);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(
        env->GetPrimitiveArrayCritical(pixelsArr, nullptr));
    float* out = static_cast<float*>(env->GetDirectBufferAddress(outBuffer));
    if (!out || !base) {
        if (base) env->ReleasePrimitiveArrayCritical(pixelsArr, const_cast<uint8_t*>(base), JNI_ABORT);
        return 0;
    }
    float mn[3], mx[3], gm[3];
    env->GetFloatArrayRegion(ratioMin, 0, 3, mn);
    env->GetFloatArrayRegion(ratioMax, 0, 3, mx);
    env->GetFloatArrayRegion(gamma, 0, 3, gm);
    float logMin[3], logRange[3];
    for (int c = 0; c < 3; c++) {
        logMin[c] = std::log2(std::max(mn[c], 1e-6f));
        logRange[c] = std::log2(std::max(mx[c], 1e-6f)) - logMin[c];
    }
    for (uint32_t y = 0; y < info.height; y++) {
        const uint8_t* row = base + static_cast<size_t>(y) * info.width * bpp;
        float* dst = out + static_cast<size_t>(y) * info.width * 3;
        for (uint32_t x = 0; x < info.width; x++) {
            const uint8_t* px = row + static_cast<size_t>(x) * bpp;
            for (int c = 0; c < 3; c++) {
                float stored = sampleSto01(px, static_cast<int>(info.format), c);
                float t = std::pow(std::min(std::max(stored, 0.0f), 1.0f),
                                   gm[c] > 0 ? 1.0f / gm[c] : 1.0f);
                float gain = std::exp2(logMin[c] + logRange[c] * t);
                dst[x * 3 + c] = invert ? (gain > 0 ? 1.0f / gain : 0.0f) : gain;
            }
        }
    }
    env->ReleasePrimitiveArrayCritical(pixelsArr, const_cast<uint8_t*>(base), JNI_ABORT);
    return 1;
}

// Premultiplies one sRGB ARGB_8888 tile by the expanded gainmap into an
// RGBA_F16 bitmap (already allocated by Java with the tile's dimensions).
extern "C" JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_gallery_helper_GainmapTileDecoder_nativePremultiply(
    JNIEnv* env, jclass, jbyteArray tileArgb, jint tileW, jint tileH, jint srcLeft, jint srcTop,
    jint sampleSize, jint imgW, jint imgH, jobject gainBuffer, jint gainW, jint gainH,
    jfloatArray epsSdr, jfloatArray epsHdr, jobject outBitmap) {
    initLut();
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, outBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) return;
    void* outPixels = nullptr;
    if (AndroidBitmap_lockPixels(env, outBitmap, &outPixels) != ANDROID_BITMAP_RESULT_SUCCESS) return;
    const float* gain = static_cast<const float*>(env->GetDirectBufferAddress(gainBuffer));
    const uint8_t* tile = reinterpret_cast<const uint8_t*>(
        env->GetPrimitiveArrayCritical(tileArgb, nullptr));
    float es[3], eh[3];
    env->GetFloatArrayRegion(epsSdr, 0, 3, es);
    env->GetFloatArrayRegion(epsHdr, 0, 3, eh);
    const uint16_t kAlpha1 = 0x3c00;
    const float invImgW = imgW > 0 ? gainW / static_cast<float>(imgW) : 0.0f;
    const float invImgH = imgH > 0 ? gainH / static_cast<float>(imgH) : 0.0f;
    for (int32_t y = 0; y < tileH; y++) {
        const uint8_t* srcRow = tile + static_cast<size_t>(y) * tileW * 4;
        uint16_t* dstRow = reinterpret_cast<uint16_t*>(
            static_cast<uint8_t*>(outPixels) + static_cast<size_t>(y) * info.stride);
        float gy = (srcTop + y * sampleSize + 0.5f) * invImgH - 0.5f;
        int gy0 = static_cast<int>(std::floor(gy));
        float fy = gy - gy0;
        int gy1 = gy0 + 1;
        gy0 = std::min(std::max(gy0, 0), std::max(gainH - 1, 0));
        gy1 = std::min(std::max(gy1, 0), std::max(gainH - 1, 0));
        for (int32_t x = 0; x < tileW; x++) {
            const uint8_t* px = srcRow + static_cast<size_t>(x) * 4; // R,G,B,A (copyPixelsToBuffer order)
            float gx = (srcLeft + x * sampleSize + 0.5f) * invImgW - 0.5f;
            int gx0 = static_cast<int>(std::floor(gx));
            float fx = gx - gx0;
            int gx1 = gx0 + 1;
            gx0 = std::min(std::max(gx0, 0), std::max(gainW - 1, 0));
            gx1 = std::min(std::max(gx1, 0), std::max(gainW - 1, 0));
            const float* g00 = gain + (static_cast<size_t>(gy0) * gainW + gx0) * 3;
            const float* g10 = gain + (static_cast<size_t>(gy0) * gainW + gx1) * 3;
            const float* g01 = gain + (static_cast<size_t>(gy1) * gainW + gx0) * 3;
            const float* g11 = gain + (static_cast<size_t>(gy1) * gainW + gx1) * 3;
            uint16_t* outPx = dstRow + static_cast<size_t>(x) * 4;
            for (int c = 0; c < 3; c++) {
                float gTop = g00[c] + (g10[c] - g00[c]) * fx;
                float gBot = g01[c] + (g11[c] - g01[c]) * fx;
                float g = gTop + (gBot - gTop) * fy;
                float lin = srgbToLinearLut[px[c]];
                float hdr = std::max((lin + es[c]) * g - eh[c], 0.0f);
                // Output bitmap keeps the source (encoded) color space:
                // gamma-encode the linear HDR result (values >1 stay in
                // FP16 and HWUI extends them in an HDR window).
                float enc = hdr <= 0.0031308f ? hdr * 12.92f
                                              : 1.055f * std::pow(hdr, 1.0f / 2.4f) - 0.055f;
                outPx[c] = floatToHalf(enc);
            }
            outPx[3] = kAlpha1;
        }
    }
    env->ReleasePrimitiveArrayCritical(tileArgb, const_cast<uint8_t*>(tile), JNI_ABORT);
    AndroidBitmap_unlockPixels(env, outBitmap);
}
