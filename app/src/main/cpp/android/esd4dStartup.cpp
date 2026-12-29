//
// Created by eszdman on 19.11.2026.
//

#include "shaders/PreparePipelines.hpp"
#include "esd4d/Bayer.hpp"
#include "esd4d/Burst.hpp"
#include "esd4d/KernelMap.hpp"
#include "framework/kompute/ComputeContext.hpp"
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <dlfcn.h>
#include <exception>
#include <jni.h>

extern "C" JNIEXPORT jboolean JNICALL Java_com_particlesdevs_photoncamera_app_PhotonCamera_prepareBurstKernelNet(
    JNIEnv* env, jclass, jint width, jint height, jint cfa) {
    try {
        return photon::esd4d::warmKernelMap(photon::esd4d::geometryFor({width, height, cfa, {}, 1.f}));
    } catch (const std::exception& error) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
        return JNI_FALSE;
    }
}

// Best-effort scratch-plane pre-warm (see PlaneWarmup.cpp); never throws.
extern "C" JNIEXPORT void JNICALL Java_com_particlesdevs_photoncamera_app_PhotonCamera_preparePlanePool(
    JNIEnv* env, jclass, jstring cacheDir, jint width, jint height, jint cfa) {
    try {
        const char* path = env->GetStringUTFChars(cacheDir, nullptr);
        if (!path) return;
        std::filesystem::path cache(path);
        env->ReleaseStringUTFChars(cacheDir, path);
        auto ctx = photon::gpu::ComputeContext::shared(cache);
        const auto geometry = photon::esd4d::geometryFor({width, height, cfa, {}, 1.f});
        photon::esd4d::warmPlanePool(*ctx, geometry, width, height, cfa);
    } catch (...) {
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_particlesdevs_photoncamera_app_PhotonCamera_nativeSetPlanePoolCap(
    JNIEnv* env, jclass, jlong totalRamBytes) {
    photon::gpu::setPlanePoolCapForRam(static_cast<int64_t>(totalRamBytes));
}

extern "C" JNIEXPORT jint JNICALL Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_GLPreview_nativeSetDataSpace(
    JNIEnv* env, jclass, jobject surface, jint dataspace) {
    if (!surface) return -1;
    ANativeWindow* window = ANativeWindow_fromSurface(env, surface);
    if (!window) return -2;
    // ANativeWindow_setBuffersDataSpace is API 28+ (minSdk is 26): resolve
    // at runtime; the Java caller additionally guards on SDK level. The
    // symbol lives in libandroid/libnativewindow, neither of which is
    // guaranteed in the global scope, so dlopen explicitly.
    using SetDataSpaceFn = int32_t (*)(ANativeWindow*, int32_t);
    static SetDataSpaceFn fn = [] {
        for (const char* lib : {"libandroid.so", "libnativewindow.so"}) {
            if (void* handle = dlopen(lib, RTLD_NOW)) {
                if (auto fn = reinterpret_cast<SetDataSpaceFn>(
                        dlsym(handle, "ANativeWindow_setBuffersDataSpace")))
                    return fn;
            }
        }
        return SetDataSpaceFn(nullptr);
    }();
    int32_t result = fn ? fn(window, dataspace) : -3;
    ANativeWindow_release(window);
    return result;
}

extern "C" JNIEXPORT jint JNICALL Java_com_particlesdevs_photoncamera_app_PhotonCamera_prepareVulkanPipelines(
    JNIEnv *env, jclass, jstring directory) {
    const char *path = env->GetStringUTFChars(directory, nullptr);
    if (!path)
        return 0;
    jint prepared = 0;
    try {
        prepared = static_cast<jint>(photon::preparePipelines(path));
    } catch (const std::exception &error) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
    }
    env->ReleaseStringUTFChars(directory, path);
    return prepared;
}
