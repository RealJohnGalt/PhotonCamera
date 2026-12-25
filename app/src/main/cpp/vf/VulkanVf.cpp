// Vulkan viewfinder renderer: zero-copy RAW/HAL presentation.
//
// Replaces the former GL viewfinder (GLPreview/MainRenderer). Frames arrive
// as AHardwareBuffers (ImageReader RAW or YUV), imported in place via
// VK_ANDROID_external_memory_android_hardware_buffer and processed by
// compute shaders ported from the GL vfraw/LLF/blit passes. The fused pass
// renders into an owned intermediate; the composite writes straight into
// the acquired swapchain image (no window-surface blit copy when fused
// output already matches the presentation size).
//
// Sync model: buffers are only ever read after acquireLatestImage returns
// them, i.e. after the producer fence has signaled through BufferQueue —
// the same guarantee the GL/EGLImage path relied on. Imported images are
// kept alive by our own AHardwareBuffer references until the frame fence
// retires, independent of Image lifetime on the Java side.
#include <android/hardware_buffer.h>
#include <android/native_window.h>
#define VK_USE_PLATFORM_ANDROID_KHR 1
#define VK_KHR_sampler_ycbcr_conversion 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>
#include <android/log.h>
#include <jni.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <atomic>
#include <unordered_map>
#include <vector>
#include <chrono>

#include "vf_fused_spv.h"
#include "vf_fused_linear_spv.h"
#include "vf_fused_dual_spv.h"
#include "vf_llf_luma_spv.h"
#include "vf_llf_down_spv.h"
#include "vf_llf_remap_spv.h"
#include "vf_llf_expand_spv.h"
#include "vf_blit_spv.h"
#include "vf_blur_spv.h"
#include "vf_backdrop_spv.h"
#include "vf_panels_spv.h"
#include "vf_hal_present_spv.h"

#define LOG_TAG "VulkanVf"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define VKTRY(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { LOGW("%s -> %d", #expr, (int)_r); return false; } } while (0)

extern "C" AHardwareBuffer* AHardwareBuffer_fromHardwareBuffer(JNIEnv* env, jobject hardwareBuffer);
extern "C" ANativeWindow* ANativeWindow_fromSurface(JNIEnv* env, jobject surface);

namespace {

struct ImageRes {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
    bool general = false; // layout GENERAL reached (intermediates stay GENERAL)
    bool valid() const { return image != VK_NULL_HANDLE; }
};

struct Imported {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView plane0View = VK_NULL_HANDLE; // Y plane (manual YUV conversion)
    VkImageView plane1View = VK_NULL_HANDLE; // CbCr plane (manual YUV conversion)
    VkSampler ycbcrSampler = VK_NULL_HANDLE; // non-null for YUV imports
    VkFormat format = VK_FORMAT_UNDEFINED;
    AHardwareBuffer* ahb = nullptr;
    uint64_t tick = 0;
};

struct Renderer {
    // Instance/device
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID pGetAahbProps = nullptr;
    using PFN_GetAhbProps2 = VkResult (VKAPI_PTR *)(VkDevice, const AHardwareBuffer*, VkAndroidHardwareBufferFormatProperties2ANDROID*);
    PFN_GetAhbProps2 pGetAhbProps2 = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 pGetFmtProps2 = nullptr;

    // Surface/swapchain
    ANativeWindow* window = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;
    VkFormat swapFormat = VK_FORMAT_UNDEFINED;
    uint32_t swapW = 0, swapH = 0;

    // Descriptors / pipelines
    VkDescriptorPool pools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandPool cmdPools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer cmdBufs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore imgAvail[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore renderDone[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence frameFence[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    int frameSlot = 0;
    uint64_t tickCounter = 0;

    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler nearestSampler = VK_NULL_HANDLE;

    VkPipelineLayout fusedLayout = VK_NULL_HANDLE, fusedLinearLayout = VK_NULL_HANDLE, fusedDualLayout = VK_NULL_HANDLE;
    VkPipelineLayout lumaLayout = VK_NULL_HANDLE, downLayout = VK_NULL_HANDLE;
    VkPipelineLayout remapLayout = VK_NULL_HANDLE, expandLayout = VK_NULL_HANDLE;
    VkPipelineLayout blitLayout = VK_NULL_HANDLE, panelsLayout = VK_NULL_HANDLE;
    VkPipelineLayout blurLayout = VK_NULL_HANDLE, backdropLayout = VK_NULL_HANDLE;
    VkPipelineLayout halLayout = VK_NULL_HANDLE;
    VkPipeline fusedPipe = VK_NULL_HANDLE, fusedLinearPipe = VK_NULL_HANDLE, fusedDualPipe = VK_NULL_HANDLE;
    VkPipeline lumaPipe = VK_NULL_HANDLE, downPipe = VK_NULL_HANDLE;
    VkPipeline remapPipe = VK_NULL_HANDLE, expandPipe = VK_NULL_HANDLE;
    VkPipeline blitPipe = VK_NULL_HANDLE, panelsPipe = VK_NULL_HANDLE;
    VkPipeline blurPipe = VK_NULL_HANDLE, backdropPipe = VK_NULL_HANDLE;
    VkPipeline halPipe = VK_NULL_HANDLE;
    bool pipelinesReady = false;
    VkDescriptorSetLayout fusedSetLayout = VK_NULL_HANDLE, fusedLinearSetLayout = VK_NULL_HANDLE, fusedDualSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout lumaSetLayout = VK_NULL_HANDLE, downSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout remapSetLayout = VK_NULL_HANDLE, expandSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout blitSetLayout = VK_NULL_HANDLE, panelsSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout blurSetLayout = VK_NULL_HANDLE, backdropSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout halSetLayout = VK_NULL_HANDLE;
    // Persistent per-slot descriptor sets (fused/blit): bindings rewritten
    // only when views change. Separate pools (never reset per frame).
    VkDescriptorPool persistPools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet fusedSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet blitSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet halSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView lastHalViews[2][3] = {};
    VkImageView lastFusedViews[2][6] = {};
    VkImageView lastBlitViews[2][6] = {};
    // Persistent descriptor-set cache (pyramid/blur/backdrop/panels):
    // keyed by (kind, slot, idx); bindings rewritten only on view change.
    struct PersistEntry {
        VkDescriptorSet set = VK_NULL_HANDLE;
        bool persistent = false;
        VkImageView views[8] = {};
        VkBuffer ubo = VK_NULL_HANDLE;
    };
    std::map<std::tuple<int, int, int>, PersistEntry> persistCache;
    // Panels dispatch bounds (image texels, union AABB of enabled panels).
    int32_t panelDispX = 0, panelDispY = 0, panelDispW = 0, panelDispH = 0;
    std::shared_ptr<Imported> lastRawImp;

    // Uniform buffers (host-visible, persistently mapped)
    struct Ubo {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        size_t bytes = 0;
    };
    Ubo fusedUbo[2];
    Ubo fusedLinearUbo[2]; // same params but outSize = linear target (512x384)
    Ubo panelsUbo[2];
    float fusedParams[72] = {};
    int fusedInts[4] = {};
    float blitPush[28] = {};
    float panelsData[8 * 12 + 8] = {}; // 8 specs * 12 floats + header floats
    int panelsCount = 0;
    float sampleMinMax[4] = {};
    float viewSizeArr[4] = {}; // Java passes 4 floats (viewW, viewH, 0, 0)

    // Intermediates
    ImageRes fusedTarget;      // RGBA8 render-scale
    ImageRes linearTarget;     // RGBA16F 512x384
    ImageRes llfLevels[8];     // RGBA16F G pyramid
    ImageRes llfRecon[8];      // RGBA16F reconstruction
    ImageRes llfScratch;       // RGBA16F max level / S scratch
    ImageRes dummy16, dummy8;  // 1x1 placeholders for unbound sampled slots
    int llfLevelCount = 0;
    int llfLevelW[8] = {}, llfLevelH[8] = {};
    ImageRes blurA, blurB;     // RGBA8 sharp size
    ImageRes snapshotImg;      // RGBA8 sharp size
    bool snapshotValid = false;
    ImageRes halIntermediate;  // RGBA8 sharp size

    // Uploaded textures
    ImageRes shadingTex, hsvTex, postLutTex, curveTex, llfLutTex;
    bool shadingOn = false;

    // Linear analysis staging (double-buffered like the GL PBO pair)
    struct Staging {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        size_t mapSize = 0;
        bool pending = false;
        int slotFrame = -1;
    };
    Staging linearStage[2];
    int linearNextSlot = 0;
    // Analysis (scopes) staging: single buffer, harvested before slot reuse.
    Staging analysisStage;
    ImageRes analysisImg; // downscaled scope-analysis source
    VkQueryPool queryPool = VK_NULL_HANDLE;
    float timestampPeriodNs = 0.f;
    bool queryPending[2] = {false, false};
    bool analysisPending = false;
    bool analysisWanted = false;

    // AHB import cache
    std::unordered_map<AHardwareBuffer*, std::shared_ptr<Imported>> importCache;
    // Per-gralloc-format import decisions (VkFormat + YCbCr conversion
    // params): querying these per imported frame is pure overhead on
    // cache misses during pool warmup.
    struct FormatInfo {
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        bool isYcbcr = false;
        VkSamplerYcbcrModelConversion model = (VkSamplerYcbcrModelConversion)0;
        VkSamplerYcbcrRange range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
        VkComponentSwizzle swizzle[4] = {VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};
        VkChromaLocation chromaX = VK_CHROMA_LOCATION_COSITED_EVEN;
        VkChromaLocation chromaY = VK_CHROMA_LOCATION_COSITED_EVEN;
    };
    std::unordered_map<uint32_t, FormatInfo> formatCache;
    std::mutex importMutex;

    // Pending frames (AHardwareBuffer refs held until frame fence retires)
    struct PendingFrame {
        AHardwareBuffer* ahb = nullptr;
        int w = 0, h = 0, fmt = 0;
        bool present = false;
    };
    PendingFrame pendingRaw;
    PendingFrame pendingHal;
    int mode = 0; // 0 off/direct, 1 RAW, 2 HAL
    bool snapshotWanted = false;
    bool hasRawFrame = false;
    bool hasHalFrame = false;
    std::atomic<bool> surfaceAliveFlag{false};

    // Per-slot imported refs to release after fence wait
    std::vector<AHardwareBuffer*> retireRefs[2];

    // Deferred destruction: images/imports freed on resize are retired here
    // and destroyed once they are >=2 frames old (both frame slots' fences
    // for their last use have been waited by then). Destroying immediately
    // raced the other slot's in-flight frame and faulted the Adreno driver.
    struct RetiredImage { ImageRes img; uint64_t queuedFrame = 0; };
    struct RetiredImport { std::shared_ptr<Imported> imp; uint64_t queuedFrame = 0; };
    std::vector<RetiredImage> retireImages;
    std::vector<RetiredImport> retireImports;
    // Deferred texture uploads: recorded into the frame command buffer
    // (the old one-shot path reset the slot command pool and fence-waited
    // mid-frame-loop, stalling presents and racing in-flight work).
    struct PendingUpload { ImageRes* img = nullptr; VkBuffer staging = VK_NULL_HANDLE; VkDeviceMemory stagingMem = VK_NULL_HANDLE; uint32_t w = 0, h = 0; };
    struct RetiredBuffer { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; uint64_t queuedFrame = 0; };
    std::vector<PendingUpload> pendingUploads;
    std::vector<RetiredBuffer> retireBuffers;
    uint64_t frameCounter = 0;
    uint64_t allocFailCount = 0;
    uint64_t fusedGeneration = 0; // incremented on every fused dispatch (mode 1)
    bool pyramidDirtyNext = false;
    void processRetireQueue(bool force);

    bool initDevice();
    bool createSwapchain(uint32_t w, uint32_t h);
    void destroySwapchain();
    bool buildPipelines();
    bool ensureImage(ImageRes& img, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage);
    void freeImage(ImageRes& img);
    void destroyImageRes(ImageRes& img);
    bool uploadTex(ImageRes& img, VkFormat fmt, uint32_t w, uint32_t h, const void* data, size_t bytes);
    std::shared_ptr<Imported> importAhb(AHardwareBuffer* ahb, bool wantYcbcr);
    void releasePendingRefs(int slot);
    VkDescriptorSet allocSet(VkDescriptorPool pool, VkDescriptorSetLayout layout);
    void barrier(VkCommandBuffer cmd, VkImage image, VkAccessFlags srcA, VkAccessFlags dstA,
                 VkPipelineStageFlags srcS, VkPipelineStageFlags dstS);
    void transition(VkCommandBuffer cmd, VkImage image, VkImageLayout oldL, VkImageLayout newL,
                    VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS);
    bool oneShotSubmit(VkCommandBuffer cmd);
    VkCommandBuffer beginCmd(int slot);
    void endCmdSubmitPresent(int slot, VkSemaphore waitSem, VkSemaphore signalSem, VkFence fence,
                             VkSwapchainKHR swap, uint32_t imageIndex);
};

bool Renderer::initDevice() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    const char* instExt[] = {VK_KHR_SURFACE_EXTENSION_NAME, "VK_KHR_android_surface"};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instExt;
    VkResult cir = vkCreateInstance(&ici, nullptr, &inst);
    if (cir != VK_SUCCESS) {
        LOGW("vkCreateInstance ext -> %d; retrying without extensions", (int)cir);
        ici.enabledExtensionCount = 0;
        ici.ppEnabledExtensionNames = nullptr;
        cir = vkCreateInstance(&ici, nullptr, &inst);
        if (cir != VK_SUCCESS) { LOGW("vkCreateInstance bare -> %d", (int)cir); return false; }
        LOGW("instance created without surface extensions (swapchain unavailable)");
        return false;
    }
    uint32_t physCount = 0;
    VKTRY(vkEnumeratePhysicalDevices(inst, &physCount, nullptr));
    std::vector<VkPhysicalDevice> physList(physCount);
    VKTRY(vkEnumeratePhysicalDevices(inst, &physCount, physList.data()));
    for (auto p : physList) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(p, &props);
        LOGI("physical device: %s (type %d)", props.deviceName, (int)props.deviceType);
        if (phys == VK_NULL_HANDLE) phys = p; // first device (compute-capable assumed below)
        break;
    }
    if (phys == VK_NULL_HANDLE) return false;
    // Find a compute+present family (present probed later with surface; here
    // prefer compute-capable, surface capability refined in setWindow).
    uint32_t famCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &famCount, nullptr);
    std::vector<VkQueueFamilyProperties> fams(famCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &famCount, fams.data());
    int chosen = -1;
    for (uint32_t i = 0; i < famCount; i++) {
        if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { chosen = (int)i; break; }
    }
    if (chosen < 0) return false;
    queueFamily = (uint32_t)chosen;

    float prio = 0.0f;
    VkDeviceQueueGlobalPriorityCreateInfoKHR prioInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR, nullptr, VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR};
    const char* devExt[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        "VK_ANDROID_external_memory_android_hardware_buffer",
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
        VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
        VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,
        VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME,
        VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME,
    };
    // Filter to supported extensions.
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> extProps(extCount);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, extProps.data());
    std::vector<const char*> useExt;
    bool hasSwapchain = false;
    for (const char* name : devExt) {
        for (auto& e : extProps) if (strcmp(e.extensionName, name) == 0) { useExt.push_back(name); if (strcmp(name, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) hasSwapchain = true; break; }
    }
    if (!hasSwapchain) { LOGW("VK_KHR_swapchain unsupported"); return false; }
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const void* qciNext = nullptr;
    // Prefer LOW global priority when the family reports support.
    bool wantLow = false;
    for (auto* n : useExt) if (strcmp(n, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) wantLow = true;
    if (wantLow) {
        auto pGet = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyProperties2");
        if (pGet) {
            uint32_t fc = 0;
            pGet(phys, &fc, nullptr);
            std::vector<VkQueueFamilyProperties2> f2(fc);
            std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> gp(fc);
            for (uint32_t i = 0; i < fc; i++) {
                f2[i].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
                gp[i].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
                f2[i].pNext = &gp[i];
            }
            pGet(phys, &fc, f2.data());
            const auto& sup = gp[queueFamily];
            for (uint32_t i = 0; i < sup.priorityCount; i++)
                if (sup.priorities[i] == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR) qciNext = &prioInfo;
        }
    }
    qci.pNext = qciNext;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)useExt.size();
    dci.ppEnabledExtensionNames = useExt.data();
    // YCbCr conversion must be feature-enabled or the driver ignores the
    // conversion struct chained into vkCreateSampler (raw plane fetch ->
    // false-color HAL preview). Query support, enable when present.
    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcrFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES};
    {
        auto pGetF2 = (PFN_vkGetPhysicalDeviceFeatures2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2");
        if (pGetF2) {
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &ycbcrFeat;
            pGetF2(phys, &f2);
            LOGI("samplerYcbcrConversion supported=%d", (int)ycbcrFeat.samplerYcbcrConversion);
        }
        if (ycbcrFeat.samplerYcbcrConversion) dci.pNext = &ycbcrFeat;
        else ycbcrFeat.samplerYcbcrConversion = VK_TRUE; // try anyway; retry below drops it on failure
    }
    VkResult dr = vkCreateDevice(phys, &dci, nullptr, &device);
    if (dr != VK_SUCCESS && qci.pNext) {
        qci.pNext = nullptr;
        dr = vkCreateDevice(phys, &dci, nullptr, &device);
    }
    if (dr != VK_SUCCESS && dci.pNext) {
        // Feature not actually supported: retry without it (HAL import of
        // YUV will still work, just unconverted -- direct tier preferred).
        dci.pNext = nullptr;
        dr = vkCreateDevice(phys, &dci, nullptr, &device);
    }
    if (dr != VK_SUCCESS) { LOGW("vkCreateDevice %d", (int)dr); return false; }
    {
        VkPhysicalDeviceProperties devProps{};
        vkGetPhysicalDeviceProperties(phys, &devProps);
        timestampPeriodNs = devProps.limits.timestampPeriod;
        VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = 4;
        if (vkCreateQueryPool(device, &qp, nullptr, &queryPool) != VK_SUCCESS) queryPool = VK_NULL_HANDLE;
    }
    vkGetDeviceQueue(device, queueFamily, 0, &queue);
    pGetAahbProps = (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)vkGetDeviceProcAddr(device, "vkGetAndroidHardwareBufferPropertiesANDROID");
    pGetFmtProps2 = (PFN_vkGetPhysicalDeviceImageFormatProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceImageFormatProperties2");
    if (!pGetAahbProps) { LOGW("AHB import entry points missing"); return false; }

    // Samplers
    auto makeSampler = [&](VkFilter filter) {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = filter; si.minFilter = filter;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VkSampler s = VK_NULL_HANDLE;
        vkCreateSampler(device, &si, nullptr, &s);
        return s;
    };
    linearSampler = makeSampler(VK_FILTER_LINEAR);
    nearestSampler = makeSampler(VK_FILTER_NEAREST);

    // Per-slot pools/cmd/semaphores/fences
    for (int i = 0; i < 2; i++) {
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
        };
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dp.maxSets = 96;
        dp.poolSizeCount = 3;
        dp.pPoolSizes = sizes;
        vkCreateDescriptorPool(device, &dp, nullptr, &pools[i]);
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = queueFamily;
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkCreateCommandPool(device, &cp, nullptr, &cmdPools[i]);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cmdPools[i];
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &cai, &cmdBufs[i]);
        VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device, &sem, nullptr, &imgAvail[i]);
        vkCreateSemaphore(device, &sem, nullptr, &renderDone[i]);
        VkFenceCreateInfo fen{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fen.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device, &fen, nullptr, &frameFence[i]);
    }
    // UBOs (fused 304B -> pad 512, panels ~440B -> 512)
    auto makeUbo = [&](Ubo& u, size_t bytes) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vkCreateBuffer(device, &bi, nullptr, &u.buf);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, u.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        // first HOST_VISIBLE|HOST_COHERENT type
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
            if ((req.memoryTypeBits & (1u << t)) &&
                (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ai.memoryTypeIndex = t; break; }
        }
        vkAllocateMemory(device, &ai, nullptr, &u.mem);
        vkBindBufferMemory(device, u.buf, u.mem, 0);
        vkMapMemory(device, u.mem, 0, bytes, 0, (void**)&u.map);
        u.bytes = bytes;
    };
    for (int i = 0; i < 2; i++) { makeUbo(fusedUbo[i], 512); makeUbo(fusedLinearUbo[i], 512); makeUbo(panelsUbo[i], 512); }
    // Linear staging buffers
    for (int i = 0; i < 2; i++) {
        auto& st = linearStage[i];
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = 512ull * 384 * 8;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(device, &bi, nullptr, &st.buf);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, st.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
            if ((req.memoryTypeBits & (1u << t)) &&
                (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ai.memoryTypeIndex = t; break; }
        }
        vkAllocateMemory(device, &ai, nullptr, &st.mem);
        vkBindBufferMemory(device, st.buf, st.mem, 0);
        vkMapMemory(device, st.mem, 0, bi.size, 0, (void**)&st.map);
    }
    if (!buildPipelines()) return false;
    for (int i = 0; i < 2; i++) {
        VkDescriptorPoolSize psz[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 160},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 80},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
        };
        VkDescriptorPoolCreateInfo pp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pp.maxSets = 96;
        pp.poolSizeCount = 3;
        pp.pPoolSizes = psz;
        if (vkCreateDescriptorPool(device, &pp, nullptr, &persistPools[i]) != VK_SUCCESS) continue;
        VkDescriptorSetLayout layouts[1] = {fusedSetLayout};
        VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sai.descriptorPool = persistPools[i];
        sai.descriptorSetCount = 1;
        sai.pSetLayouts = layouts;
        vkAllocateDescriptorSets(device, &sai, &fusedSets[i]);
        layouts[0] = blitSetLayout;
        vkAllocateDescriptorSets(device, &sai, &blitSets[i]);
        layouts[0] = halSetLayout;
        vkAllocateDescriptorSets(device, &sai, &halSets[i]);
        if (fusedSets[i] && fusedUbo[i].buf) {
            VkDescriptorBufferInfo uboInfo{fusedUbo[i].buf, 0, 512};
            VkWriteDescriptorSet wu{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wu.dstSet = fusedSets[i];
            wu.dstBinding = 6;
            wu.descriptorCount = 1;
            wu.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            wu.pBufferInfo = &uboInfo;
            vkUpdateDescriptorSets(device, 1, &wu, 0, nullptr);
        }
    }
    // 1x1 dummy textures bound to unused sampled slots (shaders short-circuit
    // on their On uniforms, but descriptors must still point at valid views).
    {
        uint8_t px8[4] = {0, 0, 0, 255};
        uploadTex(dummy8, VK_FORMAT_R8G8B8A8_UNORM, 1, 1, px8, 4);
        uint16_t px16[4] = {0, 0, 0, 0x3c00};
        uploadTex(dummy16, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, px16, 8);
    }
    return true;
}

static VkShaderModule makeModule(VkDevice dev, const unsigned char* code, int size) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = (size_t)size;
    ci.pCode = (const uint32_t*)code;
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &ci, nullptr, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    return m;
}

bool Renderer::buildPipelines() {
    auto createLayout = [&](const std::vector<VkDescriptorSetLayoutBinding>& bindings, VkPushConstantRange push, VkPipelineLayout& out, VkDescriptorSetLayout& outSetLayout) {
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = (uint32_t)bindings.size();
        li.pBindings = bindings.data();
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        if (vkCreateDescriptorSetLayout(device, &li, nullptr, &setLayout) != VK_SUCCESS) return false;
        outSetLayout = setLayout;
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &setLayout;
        if (push.size) { pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &push; }
        if (vkCreatePipelineLayout(device, &pli, nullptr, &out) != VK_SUCCESS) return false;
        return true;
    };
    auto B = [](uint32_t idx, VkDescriptorType type) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = idx; b.descriptorType = type; b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return b;
    };
    auto SI = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    auto ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    auto UB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    VkPushConstantRange push128{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPushConstantRange push16{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPushConstantRange push48{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
    VkPushConstantRange push32{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPushConstantRange push112{VK_SHADER_STAGE_COMPUTE_BIT, 0, 112};
    VkPushConstantRange push64{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPushConstantRange none{0, 0, 0};

    auto fusedBindings = std::vector<VkDescriptorSetLayoutBinding>{B(0, SI), B(1, SI), B(2, SI), B(3, SI), B(4, SI), B(5, ST), B(6, UB)};
    if (!createLayout(fusedBindings, none, fusedLayout, fusedSetLayout)) return false;
    if (!createLayout(fusedBindings, none, fusedLinearLayout, fusedLinearSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, ST)}, push32, lumaLayout, lumaSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, ST)}, push48, downLayout, downSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, SI), B(2, SI), B(3, SI), B(4, ST)}, push16, remapLayout, remapSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, SI), B(2, ST)}, push16, expandLayout, expandSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, SI), B(2, SI), B(3, SI), B(4, SI), B(5, ST)}, push112, blitLayout, blitSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, ST), B(2, UB)}, push16, panelsLayout, panelsSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, SI), B(2, SI), B(3, SI), B(4, SI), B(5, ST), B(6, UB), B(7, ST), B(8, UB)}, none, fusedDualLayout, fusedDualSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, ST)}, push48, blurLayout, blurSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, ST)}, push64, backdropLayout, backdropSetLayout)) return false;
    if (!createLayout({B(0, SI), B(1, SI), B(2, ST)}, push32, halLayout, halSetLayout)) return false;

    auto createPipe = [&](VkPipelineLayout layout, const unsigned char* code, int size, VkPipeline& out) {
        VkShaderModule mod = makeModule(device, code, size);
        if (!mod) return false;
        VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        si.module = mod;
        si.pName = "main";
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = si;
        ci.layout = layout;
        VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &out);
        vkDestroyShaderModule(device, mod, nullptr);
        return r == VK_SUCCESS;
    };
    pipelinesReady =
        createPipe(fusedLayout, vf_fused_spv, vf_fused_spv_size, fusedPipe) &&
        createPipe(fusedLinearLayout, vf_fused_linear_spv, vf_fused_linear_spv_size, fusedLinearPipe) &&
        createPipe(fusedDualLayout, vf_fused_dual_spv, vf_fused_dual_spv_size, fusedDualPipe) &&
        createPipe(lumaLayout, vf_llf_luma_spv, vf_llf_luma_spv_size, lumaPipe) &&
        createPipe(downLayout, vf_llf_down_spv, vf_llf_down_spv_size, downPipe) &&
        createPipe(remapLayout, vf_llf_remap_spv, vf_llf_remap_spv_size, remapPipe) &&
        createPipe(expandLayout, vf_llf_expand_spv, vf_llf_expand_spv_size, expandPipe) &&
        createPipe(blitLayout, vf_blit_spv, vf_blit_spv_size, blitPipe) &&
        createPipe(panelsLayout, vf_panels_spv, vf_panels_spv_size, panelsPipe) &&
        createPipe(blurLayout, vf_blur_spv, vf_blur_spv_size, blurPipe) &&
        createPipe(backdropLayout, vf_backdrop_spv, vf_backdrop_spv_size, backdropPipe) &&
        createPipe(halLayout, vf_hal_present_spv, vf_hal_present_spv_size, halPipe);
    if (!pipelinesReady) LOGW("pipeline creation failed");
    return pipelinesReady;
}

bool Renderer::createSwapchain(uint32_t w, uint32_t h) {
    destroySwapchain();
    if (!surface || w == 0 || h == 0) return false;
    VkSurfaceCapabilitiesKHR caps{};
    VKTRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, fmts.data());
    VkFormat chosenFmt = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR chosenCs = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    for (auto& f : fmts) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { chosenFmt = f.format; chosenCs = f.colorSpace; break; }
    }
    if (chosenFmt == VK_FORMAT_UNDEFINED) {
        for (auto& f : fmts) if (f.format == VK_FORMAT_R8G8B8A8_UNORM) { chosenFmt = f.format; chosenCs = f.colorSpace; break; }
    }
    if (chosenFmt == VK_FORMAT_UNDEFINED) { LOGW("no RGBA8 swapchain format"); return false; }
    // Storage-write support required for compute blit into the image.
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(phys, chosenFmt, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) { LOGW("swapchain format lacks storage"); return false; }
    VkExtent2D extent{caps.currentExtent.width, caps.currentExtent.height};
    if (caps.currentExtent.width == 0xFFFFFFFFu) extent = {w, h};
    extent.width = std::max(caps.minImageExtent.width, std::min(caps.maxImageExtent.width, extent.width));
    extent.height = std::max(caps.minImageExtent.height, std::min(caps.maxImageExtent.height, extent.height));
    uint32_t imgCount = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount > 0) imgCount = std::min(imgCount, caps.maxImageCount);
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface;
    ci.minImageCount = imgCount;
    ci.imageFormat = chosenFmt;
    ci.imageColorSpace = chosenCs;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;
    VKTRY(vkCreateSwapchainKHR(device, &ci, nullptr, &swapchain));
    swapFormat = chosenFmt;
    swapW = extent.width; swapH = extent.height;
    uint32_t n = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &n, nullptr);
    swapImages.assign(n, VK_NULL_HANDLE);
    vkGetSwapchainImagesKHR(device, swapchain, &n, swapImages.data());
    swapViews.assign(n, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < n; i++) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = swapImages[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = chosenFmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &vi, nullptr, &swapViews[i]);
    }
    LOGI("swapchain %ux%u fmt=%d images=%u", swapW, swapH, (int)chosenFmt, n);
    return true;
}

void Renderer::destroySwapchain() {
    if (device == VK_NULL_HANDLE) return;
    if (swapchain) {
        vkDeviceWaitIdle(device);
        for (auto v : swapViews) if (v) vkDestroyImageView(device, v, nullptr);
        swapViews.clear(); swapImages.clear();
        vkDestroySwapchainKHR(device, swapchain, nullptr);
        swapchain = VK_NULL_HANDLE;
    }
}

bool Renderer::ensureImage(ImageRes& img, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    if (img.valid() && img.format == fmt && img.w == w && img.h == h) return true;
    freeImage(img);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VKTRY(vkCreateImage(device, &ci, nullptr, &img.image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
        if ((req.memoryTypeBits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { ai.memoryTypeIndex = t; break; }
    }
    VKTRY(vkAllocateMemory(device, &ai, nullptr, &img.mem));
    VKTRY(vkBindImageMemory(device, img.image, img.mem, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VKTRY(vkCreateImageView(device, &vi, nullptr, &img.view));
    img.format = fmt; img.w = w; img.h = h;
    return true;
}

void Renderer::destroyImageRes(ImageRes& img) {
    if (img.view) vkDestroyImageView(device, img.view, nullptr);
    if (img.image) vkDestroyImage(device, img.image, nullptr);
    if (img.mem) vkFreeMemory(device, img.mem, nullptr);
    img = ImageRes{};
}

void Renderer::freeImage(ImageRes& img) {
    if (!img.valid()) return;
    // Defer: the image may still be referenced by the other slot's
    // in-flight frame. processRetireQueue destroys it once stale.
    RetiredImage retired;
    retired.img = img;
    retired.queuedFrame = frameCounter;
    retireImages.push_back(retired);
    img = ImageRes{};
}

void Renderer::processRetireQueue(bool force) {
    for (size_t i = 0; i < retireImages.size();) {
        if (force || retireImages[i].queuedFrame + 2 <= frameCounter) {
            destroyImageRes(retireImages[i].img);
            retireImages.erase(retireImages.begin() + (long)i);
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < retireBuffers.size();) {
        if (force || retireBuffers[i].queuedFrame + 2 <= frameCounter) {
            if (retireBuffers[i].buf) vkDestroyBuffer(device, retireBuffers[i].buf, nullptr);
            if (retireBuffers[i].mem) vkFreeMemory(device, retireBuffers[i].mem, nullptr);
            retireBuffers.erase(retireBuffers.begin() + (long)i);
        } else {
            ++i;
        }
    }
    for (size_t i = 0; i < retireImports.size();) {
        if (force || retireImports[i].queuedFrame + 2 <= frameCounter) {
            auto& imp = retireImports[i].imp;
            if (imp) {
                if (imp->plane0View) vkDestroyImageView(device, imp->plane0View, nullptr);
                if (imp->plane1View) vkDestroyImageView(device, imp->plane1View, nullptr);
                if (imp->view) vkDestroyImageView(device, imp->view, nullptr);
                if (imp->ycbcrSampler) vkDestroySampler(device, imp->ycbcrSampler, nullptr);
                if (imp->image) vkDestroyImage(device, imp->image, nullptr);
                if (imp->mem) vkFreeMemory(device, imp->mem, nullptr);
                if (imp->ahb) AHardwareBuffer_release(imp->ahb);
            }
            retireImports.erase(retireImports.begin() + (long)i);
        } else {
            ++i;
        }
    }
}

bool Renderer::oneShotSubmit(VkCommandBuffer cmd) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(device, &fi, nullptr, &fence);
    VkResult r = vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(device, fence, nullptr);
    return r == VK_SUCCESS;
}

bool Renderer::uploadTex(ImageRes& img, VkFormat fmt, uint32_t w, uint32_t h, const void* data, size_t bytes) {
    if (!ensureImage(img, fmt, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) return false;
    // Staging buffer
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMem = VK_NULL_HANDLE;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (vkCreateBuffer(device, &bi, nullptr, &staging) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, staging, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
        if ((req.memoryTypeBits & (1u << t)) &&
            (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ai.memoryTypeIndex = t; break; }
    }
    bool ok = vkAllocateMemory(device, &ai, nullptr, &stagingMem) == VK_SUCCESS;
    void* mapped = nullptr;
    if (ok) ok = vkBindBufferMemory(device, staging, stagingMem, 0) == VK_SUCCESS;
    if (ok) ok = vkMapMemory(device, stagingMem, 0, bytes, 0, &mapped) == VK_SUCCESS;
    if (!ok) {
        if (staging) vkDestroyBuffer(device, staging, nullptr);
        if (stagingMem) vkFreeMemory(device, stagingMem, nullptr);
        return false;
    }
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(device, stagingMem);
    img.general = true; // stays GENERAL; in-frame copy barriers handle access
    pendingUploads.push_back(PendingUpload{&img, staging, stagingMem, w, h});
    return true;
}

std::shared_ptr<Imported> Renderer::importAhb(AHardwareBuffer* ahb, bool wantYcbcr) {
    {
        std::lock_guard<std::mutex> lock(importMutex);
        auto it = importCache.find(ahb);
        if (it != importCache.end()) { it->second->tick = ++tickCounter; return it->second; }
    }
    VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    if (pGetAahbProps(device, ahb, &props) != VK_SUCCESS) { LOGW("getAndroidHardwareBufferProperties failed"); return nullptr; }
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahb, &desc);
    // These headers' properties struct carries only memoryTypeBits; the
    // VkFormat is mapped from the gralloc format ourselves.
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    switch (desc.format) {
        case 0x20: // RAW10
        case 0x39: // R16_UINT (RAW_SENSOR 16-bit)
            fmt = VK_FORMAT_R16_UINT; break;
        case 0x23: // Y8Cb8Cr8_420
            fmt = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; break;
        case 1: // R8G8B8A8
            fmt = VK_FORMAT_R8G8B8A8_UNORM; break;
        default: break;
    }
    if (fmt == VK_FORMAT_UNDEFINED) { LOGW("unsupported AHB format 0x%x", desc.format); return nullptr; }
    uint32_t memTypeIndex = UINT32_MAX;
    {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
            if (!(props.memoryTypeBits & (1u << t))) continue;
            if (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { memTypeIndex = t; break; }
            if (memTypeIndex == UINT32_MAX) memTypeIndex = t;
        }
    }
    if (memTypeIndex == UINT32_MAX) { LOGW("no importable memory type"); return nullptr; }
    // External tiling/format must come from the external-properties query.
    VkImageFormatProperties2 fmtProps2{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    VkPhysicalDeviceExternalImageFormatInfoKHR extInfo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO_KHR};
    extInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkExternalImageFormatPropertiesKHR extProps{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES_KHR};
    VkSamplerYcbcrConversionImageFormatPropertiesKHR ycbcrProps{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES_KHR};
    extProps.pNext = &ycbcrProps;
    fmtProps2.pNext = &extProps;
    VkSamplerYcbcrModelConversion ycbcrModel = (VkSamplerYcbcrModelConversion)0; // YCBCR_420
    VkSamplerYcbcrRange ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
    // G8_B8R8_2PLANE_420: Y lives in the G component, Cb in B, Cr in R
    // (spec mapping for this format). Earlier false-color results were
    // with the conversion never applied (feature not enabled, see below).
    VkComponentSwizzle ycbcrSwizzle[4] = {VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};
    VkChromaLocation chromaX = VK_CHROMA_LOCATION_COSITED_EVEN;
    VkChromaLocation chromaY = VK_CHROMA_LOCATION_COSITED_EVEN;
    bool isYcbcr = false;
    bool fmtCached = false;
    {
        std::lock_guard<std::mutex> lock(importMutex);
        auto fit = formatCache.find(desc.format);
        if (fit != formatCache.end()) {
            fmtCached = true;
            isYcbcr = fit->second.isYcbcr;
            ycbcrModel = fit->second.model;
            ycbcrRange = fit->second.range;
            chromaX = fit->second.chromaX;
            chromaY = fit->second.chromaY;
            for (int i = 0; i < 4; i++) ycbcrSwizzle[i] = fit->second.swizzle[i];
        }
    }
    if (!fmtCached && pGetFmtProps2) {
        VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
        info.format = fmt;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        info.flags = 0;
        info.pNext = &extInfo;
        VkResult yq = pGetFmtProps2(phys, &info, &fmtProps2);
        if (yq == VK_SUCCESS && ycbcrProps.combinedImageSamplerDescriptorCount > 0) {
            isYcbcr = true;
            // Suggested-field members unavailable in these headers; the
            // hardcoded 420/ITU_FULL/identity mapping below matches the
            // G8_B8R8_2PLANE_420 layout the HAL streams use.
        }
    }
    // Preferred: driver-suggested conversion for this exact AHB format
    // (VkAndroidHardwareBufferFormatProperties2ANDROID via the *2 entry
    // point, resolved by name since these headers only declare the v1 one).
    if (!fmtCached) {
        PFN_GetAhbProps2 pGet2 = pGetAhbProps2;
        if (!pGet2) {
            pGet2 = (PFN_GetAhbProps2)vkGetDeviceProcAddr(device, "vkGetAndroidHardwareBufferProperties2ANDROID");
            if (!pGet2) pGet2 = (PFN_GetAhbProps2)vkGetInstanceProcAddr(inst, "vkGetAndroidHardwareBufferProperties2ANDROID");
            pGetAhbProps2 = pGet2;
        }
        if (pGet2) {
            VkAndroidHardwareBufferFormatProperties2ANDROID fp2{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID};
            VkResult q2 = pGet2(device, ahb, &fp2);
            if (q2 == VK_SUCCESS) {
                if (fp2.format == fmt || fp2.externalFormat == desc.format || fmt == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) {
                    ycbcrModel = fp2.suggestedYcbcrModel;
                    ycbcrRange = fp2.suggestedYcbcrRange;
                    chromaX = fp2.suggestedXChromaOffset;
                    chromaY = fp2.suggestedYChromaOffset;
                    ycbcrSwizzle[0] = fp2.samplerYcbcrConversionComponents.r;
                    ycbcrSwizzle[1] = fp2.samplerYcbcrConversionComponents.g;
                    ycbcrSwizzle[2] = fp2.samplerYcbcrConversionComponents.b;
                    ycbcrSwizzle[3] = fp2.samplerYcbcrConversionComponents.a;
                    if (fmt == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) isYcbcr = true;
                }
            }
        }
    }
    (void)wantYcbcr;
    if (!fmtCached) {
        FormatInfo fi;
        fi.fmt = fmt;
        fi.isYcbcr = isYcbcr;
        fi.model = ycbcrModel;
        fi.range = ycbcrRange;
        fi.chromaX = chromaX;
        fi.chromaY = chromaY;
        for (int i = 0; i < 4; i++) fi.swizzle[i] = ycbcrSwizzle[i];
        std::lock_guard<std::mutex> lock(importMutex);
        formatCache[desc.format] = fi;
    }
    auto imp = std::make_shared<Imported>();
    imp->ahb = ahb;
    imp->format = fmt;
    imp->tick = ++tickCounter;
    VkExternalMemoryImageCreateInfo extImg{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &extImg;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {desc.width, desc.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device, &ci, nullptr, &imp->image) != VK_SUCCESS) { LOGW("AHB import image create failed fmt=%d", (int)fmt); return nullptr; }
    VkMemoryRequirements2 req2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    VkMemoryDedicatedRequirementsKHR dedReq{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR};
    req2.pNext = &dedReq;
    VkImageMemoryRequirementsInfo2 mri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    mri.image = imp->image;
    mri.pNext = &req2;
    auto pGetReq2 = (PFN_vkGetImageMemoryRequirements2)vkGetDeviceProcAddr(device, "vkGetImageMemoryRequirements2");
    if (pGetReq2) pGetReq2(device, &mri, &req2);
    else vkGetImageMemoryRequirements(device, imp->image, &req2.memoryRequirements);
    VkMemoryDedicatedAllocateInfoKHR ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_KHR};
    ded.image = imp->image;
    VkImportAndroidHardwareBufferInfoANDROID impInfo{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
    impInfo.buffer = ahb;
    impInfo.pNext = &ded;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req2.memoryRequirements.size;
    ai.memoryTypeIndex = memTypeIndex;
    ai.pNext = &impInfo;
    if (vkAllocateMemory(device, &ai, nullptr, &imp->mem) != VK_SUCCESS) {
        LOGW("AHB import allocate failed fmt=%d", (int)fmt);
        vkDestroyImage(device, imp->image, nullptr);
        return nullptr;
    }
    if (vkBindImageMemory(device, imp->image, imp->mem, 0) != VK_SUCCESS) {
        LOGW("AHB import bind failed");
        vkFreeMemory(device, imp->mem, nullptr);
        vkDestroyImage(device, imp->image, nullptr);
        return nullptr;
    }
    AHardwareBuffer_acquire(ahb);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = imp->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (isYcbcr) {
        VkSamplerYcbcrConversionCreateInfoKHR conv{VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO_KHR};
        conv.format = fmt;
        conv.ycbcrModel = ycbcrModel;
        conv.ycbcrRange = ycbcrRange;
        conv.components = {ycbcrSwizzle[0], ycbcrSwizzle[1], ycbcrSwizzle[2], ycbcrSwizzle[3]};
        conv.xChromaOffset = chromaX;
        conv.yChromaOffset = chromaY;
        conv.chromaFilter = VK_FILTER_LINEAR;
        VkSamplerYcbcrConversion convObj = VK_NULL_HANDLE;
        auto pCreateConv = (PFN_vkCreateSamplerYcbcrConversionKHR)vkGetDeviceProcAddr(device, "vkCreateSamplerYcbcrConversion");
        if (pCreateConv && pCreateConv(device, &conv, nullptr, &convObj) == VK_SUCCESS) {
            VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            si.magFilter = si.minFilter = VK_FILTER_LINEAR;
            si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            si.pNext = &conv;
            VkResult sr = vkCreateSampler(device, &si, nullptr, &imp->ycbcrSampler);
            if (sr != VK_SUCCESS) LOGW("ycbcr vkCreateSampler -> %d", (int)sr);
            auto pDestroyConv = (PFN_vkDestroySamplerYcbcrConversionKHR)vkGetDeviceProcAddr(device, "vkDestroySamplerYcbcrConversion");
            if (pDestroyConv) pDestroyConv(device, convObj, nullptr);
        }
    }
    vkCreateImageView(device, &vi, nullptr, &imp->view);
    if (fmt == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) {
        // Manual-conversion plane views (the Adreno loader ignores the
        // VkSamplerYcbcrConversion struct in vkCreateSampler's pNext chain,
        // so conversion samplers silently sample raw planes).
        VkImageViewCreateInfo pv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        pv.image = imp->image;
        pv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        pv.subresourceRange = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 1, 0, 1};
        pv.format = VK_FORMAT_R8_UNORM;
        if (vkCreateImageView(device, &pv, nullptr, &imp->plane0View) != VK_SUCCESS) imp->plane0View = VK_NULL_HANDLE;
        pv.format = VK_FORMAT_R8G8_UNORM;
        pv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
        if (vkCreateImageView(device, &pv, nullptr, &imp->plane1View) != VK_SUCCESS) imp->plane1View = VK_NULL_HANDLE;
    }
    {
        std::lock_guard<std::mutex> lock(importMutex);
        // Evict LRU beyond 48 entries (never the just-imported one, and
        // never an entry still referenced outside the cache such as
        // lastRawImp — destroying its image mid-flight faults the driver).
        while (importCache.size() >= 48) {
            auto victim = importCache.end();
            for (auto it = importCache.begin(); it != importCache.end(); ++it) {
                if (it->second == imp || it->second.use_count() > 1) continue;
                if (victim == importCache.end() || it->second->tick < victim->second->tick) victim = it;
            }
            if (victim == importCache.end()) break;
            auto old = victim->second;
            importCache.erase(victim);
            // Defer destruction like freeImage (may be referenced by the
            // other slot's in-flight frame).
            retireImports.push_back(RetiredImport{old, frameCounter});
        }
        importCache[ahb] = imp;
    }
    return imp;
}

void Renderer::releasePendingRefs(int slot) {
    for (auto* ahb : retireRefs[slot]) AHardwareBuffer_release(ahb);
    retireRefs[slot].clear();
}

VkDescriptorSet Renderer::allocSet(VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult ar = vkAllocateDescriptorSets(device, &ai, &set);
    if (ar != VK_SUCCESS) { allocFailCount++; LOGW("allocSet failed -> %d", (int)ar); }
    return set;
}

void Renderer::barrier(VkCommandBuffer cmd, VkImage image, VkAccessFlags srcA, VkAccessFlags dstA,
                       VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void Renderer::transition(VkCommandBuffer cmd, VkImage image, VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
}

VkCommandBuffer Renderer::beginCmd(int slot) {
    vkResetCommandPool(device, cmdPools[slot], 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmdBufs[slot], &bi);
    return cmdBufs[slot];
}

void Renderer::endCmdSubmitPresent(int slot, VkSemaphore waitSem, VkSemaphore signalSem, VkFence fence,
                                   VkSwapchainKHR swap, uint32_t imageIndex) {
    vkEndCommandBuffer(cmdBufs[slot]);
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &waitSem;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmdBufs[slot];
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &signalSem;
    vkQueueSubmit(queue, 1, &si, fence);
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &signalSem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swap;
    pi.pImageIndices = &imageIndex;
    vkQueuePresentKHR(queue, &pi);
}

} // namespace

// ---------------- JNI ----------------

Renderer* fromHandle(jlong h) { return reinterpret_cast<Renderer*>(h); }

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeCreate(
        JNIEnv* env, jobject thiz, jstring cacheDir) {
    (void)env; (void)thiz; (void)cacheDir;
    auto* r = new Renderer();
    if (!r->initDevice()) { delete r; return 0; }
    return reinterpret_cast<jlong>(r);
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeDestroy(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    r->surfaceAliveFlag = false;
    r->destroySwapchain();
    // Device teardown is intentionally minimal here: the Renderer lives for
    // the view/process lifetime in practice; destroy calls during tests
    // must not race in-flight submits, and callers stop the render thread
    // first. Full teardown:
    if (r->device) {
        vkDeviceWaitIdle(r->device);
        for (auto& kv : r->importCache) {
            auto& imp = kv.second;
            if (imp->plane0View) vkDestroyImageView(r->device, imp->plane0View, nullptr);
            if (imp->plane1View) vkDestroyImageView(r->device, imp->plane1View, nullptr);
            if (imp->view) vkDestroyImageView(r->device, imp->view, nullptr);
            if (imp->ycbcrSampler) vkDestroySampler(r->device, imp->ycbcrSampler, nullptr);
            if (imp->image) vkDestroyImage(r->device, imp->image, nullptr);
            if (imp->mem) vkFreeMemory(r->device, imp->mem, nullptr);
            AHardwareBuffer_release(imp->ahb);
        }
        r->importCache.clear();
        r->freeImage(r->fusedTarget);
        r->freeImage(r->linearTarget);
        for (auto& im : r->llfLevels) r->freeImage(im);
        r->freeImage(r->llfScratch);
        r->freeImage(r->blurA); r->freeImage(r->blurB);
        r->freeImage(r->snapshotImg);
        r->freeImage(r->halIntermediate);
        r->freeImage(r->shadingTex); r->freeImage(r->hsvTex); r->freeImage(r->postLutTex);
        r->freeImage(r->curveTex); r->freeImage(r->llfLutTex);
        r->freeImage(r->analysisImg);
        if (r->queryPool) { vkDestroyQueryPool(r->device, r->queryPool, nullptr); r->queryPool = VK_NULL_HANDLE; }
        for (auto& up : r->pendingUploads) r->retireBuffers.push_back(Renderer::RetiredBuffer{up.staging, up.stagingMem, 0});
        r->pendingUploads.clear();
        r->processRetireQueue(true);
        for (int i = 0; i < 2; i++) {
            if (r->fusedUbo[i].map) vkUnmapMemory(r->device, r->fusedUbo[i].mem);
            if (r->fusedLinearUbo[i].map) vkUnmapMemory(r->device, r->fusedLinearUbo[i].mem);
            if (r->panelsUbo[i].map) vkUnmapMemory(r->device, r->panelsUbo[i].mem);
            if (r->fusedUbo[i].buf) vkDestroyBuffer(r->device, r->fusedUbo[i].buf, nullptr);
            if (r->fusedUbo[i].mem) vkFreeMemory(r->device, r->fusedUbo[i].mem, nullptr);
            if (r->panelsUbo[i].buf) vkDestroyBuffer(r->device, r->panelsUbo[i].buf, nullptr);
            if (r->panelsUbo[i].mem) vkFreeMemory(r->device, r->panelsUbo[i].mem, nullptr);
            for (int s = 0; s < 2; s++) {
                if (r->linearStage[s].buf) vkDestroyBuffer(r->device, r->linearStage[s].buf, nullptr);
                if (r->linearStage[s].mem) vkFreeMemory(r->device, r->linearStage[s].mem, nullptr);
            }
            if (r->analysisStage.buf) vkDestroyBuffer(r->device, r->analysisStage.buf, nullptr);
            if (r->analysisStage.mem) vkFreeMemory(r->device, r->analysisStage.mem, nullptr);
            if (r->linearSampler) vkDestroySampler(r->device, r->linearSampler, nullptr);
            if (r->nearestSampler) vkDestroySampler(r->device, r->nearestSampler, nullptr);
            if (r->pools[i]) vkDestroyDescriptorPool(r->device, r->pools[i], nullptr);
            if (r->persistPools[i]) vkDestroyDescriptorPool(r->device, r->persistPools[i], nullptr);
            if (r->cmdPools[i]) vkDestroyCommandPool(r->device, r->cmdPools[i], nullptr);
            if (r->imgAvail[i]) vkDestroySemaphore(r->device, r->imgAvail[i], nullptr);
            if (r->renderDone[i]) vkDestroySemaphore(r->device, r->renderDone[i], nullptr);
            if (r->frameFence[i]) vkDestroyFence(r->device, r->frameFence[i], nullptr);
        }
        auto destroyPipe = [&](VkPipeline p) { if (p) vkDestroyPipeline(r->device, p, nullptr); };
        destroyPipe(r->fusedPipe); destroyPipe(r->fusedLinearPipe);
        destroyPipe(r->lumaPipe); destroyPipe(r->downPipe); destroyPipe(r->remapPipe); destroyPipe(r->expandPipe);
        destroyPipe(r->blitPipe); destroyPipe(r->panelsPipe); destroyPipe(r->blurPipe);
        destroyPipe(r->backdropPipe); destroyPipe(r->halPipe); destroyPipe(r->fusedDualPipe);
        auto destroyLayout = [&](VkPipelineLayout l) { if (l) vkDestroyPipelineLayout(r->device, l, nullptr); };
        destroyLayout(r->fusedLayout); destroyLayout(r->fusedLinearLayout);
        destroyLayout(r->lumaLayout); destroyLayout(r->downLayout); destroyLayout(r->remapLayout);
        destroyLayout(r->expandLayout); destroyLayout(r->blitLayout); destroyLayout(r->panelsLayout);
        destroyLayout(r->blurLayout); destroyLayout(r->backdropLayout); destroyLayout(r->halLayout); destroyLayout(r->fusedDualLayout);
        vkDestroyDevice(r->device, nullptr);
    }
    if (r->surface) vkDestroySurfaceKHR(r->inst, r->surface, nullptr);
    if (r->inst) vkDestroyInstance(r->inst, nullptr);
    delete r;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetWindow(
        JNIEnv* env, jobject thiz, jlong handle, jobject surfaceObj, jint w, jint h) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return JNI_FALSE;
    ANativeWindow* win = ANativeWindow_fromSurface(env, surfaceObj);
    if (!win) return JNI_FALSE;
    if (r->window == win && r->swapchain && r->swapW == (uint32_t)w && r->swapH == (uint32_t)h) { ANativeWindow_release(win); return JNI_TRUE; }
    r->destroySwapchain();
    if (r->surface) { vkDestroySurfaceKHR(r->inst, r->surface, nullptr); r->surface = VK_NULL_HANDLE; }
    if (r->window) ANativeWindow_release(r->window);
    r->window = win;
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = win;
    if (vkCreateAndroidSurfaceKHR(r->inst, &sci, nullptr, &r->surface) != VK_SUCCESS) return JNI_FALSE;
    bool ok = r->createSwapchain((uint32_t)w, (uint32_t)h);
    if (ok) r->surfaceAliveFlag = true;
    if (!ok) {
        vkDestroySurfaceKHR(r->inst, r->surface, nullptr);
        r->surface = VK_NULL_HANDLE;
        ANativeWindow_release(r->window);
        r->window = nullptr;
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeReleaseWindow(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    r->surfaceAliveFlag = false;
    r->destroySwapchain();
    if (r->surface) { vkDestroySurfaceKHR(r->inst, r->surface, nullptr); r->surface = VK_NULL_HANDLE; }
    if (r->window) { ANativeWindow_release(r->window); r->window = nullptr; }
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeProbeImport(
        JNIEnv* env, jobject thiz, jlong handle, jint w, jint h, jint ahbFormat, jint usage) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || !r->device) return JNI_FALSE;
    AHardwareBuffer_Desc desc{};
    desc.width = (uint32_t)w; desc.height = (uint32_t)h; desc.layers = 1;
    desc.format = (uint32_t)ahbFormat;
    desc.usage = (uint64_t)(uint32_t)usage;
    AHardwareBuffer* buf = nullptr;
    if (AHardwareBuffer_allocate(&desc, &buf) != 0 || !buf) return JNI_FALSE;
    auto imp = r->importAhb(buf, false);
    bool ok = imp != nullptr && (ahbFormat != 0x23 || imp->ycbcrSampler != VK_NULL_HANDLE);
    if (imp) {
        std::lock_guard<std::mutex> lock(r->importMutex);
        r->importCache.erase(buf);
        if (imp->plane0View) vkDestroyImageView(r->device, imp->plane0View, nullptr);
        if (imp->plane1View) vkDestroyImageView(r->device, imp->plane1View, nullptr);
        if (imp->view) vkDestroyImageView(r->device, imp->view, nullptr);
        if (imp->ycbcrSampler) vkDestroySampler(r->device, imp->ycbcrSampler, nullptr);
        if (imp->image) vkDestroyImage(r->device, imp->image, nullptr);
        if (imp->mem) vkFreeMemory(r->device, imp->mem, nullptr);
    }
    AHardwareBuffer_release(buf);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeFlushImportCache(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    // Release cached AHB imports at capture start (post needs the memory;
    // entries retire by the usual frame-age rule). Keep lastRawImp's entry:
    // the next fused dispatch may still sample it.
    std::lock_guard<std::mutex> lock(r->importMutex);
    for (auto it = r->importCache.begin(); it != r->importCache.end();) {
        if (r->lastRawImp && it->second.get() == r->lastRawImp.get()) { ++it; continue; }
        r->retireImports.push_back(Renderer::RetiredImport{it->second, r->frameCounter});
        it = r->importCache.erase(it);
    }
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetMode(
        JNIEnv* env, jobject thiz, jlong handle, jint mode) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (r) r->mode = mode;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeQueueRawFrame(
        JNIEnv* env, jobject thiz, jlong handle, jobject hbObj, jint w, jint h, jint fmt) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || !hbObj) return JNI_FALSE;
    AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, hbObj);
    if (!ahb) return JNI_FALSE;
    AHardwareBuffer_acquire(ahb);
    if (r->pendingRaw.present && r->pendingRaw.ahb) AHardwareBuffer_release(r->pendingRaw.ahb);
    r->pendingRaw = {ahb, w, h, fmt, true};
    r->hasRawFrame = true;
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeQueueHalFrame(
        JNIEnv* env, jobject thiz, jlong handle, jobject hbObj, jint w, jint h, jint ahbFormat) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || !hbObj) return JNI_FALSE;
    AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, hbObj);
    if (!ahb) return JNI_FALSE;
    AHardwareBuffer_acquire(ahb);
    if (r->pendingHal.present && r->pendingHal.ahb) AHardwareBuffer_release(r->pendingHal.ahb);
    r->pendingHal = {ahb, w, h, ahbFormat, true};
    r->hasHalFrame = true;
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetFusedParams(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray floats, jintArray ints) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    jfloat* f = env->GetFloatArrayElements(floats, nullptr);
    jint* i = env->GetIntArrayElements(ints, nullptr);
    if (f && i) {
        std::memcpy(r->fusedParams, f, sizeof(r->fusedParams));
        std::memcpy(r->fusedInts, i, sizeof(r->fusedInts));
        // UBO map writes are deferred to renderFrame after the slot fence
        // wait: writing both slots here raced the previous frame still
        // executing on GPU (half-updated CCM/exposure -> flicker pops).
    }
    if (f) env->ReleaseFloatArrayElements(floats, f, JNI_ABORT);
    if (i) env->ReleaseIntArrayElements(ints, i, JNI_ABORT);
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetBlitPush(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray floats) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    jfloat* f = env->GetFloatArrayElements(floats, nullptr);
    if (f) {
        std::memcpy(r->blitPush, f, std::min<size_t>(sizeof(r->blitPush), 28 * sizeof(float)));
        env->ReleaseFloatArrayElements(floats, f, JNI_ABORT);
    }
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetPanels(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray packed, jint count,
        jfloatArray sampleMinMax, jfloatArray viewSize) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    r->panelsCount = std::max(0, std::min(8, count));
    jfloat* f = env->GetFloatArrayElements(packed, nullptr);
    if (f) {
        std::memset(r->panelsData, 0, sizeof(r->panelsData));
        size_t n = std::min(sizeof(r->panelsData), (size_t)r->panelsCount * 12 * sizeof(float));
        std::memcpy(r->panelsData, f, n);
        env->ReleaseFloatArrayElements(packed, f, JNI_ABORT);
    }
    auto copy4 = [&](jfloatArray arr, float* dst) {
        jfloat* a = env->GetFloatArrayElements(arr, nullptr);
        if (a) { std::memcpy(dst, a, 4 * sizeof(float)); env->ReleaseFloatArrayElements(arr, a, JNI_ABORT); }
    };
    copy4(sampleMinMax, r->sampleMinMax);
    copy4(viewSize, r->viewSizeArr);
    // UBO packing deferred to renderFrame after the slot fence wait (see
    // nativeSetFusedParams): writing both slots here raced in-flight work.
    // Compute the dispatch union AABB (image texels) for bounded dispatch.
    r->panelDispW = 0;
    r->panelDispH = 0;
    {
        float vw = r->viewSizeArr[0], vh = r->viewSizeArr[1];
        float minX = vw, minY = vh, maxX = 0, maxY = 0;
        bool any = false;
        for (int i = 0; i < r->panelsCount; i++) {
            const float* d = &r->panelsData[i * 12];
            if (d[10] < 0.5f) continue;
            float bound = std::sqrt(d[2] * d[2] + d[3] * d[3]) + d[5] + d[8] + 2.f;
            float cx = d[0], cyImg = vh - d[1];
            minX = std::min(minX, cx - bound); maxX = std::max(maxX, cx + bound);
            minY = std::min(minY, cyImg - bound); maxY = std::max(maxY, cyImg + bound);
            any = true;
        }
        if (any) {
            int32_t x0 = std::max(0, (int32_t)std::floor(minX)) & ~7;
            int32_t y0 = std::max(0, (int32_t)std::floor(minY)) & ~7;
            int32_t x1 = std::min((int32_t)vw, (int32_t)std::ceil(maxX));
            int32_t y1 = std::min((int32_t)vh, (int32_t)std::ceil(maxY));
            x1 = (x1 + 7) & ~7; y1 = (y1 + 7) & ~7;
            x1 = std::min(x1, (int32_t)vw); y1 = std::min(y1, (int32_t)vh);
            r->panelDispX = x0; r->panelDispY = y0;
            r->panelDispW = std::max(0, x1 - x0);
            r->panelDispH = std::max(0, y1 - y0);
        }
    }
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeUploadShading(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray rgba, jint cols, jint rows) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || cols <= 0 || rows <= 0) return JNI_FALSE;
    r->shadingOn = false;
    jfloat* f = env->GetFloatArrayElements(rgba, nullptr);
    if (!f) return JNI_FALSE;
    size_t n = (size_t)cols * rows * 4;
    std::vector<uint16_t> half(n);
    for (size_t i = 0; i < n; i++) {
        float v = f[i];
        uint32_t x = *(uint32_t*)&v;
        uint32_t sign = (x >> 16) & 0x8000;
        int exp = (int)((x >> 23) & 0xff) - 112;
        uint32_t mant = x & 0x7fffff;
        uint16_t h;
        if (exp <= 0) {
            if (exp < -10) h = (uint16_t)sign;
            else { mant |= 0x800000; h = (uint16_t)(sign | (mant >> (14 - exp))); }
        } else if (exp >= 31) h = (uint16_t)(sign | 0x7c00);
        else h = (uint16_t)(sign | (exp << 10) | (mant >> 13));
        half[i] = h;
    }
    env->ReleaseFloatArrayElements(rgba, f, JNI_ABORT);
    bool ok = r->uploadTex(r->shadingTex, VK_FORMAT_R16G16B16A16_SFLOAT, cols, rows, half.data(), n * 2);
    r->shadingOn = ok;
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeUploadHsv(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray rgb, jint w, jint h) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || w <= 0 || h <= 0) return JNI_FALSE;
    jfloat* f = env->GetFloatArrayElements(rgb, nullptr);
    if (!f) return JNI_FALSE;
    size_t n = (size_t)w * h * 3;
    std::vector<uint16_t> half((size_t)w * h * 4);
    auto toHalf = [](float v) -> uint16_t {
        uint32_t x = *(uint32_t*)&v;
        uint32_t sign = (x >> 16) & 0x8000;
        int exp = (int)((x >> 23) & 0xff) - 112;
        uint32_t mant = x & 0x7fffff;
        if (exp <= 0) {
            if (exp < -10) return (uint16_t)sign;
            mant |= 0x800000;
            return (uint16_t)(sign | (mant >> (14 - exp)));
        }
        if (exp >= 31) return (uint16_t)(sign | 0x7c00);
        return (uint16_t)(sign | (exp << 10) | (mant >> 13));
    };
    for (size_t i = 0, o = 0; i < n; i += 3, o += 4) {
        half[o] = toHalf(f[i]); half[o + 1] = toHalf(f[i + 1]); half[o + 2] = toHalf(f[i + 2]); half[o + 3] = 0x3c00;
    }
    env->ReleaseFloatArrayElements(rgb, f, JNI_ABORT);
    return r->uploadTex(r->hsvTex, VK_FORMAT_R16G16B16A16_SFLOAT, (uint32_t)w, (uint32_t)h, half.data(), half.size() * 2) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeUploadPostLut(
        JNIEnv* env, jobject thiz, jlong handle, jbyteArray rgba, jint w, jint h) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || w <= 0 || h <= 0) return JNI_FALSE;
    jbyte* b = env->GetByteArrayElements(rgba, nullptr);
    if (!b) return JNI_FALSE;
    bool ok = r->uploadTex(r->postLutTex, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)w, (uint32_t)h, b, (size_t)w * h * 4);
    env->ReleaseByteArrayElements(rgba, b, JNI_ABORT);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeUploadCurve(
        JNIEnv* env, jobject thiz, jlong handle, jbyteArray rgba1024) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return JNI_FALSE;
    jbyte* b = env->GetByteArrayElements(rgba1024, nullptr);
    if (!b) return JNI_FALSE;
    bool ok = r->uploadTex(r->curveTex, VK_FORMAT_R8G8B8A8_UNORM, 1024, 1, b, 1024 * 4);
    env->ReleaseByteArrayElements(rgba1024, b, JNI_ABORT);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeUploadLlfLut(
        JNIEnv* env, jobject thiz, jlong handle, jfloatArray lut512x24) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return JNI_FALSE;
    jfloat* f = env->GetFloatArrayElements(lut512x24, nullptr);
    if (!f) return JNI_FALSE;
    const size_t n = 512 * 24;
    std::vector<uint16_t> half(n * 4);
    for (size_t i = 0; i < n; i++) {
        float v = f[i];
        uint32_t x = *(uint32_t*)&v;
        uint32_t sign = (x >> 16) & 0x8000;
        int exp = (int)((x >> 23) & 0xff) - 112;
        uint32_t mant = x & 0x7fffff;
        uint16_t h;
        if (exp <= 0) {
            if (exp < -10) h = (uint16_t)sign;
            else { mant |= 0x800000; h = (uint16_t)(sign | (mant >> (14 - exp))); }
        } else if (exp >= 31) h = (uint16_t)(sign | 0x7c00);
        else h = (uint16_t)(sign | (exp << 10) | (mant >> 13));
        half[i * 4] = h; half[i * 4 + 1] = h; half[i * 4 + 2] = h;
        half[i * 4 + 3] = 0x3c00;
    }
    env->ReleaseFloatArrayElements(lut512x24, f, JNI_ABORT);
    bool ok = r->uploadTex(r->llfLutTex, VK_FORMAT_R16G16B16A16_SFLOAT, 512, 24, half.data(), half.size() * 2);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeSetLlfLevels(
        JNIEnv* env, jobject thiz, jlong handle, jintArray widths, jintArray heights, jint count, jint maxBaseW, jint maxBaseH) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return;
    jint* w = env->GetIntArrayElements(widths, nullptr);
    jint* h = env->GetIntArrayElements(heights, nullptr);
    if (!w || !h) return;
    int n = std::max(0, std::min(8, count));
    for (int i = 0; i < n; i++) { r->llfLevelW[i] = w[i]; r->llfLevelH[i] = h[i]; }
    r->llfLevelCount = n;
    env->ReleaseIntArrayElements(widths, w, JNI_ABORT);
    env->ReleaseIntArrayElements(heights, h, JNI_ABORT);
    // Preallocate level images at max-base (scale 1.0) dims: governor
    // scale steps then only change dispatch dims, never reallocations.
    uint32_t mw = (uint32_t)std::max(1, (int)maxBaseW), mh = (uint32_t)std::max(1, (int)maxBaseH);
    if (n > 0) r->ensureImage(r->llfScratch, VK_FORMAT_R16_SFLOAT, mw, mh, // R16F: only .r used
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    for (int i = 0; i < n; i++) {
        r->ensureImage(r->llfLevels[i], VK_FORMAT_R16_SFLOAT, mw, mh,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        r->ensureImage(r->llfRecon[i], VK_FORMAT_R16_SFLOAT, mw, mh,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        mw = std::max(1u, (mw + 1) / 2);
        mh = std::max(1u, (mh + 1) / 2);
    }
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeRequestSnapshot(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (r) r->snapshotWanted = true;
}

JNIEXPORT void JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeRequestAnalysis(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (r) r->analysisWanted = true;
}

// flags: 1=linear, 2=pyramid, 4=blur, 8=backdrop, 16=panels, 32=halfStart luma mode
// frameFloats: [blurOffX, blurOffY, scrimR, scrimG, scrimB, scrimAlpha, rotQuarter, mirror]
// Returns submit duration ns (governor input), or -1 when nothing presented.
JNIEXPORT jlong JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeRenderFrame(
        JNIEnv* env, jobject thiz, jlong handle, jint flags,
        jint fusedW, jint fusedH, jint sharpW, jint sharpH,
        jint sharpLeft, jint sharpBottomGL, jint viewW, jint viewH,
        jfloatArray frameFloats) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || !r->pipelinesReady || !r->swapchain || r->mode == 0) return -1;
    float ff[10] = {};
    if (frameFloats) {
        jfloat* f = env->GetFloatArrayElements(frameFloats, nullptr);
        if (f) {
            size_t n = std::min<size_t>(10, (size_t)env->GetArrayLength(frameFloats));
            std::memcpy(ff, f, n * sizeof(float));
            env->ReleaseFloatArrayElements(frameFloats, f, JNI_ABORT);
        }
    }
    const int slot = r->frameSlot;
    vkWaitForFences(r->device, 1, &r->frameFence[slot], VK_TRUE, UINT64_MAX);
    r->releasePendingRefs(slot);
    vkResetDescriptorPool(r->device, r->pools[slot], 0);
    // Governor input: whole frame-section CPU time from here to present
    // (mirrors the GL measurement of fused+pyramid+blur submission, which
    // stalls under GPU backpressure). Measuring only submit+present made
    // the render-scale governor oscillate with the FIFO present queue.
    auto frameT0 = std::chrono::steady_clock::now();
    r->frameCounter++;
    r->processRetireQueue(false);
    // Reap this slot's GPU timestamps from its last frame (fence waited).
    uint64_t gpuNsReaped = 0;
    if (r->queryPool && r->queryPending[slot]) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(r->device, r->queryPool, (uint32_t)(slot * 2), 2, sizeof(ts), ts, sizeof(ts[0]), 0) == VK_SUCCESS) {
            if (ts[1] >= ts[0] && r->timestampPeriodNs > 0.f) {
                gpuNsReaped = (uint64_t)((ts[1] - ts[0]) * (double)r->timestampPeriodNs);
            }
            r->queryPending[slot] = false;
        }
    }
    // Pack this slot's UBOs now that its previous frame has retired.
    if (r->fusedUbo[slot].map) {
        std::memcpy(r->fusedUbo[slot].map, r->fusedParams, sizeof(r->fusedParams));
        std::memcpy(r->fusedUbo[slot].map + 288, r->fusedInts, sizeof(r->fusedInts));
    }
    if (r->fusedLinearUbo[slot].map) {
        // Linear analysis must see outSize = its own 512x384 target; sharing
        // the display outSize made it sample a scale-dependent sub-rect,
        // destabilizing the curve/ABLC estimators (tone pumping).
        std::memcpy(r->fusedLinearUbo[slot].map, r->fusedParams, sizeof(r->fusedParams));
        std::memcpy(r->fusedLinearUbo[slot].map + 288, r->fusedInts, sizeof(r->fusedInts));
        float* lp = (float*)r->fusedLinearUbo[slot].map;
        lp[36] = 512.f; lp[37] = 384.f;
    }
    if (r->panelsUbo[slot].map) {
        uint8_t* m = r->panelsUbo[slot].map;
        std::memset(m, 0, 512);
        for (int i = 0; i < r->panelsCount; i++) {
            float* dstC = (float*)(m + i * 16);
            float* dstM = (float*)(m + 128 + i * 16);
            float* dstD = (float*)(m + 256 + i * 16);
            const float* src = &r->panelsData[i * 12];
            dstC[0] = src[0]; dstC[1] = src[1]; dstC[2] = src[2]; dstC[3] = src[3];
            dstM[0] = src[4]; dstM[1] = src[5]; dstM[2] = src[6]; dstM[3] = src[7];
            dstD[0] = src[8]; dstD[1] = src[9]; dstD[2] = src[10]; dstD[3] = 0.f;
        }
        std::memcpy(m + 384, r->sampleMinMax, 4 * sizeof(float));
        std::memcpy(m + 400, r->viewSizeArr, 4 * sizeof(float));
        *(int*)(m + 416) = r->panelsCount;
    }

    uint32_t swapIdx = 0;
    VkResult acq = VK_TIMEOUT;
    for (int attempt = 0; attempt < 40; attempt++) {
        acq = vkAcquireNextImageKHR(r->device, r->swapchain, 50'000'000ull, r->imgAvail[slot], VK_NULL_HANDLE, &swapIdx);
        if (acq == VK_SUCCESS || acq == VK_SUBOPTIMAL_KHR) break;
        if (acq != VK_TIMEOUT) break;
        if (!r->surfaceAliveFlag.load()) return -1;
    }
    if (acq == VK_TIMEOUT) return -1; // no image this vsync; retry next frame (excluded from governor)
    if (acq == VK_ERROR_OUT_OF_DATE_KHR || acq == VK_SUBOPTIMAL_KHR) {
        int32_t ww = ANativeWindow_getWidth(r->window), hh = ANativeWindow_getHeight(r->window);
        r->destroySwapchain();
        if (!r->createSwapchain((uint32_t)ww, (uint32_t)hh)) return -1;
        acq = vkAcquireNextImageKHR(r->device, r->swapchain, UINT64_MAX, r->imgAvail[slot], VK_NULL_HANDLE, &swapIdx);
        if (acq != VK_SUCCESS) return -1;
    } else if (acq != VK_SUCCESS) {
        return -1;
    }
    VkCommandBuffer cmd = r->beginCmd(slot);
    // Deferred texture uploads (see uploadTex): copy staging into place
    // before any dispatch samples these textures this frame.
    if (!r->pendingUploads.empty()) {
        // Batched barriers: one flush for all upload transitions per direction.
        std::vector<VkImageMemoryBarrier> ub;
        ub.reserve(r->pendingUploads.size());
        for (auto& up : r->pendingUploads) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.image = up.img->image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.baseMipLevel = 0;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.baseArrayLayer = 0;
            b.subresourceRange.layerCount = 1;
            ub.push_back(b);
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, (uint32_t)ub.size(), ub.data());
        for (auto& up : r->pendingUploads) {
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {up.w, up.h, 1};
            vkCmdCopyBufferToImage(cmd, up.staging, up.img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        }
        ub.clear();
        for (auto& up : r->pendingUploads) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.image = up.img->image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ub.push_back(b);
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, (uint32_t)ub.size(), ub.data());
        for (auto& up : r->pendingUploads) {
            r->retireBuffers.push_back(Renderer::RetiredBuffer{up.staging, up.stagingMem, r->frameCounter});
        }
    }
    r->pendingUploads.clear();
    if (r->queryPool) {
        vkCmdResetQueryPool(cmd, r->queryPool, (uint32_t)(slot * 2), 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, r->queryPool, (uint32_t)(slot * 2));
    }
    const VkImage swapImg = r->swapImages[swapIdx];
    const VkImageView swapView = r->swapViews[swapIdx];
    r->transition(cmd, swapImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    auto toGeneral = [&](ImageRes& img) {
        if (img.valid() && !img.general) {
            r->transition(cmd, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                          0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            img.general = true;
        }
    };
    struct PendingWrite {
        VkDescriptorImageInfo imgInfo;
        VkDescriptorBufferInfo bufInfo;
    };
    std::vector<PendingWrite> pendingInfos;
    pendingInfos.reserve(64);
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(16);
    auto writeImage = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkImageView view, VkSampler sampler) {
        pendingInfos.push_back(PendingWrite{{sampler, view, VK_IMAGE_LAYOUT_GENERAL}, {}});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set; w.dstBinding = binding; w.descriptorCount = 1;
        w.descriptorType = type;
        w.pImageInfo = &pendingInfos.back().imgInfo;
        writes.push_back(w);
    };
    auto writeBuffer = [&](VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize range) {
        pendingInfos.push_back(PendingWrite{{}, {buf, 0, range}});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set; w.dstBinding = binding; w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &pendingInfos.back().bufInfo;
        writes.push_back(w);
    };
    auto flushWrites = [&]() {
        if (!writes.empty()) vkUpdateDescriptorSets(r->device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
        writes.clear();
    };
    auto dispatch = [&](VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet set,
                        const void* push, uint32_t pushBytes, uint32_t w, uint32_t h) {
        if (set == VK_NULL_HANDLE) { writes.clear(); return; }
        flushWrites();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        if (push && pushBytes) vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, push);
        vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
    };
    auto imgBarrier = [&](VkImage img) {
        r->barrier(cmd, img, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    };
    // Post-write barrier where the next use is read-only: narrower dstAccess
    // lets the driver skip the write flush. (WAR across frames relies on
    // same-queue order + fence waits, as before.)
    auto imgBarrierRead = [&](VkImage img) {
        r->barrier(cmd, img, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    };
    auto dummyOf = [&](bool half) -> VkImageView {
        return half ? r->dummy16.view : r->dummy8.view;
    };
    // Persistent descriptor sets (pyramid/blur/backdrop/panels): allocated
    // once per (kind,slot,idx) from the never-reset persist pool; bindings
    // rewritten only when the bound view/buffer changes. Falls back to a
    // fresh per-frame set (unconditional writes) if the persist pool fails.
    auto pentry = [&](int kind, int slot, int idx, VkDescriptorSetLayout layout) -> Renderer::PersistEntry* {
        auto key = std::make_tuple(kind, slot, idx);
        auto it = r->persistCache.find(key);
        if (it != r->persistCache.end()) return &it->second;
        VkDescriptorSet sset = VK_NULL_HANDLE;
        if (r->persistPools[slot]) {
            VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            VkDescriptorSetLayout lay = layout;
            sai.descriptorPool = r->persistPools[slot];
            sai.pSetLayouts = &lay;
            sai.descriptorSetCount = 1;
            if (vkAllocateDescriptorSets(r->device, &sai, &sset) == VK_SUCCESS) {
                Renderer::PersistEntry e;
                e.set = sset;
                e.persistent = true;
                return &r->persistCache.emplace(key, e).first->second;
            }
        }
        return nullptr;
    };
    auto wrE = [&](Renderer::PersistEntry* e, uint32_t b, VkImageView v, VkSampler samp, VkDescriptorType t) {
        if (e->views[b] != v) { writeImage(e->set, b, t, v, samp); e->views[b] = v; }
    };
    auto wrU = [&](Renderer::PersistEntry* e, uint32_t b, VkBuffer buf, VkDeviceSize range) {
        if (e->ubo != buf) { writeBuffer(e->set, b, buf, range); e->ubo = buf; }
    };

    const bool needPyramid = (flags & 2) && r->llfLevelCount > 0;
    const bool needBlur = (flags & 4) != 0;
    const bool needBackdrop = (flags & 8) != 0;

    std::shared_ptr<Imported> rawImp;
    bool didSource = false;
    bool dualDone = false;
    ImageRes* srcImg = nullptr;

    bool importedNow = false;
    if (r->mode == 1) {
        if (r->pendingRaw.present) {
            rawImp = r->importAhb(r->pendingRaw.ahb, false);
            AHardwareBuffer_release(r->pendingRaw.ahb);
            r->pendingRaw = {};
            if (rawImp && rawImp->format == VK_FORMAT_R16_UINT) {
                r->lastRawImp = rawImp;
                r->hasRawFrame = true;
                importedNow = true;
            } else {
                rawImp.reset();
            }
        }
        if ((flags & 1) && r->fusedDualPipe && (importedNow || (flags & 64)) && r->hasRawFrame && r->lastRawImp) {
            bool dualOk = r->ensureImage(r->fusedTarget, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)sharpW, (uint32_t)sharpH,
                                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                       && r->ensureImage(r->linearTarget, VK_FORMAT_R16G16B16A16_SFLOAT, 512, 384,
                                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            if (dualOk) {
                toGeneral(r->fusedTarget);
                toGeneral(r->linearTarget);
                VkDescriptorSet set = r->allocSet(r->pools[slot], r->fusedDualSetLayout);
                writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->lastRawImp->view, r->nearestSampler);
                writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->shadingTex.valid() ? r->shadingTex.view : dummyOf(true), r->linearSampler);
                writeImage(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->hsvTex.valid() ? r->hsvTex.view : dummyOf(false), r->linearSampler);
                writeImage(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->postLutTex.valid() ? r->postLutTex.view : dummyOf(false), r->linearSampler);
                writeImage(set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->curveTex.valid() ? r->curveTex.view : dummyOf(false), r->linearSampler);
                writeImage(set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->fusedTarget.view, VK_NULL_HANDLE);
                writeBuffer(set, 6, r->fusedUbo[slot].buf, 304);
                writeImage(set, 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->linearTarget.view, VK_NULL_HANDLE);
                writeBuffer(set, 8, r->fusedLinearUbo[slot].buf, 304);
                dispatch(r->fusedDualPipe, r->fusedDualLayout, set, nullptr, 0,
                         (uint32_t)std::max(fusedW, 512), (uint32_t)std::max(fusedH, 384));
                {
                    VkImageMemoryBarrier b2[2]{};
                    for (int bi = 0; bi < 2; bi++) {
                        b2[bi].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b2[bi].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                        b2[bi].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                        b2[bi].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                        b2[bi].dstAccessMask = bi == 0 ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
                        b2[bi].image = bi == 0 ? r->fusedTarget.image : r->linearTarget.image;
                        b2[bi].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    }
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 2, b2);
                }
                didSource = true;
                dualDone = true;
                r->fusedGeneration++;
            }
        }
        if (!dualDone && (importedNow || (flags & 64)) && r->hasRawFrame && r->lastRawImp) {
            if (r->ensureImage(r->fusedTarget, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)sharpW, (uint32_t)sharpH,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                toGeneral(r->fusedTarget);
                VkDescriptorSet set;
                if (r->fusedSets[slot]) {
                    set = r->fusedSets[slot];
                    auto wr = [&](uint32_t b, VkImageView v, VkSampler samp, VkDescriptorType t) {
                        if (r->lastFusedViews[slot][b] != v) { writeImage(set, b, t, v, samp); r->lastFusedViews[slot][b] = v; }
                    };
                    wr(0, r->lastRawImp->view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                    wr(1, r->shadingTex.valid() ? r->shadingTex.view : dummyOf(true), r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                    wr(2, r->hsvTex.valid() ? r->hsvTex.view : dummyOf(false), r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                    wr(3, r->postLutTex.valid() ? r->postLutTex.view : dummyOf(false), r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                    wr(4, r->curveTex.valid() ? r->curveTex.view : dummyOf(false), r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                    wr(5, r->fusedTarget.view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                } else {
                    set = r->allocSet(r->pools[slot], r->fusedSetLayout);
                    writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->lastRawImp->view, r->nearestSampler);
                    writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->shadingTex.valid() ? r->shadingTex.view : dummyOf(true), r->linearSampler);
                    writeImage(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->hsvTex.valid() ? r->hsvTex.view : dummyOf(false), r->linearSampler);
                    writeImage(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->postLutTex.valid() ? r->postLutTex.view : dummyOf(false), r->linearSampler);
                    writeImage(set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->curveTex.valid() ? r->curveTex.view : dummyOf(false), r->linearSampler);
                    writeImage(set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->fusedTarget.view, VK_NULL_HANDLE);
                    writeBuffer(set, 6, r->fusedUbo[slot].buf, 304);
                }
                dispatch(r->fusedPipe, r->fusedLayout, set, nullptr, 0, (uint32_t)fusedW, (uint32_t)fusedH);
                imgBarrierRead(r->fusedTarget.image);
                didSource = true;
                r->fusedGeneration++;
            }
        }
        srcImg = &r->fusedTarget;
    } else if (r->mode == 2) {
        std::shared_ptr<Imported> halImp;
        if (r->pendingHal.present) {
            halImp = r->importAhb(r->pendingHal.ahb, true);
            AHardwareBuffer_release(r->pendingHal.ahb);
            int pw = r->pendingHal.w, ph = r->pendingHal.h;
            r->pendingHal = {};
            if (halImp) {
                r->hasHalFrame = true;
                if (r->ensureImage(r->halIntermediate, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)sharpW, (uint32_t)sharpH,
                                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                    toGeneral(r->halIntermediate);
                    bool manualYuv = halImp->plane0View != VK_NULL_HANDLE && halImp->plane1View != VK_NULL_HANDLE;
                    VkDescriptorSet set;
                    if (r->halSets[slot]) {
                        set = r->halSets[slot];
                        auto wr = [&](uint32_t b, VkImageView v, VkSampler samp, VkDescriptorType t) {
                            if (r->lastHalViews[slot][b] != v) { writeImage(set, b, t, v, samp); r->lastHalViews[slot][b] = v; }
                        };
                        wr(0, manualYuv ? halImp->plane0View : halImp->view,
                           (!manualYuv && halImp->ycbcrSampler) ? halImp->ycbcrSampler : r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                        wr(1, manualYuv ? halImp->plane1View : halImp->view, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                        wr(2, r->halIntermediate.view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                    } else {
                        set = r->allocSet(r->pools[slot], r->halSetLayout);
                        writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, manualYuv ? halImp->plane0View : halImp->view,
                                   (!manualYuv && halImp->ycbcrSampler) ? halImp->ycbcrSampler : r->linearSampler);
                        writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, manualYuv ? halImp->plane1View : halImp->view, r->linearSampler);
                        writeImage(set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->halIntermediate.view, VK_NULL_HANDLE);
                    }
                    struct HalPush { float srcW, srcH, mirror, manual; int32_t rot[4]; } push{(float)pw, (float)ph, ff[7], manualYuv ? 1.f : 0.f, {(int32_t)(ff[6] + 0.5f), 0, 0, 0}};
                    dispatch(r->halPipe, r->halLayout, set, &push, sizeof(push), (uint32_t)sharpW, (uint32_t)sharpH);
                    imgBarrierRead(r->halIntermediate.image);
                    didSource = true;
                }
            }
        }
        srcImg = &r->halIntermediate;
    }

    const bool haveSrc = didSource || (r->mode == 1 && r->hasRawFrame && r->fusedTarget.valid())
            || (r->mode == 2 && r->hasHalFrame && r->halIntermediate.valid());

    // LLF pyramid (RAW mode only; HAL mode passes llfOn=0 in blit push).
    // Rebuild iff fused was dispatched this frame (didSource is ground
    // truth for "fused content changed"): Java's consumedNew misses
    // native importedNow frames when queueing drops, and a stale pyramid
    // against fresh fused content alternates the LLF gain frame-to-frame
    // (highlight flicker). Duplicate presents reuse the matched pair.
    // No LUT-validity condition: remap falls back to a dummy LUT view,
    // and gating on it caused transient skips (flicker regression).
    const bool pyrForce = r->pyramidDirtyNext;
    r->pyramidDirtyNext = false;
    const uint64_t allocFailBefore = r->allocFailCount;
    if ((didSource || needPyramid || pyrForce) && r->mode == 1 && haveSrc && srcImg && srcImg->valid()) {
        const int n = r->llfLevelCount;
        toGeneral(r->llfScratch);
        bool halfStart = (flags & 32) != 0;
        // L0 luma
        {
            toGeneral(r->llfLevels[0]);
            auto* pe = pentry(2, slot, 0, r->lumaSetLayout);
            VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->lumaSetLayout);
            if (pe) { wrE(pe, 0, srcImg->view, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfLevels[0].view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
            else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, srcImg->view, r->linearSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfLevels[0].view, VK_NULL_HANDLE); }
            struct LumaPush { int32_t mode; int32_t pad; float ox, oy; float fx, fy; } push{halfStart ? 2 : 0, 0,
                    (float)r->llfLevelW[0], (float)r->llfLevelH[0],
                    r->fusedTarget.w > 0 ? (float)fusedW / (float)r->fusedTarget.w : 1.f,
                    r->fusedTarget.h > 0 ? (float)fusedH / (float)r->fusedTarget.h : 1.f};
            dispatch(r->lumaPipe, r->lumaLayout, set, &push, sizeof(push),
                     (uint32_t)r->llfLevelW[0], (uint32_t)r->llfLevelH[0]);
            imgBarrierRead(r->llfLevels[0].image);
        }
        for (int i = 1; i < n; i++) {
            toGeneral(r->llfLevels[i]);
            // Down H: G[i-1] -> scratch (w_i x h_{i-1})
            {
                auto* pe = pentry(3, slot, i, r->downSetLayout);
                VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->downSetLayout);
                if (pe) { wrE(pe, 0, r->llfLevels[i - 1].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfScratch.view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
                else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfLevels[i - 1].view, r->nearestSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfScratch.view, VK_NULL_HANDLE); }
                struct DownPush { int32_t inW, inH, stage, pad; } push{r->llfLevelW[i - 1], r->llfLevelH[i - 1], 0, 0};
                dispatch(r->downPipe, r->downLayout, set, &push, sizeof(push),
                         (uint32_t)r->llfLevelW[i], (uint32_t)r->llfLevelH[i - 1]);
                imgBarrierRead(r->llfScratch.image);
            }
            // Down V: scratch -> G[i]
            {
                auto* pe = pentry(4, slot, i, r->downSetLayout);
                VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->downSetLayout);
                if (pe) { wrE(pe, 0, r->llfScratch.view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfLevels[i].view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
                else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfScratch.view, r->nearestSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfLevels[i].view, VK_NULL_HANDLE); }
                struct DownPush { int32_t inW, inH, stage, pad; } push{r->llfLevelW[i], r->llfLevelH[i - 1], 1, 0};
                dispatch(r->downPipe, r->downLayout, set, &push, sizeof(push),
                         (uint32_t)r->llfLevelW[i], (uint32_t)r->llfLevelH[i]);
                imgBarrierRead(r->llfLevels[i].image);
            }
        }
        // recon[last] = G[last].r via luma mode 1
        {
            toGeneral(r->llfRecon[n - 1]);
            auto* pe = pentry(2, slot, 32 + (n - 1), r->lumaSetLayout);
            VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->lumaSetLayout);
            if (pe) { wrE(pe, 0, r->llfLevels[n - 1].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfRecon[n - 1].view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
            else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfLevels[n - 1].view, r->nearestSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfRecon[n - 1].view, VK_NULL_HANDLE); }
            struct LumaPush { int32_t mode; int32_t pad; float ox, oy; float fx, fy; } push{1, 0,
                    (float)r->llfLevelW[n - 1], (float)r->llfLevelH[n - 1], 1.f, 1.f};
            dispatch(r->lumaPipe, r->lumaLayout, set, &push, sizeof(push),
                     (uint32_t)r->llfLevelW[n - 1], (uint32_t)r->llfLevelH[n - 1]);
            imgBarrierRead(r->llfRecon[n - 1].image);
            // Scratch S is at max-level size already (ensure in setLlfLevels).
        }
        for (int i = n - 1; i >= 1; i--) {
            // Remap: coarse=G[i], fine=G[i-1], recon=recon[i] -> S (scratch)
            {
                auto* pe = pentry(5, slot, i, r->remapSetLayout);
                VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->remapSetLayout);
                VkImageView lutView = r->llfLutTex.valid() ? r->llfLutTex.view : dummyOf(true);
                if (pe) { wrE(pe, 0, r->llfLevels[i].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfLevels[i - 1].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 2, r->llfRecon[i].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 3, lutView, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 4, r->llfScratch.view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
                else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfLevels[i].view, r->nearestSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfLevels[i - 1].view, r->nearestSampler); writeImage(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfRecon[i].view, r->nearestSampler); writeImage(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, lutView, r->linearSampler); writeImage(set, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfScratch.view, VK_NULL_HANDLE); }
                struct RemapPush { int32_t fineW, fineH; float pad[2]; } push{r->llfLevelW[i - 1], r->llfLevelH[i - 1], {0, 0}};
                dispatch(r->remapPipe, r->remapLayout, set, &push, sizeof(push),
                         (uint32_t)r->llfLevelW[i], (uint32_t)r->llfLevelH[i]);
                imgBarrierRead(r->llfScratch.image);
            }
            // Expand: S + G[i-1] -> recon[i-1]
            {
                toGeneral(r->llfRecon[i - 1]);
                auto* pe = pentry(6, slot, i, r->expandSetLayout);
                VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->expandSetLayout);
                if (pe) { wrE(pe, 0, r->llfScratch.view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, r->llfLevels[i - 1].view, r->nearestSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 2, r->llfRecon[i - 1].view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
                else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfScratch.view, r->nearestSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->llfLevels[i - 1].view, r->nearestSampler); writeImage(set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->llfRecon[i - 1].view, VK_NULL_HANDLE); }
                struct ExpandPush { int32_t coarseW, coarseH; float pad[2]; } push{r->llfLevelW[i], r->llfLevelH[i], {0, 0}};
                dispatch(r->expandPipe, r->expandLayout, set, &push, sizeof(push),
                         (uint32_t)r->llfLevelW[i - 1], (uint32_t)r->llfLevelH[i - 1]);
                imgBarrierRead(r->llfRecon[i - 1].image);
            }
        }
    }

    if (r->allocFailCount != allocFailBefore) r->pyramidDirtyNext = true;

    // Backdrop blur (separable, two H+V iterations; first H folds the copy).
    if (needBlur && haveSrc && srcImg && srcImg->valid()) {
        const uint32_t blurW = ff[8] >= 1.f ? (uint32_t)ff[8] : std::max(1u, (uint32_t)viewW / 8);
        const uint32_t blurH = ff[9] >= 1.f ? (uint32_t)ff[9] : std::max(1u, (uint32_t)viewH / 8);
        bool okA = r->ensureImage(r->blurA, VK_FORMAT_R8G8B8A8_UNORM, blurW, blurH,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        bool okB = r->ensureImage(r->blurB, VK_FORMAT_R8G8B8A8_UNORM, blurW, blurH,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        if (okA && okB) {
            toGeneral(r->blurA); toGeneral(r->blurB);
            struct BlurPush { float srcW, srcH, dstW, dstH, minU, minV, sizeU, sizeV, offX, offY; int32_t mode; int32_t pad; };
            // One persistent set per pass index: descriptor updates are
            // host-side immediate, so sharing a set across passes with
            // different source bindings corrupts earlier recorded binds.
            int blurPassIdx = 0;
            auto blurPass = [&](VkImageView srcView, ImageRes& dst, int mode, float offX, float offY,
                                float srcW, float srcH, float minU, float minV, float sizeU, float sizeV) {
                auto* pe = pentry(7, slot, blurPassIdx++, r->blurSetLayout);
                VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->blurSetLayout);
                if (pe) { wrE(pe, 0, srcView, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, dst.view, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
                else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, srcView, r->linearSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, dst.view, VK_NULL_HANDLE); }
                BlurPush push{srcW, srcH, (float)blurW, (float)blurH, minU, minV, sizeU, sizeV, offX, offY, mode, 0};
                dispatch(r->blurPipe, r->blurLayout, set, &push, sizeof(push), blurW, blurH);
                imgBarrierRead(dst.image);
            };
            // Blur FBO is view-sized; the sharp source occupies the
            // sharp-rect subregion in sampler/GL uv space (matching the
            // backdrop/panel sampling rect).
            float bMinU = viewW > 0 ? sharpLeft / (float)viewW : 0.f;
            float bMinV = viewH > 0 ? sharpBottomGL / (float)viewH : 0.f; // sampler-space (GL) rect
            float bSizeU = viewW > 0 ? sharpW / (float)viewW : 1.f;
            float bSizeV = viewH > 0 ? sharpH / (float)viewH : 1.f;
            blurPass(srcImg->view, r->blurA, 0, ff[0], 0.f, (float)srcImg->w, (float)srcImg->h, bMinU, bMinV, bSizeU, bSizeV);
            blurPass(r->blurA.view, r->blurB, 1, 0.f, ff[1], (float)blurW, (float)blurH, 0.f, 0.f, 1.f, 1.f);
            blurPass(r->blurB.view, r->blurA, 1, ff[0], 0.f, (float)blurW, (float)blurH, 0.f, 0.f, 1.f, 1.f);
            blurPass(r->blurA.view, r->blurB, 1, 0.f, ff[1], (float)blurW, (float)blurH, 0.f, 0.f, 1.f, 1.f);
        }
    }

    if (haveSrc && srcImg && srcImg->valid()) {
        if (needBackdrop && r->blurB.valid()) {
            auto* pe = pentry(9, slot, 0, r->backdropSetLayout);
            VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->backdropSetLayout);
            if (pe) { wrE(pe, 0, r->blurB.view, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, swapView, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); }
            else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->blurB.view, r->linearSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, swapView, VK_NULL_HANDLE); }
            struct BdPush { float viewW, viewH, corner, scrimA; float originX, originY, sizeW, sizeH; float scrR, scrG, scrB, pad; float dispX, dispY, d1, d2; } basePush{
                    (float)viewW, (float)viewH, r->blitPush[0], ff[5],
                    (float)sharpLeft, (float)sharpBottomGL, (float)sharpW, (float)sharpH,
                    ff[2], ff[3], ff[4], 0.f, 0.f, 0.f, 0.f, 0.f};
            // Strip dispatches: only the bands + corner squares, instead of
            // a full-screen launch with per-pixel early-outs.
            {
                int32_t rX = sharpLeft;
                int32_t rTop = viewH - (sharpBottomGL + sharpH);
                int32_t rBot = rTop + sharpH;
                int32_t rRight = rX + sharpW;
                int32_t cr = (int32_t)std::lround(r->blitPush[0]); // corner radius px (GL coords, same in image space)
                struct Rect { int32_t x, y, w, h; };
                Rect strips[8];
                int ns = 0;
                strips[ns++] = {0, 0, viewW, std::max(0, rTop)};
                strips[ns++] = {0, rBot, viewW, std::max(0, viewH - rBot)};
                strips[ns++] = {0, rTop, std::max(0, rX), sharpH};
                strips[ns++] = {rRight, rTop, std::max(0, viewW - rRight), sharpH};
                if (cr > 0) {
                    strips[ns++] = {rX, rTop, cr, cr};
                    strips[ns++] = {std::max(0, rRight - cr), rTop, cr, cr};
                    strips[ns++] = {rX, std::max(0, rBot - cr), cr, cr};
                    strips[ns++] = {std::max(0, rRight - cr), std::max(0, rBot - cr), cr, cr};
                }
                for (int si = 0; si < ns; si++) {
                    auto& sr = strips[si];
                    int32_t cx = std::max(0, sr.x), cy = std::max(0, sr.y);
                    int32_t cw = std::min(sr.w, viewW - cx), ch = std::min(sr.h, viewH - cy);
                    if (cw <= 0 || ch <= 0) continue;
                    BdPush push = basePush;
                    push.dispX = (float)cx;
                    push.dispY = (float)cy;
                    dispatch(r->backdropPipe, r->backdropLayout, set, &push, sizeof(push), (uint32_t)cw, (uint32_t)ch);
                }
            }
            imgBarrier(swapImg);
        } else {
            // No backdrop: clear the letterbox area black before compositing.
            VkClearColorValue black{};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            // Barrier to transfer for the clear, then back handled by the
            // blit dependency below (clear before first shader write).
            r->barrier(cmd, swapImg, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdClearColorImage(cmd, swapImg, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &range);
            r->barrier(cmd, swapImg, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        // Blit composite into swapchain.
        {
            VkImageView reconView = r->dummy16.view;
            VkImageView g1View = r->dummy16.view;
            VkImageView g2View = r->dummy16.view;
            if (needPyramid && r->llfLevelCount > 0 && r->llfRecon[0].valid()) {
                reconView = r->llfRecon[0].view;
                g1View = r->llfLevelCount >= 2 && r->llfLevels[1].valid() ? r->llfLevels[1].view : reconView;
                g2View = r->llfLevelCount >= 3 && r->llfLevels[2].valid() ? r->llfLevels[2].view : g1View;
            }
            VkImageView snapView = r->snapshotValid && r->snapshotImg.valid() ? r->snapshotImg.view : dummyOf(false);
            VkDescriptorSet set;
            if (r->blitSets[slot]) {
                set = r->blitSets[slot];
                auto wr = [&](uint32_t b, VkImageView v, VkSampler samp, VkDescriptorType t) {
                    if (r->lastBlitViews[slot][b] != v) { writeImage(set, b, t, v, samp); r->lastBlitViews[slot][b] = v; }
                };
                wr(0, srcImg->view, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                wr(1, reconView, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                wr(2, g1View, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                wr(3, g2View, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                wr(4, snapView, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
                wr(5, swapView, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            } else {
                set = r->allocSet(r->pools[slot], r->blitSetLayout);
                writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, srcImg->view, r->linearSampler);
                writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, reconView, r->linearSampler);
                writeImage(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g1View, r->linearSampler);
                writeImage(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g2View, r->linearSampler);
                writeImage(set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, snapView, r->linearSampler);
                writeImage(set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, swapView, VK_NULL_HANDLE);
            }
            float push112[28];
            std::memcpy(push112, r->blitPush, sizeof(push112));
            if (!r->snapshotValid) push112[7] = 0.f; // resolution.w = snapshotAlpha
            // Preallocated fused/pyramid images are max-sized; content lives
            // in the top-left sub-rect at the current scale. quadPeak.zw
            // carries the sub-rect factors for uTex/recon/G1/G2 sampling.
            if (srcImg == &r->fusedTarget && r->fusedTarget.w > 0) {
                push112[26] = (float)fusedW / (float)r->fusedTarget.w;
                push112[27] = (float)fusedH / (float)r->fusedTarget.h;
            } else {
                push112[26] = 1.f;
                push112[27] = 1.f;
            }
            dispatch(r->blitPipe, r->blitLayout, set, push112, sizeof(push112), r->swapW, r->swapH);
            imgBarrier(swapImg);
        }
        // Snapshot capture (after sharp, before panels — mirrors GL order).
        if (r->snapshotWanted) {
            r->snapshotWanted = false;
            if (r->ensureImage(r->snapshotImg, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)sharpW, (uint32_t)sharpH,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) {
                toGeneral(r->snapshotImg);
                r->barrier(cmd, swapImg, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.srcOffset = {sharpLeft, viewH - (sharpBottomGL + sharpH), 0};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.extent = {(uint32_t)sharpW, (uint32_t)sharpH, 1};
                vkCmdCopyImage(cmd, swapImg, VK_IMAGE_LAYOUT_GENERAL, r->snapshotImg.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
                r->barrier(cmd, swapImg, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                r->snapshotValid = true;
            }
        }
        // Analysis copy (scopes): full presented frame before panels.
        if (r->analysisWanted && r->analysisWanted) {
            // allocated lazily below via ensureAnalysis
        }
        if (r->analysisWanted) {
            r->analysisWanted = false;
            // Downscaled scope source (480 wide): blit the presented frame
            // down in GPU instead of copying the full swapchain to host.
            const uint32_t anaW = 480;
            const uint32_t anaH = (uint32_t)std::max(1, (480 * (int)viewH + (int)viewW / 2) / std::max(1, (int)viewW));
            size_t needBytes = (size_t)anaW * anaH * 4;
            auto& ast = r->analysisStage;
            if (ast.buf == VK_NULL_HANDLE || ast.mapSize < needBytes) {
                if (ast.buf) { vkUnmapMemory(r->device, ast.mem); vkDestroyBuffer(r->device, ast.buf, nullptr); vkFreeMemory(r->device, ast.mem, nullptr); ast = {}; }
                VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bi.size = needBytes;
                bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                if (vkCreateBuffer(r->device, &bi, nullptr, &ast.buf) == VK_SUCCESS) {
                    VkMemoryRequirements req{};
                    vkGetBufferMemoryRequirements(r->device, ast.buf, &req);
                    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    ai.allocationSize = req.size;
                    VkPhysicalDeviceMemoryProperties mp{};
                    vkGetPhysicalDeviceMemoryProperties(r->phys, &mp);
                    for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
                        if ((req.memoryTypeBits & (1u << t)) &&
                            (mp.memoryTypes[t].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ai.memoryTypeIndex = t; break; }
                    }
                    if (vkAllocateMemory(r->device, &ai, nullptr, &ast.mem) == VK_SUCCESS &&
                        vkBindBufferMemory(r->device, ast.buf, ast.mem, 0) == VK_SUCCESS &&
                        vkMapMemory(r->device, ast.mem, 0, needBytes, 0, (void**)&ast.map) == VK_SUCCESS) {
                        ast.mapSize = needBytes;
                    }
                }
            }
            bool anaOk = r->ensureImage(r->analysisImg, VK_FORMAT_R8G8B8A8_UNORM, anaW, anaH,
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            if (anaOk) r->analysisImg.general = true;
            if (ast.buf && anaOk) {
                r->barrier(cmd, swapImg, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                r->barrier(cmd, r->analysisImg.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[1] = {(int32_t)r->swapW, (int32_t)r->swapH, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[1] = {(int32_t)anaW, (int32_t)anaH, 1};
                vkCmdBlitImage(cmd, swapImg, VK_IMAGE_LAYOUT_GENERAL, r->analysisImg.image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
                r->barrier(cmd, r->analysisImg.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferRowLength = 0;
                region.bufferImageHeight = 0;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {anaW, anaH, 1};
                vkCmdCopyImageToBuffer(cmd, r->analysisImg.image, VK_IMAGE_LAYOUT_GENERAL, ast.buf, 1, &region);
                VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bb.buffer = ast.buf;
                bb.offset = 0; bb.size = needBytes;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &bb, 0, nullptr);
                r->barrier(cmd, swapImg, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                ast.pending = true;
                ast.slotFrame = slot;
            }
        }
        // Panels frosted composite.
        if ((flags & 16) && r->panelsCount > 0 && r->blurB.valid() && r->panelDispW > 0) {
            auto* pe = pentry(10, slot, 0, r->panelsSetLayout);
            VkDescriptorSet set = pe ? pe->set : r->allocSet(r->pools[slot], r->panelsSetLayout);
            if (pe) { wrE(pe, 0, r->blurB.view, r->linearSampler, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); wrE(pe, 1, swapView, VK_NULL_HANDLE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); wrU(pe, 2, r->panelsUbo[slot].buf, 512); }
            else { writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->blurB.view, r->linearSampler); writeImage(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, swapView, VK_NULL_HANDLE); writeBuffer(set, 2, r->panelsUbo[slot].buf, 512); }
            float porigin[4] = {(float)r->panelDispX, (float)r->panelDispY, 0.f, 0.f};
            dispatch(r->panelsPipe, r->panelsLayout, set, porigin, sizeof(porigin), (uint32_t)r->panelDispW, (uint32_t)r->panelDispH);
            imgBarrier(swapImg);
        }
    }

    // Linear analysis dispatch (RAW mode only; reuses last imported frame).
    if ((flags & 1) && r->mode == 1 && r->lastRawImp) {
        if (r->ensureImage(r->linearTarget, VK_FORMAT_R16G16B16A16_SFLOAT, 512, 384,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            toGeneral(r->linearTarget);
            auto& st = r->linearStage[slot];
            if (!dualDone) {
            VkDescriptorSet set = r->allocSet(r->pools[slot], r->fusedLinearSetLayout);
            writeImage(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->lastRawImp->view, r->nearestSampler);
            writeImage(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->shadingTex.valid() ? r->shadingTex.view : dummyOf(true), r->linearSampler);
            writeImage(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->hsvTex.valid() ? r->hsvTex.view : dummyOf(false), r->linearSampler);
            writeImage(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->postLutTex.valid() ? r->postLutTex.view : dummyOf(false), r->linearSampler);
            writeImage(set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, r->curveTex.valid() ? r->curveTex.view : dummyOf(false), r->linearSampler);
            writeImage(set, 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r->linearTarget.view, VK_NULL_HANDLE);
            writeBuffer(set, 6, r->fusedLinearUbo[slot].buf, 304);
            dispatch(r->fusedLinearPipe, r->fusedLinearLayout, set, nullptr, 0, 512, 384);
            imgBarrierRead(r->linearTarget.image);
            }
            VkBufferImageCopy region{};
            region.bufferRowLength = 0;
            region.bufferImageHeight = 0;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {512, 384, 1};
            r->barrier(cmd, r->linearTarget.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdCopyImageToBuffer(cmd, r->linearTarget.image, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &region);
            VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.buffer = st.buf;
            bb.offset = 0; bb.size = 512ull * 384 * 8;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &bb, 0, nullptr);
            st.pending = true;
            st.slotFrame = slot;
        }
    }

    if (r->queryPool) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, r->queryPool, (uint32_t)(slot * 2 + 1));
        r->queryPending[slot] = true;
    }
    r->transition(cmd, swapImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, 0,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    vkEndCommandBuffer(cmd);
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &r->imgAvail[slot];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &r->renderDone[slot];
    auto t0 = frameT0;
    vkResetFences(r->device, 1, &r->frameFence[slot]);
    vkQueueSubmit(r->queue, 1, &si, r->frameFence[slot]);
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &r->renderDone[slot];
    pi.swapchainCount = 1;
    pi.pSwapchains = &r->swapchain;
    pi.pImageIndices = &swapIdx;
    VkResult pr = vkQueuePresentKHR(r->queue, &pi);
    auto t1 = std::chrono::steady_clock::now();
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
        int32_t ww = ANativeWindow_getWidth(r->window), hh = ANativeWindow_getHeight(r->window);
        r->destroySwapchain();
        r->createSwapchain((uint32_t)ww, (uint32_t)hh);
    }
    r->frameSlot = (slot + 1) % 2;
    long submitNs = (long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    if (gpuNsReaped > 0) submitNs = (long)std::min<uint64_t>(gpuNsReaped, 0xffffffffull);
    // Pack: high 32 bits = fused generation, low 32 = frame ns (GPU when available).
    return (jlong)(((uint64_t)r->fusedGeneration << 32) | (uint32_t)submitNs);
}

JNIEXPORT jshortArray JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeHarvestLinear(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)thiz;
    auto* r = fromHandle(handle);
    if (!r) return nullptr;
    for (int s = 0; s < 2; s++) {
        auto& st = r->linearStage[s];
        if (!st.pending) continue;
        if (vkGetFenceStatus(r->device, r->frameFence[s]) != VK_SUCCESS) continue;
        st.pending = false;
        jshortArray out = env->NewShortArray(512 * 384 * 4);
        if (out) env->SetShortArrayRegion(out, 0, 512 * 384 * 4, (const jshort*)st.map);
        return out;
    }
    return nullptr;
}

JNIEXPORT jbyteArray JNICALL
Java_com_particlesdevs_photoncamera_ui_camera_views_viewfinder_VulkanVfRenderer_nativeHarvestAnalysis(
        JNIEnv* env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    auto* r = fromHandle(handle);
    if (!r || !r->analysisStage.pending || !r->analysisStage.map) return nullptr;
    int slot = r->analysisStage.slotFrame;
    if (slot < 0 || vkGetFenceStatus(r->device, r->frameFence[slot]) != VK_SUCCESS) return nullptr;
    r->analysisStage.pending = false;
    size_t bytes = r->analysisStage.mapSize;
    jbyteArray out = env->NewByteArray((jsize)bytes);
    if (out) env->SetByteArrayRegion(out, 0, (jsize)bytes, (const jbyte*)r->analysisStage.map);
    return out;
}

} // extern "C"
