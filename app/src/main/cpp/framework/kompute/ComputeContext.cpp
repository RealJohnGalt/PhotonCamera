//
// Created by eszdman on 19.11.2026.
//

#include "ComputeContext.hpp"
#include "PipelineCache.hpp"
#include <kompute/Kompute.hpp>
#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace photon::gpu {
namespace {

// Bounded cross-shot pool of scratch planes, keyed by allocation kind and
// shape. Planes handed out are wrapped in an aliasing shared_ptr whose
// deleter returns the underlying allocation to the pool (under caps)
// instead of destroying it; the deleter captures the original shared_ptr,
// so there is no ownership cycle. The pool is registered per Manager in
// the ComputeContext constructor and released in its destructor body,
// while the device is still alive.
struct PlanePool {
    struct Entry {
        std::shared_ptr<kp::Memory> memory;
        size_t bytes;
    };
    std::mutex mutex;
    std::map<std::array<uint64_t, 3>, std::vector<Entry>> freePlanes;
    size_t retainedBytes = 0;
    size_t retainedHostBytes = 0;
};

// 64 MB lets the two 25 MB staging buffers of a 12.6 MP shot (merge slot
// words and post upload halfs, different pool keys) both survive between
// shots instead of evicting each other every shot. System RAM only.
constexpr size_t maxRetainedHostBytes = 64ull * 1024 * 1024;

// Device-plane retention cap, tiered by total RAM (set from Java via
// ActivityManager totalMem; see setPlanePoolCapForRam below). Default is
// the small-RAM tier until the setter runs.
constexpr size_t kRetainedBytesLargeRam = 768ull * 1024 * 1024;
constexpr size_t kRetainedBytesSmallRam = 64ull * 1024 * 1024;
constexpr int64_t kLargeRamThresholdBytes = 7ll * 1024 * 1024 * 1024;
std::atomic<size_t> gMaxRetainedBytes{kRetainedBytesSmallRam};
size_t maxRetainedBytes() { return gMaxRetainedBytes.load(std::memory_order_relaxed); }
constexpr size_t maxPerKey = 4;

std::mutex& registryMutex() {
    static std::mutex mutex;
    return mutex;
}
std::map<kp::Manager*, std::shared_ptr<PlanePool>>& registry() {
    static std::map<kp::Manager*, std::shared_ptr<PlanePool>> pools;
    return pools;
}
std::shared_ptr<PlanePool> poolFor(kp::Manager& gpu) {
    std::lock_guard lock(registryMutex());
    auto it = registry().find(&gpu);
    return it == registry().end() ? nullptr : it->second;
}

std::shared_ptr<kp::Memory> wrapPooled(std::shared_ptr<PlanePool> pool,
                                       std::array<uint64_t, 3> key, size_t bytes,
                                       std::shared_ptr<kp::Memory> memory) {
    if (!pool) return memory;
    const bool host = key[0] >= 4 && key[0] <= 6;
    return std::shared_ptr<kp::Memory>(memory.get(),
        [pool, key, bytes, memory, host](kp::Memory*) mutable {
            std::lock_guard lock(pool->mutex);
            auto& planes = pool->freePlanes[key];
            size_t& retained = host ? pool->retainedHostBytes : pool->retainedBytes;
            const size_t limit = host ? maxRetainedHostBytes : maxRetainedBytes();
            if (retained + bytes <= limit && planes.size() < maxPerKey) {
                planes.push_back({memory, bytes});
                retained += bytes;
            }
        });
}

std::shared_ptr<kp::Memory> checkout(const std::shared_ptr<PlanePool>& pool,
                                     const std::array<uint64_t, 3>& key) {
    if (!pool) return nullptr;
    std::lock_guard lock(pool->mutex);
    auto it = pool->freePlanes.find(key);
    if (it == pool->freePlanes.end() || it->second.empty()) return nullptr;
    auto entry = it->second.back();
    it->second.pop_back();
    if (key[0] >= 4 && key[0] <= 6) pool->retainedHostBytes -= entry.bytes;
    else pool->retainedBytes -= entry.bytes;
    return entry.memory;
}

} // namespace

ComputeContext::ComputeContext(const std::filesystem::path &directory, QueuePriority priority)
    : manager_(std::make_unique<kp::Manager>(0, std::vector<uint32_t>{},
                                             std::vector<std::string>{"VK_QCOM_queue_perf_hint"},
                                             priority == QueuePriority::background)) {
    initializePipelineCache(*manager_, directory);
    std::lock_guard lock(registryMutex());
    registry()[manager_.get()] = std::make_shared<PlanePool>();
    if (manager_->supportsQueuePerfHint()) {
        if (auto queue = manager_->computeQueue()) {
            perfQueue_ = reinterpret_cast<void*>(static_cast<VkQueue>(queue));
            perfHintFn_ = reinterpret_cast<void*>(
                manager_->timestampDevice().getProcAddr("vkQueueSetPerfHintQCOM"));
        }
    }
}

ComputeContext::~ComputeContext() {
    // Release pooled planes while the device is still alive (member
    // destruction runs after this body).
    std::lock_guard lock(registryMutex());
    registry().erase(manager_.get());
}
kp::Manager& ComputeContext::device() const { return *manager_; }

namespace {
// VK_QCOM_queue_perf_hint mirror (bundled headers predate extension 303).
struct PerfHintInfoMirror {
    VkStructureType sType;
    const void* pNext;
    uint32_t type;
    uint32_t scale;
};
using QueueSetPerfHintFn = VkResult (VKAPI_PTR *)(VkQueue, const PerfHintInfoMirror*);
} // namespace

void ComputeContext::setPerfHintMax(bool maxClocks) {
    if (!perfHintFn_ || !perfQueue_) return;
    const PerfHintInfoMirror info{static_cast<VkStructureType>(1000302000), nullptr,
                                  maxClocks ? 2u : 0u, 0};
    reinterpret_cast<QueueSetPerfHintFn>(perfHintFn_)(static_cast<VkQueue>(perfQueue_), &info);
}

std::shared_ptr<ComputeContext> ComputeContext::shared(const std::filesystem::path& directory,
                                                       QueuePriority priority) {
    static std::mutex mutex;
    static std::map<std::pair<std::string, int>, std::shared_ptr<ComputeContext>> contexts;
    const auto key = std::make_pair(directory.string(), int(priority));
    std::lock_guard lock(mutex);
    auto it = contexts.find(key);
    if (it != contexts.end()) {
        // Prune refcounts that expired since the last shot so the weak
        // managed lists stay bounded across the process lifetime.
        it->second->device().clear();
        return it->second;
    }
    auto context = std::make_shared<ComputeContext>(directory, priority);
    contexts.emplace(key, context);
    return context;
}

void setPlanePoolCapForRam(int64_t totalRamBytes) {
    gMaxRetainedBytes.store(
            totalRamBytes >= kLargeRamThresholdBytes ? kRetainedBytesLargeRam : kRetainedBytesSmallRam,
            std::memory_order_relaxed);
}

std::shared_ptr<kp::Memory> pooledHalfImage(kp::Manager& gpu, int width, int height, int channels) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{1, uint64_t(width), uint64_t(height) * uint64_t(channels)};
    const size_t bytes = size_t(width) * size_t(height) * size_t(channels) * 2;
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.postImage(width, height, channels, kp::Memory::DataTypes::eUnsignedShort));
}

std::shared_ptr<kp::Memory> pooledFloatImage(kp::Manager& gpu, int width, int height, int channels) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{8, uint64_t(width), uint64_t(height) * uint64_t(channels)};
    const size_t bytes = size_t(width) * size_t(height) * size_t(channels) * sizeof(float);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.postImage(width, height, channels, kp::Memory::DataTypes::eFloat));
}

std::shared_ptr<kp::Memory> pooledWordsImage(kp::Manager& gpu, int width, int height) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{9, uint64_t(width), uint64_t(height)};
    const size_t bytes = size_t(width) * size_t(height) * sizeof(uint32_t);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.postImage(width, height, 1, kp::Memory::DataTypes::eUnsignedInt));
}

std::shared_ptr<kp::Memory> pooledTensorWords(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{2, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(uint32_t);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<uint32_t>(elements, kp::Memory::MemoryTypes::eStorage));
}

std::shared_ptr<kp::Memory> pooledHostWords(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{4, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(uint32_t);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<uint32_t>(elements, kp::Memory::MemoryTypes::eHost));
}

std::shared_ptr<kp::Memory> pooledHostHalfs(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{5, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(uint16_t);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<uint16_t>(elements, kp::Memory::MemoryTypes::eHost));
}

std::shared_ptr<kp::Memory> pooledHostFloats(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{6, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(float);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<float>(elements, kp::Memory::MemoryTypes::eHost));
}

std::shared_ptr<kp::Memory> pooledDeviceWords(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{7, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(uint32_t);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<uint32_t>(elements, kp::Memory::MemoryTypes::eDevice));
}

std::shared_ptr<kp::Memory> pooledTensorFloats(kp::Manager& gpu, size_t elements) {
    auto pool = poolFor(gpu);
    const std::array<uint64_t, 3> key{3, uint64_t(elements), 0};
    const size_t bytes = elements * sizeof(float);
    if (auto memory = checkout(pool, key)) return wrapPooled(pool, key, bytes, memory);
    return wrapPooled(pool, key, bytes,
                      gpu.tensorT<float>(elements, kp::Memory::MemoryTypes::eStorage));
}

} // namespace photon::gpu
