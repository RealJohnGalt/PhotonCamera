//
// Created by eszdman on 19.11.2026.
//

#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>

namespace kp { class Manager; class Memory; }

namespace photon::gpu {
class ComputeContext {
  public:
    enum class QueuePriority { normal, background };
    explicit ComputeContext(const std::filesystem::path& pipelineCacheDirectory = {},
                            QueuePriority priority = QueuePriority::normal);
    ~ComputeContext();
    kp::Manager& device() const;

    // VK_QCOM_queue_perf_hint on the compute queue when the driver offers
    // it: true pins the queue's clock floor at maximum, false restores the
    // governor. No-op on unsupported devices. Capture-scoped; callers set
    // it before merge/post and clear it when the capture finishes.
    void setPerfHintMax(bool maxClocks);

    // Process-lifetime shared context for a (cache directory, priority) pair.
    // Kompute tracks tensors/algorithms/sequences by weak_ptr, so planes
    // still free by refcount at shot end; only the device, queue pools and
    // pipeline cache persist, avoiding per-shot create/teardown cost.
    static std::shared_ptr<ComputeContext> shared(const std::filesystem::path& pipelineCacheDirectory = {},
                                                  QueuePriority priority = QueuePriority::normal);
  private:
    std::unique_ptr<kp::Manager> manager_;
    // Type-erased queue handle + vkQueueSetPerfHintQCOM entry point.
    void* perfQueue_ = nullptr;
    void* perfHintFn_ = nullptr;
};

// Sets the device-plane pool retention cap from total device RAM:
// >= 7 GiB -> 768 MB, below -> 64 MB. Native default (before any call)
// is 64 MB. Called once from Java with ActivityManager totalMem.
void setPlanePoolCapForRam(int64_t totalRamBytes);

// Scratch-plane factories backed by a bounded per-context pool (see
// ComputeContext.cpp). Planes are returned to the pool on release instead
// of being destroyed, avoiding create/destroy churn for large images.
// Falls back to plain allocation for managers without a registered pool.
std::shared_ptr<kp::Memory> pooledHalfImage(kp::Manager& gpu, int width, int height, int channels);
std::shared_ptr<kp::Memory> pooledWordsImage(kp::Manager& gpu, int width, int height);
std::shared_ptr<kp::Memory> pooledFloatImage(kp::Manager& gpu, int width, int height, int channels);
std::shared_ptr<kp::Memory> pooledTensorWords(kp::Manager& gpu, size_t elements);
std::shared_ptr<kp::Memory> pooledTensorFloats(kp::Manager& gpu, size_t elements);
// Device+host words (CPU-readable mapped storage, e.g. merge accumulators).
std::shared_ptr<kp::Memory> pooledDeviceWords(kp::Manager& gpu, size_t elements);
// Host-visible staging variants (separately capped retention).
std::shared_ptr<kp::Memory> pooledHostWords(kp::Manager& gpu, size_t elements);
std::shared_ptr<kp::Memory> pooledHostHalfs(kp::Manager& gpu, size_t elements);
std::shared_ptr<kp::Memory> pooledHostFloats(kp::Manager& gpu, size_t elements);
} // namespace photon::gpu
