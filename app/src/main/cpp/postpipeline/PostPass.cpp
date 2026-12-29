//
// Created by eszdman on 21.11.2026.
//

#include "PostPass.hpp"
#include <atomic>
#include <cmrc/cmrc.hpp>
#include <cstdio>
#include <cstring>
CMRC_DECLARE(post);

namespace photon::post {
namespace {
std::atomic<uint64_t> diagPassDispatches{0}, diagPassHits{0}, diagPassMisses{0};
std::atomic<int64_t> diagPassRecordNs{0};
} // namespace

void notePassDispatch() { diagPassDispatches++; }
void notePassHit() { diagPassHits++; }
void notePassMiss() { diagPassMisses++; }
void notePassRecorded(std::chrono::steady_clock::time_point t0) {
    diagPassRecordNs += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0).count();
}

PassDiagnostics passDiagnostics() {
    PassDiagnostics d;
    d.dispatches = diagPassDispatches.load();
    d.hits = diagPassHits.load();
    d.misses = diagPassMisses.load();
    d.recordMs = double(diagPassRecordNs.load()) / 1e6;
    return d;
}

std::string passDiagnosticsDelta(const PassDiagnostics& before) {
    const auto now = passDiagnostics();
    char buf[160];
    std::snprintf(buf, sizeof(buf), " dispatches=%llu hits=%llu misses=%llu recordMs=%.1f",
                  (unsigned long long)(now.dispatches - before.dispatches),
                  (unsigned long long)(now.hits - before.hits),
                  (unsigned long long)(now.misses - before.misses), now.recordMs - before.recordMs);
    return buf;
}

void requirePostImages(const kp::Manager& gpu) {
    if (!gpu.supportsHalfImages())
        throw std::runtime_error("Vulkan device lacks the sampled and storage image support required for post-processing");
}

bool fitsPostImage(const vk::PhysicalDeviceLimits& limits, Size size) {
    return size.x > 0 && size.y > 0 &&
           unsigned(size.x) <= limits.maxImageDimension2D && unsigned(size.y) <= limits.maxImageDimension2D;
}

std::vector<uint32_t> shaderWords(const char* shader) {
    const auto file = cmrc::post::get_filesystem().open(std::string(shader) + ".spv");
    std::vector<uint32_t> words(file.size() / sizeof(uint32_t));
    std::memcpy(words.data(), file.begin(), file.size());
    return words;
}

namespace {
constexpr size_t maxCacheRetainedBytes = 128ull * 1024 * 1024;
std::mutex& cacheRegistryMutex() {
    static std::mutex mutex;
    return mutex;
}
std::map<kp::Manager*, std::pair<vk::Device, std::shared_ptr<PassCacheState>>>& cacheRegistry() {
    static std::map<kp::Manager*, std::pair<vk::Device, std::shared_ptr<PassCacheState>>> registry;
    return registry;
}
} // namespace

std::shared_ptr<PassCacheState> passCacheFor(kp::Manager& gpu) {
    const vk::Device device = gpu.timestampDevice();
    std::lock_guard lock(cacheRegistryMutex());
    auto& registry = cacheRegistry();
    auto it = registry.find(&gpu);
    if (it != registry.end() && it->second.first == device) return it->second.second;
    auto state = std::make_shared<PassCacheState>();
    registry[&gpu] = {device, state};
    return state;
}

void clearPassCache(kp::Manager& gpu) {
    auto cache = passCacheFor(gpu);
    std::lock_guard lock(cache->mutex);
    cache->entries.clear();
    cache->retainedBytesByBuffer.clear();
    cache->retainedBytes = 0;
}

PassCacheKey passCacheKey(const char* shader, const std::array<uint32_t, 3>& groups,
                          const Resources& buffers, bool tileVariant) {
    PassCacheKey key;
    key.shader = shader;
    key.groups = groups;
    key.tileVariant = tileVariant;
    key.buffers.reserve(buffers.size());
    for (const auto& buffer : buffers) key.buffers.push_back(buffer.get());
    return key;
}

std::shared_ptr<CachedPass> passCacheFind(const std::shared_ptr<PassCacheState>& cache,
                                          const PassCacheKey& key) {
    std::lock_guard lock(cache->mutex);
    auto it = cache->entries.find(key);
    return it == cache->entries.end() ? nullptr : it->second;
}

std::shared_ptr<CachedPass> passCacheInsert(const std::shared_ptr<PassCacheState>& cache,
                                            PassCacheKey key, std::shared_ptr<CachedPass> pass) {
    std::lock_guard lock(cache->mutex);
    auto it = cache->entries.find(key);
    if (it != cache->entries.end()) return it->second;
    size_t freshBytes = 0;
    for (const auto& buffer : pass->buffers) {
        if (!cache->retainedBytesByBuffer.count(buffer.get()))
            freshBytes += size_t(buffer->memorySize());
    }
    // Never evict mid-shot: dropping CachedPass references while async
    // chunks are still executing can return their buffers to the plane pool
    // for reuse under in-flight work. Once the cap is reached, new passes
    // simply stay uncached (the caller still uses the returned pass); the
    // early, common entries keep hitting. This also subsumes the oversize
    // case: a pass whose own buffers exceed the budget is never inserted.
    if (cache->retainedBytes + freshBytes > maxCacheRetainedBytes) return pass;
    for (const auto& buffer : pass->buffers) {
        if (cache->retainedBytesByBuffer.emplace(buffer.get(), size_t(buffer->memorySize())).second)
            cache->retainedBytes += size_t(buffer->memorySize());
    }
    cache->entries.emplace(std::move(key), pass);
    return pass;
}

void TilePasses::prepare(const char* shader, const kp::Workgroup& groups, Resources resources, const ImageBindings& images) {
    notePassDispatch();
    const std::array<uint32_t, 3> groupArray{groups[0], groups[1], groups[2]};
    auto key = passCacheKey(shader, groupArray, resources, true);
    if (auto cached = passCacheFind(cache_, key)) {
        passes_.push_back(cached);
        return;
    }
    auto algorithm = postAlgorithm(gpu_, resources, shaderWords(shader), groups, std::vector{Tile{}}, images);
    passes_.push_back(passCacheInsert(cache_, std::move(key),
                                       std::make_shared<CachedPass>(CachedPass{resources, algorithm})));
}

void computeBarrier(kp::Sequence& sequence, const Resources& resources) {
    constexpr auto compute = vk::PipelineStageFlagBits::eComputeShader;
    constexpr auto readWrite =
        static_cast<vk::AccessFlagBits>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    sequence.record<kp::OpMemoryBarrier>(resources, readWrite, readWrite, compute, compute);
}

void TilePasses::record(kp::Sequence& sequence, const Tile& tile) const {
    for (const auto& pass : passes_) {
        // Also orders the previous tile's readers before scratch is overwritten.
        computeBarrier(sequence, pass->buffers);
        sequence.record<kp::OpAlgoDispatch>(pass->algorithm, std::vector<Tile>{tile});
    }
}
} // namespace photon::post
