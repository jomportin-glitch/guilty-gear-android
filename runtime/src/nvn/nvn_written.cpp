// Compute results within a submit (docs/nvn/GLITCH-PLAN.md G5). A storage buffer a compute shader writes is a copy in
// the upload buffer, written back to guest memory once the submit completed. Each binding used to get a copy of its
// own: later draws and dispatches of the submit read the guest bytes from before the dispatch, two dispatches writing
// one buffer overwrote each other at write-back, and indirect dispatch arguments were read before the GPU wrote them.
// Here the submit keeps one copy per written guest range (the ranges are disjoint, keyed by host address). Writers and
// readers of a range bind that copy; ranges that meet are merged into a new copy on the GPU (vkCmdCopyBuffer, so in
// command order); each range is written back once. NX_COMPUTE_SEPARATE=1: the previous behaviour.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "nvn_draw_state.h"
#include "platform.h"

namespace nx::nvn {
// Write-backs per log window (written_log): count, bytes compared, 8-byte words changed, host ns.
std::atomic<uint64_t> g_wb_count{0}, g_wb_bytes{0}, g_wb_changed{0}, g_wb_ns{0};
uint64_t frame_recording_serial();  // nvn_frames.cpp
std::recursive_mutex& gpu_lock();   // nvn_vk.cpp
}  // namespace nx::nvn

namespace nx::nvn::replay {

using namespace nx::vk;

namespace {

constexpr uint64_t kAlign = 256;          // the largest buffer offset alignment Vulkan allows (all descriptor kinds)
constexpr uint64_t kTail = 0x10000 + 16;  // zeros after a range: storage bindings are padded to 64 KB (nvn_draw.cpp)

struct Region {
    uint64_t size = 0;  // guest bytes from the key
    uint64_t cap = 0;   // bytes of the copy from up.offset (size, then zeros)
    Upload up;          // the copy of the key's first byte
    VkDeviceMemory mem = VK_NULL_HANDLE;           // non-null when persistent (NX_GPU_COMPUTE_BUFFERS=1)
    uint64_t serial = 0;                           // last submit serial that used this persistent buffer
    uint64_t last_submit = 0;                      // submit counter for stale eviction
    uint64_t last_write_submit = 0;                // last submit where a compute dispatch wrote this region
    uint64_t cpu_synced_submit = 0;                // last submit where CPU guest writes were diffed onto GPU buffer
    uint32_t clean_submits = 0;                    // consecutive submits with zero CPU writes (enables fast spot probe)
    std::shared_ptr<std::vector<uint8_t>> before;  // cached CPU mirror of guest bytes (also pre-write snapshot)
};
using Regions = std::map<const uint8_t*, Region>;
using It = Regions::iterator;
Regions g_regions;
struct RegSpan {
    const uint8_t* lo = nullptr;
    const uint8_t* hi = nullptr;
    It it;
};
constexpr uint32_t kRegFastMax = 32;
RegSpan g_reg_fast[kRegFastMax];
uint32_t g_reg_fast_n = 0;  // UINT32_MAX when g_regions.size() > kRegFastMax
const uint8_t* g_reg_min = nullptr;
const uint8_t* g_reg_max = nullptr;
std::vector<VkBuffer> g_written_bufs;

void sync_reg_fast() {
    g_written_bufs.clear();
    if (g_regions.empty()) {
        g_reg_fast_n = 0;
        g_reg_min = g_reg_max = nullptr;
        return;
    }
    const uint8_t* mn = g_regions.begin()->first;
    const uint8_t* mx = mn;
    if (g_regions.size() <= kRegFastMax) {
        uint32_t k = 0;
        for (It it = g_regions.begin(); it != g_regions.end(); ++it) {
            const uint8_t* hi = it->first + it->second.size;
            if (hi > mx) mx = hi;
            g_reg_fast[k++] = {it->first, hi, it};
            if (it->second.mem && it->second.up.buffer) g_written_bufs.push_back(it->second.up.buffer);
        }
        g_reg_fast_n = k;
    } else {
        for (It it = g_regions.begin(); it != g_regions.end(); ++it) {
            const uint8_t* hi = it->first + it->second.size;
            if (hi > mx) mx = hi;
            if (it->second.mem && it->second.up.buffer) g_written_bufs.push_back(it->second.up.buffer);
        }
        g_reg_fast_n = UINT32_MAX;
    }
    g_reg_min = mn;
    g_reg_max = mx;
}
bool g_read = false;  // a copy was bound for reading since the last write_after_read
uint64_t g_binds = 0;  // written_bind calls, ever (nvn_frames.cpp: did a dispatch write storage after the split)
uint64_t g_shared = 0, g_merged = 0, g_composed = 0, g_indirect = 0;  // for written_log
uint64_t g_brk_sync = 0, g_brk_cpu = 0, g_brk_clear = 0, g_brk_comp = 0;
uint64_t g_written_submits = 0;

// Per-submit cache of composed reads (overlapping entries evicted when compute/CPU/clear writes a region) plus
// high-water size tracking per base pointer so multi-section meshes compose once per submit instead of per section.
struct ComposedEntry {
    const uint8_t* p = nullptr;
    uint64_t size = 0, padded = 0;
    Upload up;
};
std::vector<ComposedEntry> g_composed_cache;
std::unordered_map<const uint8_t*, uint64_t> g_comp_multi;

void evict_composed_overlapping(const uint8_t* p, uint64_t size) {
    if (g_composed_cache.empty() || !p || !size) return;
    const uint8_t* pend = p + size;
    size_t kept = 0;
    for (const ComposedEntry& ce : g_composed_cache) {
        if (ce.p < pend && ce.p + ce.size > p) continue;
        g_composed_cache[kept++] = ce;
    }
    g_composed_cache.resize(kept);
}

struct RetiredWritten {
    uint64_t serial = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
};
std::vector<RetiredWritten> g_retired_written;

// Fast lock-guarded host-range mirror so MemoryPoolFlushMappedRange can check overlap without taking gpu_lock().
std::atomic<uint32_t> g_gpu_region_count{0};
std::mutex g_range_index_lock;
std::vector<std::pair<const uint8_t*, const uint8_t*>> g_range_index;

void sync_range_index() {
    std::lock_guard lk(g_range_index_lock);
    g_range_index.clear();
    g_range_index.reserve(g_regions.size());
    for (const auto& [p, r] : g_regions)
        if (r.mem) g_range_index.emplace_back(p, p + r.size);
    g_gpu_region_count.store(uint32_t(g_range_index.size()), std::memory_order_release);
}

void retire_region_mem(const Region& r) {
    if (!r.mem) return;
    sets_invalidate_persistent();
    g_retired_written.push_back({r.serial, r.up.buffer, r.mem});
}

void destroy_region_mem_now(const Region& r) {
    if (!r.mem) return;
    sets_invalidate_persistent();
    VkDevice d = vk_device();
    if (r.up.buffer) {
        forget_buffer_views(r.up.buffer, true);
        p_vkDestroyBuffer(d, r.up.buffer, nullptr);
    }
    p_vkFreeMemory(d, r.mem, nullptr);
}

void drain_retired_written(uint64_t done) {
    if (g_retired_written.empty()) return;
    VkDevice d = vk_device();
    size_t kept = 0;
    for (const RetiredWritten& r : g_retired_written) {
        if (r.serial <= done) {
            if (r.buf) {
                forget_buffer_views(r.buf, true);
                p_vkDestroyBuffer(d, r.buf, nullptr);
            }
            if (r.mem) p_vkFreeMemory(d, r.mem, nullptr);
        } else {
            g_retired_written[kept++] = r;
        }
    }
    g_retired_written.resize(kept);
}

Upload alloc_anchored(uint64_t bytes, uint64_t anchor);

Upload alloc_persistent_region(uint64_t bytes, uint64_t anchor, VkDeviceMemory& out_mem) {
    out_mem = VK_NULL_HANDLE;
    VkDevice d = vk_device();
    VkBuffer buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes + kAlign;
    bi.usage = kUploadUsage;
    if (p_vkCreateBuffer(d, &bi, nullptr, &buf) != VK_SUCCESS) return alloc_anchored(bytes, anchor);
    VkMemoryRequirements req{};
    p_vkGetBufferMemoryRequirements(d, buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = upload_memory_type(req.memoryTypeBits);
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* raw = nullptr;
    if (p_vkAllocateMemory(d, &ai, nullptr, &mem) != VK_SUCCESS || p_vkBindBufferMemory(d, buf, mem, 0) != VK_SUCCESS ||
        p_vkMapMemory(d, mem, 0, VK_WHOLE_SIZE, 0, &raw) != VK_SUCCESS) {
        p_vkDestroyBuffer(d, buf, nullptr);
        if (mem) p_vkFreeMemory(d, mem, nullptr);
        return alloc_anchored(bytes, anchor);
    }
    out_mem = mem;
    uint64_t shift = (kAlign - anchor % kAlign) % kAlign;
    return {buf, shift, static_cast<uint8_t*>(raw) + shift};
}

// The regions overlapping [p, p + size), in address order.
std::vector<It> overlapping(const uint8_t* p, uint64_t size) {
    std::vector<It> v;
    It it = g_regions.upper_bound(p);
    if (it != g_regions.begin() && std::prev(it)->first + std::prev(it)->second.size > p) v.push_back(std::prev(it));
    for (; it != g_regions.end() && it->first < p + size; ++it) v.push_back(it);
    return v;
}

// `bytes` of upload memory whose byte `anchor` is kAlign aligned (so it can start a binding).
Upload alloc_anchored(uint64_t bytes, uint64_t anchor) {
    Upload u = upload_alloc(bytes + kAlign, kAlign);
    uint64_t shift = (kAlign - anchor % kAlign) % kAlign;
    u.offset += shift, u.ptr += shift;
    return u;
}

// The parts of `regions` inside [p, p + size) copied on the GPU into `to` (whose first byte is p's), then made
// visible to everything after. What the dispatches recorded so far wrote is there when the copy runs: dispatch()
// ends each one with a barrier to all later commands. Outside render passes.
void copy_regions(VkCommandBuffer cb, const std::vector<It>& regions, const uint8_t* p, uint64_t size, const Upload& to) {
    for (It it : regions) {
        const uint8_t* lo = std::max(it->first, p);
        const uint8_t* hi = std::min(it->first + it->second.size, p + size);
        if (lo >= hi) continue;
        VkBufferCopy c{it->second.up.offset + uint64_t(lo - it->first), to.offset + uint64_t(lo - p), uint64_t(hi - lo)};
        p_vkCmdCopyBuffer(cb, it->second.up.buffer, to.buffer, 1, &c);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr,
                           0, nullptr);
}

// A dispatch about to write a copy that earlier commands (of this or a previous submit for persistent regions) read
// (draws binding it as vertices, uniforms, storage): they finish first. Earlier writes are already ordered by dispatch()'s barrier.
void write_after_read(VkCommandBuffer cb) {
    if (!g_read) return;
    g_read = false;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
}

// The device's buffer descriptor offset alignment (kAlign at most, by the Vulkan spec).
uint64_t bind_align() {
    static const uint64_t a = [] {
        VkPhysicalDeviceProperties props{};
        p_vkGetPhysicalDeviceProperties(vk_physical(), &props);
        return std::max<uint64_t>({props.limits.minStorageBufferOffsetAlignment,
                                   props.limits.minUniformBufferOffsetAlignment,
                                   props.limits.minTexelBufferOffsetAlignment, 16});
    }();
    return a;
}

Upload at(const It& it, uint64_t off) { return {it->second.up.buffer, it->second.up.offset + off, it->second.up.ptr + off}; }

// [p, p + size) as a sub-range of one region, bindable at `align` (at most the device's descriptor alignment; the
// callers ask 256 for descriptors) with `padded` bytes behind it: else end(). A copy is anchored at its first writer,
// so two pointers aligned in guest memory are aligned in the copy.
It containing(const uint8_t* p, uint64_t size, uint64_t padded, uint64_t align, const std::vector<It>& regions) {
    if (regions.size() != 1) return g_regions.end();
    It it = regions[0];
    uint64_t off = uint64_t(p - it->first);
    if (p < it->first || off + size > it->second.size || off + padded > it->second.cap) return g_regions.end();
    if ((it->second.up.offset + off) % std::clamp<uint64_t>(align, 1, bind_align())) return g_regions.end();
    return it;
}

// Reuse pre-submit snapshot buffers across submits: on Android Scudo, allocating/freeing >256 KB vectors every frame
// hits mmap/munmap + zero-page faults (~3 MB/frame in UE4 compute write-backs).
std::mutex g_before_pool_lock;
std::vector<std::vector<uint8_t>*> g_before_pool;

std::shared_ptr<std::vector<uint8_t>> alloc_before_copy(const uint8_t* src, uint64_t n) {
    std::vector<uint8_t>* v = nullptr;
    {
        std::lock_guard lk(g_before_pool_lock);
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < g_before_pool.size(); i++) {
            size_t cap = g_before_pool[i]->capacity();
            if (cap >= n && (best == SIZE_MAX || cap < g_before_pool[best]->capacity())) best = i;
        }
        if (best == SIZE_MAX && !g_before_pool.empty()) best = g_before_pool.size() - 1;
        if (best != SIZE_MAX) {
            v = g_before_pool[best];
            g_before_pool[best] = g_before_pool.back();
            g_before_pool.pop_back();
        }
    }
    if (!v) v = new std::vector<uint8_t>();
    v->resize(n);
    if (n) std::memcpy(v->data(), src, n);
    return std::shared_ptr<std::vector<uint8_t>>(v, [](std::vector<uint8_t>* p) {
        std::lock_guard lk(g_before_pool_lock);
        if (g_before_pool.size() < 48 && p->capacity() <= (16ull << 20))
            g_before_pool.push_back(p);
        else
            delete p;
    });
}

void sync_cpu_writes_to_gpu(VkCommandBuffer cb, It it);

}  // namespace

bool written_separate() {
    static const bool on = std::getenv("NX_COMPUTE_SEPARATE") != nullptr;
    return on;
}

bool written_gpu_resident() {
    static const bool on = [] {
        if (written_separate()) return false;
        const char* e = std::getenv("NX_GPU_COMPUTE_BUFFERS");
        return e && e[0] == '1';
    }();
    return on;
}

namespace {

struct SyncSlice {
    uint32_t item_idx = 0;
    const uint8_t* guest = nullptr;
    const uint8_t* mirror = nullptr;
    uint64_t lo = 0, hi = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
};

inline bool block64_equal(const uint8_t* a, const uint8_t* b) {
    uint64_t x[8], y[8];
    std::memcpy(x, a, 64);
    std::memcpy(y, b, 64);
    return ((x[0] ^ y[0]) | (x[1] ^ y[1]) | (x[2] ^ y[2]) | (x[3] ^ y[3]) |
            (x[4] ^ y[4]) | (x[5] ^ y[5]) | (x[6] ^ y[6]) | (x[7] ^ y[7])) == 0;
}

void scan_sync_slice(SyncSlice& s) {
    const uint64_t len = s.hi - s.lo;
    if (!len || std::memcmp(s.guest + s.lo, s.mirror + s.lo, len) == 0) return;
    uint64_t k = s.lo;
    while (k < s.hi) {
        uint64_t step = std::min<uint64_t>(64, s.hi - k);
        bool eq = step == 64 ? block64_equal(s.guest + k, s.mirror + k)
                             : (std::memcmp(s.guest + k, s.mirror + k, step) == 0);
        if (eq) {
            k += step;
            continue;
        }
        uint64_t start = k;
        k += step;
        while (k < s.hi) {
            uint64_t s2 = std::min<uint64_t>(64, s.hi - k);
            bool eq2 = s2 == 64 ? block64_equal(s.guest + k, s.mirror + k)
                                : (std::memcmp(s.guest + k, s.mirror + k, s2) == 0);
            if (eq2) break;
            k += s2;
        }
        if (!s.spans.empty() && start - s.spans.back().second <= 256)
            s.spans.back().second = k;
        else
            s.spans.emplace_back(start, k);
    }
}

struct SyncPool {
    static constexpr int kWorkers = 3;  // 4 threads total (3 workers + replay thread)
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::mutex done_mu;
    std::condition_variable done_cv;
    uint64_t gen = 0;
    std::atomic<uint32_t> next{0};
    std::atomic<int> remaining{0};
    SyncSlice* slices = nullptr;
    uint32_t count = 0;

    SyncPool() {
        for (int i = 0; i < kWorkers; i++) {
            std::thread([this] {
                uint64_t my_gen = 0;
                for (;;) {
                    {
                        std::unique_lock lk(work_mu);
                        work_cv.wait(lk, [&] { return gen != my_gen; });
                        my_gen = gen;
                    }
                    for (;;) {
                        uint32_t idx = next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= count) break;
                        scan_sync_slice(slices[idx]);
                    }
                    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard dlk(done_mu);
                        done_cv.notify_one();
                    }
                }
            }).detach();
        }
    }

    void run(std::vector<SyncSlice>& s) {
        if (s.empty()) return;
        {
            std::lock_guard lk(work_mu);
            slices = s.data();
            count = uint32_t(s.size());
            next.store(0, std::memory_order_relaxed);
            remaining.store(kWorkers, std::memory_order_release);
            gen++;
        }
        work_cv.notify_all();
        for (;;) {
            uint32_t idx = next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= count) break;
            scan_sync_slice(slices[idx]);
        }
        if (remaining.load(std::memory_order_acquire) != 0) {
            std::unique_lock dlk(done_mu);
            done_cv.wait(dlk, [&] { return remaining.load(std::memory_order_acquire) == 0; });
        }
    }
};

SyncPool& sync_pool() {
    static SyncPool* p = new SyncPool();
    return *p;
}

void sync_cpu_writes_to_gpu(VkCommandBuffer cb, It it) {
    Region& r = it->second;
    if (!r.mem || !r.before || r.cpu_synced_submit == g_written_submits) return;
    r.cpu_synced_submit = g_written_submits;
    const uint8_t* guest = it->first;
    uint8_t* mirror = r.before->data();
    const uint64_t n = r.size;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    if (n >= (128ull << 10)) {
        const uint64_t chunk = std::max<uint64_t>(65536, ((n / 8 + 63) & ~63ull));
        std::vector<SyncSlice> slices;
        for (uint64_t lo = 0; lo < n; lo += chunk)
            slices.push_back({0, guest, mirror, lo, std::min<uint64_t>(lo + chunk, n), {}});
        if (slices.size() > 1)
            sync_pool().run(slices);
        else
            scan_sync_slice(slices[0]);
        for (SyncSlice& s : slices) {
            for (auto [lo, hi] : s.spans) {
                if (!spans.empty() && lo - spans.back().second <= 256)
                    spans.back().second = hi;
                else
                    spans.emplace_back(lo, hi);
            }
        }
    } else {
        SyncSlice s{0, guest, mirror, 0, n, {}};
        scan_sync_slice(s);
        spans = std::move(s.spans);
    }
    if (spans.empty()) {
        if (r.clean_submits < UINT32_MAX) r.clean_submits++;
        return;  // pure GPU buffer: zero CPU writes since last submit
    }
    r.clean_submits = 0;
    frame_mark_gpu_work();
    if (pass_open()) g_brk_sync++;
    draw_end_rendering(cb, 2);
    VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre, 0,
                           nullptr, 0, nullptr);
    for (auto [lo, hi] : spans) {
        while (lo < hi && guest[lo] == mirror[lo]) lo++;
        while (hi > lo && guest[hi - 1] == mirror[hi - 1]) hi--;
        if (hi <= lo) continue;
        uint64_t len = hi - lo;
        Upload src = upload_alloc(len, 16);
        std::memcpy(src.ptr, guest + lo, len);
        std::memcpy(mirror + lo, guest + lo, len);
        VkBufferCopy c{src.offset, r.up.offset + lo, len};
        p_vkCmdCopyBuffer(cb, src.buffer, r.up.buffer, 1, &c);
    }
    VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &post, 0,
                           nullptr, 0, nullptr);
}

}  // namespace

void written_sync_all(VkCommandBuffer cb) {
    if (!written_gpu_resident() || g_regions.empty()) return;
    // Run eager batch-sync at most once per replay frame (Character Select submits 2 draw lists per frame).
    static uint64_t g_last_sync_frame = 0;
    const uint64_t rf = replay_frame_index();
    if (g_last_sync_frame == rf) return;
    g_last_sync_frame = rf;
    std::vector<It> items;
    items.reserve(g_regions.size());
    uint64_t total_bytes = 0;
    for (It it = g_regions.begin(); it != g_regions.end(); ++it) {
        Region& r = it->second;
        if (!r.mem || !r.before || r.cpu_synced_submit == g_written_submits) continue;
        // Skip eagerly memcmp'ing idle regions (e.g. previously hovered characters on Character Select);
        // if a draw or dispatch touches them again, sync_cpu_writes_to_gpu() still runs full memcmp lazily.
        if (r.last_submit + 8 < g_written_submits) continue;
        r.cpu_synced_submit = g_written_submits;
        items.push_back(it);
        total_bytes += r.size;
    }
    if (items.empty()) return;
    const uint64_t chunk = std::max<uint64_t>(65536, ((total_bytes / 12 + 63) & ~63ull));
    std::vector<SyncSlice> slices;
    slices.reserve(items.size() + 16);
    for (uint32_t i = 0; i < items.size(); i++) {
        It it = items[i];
        const uint8_t* guest = it->first;
        const uint8_t* mirror = it->second.before->data();
        const uint64_t n = it->second.size;
        if (total_bytes >= (128ull << 10) && n > chunk) {
            for (uint64_t lo = 0; lo < n; lo += chunk) {
                uint64_t hi = std::min<uint64_t>(lo + chunk, n);
                slices.push_back({i, guest, mirror, lo, hi, {}});
            }
        } else {
            slices.push_back({i, guest, mirror, 0, n, {}});
        }
    }
    if (total_bytes >= (128ull << 10) && slices.size() > 1) {
        sync_pool().run(slices);
    } else {
        for (SyncSlice& s : slices) scan_sync_slice(s);
    }
    struct PendingCopy {
        It it;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
    };
    std::vector<PendingCopy> pending;
    std::vector<uint8_t> dirty_item(items.size(), 0);
    for (SyncSlice& s : slices) {
        if (s.spans.empty()) continue;
        dirty_item[s.item_idx] = 1;
        if (!pending.empty() && pending.back().it == items[s.item_idx]) {
            auto& dst = pending.back().spans;
            for (auto [lo, hi] : s.spans) {
                if (!dst.empty() && lo - dst.back().second <= 256)
                    dst.back().second = hi;
                else
                    dst.emplace_back(lo, hi);
            }
        } else {
            pending.push_back({items[s.item_idx], std::move(s.spans)});
        }
    }
    for (uint32_t i = 0; i < items.size(); i++) {
        Region& r = items[i]->second;
        if (dirty_item[i])
            r.clean_submits = 0;
        else if (r.clean_submits < UINT32_MAX)
            r.clean_submits++;
    }
    if (pending.empty()) return;
    frame_mark_gpu_work();
    VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre, 0,
                           nullptr, 0, nullptr);
    const uint64_t serial = frame_recording_serial();
    for (auto& pc : pending) {
        Region& r = pc.it->second;
        const uint8_t* guest = pc.it->first;
        uint8_t* mirror = r.before->data();
        r.serial = std::max(r.serial, serial);
        for (auto [lo, hi] : pc.spans) {
            while (lo < hi && guest[lo] == mirror[lo]) lo++;
            while (hi > lo && guest[hi - 1] == mirror[hi - 1]) hi--;
            if (hi <= lo) continue;
            uint64_t len = hi - lo;
            Upload src = upload_alloc(len, 16);
            std::memcpy(src.ptr, guest + lo, len);
            std::memcpy(mirror + lo, guest + lo, len);
            VkBufferCopy c{src.offset, r.up.offset + lo, len};
            p_vkCmdCopyBuffer(cb, src.buffer, r.up.buffer, 1, &c);
        }
    }
    VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &post, 0,
                           nullptr, 0, nullptr);
}

bool written_owns_buffer(VkBuffer buf) {
    if (!buf || g_written_bufs.empty()) return false;
    for (VkBuffer b : g_written_bufs)
        if (b == buf) return true;
    return false;
}

uint64_t wb_max_bytes() {
    static const uint64_t lim = []() -> uint64_t {
        const char* e = std::getenv("NX_WB_MAX_KB");
        long kb = e ? std::atol(e) : 0;
        return kb > 0 ? uint64_t(kb) << 10 : 0;
    }();
    return lim;
}

uint64_t written_bind_count() { return g_binds; }
void written_count_bind() { g_binds++; }

Upload written_bind(VkCommandBuffer cb, const uint8_t* p, uint64_t size, uint64_t padded) {
    g_binds++;
    evict_composed_overlapping(p, size);
    const bool resident = written_gpu_resident();
    const uint64_t serial = resident ? frame_recording_serial() : 0;
    const uint64_t balign = bind_align();
    // Zero-allocation fast-path when `p` hits a single existing region (99.9% of steady-state compute binds).
    if (g_reg_fast_n > 0 && g_reg_fast_n <= kRegFastMax && p < g_reg_max && p + size > g_reg_min) {
        const uint8_t* pend = p + size;
        It hit = g_regions.end();
        uint32_t hits = 0;
        for (uint32_t k = 0; k < g_reg_fast_n; k++) {
            if (g_reg_fast[k].lo >= pend) break;
            if (g_reg_fast[k].hi > p) {
                hit = g_reg_fast[k].it;
                if (++hits > 1) break;
            }
        }
        if (hits == 1) {
            const uint64_t off = uint64_t(p - hit->first);
            if (p >= hit->first && off + size <= hit->second.size && off + padded <= hit->second.cap &&
                (hit->second.up.offset + off) % balign == 0) {
                if (resident) {
                    sync_cpu_writes_to_gpu(cb, hit);
                    hit->second.serial = std::max(hit->second.serial, serial);
                    hit->second.last_submit = g_written_submits;
                    hit->second.last_write_submit = g_written_submits;
                }
                write_after_read(cb);
                g_shared++;
                return at(hit, off);
            }
        }
    }
    std::vector<It> old = overlapping(p, size);
    if (It it = containing(p, size, padded, balign, old); it != g_regions.end()) {
        if (resident) {
            sync_cpu_writes_to_gpu(cb, it);
            it->second.serial = std::max(it->second.serial, serial);
            it->second.last_submit = g_written_submits;
            it->second.last_write_submit = g_written_submits;
        }
        write_after_read(cb);
        g_shared++;
        return at(it, uint64_t(p - it->first));
    }
    if (resident)
        for (It it : old) sync_cpu_writes_to_gpu(cb, it);
    // A new range, or one meeting others (or misaligned in its copy): one copy covering all of them, anchored at p.
    const uint8_t* lo = p;
    const uint8_t* hi = p + size;
    for (It it : old) lo = std::min(lo, it->first), hi = std::max(hi, it->first + it->second.size);
    uint64_t n = uint64_t(hi - lo), off = uint64_t(p - lo);
    Region r;
    r.size = n;
    r.cap = (std::max(n + kTail, off + padded) + 3ull) & ~3ull;
    if (resident) {
        r.up = alloc_persistent_region(r.cap, off, r.mem);
        r.serial = serial;
        r.last_submit = g_written_submits;
        r.last_write_submit = g_written_submits;
        r.cpu_synced_submit = g_written_submits;
    } else {
        r.up = alloc_anchored(r.cap, off);
    }
    const uint64_t max_wb = wb_max_bytes();
    bool gpu_zeroed = false;
    if (!r.mem && max_wb && n > max_wb && old.empty() && ((r.up.offset & 3ull) == 0)) {
        auto is_zero_word = [](const uint8_t* ptr) -> bool {
            uint64_t v = 0;
            std::memcpy(&v, ptr, 8);
            return v == 0;
        };
        const bool spot_zero = n >= 64 && is_zero_word(lo) && is_zero_word(lo + (n >> 2)) &&
                               is_zero_word(lo + (n >> 1)) && is_zero_word(lo + n - 8);
        if (spot_zero) {
            static std::unordered_map<const uint8_t*, std::pair<uint64_t, bool>> g_zero_large;
            auto zit = g_zero_large.find(lo);
            bool verified = (zit != g_zero_large.end() && zit->second.first == n && zit->second.second);
            if (!verified && (zit == g_zero_large.end() || zit->second.first != n)) {
                bool all_z = true;
                const uint64_t words = n >> 3;
                const uint64_t* w = reinterpret_cast<const uint64_t*>(lo);
                for (uint64_t k = 0; k < words; k++) {
                    if (w[k] != 0) {
                        all_z = false;
                        break;
                    }
                }
                if (all_z) {
                    for (uint64_t k = words << 3; k < n; k++) {
                        if (lo[k] != 0) {
                            all_z = false;
                            break;
                        }
                    }
                }
                if (g_zero_large.size() >= 64) g_zero_large.clear();
                g_zero_large[lo] = {n, all_z};
                verified = all_z;
                static int zlog = 0;
                if (zlog++ < 8)
                    log("nvn: written_bind large buffer %llu KB at %p: %s", (unsigned long long)(n >> 10),
                        (const void*)lo, all_z ? "all-zero (GPU vkCmdFillBuffer)" : "non-zero (CPU memcpy)");
            }
            if (verified) {
                p_vkCmdFillBuffer(cb, r.up.buffer, r.up.offset, r.cap, 0);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                                       0, nullptr, 0, nullptr);
                gpu_zeroed = true;
            }
        }
    }
    if (!gpu_zeroed) {
        std::memcpy(r.up.ptr, lo, n);
        std::memset(r.up.ptr + n, 0, r.cap - n);
    }
    // Snapshot from cached guest RAM `lo` (NOT uncached write-combined GPU ring `r.up.ptr`, which reads at ~34 MB/s!).
    // For persistent GPU-resident regions, `before` serves as the cached CPU mirror to detect guest CPU writes.
    // Skip snapshot for large same-submit-only compute buffers (NX_WB_MAX_KB) that will not be written back to guest RAM.
    if (r.mem || !max_wb || n <= max_wb) {
        r.before = alloc_before_copy(lo, n);
        if (!r.mem) {
            for (It it : old)  // their parts: as they were before their own GPU writes
                if (it->second.before)
                    std::memcpy(r.before->data() + (it->first - lo), it->second.before->data(), it->second.before->size());
        }
    }
    if (!old.empty()) {
        evict_composed_overlapping(lo, n);
        copy_regions(cb, old, lo, n, r.up);  // dispatch(): no render pass is open
        for (It it : old) {
            if (resident) it->second.serial = std::max(it->second.serial, serial);
            retire_region_mem(it->second);
            g_regions.erase(it);
        }
        g_merged++;
    }
    dedup_invalidate(lo, n);  // copies of these bytes made earlier in the submit are not what later work reads
    It it = g_regions.emplace(lo, r).first;
    sync_reg_fast();
    if (resident) sync_range_index();
    return at(it, off);
}

bool written_read(VkCommandBuffer cb, const uint8_t* p, uint64_t size, uint64_t padded, uint64_t align, Upload& out,
                  uint64_t max_safe_size) {
    if (!p || !size || g_reg_fast_n == 0 || written_separate()) return false;
    const uint8_t* pend = p + size;
    if (pend <= g_reg_min || p >= g_reg_max) return false;
    const bool resident = written_gpu_resident();
    if (g_reg_fast_n <= kRegFastMax) {
        It hit = g_regions.end();
        uint32_t hits = 0;
        for (uint32_t k = 0; k < g_reg_fast_n; k++) {
            if (g_reg_fast[k].lo >= pend) break;
            if (g_reg_fast[k].hi > p) {
                hit = g_reg_fast[k].it;
                if (++hits > 1) break;
            }
        }
        if (hits == 0) return false;
        if (hits == 1) {
            const uint64_t off = uint64_t(p - hit->first);
            if (p >= hit->first && off + size <= hit->second.size && off + padded <= hit->second.cap &&
                (hit->second.up.offset + off) % std::clamp<uint64_t>(align, 1, bind_align()) == 0) {
                if (resident) {
                    sync_cpu_writes_to_gpu(cb, hit);
                    hit->second.serial = std::max(hit->second.serial, frame_recording_serial());
                    hit->second.last_submit = g_written_submits;
                }
                g_shared++, g_read = true;
                out = at(hit, off);
                return true;
            }
        }
    }
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return false;
    const uint64_t serial = resident ? frame_recording_serial() : 0;
    if (It it = containing(p, size, padded, align, regions); it != g_regions.end()) {
        if (resident) {
            sync_cpu_writes_to_gpu(cb, it);
            it->second.serial = std::max(it->second.serial, serial);
            it->second.last_submit = g_written_submits;
        }
        g_shared++, g_read = true;
        out = at(it, uint64_t(p - it->first));
        return true;
    }
    // Per-submit cache of composed reads (cleared whenever any compute/CPU/clear writes to a region).
    const uint64_t eff_align = std::clamp<uint64_t>(align, 1, bind_align());
    for (const ComposedEntry& ce : g_composed_cache) {
        if (p >= ce.p && p + size <= ce.p + ce.size && p + padded <= ce.p + ce.padded) {
            const uint64_t off = uint64_t(p - ce.p);
            if ((ce.up.offset + off) % eff_align == 0) {
                g_shared++, g_read = true;
                out = {ce.up.buffer, ce.up.offset + off, ce.up.ptr + off};
                return true;
            }
        }
    }
    // Partly written, or not bindable in place: compose fresh guest bytes + GPU-written slices once per submit
    // (using the pointer's high-water size within the guest's bound range so multi-section meshes reuse the single
    // composed buffer instead of breaking the pass and re-copying on every section).
    uint64_t comp_size = size;
    if (max_safe_size > size) {
        if (auto mit = g_comp_multi.find(p); mit != g_comp_multi.end()) {
            uint64_t hi = std::min<uint64_t>({mit->second, max_safe_size, 2ull << 20});
            if (hi > comp_size) comp_size = hi;
        }
        if (size <= (2ull << 20)) {
            if (g_comp_multi.size() >= 1024) g_comp_multi.clear();
            uint64_t& mhi = g_comp_multi[p];
            if (size > mhi) mhi = size;
        }
    }
    if (comp_size > size) regions = overlapping(p, comp_size);
    const uint64_t comp_padded = std::max(padded, comp_size);
    if (resident)
        for (It it : regions) sync_cpu_writes_to_gpu(cb, it);
    if (pass_open()) g_brk_comp++;
    static int comp_log = 0;
    if (comp_log < 16) {
        comp_log++;
        const uint8_t* r0p = regions.empty() ? nullptr : regions[0]->first;
        const uint64_t r0s = regions.empty() ? 0 : regions[0]->second.size;
        const uint64_t r0u = regions.empty() ? 0 : regions[0]->second.up.offset;
        log("nvn: composed #%d kind=%u p=%p sz=%llu pad=%llu comp=%llu align=%llu regs=%zu r0=%p+%llu(uoff=%llu) pass=%d",
            comp_log, (unsigned)g_upload_kind, (const void*)p, (unsigned long long)size, (unsigned long long)padded,
            (unsigned long long)comp_size, (unsigned long long)align, regions.size(), (const void*)r0p,
            (unsigned long long)r0s, (unsigned long long)r0u, pass_open() ? 1 : 0);
    }
    draw_end_rendering(cb, 2);
    out = upload_alloc(comp_padded, std::max<uint64_t>(align, 16));
    std::memcpy(out.ptr, p, comp_size);
    if (comp_padded > comp_size) std::memset(out.ptr + comp_size, 0, comp_padded - comp_size);
    for (It it : regions)
        if (resident) {
            it->second.serial = std::max(it->second.serial, serial);
            it->second.last_submit = g_written_submits;
        }
    copy_regions(cb, regions, p, comp_size, out);
    if (g_composed_cache.size() < 32) g_composed_cache.push_back({p, comp_size, comp_padded, out});
    g_read = true;
    g_composed++;
    return true;
}

Upload read_upload(VkCommandBuffer cb, const uint8_t* p, uint64_t size, uint64_t padded, uint64_t align) {
    Upload u;
    if (written_read(cb, p, size, padded, align, u)) return u;
    return dedup_upload(p, size, padded, align);
}

bool written_overlaps(const uint8_t* p, uint64_t size) {
    if (!p || !size || g_reg_fast_n == 0) return false;
    const uint8_t* pend = p + size;
    if (pend <= g_reg_min || p >= g_reg_max) return false;
    if (g_reg_fast_n <= kRegFastMax) {
        for (uint32_t k = 0; k < g_reg_fast_n; k++) {
            if (g_reg_fast[k].lo >= pend) return false;
            if (g_reg_fast[k].hi > p) return true;
        }
        return false;
    }
    return !overlapping(p, size).empty();
}

bool written_clear_buffer(VkCommandBuffer cb, const uint8_t* p, uint64_t size, uint32_t value) {
    if (!p || !size || g_regions.empty() || written_separate()) return false;
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return false;
    evict_composed_overlapping(p, size);
    frame_mark_gpu_work();
    if (pass_open()) g_brk_clear++;
    draw_end_rendering(cb, 2);
    VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre, 0,
                           nullptr, 0, nullptr);
    bool all_ok = true;
    for (It it : regions) {
        const uint8_t* lo = std::max(p, it->first);
        const uint8_t* hi = std::min(p + size, it->first + it->second.size);
        if (hi <= lo) continue;
        uint64_t off = uint64_t(lo - it->first);
        uint64_t len = uint64_t(hi - lo);
        if (((it->second.up.offset + off) & 3ull) == 0 && (len & 3ull) == 0) {
            p_vkCmdFillBuffer(cb, it->second.up.buffer, it->second.up.offset + off, len, value);
            if (written_gpu_resident()) {
                it->second.serial = std::max(it->second.serial, frame_recording_serial());
                it->second.last_submit = g_written_submits;
                if (it->second.before && off + len <= it->second.before->size()) {
                    if (value == 0)
                        std::memset(it->second.before->data() + off, 0, len);
                    else
                        for (uint64_t k = 0; k + 4 <= len; k += 4)
                            std::memcpy(it->second.before->data() + off + k, &value, 4);
                }
            }
        } else {
            all_ok = false;
        }
    }
    VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &post, 0,
                           nullptr, 0, nullptr);
    return all_ok;
}

bool written_indirect(VkCommandBuffer cb, const uint8_t* p) {
    Upload u;
    if (!written_read(cb, p, 12, 16, 4, u)) return false;
    p_vkCmdDispatchIndirect(cb, u.buffer, u.offset);  // {x, y, z} as the earlier dispatches left them
    g_indirect++;
    return true;
}

// Cross-submit direct-mapped high-water table for multi-section static vertex buffers (prevents multi-section UE4
// stage/character meshes from thrashing dedup & buffer_cache when consecutive sections request growing slices of the
// same vertex buffer base pointer).
struct VertMultiSlot {
    const uint8_t* p = nullptr;
    uint64_t max_size = 0;
};
constexpr uint32_t kVertMultiSlots = 16384;
VertMultiSlot g_vert_multi[kVertMultiSlots];

// Direct-mapped cache of max vertex index for static index buffers (verified via head/mid/tail 3-point probe).
struct IdxMaxSlot {
    const uint8_t* ip = nullptr;
    uint32_t count = 0, isz = 0, mx = 0;
    uint32_t head = 0, mid = 0, tail = 0;
};
constexpr uint32_t kIdxMaxSlots = 4096;
IdxMaxSlot g_idx_max[kIdxMaxSlots];

bool draw_inputs(VkCommandBuffer cb, const ShaderInfo* vs, bool indexed, const Cmd& c, DrawInputs& in) {
    // Vertex buffers: the bound ranges of the streams the vertex shader reads (the pipeline declares no others).
    static uint8_t vfmt_bytes_lut[256] = {};
    static bool vfmt_lut_init = [&] {
        for (uint32_t f = 0; f < 256; f++) vfmt_bytes_lut[f] = uint8_t(std::max(4u, vk_block_bytes(vk_vertex_format(f))));
        return true;
    }();
    (void)vfmt_lut_init;
    uint32_t max_attr_end[15] = {};
    for (const ShaderIo& io : vs->refl.inputs)
        if (io.location < g_state.attribs.size() && g_state.attribs[io.location].stream < 15) {
            const VertexAttrib& va = g_state.attribs[io.location];
            in.used |= 1u << va.stream;
            uint32_t fmt_bytes = va.format < 256 ? vfmt_bytes_lut[va.format] : std::max(4u, vk_block_bytes(vk_vertex_format(va.format)));
            max_attr_end[va.stream] = std::max(max_attr_end[va.stream], va.offset + fmt_bytes);
        }
    // UE4 sub-allocates vertices from large NVN memory pools and binds the remaining pool size (up to 64 MB) on every
    // draw. For large (>4 KB) streams, bound the uploaded bytes to the highest vertex/instance the draw actually reads.
    bool idx_scanned = false, idx_ok = false;
    uint64_t idx_hi = 0;
    auto scan_indices = [&]() -> bool {
        if (idx_scanned) return idx_ok;
        idx_scanned = true;
        uint32_t count = uint32_t(c.i[0]);
        if (!count) return idx_ok = true;
        const uint8_t* ip = guest_bytes(c.a[0]);
        uint32_t isz = index_size(c.mask);
        if (!ip || !isz) return false;
        if (written_overlaps(ip, uint64_t(count) * isz)) return false;
        auto read_idx = [&](uint32_t k) -> uint32_t {
            if (isz == 2) return reinterpret_cast<const uint16_t*>(ip)[k];
            if (isz == 4) return reinterpret_cast<const uint32_t*>(ip)[k];
            return ip[k];
        };
        const uint32_t h0 = read_idx(0), hm = read_idx(count >> 1), ht = read_idx(count - 1);
        const uint32_t islot =
            uint32_t(((uintptr_t(ip) >> 2) ^ (uint64_t(count) * 0x9E3779B97F4A7C15ull) ^ isz) & (kIdxMaxSlots - 1));
        IdxMaxSlot& ic = g_idx_max[islot];
        uint32_t mx = 0;
        if (ic.ip == ip && ic.count == count && ic.isz == isz && ic.head == h0 && ic.mid == hm && ic.tail == ht) {
            mx = ic.mx;
        } else {
            uint32_t restart = isz == 1 ? 0xFFu : isz == 2 ? 0xFFFFu : 0xFFFFFFFFu;
            if (isz == 2) {
                const auto* idx16 = reinterpret_cast<const uint16_t*>(ip);
                for (uint32_t k = 0; k < count; k++) {
                    uint32_t v = idx16[k];
                    if (v != restart && v > mx) mx = v;
                }
            } else if (isz == 4) {
                const auto* idx32 = reinterpret_cast<const uint32_t*>(ip);
                for (uint32_t k = 0; k < count; k++) {
                    uint32_t v = idx32[k];
                    if (v != restart && v > mx) mx = v;
                }
            } else {
                for (uint32_t k = 0; k < count; k++) {
                    uint32_t v = ip[k];
                    if (v != restart && v > mx) mx = v;
                }
            }
            ic = {ip, count, isz, mx, h0, hm, ht};
        }
        int64_t hi = int64_t(mx) + int64_t(c.i[1]);
        idx_hi = hi > 0 ? uint64_t(hi) : 0;
        return idx_ok = true;
    };
    const uint64_t inst_hi = uint64_t(uint32_t(c.i[2])) + uint64_t(std::max(1, c.i[3])) - 1;
    // draw_inputs_shared passes indexed=false for 16/32-bit DrawElements so it can deduplicate the index buffer
    // itself; check c.op so indexed draws always scan their index buffer instead of reading baseVertex as vcount.
    const bool is_indexed = (c.op == Cmd::DrawElements);
    static const bool vert_tighten = !(std::getenv("NX_VERT_TIGHTEN") && std::getenv("NX_VERT_TIGHTEN")[0] == '0');
    for (uint32_t s = 0; s < 15; s++) {
        if (!(in.used >> s & 1)) continue;
        const Range& r = g_state.vertex_buffers[s];
        const uint8_t* p = r.address ? guest_bytes(r.address) : nullptr;
        const uint64_t bound_size = p ? std::min<uint64_t>(r.size, 64ull << 20) : 0;
        uint64_t size = bound_size;
        if (vert_tighten && (size > 4096 || written_overlaps(p, size)) && s < g_state.streams.size()) {
            const VertexStream& st = g_state.streams[s];
            bool ok = true;
            uint64_t last = 0;
            if (st.divisor) {
                last = inst_hi;  // nvn_pipeline binds non-zero divisors at VK_VERTEX_INPUT_RATE_INSTANCE (divisor 1)
            } else if (is_indexed) {
                ok = scan_indices();
                last = idx_hi;
            } else {
                uint32_t vcount = uint32_t(c.i[1]);
                last = vcount ? uint64_t(uint32_t(c.i[0])) + vcount - 1 : 0;
            }
            if (ok) {
                const uint64_t exact = last * uint64_t(st.stride) + uint64_t(max_attr_end[s]);
                const bool hits_written = written_overlaps(p, std::min(exact, size));
                uint64_t needed = hits_written ? std::max<uint64_t>(exact, 4) : std::max<uint64_t>(exact, 256);
                uint64_t rounded = hits_written ? std::min<uint64_t>(size, (needed + 3ull) & ~3ull)
                                                : (needed <= 4096 ? ((needed + 0xFFull) & ~0xFFull)
                                                                  : ((needed + 0xFFFull) & ~0xFFFull));
                if (!hits_written) {
                    // Track the high-water slice size per base pointer `p` across draws & submits so section 0 uploads
                    // the full mesh span once (1 dedup + permanent buffer_cache hit instead of copying 4+ growing slices).
                    VertMultiSlot& vm =
                        g_vert_multi[(uintptr_t(p) >> 4 ^ uintptr_t(p) >> 18) & (kVertMultiSlots - 1)];
                    if (vm.p == p) {
                        if (rounded > vm.max_size) {
                            if (rounded <= (2ull << 20)) vm.max_size = rounded;
                        } else if (vm.max_size <= size && !cache_is_unstable(p)) {
                            rounded = vm.max_size;
                        }
                    } else if (rounded <= (2ull << 20)) {
                        vm = {p, rounded};
                    }
                }
                if (rounded < size) {
                    static int logged = 0;
                    if (size >= (4ull << 20) && logged++ < 8)
                        log("nvn/vk: tightened vertex stream %u from %llu KB to %llu KB (vs %s, %s count %u)",
                            s, (unsigned long long)(size >> 10), (unsigned long long)(rounded >> 10),
                            vs->hash.c_str(), is_indexed ? "idx" : "arr", is_indexed ? uint32_t(c.i[0]) : uint32_t(c.i[1]));
                    size = rounded;
                }
            }
        }
        g_upload_kind = kUploadVertex;
        // Vertex buffers only require 4-byte alignment in Vulkan (UE4 GPUSkinCache uses 12-byte float3 positions);
        // passing align=4 to written_read avoids bogus mid-pass composed copies when sub-allocations aren't 16B aligned.
        const uint64_t padded = std::max<uint64_t>((size + 15) & ~15ull, 16);
        if (!written_read(cb, p, size, size, 4, in.vertex[s], bound_size))
            in.vertex[s] = dedup_upload(p, size, padded, 16);
        g_upload_kind = kUploadOther;
    }
    if (!indexed) return true;
    uint32_t count = uint32_t(c.i[0]);
    const uint8_t* p = guest_bytes(c.a[0]);
    if (!p) return false;
    in.index_type = vk_index_type(c.mask);
    if (in.index_type == VK_INDEX_TYPE_UINT8_EXT) {
        // 8-bit indices: Metal has none, and MoltenVK converts them on the GPU at every draw (that was most of the
        // frame's GPU time), so they are widened here, from guest memory (a dispatch writing them is only logged).
        static int logs = 0;
        if (written_overlaps(p, count) && logs++ < 16) log("nvn: 8-bit indices written by a dispatch: stale");
        in.index = upload_alloc(uint64_t(count) * 2, 16);
        auto* d = reinterpret_cast<uint16_t*>(in.index.ptr);
        for (uint32_t k = 0; k < count; k++) d[k] = p[k];
        in.index_type = VK_INDEX_TYPE_UINT16;
        return true;
    }
    uint64_t bytes = uint64_t(count) * index_size(c.mask);
    if (!written_read(cb, p, bytes, bytes, index_size(c.mask), in.index)) in.index = upload(p, bytes, 16);
    return true;
}

void check_vertex_ranges(const ShaderInfo* vs, const ShaderInfo* fs, bool indexed, const Cmd& c, const DrawInputs& in) {
    static const bool on = std::getenv("NX_CHECK_VERTS") != nullptr;
    static uint64_t found = 0;
    if (!on || !vs) return;
    // The vertices and instances the draw fetches.
    uint64_t lo = 0, hi = 0;  // vertex indices [lo, hi]
    uint32_t count = uint32_t(indexed ? c.i[0] : c.i[1]);
    if (!count) return;
    if (indexed) {
        const uint8_t* p = guest_bytes(c.a[0]);
        if (!p) return;
        uint32_t isz = index_size(c.mask), restart = isz == 1 ? 0xFF : isz == 2 ? 0xFFFF : 0xFFFFFFFFu;
        uint32_t mn = UINT32_MAX, mx = 0;
        for (uint32_t k = 0; k < count; k++) {
            uint32_t v = isz == 1 ? p[k] : isz == 2 ? reinterpret_cast<const uint16_t*>(p)[k] : reinterpret_cast<const uint32_t*>(p)[k];
            if (v == restart) continue;
            mn = std::min(mn, v), mx = std::max(mx, v);
        }
        if (mn == UINT32_MAX) return;
        lo = uint64_t(int64_t(mn) + c.i[1]), hi = uint64_t(int64_t(mx) + c.i[1]);
    } else {
        lo = uint32_t(c.i[0]), hi = uint64_t(uint32_t(c.i[0])) + count - 1;
    }
    uint64_t inst_hi = uint64_t(uint32_t(c.i[2])) + uint32_t(std::max(1, c.i[3])) - 1;
    for (const ShaderIo& io : vs->refl.inputs) {
        if (io.location >= g_state.attribs.size()) continue;
        const VertexAttrib& va = g_state.attribs[io.location];
        if (va.stream >= 15 || va.stream >= g_state.streams.size() || !(in.used >> va.stream & 1)) continue;
        const VertexStream& st = g_state.streams[va.stream];
        const Range& r = g_state.vertex_buffers[va.stream];
        uint64_t last = st.divisor ? inst_hi / st.divisor : hi;
        uint64_t end = last * st.stride + va.offset + vk_block_bytes(vk_vertex_format(va.format));
        uint64_t copied = r.address && guest_bytes(r.address) ? std::min<uint64_t>(r.size, 64ull << 20) : 0;
        if (end <= copied) continue;
        found++;
        static std::map<std::string, uint64_t> seen;
        std::string key = vs->hash + (fs ? fs->hash : std::string("-")) + char('a' + va.stream);
        uint64_t n = ++seen[key];
        if (n <= 3 || (n & (n - 1)) == 0)
            log("nvn: vertex fetch past the bound range (%llu so far; #%llu of vs %s fs %s): stream %u loc %u fmt %#x off %u "
                "stride %u div %u, vertices %llu..%llu instances ..%llu, needs %llu bytes, bound %llu at %llx (copied %llu)",
                (unsigned long long)found, (unsigned long long)n, vs->hash.c_str(), fs ? fs->hash.c_str() : "-", va.stream,
                io.location, va.format, va.offset, st.stride, st.divisor, (unsigned long long)lo, (unsigned long long)hi,
                (unsigned long long)inst_hi, (unsigned long long)end, (unsigned long long)r.size,
                (unsigned long long)r.address, (unsigned long long)copied);
        break;
    }
}

void written_cpu_write(VkCommandBuffer cb, const uint8_t* p, uint64_t size) {
    if (!p || !size || g_regions.empty() || written_separate()) return;
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return;
    evict_composed_overlapping(p, size);
    if (written_gpu_resident()) {
        frame_mark_gpu_work();
        if (pass_open()) g_brk_cpu++;
        draw_end_rendering(cb, 2);
        Upload src = upload_alloc(size, 16);
        std::memcpy(src.ptr, p, size);
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre, 0,
                               nullptr, 0, nullptr);
        const uint64_t serial = frame_recording_serial();
        for (It it : regions) {
            const uint8_t* lo = std::max(p, it->first);
            const uint8_t* hi = std::min(p + size, it->first + it->second.size);
            if (hi <= lo) continue;
            VkBufferCopy c{src.offset + uint64_t(lo - p), it->second.up.offset + uint64_t(lo - it->first),
                           uint64_t(hi - lo)};
            p_vkCmdCopyBuffer(cb, src.buffer, it->second.up.buffer, 1, &c);
            it->second.serial = std::max(it->second.serial, serial);
            it->second.last_submit = g_written_submits;
            if (it->second.before) {
                uint64_t roff = uint64_t(lo - it->first);
                uint64_t rlen = uint64_t(hi - lo);
                if (roff + rlen <= it->second.before->size()) std::memcpy(it->second.before->data() + roff, lo, rlen);
            }
        }
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &post, 0,
                               nullptr, 0, nullptr);
        return;
    }
    // UpdateUniformBuffer / ReportCounter into a range a dispatch of this submit writes: the copy misses the bytes
    // (they reach guest memory at replay time) and the write-back replaces them. Not handled: logged.
    static int logs = 0;
    if (logs++ < 16)
        log("nvn: guest write into a compute-written range (%llu bytes): lost at write-back", (unsigned long long)size);
}

std::vector<WriteBack> written_take() {
    std::vector<WriteBack> v;
    if (written_gpu_resident()) {
        // Only ring-backed fallback regions (if a persistent allocation failed) need CPU write-back.
        for (auto it = g_regions.begin(); it != g_regions.end();) {
            if (!it->second.mem) {
                v.push_back({it->second.up.ptr, const_cast<uint8_t*>(it->first), it->second.size, it->second.before});
                it = g_regions.erase(it);
            } else {
                ++it;
            }
        }
        sync_reg_fast();
        return v;
    }
    const uint64_t max_wb = wb_max_bytes();
    v.reserve(g_regions.size());
    for (auto& [p, r] : g_regions)
        if (!max_wb || r.size <= max_wb)
            v.push_back({r.up.ptr, const_cast<uint8_t*>(p), r.size, r.before});
    g_regions.clear();
    sync_reg_fast();
    return v;
}

void written_reset() {
    g_composed_cache.clear();
    // Persistent GPU compute regions survive across submits: keep g_read sticky so the next submit emits a
    // write_after_read barrier before overwriting a buffer that prior in-flight submits' vertex shaders still read.
    if (!written_gpu_resident()) g_read = false;
    if (!written_gpu_resident()) {
        g_regions.clear();
        sync_reg_fast();
        return;
    }
    g_written_submits++;
    drain_retired_written(async_gpu() ? frame_completed() : UINT64_MAX);
    // Evict regions neither written by compute nor read by graphics within the last 120 submits (~60 frames):
    // characters with stepped anime keyframes or hitstop hold poses for 10-20+ frames without re-skinning, so
    // evicting on last_write_submit alone would drop live GPU-resident vertex buffers and fall back to stale guest RAM.
    if (!g_regions.empty()) {
        bool changed = false;
        for (auto it = g_regions.begin(); it != g_regions.end();) {
            if (it->second.last_submit + 120 < g_written_submits) {
                retire_region_mem(it->second);
                it = g_regions.erase(it);
                changed = true;
            } else {
                ++it;
            }
        }
        if (changed) {
            sync_reg_fast();
            sync_range_index();
        }
    }
}

void written_log() {
    if (g_shared + g_merged + g_composed + g_indirect)
        log("nvn: compute ranges: %llu bindings of written copies, %llu merged, %llu reads composed on the GPU, %llu indirect (pass breaks: sync %llu cpu %llu clear %llu comp %llu)",
            (unsigned long long)g_shared, (unsigned long long)g_merged, (unsigned long long)g_composed,
            (unsigned long long)g_indirect, (unsigned long long)g_brk_sync, (unsigned long long)g_brk_cpu,
            (unsigned long long)g_brk_clear, (unsigned long long)g_brk_comp);
    g_shared = g_merged = g_composed = g_indirect = 0;
    g_brk_sync = g_brk_cpu = g_brk_clear = g_brk_comp = 0;
}

bool host_range_overlaps_gpu(const uint8_t* p, uint64_t size) {
    if (!p || !size || !g_gpu_region_count.load(std::memory_order_acquire)) return false;
    std::lock_guard lk(g_range_index_lock);
    const uint8_t* end = p + size;
    for (const auto& [lo, hi] : g_range_index)
        if (lo < end && hi > p) return true;
    return false;
}

void host_range_release_gpu(const uint8_t* p, uint64_t size) {
    if (!host_range_overlaps_gpu(p, size)) return;
    std::lock_guard lk(gpu_lock());
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return;
    frame_wait_all();
    drain_retired_written(UINT64_MAX);
    for (It it : regions) {
        destroy_region_mem_now(it->second);
        g_regions.erase(it);
    }
    sync_reg_fast();
    sync_range_index();
}

void host_range_flush_gpu(const uint8_t* p, uint64_t size) {
    if (!host_range_overlaps_gpu(p, size)) return;
    std::lock_guard lk(gpu_lock());
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return;
    frame_wait_all();
    for (It it : regions) {
        const uint8_t* lo = std::max(p, it->first);
        const uint8_t* hi = std::min(p + size, it->first + it->second.size);
        if (hi <= lo) continue;
        const uint64_t off = uint64_t(lo - it->first);
        const uint64_t len = uint64_t(hi - lo);
        std::memcpy(it->second.up.ptr + off, lo, len);
        if (it->second.before && off + len <= it->second.before->size())
            std::memcpy(it->second.before->data() + off, lo, len);
        it->second.clean_submits = 0;
    }
}

void host_range_invalidate_gpu(const uint8_t* p, uint64_t size) {
    if (!host_range_overlaps_gpu(p, size)) return;
    std::lock_guard lk(gpu_lock());
    std::vector<It> regions = overlapping(p, size);
    if (regions.empty()) return;
    frame_wait_all();
    static thread_local std::vector<uint8_t> tmp;
    for (It it : regions) {
        const uint8_t* lo = std::max(p, it->first);
        const uint8_t* hi = std::min(p + size, it->first + it->second.size);
        if (hi <= lo) continue;
        uint64_t off = uint64_t(lo - it->first);
        uint64_t len = uint64_t(hi - lo);
        const uint8_t* src = it->second.up.ptr + off;
        std::memcpy(const_cast<uint8_t*>(lo), src, len);
        if (it->second.before && off + len <= it->second.before->size())
            std::memcpy(it->second.before->data() + off, lo, len);
    }
}

}  // namespace nx::nvn::replay

namespace nx::nvn {

bool written_overlaps_host_range(uint64_t host, uint64_t size) {
    return replay::host_range_overlaps_gpu(reinterpret_cast<const uint8_t*>(host), size);
}
void written_release_host_range(uint64_t host, uint64_t size) {
    replay::host_range_release_gpu(reinterpret_cast<const uint8_t*>(host), size);
}
void written_flush_host_range(uint64_t host, uint64_t size) {
    replay::host_range_flush_gpu(reinterpret_cast<const uint8_t*>(host), size);
}
void written_invalidate_host_range(uint64_t host, uint64_t size) {
    replay::host_range_invalidate_gpu(reinterpret_cast<const uint8_t*>(host), size);
}

// A bound storage range is often larger than what the shader writes, and the game's recording thread writes the
// rest of those buffers while the submit is replayed. Copying the whole range back put stale bytes over them: meshes
// exploded into beams and a band of stretched triangles at the horizon, for the rest of the run (DEBUG.md #56). Only
// the words the GPU changed go back. NX_WRITE_BACK_WHOLE=1: the old whole-range copy.
// Per frame over the timing window (log_timing, nvn_vk.cpp).
void write_back_log(uint64_t frames) {
    const uint64_t n = g_wb_count.exchange(0), bytes = g_wb_bytes.exchange(0), changed = g_wb_changed.exchange(0),
                   ns = g_wb_ns.exchange(0);
    if (n && frames)
        log("nvn: write-backs per frame: %.0f, %.2f MB compared, %.0f%% of the words changed, %.2f ms", double(n) / double(frames),
            double(bytes) / 1e6 / double(frames), bytes ? 800.0 * double(changed) / double(bytes) : 0.0,
            double(ns) / 1e6 / double(frames));
}

namespace {

// Compare [0, size) of raw_from against was, writing changed 4-byte words (and trailing bytes) to `to`.
// Tiles the write-combined ring memcpy in 32 KB stack chunks so `from` stays hot in L1 cache during comparison.
uint64_t apply_write_back_slice(uint8_t* to, const uint8_t* raw_from, const uint8_t* was, uint64_t size, bool bulk) {
    constexpr uint64_t kChunk = 32768;  // 32 KB: fits in Cortex-A73 64 KB L1D alongside `was`, multiple of 64
    alignas(64) uint8_t buf[kChunk];
    uint64_t changed = 0;
    for (uint64_t base = 0; base < size; base += kChunk) {
        const uint64_t n = std::min<uint64_t>(kChunk, size - base);
        const uint8_t* from = raw_from + base;
        if (bulk) {
            std::memcpy(buf, from, n);
            from = buf;
        }
        const uint8_t* wbase = was + base;
        uint8_t* tbase = to + base;
        uint64_t k = 0;
        for (; k + 64 <= n; k += 64) {
            uint64_t a[8], b[8];
            std::memcpy(a, from + k, 64);
            std::memcpy(b, wbase + k, 64);
            uint64_t diff = (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]) |
                            (a[4] ^ b[4]) | (a[5] ^ b[5]) | (a[6] ^ b[6]) | (a[7] ^ b[7]);
            if (!diff) continue;
            for (int i = 0; i < 8; i++) {
                uint64_t d = a[i] ^ b[i];
                if (!d) continue;
                changed++;
                uint64_t j = k + uint64_t(i) * 8;
                if (d & 0xFFFFFFFFull) std::memcpy(tbase + j, from + j, 4);
                if (d >> 32) std::memcpy(tbase + j + 4, from + j + 4, 4);
            }
        }
        for (; k + 8 <= n; k += 8) {
            if (std::memcmp(from + k, wbase + k, 8) == 0) continue;
            changed++;
            for (uint64_t b = k; b < k + 8; b += 4)
                if (std::memcmp(from + b, wbase + b, 4) != 0) std::memcpy(tbase + b, from + b, 4);
        }
        for (; k < n; k++)
            if (from[k] != wbase[k]) tbase[k] = from[k];
    }
    return changed;
}

struct WbPool {
    static constexpr int kWorkers = 3;  // 4 threads total including the calling thread
    std::mutex run_mu;
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::mutex done_mu;
    std::condition_variable done_cv;
    uint64_t gen = 0;
    std::atomic<int> remaining{0};

    uint8_t* to = nullptr;
    const uint8_t* from = nullptr;
    const uint8_t* was = nullptr;
    uint64_t offs[kWorkers + 2] = {};
    bool bulk = true;
    uint64_t changed_part[kWorkers + 1] = {};

    WbPool() {
        for (int i = 0; i < kWorkers; i++) {
            std::thread([this, i] {
                uint64_t my_gen = 0;
                for (;;) {
                    {
                        std::unique_lock lk(work_mu);
                        work_cv.wait(lk, [&] { return gen != my_gen; });
                        my_gen = gen;
                    }
                    const uint64_t lo = offs[i + 1];
                    const uint64_t hi = offs[i + 2];
                    changed_part[i + 1] = (hi > lo)
                        ? apply_write_back_slice(to + lo, from + lo, was + lo, hi - lo, bulk)
                        : 0;
                    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard dlk(done_mu);
                        done_cv.notify_one();
                    }
                }
            }).detach();
        }
    }

    uint64_t run(uint8_t* dst, const uint8_t* src, const uint8_t* before, uint64_t size, bool use_bulk) {
        std::lock_guard rlk(run_mu);
        constexpr uint64_t kGran = 64;
        const uint64_t blocks_per = (size / kGran) / (kWorkers + 1);
        {
            std::lock_guard lk(work_mu);
            to = dst;
            from = src;
            was = before;
            bulk = use_bulk;
            offs[0] = 0;
            for (int i = 1; i <= kWorkers; i++) offs[i] = blocks_per * uint64_t(i) * kGran;
            offs[kWorkers + 1] = size;
            remaining.store(kWorkers, std::memory_order_release);
            gen++;
        }
        work_cv.notify_all();
        changed_part[0] = (offs[1] > 0) ? apply_write_back_slice(dst, src, before, offs[1], use_bulk) : 0;
        if (remaining.load(std::memory_order_acquire) != 0) {
            std::unique_lock dlk(done_mu);
            done_cv.wait(dlk, [&] { return remaining.load(std::memory_order_acquire) == 0; });
        }
        uint64_t total = 0;
        for (int i = 0; i <= kWorkers; i++) total += changed_part[i];
        return total;
    }
};

WbPool& wb_pool() {
    static WbPool* p = new WbPool();  // leaked intentionally: matches nvn_worker / nvn_janitor detached threads
    return *p;
}

}  // namespace

void apply_write_back(const WriteBack& w) {
    static const bool skip_wb = std::getenv("NX_NO_WRITE_BACK") && std::getenv("NX_NO_WRITE_BACK")[0] == '1';
    if (skip_wb) return;
    static const bool whole = std::getenv("NX_WRITE_BACK_WHOLE") != nullptr;
    static const bool log_wb = std::getenv("NX_LOG_WB") && std::getenv("NX_LOG_WB")[0] == '1';
    const uint64_t t0 = plat::monotonic_ns();
    g_wb_count++, g_wb_bytes += w.size;
    if (whole || !w.before || w.before->size() < w.size) {
        std::memcpy(w.to, w.from, w.size);
        g_wb_ns += plat::monotonic_ns() - t0;
        return;
    }
    const uint8_t* was = w.before->data();
    // The GPU's bytes copied out of the upload ring in 32 KB bulk chunks first (L1-resident): compared word by word
    // in place, they were read at ~34 MB/s on the Adreno 610 (55 ms a frame on the 3D title, 7.7 fps; with the copy
    // 6 ms, 13.9 fps; a host-cached ring alone changed nothing). NX_WB_BULK=0: in place. NX_WB_PARALLEL=0: single thread.
    static const bool bulk = !(std::getenv("NX_WB_BULK") && std::getenv("NX_WB_BULK")[0] == '0');
    static const bool parallel = !(std::getenv("NX_WB_PARALLEL") && std::getenv("NX_WB_PARALLEL")[0] == '0');
    uint64_t changed = (parallel && w.size >= (128ull << 10))
        ? wb_pool().run(w.to, w.from, was, w.size, bulk)
        : apply_write_back_slice(w.to, w.from, was, w.size, bulk);
    g_wb_changed += changed;
    uint64_t dt = plat::monotonic_ns() - t0;
    g_wb_ns += dt;
    if (log_wb) {
        static int logged = 0;
        static const uint64_t from_frame = std::getenv("NX_LOG_WB_FROM") ? std::strtoull(std::getenv("NX_LOG_WB_FROM"), nullptr, 10) : 0;
        if (g_frame.load() >= from_frame && logged++ < 40)
            log("nvn wb #%d (f%llu): to=%p size=%llu KB changed=%llu words (%.1f%%) %.2f ms", logged,
                (unsigned long long)g_frame.load(), (void*)w.to, (unsigned long long)(w.size >> 10),
                (unsigned long long)changed, w.size ? 800.0 * double(changed) / double(w.size) : 0.0, double(dt) / 1e6);
    }
}

}  // namespace nx::nvn
