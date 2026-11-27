// Per-submit upload reuse (docs/nvn/DEBUG.md #30). A draw's buffers are copied from guest memory into the upload
// ring when it is replayed; the same camera block, scene constants and vertex buffers were copied again for every
// draw that bound them (~130 KB per draw, 50-70 MB per frame). Within one submit guest memory only changes through
// inline uniform updates (UpdateUniformBuffer, which invalidates what it overlaps) and compute results (ranges a
// dispatch writes are read from their written copy, nvn_written.cpp, and invalidated here): a copy made once can
// serve every later draw of the submit that binds the same bytes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvn_draw_state.h"

namespace nx::nvn {
uint64_t hash_memory(const uint8_t* p, uint64_t size);  // nvn_sampler.cpp
}

namespace nx::nvn::replay {

namespace {

struct Entry {
    uint64_t size = 0, padded = 0;
    Upload upload;
};
// Flat open-addressed generation-stamped table: zero heap allocations per submit, O(1) dedup_reset().
struct DedupSlot {
    const uint8_t* p = nullptr;
    uint64_t generation = 0;
    Entry entry;
};
constexpr uint32_t kDedupSlots = 16384;
DedupSlot g_table[kDedupSlots];
std::vector<uint32_t> g_active;
uint64_t g_generation = 1;
uint64_t g_saved = 0, g_copied = 0;
uint64_t g_copied_kind[kUploadKinds] = {};
uint64_t g_copied_count[kUploadKinds] = {};

inline uint32_t dedup_hash(const uint8_t* p) {
    uint64_t x = uintptr_t(p);
    x = (x ^ (x >> 16)) * 0x9E3779B97F4A7C15ull;
    return uint32_t(x >> 32) & (kDedupSlots - 1);
}

DedupSlot* dedup_find(const uint8_t* p) {
    uint32_t idx = dedup_hash(p);
    for (uint32_t step = 0; step < 32; step++) {
        DedupSlot& s = g_table[(idx + step) & (kDedupSlots - 1)];
        if (s.generation != g_generation) return nullptr;
        if (s.p == p) return &s;
    }
    return nullptr;
}

void dedup_insert(const uint8_t* p, const Entry& e) {
    if (g_active.size() >= kDedupSlots / 2) return;
    uint32_t idx = dedup_hash(p);
    for (uint32_t step = 0; step < 32; step++) {
        uint32_t at = (idx + step) & (kDedupSlots - 1);
        DedupSlot& s = g_table[at];
        if (s.generation != g_generation) {
            s = {p, g_generation, e};
            g_active.push_back(at);
            return;
        }
        if (s.p == p) {
            s.entry = e;
            return;
        }
    }
}

// NX_UPLOAD_STATS: bytes copied per kind, and of those the bytes equal to the last copy of the same address and size.
struct KindStats {
    uint64_t copies = 0, bytes = 0, same = 0;
};
KindStats g_kind[kUploadKinds];
std::unordered_map<const uint8_t*, std::pair<uint64_t, uint64_t>> g_last_hash;  // address -> (size, hash)

bool upload_stats_on() {
    static const bool on = std::getenv("NX_UPLOAD_STATS") != nullptr;
    return on;
}

void count_copy(const uint8_t* p, uint64_t size) {
    KindStats& k = g_kind[g_upload_kind < kUploadKinds ? g_upload_kind : kUploadOther];
    k.copies++, k.bytes += size;
    const uint64_t h = hash_memory(p, size);
    auto& last = g_last_hash[p];
    if (last.first == size && last.second == h) k.same += size;
    last = {size, h};
    static int logged[kUploadKinds] = {};
    const uint64_t f = g_frame.load(std::memory_order_relaxed);
    if (f >= 1800 && size >= 16384 && g_upload_kind < kUploadKinds && logged[g_upload_kind] < 25) {
        static const char* names[kUploadKinds] = {"other", "vertex", "index", "block"};
        logged[g_upload_kind]++;
        log("nvn upload sample (f%llu) %s: p=%p size=%llu KB", (unsigned long long)f, names[g_upload_kind],
            (const void*)p, (unsigned long long)(size >> 10));
    }
}

}  // namespace

UploadKind g_upload_kind = kUploadOther;

Upload dedup_upload(const uint8_t* p, uint64_t size, uint64_t padded, uint64_t align) {
    if (!p || !size) {
        Upload u = upload_alloc(padded, align);
        std::memset(u.ptr, 0, padded);
        return u;
    }
    static const bool off = std::getenv("NX_NO_DEDUP") != nullptr;  // bisecting: a fresh copy every time
    DedupSlot* slot = off ? nullptr : dedup_find(p);
    const Entry* e = slot ? &slot->entry : nullptr;
    static const bool vert_tighten = !(std::getenv("NX_VERT_TIGHTEN") && std::getenv("NX_VERT_TIGHTEN")[0] == '0');
    if (e && ((vert_tighten && g_upload_kind == kUploadVertex) ? (e->size >= size && e->padded >= padded)
                                                               : (e->size == size && e->padded == padded)) &&
        e->upload.offset % align == 0) {
        g_saved += padded;
        return e->upload;
    }
    Upload u;
    if (g_upload_kind != kUploadOther && cache_upload(p, size, padded, align, u)) {  // nvn_buffer_cache.cpp
        if (!off) dedup_insert(p, {size, padded, u});
        return u;
    }
    u = upload_alloc(padded, align);
    std::memcpy(u.ptr, p, size);
    if (padded > size) std::memset(u.ptr + size, 0, padded - size);
    if (upload_stats_on()) count_copy(p, size);
    if (!off) dedup_insert(p, {size, padded, u});
    g_copied += padded;
    const int uk = g_upload_kind < kUploadKinds ? g_upload_kind : kUploadOther;
    g_copied_kind[uk] += padded;
    g_copied_count[uk]++;
    return u;
}

void dedup_reset() {
    g_active.clear();
    g_generation++;
}

void dedup_invalidate(const uint8_t* p, uint64_t size) {
    if (!p || !size || g_active.empty()) return;
    const uint8_t* pend = p + size;
    size_t kept = 0;
    for (uint32_t at : g_active) {
        DedupSlot& s = g_table[at];
        if (s.generation != g_generation) continue;
        if (s.p < pend && s.p + s.entry.size > p) {
            s.generation = 0;
            continue;
        }
        g_active[kept++] = at;
    }
    g_active.resize(kept);
}

// c[0], the NVN driver's constants, as far as shaders read them (docs/nvn/TRANSLATOR.md): buffer descriptors
// {u64 GPU address; u32 size} of what is bound, which compute shaders search to find the buffer an address falls in
// (they wrote garbage with a zero table), and the maximum point size.
std::array<uint8_t, 0x1000> driver_constants(ShaderStage stage, int st) {
    std::array<uint8_t, 0x1000> c0{};
    auto put = [&](uint32_t at, const Range& r) {
        if (at + 12 > c0.size()) return;
        std::memcpy(c0.data() + at, &r.address, 8);
        uint32_t size = uint32_t(std::min<uint64_t>(r.size, 0xFFFFFFFFu));
        std::memcpy(c0.data() + at + 8, &size, 4);
    };
    if (stage == ShaderStage::Compute) {
        for (int n = 0; n < 16; n++) put(0x210 + 0x10 * n, g_state.uniforms[st][n]);
        for (int n = 0; n < 16; n++) put(0x310 + 0x10 * n, g_state.storage[st][n]);
    } else {
        int hw = stage == ShaderStage::Fragment ? 4 : 0;  // Maxwell stage numbers: vertex 0, fragment 4
        for (int n = 0; n < 16; n++) put(0x110 + 0x100 * hw + 0x10 * n, g_state.storage[st][n]);
        float max_point = 64.0f;
        std::memcpy(c0.data() + 0x610, &max_point, 4);
    }
    return c0;
}

void dedup_live_log(uint64_t) {}

void dedup_log() {
    if (g_copied + g_saved)
        log("nvn: uploads copied %.1f MB (vtx %.1f/%llu, idx %.1f/%llu, blk %.1f/%llu, oth %.1f/%llu), reused %.1f MB",
            double(g_copied) / 1e6,
            double(g_copied_kind[kUploadVertex]) / 1e6, (unsigned long long)g_copied_count[kUploadVertex],
            double(g_copied_kind[kUploadIndex]) / 1e6, (unsigned long long)g_copied_count[kUploadIndex],
            double(g_copied_kind[kUploadBlock]) / 1e6, (unsigned long long)g_copied_count[kUploadBlock],
            double(g_copied_kind[kUploadOther]) / 1e6, (unsigned long long)g_copied_count[kUploadOther],
            double(g_saved) / 1e6);
    g_copied = g_saved = 0;
    for (int k = 0; k < kUploadKinds; k++) g_copied_kind[k] = g_copied_count[k] = 0;
    static const char* names[kUploadKinds] = {"other", "vertex", "index", "uniform/storage"};
    for (int k = 0; k < kUploadKinds; k++) {
        KindStats& s = g_kind[k];
        if (s.copies)
            log("nvn: uploads of %s: %llu copies, %.1f MB, %.0f%% the same as their last copy", names[k],
                (unsigned long long)s.copies, double(s.bytes) / 1e6, 100.0 * double(s.same) / double(s.bytes));
        s = {};
    }
}

}  // namespace nx::nvn::replay
