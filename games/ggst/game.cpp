// Guilty Gear -Strive- Nintendo Switch Edition (0100AB401F136000):
// Unreal Engine 4 (RED.uproject) on nn::gfx over NVN; Compressed RomFS (pakchunk0-Switch.pak with encrypted index);
// shaders translated on-demand via libspirvharness.so and cached under <data_root>/spirv/; films via nn::movie.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <nx/game.h>
#include <nx/runtime.h>

#include "platform.h"

namespace nx {

const game::Info game::kInfo = {"ggst", "Guilty Gear Strive", 0x0100AB401F136000ull, "io.github.ggstrecomp",
                                "private/ggst", 0x5000000 /* main.npdm: 80 MiB system resource */};

namespace {

void glslc_fail(CPU& c) {
    log("ggst: %s called: run-time shader compilation is not supported", hle_current_name());
    c.x[0] = 0;
}

void noop_zero(CPU& c) { c.x[0] = 0; }

// EOS SDK is offline / NRO-skipped; return EOS_NotConfigured (20) rather than EOS_Success (0) from EOS_Initialize.
void eos_not_configured(CPU& c) { c.x[0] = 20; }
void eos_true(CPU& c) { c.x[0] = 1; }
void eos_result_str(CPU& c) {
    static char kMsg[] = "EOS_NotConfigured";
    c.x[0] = reinterpret_cast<uint64_t>(kMsg);
}

struct DummySharedReferencer {
    uint64_t vtable;
    int32_t shared_count;
    int32_t weak_count;
};

uint64_t g_orig_net_mgr_ctor = 0;
uint64_t g_dummy_sock_vtable[64] = {};
uint64_t g_dummy_sock_obj = 0;
uint64_t g_dummy_oss_vtable[64] = {};
uint64_t g_dummy_oss_obj = 0;
uint64_t g_dummy_oss_sret_thunk = 0;
uint64_t g_dummy_oss_scalar_thunk = 0;
DummySharedReferencer g_dummy_ref = {0, 0x10000000, 0x10000000};
alignas(16) uint8_t g_dummy_ifaces[8][8192] = {};
uint64_t g_dummy_iface_lrs[8] = {};

void dummy_sock_sub_op(CPU& c) {
    static int logged = 0;
    if (logged < 16) {
        logged++;
        log("ggst: dummy ISocketSubsystem vcall (lr=main+%llx)",
            (unsigned long long)(c.x[30] >= kModuleBase ? c.x[30] - kModuleBase : c.x[30]));
    }
    c.x[0] = 0;
}

void dummy_oss_sret_null(CPU& c) {
    static int logged = 0;
    uint64_t lr = c.x[30];
    if (logged < 16) {
        logged++;
        log("ggst: dummy IOnlineSubsystem sret vcall (lr=main+%llx, x8=%llx)",
            (unsigned long long)(lr >= kModuleBase ? lr - kModuleBase : lr),
            (unsigned long long)c.x[8]);
    }
    uint64_t vtbl = reinterpret_cast<uint64_t>(g_dummy_oss_vtable);
    if (c.x[8] && c.x[8] != vtbl && c.x[8] != g_dummy_oss_sret_thunk) {
        int slot = 7;
        for (int i = 0; i < 8; i++) {
            if (g_dummy_iface_lrs[i] == lr || g_dummy_iface_lrs[i] == 0) {
                g_dummy_iface_lrs[i] = lr;
                slot = i;
                break;
            }
        }
        uint64_t iface_ptr = reinterpret_cast<uint64_t>(g_dummy_ifaces[slot]);
        st<uint64_t>(iface_ptr, reinterpret_cast<uint64_t>(g_dummy_sock_vtable));
        st<uint64_t>(c.x[8], iface_ptr);
        st<uint64_t>(c.x[8] + 8, reinterpret_cast<uint64_t>(&g_dummy_ref));
    }
    c.x[0] = 0;
}

void dummy_oss_scalar_op(CPU& c) {
    static int logged = 0;
    if (logged < 16) {
        logged++;
        log("ggst: dummy IOnlineSubsystem scalar vcall (lr=main+%llx, x8=%llx)",
            (unsigned long long)(c.x[30] >= kModuleBase ? c.x[30] - kModuleBase : c.x[30]),
            (unsigned long long)c.x[8]);
    }
    if (c.x[8] >= c.x[31] && c.x[8] < c.x[31] + 0x4000) {
        st<uint64_t>(c.x[8], 0);
        st<uint64_t>(c.x[8] + 8, 0);
    }
    c.x[0] = 0;
}

void wrap_net_mgr_ctor(CPU& c) {
    if (c.x[1] == 0 || c.x[2] == 0) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            log("ggst: substituting dummy subsystems for null EOS args (x1=%llx x2=%llx)",
                (unsigned long long)c.x[1], (unsigned long long)c.x[2]);
        }
        if (c.x[1] == 0) c.x[1] = reinterpret_cast<uint64_t>(&g_dummy_oss_obj);
        if (c.x[2] == 0) c.x[2] = reinterpret_cast<uint64_t>(&g_dummy_sock_obj);
    }
    if (g_orig_net_mgr_ctor) call(c, g_orig_net_mgr_ctor);
}

// Copy every fputs line into the log (assertion messages), then forward to the real one.
void fputs_logged(CPU& c) {
    static const uint64_t real = find_symbol("fputs");
    const char* s = reinterpret_cast<const char*>(c.x[0]);
    if (s) {
        std::string line(s, strnlen(s, 1024));
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        log("[guest fputs] %s", line.c_str());
    }
    if (real) call(c, real);
    else c.x[0] = 0;
}

// Disable nn::mem::StandardAllocator's thread-local heap cache to avoid cross-thread TlsHeapCache corruption.
void std_alloc_init(CPU& c) {
    static const uint64_t real = find_symbol("_ZN2nn3mem17StandardAllocator10InitializeEPvmb");
    c.x[3] = 0;
    if (real) call(c, real);
}

void set_default_env(const char* name, const char* value) {
#if defined(_WIN32)
    if (!std::getenv(name)) _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

}  // namespace

NX_HLE("fputs", fputs_logged);
NX_HLE("_ZN2nn3mem17StandardAllocator10InitializeEPvmb", std_alloc_init);

NX_HLE("glslcInitialize", glslc_fail);
NX_HLE("glslcCompile", glslc_fail);
NX_HLE("glslcCompilePreSpecialized", glslc_fail);
NX_HLE("glslcCompileSpecialized", glslc_fail);
NX_HLE("glslcFinalize", noop_zero);
NX_HLE("glslcSetAllocator", noop_zero);
NX_HLE("glslcGetDefaultOptions", noop_zero);
NX_HLE("glslcGetVersion", noop_zero);

// Zstd tracing hooks invoked by UE4 during pak decompression: silence so missing_stub does not spam the log.
NX_HLE("ZSTD_trace_compress_begin", noop_zero);
NX_HLE("ZSTD_trace_compress_end", noop_zero);
NX_HLE("ZSTD_trace_decompress_begin", noop_zero);
NX_HLE("ZSTD_trace_decompress_end", noop_zero);

NX_HLE("EOS_Initialize", eos_not_configured);
NX_HLE("EOS_Shutdown", eos_not_configured);
NX_HLE("EOS_Platform_Create", noop_zero);
NX_HLE("EOS_EResult_ToString", eos_result_str);
NX_HLE("EOS_EResult_IsOperationComplete", eos_true);

void game::after_init() {
    if (ld<uint32_t>(kModuleBase + 0xc0d4e8) == 0xd102c3ffu &&
        ld<uint32_t>(kModuleBase + 0xc0d4ec) == 0xa9057bfdu &&
        ld<uint32_t>(kModuleBase + 0xc0d6a8) == 0x9400980cu &&
        ld<uint32_t>(kModuleBase + 0xc0d6b8) == 0x94009808u) {
        uint64_t sock_thunk = hle_address_or("ggst_dummy_sock_sub_op", dummy_sock_sub_op);
        for (auto& e : g_dummy_sock_vtable) e = sock_thunk;
        g_dummy_sock_obj = reinterpret_cast<uint64_t>(g_dummy_sock_vtable);
        g_dummy_ref.vtable = reinterpret_cast<uint64_t>(g_dummy_sock_vtable);
        g_dummy_oss_sret_thunk = hle_address_or("ggst_dummy_oss_sret_null", dummy_oss_sret_null);
        g_dummy_oss_scalar_thunk = hle_address_or("ggst_dummy_oss_scalar_op", dummy_oss_scalar_op);
        for (int i = 0; i < 64; i++) {
            g_dummy_oss_vtable[i] = (i >= 4 && i <= 32) ? g_dummy_oss_sret_thunk : g_dummy_oss_scalar_thunk;
        }
        g_dummy_oss_obj = reinterpret_cast<uint64_t>(g_dummy_oss_vtable);
        g_orig_net_mgr_ctor = hook_function(kModuleBase + 0xc0d4e8, wrap_net_mgr_ctor);
    }
    set_default_env("NX_JIT_SHADERS", "1");
    set_default_env("NX_ORIGIN_MODE", "0");
    set_default_env("NX_BUFFER_CACHE", "1");
    set_default_env("NX_REPLAY_THREAD", "1");
    set_default_env("NX_FRAMESKIP", "1");
    set_default_env("NX_FRAMESKIP_MAX", "1");
    set_default_env("NX_SKIP_COMPUTE_WARM", "1");
    set_default_env("NX_WB_MAX_KB", "768");
    set_default_env("NX_FULL_RENDER_AREA", "1");
    set_default_env("NX_PASS_BARRIER_NARROW", "1");
    set_default_env("NX_SUBMIT_CHUNK_DRAWS", "150");
    set_default_env("NX_PIPELINED", "6");
    set_default_env("NX_UPLOAD_RING_MB", "128");
}

void game::renderer_start() {}
void game::first_frame() {}

}  // namespace nx
