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
    set_default_env("NX_GPU_COMPUTE_BUFFERS", "1");
    set_default_env("NX_IMAGE_STORAGE", "0");
    set_default_env("NX_D24S8", "1");
    set_default_env("NX_OPTIMAL_LAYOUTS", "1");
    set_default_env("NX_DONT_CARE_FULLSCREEN", "1");
    set_default_env("NX_FP16_FS", "0");
    set_default_env("NX_REPLAY_THREAD", "1");
    set_default_env("NX_REPLAY_AHEAD", "2");
    set_default_env("NX_SYNC_SUBMIT", "0");
    set_default_env("NX_FRAMESKIP", "1");
    set_default_env("NX_FRAMESKIP_MAX", "1");
    set_default_env("NX_FRAMESKIP_THRESHOLD_MS", "2");
    set_default_env("NX_SKIP_COMPUTE_WARM", "0");
    set_default_env("NX_WB_MAX_KB", "768");
    set_default_env("NX_FULL_RENDER_AREA", "1");
    set_default_env("NX_PASS_BARRIER_NARROW", "1");
    set_default_env("NX_SUBMIT_CHUNK_DRAWS", "0");
    set_default_env("NX_PIPELINED", "4");
    set_default_env("NX_UPLOAD_RING_MB", "64");
    set_default_env("NX_GGST_PERF_INI", "1");
    set_default_env("NX_GGST_SCREEN_PCT", "85");
    set_default_env("NX_CAPTURE_SCALE", "0.5");

    // Inject UE4 mobile/low-spec CVars via UserEngine.ini + UserDeviceProfiles.ini + UserGameUserSettings.ini
    // (highest priority in UE4's FConfigCacheIni chain on Switch) to cut heavy post-processing (TAA, 14-pass Bloom,
    // DoF, SSAO, Fog, dynamic shadow maps), switch SceneColor to native 32-bit R11G11B10F (half bandwidth), reduce
    // BasePass ALU/LOD/TMU pressure, and run 3D scene at NX_GGST_SCREEN_PCT% while keeping crisp native 720p HUD/UI.
    // Set NX_GGST_PERF_INI=0 to restore stock Switch visuals.
    const char* perf_ini = std::getenv("NX_GGST_PERF_INI");
    if (perf_ini && perf_ini[0] == '1') {
        const char* pct_env = std::getenv("NX_GGST_SCREEN_PCT");
        const std::string pct = (pct_env && pct_env[0]) ? std::string(pct_env) : std::string("60");
        std::string engine_ini =
            "[SystemSettings]\n"
            "r.BloomQuality=0\n"
            "r.PostProcessAAQuality=0\n"
            "r.DefaultFeature.AntiAliasing=0\n"
            "r.DepthOfFieldQuality=0\n"
            "r.MotionBlurQuality=0\n"
            "r.LensFlareQuality=0\n"
            "r.SceneColorFringeQuality=0\n"
            "r.EyeAdaptationQuality=0\n"
            "r.FastBlurThreshold=0\n"
            "r.Tonemapper.Quality=0\n"
            "r.AmbientOcclusionLevels=0\n"
            "r.AmbientOcclusionRadiusScale=0\n"
            "r.ShadowQuality=1\n"
            "r.Shadow.MaxResolution=256\n"
            "r.Shadow.MaxCSMResolution=512\n"
            "r.Shadow.CSM.MaxCascades=1\n"
            "r.AllowLandscapeShadows=0\n"
            "r.TranslucencyVolumeBlur=0\n"
            "r.LightFunctionQuality=0\n"
            "r.CapsuleShadows=0\n"
            "r.ContactShadows=0\n"
            "r.AllowPointLightCubemapShadows=0\n"
            "r.Forward.LightGridPixelSize=128\n"
            "r.Fog=0\n"
            "r.VolumetricFog=0\n"
            "r.DetailMode=0\n"
            "r.RefractionQuality=0\n"
            "r.SeparateTranslucency=0\n"
            "r.TranslucencyLightingVolumeDim=16\n"
            "r.SSR.Quality=0\n"
            "r.SSS.Scale=0\n"
            "r.HZBOcclusion=0\n"
            "r.SceneColorFormat=3\n"
            "r.MaterialQualityLevel=1\n"
            "r.ViewDistanceScale=0.4\n"
            "r.SkeletalMeshLODBias=1\n"
            "r.ForceLOD=1\n"
            "r.StaticMeshLODDistanceScale=2.5\n"
            "r.MipMapLODBias=1\n"
            "r.EmitterSpawnRateScale=0.5\n"
            "fx.MaxCPUParticlesPerEmitter=20\n"
            "r.ParticleLODBias=2\n"
            "r.MaxAnisotropy=1\n"
            "r.Upscale.Quality=1\n"
            "r.Tonemapper.Sharpen=0.8\n"
            "r.DynamicRes.OperationMode=0\n"
            "r.ScreenPercentage=" + pct + "\n"
            "\n"
            "[/Script/Engine.RendererSettings]\n"
            "r.DefaultFeature.Bloom=False\n"
            "r.DefaultFeature.AmbientOcclusion=False\n"
            "r.DefaultFeature.AmbientOcclusionStaticFraction=False\n"
            "r.DefaultFeature.AutoExposure=False\n"
            "r.DefaultFeature.MotionBlur=False\n"
            "r.DefaultFeature.LensFlare=False\n"
            "r.DefaultFeature.AntiAliasing=0\n"
            "r.SeparateTranslucency=False\n";

        auto make_dp_section = [&](const char* name) {
            return std::string("[") + name + "]\n"
                "+CVars=r.BloomQuality=0\n"
                "+CVars=r.PostProcessAAQuality=0\n"
                "+CVars=r.DefaultFeature.AntiAliasing=0\n"
                "+CVars=r.DepthOfFieldQuality=0\n"
                "+CVars=r.MotionBlurQuality=0\n"
                "+CVars=r.LensFlareQuality=0\n"
                "+CVars=r.SceneColorFringeQuality=0\n"
                "+CVars=r.EyeAdaptationQuality=0\n"
                "+CVars=r.Tonemapper.Quality=0\n"
                "+CVars=r.AmbientOcclusionLevels=0\n"
                "+CVars=r.ShadowQuality=1\n"
                "+CVars=r.Shadow.MaxResolution=256\n"
                "+CVars=r.Shadow.MaxCSMResolution=512\n"
                "+CVars=r.Shadow.CSM.MaxCascades=1\n"
                "+CVars=r.AllowLandscapeShadows=0\n"
                "+CVars=r.TranslucencyVolumeBlur=0\n"
                "+CVars=r.LightFunctionQuality=0\n"
                "+CVars=r.CapsuleShadows=0\n"
                "+CVars=r.ContactShadows=0\n"
                "+CVars=r.Forward.LightGridPixelSize=128\n"
                "+CVars=r.Fog=0\n"
                "+CVars=r.RefractionQuality=0\n"
                "+CVars=r.SeparateTranslucency=0\n"
                "+CVars=r.SSR.Quality=0\n"
                "+CVars=r.SSS.Scale=0\n"
                "+CVars=r.HZBOcclusion=0\n"
                "+CVars=r.SceneColorFormat=3\n"
                "+CVars=r.MaterialQualityLevel=1\n"
                "+CVars=r.DetailMode=0\n"
                "+CVars=r.ViewDistanceScale=0.4\n"
                "+CVars=r.SkeletalMeshLODBias=1\n"
                "+CVars=r.ForceLOD=1\n"
                "+CVars=r.StaticMeshLODDistanceScale=2.5\n"
                "+CVars=r.MipMapLODBias=1\n"
                "+CVars=r.MaxAnisotropy=1\n"
                "+CVars=r.Upscale.Quality=1\n"
                "+CVars=r.Tonemapper.Sharpen=0.8\n"
                "+CVars=r.DynamicRes.OperationMode=0\n"
                "+CVars=r.ScreenPercentage=" + pct + "\n\n";
        };
        std::string dp_ini = make_dp_section("Switch DeviceProfile") +
                             make_dp_section("SwitchHandheld DeviceProfile") +
                             make_dp_section("SwitchConsole DeviceProfile");

        std::string gus_ini =
            "[ScalabilityGroups]\n"
            "sg.ResolutionQuality=" + pct + ".000000\n"
            "sg.ViewDistanceQuality=0\n"
            "sg.AntiAliasingQuality=0\n"
            "sg.ShadowQuality=1\n"
            "sg.PostProcessQuality=0\n"
            "sg.TextureQuality=1\n"
            "sg.EffectsQuality=1\n"
            "sg.FoliageQuality=0\n"
            "sg.ShadingQuality=1\n";

        add_virtual_file("RED/Config/UserEngine.ini", engine_ini);
        add_virtual_file("RED/Config/UserDeviceProfiles.ini", dp_ini);
        add_virtual_file("RED/Config/UserGameUserSettings.ini", gus_ini);
        log("ggst: injected low-spec 60fps UE4 config (ScreenPercentage=%s, R11G11B10F, LOD1)", pct.c_str());
    }
}

void game::renderer_start() {}
void game::first_frame() {}

}  // namespace nx
