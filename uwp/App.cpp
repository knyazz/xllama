// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#ifdef XLLAMA_UWP

// clang-format off
// pch.h must be first: it includes <unknwn.h> before WinRT headers (COM IUnknown guard).
#include "pch.h"
#include "App.h"
#include "xllama/api_delete.h"
#include "xllama/personalize.h"
#include "MainPage.h"
#include "inference-bridge.h"
#include "mic-capture.h"
#include "xllama/compute_admission.h"
#include "model-downloader.h"
#include "xllama/transient_job.h"
#include "xllama/platform.h"
#include "xllama/capture_probe.h"
#include "native_capture.h"
#include <roapi.h> // RoInitialize — WinRT MTA (see wWinMain)
#ifndef XLLAMA_STORE_SKU
#include "api-server.h"
#ifdef XLLAMA_USE_LLAMA
#include "llama.h"
#include "xllama/moe_expert_stream.h"
#include "../src/bridge/llama_gpu.h"
#endif
#include "xllama/benchmark_identity.h"
#include "xllama/app_settings.h"
#include "xllama/d3d12_fault_probe.h"
#include "xllama/local_knob.h"
#include "xllama/d3d12_queue_probe.h"
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Security.Cryptography.h>
#include <winrt/Windows.Security.Cryptography.Core.h>
#include <chrono>
#include <vector>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <system_error>
#endif
// clang-format on

    #include <thread>
    #include <utility>

    #ifndef XLLAMA_STORE_SKU
// Defined in the headless section below; also used by the in-process
// diffusion experiment in App::OnLaunched.
static std::wstring flag_path_if_present(const wchar_t* name);
// The operator-declared hardware a probe flag holds (#1022), read before the
// flag is consumed. An unreadable or invalid flag gives "": the rows then say
// xbox-unknown (declared_benchmark_host).
static std::string read_flag_hardware(const std::wstring& path) {
    std::ifstream flag(std::filesystem::path(path), std::ios::binary);
    return ::xllama::read_benchmark_hardware_flag(flag);
}
    #endif

using namespace winrt;
using namespace winrt::Windows::ApplicationModel::Activation;
using namespace winrt::Windows::UI::Xaml;
using namespace winrt::Windows::Storage;

namespace winrt::xllama::implementation {

// ---------------------------------------------------------------------------
// File logger: writes to LocalFolder/xllama.log + OutputDebugString
// ---------------------------------------------------------------------------
FILE* g_log_fp = nullptr;

static void log_init() {
    try {
        auto folder = ApplicationData::Current().LocalFolder();
        std::wstring wpath(folder.Path().c_str());
        wpath += L"\\xllama.log";
        g_log_fp = _wfopen(wpath.c_str(), L"a");
    } catch (...) {
    }
}

// Prefix every entry with HH:MM:SS.mmm for post-mortem correlation.
static void log_write(const char* msg) {
    SYSTEMTIME st = {};
    GetSystemTime(&st);
    char ts[20];
    snprintf(ts, sizeof(ts), "%02u:%02u:%02u.%03u ", st.wHour, st.wMinute, st.wSecond,
             st.wMilliseconds);
    OutputDebugStringA(ts);
    OutputDebugStringA(msg);
    if (g_log_fp) {
        fputs(ts, g_log_fp);
        fputs(msg, g_log_fp);
        fflush(g_log_fp);
    }
}

    #ifndef XLLAMA_STORE_SKU
// ---------------------------------------------------------------------------
// Can the app record its own output?
//
// The demo pipeline reconstructs a video from Device Portal screenshots at 1 Hz
// (scripts/capture-demo-video.sh) — a slideshow, not a recording.
// AppRecordingManager is the alternative, and the argument for it is not
// smoothness: it hands frames to the SoC video encoder, whereas any software
// encoder inside this process would steal CPU from the very inference the demo
// exists to show — on a machine with ~6 usable cores and a livelock at 7-8
// (docs/uwp-constraints.md).
//
// MEASURED, 2026-07-30, console on 1.5.2.x Dev Mode:
//
//   [caprec] AppRecordingManager absent (Desktop contract not on this device)
//            GraphicsCaptureSession present=1
//
// So AppRecordingManager is not an option here at all, and the reason is the
// one the guard exists for: it lives in the Desktop extension contract, and
// AppxManifest.xml declaring the Windows.Desktop device family does not make
// that contract present on a given device. Reading CanRecord and its reason
// flags would need a Desktop Extension SDK reference in the vcxproj; one was
// added and then removed, because a projection for a type that is absent buys
// nothing. See the comment where that reference used to be.
//
// GraphicsCaptureSession IS present, which keeps self-capture open by a
// different route — one that would encode in-process rather than on the SoC
// video encoder, so the CPU-cost argument above applies to it and it needs its
// own measurement before anyone builds on it (#214).
//
// The probe stays because the answer is a property of the OS, not of this
// build: a GameOS update could make either line flip, and a demo pipeline
// planned around a stills slideshow should find that out from a log line rather
// than from someone guessing again.
//
// A structured runtime-presence probe lives in capture_probe.cpp
// (include/xllama/capture_probe.h). It does not activate a session or request
// consent; capture viability still requires a measured frame-pool and encoder.
// See docs/uwp-constraints.md §10b.1.
// ---------------------------------------------------------------------------
static void log_app_recording_probe() {
    using winrt::Windows::Foundation::Metadata::ApiInformation;

    char buf[256];
    try {
        snprintf(
            buf, sizeof(buf),
            "[caprec] AppRecordingManager present=%d"
            " GraphicsCaptureSession present=%d\n",
            ApiInformation::IsTypePresent(L"Windows.Media.AppRecording.AppRecordingManager") ? 1
                                                                                             : 0,
            ApiInformation::IsTypePresent(L"Windows.Graphics.Capture.GraphicsCaptureSession") ? 1
                                                                                              : 0);
        log_write(buf);
    } catch (winrt::hresult_error const& e) {
        snprintf(buf, sizeof(buf), "[caprec] hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
    } catch (...) {
        log_write("[caprec] unknown exception\n");
    }
}

// ---------------------------------------------------------------------------
// Capacity and free space of the volume that holds LocalState.
//
// Models are written there, and on the console it is not the volume that the
// Dev Home storage allocation sizes: Device Portal reports DevelopmentFiles on
// D:, while LocalState resolves under Q:. A download that fails with "not
// enough space on the disk" is about this volume, so the boot log states it.
// ---------------------------------------------------------------------------
static void log_storage_probe() {
    char buf[256];
    try {
        const std::wstring local = ApplicationData::Current().LocalFolder().Path().c_str();
        std::error_code ec;
        const std::filesystem::space_info si = std::filesystem::space(local, ec);
        if (ec) {
            snprintf(buf, sizeof(buf), "[storage] LocalState volume: space query failed (%d)\n",
                     ec.value());
        } else {
            const unsigned long long mb = 1024ull * 1024ull;
            snprintf(buf, sizeof(buf),
                     "[storage] LocalState volume=%c: capacity_mb=%llu free_mb=%llu"
                     " available_mb=%llu\n",
                     local.empty() ? '?' : static_cast<char>(local[0]),
                     static_cast<unsigned long long>(si.capacity / mb),
                     static_cast<unsigned long long>(si.free / mb),
                     static_cast<unsigned long long>(si.available / mb));
        }
        log_write(buf);
    } catch (...) {
        log_write("[storage] LocalState volume: probe threw\n");
    }
}

// ---------------------------------------------------------------------------
// Resource allotment probe (#457). An Xbox title designated as an App gets a
// share of 2 to 4 cores; designated as a Game it gets exclusive cores, and
// only while it is in the foreground with focus. A 2.4x slower Series X run
// with the App designation is the reason this line exists: it states what the
// process was actually given. The expanded-resources entry points are looked
// up at run time, so a system without them reports "unavailable".
// ---------------------------------------------------------------------------
static void log_resource_probe() {
    char buf[256];
    try {
        int expanded = -1;
        long exclusive = -1;
        if (HMODULE m = LoadLibraryExW(L"api-ms-win-gaming-expandedresources-l1-1-0.dll", nullptr,
                                       LOAD_LIBRARY_SEARCH_SYSTEM32)) {
            using HasFn = HRESULT(WINAPI*)(BOOL*);
            using CountFn = HRESULT(WINAPI*)(ULONG*);
            if (auto has = reinterpret_cast<HasFn>(GetProcAddress(m, "HasExpandedResources"))) {
                BOOL v = FALSE;
                if (SUCCEEDED(has(&v)))
                    expanded = v ? 1 : 0;
            }
            if (auto count = reinterpret_cast<CountFn>(
                    GetProcAddress(m, "GetExpandedResourceExclusiveCpuCount"))) {
                ULONG n = 0;
                if (SUCCEEDED(count(&n)))
                    exclusive = static_cast<long>(n);
            }
        }
        const unsigned long long limit_mb = ::xllama::app_memory_limit_mb();
        char exp_text[16] = "unavailable";
        char excl_text[16] = "unavailable";
        if (expanded >= 0)
            snprintf(exp_text, sizeof(exp_text), "%d", expanded);
        if (exclusive >= 0)
            snprintf(excl_text, sizeof(excl_text), "%ld", exclusive);
        snprintf(buf, sizeof(buf),
                 "[resources] expanded=%s exclusive_cpus=%s logical_cpus=%u"
                 " app_memory_limit_mb=%llu\n",
                 exp_text, excl_text, std::thread::hardware_concurrency(), limit_mb);
        log_write(buf);
    } catch (...) {
        log_write("[resources] probe threw\n");
    }
}

// ---------------------------------------------------------------------------
// Is the audio-capture API surface even here? (Phase 16 WS-F, card H16.6)
//
// Separate from [caprec] on purpose. That probe answers "can the app record its
// own output"; this one answers "can the app hear the room", and they have
// different answers, different manifest costs and different consumers. Sharing
// a tag would make both log lines ambiguous to whoever greps for one of them.
//
// This is free — two IsTypePresent calls — and it is deliberately NOT the
// answer to WS-F. AudioGraph and MediaCapture are Universal contract types, so
// they are expected present even where capture is refused; §10b already records
// the same trap for GraphicsCaptureSession, which is present and unusable. The
// verdict comes from run_mic_probe's real 3-second capture. This line exists so
// that a future GameOS update removing the surface entirely is visible in an
// ordinary boot log rather than only in a probe nobody reran.
// ---------------------------------------------------------------------------
static void log_microphone_probe() {
    using winrt::Windows::Foundation::Metadata::ApiInformation;

    char buf[256];
    try {
        snprintf(buf, sizeof(buf),
                 "[mic] AudioGraph present=%d MediaCapture present=%d"
                 " (presence is not permission — see uwp-constraints.md)\n",
                 ApiInformation::IsTypePresent(L"Windows.Media.Audio.AudioGraph") ? 1 : 0,
                 ApiInformation::IsTypePresent(L"Windows.Media.Capture.MediaCapture") ? 1 : 0);
        log_write(buf);
    } catch (winrt::hresult_error const& e) {
        snprintf(buf, sizeof(buf), "[mic] hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
    } catch (...) {
        log_write("[mic] unknown exception\n");
    }
}
    #endif

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

App::App() {
    log_init();
    log_write("[xllama] App::App()\n");

    // Xbox UX: disable mouse cursor mode, force dark theme
    RequiresPointerMode(ApplicationRequiresPointerMode::WhenRequested);
    RequestedTheme(ApplicationTheme::Dark);

    // Reveal focus highlight (Xbox only)
    if (winrt::Windows::System::Profile::AnalyticsInfo::VersionInfo().DeviceFamily() ==
        L"Windows.Xbox") {
        FocusVisualKind(winrt::Windows::UI::Xaml::FocusVisualKind::Reveal);
    }

    // Sound effects (controller focus/click cues)
    ElementSoundPlayer::State(ElementSoundPlayerState::On);

    // Catch unhandled exceptions in the XAML framework
    UnhandledException([](winrt::Windows::Foundation::IInspectable const&,
                          winrt::Windows::UI::Xaml::UnhandledExceptionEventArgs const& e) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[xllama] UnhandledException: 0x%08X\n",
                 static_cast<unsigned>(e.Exception().value));
        if (g_log_fp) {
            fputs(buf, g_log_fp);
            fflush(g_log_fp);
        }
        OutputDebugStringA(buf);
        e.Handled(false); // let it propagate
    });

    log_write("[xllama] App::App() complete\n");
}

void App::OnLaunched(LaunchActivatedEventArgs const&) {
    log_write("[xllama] App::OnLaunched\n");

    try {
        // TV-safe area, once. By default (UseVisible) the Xbox shell already
        // keeps the page out of the TV-unsafe border, and BuildUI adds the
        // same 48/27 epx margin again: the store screenshots put the content
        // 96 epx from the sides and 54 epx from the top and bottom, a fifth of
        // the width spent on two borders. With UseCoreWindow the page spans
        // the screen and BuildUI's margin alone keeps text and controls inside
        // the safe area. Open ComboBoxes and context menus stay inside it on
        // their own (Designing for Xbox and TV, "Core window bounds").
        if (winrt::Windows::System::Profile::AnalyticsInfo::VersionInfo().DeviceFamily() ==
            L"Windows.Xbox") {
            namespace VM = winrt::Windows::UI::ViewManagement;
            const bool core_window = VM::ApplicationView::GetForCurrentView().SetDesiredBoundsMode(
                VM::ApplicationViewBoundsMode::UseCoreWindow);
            log_write(core_window ? "[xllama] bounds mode: UseCoreWindow\n"
                                  : "[xllama] bounds mode: UseCoreWindow refused\n");
        }
        if (!m_controller) {
            const auto root =
                winrt::Windows::Storage::ApplicationData::Current().LocalFolder().Path();
            std::string recovery_error;
            if (!::xllama::recover_trained_storage(std::filesystem::path(root.c_str()),
                                                   &recovery_error))
                ::xllama::log_output("[xllama] trained model recovery: " + recovery_error);
            recovery_error.clear();
            if (!::xllama::recover_downloaded_models(std::filesystem::path(root.c_str()),
                                                     &recovery_error))
                ::xllama::log_output("[xllama] downloaded model recovery: " + recovery_error);
            log_write("[xllama] building MainPageController\n");
            m_controller = std::make_shared<::xllama::MainPageController>();
            log_write("[xllama] MainPageController built\n");
            m_controller->Init();
            log_write("[xllama] MainPageController init done\n");
        }
        Window::Current().Content(m_controller->Root());
        log_write("[xllama] Window.Content set\n");
        Window::Current().Activate();
        log_write("[xllama] Window activated\n");

    #ifndef XLLAMA_STORE_SKU
        // After Activate(), so that if the Desktop contract ever appears the
        // status flags this could then read are answered against a live window
        // rather than an inactive one.
        log_app_recording_probe();
        log_microphone_probe();
        log_storage_probe();
        log_resource_probe();
        // GraphicsCapture runtime-presence probe — writes [gcprobe] line.
        // See include/xllama/capture_probe.h and docs/uwp-constraints.md §10b.1.
        ::xllama::probe_graphics_capture();

        auto native_capture_flag = flag_path_if_present(L"native-capture.flag");
        if (!native_capture_flag.empty()) {
            _wremove(native_capture_flag.c_str());
            ::xllama::start_native_capture(m_controller->Root());
        }

        // §7 experiment: the 887A0036 device conflict was measured with ORT
        // GenAI's Agility-factory device; diffuse.cpp uses plain ORT DML, whose
        // device may coexist with the compositor device the line above just
        // created. diffuse-inproc.flag runs the diffusion pipeline on a
        // background MTA thread INSIDE the XAML process to test exactly that.
        // Consumed before the run, same semantics as the headless flags.
        // Store SKU: research flags omitted (docs/release-readiness.md).
        std::wstring inproc = flag_path_if_present(L"diffuse-inproc.flag");
        if (!inproc.empty()) {
            _wremove(inproc.c_str());
            auto compute_permit = ::xllama::try_acquire_compute_job();
            if (!compute_permit) {
                log_write("[xllama] diffuse-inproc skipped: another compute job is active\n");
            } else {
                log_write("[xllama] diffuse-inproc.flag detected -> in-process diffusion "
                          "(compositor alive)\n");
                std::thread([permit = std::move(compute_permit)] {
                    (void)permit;
                    winrt::init_apartment(); // MTA: run_diffuse uses ApplicationData
                    // Same residency rule as the Image dialog and the API (#548).
                    if (::xllama::make_room_for_transient_job(
                            ::xllama::session_hub(),
                            ::xllama::CatalogueHeadroomMb(::xllama::bridge::diffusion_model_id()),
                            ::xllama::working_set_mb(), ::xllama::app_memory_limit_mb()))
                        log_write("[xllama] diffuse-inproc: released the resident chat model\n");
                    ::xllama::bridge::run_diffuse();
                    ::xllama::log_output(
                        "[xllama] diffuse-inproc: run returned (result/error above; "
                        "XAML window still up)\n");
                }).detach();
            }
        }

        // D1d (docs/gguf-gpu-decode.md): the same probe with the compositor's
        // D3D12 device alive — chat and the LAN API live in this process.
        std::wstring gpustep_inproc = flag_path_if_present(L"gpustep-inproc.flag");
        if (!gpustep_inproc.empty()) {
            const std::string hardware = read_flag_hardware(gpustep_inproc);
            _wremove(gpustep_inproc.c_str());
            auto compute_permit = ::xllama::try_acquire_compute_job();
            if (!compute_permit) {
                log_write("[xllama] gpustep-inproc skipped: another compute job is active\n");
            } else {
                log_write(
                    "[xllama] gpustep-inproc.flag detected -> D1 probe in the XAML process\n");
                std::thread([permit = std::move(compute_permit), hardware] {
                    (void)permit;
                    winrt::init_apartment(); // MTA: resolve_local_path uses ApplicationData
                    ::xllama::bridge::run_gpustep(/*inproc=*/true, hardware);
                }).detach();
            }
        }

        // Microphone consent asked from this window (#1067): a headless probe
        // cannot raise the system prompt.
        ::xllama::bridge::start_mic_consent_if_requested();

        // LAN HTTP endpoint (OpenAI-compat), opt-in and default OFF: started
        // only when LocalState\api.flag exists. The flag is NOT consumed — the
        // server is persistent and coexists with the live XAML chat UI, unlike
        // the headless bench/diffuse flags. Runs on a detached MTA thread; the
        // Settings UI may later stop or rebind the listener. See api-server.cpp.
        const bool start_persisted_api = !flag_path_if_present(L"api.flag").empty();
        if (start_persisted_api) {
            log_write("[xllama] api.flag detected -> starting LAN HTTP endpoint\n");
            auto controller = m_controller;
            std::thread([controller] {
                winrt::init_apartment(); // MTA: WinRT sockets + ApplicationData
                ::xllama::api::run_server();
                // Preserve lifecycle ordering: an autopilot set_api action must
                // run after the persisted listener has finished binding.
                if (controller)
                    controller->StartAutopilotIfRequested();
            }).detach();
        } else if (m_controller) {
            m_controller->StartAutopilotIfRequested();
        }
    #else
        if (m_controller)
            m_controller->StartAutopilotIfRequested();
    #endif
    } catch (winrt::hresult_error const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] OnLaunched hresult 0x%08X: %ls\n",
                 static_cast<unsigned>(e.code().value), e.message().c_str());
        log_write(buf);
        throw;
    } catch (std::exception const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] OnLaunched std::exception: %s\n", e.what());
        log_write(buf);
        throw;
    } catch (...) {
        log_write("[xllama] OnLaunched unknown exception\n");
        throw;
    }
}

} // namespace winrt::xllama::implementation

    #ifndef XLLAMA_STORE_SKU
// ---------------------------------------------------------------------------
// Headless bench mode — no XAML, no compositor D3D12 device
//
// The XAML compositor (D3D11on12 on Xbox) creates a process-wide D3D12 device
// at Window.Activate(), before any OgaCreateModel. ORT GenAI's DML EP then
// creates its own device through the Agility SDK device factory
// (dml_helpers.cpp: CreateDeviceFactory(614) + factory->CreateDevice), which
// collides with the compositor's in-box-runtime device and throws 887A0036
// DXGI_ERROR_ALREADY_EXISTS. Running the bench without XAML leaves the process
// D3D12-clean so the DML EP can initialise.
//
// Entire headless path is Dev Mode / research only (not compiled into Store SKU).
// ---------------------------------------------------------------------------

// Returns the wide path of LocalFolder\<name> if it exists, empty otherwise.
// Requires an initialised COM apartment (ApplicationData). Any exception =>
// empty => normal interactive path.
static std::wstring flag_path_if_present(const wchar_t* name) {
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        std::wstring flag = std::wstring(folder.Path().c_str()) + L"\\" + name;
        DWORD attr = GetFileAttributesW(flag.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY))
            return flag;
    } catch (...) {
    }
    return {};
}

        #ifdef XLLAMA_USE_LLAMA
            #ifdef XLLAMA_USE_LLAMA
static void run_inkling_test(std::string& body, int task) {
    using namespace std::chrono;
    auto record = [&](const std::string& key, uint64_t value) {
        body += key + "=" + std::to_string(value) + "\r\n";
    };
    record("limit_mib", ::xllama::app_memory_limit_mb());
    if (::xllama::app_memory_limit_mb() < 5000 || (task < 1 || task > 8))
        return;
    const auto model_path =
        std::filesystem::path(ApplicationData::Current().LocalFolder().Path().c_str()) / L"models" /
        L"inkling2-mini-iq1s" / L"Inkling-2-Mini-UD-IQ1_S.gguf";
    if (std::filesystem::file_size(model_path) != 7764293056ull)
        return;
    const auto path = model_path.u8string();
    auto begin = steady_clock::now();
    auto elapsed = [&]() {
        return duration_cast<microseconds>(steady_clock::now() - begin).count();
    };
    const auto cache_mib = (task == 5 || task == 8) ? 2240ULL : 2560ULL;
    record("cache_mib", cache_mib);
    bool ahead = ::xllama::read_local_int("inkling-ahead.txt", 0) == 1;
    record("ahead", ahead);
    auto stream = ::xllama::MoeExpertStream::open(path, {0, cache_mib << 20, ahead});
    const auto& plan = stream->plan();
    record("reserved_bytes", plan.cache_bytes);
    record("routed_bytes", plan.routed_bytes);
    if (plan.routed_tensors != 48 || plan.routed_bytes != 6529351680ull ||
        plan.arch != "inkling2_loop")
        return;
    llama_backend_init();
    struct Shutdown {
        ~Shutdown() {
            llama_backend_free();
        }
    } shutdown;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.tensor_buft_overrides = stream->tensor_overrides();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model)
        return;
    stream->check_bound();
    record("load_us", elapsed());
    record("after_load_mib", ::xllama::working_set_mb());
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = task <= 2 ? 64 : 64u << ((task - 3) % 3);
    record("ubatch", cp.n_ubatch);
    cp.n_threads = 5;
    cp.n_threads_batch = 5;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx)
        return;
    auto vocab = llama_model_get_vocab(model.get());
    const std::string prompt =
        task >= 3
            ? std::string("<|message_system|><|content_text|>Thinking effort level: 0\nYou are a "
                          "helpful AI assistant.<|end_message|><|message_user|><|content_text|>") +
                  (task <= 5
                       ? u8"Прочитай budget.py и создай только test_budget.py на unittest. Проверь "
                         u8"контракт admit, в том числе пограничные значения и ошибочные "
                         u8"аргументы. Не копируй формулу в тесты.  Верни только код файла в одном "
                         u8"блоке Python, максимум 25 строк. Без комментариев, объяснений и "
                         u8"docstring. Проверки я запущу сам.\nbudget.py\ndef admit(context, used, "
                         u8"reply):\n    \"\"\"All arguments are integers. Reject nonpositive "
                         u8"context or reply,\n    negative usage or overflow. Exact fits are "
                         u8"allowed.\"\"\"\n    return context > 0 and used >= 0 and reply > 0 and "
                         u8"used + reply <= context"
                       : u8"Реализуй fastest в report.py. Вход — одноразовый итератор строк "
                         u8"csv.DictReader из performance.csv. Для каждого tokens выбери "
                         u8"минимальный prefill среди строк с columns=8 и runs>=2. При равенстве "
                         u8"оставь первую строку. Ключ и первые три поля результата — int, секунды "
                         u8"— float без округления. Группы без подходящих строк пропускай. Только "
                         u8"стандартная библиотека.  Верни только код файла в одном блоке Python, "
                         u8"максимум 25 строк. Без комментариев, объяснений и docstring. Проверки "
                         u8"я запущу сам.\nreport.py\ndef fastest(rows):\n    \"\"\"Return "
                         u8"{tokens: (build, reduction, mqa, seconds)} for eligible rows.\"\"\"\n  "
                         u8"  raise "
                         u8"NotImplementedError\n\nperformance.csv\nbuild,tokens,columns,reduction,"
                         u8"mqa,runs,prefill,graph,gpu,attention,decode,peak_mib,prefill_time_"
                         u8"saved_percent\n4040,9251,8,0,1,2,44.7655,30.558,29.8457,4.8087,18.0,"
                         u8"3699,0.0\n4040,9251,16,0,1,2,54.7334,40.4884,39.7755,4.8255,17.9516,"
                         u8"3700,-22.27") +
                  "<|end_message|><|message_model|><|content_text|>"
            : std::string("<|message_system|><|content_text|>Thinking effort level: "
                          "0<|end_message|><|message_user|><|content_text|>") +
                  (task == 1
                       ? u8"Сколько будет 19 + 8? Верни только число."
                       : u8"Напиши на Python функцию clamp(x, lo, hi), которая ограничивает число "
                         u8"диапазоном. Приведи три проверки assert. Верни только код.") +
                  "<|end_message|><|message_model|><|content_text|>";
    std::vector<llama_token> ids(512);
    int n = llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()), ids.data(),
                           static_cast<int>(ids.size()), true, true);
    if (n <= 0)
        return;
    record("input_tokens", n);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    if (!sampler)
        return;
    std::string text;
    begin = steady_clock::now();
    int steps = 0;
    for (int step = 0; step < (task >= 3 ? 16 : task == 1 ? 16 : 128); ++step) {
        for (int pos = 0; pos < n;) {
            const int count = (std::min)(n - pos, static_cast<int>(cp.n_ubatch));
            const auto before = stream->counters();
            const auto t = elapsed();
            if (llama_decode(ctx.get(), llama_batch_get_one(ids.data() + pos, count))) {
                body += "decode_error=" + stream->error() + "\r\n";
                return;
            }
            if (!step) {
                const auto after = stream->counters();
                const auto prefix = "batch_" + std::to_string(pos) + "_";
                record(prefix + "us", elapsed() - t);
                record(prefix + "read_us", (after.read_ns - before.read_ns) / 1000);
                record(prefix + "bytes", after.logical_read_bytes - before.logical_read_bytes);
                record(prefix + "hits", after.hits - before.hits);
                record(prefix + "requests", after.requests - before.requests);
            }
            pos += count;
        }
        const auto& c = stream->counters();
        if (!step) {
            record("prefill_us", elapsed());
            record("prefill_read_us", c.read_ns / 1000);
            record("prefill_read", c.logical_read_bytes);
            begin = steady_clock::now();
        } else
            ++steps;
        if (step == 16) {
            record("read16", c.logical_read_bytes);
            record("time16", elapsed());
        }
        auto tok = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, tok))
            break;
        char buf[2048];
        int z = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (z < 0)
            return;
        text.append(buf, z);
        if (text.find("<|end_message|>") != std::string::npos)
            break;
        ids[0] = tok;
        n = 1;
    }
    record("decode_us", elapsed());
    record("decode_steps", steps);
    record("peak_mib", ::xllama::peak_working_set_mb());
    record("requests", stream->counters().requests);
    record("hits", stream->counters().hits);
    record("total_read_us", stream->counters().read_ns / 1000);
    record("read_bytes", stream->counters().logical_read_bytes);
    body += "answer=" + text + "\r\n";
}
            #endif

            #ifdef XLLAMA_USE_LLAMA
// Private headless import. Accept only the pinned file assembled from exact-size
// parts. The separate staging folder and exclusive creation protect existing files.
static void inspect_dory(std::string& body) {
    using namespace winrt::Windows::Security::Cryptography;
    using namespace winrt::Windows::Security::Cryptography::Core;
    namespace fs = std::filesystem;
    const fs::path models =
        fs::path(ApplicationData::Current().LocalFolder().Path().c_str()) / L"models";
    const auto target = models / L"dory2-q4km" / L"Dory2.0-4B-Q4_K_M.gguf";
    constexpr uint64_t bytes = 2693927648ull;
    constexpr uint64_t extent = 256ull << 20;
    const auto expected = L"33983d7eaee7fb9617af05f98b6cad81e636153d6cb4bd12c90c115f014ddd99";
    const auto provider = HashAlgorithmProvider::OpenAlgorithm(HashAlgorithmNames::Sha256());
    const auto hash = provider.CreateHash();
    std::vector<uint8_t> buffer(1024 * 1024);
    auto source = target;
    if (!fs::exists(target)) {
        const auto temp = models / L"dory2-stage" / L"import.tmp";
        if (fs::space(models).available < bytes + (512ull << 20)) {
            body += "dory.space_low=1\r\n";
            return;
        }
        HANDLE raw = CreateFile2(temp.c_str(), GENERIC_WRITE, 0, CREATE_NEW, nullptr);
        if (raw == INVALID_HANDLE_VALUE) {
            body += "dory.create_failed=1\r\n";
            return;
        }
        winrt::handle out{raw};
        uint64_t left = bytes;
        for (int i = 0; left; ++i) {
            const auto part = models / L"dory2-stage" / ("part-" + std::to_string(i) + ".bin");
            uint64_t remain = left < extent ? left : extent;
            if (fs::file_size(part) != remain) {
                body += "dory.bad_length=" + std::to_string(i) + "\r\n";
                return;
            }
            std::ifstream in(part, std::ios::binary);
            left -= remain;
            while (remain) {
                const auto n = static_cast<DWORD>(remain < buffer.size() ? remain : buffer.size());
                DWORD written = 0;
                if (!in.read(reinterpret_cast<char*>(buffer.data()), n) ||
                    !WriteFile(out.get(), buffer.data(), n, &written, nullptr) || written != n) {
                    body += "dory.copy_failed=" + std::to_string(i) + "\r\n";
                    return;
                }
                remain -= n;
            }
        }
        out.close();
        if (fs::exists(target))
            return;
        source = temp;
    }
    if (fs::file_size(source) != bytes)
        return;
    std::ifstream in(source, std::ios::binary);
    for (uint64_t left = bytes; left;) {
        const auto n = static_cast<size_t>(left < buffer.size() ? left : buffer.size());
        if (!in.read(reinterpret_cast<char*>(buffer.data()), n))
            return;
        hash.Append(CryptographicBuffer::CreateFromByteArray(
            winrt::array_view<const uint8_t>(buffer.data(), buffer.data() + n)));
        left -= n;
    }
    in.close();
    const auto digest = CryptographicBuffer::EncodeToHexString(hash.GetValueAndReset());
    body += "dory.sha256=" + winrt::to_string(digest) + "\r\n";
    if (_wcsicmp(digest.c_str(), expected))
        return;
    if (source != target) {
        if (fs::exists(target))
            return;
        fs::rename(source, target);
    }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.no_alloc = true;
    params.use_extra_bufts = false;
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    auto* model = llama_model_load_from_file(target.u8string().c_str(), params);
    if (model) {
        body += "dory.layers=" + std::to_string(llama_model_n_layer(model)) + "\r\n";
        body += "dory.vocab=" + std::to_string(llama_vocab_n_tokens(llama_model_get_vocab(model))) +
                "\r\n";
        llama_model_free(model);
    }
    llama_backend_free();
}
            #endif

            #ifdef XLLAMA_USE_LLAMA
static void run_dory_test(std::string& body, int task) {
    using namespace std::chrono;
    auto record = [&](const std::string& key, uint64_t value) {
        body += key + "=" + std::to_string(value) + "\r\n";
    };
    record("limit_mib", ::xllama::app_memory_limit_mb());
    if (::xllama::app_memory_limit_mb() < 5000 || (task < 1 || task > 3))
        return;
    const auto model_path =
        std::filesystem::path(ApplicationData::Current().LocalFolder().Path().c_str()) / L"models" /
        L"dory2-q4km" / L"Dory2.0-4B-Q4_K_M.gguf";
    if (std::filesystem::file_size(model_path) != 2693927648ull)
        return;
    const auto path = model_path.u8string();
    auto begin = steady_clock::now();
    auto elapsed = [&]() {
        return duration_cast<microseconds>(steady_clock::now() - begin).count();
    };
    llama_model_kv_override kv[3] = {};
    std::memcpy(kv[0].key, "dory2.num_loops", sizeof("dory2.num_loops"));
    kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    kv[0].val_i64 = 2;
    std::memcpy(kv[1].key, "dory2.recurrent_kv_cache_mode",
                sizeof("dory2.recurrent_kv_cache_mode"));
    kv[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::memcpy(kv[1].val_str, "per_loop", sizeof("per_loop"));
    llama_backend_init();
    struct Shutdown {
        ~Shutdown() {
            llama_backend_free();
        }
    } shutdown;
    auto mp = llama_model_default_params();
    const int requested = ::xllama::read_local_int("dory-gpu.txt", 0);
    if (requested < 0 || requested > 77)
        return;
    const int mode = ::xllama::read_local_int("dory-mode.txt", 0);
    if (mode < 0 || mode > 2 || (mode == 2 && !requested))
        return;
    record("mode", mode);
    ::xllama::install_llama_log();
    record("requested", requested);
    if (requested && !::xllama::ggml_d3d12_register())
        return;
    const int applied = ::xllama::apply_gguf_gpu_layers(requested, mp, path);
    if (applied != requested)
        return;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.kv_overrides = kv;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model)
        return;
    record("layers", llama_model_n_layer(model.get()));
    record("load_us", elapsed());
    record("after_load_mib", ::xllama::working_set_mb());
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 64;
    ::xllama::apply_gguf_gpu_context(applied, cp, 1);
    record("ubatch", cp.n_ubatch);
    cp.n_threads = 5;
    cp.n_threads_batch = 5;
    ::xllama::GgufCpuThreadpools pool;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx)
        return;
    if (mode)
        pool.attach(applied, ctx.get(), 5, 5);
    record("context_ready_us", elapsed());
    record("gpu_bytes", ::xllama::gguf_d3d12_weight_bytes(ctx.get()));
    auto phase = [&](std::string prefix) {
        ::xllama::D3d12PhaseStats stats{};
        if (!applied || !::xllama::ggml_d3d12_take_stats(&stats))
            return;
        record(prefix + "_calls", stats.calls);
        record(prefix + "_end", stats.flush_end);
        record(prefix + "_input", stats.flush_input);
        record(prefix + "_scratch", stats.flush_scratch);
        record(prefix + "_record_us", static_cast<uint64_t>(stats.record_ms * 1000));
        record(prefix + "_quant_us", static_cast<uint64_t>(stats.quant_ms * 1000));
        if (stats.gpu_time_valid())
            record(prefix + "_gpu_us", static_cast<uint64_t>(stats.gpu_ms * 1000));
        record(prefix + "_dispatch", stats.dispatches);
        record(prefix + "_submit", stats.submissions);
        record(prefix + "_wait_us", static_cast<uint64_t>(stats.exec_wait_ms * 1000));
        record(prefix + "_wall_us", static_cast<uint64_t>(stats.wall_ms * 1000));
    };
    phase("setup");
    auto vocab = llama_model_get_vocab(model.get());
    std::string ledger;
    if (task == 3) {
        for (int i = 1; i <= 80; ++i)
            ledger += "Record " + std::to_string(i) + " = " + std::to_string(100 + (i * 37) % 891) +
                      ";\n";
        ledger += "Return only the integer value of record 53.";
    }
    const std::string prompt =
        std::string("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n") +
        (task == 3   ? ledger
         : task == 1 ? u8"Сколько будет 19 + 8? Верни только число."
                     : u8"Напиши на Python функцию clamp(x, lo, hi), которая ограничивает число "
                       u8"диапазоном. Приведи три проверки assert. Верни только код.") +
        "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    std::vector<llama_token> ids(1536);
    int n = llama_tokenize(vocab, prompt.data(), static_cast<int>(prompt.size()), ids.data(),
                           static_cast<int>(ids.size()), true, true);
    if (n <= 0)
        return;
    record("input_tokens", n);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    if (!sampler)
        return;
    std::string text;
    begin = steady_clock::now();
    int steps = 0;
    for (int step = 0; step < (task == 2 ? 180 : 16); ++step) {
        for (int offset = 0; offset < n; offset += 512) {
            if (llama_decode(ctx.get(), llama_batch_get_one(ids.data() + offset,
                                                            n - offset > 512 ? 512 : n - offset)))
                return;
        }
        if (!step) {
            record("prefill_us", elapsed());
            phase("pre");
            begin = steady_clock::now();
        } else
            ++steps;
        auto tok = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, tok))
            break;
        char buf[2048];
        int z = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (z < 0)
            return;
        text.append(buf, z);
        if (text.find("<|end_message|>") != std::string::npos)
            break;
        if (!step && mode == 2) {
            const auto bytes = llama_state_seq_get_size(ctx.get(), 0);
            record("state_bytes", bytes);
            if (!bytes || bytes > 256ull * 1024 * 1024)
                return;
            std::vector<uint8_t> state(bytes);
            if (llama_state_seq_get_data(ctx.get(), state.data(), bytes, 0) != bytes)
                return;
            record("save_us", elapsed());
            ctx.reset();
            pool.reset();
            model.reset();
            record("release_us", elapsed());
            mp.n_gpu_layers = 0;
            ggml_backend_dev_t cpu_only[] = {nullptr};
            mp.devices = cpu_only;
            model.reset(llama_model_load_from_file(path.c_str(), mp));
            if (!model)
                return;
            vocab = llama_model_get_vocab(model.get());
            cp.op_offload = false;
            ctx.reset(llama_init_from_model(model.get(), cp));
            if (!ctx)
                return;
            record("cpu_gpu_bytes", ::xllama::gguf_d3d12_weight_bytes(ctx.get()));
            if (llama_state_seq_set_data(ctx.get(), state.data(), bytes, 0) != bytes)
                return;
            if (llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) != n - 1)
                return;
        }
        if (!step) {
            record("handoff_us", elapsed());
            begin = steady_clock::now();
        }
        ids[0] = tok;
        n = 1;
    }
    record("decode_us", elapsed());
    phase("gen");
    record("decode_steps", steps);
    record("peak_mib", ::xllama::peak_working_set_mb());
    body += "answer=" + text + "\r\n";
}
            #endif

// Private headless import. Accept only the pinned file assembled from exact-size
// parts. The separate staging folder and exclusive creation protect existing files.
static void inspect_inkling(std::string& body) {
    using namespace winrt::Windows::Security::Cryptography;
    using namespace winrt::Windows::Security::Cryptography::Core;
    namespace fs = std::filesystem;
    const fs::path models =
        fs::path(ApplicationData::Current().LocalFolder().Path().c_str()) / L"models";
    const auto target = models / L"inkling2-mini-iq1s" / L"Inkling-2-Mini-UD-IQ1_S.gguf";
    constexpr uint64_t bytes = 7764293056ull;
    constexpr uint64_t extent = 256ull << 20;
    const auto expected = L"17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db";
    const auto provider = HashAlgorithmProvider::OpenAlgorithm(HashAlgorithmNames::Sha256());
    const auto hash = provider.CreateHash();
    std::vector<uint8_t> buffer(1024 * 1024);
    auto source = target;
    if (!fs::exists(target)) {
        const auto temp = models / L"inkling2-stage" / L"import.tmp";
        if (fs::space(models).available < bytes + (512ull << 20)) {
            body += "inkling.space_low=1\r\n";
            return;
        }
        HANDLE raw = CreateFile2(temp.c_str(), GENERIC_WRITE, 0, CREATE_NEW, nullptr);
        if (raw == INVALID_HANDLE_VALUE) {
            body += "inkling.create_failed=1\r\n";
            return;
        }
        winrt::handle out{raw};
        uint64_t left = bytes;
        for (int i = 0; left; ++i) {
            const auto part = models / L"inkling2-stage" / ("part-" + std::to_string(i) + ".bin");
            uint64_t remain = left < extent ? left : extent;
            if (fs::file_size(part) != remain) {
                body += "inkling.bad_length=" + std::to_string(i) + "\r\n";
                return;
            }
            std::ifstream in(part, std::ios::binary);
            left -= remain;
            while (remain) {
                const auto n = static_cast<DWORD>(remain < buffer.size() ? remain : buffer.size());
                DWORD written = 0;
                if (!in.read(reinterpret_cast<char*>(buffer.data()), n) ||
                    !WriteFile(out.get(), buffer.data(), n, &written, nullptr) || written != n) {
                    body += "inkling.copy_failed=" + std::to_string(i) + "\r\n";
                    return;
                }
                remain -= n;
            }
        }
        out.close();
        if (fs::exists(target))
            return;
        source = temp;
    }
    if (fs::file_size(source) != bytes)
        return;
    std::ifstream in(source, std::ios::binary);
    for (uint64_t left = bytes; left;) {
        const auto n = static_cast<size_t>(left < buffer.size() ? left : buffer.size());
        if (!in.read(reinterpret_cast<char*>(buffer.data()), n))
            return;
        hash.Append(CryptographicBuffer::CreateFromByteArray(
            winrt::array_view<const uint8_t>(buffer.data(), buffer.data() + n)));
        left -= n;
    }
    in.close();
    const auto digest = CryptographicBuffer::EncodeToHexString(hash.GetValueAndReset());
    body += "inkling.sha256=" + winrt::to_string(digest) + "\r\n";
    if (_wcsicmp(digest.c_str(), expected))
        return;
    if (source != target) {
        if (fs::exists(target))
            return;
        fs::rename(source, target);
    }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.no_alloc = true;
    params.use_extra_bufts = false;
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    auto* model = llama_model_load_from_file(target.u8string().c_str(), params);
    if (model) {
        body += "inkling.layers=" + std::to_string(llama_model_n_layer(model)) + "\r\n";
        body +=
            "inkling.vocab=" + std::to_string(llama_vocab_n_tokens(llama_model_get_vocab(model))) +
            "\r\n";
        llama_model_free(model);
    }
    llama_backend_free();
}
        #endif

// Restrict the probe to fixed public test names. Never log paths or file contents.
static void run_storage_probe() {
    std::string body;
    auto record = [&](const std::string& field, int64_t value) {
        body += field + "=" + std::to_string(value) + "\r\n";
    };
    auto probe = [&](const std::string& tag, const std::filesystem::path& root,
                     const wchar_t* name) {
        std::error_code ec;
        const auto info = std::filesystem::space(root, ec);
        record(tag + ".space_error", ec.value());
        if (!ec) {
            record(tag + ".capacity_mib", static_cast<int64_t>(info.capacity >> 20));
            record(tag + ".available_mib", static_cast<int64_t>(info.available >> 20));
        }
        try {
            const auto folder = StorageFolder::GetFolderFromPathAsync(root.c_str()).get();
            record(tag + ".folder", 1);
            const auto file = folder.GetFileAsync(name).get();
            const auto input = file.OpenReadAsync().get();
            record(tag + ".winrt_bytes", static_cast<int64_t>(input.Size()));
        } catch (const winrt::hresult_error& e) {
            record(tag + ".winrt_error", e.code().value);
        }
        CREATEFILE2_EXTENDED_PARAMETERS options{};
        options.dwSize = sizeof(options);
        options.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
        options.dwFileFlags = FILE_FLAG_OVERLAPPED;
        const auto path = root / name;
        HANDLE raw =
            CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &options);
        if (raw == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            record(tag + ".open_error", err);
            return;
        }
        winrt::handle file{raw};
        OVERLAPPED ov{};
        unsigned char bytes[64]{};
        DWORD got = 0;
        const bool immediate = ReadFile(file.get(), bytes, sizeof(bytes), &got, &ov) != FALSE;
        const DWORD err = immediate ? ERROR_SUCCESS : GetLastError();
        record(tag + ".read_status", err);
        if (!immediate && err != ERROR_IO_PENDING)
            return;
        if (!GetOverlappedResult(file.get(), &ov, &got, TRUE)) {
            const DWORD failure = GetLastError();
            record(tag + ".completion_error", failure);
            return;
        }
        record(tag + ".read_bytes", got);
        if (!got)
            return;
        winrt::handle mapping{
            CreateFileMappingFromApp(file.get(), nullptr, PAGE_READONLY, 0, nullptr)};
        if (!mapping) {
            const DWORD failure = GetLastError();
            record(tag + ".mapping_error", failure);
            return;
        }
        void* view = MapViewOfFileFromApp(mapping.get(), FILE_MAP_READ, 0, got);
        if (!view) {
            const DWORD failure = GetLastError();
            record(tag + ".view_error", failure);
            return;
        }
        const bool equal = std::memcmp(view, bytes, got) == 0;
        UnmapViewOfFile(view);
        record(tag + ".mapping_matches", equal ? 1 : 0);
    };
    // Sample one 256 MiB extent per volume. Timings include the OS cache.
    auto sample = [&](const std::string& tag, const std::filesystem::path& path) {
        CREATEFILE2_EXTENDED_PARAMETERS options{};
        options.dwSize = sizeof(options);
        options.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
        options.dwFileFlags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        HANDLE raw =
            CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &options);
        if (raw == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            record(tag + ".open_error", err);
            return;
        }
        winrt::handle file{raw};
        constexpr DWORD slice = 576 * 1024;
        constexpr DWORD count = 128;
        std::vector<unsigned char> data(4 * slice);
        for (DWORD depth : {1u, 4u}) {
            OVERLAPPED requests[4]{};
            winrt::handle events[4];
            for (DWORD i = 0; i < depth; ++i) {
                events[i] = winrt::handle{CreateEventExW(
                    nullptr, nullptr, CREATE_EVENT_MANUAL_RESET, EVENT_MODIFY_STATE | SYNCHRONIZE)};
                if (!events[i]) {
                    record(tag + ".event_error", 1);
                    return;
                }
                requests[i].hEvent = events[i].get();
            }
            const auto start = std::chrono::steady_clock::now();
            unsigned checksum = 0;
            for (DWORD batch = 0; batch < count; batch += depth) {
                DWORD issued = 0;
                bool ok = true;
                for (DWORD i = 0; i < depth; ++i) {
                    auto& ov = requests[i];
                    ov.Offset = ((batch + i) * 137 % 455) * slice;
                    DWORD got = 0;
                    if (!ReadFile(file.get(), data.data() + i * slice, slice, &got, &ov) &&
                        GetLastError() != ERROR_IO_PENDING) {
                        ok = false;
                        break;
                    }
                    ++issued;
                }
                for (DWORD i = 0; i < issued; ++i) {
                    DWORD got = 0;
                    if (!GetOverlappedResult(file.get(), &requests[i], &got, TRUE) || got != slice)
                        ok = false;
                    checksum += data[i * slice];
                }
                if (!ok) {
                    record(tag + ".read_error", 1);
                    return;
                }
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            const auto key = tag + ".qd" + std::to_string(depth);
            record(key + ".us",
                   std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
            record(key + ".bytes", count * slice);
            record(key + ".sample_sum", checksum);
        }
    };
    // Hash each logical GGUF split in order, even across volumes. No model allocation.
    auto verify = [&](int split, uint64_t size) {
        using namespace winrt::Windows::Security::Cryptography;
        using namespace winrt::Windows::Security::Cryptography::Core;
        const auto provider = HashAlgorithmProvider::OpenAlgorithm(HashAlgorithmNames::Sha256());
        const auto hash = provider.CreateHash();
        const std::filesystem::path local{ApplicationData::Current().LocalFolder().Path().c_str()};
        const std::filesystem::path dev{L"D:\\DevelopmentFiles"};
        std::vector<uint8_t> buffer(1024 * 1024);
        const auto tag = "q4_split" + std::to_string(split);
        for (int i = 0; size; ++i) {
            const auto root = split == 3 && i >= 2 ? dev : local / L"models";
            const auto path =
                root / ("q4-s" + std::to_string(split) + "-" + std::to_string(i) + ".bin");
            HANDLE raw =
                CreateFile2(path.c_str(), GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, nullptr);
            if (raw == INVALID_HANDLE_VALUE) {
                record(tag + ".missing", i);
                return;
            }
            winrt::handle file{raw};
            constexpr uint64_t extent = 256ull << 20;
            uint64_t remaining = size < extent ? size : extent;
            size -= remaining;
            while (remaining) {
                const auto n =
                    static_cast<DWORD>(remaining < buffer.size() ? remaining : buffer.size());
                DWORD got = 0;
                if (!ReadFile(file.get(), buffer.data(), n, &got, nullptr) || got != n) {
                    record(tag + ".read_error", i);
                    return;
                }
                hash.Append(CryptographicBuffer::CreateFromByteArray(
                    winrt::array_view<const uint8_t>(buffer.data(), buffer.data() + n)));
                remaining -= got;
            }
            DWORD extra = 0;
            if (!ReadFile(file.get(), buffer.data(), 1, &extra, nullptr) || extra != 0) {
                record(tag + ".length_error", i);
                return;
            }
        }
        body += tag + ".sha256=" +
                winrt::to_string(CryptographicBuffer::EncodeToHexString(hash.GetValueAndReset())) +
                "\r\n";
    };
    try {
        #ifdef XLLAMA_USE_LLAMA
        if (const int task = ::xllama::read_local_int("inkling-test.txt", 0);
            task >= 1 && task <= 8) {
            try {
                run_inkling_test(body, task);
            } catch (const std::exception& e) {
                body += "error=" + std::string(e.what()) + "\r\n";
            }
            ::xllama::write_local_receipt("storage-result.txt", body, "done\r\n");
            return;
        }
        if (::xllama::read_local_int("dory-import.txt", 0) == 1) {
            try {
                inspect_dory(body);
            } catch (const std::exception& e) {
                body += "error=" + std::string(e.what()) + "\r\n";
            }
            ::xllama::write_local_receipt("storage-result.txt", body, "done\r\n");
            return;
        }
        if (const int t = ::xllama::read_local_int("dory-test.txt", 0); t >= 1 && t <= 3) {
            try {
                run_dory_test(body, t);
            } catch (const std::exception& e) {
                body += "error=" + std::string(e.what()) + "\r\n";
            }
            ::xllama::write_local_receipt("storage-result.txt", body, "done\r\n");
            return;
        }
        if (::xllama::read_local_int("inkling-import.txt", 0) == 1) {
            inspect_inkling(body);
            ::xllama::write_local_receipt("storage-result.txt", body, "done\r\n");
            return;
        }
        #endif
        probe("local", ApplicationData::Current().LocalFolder().Path().c_str(), L"manifest.json");
        probe("dev", L"D:\\DevelopmentFiles", L"xllama-probe.gguf");
        sample("q4_local",
               std::filesystem::path(ApplicationData::Current().LocalFolder().Path().c_str()) /
                   L"models" / L"q4-s2-0.bin");
        sample("q4_dev", L"D:\\DevelopmentFiles\\q4-s3-2.bin");
        if (::xllama::read_local_int("storage-verify.txt", 0) == 1) {
            verify(1, 10948032ull);
            verify(2, 27989660224ull);
            verify(3, 4897230240ull);
        }
        const auto drives = KnownFolders::RemovableDevices().GetFoldersAsync().get();
        record("usb.count", drives.Size());
        for (uint32_t i = 0; i < drives.Size(); ++i) {
            const auto path = drives.GetAt(i).Path();
            if (!path.empty())
                probe("usb." + std::to_string(i), path.c_str(), L"xllama-probe.gguf");
        }
    } catch (const winrt::hresult_error& e) {
        record("probe_error", e.code().value);
    } catch (...) {
        record("probe_failed", 1);
    }
    ::xllama::write_local_receipt("storage-result.txt", body, "done\r\n");
}

// Minimal IFrameworkView: activates the CoreWindow (satisfies the PLM
// activation watchdog, dismisses the splash) without a swapchain/compositor,
// so no D3D12 device exists in-process. Same pattern as the UWP DX12 template.
// Runs `m_entry` (bench main_loop, run_diffuse, run_membw, run_logits or
// run_train) on an MTA thread, then
// exits the process — a D3D12-clean host for any DirectML workload.
struct HeadlessView
    : winrt::implements<HeadlessView, winrt::Windows::ApplicationModel::Core::IFrameworkViewSource,
                        winrt::Windows::ApplicationModel::Core::IFrameworkView> {
    std::function<void()> m_entry;
    const char* m_label = "headless";
    explicit HeadlessView(std::function<void()> entry, const char* label)
        : m_entry(std::move(entry)), m_label(label) {}

    winrt::Windows::ApplicationModel::Core::IFrameworkView CreateView() {
        return *this;
    }
    void Initialize(winrt::Windows::ApplicationModel::Core::CoreApplicationView const&) {}
    void Load(winrt::hstring const&) {}
    void Uninitialize() {}
    void SetWindow(winrt::Windows::UI::Core::CoreWindow const&) {}
    void Run() {
        auto window = winrt::Windows::UI::Core::CoreWindow::GetForCurrentThread();
        window.Activate();
        auto dispatcher = window.Dispatcher();
        std::thread([dispatcher, entry = m_entry, label = m_label]() {
            winrt::init_apartment(); // MTA: entry uses ApplicationData (WinRT)
            ::xllama::log_output(std::string("[xllama] headless ") + label + ": starting\n");
            entry();
            ::xllama::log_output(std::string("[xllama] headless ") + label + ": done, exiting\n");
            dispatcher.RunAsync(winrt::Windows::UI::Core::CoreDispatcherPriority::Normal, [] {
                winrt::Windows::ApplicationModel::Core::CoreApplication::Exit();
            });
        }).detach();
        dispatcher.ProcessEvents(
            winrt::Windows::UI::Core::CoreProcessEventsOption::ProcessUntilQuit);
    }
};
    #endif // !XLLAMA_STORE_SKU

// ---------------------------------------------------------------------------
// Entry point — Application::Start replaces CoreApplication::Run
// ---------------------------------------------------------------------------
int __stdcall wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    try {
        // WinRT apartment first (RoInitialize). C++/WinRT's init_apartment on
        // current headers only calls CoInitializeEx; MSVC UWP images still
        // import RoInitialize (CRT / other TUs). Xbox XAML activation needs a
        // real WinRT MTA — without it Start fails as 0x8027025b (gotcha 17).
        winrt::check_hresult(RoInitialize(RO_INIT_MULTITHREADED));
        winrt::init_apartment(); // CoInitializeEx MTA; pairs with RoInitialize
    #ifndef XLLAMA_STORE_SKU
        // Headless operator modes (Device Portal flags). Omitted from the Store
        // SKU — retail builds always take the interactive XAML path.
        // Consume the flag BEFORE the run:
        // a later start without the flag goes back to interactive.
        std::wstring diffuse_flag = flag_path_if_present(L"diffuse.flag");
        if (!diffuse_flag.empty()) {
            _wremove(diffuse_flag.c_str());
            ::xllama::log_output("[xllama] diffuse.flag detected -> headless diffusion mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                +[] { (void)::xllama::bridge::run_diffuse(); }, "diffuse"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring bench_flag = flag_path_if_present(L"bench.flag");
        if (!bench_flag.empty()) {
            _wremove(bench_flag.c_str());
            ::xllama::log_output("[xllama] bench.flag detected -> headless bench mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::main_loop, "bench"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring membw_flag = flag_path_if_present(L"membw.flag");
        if (!membw_flag.empty()) {
            const std::string hardware = read_flag_hardware(membw_flag);
            _wremove(membw_flag.c_str());
            ::xllama::log_output("[xllama] membw.flag detected -> headless membw mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_membw(hardware); }, "membw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        const auto storage_flag = flag_path_if_present(L"storage.flag");
        if (!storage_flag.empty() && _wremove(storage_flag.c_str()) == 0) {
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&run_storage_probe, "storage"));
            return 0;
        }
        std::wstring diskbw_flag = flag_path_if_present(L"diskbw.flag");
        if (!diskbw_flag.empty()) {
            const std::string hardware = read_flag_hardware(diskbw_flag);
            _wremove(diskbw_flag.c_str());
            ::xllama::log_output("[xllama] diskbw.flag detected -> headless diskbw mode\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_diskbw(hardware); }, "diskbw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpubw_flag = flag_path_if_present(L"gpubw.flag");
        if (!gpubw_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpubw_flag);
            _wremove(gpubw_flag.c_str());
            ::xllama::log_output("[xllama] gpubw.flag detected -> headless gpubw mode (#211)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpubw(hardware); }, "gpubw"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpugemv_flag = flag_path_if_present(L"gpugemv.flag");
        if (!gpugemv_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpugemv_flag);
            _wremove(gpugemv_flag.c_str());
            ::xllama::log_output(
                "[xllama] gpugemv.flag detected -> headless Q4_K GEMV mode (#228)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpugemv(hardware); }, "gpugemv"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12be_flag = flag_path_if_present(L"d3d12be.flag");
        if (!d3d12be_flag.empty()) {
            const std::string hardware = read_flag_hardware(d3d12be_flag);
            if (_wremove(d3d12be_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12be: could not consume d3d12be.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12be.flag detected -> headless d3d12 backend "
                                 "selftest\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_d3d12_selftest(hardware); }, "d3d12be"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12fault_flag = flag_path_if_present(L"d3d12fault.flag");
        if (!d3d12fault_flag.empty()) {
            std::ifstream flag(std::filesystem::path(d3d12fault_flag), std::ios::binary);
            const ::xllama::D3d12FaultFlag request = ::xllama::read_d3d12_fault_flag(flag);
            flag.close();
            if (_wremove(d3d12fault_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12fault: could not consume d3d12fault.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12fault.flag detected -> headless d3d12 fault "
                                 "probe\n");
            // The CPU check runs on the chat model the user chose. No model is a
            // default, so the probe refuses rather than pick one.
            std::string model;
            if (const auto text = ::xllama::read_local_file(::xllama::kSettingsFileName))
                model = ::xllama::parse_app_settings(*text).settings.model;
            if (model.empty())
                model = ::xllama::read_local_text("model.txt");
            if (model.empty()) {
                ::xllama::log_output("[xllama] d3d12fault: no chat model chosen (settings.json "
                                     "model or model.txt) - refusing to pick one\n");
                return 1;
            }
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [request, model] {
                    ::xllama::bridge::run_d3d12_fault(request.hardware, model, request.weight_mib);
                },
                "d3d12fault"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring d3d12queues_flag = flag_path_if_present(L"d3d12queues.flag");
        if (!d3d12queues_flag.empty()) {
            std::ifstream flag(std::filesystem::path(d3d12queues_flag), std::ios::binary);
            const ::xllama::D3d12QueueFlag request = ::xllama::read_d3d12_queue_flag(flag);
            flag.close();
            if (_wremove(d3d12queues_flag.c_str()) != 0) {
                ::xllama::log_output("[xllama] d3d12queues: could not consume d3d12queues.flag\n");
                return 1;
            }
            ::xllama::log_output("[xllama] d3d12queues.flag detected -> headless d3d12 queue "
                                 "probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [request] {
                    ::xllama::bridge::run_d3d12_queues(request.hardware, request.sequence);
                },
                "d3d12queues"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring gpustep_flag = flag_path_if_present(L"gpustep.flag");
        if (!gpustep_flag.empty()) {
            const std::string hardware = read_flag_hardware(gpustep_flag);
            _wremove(gpustep_flag.c_str());
            ::xllama::log_output(
                "[xllama] gpustep.flag detected -> headless GGUF GPU decode probe D1\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_gpustep(/*inproc=*/false, hardware); },
                "gpustep"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring ramceil_flag = flag_path_if_present(L"ramceil.flag");
        if (!ramceil_flag.empty()) {
            const std::string hardware = read_flag_hardware(ramceil_flag);
            _wremove(ramceil_flag.c_str());
            ::xllama::log_output("[xllama] ramceil.flag detected -> headless heap-ceiling probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(winrt::make<HeadlessView>(
                [hardware] { ::xllama::bridge::run_ramceil(hardware); }, "ramceil"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring mic_flag = flag_path_if_present(L"mic.flag");
        if (!mic_flag.empty()) {
            _wremove(mic_flag.c_str());
            ::xllama::log_output("[xllama] mic.flag detected -> headless mic capture probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_mic_probe, "mic"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring logits_flag = flag_path_if_present(L"logits.flag");
        if (!logits_flag.empty()) {
            _wremove(logits_flag.c_str());
            ::xllama::log_output("[xllama] logits.flag detected -> headless logit-parity dump\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_logits, "logits"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring asr_flag = flag_path_if_present(L"asr.flag");
        if (!asr_flag.empty()) {
            _wremove(asr_flag.c_str());
            ::xllama::log_output("[xllama] asr.flag detected -> headless Whisper ASR probe\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_asr_probe, "asr"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring oprepro_flag = flag_path_if_present(L"oprepro.flag");
        if (!oprepro_flag.empty()) {
            _wremove(oprepro_flag.c_str());
            ::xllama::log_output("[xllama] oprepro.flag detected -> single-op CPU-vs-DML repro\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_oprepro, "oprepro"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
        std::wstring train_flag = flag_path_if_present(L"train.flag");
        if (!train_flag.empty()) {
            _wremove(train_flag.c_str());
            ::xllama::log_output(
                "[xllama] train.flag detected -> headless device training (Lane B)\n");
            winrt::Windows::ApplicationModel::Core::CoreApplication::Run(
                winrt::make<HeadlessView>(&::xllama::bridge::run_train, "train"));
            return 0; // not reached: CoreApplication::Exit terminates the process
        }
    #endif // !XLLAMA_STORE_SKU
        // Keep the MTA from init_apartment() through Application::Start.
        // XAML requires the *first* Application access to come from the MTA
        // (uwp-crossbuild gotcha 17 / hello-uwp). Do NOT uninit_apartment()
        // here: MSVC's UWP CRT often holds a residual RoInitialize MTA so a
        // mistaken uninit still left the thread apartmented; clang + store
        // CRT /MT has no such residual, uninit leaves no apartment, and
        // Start dies as winrt::hresult_wrong_thread → 0x8027025b on Xbox.
        winrt::Windows::UI::Xaml::Application::Start(
            [](auto&&) { winrt::make<winrt::xllama::implementation::App>(); });
    } catch (winrt::hresult_error const& e) {
        char buf[256];
        snprintf(buf, sizeof(buf), "[xllama] wWinMain exception: 0x%08X\n",
                 static_cast<unsigned>(e.code().value));
        OutputDebugStringA(buf);
        if (winrt::xllama::implementation::g_log_fp) {
            fputs(buf, winrt::xllama::implementation::g_log_fp);
            fflush(winrt::xllama::implementation::g_log_fp);
        }
    } catch (std::exception const& e) {
        char buf[512];
        snprintf(buf, sizeof(buf), "[xllama] wWinMain std::exception: %s\n", e.what());
        OutputDebugStringA(buf);
        if (winrt::xllama::implementation::g_log_fp) {
            fputs(buf, winrt::xllama::implementation::g_log_fp);
            fflush(winrt::xllama::implementation::g_log_fp);
        }
    } catch (...) {
        OutputDebugStringA("[xllama] wWinMain: unknown exception\n");
    }
    return 0;
}

#endif // XLLAMA_UWP
