/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// ============================================================================
// nvImageCodec TIFF Parser Implementation
// ============================================================================
//
// This implementation provides TIFF structure parsing and metadata extraction
// using nvImageCodec:
//
// - Vendor-specific metadata blobs (MED_APERIO, MED_PHILIPS, ...)
// - IFD (Image File Directory) enumeration for pyramidal TIFFs
// - Direct TIFF tag queries via NVIMGCODEC_METADATA_KIND_TIFF_TAG
//   (COMPRESSION, SUBFILETYPE, IMAGEDESCRIPTION, JPEGTABLES, ...)
//
// ============================================================================

#include "nvimgcodec_tiff_parser.h"

#include <algorithm>  // for std::transform
#include <cstddef>    // for size_t
#include <cstdlib>    // for std::atexit, std::getenv, std::strtol
#include <cstring>    // for strlen
#include <format>
#include <iterator>
#include <thread>     // for std::thread::hardware_concurrency
#include <type_traits>
#include <unordered_set>

#ifdef CUCIM_HAS_NVIMGCODEC
#include <nvimgcodec.h>
#include <cuda_runtime.h>
#include <dlfcn.h>       // for dladdr
#include <sys/stat.h>    // for stat, S_ISDIR
#endif

#include <cucim/util/print.h>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <mutex>

// Declared in nvimgcodec_wrap.cc (global namespace) — returns the real
// symbol pointer from the dynamically loaded libnvimgcodec.so.
#ifdef WITH_DYNAMIC_NVIMGCODEC
extern "C++" void* NvimgcodecLoadSymbol(const char* name);
#endif

namespace cuslide2::nvimgcodec
{

#ifdef CUCIM_HAS_NVIMGCODEC

// ============================================================================
// nvImageCodec extension path auto-detection
// ============================================================================
//
// Workaround for older nvImageCodec extension-path behavior: when the library is installed
// via conda, its internal extension search path doesn't find the codec plugins
// (libtiff_ext.so, libnvjpeg_ext.so, etc.) in $PREFIX/lib/extensions/.
//
// This helper auto-detects the extensions directory so we can pass it
// explicitly via nvimgcodecInstanceCreateInfo_t::extension_modules_path.
//
//   1. Checks NVIMGCODEC_EXTENSIONS_PATH env var (user override)
//   2. Resolves the real libnvimgcodec.so path via the dynlink wrapper's
//      NvimgcodecLoadSymbol() + dladdr() (not the stub address)
//   3. Probes <lib_dir>/extensions/ and <lib_dir>/../extensions/
//
// Keep this path probe in place for compatibility across mixed environments,
// including older deployments where extension auto-discovery is incomplete.
//

// The range packaging pins, spelled out for diagnostics.
static constexpr const char* kSupportedNvimgcodecRange = ">=0.10.0,<0.11.0";

// Same range as packed semantic-version integers, so they can be compared
// directly against nvimgcodecProperties_t::version.
static constexpr uint32_t kMinNvimgcodecVersion = NVIMGCODEC_MAKE_SEMANTIC_VERSION(0, 10, 0);
static constexpr uint32_t kFirstUnsupportedNvimgcodecVersion = NVIMGCODEC_MAKE_SEMANTIC_VERSION(0, 11, 0);

/**
 * @brief Render a packed nvImageCodec version for a diagnostic message.
 *
 * 0.10 widened the packing to major * 10000 + minor * 100 + patch so that a
 * two-digit minor no longer overflows into the major. Every released 0.x
 * packs to the same value under both encodings, so a library older than 0.10
 * reporting its version with the narrow encoding still decodes correctly here.
 */
std::string format_nvimgcodec_version(uint32_t version)
{
    return std::format("{}.{}.{}", NVIMGCODEC_MAJOR_FROM_SEMVER(version), NVIMGCODEC_MINOR_FROM_SEMVER(version),
                       NVIMGCODEC_PATCH_FROM_SEMVER(version));
}

bool is_supported_nvimgcodec_version(uint32_t packed_version)
{
    return packed_version >= kMinNvimgcodecVersion && packed_version < kFirstUnsupportedNvimgcodecVersion;
}

/**
 * @brief Verify that the nvImageCodec library actually loaded is one cuCIM supports.
 *
 * The build cannot answer this. cuCIM loads nvImageCodec with dlopen by
 * default (WITH_DYNAMIC_NVIMGCODEC), and the SONAME candidates the build
 * searches end with `libnvimgcodec.so.0` and `libnvimgcodec.so`, either of
 * which resolves to whichever major-0 build happens to be installed. So the
 * configure-time header check says nothing about what is loaded at run time,
 * and since there are no compile-time version guards an unsupported library
 * shows up as a missing symbol or as wrong behaviour partway through a decode.
 * Asking the library for its own version is the only dependable check, and
 * doing it here turns those failures into one clear message.
 *
 * @return An empty string if the loaded version is supported, otherwise a
 *         description of the problem suitable for appending to
 *         "nvImageCodec not available: ".
 */
static std::string check_nvimgcodec_runtime_version()
{
    nvimgcodecProperties_t properties{};
    properties.struct_type = NVIMGCODEC_STRUCTURE_TYPE_PROPERTIES;
    properties.struct_size = sizeof(nvimgcodecProperties_t);
    properties.struct_next = nullptr;

    const nvimgcodecStatus_t status = nvimgcodecGetProperties(&properties);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        return std::format("could not query the version of the loaded nvImageCodec library "
                           "(nvimgcodecGetProperties status: {}), so it cannot be confirmed as supported. "
                           "cuCIM requires nvImageCodec {}.",
                           static_cast<int>(status), kSupportedNvimgcodecRange);
    }

    if (!is_supported_nvimgcodec_version(properties.version))
    {
        return std::format("loaded nvImageCodec {}, which is outside the supported range {}. cuCIM was built "
                           "against {} and the API is not compatible across these versions. The library was "
                           "resolved at run time, so a different build may be earlier on the loader path; check "
                           "LD_LIBRARY_PATH and any libnvimgcodec.so symlinks.",
                           format_nvimgcodec_version(properties.version), kSupportedNvimgcodecRange,
                           format_nvimgcodec_version(NVIMGCODEC_VER));
    }

    return {};
}

static std::string detect_nvimgcodec_extensions_path()
{
    // 1. Environment variable override
    const char* env_path = std::getenv("NVIMGCODEC_EXTENSIONS_PATH");
    if (env_path && env_path[0] != '\0')
    {
        #ifdef DEBUG
        cucim::print("[nvimgcodec_ext] Using NVIMGCODEC_EXTENSIONS_PATH: {}\n", env_path);
        #endif
        return std::string(env_path);
    }

    // 2. Find where libnvimgcodec.so was loaded from using the real function
    //    address. Only dynamic builds need to resolve past the dynlink stub.
#ifdef WITH_DYNAMIC_NVIMGCODEC
    void* real_func = ::NvimgcodecLoadSymbol("nvimgcodecGetProperties");
#else
    void* real_func = reinterpret_cast<void*>(&nvimgcodecGetProperties);
#endif
    #ifdef DEBUG
    cucim::print("[nvimgcodec_ext] nvimgcodecGetProperties address: {}\n", real_func);
    #endif
    if (real_func)
    {
        Dl_info dl_info{};
        if (dladdr(real_func, &dl_info) && dl_info.dli_fname)
        {
            std::string lib_path(dl_info.dli_fname);
            #ifdef DEBUG
            cucim::print("[nvimgcodec_ext] dladdr -> lib_path: {}\n", lib_path);
            #endif
            auto last_slash = lib_path.rfind('/');
            if (last_slash != std::string::npos)
            {
                std::string lib_dir = lib_path.substr(0, last_slash);

                // 3a. Probe <lib_dir>/extensions/
                std::string candidate = lib_dir + "/extensions";
                struct stat st{};
                if (stat(candidate.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
                {
                    #ifdef DEBUG
                    cucim::print("[nvimgcodec_ext] Found extensions at: {}\n", candidate);
                    #endif
                    return candidate;
                }
                #ifdef DEBUG
                cucim::print("[nvimgcodec_ext] Not found: {}\n", candidate);
                #endif

                // 3b. Probe <lib_dir>/../extensions/ (pip package layout)
                candidate = lib_dir + "/../extensions";
                if (stat(candidate.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
                {
                    #ifdef DEBUG
                    cucim::print("[nvimgcodec_ext] Found extensions at: {}\n", candidate);
                    #endif
                    return candidate;
                }
                #ifdef DEBUG
                cucim::print("[nvimgcodec_ext] Not found: {}\n", candidate);
                #endif
            }
        }
        else
        {
            #ifdef DEBUG
            cucim::print("[nvimgcodec_ext] dladdr failed\n");
            #endif
        }
    }

    // 4. Not found — return empty, nvImageCodec will use its default search
    #ifdef DEBUG
    cucim::print("[nvimgcodec_ext] WARNING: Could not detect extensions path\n");
    #endif
    return {};
}


// ============================================================================
// Decoder thread count heuristic
// ============================================================================
//
// Computes a reasonable max_num_cpu_threads for nvImageCodec's internal
// threadpool.  On multi-worker deployments the total thread count across
// all workers should not exceed the physical core count to avoid
// context-switch overhead.
//
// Heuristic:  min(hardware_concurrency / 4, kHeuristicMaxThreads)
//
// The CUDA stream count is left at nvImageCodec's default because
// empirically it has limited performance impact and over-allocating
// streams can itself cause oversubscription.
//
// Overridable via CUCIM_MAX_DECODER_THREADS environment variable.
//   - value > 0 : use that exact thread count
//   - value == 0: fall back to nvImageCodec default (= num cpu cores)
//   - malformed : warn and fall through to heuristic
//
static constexpr int kHeuristicMaxThreads = 8;

static int compute_max_decoder_threads()
{
    const char* env_val = std::getenv("CUCIM_MAX_DECODER_THREADS");
    if (env_val)
    {
        char* end = nullptr;
        long val = std::strtol(env_val, &end, 10);
        if (end == env_val || *end != '\0')
        {
            cucim::print(stderr,
                "[cuslide2] WARNING: CUCIM_MAX_DECODER_THREADS='{}' is not a "
                "valid integer — ignoring and using heuristic\n", env_val);
        }
        else if (val > 0)
        {
            #ifdef DEBUG
            cucim::print("[cuslide2] CUCIM_MAX_DECODER_THREADS={}\n", val);
            #endif
            return static_cast<int>(val);
        }
        else if (val == 0)
        {
            return 0;  // explicit 0 → nvImageCodec default
        }
        else
        {
            cucim::print(stderr,
                "[cuslide2] WARNING: CUCIM_MAX_DECODER_THREADS={} is negative "
                "— ignoring and using heuristic\n", val);
        }
    }

    unsigned int hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) return 0;  // unknown → let nvImageCodec decide

    // Fair share: assume this process is one of potentially several workers.
    // Cap at kHeuristicMaxThreads to keep the threadpool bounded even on
    // high-core-count machines (e.g. 64 cores / 4 = 16 is still too many).
    int fair_share = std::min(
        std::max(1, static_cast<int>(hw_threads) / 4),
        kHeuristicMaxThreads);

    #ifdef DEBUG
    cucim::print("[nvimgcodec] max_decoder_threads heuristic: hw_threads={}, "
               "fair_share={}, cap={}\n",
               hw_threads, fair_share, kHeuristicMaxThreads);
    #endif

    return fair_share;
}


// Helper: convert typed TIFF tag value to a string representation.
static std::string tiff_tag_value_to_string(const TiffTagValue& value)
{
    return std::visit([](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>)
        {
            return "";
        }
        else if constexpr (std::is_same_v<T, std::string>)
        {
            return v;
        }
        else if constexpr (std::is_same_v<T, std::vector<int8_t>> ||
                           std::is_same_v<T, std::vector<uint8_t>>)
        {
            // Byte arrays often contain binary data (JPEG tables, raw tag data, etc.)
            // where individual byte values aren't meaningful. Just show the size.
            return std::format("[{} bytes]", v.size());
        }
        else if constexpr (std::is_same_v<T, std::vector<int16_t>> ||
                           std::is_same_v<T, std::vector<uint16_t>> ||
                           std::is_same_v<T, std::vector<int32_t>> ||
                           std::is_same_v<T, std::vector<uint32_t>> ||
                           std::is_same_v<T, std::vector<int64_t>> ||
                           std::is_same_v<T, std::vector<uint64_t>> ||
                           std::is_same_v<T, std::vector<float>> ||
                           std::is_same_v<T, std::vector<double>>)
        {
            // Print a small prefix of arrays for efficiency.
            const size_t limit = 10;
            const auto n = std::min(v.size(), limit);
            std::string result;
            for (size_t i = 0; i < n; ++i)
            {
                if (i > 0)
                {
                    result += ',';
                }
                std::format_to(std::back_inserter(result), "{}", v[i]);
            }
            if (v.size() > limit)
                result += ",...";
            return result;
        }
        else
        {
            // All remaining scalar types (int8_t, uint8_t, int16_t, ..., float, double)
            return std::format("{}", v);
        }
    }, value);
}

// RATIONAL/SRATIONAL tags arrive as numerator/denominator pairs. The pair count is
// derived from the buffer size rather than value_count, which may report either the
// number of rationals or the number of underlying LONGs.
template <typename T>
static bool extract_rational_value(const std::vector<uint8_t>& buffer, TiffTagValue& out_value)
{
    constexpr size_t pair_size = sizeof(T) * 2;
    const size_t pair_count = buffer.size() / pair_size;
    if (pair_count == 0)
    {
        return false;
    }

    const T* vals = reinterpret_cast<const T*>(buffer.data());
    auto as_double = [](T numerator, T denominator) -> double {
        return (denominator == 0) ? 0.0 : static_cast<double>(numerator) / static_cast<double>(denominator);
    };

    if (pair_count == 1)
    {
        out_value = as_double(vals[0], vals[1]);
    }
    else
    {
        std::vector<double> converted;
        converted.reserve(pair_count);
        for (size_t i = 0; i < pair_count; ++i)
        {
            converted.emplace_back(as_double(vals[2 * i], vals[2 * i + 1]));
        }
        out_value = std::move(converted);
    }
    return true;
}

// Unified extraction function: handles both single values and arrays.
template <typename T>
static bool extract_tag_value(const std::vector<uint8_t>& buffer, int value_count, TiffTagValue& out_value)
{
    if (value_count == 1)
    {
        T val = *reinterpret_cast<const T*>(buffer.data());
        out_value = val;
        return true;
    }
    else if (value_count > 1)
    {
        const T* vals = reinterpret_cast<const T*>(buffer.data());
        out_value = std::vector<T>(vals, vals + value_count);
        return true;
    }
    return false;
}

// ============================================================================
// NvImageCodecTiffParserManager Implementation
// ============================================================================

NvImageCodecTiffParserManager::NvImageCodecTiffParserManager()
    : instance_(nullptr), decoder_(nullptr), initialized_(false)
{
    try
    {
        // Check the library before using any of it.  This constructor is the
        // one place every read path passes through exactly once, so an
        // unsupported install is reported here rather than as a confusing
        // failure inside a later decode.
        std::string version_error = check_nvimgcodec_runtime_version();
        if (!version_error.empty())
        {
            status_message_ = std::move(version_error);
            #ifdef DEBUG
            cucim::print("⚠️  {}\n", status_message_);
            #endif // DEBUG
            return;
        }

        // Create nvImageCodec instance for TIFF parsing (separate from decoder instance)
        //
        // Auto-detect extension modules path so nvImageCodec can find its codec
        // plugins (libtiff_ext.so, libnvjpeg_ext.so, etc.) regardless of install
        // method (conda, pip, or system).
        std::string ext_path = detect_nvimgcodec_extensions_path();

        nvimgcodecInstanceCreateInfo_t create_info{};
        create_info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        create_info.struct_size = sizeof(nvimgcodecInstanceCreateInfo_t);
        create_info.struct_next = nullptr;
        create_info.load_builtin_modules = 1;       // Load JPEG, PNG, etc.
        create_info.load_extension_modules = 1;     // Load JPEG2K, TIFF, etc.
        create_info.extension_modules_path = ext_path.empty() ? nullptr : ext_path.c_str();
        create_info.create_debug_messenger = 0;     // Disable debug for TIFF parser
        create_info.debug_messenger_desc = nullptr;
        create_info.message_severity = 0;
        create_info.message_category = 0;

        #ifdef DEBUG
        if (!ext_path.empty())
        {
            cucim::print("  nvImageCodec extensions path: {}\n", ext_path);
        }
        #endif

        nvimgcodecStatus_t status = nvimgcodecInstanceCreate(&instance_, &create_info);

        if (status != NVIMGCODEC_STATUS_SUCCESS)
        {
            status_message_ = std::format("Failed to create nvImageCodec instance for TIFF parsing (status: {})",
                                         static_cast<int>(status));
            #ifdef DEBUG
            cucim::print("⚠️  {}\n", status_message_);
            #endif // DEBUG
            return;
        }

        // Create the primary decoder used for both metadata extraction and
        // image decoding (GPU + CPU output).  Using NVIMGCODEC_DEVICE_CURRENT
        // enables GPU backends (libnvtiff_ext, etc.) so the decoder can handle
        // JPEG-compressed TIFF.  For CPU output requests the caller sets
        // buffer_kind = STRIDED_HOST, and nvImageCodec decodes on the GPU then
        // copies the result back to host memory automatically.
        nvimgcodecExecutionParams_t exec_params{};
        exec_params.struct_type = NVIMGCODEC_STRUCTURE_TYPE_EXECUTION_PARAMS;
        exec_params.struct_size = sizeof(nvimgcodecExecutionParams_t);
        exec_params.struct_next = nullptr;
        exec_params.device_allocator = nullptr;
        exec_params.pinned_allocator = nullptr;
        exec_params.max_num_cpu_threads = compute_max_decoder_threads();
        exec_params.executor = nullptr;
        exec_params.device_id = NVIMGCODEC_DEVICE_CURRENT;  // GPU-enabled for decode + metadata
        exec_params.pre_init = 0;
        exec_params.skip_pre_sync = 0;
        exec_params.num_backends = 0;   // 0 = allow all backends (GPU + CPU)
        exec_params.backends = nullptr;

        status = nvimgcodecDecoderCreate(instance_, &decoder_, &exec_params, nullptr);
        if (status != NVIMGCODEC_STATUS_SUCCESS)
        {
            // If CUDA initialization is unavailable (for example, no GPU device
            // in the current runtime), retry with CPU-only decoder so metadata
            // extraction and CPU decode paths can still run.
            exec_params.device_id = NVIMGCODEC_DEVICE_CPU_ONLY;
            status = nvimgcodecDecoderCreate(instance_, &decoder_, &exec_params, nullptr);
            if (status != NVIMGCODEC_STATUS_SUCCESS)
            {
                nvimgcodecInstanceDestroy(instance_);
                instance_ = nullptr;
                status_message_ = std::format("Failed to create decoder for metadata extraction (status: {})",
                                             static_cast<int>(status));
                #ifdef DEBUG
                cucim::print("⚠️  {}\n", status_message_);
                #endif // DEBUG
                return;
            }
            status_message_ = "nvImageCodec TIFF parser initialized in CPU-only mode";
            cpu_only_mode_ = true;
        }

        initialized_ = true;
        if (status_message_.empty())
        {
            status_message_ = "nvImageCodec TIFF parser initialized successfully (with metadata extraction support)";
        }
        #ifdef DEBUG
        cucim::print("✅ {}\n", status_message_);
        #endif // DEBUG

        // The decoder and instance are intentionally not torn down at process exit.
        // Registering an atexit handler after nvimgcodecDecoderCreate does not make
        // the teardown safe: the CUDA driver releases its own state on a schedule
        // that cannot be ordered against libc exit handlers, so
        // nvimgcodecDecoderDestroy intermittently frees pointers the driver has
        // already reclaimed and aborts in free() inside libcuda. Both orderings
        // were observed to abort. These are process-lifetime singletons, so letting
        // the OS and the driver reclaim them at exit is the reliable choice.
        // shutdown() remains available for callers that need to release the decoder
        // deterministically while CUDA is still up.
    }
    catch (const std::exception& e)
    {
        status_message_ = std::format("nvImageCodec TIFF parser initialization exception: {}", e.what());
        #ifdef DEBUG
        cucim::print("❌ {}\n", status_message_);
        #endif // DEBUG
        initialized_ = false;
    }
}

nvimgcodecDecoder_t NvImageCodecTiffParserManager::get_decoder_for(const IfdInfo& ifd_info)
{
    const auto compression = ifd_info.tiff_tags.find("COMPRESSION");
    const bool compression_known =
        compression != ifd_info.tiff_tags.end() && std::holds_alternative<uint16_t>(compression->second);
    const bool needs_gpu_decoder =
        (ifd_info.codec == "jpeg2000") || (ifd_info.codec == "tiff" && !compression_known);
    if (!needs_gpu_decoder || !initialized_ || cpu_only_mode_)
    {
        return decoder_;
    }

    std::lock_guard<std::mutex> lock(gpu_only_decoder_mutex_);
    if (!gpu_only_decoder_created_)
    {
        gpu_only_decoder_created_ = true;

        nvimgcodecBackend_t backends[3]{};
        const nvimgcodecBackendKind_t kinds[3] = {NVIMGCODEC_BACKEND_KIND_GPU_ONLY,
                                                  NVIMGCODEC_BACKEND_KIND_HYBRID_CPU_GPU,
                                                  NVIMGCODEC_BACKEND_KIND_HW_GPU_ONLY};
        for (int i = 0; i < 3; ++i)
        {
            backends[i].struct_type = NVIMGCODEC_STRUCTURE_TYPE_BACKEND;
            backends[i].struct_size = sizeof(nvimgcodecBackend_t);
            backends[i].struct_next = nullptr;
            backends[i].kind = kinds[i];
            backends[i].params.struct_type = NVIMGCODEC_STRUCTURE_TYPE_BACKEND_PARAMS;
            backends[i].params.struct_size = sizeof(nvimgcodecBackendParams_t);
            backends[i].params.struct_next = nullptr;
            backends[i].params.load_hint = 1.0f;
            backends[i].params.load_hint_policy = NVIMGCODEC_LOAD_HINT_POLICY_FIXED;
        }

        nvimgcodecExecutionParams_t exec_params{};
        exec_params.struct_type = NVIMGCODEC_STRUCTURE_TYPE_EXECUTION_PARAMS;
        exec_params.struct_size = sizeof(nvimgcodecExecutionParams_t);
        exec_params.struct_next = nullptr;
        exec_params.max_num_cpu_threads = compute_max_decoder_threads();
        exec_params.device_id = NVIMGCODEC_DEVICE_CURRENT;
        exec_params.num_backends = 3;
        exec_params.backends = backends;

        if (nvimgcodecDecoderCreate(instance_, &gpu_only_decoder_, &exec_params, nullptr) !=
            NVIMGCODEC_STATUS_SUCCESS)
        {
            gpu_only_decoder_ = nullptr;
        }
    }
    // If the decoder could not be created, use the default one.
    return gpu_only_decoder_ ? gpu_only_decoder_ : decoder_;
}

void NvImageCodecTiffParserManager::shutdown()
{
    if (!initialized_)
    {
        return;  // Nothing to clean up, or already shut down
    }

    #ifdef DEBUG
    cucim::print("[nvimgcodec] Shutting down NvImageCodecTiffParserManager...\n");
    #endif

    if (decoder_)
    {
        nvimgcodecDecoderDestroy(decoder_);
        decoder_ = nullptr;
    }

    if (instance_)
    {
        nvimgcodecInstanceDestroy(instance_);
        instance_ = nullptr;
    }

    initialized_ = false;

    #ifdef DEBUG
    cucim::print("[nvimgcodec] Shutdown complete.\n");
    #endif
}

NvImageCodecTiffParserManager::~NvImageCodecTiffParserManager()
{
    // Not reached at process exit: instance() intentionally leaks the singleton so
    // that teardown is driven solely by the atexit() handler, which is sequenced
    // before the CUDA driver's own cleanup. Kept for completeness if an instance is
    // ever destroyed explicitly while CUDA is still up. shutdown() is idempotent.
    shutdown();
}

// ============================================================================
// TiffFileParser Implementation
// ============================================================================

TiffFileParser::TiffFileParser(const std::string& file_path)
    : file_path_(file_path), initialized_(false),
      main_code_stream_(nullptr)
{
    auto& manager = NvImageCodecTiffParserManager::instance();

    if (!manager.is_available())
    {
        throw std::runtime_error(std::format("nvImageCodec not available: {}",
                                            manager.get_status()));
    }

    // Step 1: Create code stream from TIFF file
    nvimgcodecStatus_t status = nvimgcodecCodeStreamCreateFromFile(
        manager.get_instance(),
        &main_code_stream_,
        file_path.c_str(),
        nullptr
    );

    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        // Clean up if code stream was created despite error
        // (nvimgcodecCodeStreamCreateFromFile may allocate even on failure)
        if (main_code_stream_)
        {
            nvimgcodecCodeStreamDestroy(main_code_stream_);
            main_code_stream_ = nullptr;
        }
        throw std::runtime_error(std::format("Failed to create code stream from file: {} (status: {})",
                                            file_path, static_cast<int>(status)));
    }

    #ifdef DEBUG
    cucim::print("✅ Opened TIFF file: {}\n", file_path);
    #endif // DEBUG

    // Step 2: Parse TIFF structure (metadata only)
    if (!parse_tiff_structure())
    {
        // Cleanup before throwing
        if (main_code_stream_)
        {
            nvimgcodecCodeStreamDestroy(main_code_stream_);
            main_code_stream_ = nullptr;
        }
        throw std::runtime_error(parse_error_);
    }

    initialized_ = true;
    #ifdef DEBUG
    cucim::print("✅ TIFF parser initialized with {} IFDs\n", ifd_infos_.size());
    #endif // DEBUG
}

TiffFileParser::~TiffFileParser()
{
    // Destroy sub-code streams first
    for (auto& ifd_info : ifd_infos_)
    {
        if (ifd_info.sub_code_stream)
        {
            nvimgcodecCodeStreamDestroy(ifd_info.sub_code_stream);
            ifd_info.sub_code_stream = nullptr;
        }
    }

    // Then destroy main code stream
    if (main_code_stream_)
    {
        nvimgcodecCodeStreamDestroy(main_code_stream_);
        main_code_stream_ = nullptr;
    }

    ifd_infos_.clear();
}

bool TiffFileParser::parse_tiff_structure()
{
    // Get TIFF structure information
    nvimgcodecCodeStreamInfo_t stream_info{};
    stream_info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_INFO;
    stream_info.struct_size = sizeof(nvimgcodecCodeStreamInfo_t);
    stream_info.struct_next = nullptr;

    nvimgcodecStatus_t status = nvimgcodecCodeStreamGetCodeStreamInfo(
        main_code_stream_, &stream_info);

    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        parse_error_ = std::format("Failed to get code stream info (status: {})",
                                   static_cast<int>(status));
        return false;
    }

    uint32_t num_ifds = stream_info.num_images;
    #ifdef DEBUG
    cucim::print("  TIFF has {} IFDs (resolution levels)\n", num_ifds);
    #endif // DEBUG

    if (stream_info.codec_name[0] != '\0')
    {
        #ifdef DEBUG
        cucim::print("  Codec: {}\n", stream_info.codec_name);
        #endif // DEBUG
    }

    int substream_failures = 0;
    int image_info_failures = 0;
    int first_substream_status = 0;
    int first_image_info_status = 0;

    // Top-level IFDs come first so their positions match the IFD numbers OME TiffData
    // refers to; SubIFDs are appended as each parent reveals them.
    struct PendingIfd
    {
        uint32_t index;
        uint64_t bitstream_offset;
        int32_t parent;
    };
    std::vector<PendingIfd> pending;
    pending.reserve(num_ifds);
    for (uint32_t i = 0; i < num_ifds; ++i)
    {
        pending.push_back({ i, 0, -1 });
    }
    std::unordered_set<uint64_t> visited_offsets;

    for (size_t p = 0; p < pending.size(); ++p)
    {
        const PendingIfd entry = pending[p];
        const uint32_t i = entry.index;
        IfdInfo ifd_info;
        ifd_info.index = i;
        ifd_info.bitstream_offset = entry.bitstream_offset;
        ifd_info.parent = entry.parent;

        // Create view for this IFD
        nvimgcodecCodeStreamView_t view{};
        view.struct_type = NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_VIEW;
        view.struct_size = sizeof(nvimgcodecCodeStreamView_t);
        view.struct_next = nullptr;
        select_ifd(view, ifd_info);
        view.region.struct_type = NVIMGCODEC_STRUCTURE_TYPE_REGION;
        view.region.struct_size = sizeof(nvimgcodecRegion_t);
        view.region.struct_next = nullptr;
        view.region.ndim = 0; // No ROI for parser-time IFD discovery.

        // Get sub-code stream for this IFD
        status = nvimgcodecCodeStreamGetSubCodeStream(main_code_stream_,
                                                      &ifd_info.sub_code_stream,
                                                      &view);

        if (status != NVIMGCODEC_STATUS_SUCCESS)
        {
            ++substream_failures;
            if (first_substream_status == 0)
            {
                first_substream_status = static_cast<int>(status);
            }
            #ifdef DEBUG
            cucim::print("❌ Failed to get sub-code stream for IFD {} (status: {})\n",
                      i, static_cast<int>(status));
            #endif // DEBUG
            #ifdef DEBUG
            cucim::print("   This IFD will be SKIPPED and cannot be decoded.\n");
            #endif // DEBUG
            // Set sub_code_stream to nullptr explicitly to mark as invalid
            ifd_info.sub_code_stream = nullptr;
            continue;
        }

        // Get image information for this IFD
        nvimgcodecImageInfo_t image_info{};
        image_info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO;
        image_info.struct_size = sizeof(nvimgcodecImageInfo_t);
        image_info.struct_next = nullptr;

        status = nvimgcodecCodeStreamGetImageInfo(ifd_info.sub_code_stream, &image_info);

        if (status != NVIMGCODEC_STATUS_SUCCESS)
        {
            ++image_info_failures;
            if (first_image_info_status == 0)
            {
                first_image_info_status = static_cast<int>(status);
            }
            #ifdef DEBUG
            cucim::print("❌ Failed to get image info for IFD {} (status: {})\n",
                      i, static_cast<int>(status));
            #endif // DEBUG
            #ifdef DEBUG
            cucim::print("   This IFD will be SKIPPED and cannot be decoded.\n");
            #endif // DEBUG
            // Clean up the sub_code_stream before continuing
            if (ifd_info.sub_code_stream)
            {
                nvimgcodecCodeStreamDestroy(ifd_info.sub_code_stream);
                ifd_info.sub_code_stream = nullptr;
            }
            continue;
        }

        // Extract IFD metadata
        ifd_info.width = image_info.plane_info[0].width;
        ifd_info.height = image_info.plane_info[0].height;
        ifd_info.num_channels = image_info.num_planes;

        // Extract bits per sample from sample type
        // sample_type encoding: bytes_per_element = (type >> 11) & 0xFF
        // Convert bytes to bits
        auto sample_type = image_info.plane_info[0].sample_type;
        int bytes_per_element = (static_cast<unsigned int>(sample_type) >> 11) & 0xFF;
        ifd_info.bits_per_sample = bytes_per_element * 8;  // Convert bytes to bits

        // NOTE: image_info.codec_name typically contains "tiff" (the container format)
        // We need to determine the actual compression codec (jpeg2000, jpeg, etc.)
        if (image_info.codec_name[0] != '\0')
        {
            ifd_info.codec = image_info.codec_name;
        }

        // Extract metadata for this IFD using nvimgcodecDecoderGetMetadata
        // Extract vendor-specific metadata (Aperio, Philips, etc.)
        extract_ifd_metadata(ifd_info);

        // Extract TIFF metadata using available methods
        extract_tiff_tags(ifd_info);

        // codec_name reports "tiff" (the container format) rather than the
        // compression type, so compression is inferred from the TIFF tags below.

        if (ifd_info.codec == "tiff")
        {
            // Try to infer compression from TIFF metadata first
            bool compression_inferred = false;

            // Check if we have TIFF Compression tag (stored as typed value)
            auto compression_it = ifd_info.tiff_tags.find("COMPRESSION");
            if (compression_it != ifd_info.tiff_tags.end())
            {
                // COMPRESSION tag is always SHORT (uint16_t) per TIFF spec
                if (std::holds_alternative<uint16_t>(compression_it->second))
                {
                    uint16_t compression_value = std::get<uint16_t>(compression_it->second);

                    switch (compression_value)
                    {
                        case 1:    // COMPRESSION_NONE
                            // Keep as "tiff" for uncompressed
                            #ifdef DEBUG
                            cucim::print("  ℹ️  Detected uncompressed TIFF\n");
                            #endif // DEBUG
                            compression_inferred = true;
                            break;
                        case 5:    // COMPRESSION_LZW
                            ifd_info.codec = "tiff";  // nvImageCodec handles as tiff
                            compression_inferred = true;
                            #ifdef DEBUG
                            cucim::print("  ℹ️  Detected LZW compression (TIFF codec)\n");
                            #endif // DEBUG
                            break;
                        case 7:    // COMPRESSION_JPEG
                            ifd_info.codec = "jpeg";  // Use JPEG decoder!
                            compression_inferred = true;
                            #ifdef DEBUG
                            cucim::print("  ℹ️  Detected JPEG compression → using JPEG codec\n");
                            #endif // DEBUG
                            break;
                        case 8:    // COMPRESSION_DEFLATE (Adobe-style)
                        case 32946: // COMPRESSION_DEFLATE (old-style)
                            ifd_info.codec = "tiff";
                            compression_inferred = true;
                            #ifdef DEBUG
                            cucim::print("  ℹ️  Detected DEFLATE compression (TIFF codec)\n");
                            #endif // DEBUG
                            break;
                        case 33003: // Aperio JPEG2000 YCbCr
                        case 33005: // Aperio JPEG2000 RGB
                        case 34712: // JPEG2000
                            ifd_info.codec = "jpeg2000";
                            compression_inferred = true;
                            #ifdef DEBUG
                            cucim::print("  ℹ️  Detected JPEG2000 compression\n");
                            #endif // DEBUG
                            break;
                        default:
                            #ifdef DEBUG
                            cucim::print("  ⚠️  Unknown TIFF compression value: {}\n", compression_value);
                            #endif // DEBUG
                            break;
                    }
                }
                else
                {
                    #ifdef DEBUG
                    cucim::print("  ⚠️  COMPRESSION tag is not uint16_t (unexpected type)\n");
                    #endif // DEBUG
                }
            }

            // Fallback to filename-based heuristics if metadata didn't help
            if (!compression_inferred)
            {
                // Aperio JPEG2000 files typically have "JP2K" in filename
                if (file_path_.find("JP2K") != std::string::npos ||
                    file_path_.find("jp2k") != std::string::npos)
                {
                    ifd_info.codec = "jpeg2000";
                    #ifdef DEBUG
                    cucim::print("  ℹ️  Inferred codec 'jpeg2000' from filename (JP2K pattern)\n");
                    #endif // DEBUG
                    compression_inferred = true;
                }
            }

            // Warning if we still couldn't infer compression
            if (!compression_inferred && ifd_info.tiff_tags.empty())
            {
                #ifdef DEBUG
                cucim::print("  ⚠️  Warning: codec is 'tiff' but could not infer compression.\n");
                cucim::print("     File: {}\n", file_path_);
                #endif
            }
        }

        nvimgcodecCodeStreamInfoTiffExt_t tiff_info{};
        tiff_info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_TIFF_CODE_STREAM_INFO;
        tiff_info.struct_size = sizeof(nvimgcodecCodeStreamInfoTiffExt_t);
        tiff_info.struct_next = nullptr;
        nvimgcodecCodeStreamInfo_t ifd_stream_info{};
        ifd_stream_info.struct_type = NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_INFO;
        ifd_stream_info.struct_size = sizeof(nvimgcodecCodeStreamInfo_t);
        ifd_stream_info.struct_next = &tiff_info;
        if (nvimgcodecCodeStreamGetCodeStreamInfo(ifd_info.sub_code_stream, &ifd_stream_info) ==
            NVIMGCODEC_STATUS_SUCCESS)
        {
            if (tiff_info.ifd_offset != 0)
            {
                visited_offsets.insert(tiff_info.ifd_offset);
            }
            const uint32_t subifd_count =
                std::min<uint32_t>(tiff_info.subifd_count, NVIMGCODEC_MAX_SUBIFD_OFFSETS);
            ifd_info.subifd_offsets.assign(tiff_info.subifd_offsets, tiff_info.subifd_offsets + subifd_count);
        }

        const auto position = static_cast<int32_t>(ifd_infos_.size());
        for (uint64_t offset : ifd_info.subifd_offsets)
        {
            // A malformed file can point a SubIFD back at an IFD already listed.
            if (offset != 0 && visited_offsets.insert(offset).second)
            {
                pending.push_back({ 0, offset, position });
            }
        }
        if (ifd_info.parent >= 0)
        {
            ifd_infos_[ifd_info.parent].subifds.push_back(static_cast<uint32_t>(position));
        }

        ifd_infos_.push_back(std::move(ifd_info));
    }

    // Report parsing results
    if (ifd_infos_.size() == pending.size())
    {
        #ifdef DEBUG
        cucim::print("✅ TIFF parser initialized with {} IFDs (all successful)\n", ifd_infos_.size());
        #endif // DEBUG
    }
    else
    {
        #ifdef DEBUG
        cucim::print("⚠️  TIFF parser initialized with {} IFDs ({} out of {} total)\n",
                  ifd_infos_.size(), ifd_infos_.size(), pending.size());
        #endif // DEBUG
        #ifdef DEBUG
        cucim::print("   {} IFDs were skipped due to parsing errors\n", pending.size() - ifd_infos_.size());
        #endif // DEBUG
    }

    if (ifd_infos_.empty())
    {
        parse_error_ = std::format(
            "Failed to parse TIFF IFDs via nvImageCodec: num_images={}, "
            "substream_failures={} (first_status={}), image_info_failures={} (first_status={})",
            num_ifds,
            substream_failures,
            first_substream_status,
            image_info_failures,
            first_image_info_status);
        return false;
    }

    return true;
}

void TiffFileParser::extract_ifd_metadata(IfdInfo& ifd_info)
{
    auto& manager = NvImageCodecTiffParserManager::instance();

    #ifdef DEBUG
    cucim::print("🔍 Extracting metadata for IFD[{}]...\n", ifd_info.index);
    #endif

    if (!manager.get_decoder() || !ifd_info.sub_code_stream)
    {
        #ifdef DEBUG
        if (!manager.get_decoder()) {
            cucim::print("  ⚠️  Decoder not available\n");
        }
        if (!ifd_info.sub_code_stream) {
            cucim::print("  ⚠️  No sub-code stream for this IFD\n");
        }
        #endif
        return;  // No decoder or stream available
    }

    // Step 1: Get metadata count (first call with nullptr)
    int metadata_count = 0;
    nvimgcodecStatus_t status = nvimgcodecDecoderGetMetadata(
        manager.get_decoder(),
        ifd_info.sub_code_stream,
        nullptr,  // First call: get count only
        &metadata_count
    );

    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        #ifdef DEBUG
        cucim::print("  ⚠️  Metadata query failed with status: {}\n", static_cast<int>(status));
        #endif
        return;
    }

    if (metadata_count == 0)
    {
        #ifdef DEBUG
        cucim::print("  ℹ️  No metadata entries found for this IFD\n");
        #endif
        return;  // No metadata
    }

    #ifdef DEBUG
    cucim::print("  ✅ Found {} metadata entries for IFD[{}]\n", metadata_count, ifd_info.index);
    #endif

    // Step 2: Allocate metadata structures AND blobs
    // nvImageCodec requires us to allocate buffers based on buffer_size from first call
    std::vector<nvimgcodecMetadata_t> metadata_structs(metadata_count);
    std::vector<nvimgcodecMetadata_t*> metadata_ptrs(metadata_count);
    std::vector<IfdInfo::MetadataBlob> metadata_blobs(metadata_count);  // Final storage (no copy needed!)

    // First, query to get buffer sizes (metadata structs must be initialized)
    for (int i = 0; i < metadata_count; i++)
    {
        metadata_structs[i].struct_type = NVIMGCODEC_STRUCTURE_TYPE_METADATA;
        metadata_structs[i].struct_size = sizeof(nvimgcodecMetadata_t);
        metadata_structs[i].struct_next = nullptr;
        metadata_structs[i].buffer = nullptr;  // Query mode: get sizes
        metadata_structs[i].buffer_size = 0;
        metadata_ptrs[i] = &metadata_structs[i];
    }

    // Query call to get buffer sizes
    status = nvimgcodecDecoderGetMetadata(
        manager.get_decoder(),
        ifd_info.sub_code_stream,
        metadata_ptrs.data(),
        &metadata_count
    );

    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        #ifdef DEBUG
        cucim::print("  ⚠️  Failed to query metadata sizes (status: {})\n", static_cast<int>(status));
        #endif
        return;
    }

    // Now allocate final blob storage and point nvImageCodec directly to it (no copy!)
    for (int i = 0; i < metadata_count; i++)
    {
        size_t required_size = metadata_structs[i].buffer_size;
        if (required_size > 0)
        {
            // Pre-allocate blob data and point nvImageCodec buffer directly to it
            metadata_blobs[i].data.resize(required_size);
            metadata_structs[i].buffer = metadata_blobs[i].data.data();  // Decode directly into final destination!
            #ifdef DEBUG
            cucim::print("    📦 Allocated {} bytes for metadata[{}]\n", required_size, i);
            #endif
        }
    }

    // Step 3: Get actual metadata content (decoding directly into final blobs - no copy!)
    status = nvimgcodecDecoderGetMetadata(
        manager.get_decoder(),
        ifd_info.sub_code_stream,
        metadata_ptrs.data(),
        &metadata_count
    );

    if (status != NVIMGCODEC_STATUS_SUCCESS)
    {
        #ifdef DEBUG
        cucim::print("  ⚠️  Failed to retrieve metadata content (status: {})\n", static_cast<int>(status));
        #endif
        return;
    }

    #ifdef DEBUG
    cucim::print("  ✅ Successfully retrieved {} metadata entries with content\n", metadata_count);
    #endif

    // Step 4: Move blobs into metadata_blobs map (no copy - just move!)
    for (int j = 0; j < metadata_count; ++j)
    {
        if (!metadata_ptrs[j]) {
            continue;
        }

        nvimgcodecMetadata_t* metadata = metadata_ptrs[j];

        // Extract metadata fields
        int kind = metadata->kind;
        int format = metadata->format;
        size_t buffer_size = metadata->buffer_size;

        #ifdef DEBUG
        const char* kind_name = "UNKNOWN";
        switch (kind) {
            case NVIMGCODEC_METADATA_KIND_UNKNOWN: kind_name = "UNKNOWN"; break;
            case NVIMGCODEC_METADATA_KIND_EXIF: kind_name = "EXIF"; break;
            case NVIMGCODEC_METADATA_KIND_GEO: kind_name = "GEO"; break;
            case NVIMGCODEC_METADATA_KIND_MED_APERIO: kind_name = "MED_APERIO"; break;
            case NVIMGCODEC_METADATA_KIND_MED_PHILIPS: kind_name = "MED_PHILIPS"; break;
            case NVIMGCODEC_METADATA_KIND_MED_VENTANA: kind_name = "MED_VENTANA"; break;
            case NVIMGCODEC_METADATA_KIND_MED_LEICA: kind_name = "MED_LEICA"; break;
            case NVIMGCODEC_METADATA_KIND_MED_TRESTLE: kind_name = "MED_TRESTLE"; break;
        }
        cucim::print("    Metadata[{}]: kind={} ({}), format={}, size={}\n",
                  j, kind, kind_name, format, buffer_size);
        #endif

        // Move blob into metadata_blobs map (no copy!)
        if (buffer_size > 0)
        {
            metadata_blobs[j].format = format;

            // Get data pointer BEFORE moving (crucial!)
            const uint8_t* data_ptr = metadata_blobs[j].data.data();

            // Special handling: extract ImageDescription if it's a text format
            // nvimgcodecMetadataFormat_t: RAW=0, XML=1, JSON=2, etc.
            // For RAW format, treat as text if it looks like ASCII
            if (kind == NVIMGCODEC_METADATA_KIND_MED_APERIO && ifd_info.image_description.empty())
            {
                // Aperio metadata is typically in RAW format as text
                ifd_info.image_description.assign(data_ptr, data_ptr + buffer_size);
                #ifdef DEBUG
                cucim::print("  ✅ Extracted Aperio ImageDescription ({} bytes)\n", buffer_size);
                #endif
            }
            else if (kind == NVIMGCODEC_METADATA_KIND_MED_PHILIPS && ifd_info.image_description.empty())
            {
                ifd_info.image_description.assign(data_ptr, data_ptr + buffer_size);
                #ifdef DEBUG
                cucim::print("  ✅ Extracted Philips ImageDescription XML ({} bytes)\n", buffer_size);
                if (buffer_size > 0) {
                    std::string preview(data_ptr, data_ptr + std::min(buffer_size, size_t(100)));
                    cucim::print("     XML preview: {}...\n", preview);
                }
                #endif
            }
            else if (kind == NVIMGCODEC_METADATA_KIND_MED_VENTANA && ifd_info.image_description.empty())
            {
                ifd_info.image_description.assign(data_ptr, data_ptr + buffer_size);
                #ifdef DEBUG
                cucim::print("  ✅ Extracted Ventana metadata ({} bytes)\n", buffer_size);
                #endif
            }
            else if (kind == NVIMGCODEC_METADATA_KIND_MED_LEICA && ifd_info.image_description.empty())
            {
                ifd_info.image_description.assign(data_ptr, data_ptr + buffer_size);
                #ifdef DEBUG
                cucim::print("  ✅ Extracted Leica metadata ({} bytes)\n", buffer_size);
                #endif
            }
            else if (kind == NVIMGCODEC_METADATA_KIND_MED_TRESTLE && ifd_info.image_description.empty())
            {
                ifd_info.image_description.assign(data_ptr, data_ptr + buffer_size);
                #ifdef DEBUG
                cucim::print("  ✅ Extracted Trestle metadata ({} bytes)\n", buffer_size);
                #endif
            }

            // NOW move the blob (after we're done using it!)
            ifd_info.metadata_blobs[kind] = std::move(metadata_blobs[j]);
        }
    }

}

const IfdInfo& TiffFileParser::get_ifd(uint32_t index) const
{
    if (index >= ifd_infos_.size())
    {
        throw std::out_of_range(std::format("IFD index {} out of range (have {} IFDs)",
                                           index, ifd_infos_.size()));
    }
    return ifd_infos_[index];
}

std::string TiffFileParser::get_tiff_tag(uint32_t ifd_index, const std::string& tag_name) const
{
    if (ifd_index >= ifd_infos_.size()) {
        return "";
    }

    auto it = ifd_infos_[ifd_index].tiff_tags.find(tag_name);
    if (it != ifd_infos_[ifd_index].tiff_tags.end()) {
        return tiff_tag_value_to_string(it->second);
    }

    return "";
}

void TiffFileParser::extract_tiff_tags(IfdInfo& ifd_info)
{
    auto& manager = NvImageCodecTiffParserManager::instance();

    if (!manager.get_decoder())
    {
        #ifdef DEBUG
        cucim::print("  ⚠️  Cannot extract TIFF tags: decoder not available\n");
        #endif // DEBUG
        return;
    }

    if (!ifd_info.sub_code_stream)
    {
        #ifdef DEBUG
        cucim::print("  ⚠️  Cannot extract TIFF tags: sub_code_stream is null\n");
        #endif // DEBUG
        return;
    }

    // ========================================================================
    // Direct TIFF Tag Retrieval by ID
    // ========================================================================
    // Query a fixed set of common TIFF tags individually. Not all tags exist on all IFDs.

    std::vector<std::pair<uint16_t, std::string>> tiff_tags_to_query = {
        {254, "SUBFILETYPE"},
        {256, "IMAGEWIDTH"},
        {257, "IMAGELENGTH"},
        {258, "BITSPERSAMPLE"},
        {259, "COMPRESSION"},
        {262, "PHOTOMETRIC"},
        {270, "IMAGEDESCRIPTION"},
        {271, "MAKE"},
        {272, "MODEL"},
        {277, "SAMPLESPERPIXEL"},
        {282, "XRESOLUTION"},
        {283, "YRESOLUTION"},
        {296, "RESOLUTIONUNIT"},
        {305, "SOFTWARE"},
        {306, "DATETIME"},
        {322, "TILEWIDTH"},
        {323, "TILELENGTH"},
        {330, "SUBIFD"},
        {339, "SAMPLEFORMAT"},
        {347, "JPEGTABLES"},
    };

    int extracted_count = 0;

    for (const auto& [tag_id, tag_name] : tiff_tags_to_query)
    {
        nvimgcodecMetadata_t metadata{};
        metadata.struct_type = NVIMGCODEC_STRUCTURE_TYPE_METADATA;
        metadata.struct_size = sizeof(nvimgcodecMetadata_t);
        metadata.struct_next = nullptr;
        metadata.kind = NVIMGCODEC_METADATA_KIND_TIFF_TAG;
        metadata.id = tag_id;
        metadata.buffer = nullptr;
        metadata.buffer_size = 0;

        nvimgcodecMetadata_t* metadata_ptr = &metadata;
        int metadata_count = 1;

        // First call: query buffer size
        nvimgcodecStatus_t status = nvimgcodecDecoderGetMetadata(
            manager.get_decoder(), ifd_info.sub_code_stream, &metadata_ptr, &metadata_count);

        if (status != NVIMGCODEC_STATUS_SUCCESS || metadata.buffer_size == 0)
        {
            // Tag not present or not queryable for this IFD.
            continue;
        }

        std::vector<uint8_t> buffer(metadata.buffer_size);
        metadata.buffer = buffer.data();

        // Second call: retrieve actual value
        status = nvimgcodecDecoderGetMetadata(
            manager.get_decoder(), ifd_info.sub_code_stream, &metadata_ptr, &metadata_count);

        if (status != NVIMGCODEC_STATUS_SUCCESS || metadata.buffer_size == 0)
        {
            continue;
        }

        TiffTagValue tag_value;

        switch (metadata.value_type)
        {
            case NVIMGCODEC_METADATA_VALUE_TYPE_ASCII:
            {
                std::string str_val;
                str_val.assign(reinterpret_cast<const char*>(buffer.data()), metadata.buffer_size);
                while (!str_val.empty() && str_val.back() == '\0') str_val.pop_back();
                if (!str_val.empty()) tag_value = std::move(str_val);
                break;
            }
            case NVIMGCODEC_METADATA_VALUE_TYPE_SHORT:
                extract_tag_value<uint16_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_LONG:
                extract_tag_value<uint32_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_BYTE:
                if (metadata.value_count == 1) tag_value = buffer[0];
                else tag_value = std::vector<uint8_t>(buffer.begin(), buffer.begin() + metadata.buffer_size);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_SBYTE:
            {
                const int8_t* signed_data = reinterpret_cast<const int8_t*>(buffer.data());
                if (metadata.value_count == 1) tag_value = signed_data[0];
                else tag_value = std::vector<int8_t>(signed_data, signed_data + metadata.value_count);
                break;
            }
            case NVIMGCODEC_METADATA_VALUE_TYPE_UNDEFINED:
                tag_value = std::vector<uint8_t>(buffer.begin(), buffer.begin() + metadata.buffer_size);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_SSHORT:
                extract_tag_value<int16_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_SLONG:
                extract_tag_value<int32_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_RATIONAL:
                extract_rational_value<uint32_t>(buffer, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_SRATIONAL:
                extract_rational_value<int32_t>(buffer, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_LONG8:
            case NVIMGCODEC_METADATA_VALUE_TYPE_IFD8:
                extract_tag_value<uint64_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_SLONG8:
                extract_tag_value<int64_t>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_FLOAT:
                extract_tag_value<float>(buffer, metadata.value_count, tag_value);
                break;
            case NVIMGCODEC_METADATA_VALUE_TYPE_DOUBLE:
                extract_tag_value<double>(buffer, metadata.value_count, tag_value);
                break;
            default:
                if (metadata.buffer_size > 0)
                {
                    size_t store_size = metadata.buffer_size;
                    if (max_binary_tag_size_ > 0 && metadata.buffer_size > max_binary_tag_size_)
                    {
                        store_size = max_binary_tag_size_;
                    }
                    tag_value = std::vector<uint8_t>(buffer.begin(), buffer.begin() + store_size);
                }
                break;
        }

        if (!std::holds_alternative<std::monostate>(tag_value))
        {
            ifd_info.tiff_tags[tag_name] = std::move(tag_value);
            extracted_count++;
        }
    }

    // Tag retrieval goes through the nvImageCodec decoder, so it yields nothing when no
    // decoder can be created (for example, no usable CUDA device). Without tags there is
    // no ImageDescription, which silently disables OME and vendor format detection.
    // Report it once per file so the degraded metadata is traceable.
    if (extracted_count == 0 && !tag_extraction_warned_)
    {
        tag_extraction_warned_ = true;
        cucim::print(stderr,
                   "[cuslide2] No TIFF tags returned by nvImageCodec for '{}'. "
                   "OME/vendor metadata and pixel spacing will be unavailable. "
                   "Tag retrieval requires a working decoder (CUDA device) and the nvTIFF "
                   "library. Check for a 'Failed to load nvtiff library' message from nvImageCodec; "
                   "pip installs need the nvidia-nvimgcodec-cu* extras 'nvtiff' and 'nvjpeg2k'.\n",
                   file_path_);
    }

    // Populate image_description if it wasn't already filled via vendor metadata.
    auto desc_it = ifd_info.tiff_tags.find("IMAGEDESCRIPTION");
    if (desc_it != ifd_info.tiff_tags.end() && ifd_info.image_description.empty())
    {
        ifd_info.image_description = tiff_tag_value_to_string(desc_it->second);
    }
}

int TiffFileParser::get_subfile_type(uint32_t ifd_index) const
{
    std::string subfile_str = get_tiff_tag(ifd_index, "SUBFILETYPE");
    if (subfile_str.empty()) {
        return -1;
    }

    try {
        return std::stoi(subfile_str);
    } catch (...) {
        return -1;
    }
}

std::vector<int> TiffFileParser::query_metadata_kinds(uint32_t ifd_index) const
{
    std::vector<int> kinds;

    if (ifd_index >= ifd_infos_.size()) {
        return kinds;
    }

    // Return all metadata kinds found in this IFD
    for (const auto& [kind, blob] : ifd_infos_[ifd_index].metadata_blobs)
    {
        kinds.push_back(kind);
    }

    // Also include TIFF_TAG kind if any tags were extracted.
    if (!ifd_infos_[ifd_index].tiff_tags.empty())
    {
        kinds.insert(kinds.begin(), NVIMGCODEC_METADATA_KIND_TIFF_TAG);
    }

    return kinds;
}

std::string TiffFileParser::get_detected_format() const
{
    if (ifd_infos_.empty()) {
        return "Unknown";
    }

    // Check first IFD for vendor-specific metadata
    const auto& kinds = query_metadata_kinds(0);

    for (int kind : kinds)
    {
        switch (kind)
        {
            case NVIMGCODEC_METADATA_KIND_MED_APERIO:
                return "Aperio SVS";
            case NVIMGCODEC_METADATA_KIND_MED_PHILIPS:
                return "Philips TIFF";
            case NVIMGCODEC_METADATA_KIND_MED_VENTANA:
                return "Ventana BIF";
            case NVIMGCODEC_METADATA_KIND_MED_LEICA:
                return "Leica SCN";
            case NVIMGCODEC_METADATA_KIND_MED_TRESTLE:
                return "Trestle TIFF";
            default:
                break;
        }
    }

    // Fallback: Generic TIFF with detected codec
    if (!ifd_infos_.empty() && !ifd_infos_[0].codec.empty())
    {
        return std::format("Generic TIFF ({})", ifd_infos_[0].codec);
    }

    return "Generic TIFF";
}

#endif // CUCIM_HAS_NVIMGCODEC

} // namespace cuslide2::nvimgcodec
