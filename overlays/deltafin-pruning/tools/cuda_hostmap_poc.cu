// Deltafin CUDA host-mapped memory proof-of-concept.
//
// This translation unit exposes allocation/registration only.  It launches no
// kernels and performs no copies.  Every successful allocation is mapped into
// the selected CUDA device's address space; there is deliberately no fallback
// to ordinary pinned memory or to an H2D staging buffer.
//
// ABI version 1:
//   uint32_t k3_cuda_hostmap_abi_version(void);
//   int k3_cuda_hostmap_capabilities(
//       int device,
//       int* can_map,
//       int* host_register,
//       int* can_use_host_pointer,
//       int* pageable_uses_host_page_tables,
//       int* integrated,
//       unsigned int* device_flags);
//   int k3_cuda_hostmap_alloc(
//       int device, int64_t bytes, uint32_t flags,
//       void** host_pointer, void** device_pointer);
//   int k3_cuda_hostmap_free(void* host_pointer);
//   int k3_cuda_hostmap_register(
//       int device, void* host_pointer, int64_t bytes,
//       void** device_pointer);
//   int k3_cuda_hostmap_unregister(void* host_pointer);
//   int k3_cuda_hostmap_pointer_attributes(
//       const void* pointer,
//       int* memory_type,
//       int* device,
//       int* managed,
//       void** host_pointer,
//       void** device_pointer);
//   const char* k3_cuda_hostmap_last_error(void);
//
// k3_cuda_hostmap_alloc flags:
//   bit 0: request cudaHostAllocWriteCombined.
// All other bits are rejected.  cudaHostAllocMapped is unconditional.
//
// Return values:
//    0  success
//   -1  invalid argument
//   -2  CUDA runtime failure
//   -3  requested device/capability unsupported
//   -4  ownership/lifecycle conflict
//   -5  host bookkeeping allocation failure

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {

constexpr uint32_t kAbiVersion = 1;
constexpr uint32_t kAllocWriteCombined = 1u << 0;
constexpr uint32_t kKnownAllocFlags = kAllocWriteCombined;

enum Status : int {
    kOk = 0,
    kInvalidArgument = -1,
    kCudaError = -2,
    kUnsupported = -3,
    kStateConflict = -4,
    kHostAllocationError = -5,
};

enum class Ownership : uint8_t {
    kAllocated,
    kRegistered,
};

struct Record {
    Ownership ownership;
    int device;
    size_t bytes;
    uint32_t flags;
    void* device_pointer;
};

thread_local char g_last_error[768] = "no error";
std::mutex g_records_mutex;
std::unordered_map<void*, Record> g_records;

void set_ok(const char* operation) {
    std::snprintf(
        g_last_error,
        sizeof(g_last_error),
        "%s: ok",
        operation ? operation : "CUDA host-map operation");
}

void set_error(const char* operation, const char* detail) {
    std::snprintf(
        g_last_error,
        sizeof(g_last_error),
        "%s: %s",
        operation ? operation : "CUDA host-map operation",
        detail ? detail : "unknown error");
}

void append_error_detail(const char* detail) {
    if (!detail) {
        return;
    }
    const size_t used = std::strlen(g_last_error);
    if (used >= sizeof(g_last_error) - 1) {
        return;
    }
    std::snprintf(
        g_last_error + used,
        sizeof(g_last_error) - used,
        "; %s",
        detail);
}

void set_cuda_error(
    const char* operation,
    cudaError_t status,
    const char* cleanup_detail = nullptr) {
    const char* name = cudaGetErrorName(status);
    const char* detail = cudaGetErrorString(status);
    if (cleanup_detail) {
        std::snprintf(
            g_last_error,
            sizeof(g_last_error),
            "%s failed: %s (%d): %s; cleanup: %s",
            operation ? operation : "CUDA operation",
            name ? name : "unknown CUDA error",
            static_cast<int>(status),
            detail ? detail : "unknown error",
            cleanup_detail);
        return;
    }
    std::snprintf(
        g_last_error,
        sizeof(g_last_error),
        "%s failed: %s (%d): %s",
        operation ? operation : "CUDA operation",
        name ? name : "unknown CUDA error",
        static_cast<int>(status),
        detail ? detail : "unknown error");
}

int reject(const char* operation, const char* detail) {
    set_error(operation, detail);
    return kInvalidArgument;
}

int reject_unsupported(const char* operation, const char* detail) {
    set_error(operation, detail);
    return kUnsupported;
}

int reject_state(const char* operation, const char* detail) {
    set_error(operation, detail);
    return kStateConflict;
}

int cuda_status(const char* operation, cudaError_t status) {
    if (status == cudaSuccess) {
        return kOk;
    }
    set_cuda_error(operation, status);
    return kCudaError;
}

bool checked_size(int64_t bytes, size_t* output) {
    if (!output || bytes <= 0) {
        return false;
    }
    const uint64_t unsigned_bytes = static_cast<uint64_t>(bytes);
    if (unsigned_bytes > std::numeric_limits<size_t>::max()) {
        return false;
    }
    *output = static_cast<size_t>(unsigned_bytes);
    return true;
}

bool checked_range(const void* pointer, size_t bytes, uintptr_t* end_exclusive) {
    if (!pointer || !end_exclusive || bytes == 0) {
        return false;
    }
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    if (bytes > std::numeric_limits<uintptr_t>::max() - begin) {
        return false;
    }
    *end_exclusive = begin + bytes;
    return true;
}

bool overlaps_record_locked(const void* pointer, size_t bytes) {
    uintptr_t end = 0;
    if (!checked_range(pointer, bytes, &end)) {
        return true;
    }
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    for (const auto& entry : g_records) {
        const uintptr_t other_begin =
            reinterpret_cast<uintptr_t>(entry.first);
        uintptr_t other_end = 0;
        if (!checked_range(entry.first, entry.second.bytes, &other_end)) {
            // A corrupt bookkeeping entry must fail closed.
            return true;
        }
        if (begin < other_end && other_begin < end) {
            return true;
        }
    }
    return false;
}

class DeviceScope {
public:
    DeviceScope() = default;
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

    int select(int requested, const char* operation) {
        int count = 0;
        cudaError_t status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess) {
            return cuda_status("cudaGetDeviceCount", status);
        }
        if (requested < 0 || requested >= count) {
            return reject_unsupported(
                operation, "device index is outside the visible CUDA range");
        }

        status = cudaGetDevice(&previous_);
        if (status != cudaSuccess) {
            return cuda_status("cudaGetDevice", status);
        }
        if (previous_ != requested) {
            status = cudaSetDevice(requested);
            if (status != cudaSuccess) {
                return cuda_status("cudaSetDevice", status);
            }
            changed_ = true;
        }
        selected_ = requested;
        return kOk;
    }

    int validate_mapping(
        const char* operation,
        bool require_registration,
        cudaDeviceProp* properties,
        unsigned int* flags) const {
        if (selected_ < 0) {
            return reject_state(operation, "no CUDA device selected");
        }
        cudaDeviceProp local_properties{};
        cudaError_t status =
            cudaGetDeviceProperties(&local_properties, selected_);
        if (status != cudaSuccess) {
            return cuda_status("cudaGetDeviceProperties", status);
        }
        int compute_mode = -1;
        status = cudaDeviceGetAttribute(
            &compute_mode, cudaDevAttrComputeMode, selected_);
        if (status != cudaSuccess) {
            return cuda_status(
                "cudaDeviceGetAttribute(compute mode)", status);
        }
        if (compute_mode == cudaComputeModeProhibited) {
            return reject_unsupported(
                operation, "device compute mode is prohibited");
        }
        if (!local_properties.canMapHostMemory) {
            return reject_unsupported(
                operation, "device cannot map pinned host memory");
        }
        if (require_registration && !local_properties.hostRegisterSupported) {
            return reject_unsupported(
                operation, "device does not support cudaHostRegister");
        }

        unsigned int local_flags = 0;
        status = cudaGetDeviceFlags(&local_flags);
        if (status != cudaSuccess) {
            return cuda_status("cudaGetDeviceFlags", status);
        }
        if ((local_flags & cudaDeviceMapHost) == 0) {
            return reject_unsupported(
                operation,
                "current CUDA context lacks cudaDeviceMapHost; refusing unmapped fallback");
        }
        if (properties) {
            *properties = local_properties;
        }
        if (flags) {
            *flags = local_flags;
        }
        return kOk;
    }

    int restore(const char* operation) {
        if (!changed_) {
            return kOk;
        }
        const cudaError_t status = cudaSetDevice(previous_);
        if (status != cudaSuccess) {
            return cuda_status(operation, status);
        }
        changed_ = false;
        return kOk;
    }

private:
    int previous_ = -1;
    int selected_ = -1;
    bool changed_ = false;
};

int restore_or_report(
    DeviceScope* scope,
    const char* operation,
    bool resource_state_changed) {
    if (!scope) {
        return reject(operation, "null device scope");
    }
    const int status = scope->restore(operation);
    if (status == kOk) {
        return kOk;
    }
    if (resource_state_changed) {
        append_error_detail(
            "resource state changed successfully before restore failure");
    }
    return status;
}

}  // namespace

extern "C" uint32_t k3_cuda_hostmap_abi_version(void) {
    return kAbiVersion;
}

extern "C" int k3_cuda_hostmap_capabilities(
    int device,
    int* can_map,
    int* host_register,
    int* can_use_host_pointer,
    int* pageable_uses_host_page_tables,
    int* integrated,
    unsigned int* device_flags) {
    if (!can_map || !host_register || !can_use_host_pointer ||
        !pageable_uses_host_page_tables || !integrated || !device_flags) {
        return reject("host-map capabilities", "null output pointer");
    }
    *can_map = 0;
    *host_register = 0;
    *can_use_host_pointer = 0;
    *pageable_uses_host_page_tables = 0;
    *integrated = 0;
    *device_flags = 0;

    DeviceScope scope;
    int status = scope.select(device, "host-map capabilities");
    if (status != kOk) {
        return status;
    }

    cudaDeviceProp properties{};
    cudaError_t cuda_result = cudaGetDeviceProperties(&properties, device);
    if (cuda_result != cudaSuccess) {
        status = cuda_status("cudaGetDeviceProperties", cuda_result);
    } else {
        unsigned int flags = 0;
        cuda_result = cudaGetDeviceFlags(&flags);
        if (cuda_result != cudaSuccess) {
            status = cuda_status("cudaGetDeviceFlags", cuda_result);
        } else {
            *can_map = properties.canMapHostMemory ? 1 : 0;
            *host_register = properties.hostRegisterSupported ? 1 : 0;
            *can_use_host_pointer =
                properties.canUseHostPointerForRegisteredMem ? 1 : 0;
            *pageable_uses_host_page_tables =
                properties.pageableMemoryAccessUsesHostPageTables ? 1 : 0;
            *integrated = properties.integrated ? 1 : 0;
            *device_flags = flags;
        }
    }

    const int restore_status =
        restore_or_report(&scope, "restore device after capabilities", false);
    if (status != kOk) {
        return status;
    }
    if (restore_status != kOk) {
        return restore_status;
    }
    set_ok("host-map capabilities");
    return kOk;
}

extern "C" int k3_cuda_hostmap_alloc(
    int device,
    int64_t bytes,
    uint32_t flags,
    void** host_pointer,
    void** device_pointer) {
    if (!host_pointer || !device_pointer) {
        return reject("host-map alloc", "null output pointer");
    }
    if (host_pointer == device_pointer) {
        return reject("host-map alloc", "host and device outputs alias");
    }
    *host_pointer = nullptr;
    *device_pointer = nullptr;
    if ((flags & ~kKnownAllocFlags) != 0) {
        return reject("host-map alloc", "unknown allocation flag bit");
    }
    size_t allocation_bytes = 0;
    if (!checked_size(bytes, &allocation_bytes)) {
        return reject("host-map alloc", "bytes must fit a positive size_t");
    }

    DeviceScope scope;
    int status = scope.select(device, "host-map alloc");
    if (status != kOk) {
        return status;
    }
    status = scope.validate_mapping("host-map alloc", false, nullptr, nullptr);
    if (status != kOk) {
        (void)restore_or_report(
            &scope, "restore device after rejected alloc", false);
        return status;
    }

    unsigned int cuda_flags = cudaHostAllocMapped;
    if ((flags & kAllocWriteCombined) != 0) {
        cuda_flags |= cudaHostAllocWriteCombined;
    }
    void* allocated_host = nullptr;
    cudaError_t cuda_result =
        cudaHostAlloc(&allocated_host, allocation_bytes, cuda_flags);
    if (cuda_result != cudaSuccess) {
        status = cuda_status("cudaHostAlloc(mapped)", cuda_result);
        (void)restore_or_report(
            &scope, "restore device after failed alloc", false);
        return status;
    }

    void* mapped_device = nullptr;
    cuda_result = cudaHostGetDevicePointer(&mapped_device, allocated_host, 0);
    if (cuda_result != cudaSuccess || !mapped_device) {
        const cudaError_t mapping_error =
            cuda_result == cudaSuccess ? cudaErrorInvalidDevicePointer
                                       : cuda_result;
        const cudaError_t cleanup = cudaFreeHost(allocated_host);
        if (cleanup == cudaSuccess) {
            set_cuda_error(
                "cudaHostGetDevicePointer(allocated)",
                mapping_error,
                "cudaFreeHost succeeded");
        } else {
            const char* cleanup_name = cudaGetErrorName(cleanup);
            const char* cleanup_detail = cudaGetErrorString(cleanup);
            char cleanup_text[192];
            std::snprintf(
                cleanup_text,
                sizeof(cleanup_text),
                "cudaFreeHost failed: %s (%d): %s",
                cleanup_name ? cleanup_name : "unknown CUDA error",
                static_cast<int>(cleanup),
                cleanup_detail ? cleanup_detail : "unknown error");
            set_cuda_error(
                "cudaHostGetDevicePointer(allocated)",
                mapping_error,
                cleanup_text);
        }
        (void)restore_or_report(
            &scope, "restore device after failed mapping", false);
        return kCudaError;
    }

    try {
        std::lock_guard<std::mutex> lock(g_records_mutex);
        if (overlaps_record_locked(allocated_host, allocation_bytes)) {
            status = reject_state(
                "host-map alloc", "CUDA returned an overlapping host range");
        } else {
            const auto inserted = g_records.emplace(
                allocated_host,
                Record{
                    Ownership::kAllocated,
                    device,
                    allocation_bytes,
                    flags,
                    mapped_device});
            if (!inserted.second) {
                status = reject_state(
                    "host-map alloc", "host pointer already tracked");
            }
        }
    } catch (const std::bad_alloc&) {
        set_error("host-map alloc", "host bookkeeping allocation failed");
        status = kHostAllocationError;
    }
    if (status != kOk) {
        const cudaError_t cleanup = cudaFreeHost(allocated_host);
        if (cleanup != cudaSuccess) {
            const char* cleanup_name = cudaGetErrorName(cleanup);
            const char* cleanup_detail = cudaGetErrorString(cleanup);
            char suffix[256];
            std::snprintf(
                suffix,
                sizeof(suffix),
                "cudaFreeHost cleanup failed: %s (%d): %s",
                cleanup_name ? cleanup_name : "unknown CUDA error",
                static_cast<int>(cleanup),
                cleanup_detail ? cleanup_detail : "unknown error");
            append_error_detail(suffix);
        }
        (void)restore_or_report(
            &scope, "restore device after bookkeeping failure", false);
        return status;
    }

    const int restore_status =
        restore_or_report(&scope, "restore device after alloc", true);
    *host_pointer = allocated_host;
    *device_pointer = mapped_device;
    if (restore_status != kOk) {
        return restore_status;
    }
    set_ok("host-map alloc");
    return kOk;
}

extern "C" int k3_cuda_hostmap_free(void* host_pointer) {
    if (!host_pointer) {
        return reject("host-map free", "null host pointer");
    }
    std::lock_guard<std::mutex> lock(g_records_mutex);
    const auto record = g_records.find(host_pointer);
    if (record == g_records.end()) {
        return reject_state(
            "host-map free", "pointer is not owned by host-map alloc");
    }
    if (record->second.ownership != Ownership::kAllocated) {
        return reject_state(
            "host-map free", "registered pointer must be unregistered");
    }

    DeviceScope scope;
    int status = scope.select(record->second.device, "host-map free");
    if (status != kOk) {
        return status;
    }
    const cudaError_t cuda_result = cudaFreeHost(host_pointer);
    if (cuda_result != cudaSuccess) {
        status = cuda_status("cudaFreeHost", cuda_result);
        (void)restore_or_report(
            &scope, "restore device after failed free", false);
        return status;
    }
    g_records.erase(record);
    const int restore_status =
        restore_or_report(&scope, "restore device after free", true);
    if (restore_status != kOk) {
        return restore_status;
    }
    set_ok("host-map free");
    return kOk;
}

extern "C" int k3_cuda_hostmap_register(
    int device,
    void* host_pointer,
    int64_t bytes,
    void** device_pointer) {
    if (!host_pointer || !device_pointer) {
        return reject("host-map register", "null host or output pointer");
    }
    *device_pointer = nullptr;
    size_t registration_bytes = 0;
    if (!checked_size(bytes, &registration_bytes)) {
        return reject("host-map register", "bytes must fit a positive size_t");
    }
    uintptr_t range_end = 0;
    if (!checked_range(host_pointer, registration_bytes, &range_end)) {
        return reject("host-map register", "host range overflows uintptr_t");
    }

    std::lock_guard<std::mutex> lock(g_records_mutex);
    if (overlaps_record_locked(host_pointer, registration_bytes)) {
        return reject_state(
            "host-map register", "host range overlaps a tracked range");
    }

    DeviceScope scope;
    int status = scope.select(device, "host-map register");
    if (status != kOk) {
        return status;
    }
    status = scope.validate_mapping("host-map register", true, nullptr, nullptr);
    if (status != kOk) {
        (void)restore_or_report(
            &scope, "restore device after rejected register", false);
        return status;
    }

    cudaError_t cuda_result = cudaHostRegister(
        host_pointer, registration_bytes, cudaHostRegisterMapped);
    if (cuda_result != cudaSuccess) {
        status = cuda_status("cudaHostRegister(mapped)", cuda_result);
        (void)restore_or_report(
            &scope, "restore device after failed register", false);
        return status;
    }

    void* mapped_device = nullptr;
    cuda_result = cudaHostGetDevicePointer(&mapped_device, host_pointer, 0);
    if (cuda_result != cudaSuccess || !mapped_device) {
        const cudaError_t mapping_error =
            cuda_result == cudaSuccess ? cudaErrorInvalidDevicePointer
                                       : cuda_result;
        const cudaError_t cleanup = cudaHostUnregister(host_pointer);
        if (cleanup == cudaSuccess) {
            set_cuda_error(
                "cudaHostGetDevicePointer(registered)",
                mapping_error,
                "cudaHostUnregister succeeded");
        } else {
            const char* cleanup_name = cudaGetErrorName(cleanup);
            const char* cleanup_detail = cudaGetErrorString(cleanup);
            char cleanup_text[192];
            std::snprintf(
                cleanup_text,
                sizeof(cleanup_text),
                "cudaHostUnregister failed: %s (%d): %s",
                cleanup_name ? cleanup_name : "unknown CUDA error",
                static_cast<int>(cleanup),
                cleanup_detail ? cleanup_detail : "unknown error");
            set_cuda_error(
                "cudaHostGetDevicePointer(registered)",
                mapping_error,
                cleanup_text);
        }
        (void)restore_or_report(
            &scope, "restore device after failed register mapping", false);
        return kCudaError;
    }

    try {
        const auto inserted = g_records.emplace(
            host_pointer,
            Record{
                Ownership::kRegistered,
                device,
                registration_bytes,
                0,
                mapped_device});
        if (!inserted.second) {
            status = reject_state(
                "host-map register", "host pointer already tracked");
        }
    } catch (const std::bad_alloc&) {
        set_error("host-map register", "host bookkeeping allocation failed");
        status = kHostAllocationError;
    }
    if (status != kOk) {
        const cudaError_t cleanup = cudaHostUnregister(host_pointer);
        if (cleanup != cudaSuccess) {
            const char* cleanup_name = cudaGetErrorName(cleanup);
            const char* cleanup_detail = cudaGetErrorString(cleanup);
            char suffix[256];
            std::snprintf(
                suffix,
                sizeof(suffix),
                "cudaHostUnregister cleanup failed: %s (%d): %s",
                cleanup_name ? cleanup_name : "unknown CUDA error",
                static_cast<int>(cleanup),
                cleanup_detail ? cleanup_detail : "unknown error");
            append_error_detail(suffix);
        }
        (void)restore_or_report(
            &scope, "restore device after bookkeeping failure", false);
        return status;
    }

    const int restore_status =
        restore_or_report(&scope, "restore device after register", true);
    *device_pointer = mapped_device;
    if (restore_status != kOk) {
        return restore_status;
    }
    set_ok("host-map register");
    return kOk;
}

extern "C" int k3_cuda_hostmap_unregister(void* host_pointer) {
    if (!host_pointer) {
        return reject("host-map unregister", "null host pointer");
    }
    std::lock_guard<std::mutex> lock(g_records_mutex);
    const auto record = g_records.find(host_pointer);
    if (record == g_records.end()) {
        return reject_state(
            "host-map unregister", "pointer is not owned by host-map register");
    }
    if (record->second.ownership != Ownership::kRegistered) {
        return reject_state(
            "host-map unregister", "allocated pointer must be freed");
    }

    DeviceScope scope;
    int status = scope.select(record->second.device, "host-map unregister");
    if (status != kOk) {
        return status;
    }
    const cudaError_t cuda_result = cudaHostUnregister(host_pointer);
    if (cuda_result != cudaSuccess) {
        status = cuda_status("cudaHostUnregister", cuda_result);
        (void)restore_or_report(
            &scope, "restore device after failed unregister", false);
        return status;
    }
    g_records.erase(record);
    const int restore_status =
        restore_or_report(&scope, "restore device after unregister", true);
    if (restore_status != kOk) {
        return restore_status;
    }
    set_ok("host-map unregister");
    return kOk;
}

extern "C" int k3_cuda_hostmap_pointer_attributes(
    const void* pointer,
    int* memory_type,
    int* device,
    int* managed,
    void** host_pointer,
    void** device_pointer) {
    if (!pointer || !memory_type || !device || !managed || !host_pointer ||
        !device_pointer) {
        return reject("host-map pointer attributes", "null input or output pointer");
    }
    *memory_type = static_cast<int>(cudaMemoryTypeUnregistered);
    *device = -1;
    *managed = 0;
    *host_pointer = nullptr;
    *device_pointer = nullptr;

    cudaPointerAttributes attributes{};
    const cudaError_t cuda_result =
        cudaPointerGetAttributes(&attributes, pointer);
    if (cuda_result != cudaSuccess) {
        return cuda_status("cudaPointerGetAttributes", cuda_result);
    }
    *memory_type = static_cast<int>(attributes.type);
    *device = attributes.device;
    *managed = attributes.type == cudaMemoryTypeManaged ? 1 : 0;
    *host_pointer = attributes.hostPointer;
    *device_pointer = attributes.devicePointer;
    set_ok("host-map pointer attributes");
    return kOk;
}

extern "C" const char* k3_cuda_hostmap_last_error(void) {
    return g_last_error;
}
