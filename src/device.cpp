#include "device.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace carbon {
bool matches_gpu_backend(const sycl::device& device, const std::string& requested) {
    if (!device.is_gpu()) {
        return false;
    }
#if defined(MYGO_ADAPTIVECPP_METAL)
    return requested == "metal" && device.get_backend() == sycl::backend::metal;
#else
    return (requested == "cuda" && device.get_backend() == sycl::backend::ext_oneapi_cuda) ||
           (requested == "intel" && device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::info::device::vendor_id>() == 0x8086);
#endif
}

namespace {
int gpu_score(const sycl::device& device, const std::string& requested) {
    if (!matches_gpu_backend(device, requested)) {
        return -1;
    }
#if defined(MYGO_ADAPTIVECPP_METAL)
    if (!device.has(sycl::aspect::atomic64) ||
        !device.has(sycl::aspect::usm_device_allocations)) return -1;
#else
    if (requested == "intel" &&
        (!device.has(sycl::aspect::fp64) || !device.has(sycl::aspect::atomic64) ||
         !device.has(sycl::aspect::usm_device_allocations))) return -1;
#endif
    // Preserve the established CUDA device ordering, including FP64/atomic64
    // capabilities used by auxiliary reductions. Dose atomics remain FP32.
    int score = 1000;
    if (device.has(sycl::aspect::fp64)) {
        score += 100;
    }
    if (device.has(sycl::aspect::atomic64)) {
        score += 100;
    }
    // Among equally capable GPUs prefer the one with the most global memory
    // (in GiB, bounded to keep the score in range), then more compute units.
    try {
        score += static_cast<int>(
            device.get_info<sycl::info::device::global_mem_size>() >> 30);
        score += static_cast<int>(
            std::min<std::size_t>(
                device.get_info<sycl::info::device::max_compute_units>(), 1024));
    } catch (const sycl::exception&) {
    }
    return score;
}

}  // namespace

sycl::queue make_sycl_queue(const std::string& device_name) {
#if defined(MYGO_ADAPTIVECPP_METAL)
    if (device_name != "metal")
        throw std::invalid_argument("This build requires device: metal");
#else
    if (device_name != "cuda" && device_name != "intel")
        throw std::invalid_argument("device must be cuda or intel");
#endif
    try {
        sycl::queue queue{
            [device_name](const sycl::device& device) { return gpu_score(device, device_name); },
            [](sycl::exception_list exceptions) {
                if (exceptions.begin() != exceptions.end()) std::rethrow_exception(*exceptions.begin());
            },
            sycl::property_list{sycl::property::queue::enable_profiling{},
                                sycl::property::queue::in_order{}}};
        if (gpu_score(queue.get_device(), device_name) < 0)
            throw std::runtime_error("No compatible SYCL " + device_name + " GPU found");
        return queue;
    } catch (const sycl::exception& ex) {
        throw std::runtime_error("No SYCL " + device_name + " GPU found. Underlying error: " + std::string(ex.what()));
    }
}

std::string describe_sycl_device(const std::string& device_name) {
    auto queue = make_sycl_queue(device_name);
    const auto device = queue.get_device();
    std::string description = device.get_info<sycl::info::device::name>() + " | " +
        device.get_info<sycl::info::device::vendor>() + " | backend " + device_name + " | driver " +
        device.get_info<sycl::info::device::driver_version>();
    description += " | fp64=";
    description += device.has(sycl::aspect::fp64) ? "yes" : "no";
    description += " atomic64=";
    description += device.has(sycl::aspect::atomic64) ? "yes" : "no";
    return description;
}

}  // namespace carbon
