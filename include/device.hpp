#pragma once
#include <sycl/sycl.hpp>
#include <string>
namespace carbon {
// Explicit GPU backend selection; no CPU/backend fallback.
bool matches_gpu_backend(const sycl::device& device, const std::string& requested);
sycl::queue make_sycl_queue(const std::string& device_name);
}  // namespace carbon
