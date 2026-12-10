#pragma once

#include <cstdint>

namespace carbon {

// Metal device code has no FP64 and emulates 64-bit integer atomics via global
// spinlocks + device seq_cst fences. Host calculations and on-disk data formats
// need not use these types unless they share a layout with a device buffer.
#if defined(MYGO_ADAPTIVECPP_METAL)
using DeviceReal = float;
using DeviceCounterT = std::uint32_t;
#else
using DeviceReal = double;
using DeviceCounterT = std::uint64_t;
#endif

}  // namespace carbon
