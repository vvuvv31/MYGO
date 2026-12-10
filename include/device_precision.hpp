#pragma once

namespace carbon {

// Metal device code has no FP64. Host calculations and on-disk data formats
// need not use this type unless they share a layout with a device buffer.
#if defined(MYGO_ADAPTIVECPP_METAL)
using DeviceReal = float;
#else
using DeviceReal = double;
#endif

}  // namespace carbon
