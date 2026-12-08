#pragma once

#include <cstdlib>
#include <cstring>

namespace carbon {

// Full element-by-element validation of immutable offline physics binaries
// (multi-GB nuclear/Urban/elastic/EM tables) is disabled by default at runtime
// while keeping structural header/magic/size/bounds checks always enabled.
// Set CARBON_STRICT_PACKAGE_VALIDATION=1 to run exhaustive payload scans.
inline bool strict_package_validation_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("CARBON_STRICT_PACKAGE_VALIDATION");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

}  // namespace carbon
