#pragma once

#include <cstdlib>
#include <optional>

namespace alvr {

// Environment overrides for low-level Linux encoder knobs. These are read in the
// vrserver process (the driver library lives there), so they must be exported in
// SteamVR's launch options or in Steam's environment before SteamVR starts.
inline std::optional<long long> envIntOpt(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return std::nullopt;
    }
    char* end = nullptr;
    long long parsed = std::strtoll(value, &end, 10);
    if (end == value || *end != '\0') {
        return std::nullopt;
    }
    return parsed;
}

inline long long envInt(const char* name, long long fallback) {
    auto parsed = envIntOpt(name);
    return parsed.has_value() ? *parsed : fallback;
}

inline double envDouble(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    char* end = nullptr;
    double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0') {
        return fallback;
    }
    return parsed;
}

inline bool envBool(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    if (*value == '1') {
        return true;
    }
    if (*value == '0') {
        return false;
    }
    if (value[0] == 't' || value[0] == 'T' || value[0] == 'y' || value[0] == 'Y') {
        return true;
    }
    if (value[0] == 'f' || value[0] == 'F' || value[0] == 'n' || value[0] == 'N') {
        return false;
    }
    return fallback;
}

}
