#pragma once

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>

#ifdef __linux__
#include <dlfcn.h>
#include <unistd.h>
#include "alvr_server/Logger.h"
#include "build_stamp.hpp"
#endif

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

#ifdef __linux__
// Absolute path of the .so file this code was loaded from (vrserver's mapping),
// which immediately reveals if SteamVR loaded an older installed driver instead.
inline std::string loadedModulePath() {
    Dl_info info {};
    if (dladdr(reinterpret_cast<const void*>(&envInt), &info) != 0 && info.dli_fname != nullptr) {
        return std::string(info.dli_fname);
    }
    return "unknown";
}

inline void appendBuildStampFile(const char* line) {
    std::ofstream file("/tmp/alvr-tuning-build.log", std::ios::out | std::ios::app);
    if (file.good()) {
        file << line << '\n';
    }
}

// Uses Warn so the line reaches the ALVR dashboard Log, session log file and
// SteamVR's own driver log (DriverLog), without opening a popup dialog. Also
// appends to /tmp/alvr-tuning-build.log so it can be checked directly with cat.
inline void logBuildStamp(const char* context) {
    char line[2048];
    std::snprintf(
        line,
        sizeof(line),
        "=== ALVR TUNING BUILD [%s] %s | driver_lib=%s | vrserver_pid=%d ===",
        context,
        ALVR_SERVER_BUILD_STAMP,
        loadedModulePath().c_str(),
        static_cast<int>(getpid())
    );
    Warn("%s", line);
    appendBuildStampFile(line);
}
#endif

}
