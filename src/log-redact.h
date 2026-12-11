#pragma once

#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace llama_log_content {

inline bool no_content() {
    static const bool enabled = []() {
        const char * v = std::getenv("LLAMA_LOG_NO_CONTENT");
        if (v == nullptr || *v == '\0') {
            return true; // default ON: never echo client/model content into the log
        }
        std::string s(v);
        for (char & c : s) {
            c = (char) std::tolower((unsigned char) c);
        }
        return !(s == "0" || s == "false" || s == "off" || s == "no");
    }();
    return enabled;
}

inline std::string redact(const std::string & content) {
    if (!no_content()) {
        return content; // LLAMA_LOG_NO_CONTENT=0: legacy behaviour, content is echoed
    }
    // FNV-1a 64 bit: stable short identity for correlating log lines, no crypto dependency
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : content) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[80];
    std::snprintf(buf, sizeof(buf), "<len=%zu hash=%016" PRIx64 ">", content.size(), h);
    return std::string(buf);
}

} // namespace llama_log_content
