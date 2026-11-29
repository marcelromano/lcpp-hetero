#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

inline bool llama_moe_opt_in(const char * name) {
    const char * value = std::getenv(name);
    if (!value || !strcmp(value, "0")) { return false; }
    if (!strcmp(value, "1")) { return true; }
    throw std::runtime_error(std::string("invalid boolean flag: ") + name);
}

// Immutable, model-owned backing. Reopened from the loader's descriptor, not a
// pathname inferred from a mapping. O_DIRECT never changes the loader's flags.
class llama_moe_backing {
public:
    explicit llama_moe_backing(int source) {
#if defined(__linux__)
        struct stat before = {}, after = {};
        if (fstat(source, &before) || !S_ISREG(before.st_mode)) {
            throw std::runtime_error("MoE direct backing requires a regular file");
        }
        const std::string name = "/proc/self/fd/" + std::to_string(source);
        fd = open(name.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) { throw std::runtime_error("cannot open MoE O_DIRECT backing: " + std::string(strerror(errno))); }
        if (fstat(fd, &after) || before.st_dev != after.st_dev || before.st_ino != after.st_ino || before.st_size != after.st_size) {
            close(fd); fd = -1;
            throw std::runtime_error("MoE backing identity changed");
        }
        length = after.st_size;
#else
        (void) source;
        throw std::runtime_error("MoE direct backing requires Linux");
#endif
    }
    ~llama_moe_backing() {
#if defined(__linux__)
        if (fd >= 0) { close(fd); }
#endif
    }
    llama_moe_backing(const llama_moe_backing &) = delete;
    llama_moe_backing & operator=(const llama_moe_backing &) = delete;

    void read(uint64_t offset, size_t bytes, void * destination) const {
#if defined(__linux__)
        if (offset > length || bytes > length - offset) { throw std::out_of_range("MoE backing range"); }
        if (!bytes) { return; }
        // Bounded bounce buffer also handles unaligned tensor/role boundaries.
        // 4096 satisfies the supported Linux NVMe filesystems' direct alignment.
        constexpr size_t align = 4096, chunk = 1024*1024;
        void * raw = nullptr;
        if (posix_memalign(&raw, align, chunk)) { throw std::bad_alloc(); }
        std::unique_ptr<void, decltype(&free)> bounce(raw, free);
        auto * out = static_cast<char *>(destination);
        while (bytes) {
            const uint64_t start = offset & ~(uint64_t(align) - 1);
            const size_t skip = size_t(offset - start);
            const size_t take = std::min(bytes, chunk - skip);
            const size_t request = (skip + take + align - 1) & ~(align - 1);
            ssize_t got;
            do { got = pread(fd, raw, request, static_cast<off_t>(start)); } while (got < 0 && errno == EINTR);
            // Consume short reads and retry from an aligned offset. EOF (or a
            // repeated prefix that makes no progress) is an explicit failure.
            if (got < 0 || size_t(got) <= skip) { throw std::runtime_error("MoE direct pread failed or truncated backing"); }
            const size_t consumed = std::min(take, size_t(got) - skip);
            memcpy(out, static_cast<char *>(raw) + skip, consumed);
            out += consumed; offset += consumed; bytes -= consumed;
        }
#else
        (void) offset; (void) bytes; (void) destination;
        throw std::runtime_error("MoE direct backing requires Linux");
#endif
    }
    uint64_t size() const { return length; }
private:
    int fd = -1;
    uint64_t length = 0;
};

struct llama_moe_backing_range {
    std::shared_ptr<const llama_moe_backing> file;
    uint64_t offset = 0;
    size_t bytes = 0;
    void read(size_t relative, size_t n, void * out) const {
        if (!file || relative > bytes || n > bytes - relative || uint64_t(relative) > UINT64_MAX - offset) {
            throw std::out_of_range("MoE tensor backing range");
        }
        file->read(offset + relative, n, out);
    }
};
