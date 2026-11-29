#include "../src/llama-moe-backing.h"
#include "../src/llama-moe-mailbox.h"
#include "../src/llama-moe-registration.h"
#include "../src/llama-moe-arena-store.h"
#include <iostream>
#include <thread>
#include <vector>

static void require(bool ok) { if (!ok) { throw std::runtime_error("test requirement failed"); } }
template<class F> static void fails(F f) { bool threw = false; try { f(); } catch (const std::exception &) { threw = true; } require(threw); }
static int registers = 0, unregisters = 0, syncs = 0, fail_registry = 0;
extern "C" ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) { return reinterpret_cast<ggml_backend_dev_t>(backend); }
extern "C" ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    return reinterpret_cast<ggml_backend_reg_t>((reinterpret_cast<uintptr_t>(device) + 1)/2);
}
extern "C" bool ggml_backend_dev_host_register(ggml_backend_dev_t device, void *, size_t) {
    ++registers;
    return int(reinterpret_cast<uintptr_t>(ggml_backend_dev_backend_reg(device))) != fail_registry;
}
extern "C" void ggml_backend_dev_host_unregister(ggml_backend_dev_t, void *) { ++unregisters; }
extern "C" void ggml_backend_synchronize(ggml_backend_t) { ++syncs; }

int main() {
    llama_moe_arena_store store;
    store.init(8192, 17, 100, true);
    require(store.bytes() == 8192 && reinterpret_cast<uintptr_t>(store.data()) % 4096 == 0);
    fails([] { llama_moe_arena_store s; s.init(4095, 17, 2, true); });
    std::vector<ggml_backend_t> devices;
    for (uintptr_t i = 1; i <= 4; ++i) { devices.push_back(reinterpret_cast<ggml_backend_t>(i)); }
    {
        llama_moe_registration registration;
        registration.init(devices, store.data(), store.bytes());
        require(registers == 2); // one portable registration per backend, not device
    }
    require(unregisters == 2 && syncs == 4);
    registers = unregisters = syncs = 0; fail_registry = 2;
    {
        llama_moe_registration registration;
        fails([&] { registration.init(devices, store.data(), store.bytes()); });
    }
    require(registers == 2 && unregisters == 1 && syncs == 4); // partial rollback, no double unregister

    llama_moe_mailbox mailbox;
    const std::vector<std::vector<int32_t>> sequences = {{7, 9}, {11}};
    const std::vector<int32_t> selected = {2, 2, 1, 0, 1, 2}; // duplicates retain rank
    const int32_t map[] = {-1, 1, 2};
    const int32_t routes[] = {2, 2, 1, -1, 1, 2};
    mailbox.begin(3, 4, 5, sequences);
    fails([&] { mailbox.begin(3, 5, 5, sequences); });
    mailbox.publish(selected, map, 3, 3);
    require(mailbox.matches(routes, 6));
    require(mailbox.identity().epoch == 3 && mailbox.identity().ubatch == 4 && mailbox.identity().layer == 5 && mailbox.identity().seq == sequences);
    fails([&] { mailbox.publish(selected, map, 3, 3); });
    mailbox.finish(); // caller's scheduler fence precedes cancellation
    require(!mailbox.matches(routes, 6));
    mailbox.begin(4, 5, 5, sequences);
    require(!mailbox.matches(routes, 6)); // old publication is not visible in new epoch
    fails([&] { mailbox.publish({-1, 0}, map, 3, 1); });
    mailbox.publish(selected, map, 3, 3);
    mailbox.finish();

#if defined(__linux__)
    char path[] = "/tmp/t2249-backing-XXXXXX";
    int fd = mkstemp(path);
    require(fd >= 0);
    unlink(path); // descriptor ownership must not depend on a pathname
    std::vector<char> expected(2*1024*1024 + 173);
    for (size_t i = 0; i < expected.size(); ++i) { expected[i] = char((i*17 + i/4096) % 251); }
    size_t written = 0;
    while (written < expected.size()) {
        ssize_t n = pwrite(fd, expected.data() + written, expected.size() - written, written);
        require(n > 0); written += size_t(n);
    }
    require(fsync(fd) == 0);
    const int truncate_fd = dup(fd);
    auto backing = std::make_shared<llama_moe_backing>(fd);
    const int original_flags = fcntl(fd, F_GETFL);
    require((original_flags & O_DIRECT) == 0);
    close(fd); // simulate destroyed loader
    char shard_path[] = "/tmp/t2249-shard-XXXXXX";
    int shard_fd = mkstemp(shard_path);
    require(shard_fd >= 0); unlink(shard_path);
    std::vector<char> shard(8197, char(0x5a));
    require(pwrite(shard_fd, shard.data(), shard.size(), 0) == ssize_t(shard.size()));
    require(fsync(shard_fd) == 0);
    auto second = std::make_shared<llama_moe_backing>(shard_fd);
    close(shard_fd);
    auto check = [&] {
        for (auto pair : std::vector<std::pair<size_t, size_t>>{{0, 0}, {0, 1}, {1, 4096}, {4095, 8197}, {17, expected.size()-17}, {expected.size()-1, 1}}) {
            std::vector<char> out(pair.second);
            backing->read(pair.first, pair.second, out.data());
            require(std::equal(out.begin(), out.end(), expected.begin() + pair.first));
        }
    };
    check();
    std::thread a(check), b(check); a.join(); b.join(); // pread has no shared cursor/bounce
    llama_moe_backing_range range{backing, 13, 7001};
    std::vector<char> out(7001); range.read(0, out.size(), out.data());
    require(std::equal(out.begin(), out.end(), expected.begin()+13));
    fails([&] { range.read(7000, 2, out.data()); });
    fails([&] { backing->read(UINT64_MAX, 1, out.data()); });
    llama_moe_backing_range overflow{backing, UINT64_MAX, 100};
    fails([&] { overflow.read(1, 1, out.data()); });
    llama_moe_backing_range second_range{second, 3, 8194};
    second_range.read(4093, 4097, out.data());
    require(std::all_of(out.begin(), out.begin()+4097, [](char c) { return c == char(0x5a); }));
    require(ftruncate(truncate_fd, 4096) == 0);
    fails([&] { backing->read(4096, 4096, out.data()); });
    close(truncate_fd);
#endif
    std::cout << "PASS: aligned direct backing, lifetime/ranges/truncation/concurrency; pin rollback; epoch/layer/ubatch/seq mailbox\n";
}
