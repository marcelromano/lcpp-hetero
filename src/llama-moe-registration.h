#pragma once
#include "ggml-backend.h"
#include <stdexcept>
#include <vector>

// Declared after arena storage: registrations are released before its pages.
class llama_moe_registration {
public:
    ~llama_moe_registration() { reset(); }
    llama_moe_registration() = default;
    llama_moe_registration(const llama_moe_registration &) = delete;
    llama_moe_registration & operator=(const llama_moe_registration &) = delete;
    void init(const std::vector<ggml_backend_t> & backends, void * data, size_t size) {
        if (base) { throw std::logic_error("MoE arena already registered"); }
        users = backends;
        registered.reserve(backends.size());
        base = data;
        try {
            for (auto backend : backends) {
                const auto device = ggml_backend_get_device(backend);
                const auto registry = ggml_backend_dev_backend_reg(device);
                bool found = false;
                for (auto previous : registered) {
                    found |= ggml_backend_dev_backend_reg(previous) == registry;
                }
                if (!found) {
                    if (!ggml_backend_dev_host_register(device, data, size)) {
                        throw std::runtime_error("MoE arena host registration unsupported or failed");
                    }
                    registered.push_back(device);
                }
            }
        } catch (...) { reset(); throw; }
    }
private:
    void reset() {
        if (!base) { return; }
        for (auto backend : users) { ggml_backend_synchronize(backend); }
        for (auto it = registered.rbegin(); it != registered.rend(); ++it) {
            ggml_backend_dev_host_unregister(*it, base);
        }
        registered.clear(); users.clear(); base = nullptr;
    }
    void * base = nullptr;
    std::vector<ggml_backend_t> users;
    std::vector<ggml_backend_dev_t> registered;
};
