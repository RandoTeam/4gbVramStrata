// A shared library loaded at run time, for optional driver and FFmpeg libraries.
#pragma once

#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <link.h>
#endif

namespace strata::platform {

class DynLib {
public:
    DynLib() = default;
    DynLib(DynLib&& other) noexcept : h_(other.h_), path_(std::move(other.path_)) { other.h_ = nullptr; }
    DynLib& operator=(DynLib&& other) noexcept {
        if (this != &other) {
            reset();
            h_ = other.h_;
            path_ = std::move(other.path_);
            other.h_ = nullptr;
        }
        return *this;
    }
    DynLib(const DynLib&) = delete;
    DynLib& operator=(const DynLib&) = delete;
    ~DynLib() { reset(); }

    static DynLib open_nvml() {
#if defined(_WIN32)
        return open_app("nvml.dll");
#else
        return open_app("libnvidia-ml.so.1");
#endif
    }

    static DynLib open_app(const std::string& file) { return open_app(file, {}); }
    static DynLib open_app(const std::string& file, const std::string& prefer_dir) {
        if (!prefer_dir.empty()) {
#if defined(_WIN32)
            const std::string candidate = prefer_dir + "\\" + file;
#else
            const std::string candidate = prefer_dir + "/" + file;
#endif
            DynLib preferred = load(candidate);
            if (preferred) return preferred;
        }
        return load(file);
    }

    static std::string versioned_name(const char* name, int major) {
#if defined(_WIN32)
        return std::string(name) + "-" + std::to_string(major) + ".dll";
#else
        return std::string("lib") + name + ".so." + std::to_string(major);
#endif
    }

    std::string path() const {
        if (!path_.empty()) return path_;
#if defined(_WIN32)
        if (h_ == nullptr) return {};
        char buffer[32768] = {};
        const DWORD n = GetModuleFileNameA(static_cast<HMODULE>(h_), buffer, sizeof buffer);
        return n > 0 && n < sizeof buffer ? std::string(buffer, n) : std::string();
#else
        if (h_ == nullptr) return {};
        link_map* map = nullptr;
        if (dlinfo(h_, RTLD_DI_LINKMAP, &map) == 0 && map != nullptr && map->l_name != nullptr) return map->l_name;
        return {};
#endif
    }

    explicit operator bool() const { return h_ != nullptr; }

    template <class F>
    F sym(const char* name) const { return reinterpret_cast<F>(address(name)); }

    void reset() {
        h_ = nullptr;
        path_.clear();
    }

private:
    static DynLib load(const std::string& file) {
        DynLib lib;
#if defined(_WIN32)
        lib.h_ = LoadLibraryA(file.c_str());
#else
        lib.h_ = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        if (lib.h_ != nullptr) lib.path_ = lib.path();
        return lib;
    }

    void* address(const char* name) const {
        if (h_ == nullptr) return nullptr;
#if defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(h_), name));
#else
        return dlsym(h_, name);
#endif
    }

    void* h_ = nullptr;
    std::string path_;
};

}  // namespace strata::platform
