// Give the pages of a copied-out range of a read-only file mapping back to the OS.
//
// The GGUF is mmapped read-only and every tensor copied out into a host arena stays in the process's resident set
// alongside its copy until explicitly released. Dropping already-copied whole pages removes them from process RSS
// (keeping them reclaimable in the OS page cache and faulting them back cleanly if touched again).
// STRATA_INK_KEEP_MAPPED_PAGES=1 turns it off.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace strata::core {

inline bool keep_mapped_pages() {
    static const bool keep = [] {
        const char* e = std::getenv("STRATA_INK_KEEP_MAPPED_PAGES");
        return e && e[0] == '1';
    }();
    return keep;
}

// Only whole pages inside [p, p + n) are released (rounded inward so neighbour data is never dropped).
// Returns the number of bytes handed back (0 when off, too small, or the OS call failed).
inline size_t release_mapped_pages(const void* p, size_t n) noexcept {
    if (!p || n == 0 || keep_mapped_pages()) return 0;
    constexpr uintptr_t kPage = 4096;
    const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + kPage - 1) & ~(kPage - 1);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + n) & ~(kPage - 1);
    if (e <= b) return 0;
#ifdef _WIN32
    VirtualUnlock(reinterpret_cast<void*>(b), static_cast<SIZE_T>(e - b));
    return static_cast<size_t>(e - b);
#else
    return madvise(reinterpret_cast<void*>(b), static_cast<size_t>(e - b), MADV_DONTNEED) == 0 ? static_cast<size_t>(e - b) : 0;
#endif
}

}  // namespace strata::core
