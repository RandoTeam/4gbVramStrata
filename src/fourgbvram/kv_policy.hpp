// src/fourgbvram/kv_policy.hpp - Opt-in hybrid KV placement policy and bounded expert-cache shrink helpers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::fourgbvram {

/// Placement policy for growing KV attention caches when VRAM is tight (CUDA VMM).
/// kHost keeps the 4 GB default: retain expert cache and spill KV growth past free VRAM to pinned RAM.
/// kHybrid prefers keeping KV caches in fast VRAM while dynamically shrinking cold experts down to a configured
/// floor, falling back cleanly to pinned RAM if VRAM cannot satisfy both.
enum class KvPolicy {
    kHost = 0,
    kHybrid = 1,
};

/// Parses "host" or "hybrid"; returns false on null, empty, or unknown values.
inline bool parse_kv_policy(const char* s, KvPolicy& out) {
    if (!s || !*s) return false;
    if (std::strcmp(s, "host") == 0) {
        out = KvPolicy::kHost;
        return true;
    }
    if (std::strcmp(s, "hybrid") == 0) {
        out = KvPolicy::kHybrid;
        return true;
    }
    return false;
}

/// Canonical string name for logging and diagnostics.
inline const char* kv_policy_name(KvPolicy policy) {
    return policy == KvPolicy::kHybrid ? "hybrid" : "host";
}

/// Computes the minimum expert cache size (in bytes) preserved in VRAM when shrinking for KV growth.
/// min_experts_mib < 0 selects the automatic floor: min(arena_initial / 4, 256 MiB).
/// min_experts_mib == 0 permits shrinking the expert cache to zero; > 0 clamps to arena_initial.
inline size_t kv_expert_floor_bytes(size_t arena_initial, int min_experts_mib) {
    if (min_experts_mib == 0 || arena_initial == 0) return 0;
    if (min_experts_mib < 0) return std::min(arena_initial / 4, size_t(256) << 20);
    const size_t max_mib = std::numeric_limits<size_t>::max() >> 20;
    const size_t asked = static_cast<size_t>(min_experts_mib) > max_mib
                             ? std::numeric_limits<size_t>::max()
                             : (static_cast<size_t>(min_experts_mib) << 20);
    return std::min(arena_initial, asked);
}

/// Returns the largest byte prefix shrink_cache() can remove from the tail of `piece_sizes`
/// without reducing the remaining mapped bytes below `floor_bytes`.
inline size_t max_piece_cut_bytes(const std::vector<size_t>& piece_sizes, size_t arena_mapped, size_t floor_bytes) {
    if (arena_mapped <= floor_bytes || piece_sizes.empty()) return 0;
    size_t cut = 0;
    for (size_t i = piece_sizes.size(); i > 0; --i) {
        const size_t piece = piece_sizes[i - 1];
        if (piece > arena_mapped - cut) break;
        if (arena_mapped - (cut + piece) < floor_bytes) break;
        cut += piece;
    }
    return cut;
}

/// Decision returned by plan_kv_growth(): how many bytes to trim from experts, and whether RAM fallback is allowed.
struct KvShrinkPlan {
    size_t cut_bytes = 0;
    bool allow_host_fallback = true;
};

/// Decides how many expert-cache bytes cover() should ask shrink_cache() to release before mapping
/// `kv_more_bytes` of additional KV cache, always preserving host fallback so long contexts never OOM.
inline KvShrinkPlan plan_kv_growth(KvPolicy policy, size_t free_bytes, size_t kv_more_bytes, size_t reserve_bytes,
                                   size_t max_cut_bytes) {
    if (policy == KvPolicy::kHost || kv_more_bytes == 0) return {0, true};
    const size_t limit = std::numeric_limits<size_t>::max();
    const size_t need = kv_more_bytes > limit - reserve_bytes ? limit : kv_more_bytes + reserve_bytes;
    if (free_bytes >= need) return {0, true};
    const size_t deficit = need - free_bytes;
    return {std::min(deficit, max_cut_bytes), true};
}

/// Returns how many bytes of host-spilled KV cache may safely be promoted into VRAM after prompt buffers
/// are released, preserving both the expert-cache floor (`floor_bytes`) and enough reclaimable headroom
/// (`prompt_need`, so a later take_prompt() can remap prompt/work buffers without OOM) plus `reserve_bytes`.
inline size_t max_kv_promote_bytes(KvPolicy policy, size_t free_bytes, size_t arena_mapped,
                                   size_t floor_bytes, size_t prompt_need, size_t reserve_bytes,
                                   size_t host_kv_bytes) {
    if (policy == KvPolicy::kHost || host_kv_bytes == 0) return 0;
    const size_t limit = std::numeric_limits<size_t>::max();
    const size_t total = free_bytes > limit - arena_mapped ? limit : free_bytes + arena_mapped;
    const size_t protect = std::max(floor_bytes, prompt_need);
    const size_t keep = protect > limit - reserve_bytes ? limit : protect + reserve_bytes;
    if (total <= keep) return 0;
    return std::min(host_kv_bytes, total - keep);
}

}  // namespace strata::fourgbvram
