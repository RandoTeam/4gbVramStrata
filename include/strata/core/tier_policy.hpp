// include/strata/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA and SIMD
// so a CPU test can drive them with synthetic id streams. Ported from Basalt's basalt/core/tier_policy.hpp and kept
// to the single-card rules: the multi-card peer/bus blocks (Homes, plan_homes, PeerBlocks, bus_count, peer_groups,
// kPeer*) stay behind.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    const int64_t total = per_layer * (int64_t) n;
    double sum = 0;
    for (float w : weights) sum += w > 0 ? w : 0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) exact[l] = sum > 0 ? (double) total * (weights[l] > 0 ? weights[l] : 0) / sum : (double) per_layer;
    int64_t have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(free_bytes, room + floor, one_each, limit - per_layer);
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, room + floor, one_each, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

}  // namespace strata::core::policy
