// src/fourgbvram/miss_policy.hpp - Pure-C++ miss-ranking, adaptive PCIe split, and looped admit_min policy.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::fourgbvram {

/// One distinct non-VRAM expert missed by one or more tokens in the current batch/ahead window.
struct MissCandidate {
    int32_t expert = -1;
    int uses = 0;        ///< how many tokens in the call/batch picked or guessed this expert
    int best_rank = 0;   ///< lowest router/guess rank across tokens (0 = highest weight)
    int first_row = 0;   ///< earliest token row in the batch
    float best_score = 0.f;
};

/// Rank miss candidates with multi-token reuse first (`uses` desc), then best rank (`best_rank` asc), then earliest row.
inline void rank_miss_candidates(MissCandidate* cands, int n) {
    if (!cands || n <= 1) return;
    std::stable_sort(cands, cands + n, [](const MissCandidate& a, const MissCandidate& b) {
        if (a.uses != b.uses) return a.uses > b.uses;
        if (a.best_rank != b.best_rank) return a.best_rank < b.best_rank;
        return a.first_row < b.first_row;
    });
}

/// Adaptive non-evicting host->VRAM slot split controller (`own`), kept separately for short decode (`T <= 2`)
/// and multi-token/MTP windows (`T >= 3`) using non-blocking GPU completion feedback.
struct AdaptivePcieSplit {
    static constexpr float kMinShare = 0.0f;
    static constexpr float kMaxShare = 0.75f;
    static constexpr int kMaxSlots = 4;

    float share_short = 0.25f;
    float share_multi = 0.50f;

    int target_slots(int distinct_mirror_misses, int n_tokens, int max_slots) const {
        if (distinct_mirror_misses <= 0 || max_slots <= 0) return 0;
        const int cap = std::min({kMaxSlots, max_slots, distinct_mirror_misses});
        const float share = n_tokens <= 2 ? share_short : share_multi;
        int want = (int) std::lround(share * (float) distinct_mirror_misses);
        if (n_tokens <= 2 && distinct_mirror_misses >= 1 && share > 0.05f && want == 0) want = 1;
        return std::clamp(want, 0, cap);
    }

    void observe(int n_tokens, bool gpu_stalled) {
        float& s = n_tokens <= 2 ? share_short : share_multi;
        if (gpu_stalled) s = std::clamp(s * 0.85f - 0.05f, kMinShare, kMaxShare);
        else s = std::clamp(s * 0.90f + 0.05f, kMinShare, kMaxShare);
    }
};

/// Admission floor scaled by loop passes so looped architectures accumulate uses across core visits without thrashing.
inline float admit_min_for_passes(int n_pass, float base_min = 2.f) {
    return base_min * (float) std::max(1, n_pass);
}

}  // namespace strata::fourgbvram
