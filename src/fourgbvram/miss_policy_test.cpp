// src/fourgbvram/miss_policy_test.cpp - Unit tests for miss_policy.hpp.
#include "miss_policy.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>

using namespace strata::fourgbvram;

int main() {
    // 1. rank_miss_candidates: multi-token shared miss beats single-token rank-0 miss; ties preserve rank then row.
    MissCandidate cands[] = {
        {10, 1, 0, 0, 0.9f},
        {20, 3, 2, 1, 0.2f},
        {30, 1, 1, 0, 0.5f},
        {40, 3, 1, 2, 0.4f},
    };
    rank_miss_candidates(cands, 4);
    assert(cands[0].expert == 40);   // uses=3, best_rank=1
    assert(cands[1].expert == 20);   // uses=3, best_rank=2
    assert(cands[2].expert == 10);   // uses=1, best_rank=0
    assert(cands[3].expert == 30);   // uses=1, best_rank=1

    // Single-token preserves pure best_rank order.
    MissCandidate s1[] = {{5, 1, 2, 0, 0.1f}, {6, 1, 0, 0, 0.8f}, {7, 1, 1, 0, 0.3f}};
    rank_miss_candidates(s1, 3);
    assert(s1[0].expert == 6 && s1[1].expert == 7 && s1[2].expert == 5);

    // 2. AdaptivePcieSplit: T <= 2 vs T >= 3 independence, clamp [0, 0.80], cap <= 16 and <= max_slots.
    AdaptivePcieSplit split;
    assert(split.target_slots(0, 1, 4) == 0);
    assert(split.target_slots(4, 1, 0) == 0);
    assert(split.target_slots(2, 1, 8) == 1);     // 0.25 * 2 -> 1
    assert(split.target_slots(6, 4, 8) == 3);     // 0.50 * 6 -> 3
    assert(split.target_slots(12, 4, 8) == 6);
    assert(split.target_slots(12, 4, 4) == 4);
    assert(split.target_slots(12, 4, 2) == 2);    // capped at max_slots=2

    for (int i = 0; i < 40; ++i) split.observe(1, true);   // repeatedly stalled short -> share_short -> 0.0
    assert(split.share_short == 0.0f);
    assert(split.target_slots(8, 1, 4) == 0);
    assert(split.share_multi == 0.50f);   // T >= 3 untouched

    for (int i = 0; i < 40; ++i) split.observe(4, false);   // never stalled multi -> share_multi clamps at kMaxShare
    assert(std::fabs(split.share_multi - AdaptivePcieSplit::kMaxShare) < 0.01f);
    // Test manual high overshoot clamps at kMaxShare
    split.share_multi = AdaptivePcieSplit::kMaxShare;
    split.observe(4, false);
    assert(split.share_multi <= AdaptivePcieSplit::kMaxShare);

    // 3. admit_min_for_passes
    assert(admit_min_for_passes(1) == 2.f);
    assert(admit_min_for_passes(2) == 4.f);
    assert(admit_min_for_passes(0, 2.f) == 2.f);

    std::printf("fourgbvram_miss_policy_test: PASS\n");
    return 0;
}
