// tests/core/tier_policy_test.cpp - the single-card tier admission and placement rules on synthetic id streams (no GPU).
#include "strata/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::core::policy;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    // admission window: only a repeat inside the window counts, the first miss never does
    CHECK(!repeat_miss(0, 100, kPromoteWindow));
    CHECK(repeat_miss(10 + 1, 10 + kPromoteWindow, kPromoteWindow));
    CHECK(!repeat_miss(10 + 1, 10 + kPromoteWindow + 1, kPromoteWindow));

    // ghost reset: a stream where one expert misses every 40 tokens is admitted on its second miss, one every 100 never
    for (int period : {40, 100}) {
        uint64_t last = 0;
        int admitted = 0;
        for (uint64_t t = 1; t < 1000; t += (uint64_t) period) {
            if (repeat_miss(last, t, kPromoteWindow)) ++admitted;
            last = t + 1;
        }
        CHECK(period == 40 ? admitted > 0 : admitted == 0);
    }

    // slots by layer weight: the uniform total, within the bounds, deterministic, the leftover to the lowest layer first
    {
        CHECK(layer_slots(141, {}, 16, 512).empty());
        CHECK(layer_slots(10, {1, 1, 1, 1}, 0, 512) == std::vector<int64_t>({10, 10, 10, 10}));
        CHECK(layer_slots(10, {3, 1}, 0, 512) == std::vector<int64_t>({15, 5}));
        CHECK(layer_slots(10, {1, 1, 1}, 0, 512) == std::vector<int64_t>({10, 10, 10}));
        CHECK(layer_slots(1, {1, 1, 1}, 0, 512) == std::vector<int64_t>({1, 1, 1}));
        CHECK(layer_slots(2, {1, 1, 1, 0}, 0, 512) == std::vector<int64_t>({3, 3, 2, 0}));   // the leftover to the lowest layer first
        CHECK(layer_slots(10, {9, 1}, 4, 512) == std::vector<int64_t>({16, 4}));              // the floor holds
        CHECK(layer_slots(10, {9, 1}, 0, 12) == std::vector<int64_t>({12, 8}));               // the ceiling holds
        CHECK(layer_slots(10, {1, 1}, 0, 6) == std::vector<int64_t>({6, 6}));                 // bounds below the total: all they allow
        CHECK(layer_slots(0, {2, 1}, 0, 512) == std::vector<int64_t>({0, 0}));
        const std::vector<float> w = {1.76f, 1.84f, 0.45f, 0.62f, 1.13f};
        for (int64_t pl : {16, 64, 135, 141, 300}) {
            const std::vector<int64_t> n = layer_slots(pl, w, std::min<int64_t>(pl, 16), 512);
            int64_t sum = 0;
            for (int64_t x : n) {
                CHECK(x >= std::min<int64_t>(pl, 16) && x <= 512);
                sum += x;
            }
            CHECK(sum == pl * 5);
            CHECK(n == layer_slots(pl, w, std::min<int64_t>(pl, 16), 512));
        }
        // the total is met for uneven weights too, and no layer falls outside [lo, hi]
        for (int64_t pl : {1, 7, 33}) {
            const std::vector<int64_t> n = layer_slots(pl, {1, 2, 3}, 1, 4 * pl);
            int64_t sum = 0;
            for (int64_t x : n) {
                CHECK(x >= 1 && x <= 4 * pl);
                sum += x;
            }
            CHECK(sum == pl * 3);
        }
    }

    // victim choice: least recently used pinned expert, ties to the lowest id, unpinned and busy ones skipped
    int32_t idx[6] = {0, -1, 2, 3, -1, 5};
    uint64_t st[6] = {50, 1, 20, 20, 0, 90};
    CHECK(pick_victim(idx, st, 6, nullptr, 0) == 2);
    int busy[1] = {2};
    CHECK(pick_victim(idx, st, 6, busy, 1) == 3);
    int32_t none[3] = {-1, -1, -1};
    CHECK(pick_victim(none, st, 3, nullptr, 0) == -1);

    // swap-slot accounting on a model of one layer: a spare slot, a victim and a candidate per swap; the slot set
    // stays a permutation and exactly one expert changes sides each time
    const int n = 8, cover = 5;
    std::vector<int32_t> ri(n, -1);
    for (int e = 0; e < cover; ++e) ri[(size_t) e] = e;
    int spare = cover;
    std::vector<uint64_t> stamp(n, 0);
    for (int step = 0; step < 50; ++step) {
        const int cand = cover + step % (n - cover);   // cycles through file-backed ids
        if (ri[(size_t) cand] >= 0) continue;
        const int v = pick_victim(ri.data(), stamp.data(), n, nullptr, 0);
        CHECK(v >= 0);
        const int32_t vs = ri[(size_t) v];
        ri[(size_t) cand] = spare;
        ri[(size_t) v] = -1;
        spare = vs;
        stamp[(size_t) cand] = (uint64_t) step + 1;
        std::vector<int> seen(cover + 1, 0);
        int pinned = 0;
        for (int e = 0; e < n; ++e)
            if (ri[(size_t) e] >= 0) {
                ++seen[(size_t) ri[(size_t) e]];
                ++pinned;
            }
        ++seen[(size_t) spare];
        CHECK(pinned == cover);
        for (int s : seen) CHECK(s == 1);
    }

    // the slot cap and the reserve hold when the tier grows and when it opens again
    {
        constexpr uint64_t one = 100, room = 1000;
        CHECK(slots_beside(500, 600, one, 8) == 0);
        CHECK(slots_beside(1000, 600, one, 2) == 2);
        CHECK(grow_slots(3000, room, 0, one, 4, 384, -1) == 20);
        CHECK(grow_slots(3000, room, 500, one, 4, 384, -1) == 15);
        CHECK(grow_slots(3000, room, 0, one, 4, 384, 10) == 6);
        CHECK(grow_slots(3000, room, 0, one, 10, 384, 10) == 0);
        CHECK(grow_slots(3000, room, 0, one, 12, 384, 10) == 0);
        CHECK(grow_slots(100000, room, 0, one, 4, 16, -1) == 12);
        CHECK(reclaim_slots(3000, room, 0, one, 8) == 8);
        CHECK(reclaim_slots(3000, room, 2300, one, 8) == 0);
        CHECK(reclaim_slots(3000, room, 2200, one, 8) == 8);
        CHECK(reclaim_slots(3000, room, 1500, one, 30) == 5);
        CHECK(reclaim_slots(3000, room, 2500, one, 30) == 0);
        // the plan's size is fixed: what grow plans at the start is what a prompt's shrink and grow open again, and an
        // exact count the card cannot hold (base + ext below it) is refused while one it holds, or auto, is not
        const int64_t ext = grow_slots(3000, room, 0, one, 4, 384, 10);   // capped at 10 per layer: 6 beside 4
        CHECK(holds_exact(10, 4, ext));
        CHECK(holds_exact(0, 4, 0));
        CHECK(holds_exact(-1, 0, 0));
        CHECK(!holds_exact(12, 4, grow_slots(1000, room, 0, one, 4, 384, 12)));   // room for none: 4 of the 12
        CHECK(holds_exact(12, 4, grow_slots(3000, room, 0, one, 4, 384, 12)));    // room for 8: all 12
        CHECK(holds_exact(5, 8, 0));                                              // base alone above the count
    }

    // the admission threshold is a parameter: k uses admit, and the count starts over
    for (int k : {1, 2, 3}) {
        uint16_t uses = 0;
        for (int round = 0; round < 3; ++round) {
            for (int i = 1; i < k; ++i) CHECK(!count_use(uses, k));
            CHECK(count_use(uses, k));
            CHECK(uses == 0);
        }
    }

    // promotion by CPU uses: the kPromoteUses-th use earns it and the count starts over; the counts halve once per
    // kUseHalfLife tokens, however the tokens come in windows
    {
        uint16_t uses = 0;
        for (int i = 1; i < kPromoteUses; ++i) CHECK(!count_use(uses));
        CHECK(count_use(uses));
        CHECK(uses == 0);
        CHECK(!count_use(uses));
        int halvings = 0;
        for (uint64_t t = 0; t < 10 * kUseHalfLife; t += 3) halvings += use_half_life(t, 3);
        CHECK(halvings == 10);
        CHECK(!use_half_life(0, kUseHalfLife - 1));
        CHECK(use_half_life(kUseHalfLife - 1, 1));
    }

    // victims by use: the counts saturate and halve once per period however the tokens come in windows; fewer lookups give
    // way first, the one used longest ago among equals
    {
        uint16_t looks = 0;
        for (int i = 0; i < 3 * kLookCap; ++i) count_look(looks);
        CHECK(looks == kLookCap);
        int halvings = 0;
        for (uint64_t t = 0; t < 10 * 256; t += 3) halvings += crosses(t, 3, 256);
        CHECK(halvings == 10);
        CHECK(!crosses(5, 1000, 0));
        CHECK(yields_before(1, 100, 2, 50));   // fewer lookups first, however recent
        CHECK(yields_before(3, 40, 3, 50));    // the older among equals
        CHECK(!yields_before(3, 50, 3, 50));
        // 4 slots; expert 0 comes every 6th token and every other token brings a new expert: oldest-first always evicts expert 0
        // before it returns, by use it keeps the slot its second visit takes
        for (bool by_use : {false, true}) {
            std::vector<int> slot(4, -1);
            std::vector<uint64_t> stamp(400, 0);
            std::vector<uint16_t> lk(400, 0);
            int hits0 = 0, visits0 = 0, next = 1;
            for (uint64_t t = 1; t <= 300; ++t) {
                if (crosses(t - 1, 1, 64))
                    for (uint16_t& x : lk) x >>= 1;
                const int e = t % 6 == 0 ? 0 : next++;
                visits0 += e == 0;
                stamp[(size_t) e] = t;
                count_look(lk[(size_t) e]);
                if (std::find(slot.begin(), slot.end(), e) != slot.end()) {
                    hits0 += e == 0;
                    continue;
                }
                int v = -1;
                for (int s = 0; s < 4 && (v < 0 || slot[(size_t) v] >= 0); ++s) {
                    const int a = slot[(size_t) s];
                    if (v < 0 || a < 0) {
                        v = s;
                        continue;
                    }
                    const int b = slot[(size_t) v];
                    if (by_use ? yields_before(lk[(size_t) a], stamp[(size_t) a], lk[(size_t) b], stamp[(size_t) b])
                               : stamp[(size_t) a] < stamp[(size_t) b])
                        v = s;
                }
                slot[(size_t) v] = e;
            }
            CHECK(visits0 == 50);
            CHECK(by_use ? hits0 == visits0 - 2 : hits0 == 0);
        }
    }

    if (fails == 0) std::printf("tier_policy_test: ok\n");
    return fails ? 1 : 0;
}
