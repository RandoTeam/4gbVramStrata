// src/fourgbvram/kv_policy_test.cpp - Host unit tests for kv_policy.hpp (parsing, floor, piece cut, shrink plan).
#include "kv_policy.hpp"

#include <cstdio>
#include <limits>
#include <vector>

using strata::fourgbvram::KvPolicy;
using strata::fourgbvram::KvShrinkPlan;
using strata::fourgbvram::kv_expert_floor_bytes;
using strata::fourgbvram::kv_policy_name;
using strata::fourgbvram::max_piece_cut_bytes;
using strata::fourgbvram::parse_kv_policy;
using strata::fourgbvram::plan_kv_growth;

namespace {

constexpr size_t MiB = size_t(1) << 20;

size_t simulate_shrink(const std::vector<size_t>& pieces, size_t mapped, size_t ask_bytes) {
    size_t cut = mapped;
    for (size_t i = pieces.size(); i > 0 && mapped - cut < ask_bytes; --i) cut -= pieces[i - 1];
    return cut;
}

int g_checks = 0;

#define CHECK(cond)                                                                                 \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #cond);                         \
            return 1;                                                                               \
        }                                                                                           \
        ++g_checks;                                                                                 \
    } while (0)

int test_parse_and_names() {
    KvPolicy p = KvPolicy::kHybrid;
    CHECK(parse_kv_policy("host", p) && p == KvPolicy::kHost);
    CHECK(std::strcmp(kv_policy_name(KvPolicy::kHost), "host") == 0);
    CHECK(std::strcmp(kv_policy_name(KvPolicy::kHybrid), "hybrid") == 0);

    CHECK(parse_kv_policy("hybrid", p) && p == KvPolicy::kHybrid);

    KvPolicy keep = KvPolicy::kHost;
    CHECK(!parse_kv_policy(nullptr, keep) && keep == KvPolicy::kHost);
    CHECK(!parse_kv_policy("", keep) && keep == KvPolicy::kHost);
    CHECK(!parse_kv_policy("HOST", keep) && keep == KvPolicy::kHost);
    CHECK(!parse_kv_policy("vram", keep) && keep == KvPolicy::kHost);
    CHECK(!parse_kv_policy("auto", keep) && keep == KvPolicy::kHost);
    return 0;
}

int test_expert_floor() {
    // Auto (-1): min(25% of initial, 256 MiB)
    CHECK(kv_expert_floor_bytes(0, -1) == 0);
    CHECK(kv_expert_floor_bytes(512 * MiB, -1) == 128 * MiB);
    CHECK(kv_expert_floor_bytes(920 * MiB, -1) == 230 * MiB);
    CHECK(kv_expert_floor_bytes(1344 * MiB, -1) == 256 * MiB);
    CHECK(kv_expert_floor_bytes(4096 * MiB, -1) == 256 * MiB);

    // Explicit 0: allow shrinking to 0
    CHECK(kv_expert_floor_bytes(920 * MiB, 0) == 0);

    // Explicit MiB > 0: clamped to arena_initial
    CHECK(kv_expert_floor_bytes(920 * MiB, 256) == 256 * MiB);
    CHECK(kv_expert_floor_bytes(920 * MiB, 1100) == 920 * MiB);
    CHECK(kv_expert_floor_bytes(0, 256) == 0);
    return 0;
}

int test_max_piece_cut_and_shrink_invariant() {
    // Empty or already at/below floor -> 0
    CHECK(max_piece_cut_bytes({}, 512 * MiB, 256 * MiB) == 0);
    CHECK(max_piece_cut_bytes({64 * MiB, 64 * MiB}, 128 * MiB, 128 * MiB) == 0);
    CHECK(max_piece_cut_bytes({64 * MiB, 64 * MiB}, 128 * MiB, 256 * MiB) == 0);

    // Uniform 64 MiB pieces (512 MiB mapped), various floors
    std::vector<size_t> uniform(8, 64 * MiB);
    CHECK(max_piece_cut_bytes(uniform, 512 * MiB, 0) == 512 * MiB);
    CHECK(max_piece_cut_bytes(uniform, 512 * MiB, 256 * MiB) == 256 * MiB);
    // Floor 200 MiB -> cannot remove the 64 MiB piece that would drop 256 -> 192 (< 200)
    CHECK(max_piece_cut_bytes(uniform, 512 * MiB, 200 * MiB) == 256 * MiB);

    // Uneven tail piece [64, 64, 32] = 160 MiB
    std::vector<size_t> uneven{64 * MiB, 64 * MiB, 32 * MiB};
    CHECK(max_piece_cut_bytes(uneven, 160 * MiB, 100 * MiB) == 32 * MiB);
    CHECK(max_piece_cut_bytes(uneven, 160 * MiB, 96 * MiB) == 32 * MiB);
    CHECK(max_piece_cut_bytes(uneven, 160 * MiB, 64 * MiB) == 96 * MiB);

    // Verify shrink_cache() loop never cuts past floor_bytes for any deficit up to max_cut
    const size_t max_cut = max_piece_cut_bytes(uniform, 512 * MiB, 200 * MiB);
    for (size_t req : {size_t(0), size_t(1), 64 * MiB, 64 * MiB + 1, 200 * MiB, max_cut}) {
        const size_t clamped = std::min(req, max_cut);
        const size_t remaining = simulate_shrink(uniform, 512 * MiB, clamped);
        CHECK(remaining >= 200 * MiB);
    }
    return 0;
}

int test_plan_kv_growth() {
    // kHost never shrinks experts regardless of free VRAM
    {
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHost, 10 * MiB, 200 * MiB, 128 * MiB, 512 * MiB);
        CHECK(p.cut_bytes == 0 && p.allow_host_fallback);
    }
    // Zero more bytes never shrinks experts
    {
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHybrid, 10 * MiB, 0, 128 * MiB, 512 * MiB);
        CHECK(p.cut_bytes == 0 && p.allow_host_fallback);
    }
    // Enough free VRAM for kv_more + reserve -> no shrink
    {
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHybrid, 400 * MiB, 256 * MiB, 128 * MiB, 512 * MiB);
        CHECK(p.cut_bytes == 0 && p.allow_host_fallback);
    }
    // Exact deficit shrinking when under max_cut
    {
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHybrid, 200 * MiB, 256 * MiB, 128 * MiB, 512 * MiB);
        CHECK(p.cut_bytes == 184 * MiB && p.allow_host_fallback);
    }
    // Clamped to max_cut when deficit exceeds floor budget, still allows host fallback (no OOM)
    {
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHybrid, 50 * MiB, 600 * MiB, 128 * MiB, 256 * MiB);
        CHECK(p.cut_bytes == 256 * MiB && p.allow_host_fallback);
    }
    // Overflow saturation on kv_more + reserve
    {
        const size_t big = std::numeric_limits<size_t>::max() - 10;
        const KvShrinkPlan p = plan_kv_growth(KvPolicy::kHybrid, 50 * MiB, big, 128 * MiB, 320 * MiB);
        CHECK(p.cut_bytes == 320 * MiB && p.allow_host_fallback);
    }
    return 0;
}

int test_max_kv_promote_bytes() {
    // kHost never promotes host KV back into VRAM
    CHECK(max_kv_promote_bytes(KvPolicy::kHost, 650 * MiB, 160 * MiB, 130 * MiB, 450 * MiB, 64 * MiB, 144 * MiB) ==
          0);
    // Zero host KV bytes yields 0
    CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, 650 * MiB, 160 * MiB, 130 * MiB, 450 * MiB, 64 * MiB, 0) == 0);
    // Gemma 4 31K case: plenty of headroom above protect + reserve -> promotes full 144 MiB
    CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, 650 * MiB, 160 * MiB, 130 * MiB, 450 * MiB, 64 * MiB, 144 * MiB) ==
          144 * MiB);
    // Prompt-reclaim clamp: total = 560 MiB, protect = 450 MiB, reserve = 64 MiB -> keep = 514 MiB -> 46 MiB
    CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, 400 * MiB, 160 * MiB, 130 * MiB, 450 * MiB, 64 * MiB, 144 * MiB) ==
          46 * MiB);
    // Explicit expert floor clamp: total = 1200 MiB, floor = 1100 MiB > prompt_need, reserve = 64 MiB -> 36 MiB
    CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, 400 * MiB, 800 * MiB, 1100 * MiB, 300 * MiB, 64 * MiB, 144 * MiB) ==
          36 * MiB);
    // total <= keep -> 0
    CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, 200 * MiB, 250 * MiB, 130 * MiB, 450 * MiB, 64 * MiB, 144 * MiB) ==
          0);
    // Overflow saturation: no unsigned wraparound
    {
        const size_t lim = std::numeric_limits<size_t>::max();
        CHECK(max_kv_promote_bytes(KvPolicy::kHybrid, lim - 10, 200 * MiB, 130 * MiB, lim - 5, 64 * MiB, 144 * MiB) ==
              0);
    }
    return 0;
}

}  // namespace

int main() {
    if (test_parse_and_names() != 0) return 1;
    if (test_expert_floor() != 0) return 1;
    if (test_max_piece_cut_and_shrink_invariant() != 0) return 1;
    if (test_plan_kv_growth() != 0) return 1;
    if (test_max_kv_promote_bytes() != 0) return 1;
    std::printf("kv_policy_test: %d checks passed\n", g_checks);
    return 0;
}
