// tests/core/exact_slots_test.cpp - the sizing of an exact --expert-cache: per-blob slot counts and the refusal text
// (no GPU).
#include "strata/core/exact_slots.hpp"
#include "strata/core/tier_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// Heterogeneous slot capacities on the CPU side: a big blob only starts a slot whose room holds it, the placement split
// is deterministic for uneven layers, and an exact count above what fits is refused rather than trimmed.
static void test_heterogeneous_capacity_refusal_cpu() {
    using strata::core::blobs_within;
    using strata::core::exact_slots_refusal;
    using strata::core::policy::holds_exact;
    using strata::core::policy::layer_slots;

    // one 512 B slot, then 2048 B, then 256 B: a 512 B room holds only the first, 2560 B holds two, 2816 B all three
    const std::vector<int64_t> mixed = {512, 2048, 256};
    CHECK(blobs_within(mixed, 511) == 0);
    CHECK(blobs_within(mixed, 512) == 1);          // the 2048 B blob cannot start at byte 512
    CHECK(blobs_within(mixed, 512 + 2048 - 1) == 1);
    CHECK(blobs_within(mixed, 512 + 2048) == 2);
    CHECK(blobs_within(mixed, 512 + 2048 + 255) == 2);   // the 256 B blob rounds up to 256
    CHECK(blobs_within(mixed, 512 + 2048 + 256) == 3);

    // an exact count above what the heterogeneous room holds is refused with the number that did fit
    const int64_t fit = blobs_within(mixed, 512 + 2048);
    CHECK(fit == 2);
    CHECK(!holds_exact(3, fit, 0));
    CHECK(holds_exact(fit, fit, 0));
    CHECK(holds_exact(0, 0, 0));                   // auto: anything goes
    const std::string m = exact_slots_refusal(3, fit, "", 1ull << 30, 512);
    CHECK(m == "--expert-cache 3: only 2 fit (1.00 GiB free, 512 MiB reserve); use a smaller value or auto");

    // the per-layer split for uneven layers is deterministic and exact-fit is judged against the layer's share
    const std::vector<int64_t> split = layer_slots(4, {0.75f, 0.25f}, 0, 8);
    CHECK(split.size() == 2 && split[0] == 6 && split[1] == 2);
    CHECK(holds_exact(6, split[0], 0) && !holds_exact(7, split[0], 0));
}

int main() {
    using strata::core::blobs_within;
    using strata::core::exact_slots_refusal;

    test_heterogeneous_capacity_refusal_cpu();

    // blobs of 1000 B take a 1024 B stride, blobs of 2560 B take 2560 B
    const std::vector<int64_t> mixed = {1000, 2560, 1000, 1000, 2560};
    CHECK(blobs_within(mixed, 0) == 0);
    CHECK(blobs_within(mixed, 1023) == 0);
    CHECK(blobs_within(mixed, 1024) == 1);
    CHECK(blobs_within(mixed, 1024 + 2560 + 1024) == 3);
    CHECK(blobs_within(mixed, 1ull << 40) == 5);
    CHECK(blobs_within({}, 1ull << 20) == 0);

    // every blob is rounded up to the 256-byte slot stride
    const std::vector<int64_t> edge = {255, 256, 257};
    CHECK(blobs_within(edge, 255) == 0);           // 255 rounds up to 256: one byte short
    CHECK(blobs_within(edge, 256) == 1);
    CHECK(blobs_within(edge, 256 + 256) == 2);
    CHECK(blobs_within(edge, 256 + 256 + 511) == 2);   // 257 rounds up to 512
    CHECK(blobs_within(edge, 256 + 256 + 512) == 3);

    // an exact count against the room: the room holds fewer than asked, so the start is refused and the text says why
    const int64_t fit = blobs_within(mixed, 1024 + 2560 + 1024);
    CHECK(fit < 5);
    const std::string m = exact_slots_refusal(5, fit, "", 3ull << 30, 1024);
    CHECK(m == "--expert-cache 5: only 3 fit (3.00 GiB free, 1024 MiB reserve); use a smaller value or auto");
    CHECK(exact_slots_refusal(5, 2, " per layer", 0, 0).find("only 2 per layer fit") != std::string::npos);
    CHECK(exact_slots_refusal(5, -2, "", 0, 0).find("only 0 fit") != std::string::npos);

    if (fails == 0) std::printf("exact_slots_test: ok\n");
    return fails ? 1 : 0;
}
