// sub-phase 1C-1: keep_hottest compacts each layer's resident experts into the layer's first slots, hottest first.
// The heats are set through record_lookup, the bytes are checked against the (layer, expert) pattern they were filled
// with, and the dropped experts must come back from pop_recall most recently used first.  Also checks set_layer_slots
// against the default division and an unequal split.  Needs a CUDA device (exits 77 without one).
#include "strata/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* mode, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "%s cache: %s\n", mode, what);
    ++g_fail;
}

// a distinct, position-dependent byte for every (layer, expert) pair: a wrong expert copied into a slot is visible
std::vector<uint8_t> blob_for(int64_t layer, int64_t expert, int64_t bytes) {
    std::vector<uint8_t> b((size_t) bytes);
    const uint8_t v = (uint8_t) (layer * 16 + expert + 1);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (v + (uint8_t) (i % 7));
    return b;
}

// A sized cache can leave a layer's hottest expert in a big slot while the layer's first slots are small.  Compacting
// it into slot `lo` would land a 2048 B blob in a 512 B slot, so keep_hottest must refuse the WHOLE plan (false, err)
// and leave the residency table, the counts and the bijection exactly as the caller left them.
void test_heterogeneous_capacity_refusal() {
    const char* mode = "heterogeneous";
    strata::core::ExpertCache cache;
    std::string err;
    // layer 0: slots {0, 1} of 512 B and 2048 B; layer 1: slots {2, 3} of 256 B each
    if (!cache.open_sized({512, 2048, 256, 256}, 2, 4, err)) {
        check(false, mode, "open_sized");
        std::fprintf(stderr, "  %s\n", err.c_str());
        return;
    }
    check(cache.slot_capacity(0) == 512 && cache.slot_capacity(1) == 2048, mode,
          "the slot capacities are heterogeneous");
    check(cache.admit(0, 0) == 0 && cache.admit(0, 1) == 1, mode, "admit fills slot 0 then the big slot 1");
    // (0, 1) lives in the 2048 B slot and is now hotter than (0, 0) in the 512 B one: keep_hottest wants the first
    // kept expert in slot 0, which cannot hold it
    cache.record_lookup(0, 1);
    cache.record_lookup(0, 1);
    check(cache.verify_slots_invariant(), mode, "invariant before the refusal");
    const int64_t resident_before = cache.resident();
    const int32_t slot_00 = cache.slot_of(0, 0), slot_01 = cache.slot_of(0, 1);
    std::string kerr;
    const bool kept = cache.keep_hottest({1, 2}, kerr);
    check(!kept, mode, "keep_hottest refuses a move into a smaller destination slot");
    check(!kerr.empty(), mode, "the refusal names the reason");
    if (!kerr.empty()) std::fprintf(stderr, "  %s\n", kerr.c_str());
    check(cache.resident() == resident_before, mode, "the refusal left resident() unchanged");
    check(cache.slot_of(0, 0) == slot_00 && cache.slot_of(0, 1) == slot_01, mode,
          "the refusal left the residency table unchanged");
    check(cache.verify_slots_invariant(), mode, "the refusal left the bijection intact");
}

// #533: after shrink() only slots [0, slots()) are mapped.  Both admission modes must stay inside that prefix, both
// when admitting and when compacting, and a claim must never name a slot the driver took back.
void test_shrunk_admit_and_cursor_clamp() {
    constexpr int64_t kBlob = 1 << 20, kSlots = 16, kSeg = 2 << 20;   // 2 MiB: the card's VMM granularity
    for (int per_layer = 0; per_layer < 2; ++per_layer) {
        const char* mode = per_layer ? "shrunk/per-layer" : "shrunk/uniform";
        strata::core::ExpertCache cache;
        std::string err;
        cache.set_segment_bytes(kSeg);
        if (!cache.open(kSlots, 2, 8, kBlob, err)) {
            check(false, mode, "open segmented");
            std::fprintf(stderr, "  %s\n", err.c_str());
            continue;
        }
        cache.set_per_layer_admission(per_layer != 0);
        if (per_layer) check(cache.set_layer_slots({kSlots / 2, kSlots / 2}), mode, "set_layer_slots half/half");
        if (!cache.shrink(cache.full_bytes() / 4, err)) {
            check(false, mode, "shrink");
            std::fprintf(stderr, "  %s\n", err.c_str());
            continue;
        }
        check(cache.segmented(), mode, "the arena is segmented");
        check(cache.slots() < cache.full_slots(), mode, "the shrink unmapped part of the arena");

        // every expert of both layers: a returned slot is always inside the mapped prefix
        for (int64_t l = 0; l < 2; ++l)
            for (int64_t e = 0; e < 8; ++e) {
                const int32_t s = cache.admit(l, e);
                check(s == strata::core::kNotResident || s < cache.slots(), mode, "admit stays inside slots()");
                if (s >= 0) check(cache.slot_of(l, e) == s, mode, "the admitted slot is the one recorded");
            }
        check(cache.verify_slots_invariant(), mode, "invariant after the clamped admits");

        err.clear();
        check(cache.keep_hottest({2, 2}, err), mode, "keep_hottest inside the mapped prefix");
        if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
        check(cache.verify_slots_invariant(), mode, "invariant after keep_hottest");

        for (int64_t l = 0; l < 2; ++l)
            for (int64_t e = 0; e < 8; ++e) {
                const int32_t s = cache.admit(l, e);
                check(s == strata::core::kNotResident || s < cache.slots(), mode,
                      "a later admit stays inside slots()");
            }
        check(cache.verify_slots_invariant(), mode, "invariant after the later admits");
    }
}

// #533 ON A CACHE THAT ALREADY HOLDS EXPERTS.  The contract is that the caller evicts the slots past the keep region
// first, so the experts that survive a shrink are ones it leaves mapped.  keep_hottest must then compact that occupied
// remainder inside slots(), the dropped experts must land in their true layer's recall queue, and every later admit()
// must stay inside slots() without breaking the residency/slot_owner_ bijection.
void test_shrink_occupied_keep_hottest() {
    constexpr int64_t kBlob = 1 << 20, kSlots = 16, kSeg = 2 << 20, kKeep = 4;   // a quarter of 16 MiB is 4 slots
    for (int per_layer = 0; per_layer < 2; ++per_layer) {
        const char* mode = per_layer ? "shrunk-occupied/per-layer" : "shrunk-occupied/uniform";
        strata::core::ExpertCache cache;
        std::string err;
        cache.set_segment_bytes(kSeg);
        if (!cache.open(kSlots, 2, 8, kBlob, err)) {
            check(false, mode, "open segmented");
            std::fprintf(stderr, "  %s\n", err.c_str());
            continue;
        }
        cache.set_per_layer_admission(per_layer != 0);
        // four experts of layer 0 in slots 0..3 - the only slots a shrink to full_bytes() / 4 keeps mapped - each
        // filled with its own bytes and looked up so the compaction has a heat order to follow
        for (int64_t e = 0; e < kKeep; ++e) {
            const int32_t s = cache.admit(0, e);
            check(s == (int32_t) e, mode, "the pre-shrink admits fill slots 0..3 in order");
            if (s < 0) continue;
            const std::vector<uint8_t> blob = blob_for(0, e, kBlob);
            if (!cache.fill_slot_blocking(s, blob.data(), err)) {
                check(false, mode, "fill_slot_blocking before the shrink");
                std::fprintf(stderr, "  %s\n", err.c_str());
            }
            cache.record_lookup(0, e);
        }
        // e=3 newest, then e=2, then e=1, then e=0
        cache.record_lookup(0, 2);
        cache.record_lookup(0, 3);
        check(cache.resident() == kKeep, mode, "resident() counts the four experts admitted before the shrink");
        check(cache.verify_slots_invariant(), mode, "invariant after the pre-shrink admits");

        if (!cache.shrink(cache.full_bytes() / 4, err)) {
            check(false, mode, "shrink");
            std::fprintf(stderr, "  %s\n", err.c_str());
            continue;
        }
        check(cache.slots() == kKeep, mode, "the shrink kept exactly the slots the four experts occupy");
        check(cache.verify_slots_invariant(), mode, "invariant after shrinking an occupied cache");

        err.clear();
        check(cache.keep_hottest({2, 2}, err), mode, "keep_hottest on the shrunk occupied cache");
        if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
        check(cache.verify_slots_invariant(), mode, "invariant after keep_hottest on the shrunk cache");
        check(cache.resident() == 2, mode, "resident() fell to the kept two experts");
        check(cache.slot_of(0, 3) == 0 && cache.slot_of(0, 2) == 1, mode, "the two hottest take slots 0 and 1");
        check(cache.slot_of(0, 1) == strata::core::kNotResident && cache.slot_of(0, 0) == strata::core::kNotResident,
              mode, "the two coldest were dropped");
        const std::vector<uint8_t> want = blob_for(0, 3, kBlob);
        if (!cache.verify_slot(0, want.data(), err)) {
            check(false, mode, "the kept expert's bytes survived the compaction");
            std::fprintf(stderr, "  %s\n", err.c_str());
        }
        const std::vector<int32_t> dropped = cache.pop_recall(0, 2);
        check(dropped.size() == 2 && dropped[0] == 1 && dropped[1] == 0, mode, "recall is MRU-first [1, 0]");
        check(cache.pop_recall(0, 2).empty(), mode, "recall is empty after the pop");

        const int32_t claimed = cache.admit(0, 5);
        check(claimed >= 0 && claimed < cache.slots(), mode, "a later admit stays inside slots()");
        check(cache.slot_of(0, 5) == claimed, mode, "the later admit recorded the slot it returned");
        check(cache.verify_slots_invariant(), mode, "invariant after the later admit");
    }
}

// Uniform admission keeps resident() at `next_free_`.  keep_hottest must drop that counter to the kept count, put the
// hot experts in the layer's first slots, and a later admit() must step over them instead of overwriting one.
void test_uniform_keep_hottest_resident_consistency() {
    const char* mode = "uniform/resident";
    strata::core::ExpertCache cache;
    std::string err;
    if (!cache.open(10, 2, 8, 256, err)) {
        check(false, mode, "open");
        std::fprintf(stderr, "  %s\n", err.c_str());
        return;
    }
    cache.set_per_layer_admission(false);
    // slots 0..4 are layer 0's, 5..9 layer 1's: five experts each, admitted in expert order
    for (int64_t l = 0; l < 2; ++l)
        for (int64_t e = 0; e < 5; ++e)
            check(cache.admit(l, e) == (int32_t) (l * 5 + e), mode, "admit fills slots 0..9 in order");
    check(cache.resident() == 10, mode, "resident() counts the admitted slots");
    cache.record_lookup(0, 3);
    cache.record_lookup(0, 4);
    cache.record_lookup(1, 3);
    cache.record_lookup(1, 4);
    std::string kerr;
    check(cache.keep_hottest({3, 2}, kerr), mode, "keep_hottest");
    if (!kerr.empty()) std::fprintf(stderr, "  %s\n", kerr.c_str());
    check(cache.resident() == 5, mode, "resident() fell to the compacted count");
    check(cache.verify_slots_invariant(), mode, "invariant after keep_hottest");
    // heats: e=4 newest, then e=3, then e=2 (admission order decides the rest)
    check(cache.slot_of(0, 4) == 0 && cache.slot_of(0, 3) == 1 && cache.slot_of(0, 2) == 2, mode,
          "layer 0's hot experts are in [0, 3)");
    check(cache.slot_of(1, 4) == 5 && cache.slot_of(1, 3) == 6, mode, "layer 1's hot experts are in [5, 7)");
    check(cache.slot_of(0, 0) == strata::core::kNotResident && cache.slot_of(0, 1) == strata::core::kNotResident,
          mode, "layer 0's cold experts were dropped");
    const int32_t kept_03 = cache.slot_of(0, 3);
    // next_free_ is 5 and slots 5 and 6 are kept, so the claim must land on 7 - not overwrite a kept expert
    check(cache.admit(0, 6) == 7, mode, "admit() steps over the kept slots");
    check(cache.slot_of(0, 3) == kept_03, mode, "the later admit() did not overwrite a kept expert");
    check(cache.verify_slots_invariant(), mode, "invariant after the later admit");
}

// replace() is all-or-nothing: each guard returns false and changes nothing, and the valid swap returns true, moves the
// slot, keeps resident() and leaves the residency/slot_owner_ bijection intact.
void test_replace_contract() {
    const char* mode = "replace";
    strata::core::ExpertCache cache;
    std::string err;
    if (!cache.open(6, 2, 8, 256, err)) {
        check(false, mode, "open");
        std::fprintf(stderr, "  %s\n", err.c_str());
        return;
    }
    cache.set_per_layer_admission(false);
    check(cache.admit(0, 0) == 0 && cache.admit(0, 1) == 1 && cache.admit(1, 0) == 2, mode, "admit three experts");
    const int64_t resident_before = cache.resident();
    const int32_t slot_01 = cache.slot_of(0, 1);

    check(!cache.replace(-1, 0, 1), mode, "a layer below the table is refused");
    check(!cache.replace(2, 0, 1), mode, "a layer at/above the table is refused");
    check(!cache.replace(0, -1, 1), mode, "an old expert below the table is refused");
    check(!cache.replace(0, 8, 1), mode, "an old expert at/above the table is refused");
    check(!cache.replace(0, 0, -1), mode, "a new expert below the table is refused");
    check(!cache.replace(0, 0, 8), mode, "a new expert at/above the table is refused");
    check(!cache.replace(0, 0, 0), mode, "old == new is refused");
    check(!cache.replace(0, 5, 1), mode, "an old expert that owns no slot is refused");
    check(!cache.replace(0, 0, 1), mode, "a new expert that already owns a slot is refused");
    check(cache.slot_of(0, 0) == 0 && cache.slot_of(0, 1) == slot_01, mode, "the refusals changed no label");
    check(cache.resident() == resident_before, mode, "the refusals changed no count");
    check(cache.verify_slots_invariant(), mode, "the refusals left the bijection intact");

    check(cache.replace(0, 0, 7), mode, "a valid swap returns true");
    check(cache.slot_of(0, 0) == strata::core::kNotResident, mode, "the valid swap freed old_expert");
    check(cache.slot_of(0, 7) == 0, mode, "the valid swap gave new_expert the old slot");
    check(cache.resident() == resident_before, mode, "a replacement moves a slot, it does not add one");
    check(cache.verify_slots_invariant(), mode, "invariant holds after the valid swap");
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    const int64_t n_layers = 2, n_expert = 8, per_layer = 5, blob_bytes = 256;
    const int64_t slots = n_layers * per_layer;

    for (int sized = 0; sized < 2; ++sized) {
        const char* mode = sized ? "sized" : "uniform";
        strata::core::ExpertCache cache;
        std::string err;
        const bool opened =
            sized ? cache.open_sized(std::vector<int64_t>((size_t) slots, blob_bytes), n_layers, n_expert, err)
                  : cache.open(slots, n_layers, n_expert, blob_bytes, err);
        check(opened, mode, "open");
        if (!opened) {
            std::fprintf(stderr, "  %s\n", err.c_str());
            continue;
        }
        check(cache.slots() == slots, mode, "slots() is the full arena");
        cache.set_per_layer_admission(true);

        // ---- set_layer_slots: the uniform split matches the default division, an unequal split covers the arena
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            check(lo == l * per_layer && hi == (l + 1) * per_layer, mode, "default layer_slot_range");
        }
        check(cache.set_layer_slots({per_layer, per_layer}), mode, "set_layer_slots uniform");
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            check(lo == l * per_layer && hi == (l + 1) * per_layer, mode, "uniform layer_slot_range");
        }
        check(cache.set_layer_slots({3, slots - 3}), mode, "set_layer_slots unequal");
        {
            int64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
            cache.layer_slot_range(0, lo0, hi0);
            cache.layer_slot_range(1, lo1, hi1);
            check(lo0 == 0 && hi0 == 3 && lo1 == 3 && hi1 == slots, mode, "unequal split ranges");
            check(hi0 == lo1 && hi1 == slots, mode, "unequal split sums to slots");
        }
        check(!cache.set_layer_slots({3, slots - 4}), mode, "a split that does not cover the arena is refused");
        check(cache.set_layer_slots({}), mode, "set_layer_slots empty restores the default");
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            check(lo == l * per_layer && hi == (l + 1) * per_layer, mode, "restored layer_slot_range");
        }

        // ---- fill every slot of both layers in expert order, then make e=4 newest, then e=3, then e=1, with e=0
        // above e=2: lookups give stamps 15 (e=4), 11 (e=3), 8 (e=1), 6 (e=0), and e=2 keeps its admission stamp 3 -
        // so the kept three are e=4, e=3, e=1 and the drop order is e=0 then e=2.
        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            for (int64_t e = 0; e < per_layer; ++e) {
                const int32_t s = cache.admit(l, e);
                check(s == (int32_t) (lo + e), mode, "admit returns lo + e");
                const std::vector<uint8_t> blob = blob_for(l, e, blob_bytes);
                if (!cache.fill_slot_blocking(s, blob.data(), err)) {
                    check(false, mode, "fill_slot_blocking");
                    std::fprintf(stderr, "  %s\n", err.c_str());
                }
            }
            cache.record_lookup(l, 0);
            cache.record_lookup(l, 1);
            cache.record_lookup(l, 1);
            cache.record_lookup(l, 3);
            cache.record_lookup(l, 3);
            cache.record_lookup(l, 3);
            cache.record_lookup(l, 4);
            cache.record_lookup(l, 4);
            cache.record_lookup(l, 4);
            cache.record_lookup(l, 4);
        }
        check(cache.verify_slots_invariant(), mode, "invariant holds after the fill");
        check(cache.resident() == slots, mode, "resident() counts every filled slot");

        std::string kerr;
        check(cache.keep_hottest({3, 3}, kerr), mode, "keep_hottest");
        if (!kerr.empty()) std::fprintf(stderr, "  %s\n", kerr.c_str());
        check(cache.verify_slots_invariant(), mode, "invariant holds after keep_hottest");
        // admit() counted ten slots and keep_hottest dropped two per layer: resident() must follow the drop
        check(cache.resident() == n_layers * 3, mode, "resident() counts the compacted slots, not the admitted ones");

        for (int64_t l = 0; l < n_layers; ++l) {
            int64_t lo = 0, hi = 0;
            cache.layer_slot_range(l, lo, hi);
            for (int64_t e : {1, 3, 4}) {
                const int32_t s = cache.slot_of(l, e);
                check(s >= lo && s < lo + 3, mode, "a kept expert sits in [lo, lo + 3)");
                const std::vector<uint8_t> want = blob_for(l, e, blob_bytes);
                if (s < 0 || !cache.verify_slot(s, want.data(), err)) {
                    check(false, mode, "a kept expert's bytes survived the move");
                    std::fprintf(stderr, "  %s\n", err.c_str());
                }
            }
            check(cache.slot_of(l, 0) == strata::core::kNotResident, mode, "e=0 was dropped");
            check(cache.slot_of(l, 2) == strata::core::kNotResident, mode, "e=2 was dropped");
            check(cache.slot_of(l, 1) == (int32_t) (lo + 1), mode, "e=1 stays at lo + 1");
            check(cache.slot_of(l, 4) == (int32_t) lo, mode, "the newest expert takes lo");
            check(cache.slot_of(l, 3) == (int32_t) (lo + 2), mode, "the third hottest takes lo + 2");
            const std::vector<int32_t> dropped = cache.pop_recall(l, 2);
            check(dropped.size() == 2 && dropped[0] == 0 && dropped[1] == 2, mode, "recall is MRU-first [0, 2]");
            check(cache.pop_recall(l, 2).empty(), mode, "recall is empty after the pop");
        }

        // ---- replace(): only a real same-layer move may touch the tables.  A bad index, the same expert, an expert
        // that owns no slot and an expert that ALREADY owns one must each change nothing - the count, the tables, the
        // slot's bytes and the residency/slot_owner_ bijection stay as they are.  A real replacement moves the slot.
        {
            int64_t lo0 = 0, hi0 = 0;
            cache.layer_slot_range(0, lo0, hi0);
            const int32_t before = cache.slot_of(0, 1);
            const std::vector<uint8_t> kept = blob_for(0, 1, blob_bytes);
            check(before == (int32_t) (lo0 + 1), mode, "expert 1 owns lo + 1 before replace()");
            cache.replace(-1, 1, 2);                 // a layer below the table
            cache.replace(n_layers, 1, 2);           // a layer at/above it
            cache.replace(0, 1, (int32_t) n_expert); // an expert at/above it
            cache.replace(0, -1, 2);                 // an expert below it
            cache.replace(0, 1, 1);                  // the same expert: nothing moved
            cache.replace(0, 0, 2);                  // old_expert owns no slot: there is nothing to move
            cache.replace(0, 1, 3);                  // new_expert already owns lo + 2: it must keep it
            check(cache.verify_slots_invariant(), mode, "the refused replace() calls left the bijection intact");
            check(cache.resident() == n_layers * 3, mode, "the refused replace() calls changed no count");
            check(cache.slot_of(0, 1) == before, mode, "the refused replace() calls left expert 1 in its slot");
            check(cache.slot_of(0, 3) == (int32_t) (lo0 + 2), mode, "a resident new_expert keeps its own slot");
            check(cache.slot_of(0, 0) == strata::core::kNotResident &&
                      cache.slot_of(0, 2) == strata::core::kNotResident,
                  mode, "the refused replace() calls made nothing resident");
            if (!cache.verify_slot(before, kept.data(), err)) {
                check(false, mode, "the refused replace() calls left expert 1's bytes alone");
                std::fprintf(stderr, "  %s\n", err.c_str());
            }
            // the real move: expert 1's slot becomes expert 2's - one slot, one count, two pairs swapped over
            cache.replace(0, 1, 2);
            check(cache.slot_of(0, 1) == strata::core::kNotResident, mode, "replace() freed expert 1");
            check(cache.slot_of(0, 2) == before, mode, "replace() gave expert 2 the slot expert 1 held");
            check(cache.resident() == n_layers * 3, mode, "a replacement moves a slot, it does not add one");
            check(cache.verify_slots_invariant(), mode, "invariant holds after a valid replace()");
        }
    }

    test_heterogeneous_capacity_refusal();
    test_shrunk_admit_and_cursor_clamp();
    test_shrink_occupied_keep_hottest();
    test_uniform_keep_hottest_resident_consistency();
    test_replace_contract();

    if (g_fail != 0) {
        std::fprintf(stderr, "expert cache keep_hottest: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::puts("expert cache keep_hottest: uniform and sized caches passed");
    return 0;
}
