#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::program {

struct LookupCounts {
    int64_t hits = 0, lookups = 0, offloaded = 0, files = 0;
};

struct SlotTally {
    static constexpr int kPositions = 16;
    int64_t windows = 0, tokens = 0;
    LookupCounts look;
    int64_t offered[kPositions] = {}, accepted[kPositions] = {};
    int positions = 0;
    bool changed = false;
};

class ConsoleStats {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kEverySeconds = 1.0;

    bool on() const { return on_; }
    void set_on(bool value) { on_ = value; }

    void start(int slot) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        t = SlotTally{};
        t.changed = true;
    }

    void window(int slot, int offered, int accepted, int tokens) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        ++t.windows;
        t.tokens += tokens;
        if (offered > SlotTally::kPositions) offered = SlotTally::kPositions;
        if (offered < 0) offered = 0;
        if (accepted < 0) accepted = 0;
        if (accepted > offered) accepted = offered;
        for (int j = 0; j < offered; ++j) ++t.offered[j];
        for (int j = 0; j < accepted; ++j) ++t.accepted[j];
        if (offered > t.positions) t.positions = offered;
        t.changed = true;
        if (!in_round(slot)) round_.push_back(slot);
    }

    void lookups_begin(const LookupCounts& c) {
        look0_ = c;
        round_.clear();
    }

    void lookups_end(const LookupCounts& c) {
        const LookupCounts d{c.hits - look0_.hits, c.lookups - look0_.lookups, c.offloaded - look0_.offloaded,
                             c.files - look0_.files};
        for (const int slot : round_) {
            LookupCounts& l = at(slot).look;
            l.hits += d.hits;
            l.lookups += d.lookups;
            l.offloaded += d.offloaded;
            l.files += d.files;
        }
        round_.clear();
        look0_ = c;
    }

    bool due(Clock::time_point now, bool force) {
        if (!on_) return false;
        if (!force && std::chrono::duration<double>(now - last_).count() < kEverySeconds) return false;
        last_ = now;
        return true;
    }

    std::string slot_lines() {
        std::string out;
        for (size_t i = 0; i < tally_.size(); ++i) {
            if (!tally_[i].changed) continue;
            tally_[i].changed = false;
            out += slot_line((int) i);
        }
        return out;
    }

    std::string slot_line(int slot) const {
        const SlotTally& t = tally_[(size_t) slot];
        std::string s = "XSLOT " + std::to_string(slot) + " " + std::to_string(t.windows) + " " +
                        std::to_string(t.tokens) + " " + std::to_string(t.look.hits) + " " +
                        std::to_string(t.look.lookups) + " " + std::to_string(t.look.offloaded) + " " +
                        std::to_string(t.look.files) + " ";
        if (t.positions == 0) s += "-";
        for (int j = 0; j < t.positions; ++j)
            s += (j ? "," : "") + std::to_string(t.accepted[j]) + "/" + std::to_string(t.offered[j]);
        return s + "\n";
    }

    const SlotTally* slot(int value) const {
        return value >= 0 && (size_t) value < tally_.size() ? &tally_[(size_t) value] : nullptr;
    }

    static std::string map_line(int64_t total, const std::vector<uint8_t>& homes,
                                const std::vector<uint32_t>& routed) {
        std::string s = "XMAP " + std::to_string(total) + " ";
        for (const uint8_t h : homes) s += (char) ('0' + (h > 9 ? 9 : h));
        s += " ";
        for (size_t i = 0; i < routed.size(); ++i) s += (i ? "," : "") + std::to_string(routed[i]);
        return s + "\n";
    }

private:
    SlotTally& at(int slot) {
        if (slot < 0) slot = 0;
        if ((size_t) slot >= tally_.size()) tally_.resize((size_t) slot + 1);
        return tally_[(size_t) slot];
    }

    bool in_round(int slot) const {
        for (const int value : round_) if (value == slot) return true;
        return false;
    }

    bool on_ = false;
    std::vector<SlotTally> tally_;
    std::vector<int> round_;
    LookupCounts look0_;
    Clock::time_point last_{};
};

}  // namespace strata::program
