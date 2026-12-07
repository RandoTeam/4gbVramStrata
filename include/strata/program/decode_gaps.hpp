#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

using GapClock = std::chrono::steady_clock;

enum class GapCause : uint8_t {
    window_gpu, cpu_offload, kv, emit, idle, command, other, kReserved = 8, kCount = 16
};

inline const char* cause_name(GapCause c) {
    switch (c) {
        case GapCause::window_gpu: return "window_gpu";
        case GapCause::cpu_offload: return "cpu_offload";
        case GapCause::kv: return "kv";
        case GapCause::emit: return "emit";
        case GapCause::idle: return "idle";
        case GapCause::command: return "command";
        case GapCause::other: return "other";
        default: return "reserved";
    }
}

struct WindowParts {
    double gpu_wait_ms = 0;
    double cpu_offload_ms = 0;
    double host_ms = 0;
    double launch_ms = 0;
    double side_gpu_wait_ms = 0;
    double side_cpu_ms = 0;
};

struct WindowRecord {
    int slot = 0;
    const char* site = "";
    GapClock::time_point emitted{};
    double gap_ms = -1;
    double window_ms = 0;
    double round_ms = 0;
    double round_offload_ms = 0;
    double emit_ms = 0;
    double kv_ms = 0;
    double idle_ms = 0;
    double command_ms = 0;
    bool have_parts = false;
    WindowParts parts;
    bool excluded = false;
};

inline WindowParts parts_diff(const WindowParts& now, const WindowParts& before) {
    const auto d = [](auto x, auto y) { const auto v = x - y; return v < 0 ? x : v; };
    WindowParts p;
    p.gpu_wait_ms = d(now.gpu_wait_ms, before.gpu_wait_ms);
    p.cpu_offload_ms = d(now.cpu_offload_ms, before.cpu_offload_ms);
    p.host_ms = d(now.host_ms, before.host_ms);
    p.launch_ms = d(now.launch_ms, before.launch_ms);
    p.side_gpu_wait_ms = d(now.side_gpu_wait_ms, before.side_gpu_wait_ms);
    p.side_cpu_ms = d(now.side_cpu_ms, before.side_cpu_ms);
    return p;
}

inline GapCause pick_cause(const WindowRecord& r) {
    double off = 0;
    if (r.have_parts)
        off = std::min(r.window_ms, std::max(0.0, r.parts.cpu_offload_ms)) +
              std::min(r.round_ms, std::max(0.0, r.round_offload_ms));
    const double win = r.window_ms + r.round_ms - off;
    const double v[7] = {win, off, r.kv_ms, r.emit_ms, r.idle_ms, r.command_ms,
                         r.gap_ms - (win + off + r.kv_ms + r.emit_ms + r.idle_ms + r.command_ms)};
    int best = 0;
    for (int i = 1; i < 6; ++i) if (v[i] > v[best]) best = i;
    if (v[6] > 0 && v[6] > v[best]) best = 6;
    return (GapCause) best;
}

class GapWarnings {
public:
    static constexpr int kMaxSlots = 64;
    static constexpr int kHourCap = 1000;
    static constexpr int64_t kHourMs = 3600000;
    static constexpr int64_t kRateMs = 1000;

    explicit GapWarnings(double bar_ms = 50.0, bool enabled = true) : enabled_(enabled), bar_ms_(bar_ms) {
        for (int s = 0; s < kMaxSlots; ++s) {
            last_gap_[s] = -1;
            for (int c = 0; c < kCauses; ++c) {
                last_line_ms_[s][c] = kNoLine;
                suppressed_[s][c] = 0;
            }
        }
    }

    void configure(bool enabled, double bar_ms = 50.0, bool all = false) {
        enabled_ = enabled;
        bar_ms_ = bar_ms;
        all_ = all;
    }

    bool judge(const WindowRecord& r) {
        if (r.excluded || r.gap_ms < 0 || r.slot < 0 || r.slot >= kMaxSlots) return false;
        last_gap_[r.slot] = r.gap_ms;
        ++version_;
        if (r.gap_ms <= bar_ms_) return false;
        const GapCause cause = pick_cause(r);
        const int c = (int) cause;
        ++counts_[c];
        if (r.gap_ms > gap_max_ms_) gap_max_ms_ = r.gap_ms;
        note_last(r, cause);
        ++req_[r.slot].counts[c];
        if (r.gap_ms > req_[r.slot].gap_max_ms) req_[r.slot].gap_max_ms = r.gap_ms;
        if (enabled_ && cause != GapCause::kv) warn_line(r, cause);
        return true;
    }

    bool on_window(const WindowRecord& r) { return judge(r); }

    std::vector<std::string> take_lines() {
        std::vector<std::string> out;
        out.swap(pending_);
        return out;
    }

    void reset_request(int slot) {
        if (slot >= 0 && slot < kMaxSlots) req_[slot] = RequestTally{};
    }

    void request_begin(int slot) { reset_request(slot); }

    std::string summary(int slot) {
        if (slot < 0 || slot >= kMaxSlots) return "";
        const RequestTally q = req_[slot];
        reset_request(slot);
        if (!enabled_) return "";
        int64_t over = 0;
        for (int c = 0; c < kCauses; ++c) over += q.counts[c];
        if (over == 0) return "";
        char b[512];
        std::snprintf(b, sizeof b,
                      "strata gap: summary slot=%d over_bar=%lld gap_max_ms=%.1f window_gpu=%lld cpu_offload=%lld "
                      "kv=%lld emit=%lld idle=%lld command=%lld other=%lld",
                      slot, (long long) over, q.gap_max_ms, (long long) q.counts[0], (long long) q.counts[1],
                      (long long) q.counts[2], (long long) q.counts[3], (long long) q.counts[4],
                      (long long) q.counts[5], (long long) q.counts[6]);
        return b;
    }

    std::string take_request_summary(int slot) { return summary(slot); }

    std::string xgap_line(GapClock::time_point now, GapClock::time_point start, double decode_busy_s,
                          int64_t decode_tokens) const {
        char buf[128];
        std::string s = "XGAP v=1 enabled=";
        s += enabled_ ? "1" : "0";
        std::snprintf(buf, sizeof buf, " bar_ms=%g now_ms=%lld start_ms=%lld", bar_ms_,
                      (long long) steady_ms(now), (long long) steady_ms(start));
        s += buf + std::string(" counts=");
        for (int c = 0; c < kCauses; ++c) {
            if (c) s += ",";
            s += cause_name((GapCause) c);
            s += ":" + std::to_string(counts_[c]);
        }
        std::snprintf(buf, sizeof buf, " gap_max_ms=%.1f decode_busy_s=%.3f decode_tokens=%lld", gap_max_ms_,
                      decode_busy_s, (long long) decode_tokens);
        s += buf;
        s += " last=";
        if (last_n_ == 0) s += "-";
        else for (int i = 0; i < last_n_; ++i) {
            const LastGap& g = last_[(last_head_ + i) % kLastRing];
            s += (i ? ";" : "") + std::to_string(g.slot) + ":" + std::to_string(g.t_ms) + ":" +
                 num1(g.gap_ms) + ":" + cause_name(g.cause) + ":" + g.site;
        }
        s += " slots=";
        int shown = 0;
        for (int slot = 0; slot < kMaxSlots; ++slot) {
            if (last_gap_[slot] < 0) continue;
            s += (shown++ ? "," : "") + std::to_string(slot) + ":" + num1(last_gap_[slot]);
        }
        if (!shown) s += "-";
        return s + "\n";
    }

    bool xgap_due(GapClock::time_point now) {
        if (!first_xgap_) {
            if (steady_ms(now) - steady_ms(xgap_at_) < kRateMs) return false;
            if (version_ == sent_version_) return false;
        }
        first_xgap_ = false;
        xgap_at_ = now;
        sent_version_ = version_;
        return true;
    }

    int64_t counts(GapCause c) const {
        const int i = (int) c;
        return i >= 0 && i < (int) GapCause::kCount ? counts_[i] : 0;
    }
    double gap_max_ms() const { return gap_max_ms_; }
    double last_gap_ms(int slot) const { return slot >= 0 && slot < kMaxSlots ? last_gap_[slot] : -1; }

private:
    static constexpr int kCauses = 7;
    static constexpr int kLastRing = 8;
    static constexpr int64_t kNoLine = -1;

    struct RequestTally { int64_t counts[kCauses] = {}; double gap_max_ms = 0; };
    struct LastGap {
        int slot = 0;
        int64_t t_ms = 0;
        double gap_ms = 0;
        GapCause cause = GapCause::other;
        char site[32] = {};
    };

    static int64_t steady_ms(GapClock::time_point t) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count();
    }
    static std::string num1(double v) {
        char b[32];
        std::snprintf(b, sizeof b, "%.1f", v);
        return b;
    }

    void note_last(const WindowRecord& r, GapCause cause) {
        LastGap g;
        g.slot = r.slot;
        g.t_ms = steady_ms(r.emitted);
        g.gap_ms = r.gap_ms;
        g.cause = cause;
        std::snprintf(g.site, sizeof g.site, "%s", r.site ? r.site : "");
        if (last_n_ < kLastRing) last_[last_n_++] = g;
        else {
            last_[last_head_] = g;
            last_head_ = (last_head_ + 1) % kLastRing;
        }
    }

    void warn_line(const WindowRecord& r, GapCause cause) {
        const int64_t now = steady_ms(r.emitted);
        if (budget_start_ms_ == kNoLine) budget_start_ms_ = now;
        else if (now - budget_start_ms_ >= kHourMs) {
            if (capped_) {
                pending_.push_back("strata gap: gap warnings: " + std::to_string(capped_dropped_) +
                                   " lines suppressed in the last hour");
            }
            lines_ = 0;
            capped_ = false;
            capped_dropped_ = 0;
            budget_start_ms_ = now;
        }
        if (capped_) { ++capped_dropped_; return; }
        const int c = (int) cause;
        if (!all_ && last_line_ms_[r.slot][c] != kNoLine && now - last_line_ms_[r.slot][c] < kRateMs) {
            ++suppressed_[r.slot][c];
            return;
        }
        std::string line;
        if (lines_ >= kHourCap) {
            capped_ = true;
            line = "strata gap: gap warnings capped for this hour";
        } else {
            const int64_t sup = suppressed_[r.slot][c];
            suppressed_[r.slot][c] = 0;
            last_line_ms_[r.slot][c] = now;
            ++lines_;
            const char* site = r.site ? r.site : "";
            char b[768];
            if (r.have_parts) {
                std::snprintf(b, sizeof b,
                              "strata gap: slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s window_ms=%.1f "
                              "round_ms=%.1f emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f gpu_wait_ms=%.1f "
                              "cpu_offload_ms=%.1f host_ms=%.1f launch_ms=%.1f side_gpu_wait_ms=%.1f side_cpu_ms=%.1f "
                              "t=%lld suppressed=%lld",
                              r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.window_ms, r.round_ms, r.emit_ms,
                              r.kv_ms, r.idle_ms, r.command_ms, r.parts.gpu_wait_ms, r.parts.cpu_offload_ms,
                              r.parts.host_ms, r.parts.launch_ms, r.parts.side_gpu_wait_ms, r.parts.side_cpu_ms,
                              (long long) now, (long long) sup);
            } else {
                std::snprintf(b, sizeof b,
                              "strata gap: slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s window_ms=%.1f "
                              "round_ms=%.1f emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f t=%lld suppressed=%lld",
                              r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.window_ms, r.round_ms, r.emit_ms,
                              r.kv_ms, r.idle_ms, r.command_ms, (long long) now, (long long) sup);
            }
            line = b;
        }
        pending_.push_back(std::move(line));
    }

    bool enabled_ = true;
    double bar_ms_ = 50;
    bool all_ = false;
    double gap_max_ms_ = 0;
    int64_t counts_[(int) GapCause::kCount] = {};
    double last_gap_[kMaxSlots];
    RequestTally req_[kMaxSlots];
    int64_t last_line_ms_[kMaxSlots][kCauses];
    int64_t suppressed_[kMaxSlots][kCauses];
    int64_t lines_ = 0;
    bool capped_ = false;
    int64_t budget_start_ms_ = kNoLine;
    int64_t capped_dropped_ = 0;
    LastGap last_[kLastRing];
    int last_n_ = 0;
    int last_head_ = 0;
    uint64_t version_ = 0;
    uint64_t sent_version_ = 0;
    bool first_xgap_ = true;
    GapClock::time_point xgap_at_{};
    std::vector<std::string> pending_;
};

}  // namespace strata::program
