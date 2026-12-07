#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::program {

class FlightRecorder {
public:
    void configure(double window_s) {
        std::lock_guard<std::mutex> lock(mu_);
        window_s_.store(window_s, std::memory_order_relaxed);
        if (window_s <= 0.0) spans_.clear();
        prune_locked(now_us());
    }

    void set_dir(const std::string& dir) {
        std::lock_guard<std::mutex> lock(mu_);
        custom_dir_ = dir;
    }

    void set_gap_ms(double ms) {
        gap_ms_.store(ms, std::memory_order_relaxed);
    }

    bool enabled() const { return window_s_.load(std::memory_order_relaxed) > 0.0; }

    void record(int slot, const char* cat, const char* name, int64_t dur_us,
                const char* args_json = nullptr) {
        if (!enabled()) return;
        const int64_t ts = now_us();
        std::lock_guard<std::mutex> lock(mu_);
        if (window_s_.load(std::memory_order_relaxed) <= 0.0) return;
        Span span;
        span.slot = slot;
        span.cat = cat ? cat : "";
        span.name = name ? name : "";
        span.ts = ts;
        span.dur = dur_us;
        span.args_json = args_json ? args_json : "";
        spans_.push_back(std::move(span));
        prune_locked(ts);
        if (spans_.size() > kMaxSpans) spans_.erase(spans_.begin(), spans_.begin() + (spans_.size() - kMaxSpans));
    }

    std::string handle_trace_command() {
        if (!enabled()) return "TRACE ERR the flight recorder is off (--trace-ring)\n";
        bool expected = false;
        if (!dumping_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
            return "TRACE ERR a dump is being written\n";

        try {
            std::vector<Span> snapshot;
            {
                std::lock_guard<std::mutex> lock(mu_);
                prune_locked(now_us());
                snapshot = spans_;
                dump_dir_ = custom_dir_;
            }
            std::string path;
            std::string err;
            if (!write_dump_locked(snapshot, "command", path, err))
                return finish_error(err);
            dumping_.store(false, std::memory_order_release);
            return "TRACE path=" + path + "\n";
        } catch (const std::exception& e) {
            return finish_error(e.what());
        } catch (...) {
            return finish_error("unknown trace error");
        }
    }

    std::string maybe_dump_on_gap(double gap_ms) {
        if (!enabled() || gap_ms <= 0.0 ||
            gap_ms < gap_ms_.load(std::memory_order_relaxed))
            return "";

        try {
            std::vector<Span> snapshot;
            {
                std::lock_guard<std::mutex> lock(mu_);
                const int64_t now = now_us();
                if (last_gap_dump_us_ != 0 &&
                    now - last_gap_dump_us_ < 60000000LL)
                    return "";
                bool expected = false;
                if (!dumping_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
                    return "";
                last_gap_dump_us_ = now;
                prune_locked(now);
                snapshot = spans_;
                dump_dir_ = custom_dir_;
            }

            std::string path;
            std::string err;
            const bool success = write_dump_locked(snapshot, "gap", path, err);
            dumping_.store(false, std::memory_order_release);
            return success ? path : "";
        } catch (...) {
            dumping_.store(false, std::memory_order_release);
            return "";
        }
    }

private:
    struct Span {
        int slot = 0;
        std::string cat;
        std::string name;
        std::string args_json;
        int64_t ts = 0;
        int64_t dur = 0;
    };

    static constexpr size_t kMaxSpans = 16384;

    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static long long process_id() {
#ifdef _WIN32
        return (long long) _getpid();
#else
        return (long long) getpid();
#endif
    }

    static std::string json_escape(const std::string& value) {
        std::ostringstream out;
        for (const unsigned char c : value) {
            switch (c) {
                case '\"': out << "\\\""; break;
                case '\\': out << "\\\\"; break;
                case '\b': out << "\\b"; break;
                case '\f': out << "\\f"; break;
                case '\n': out << "\\n"; break;
                case '\r': out << "\\r"; break;
                case '\t': out << "\\t"; break;
                default:
                    if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << (int) c;
                    else out << (char) c;
            }
        }
        return out.str();
    }

    bool write_dump_locked(const std::vector<Span>& snapshot, const char* tag,
                           std::string& out_path, std::string& err) {
        try {
            std::string custom_dir;
            {
                std::lock_guard<std::mutex> lock(mu_);
                custom_dir = dump_dir_;
            }

            std::filesystem::path dir;
            bool use_default = custom_dir.empty();
            if (use_default) {
                try {
                    dir = std::filesystem::temp_directory_path() / "strata-traces";
                } catch (...) {
                    dir = "/tmp/strata-traces";
                }
            } else {
                dir = custom_dir;
            }

            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec && use_default) {
                dir = "/tmp/strata-traces";
                ec.clear();
                std::filesystem::create_directories(dir, ec);
            }
            if (ec) {
                err = "cannot create trace directory: " + ec.message();
                return false;
            }

            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();
            std::ostringstream filename;
            filename << "strata-trace-" << process_id() << "-" << ms << "-" << tag << ".json";
            const std::filesystem::path path = dir / filename.str();
            std::ofstream out(path);
            if (!out) {
                err = "cannot open trace file";
                return false;
            }
            out << "{\"traceEvents\":[";
            for (size_t i = 0; i < snapshot.size(); ++i) {
                if (i) out << ",";
                const Span& span = snapshot[i];
                out << "{\"ph\":\"X\",\"cat\":\"" << json_escape(span.cat)
                    << "\",\"name\":\"" << json_escape(span.name)
                    << "\",\"pid\":1,\"tid\":" << span.slot
                    << ",\"ts\":" << span.ts << ",\"dur\":" << span.dur;
                if (!span.args_json.empty()) out << ",\"args\":" << span.args_json;
                out << "}";
            }
            out << "]}\n";
            if (!out) {
                err = "cannot write trace file";
                return false;
            }
            out_path = path.string();
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        } catch (...) {
            err = "unknown trace error";
            return false;
        }
    }

    void prune_locked(int64_t now) {
        const double seconds = window_s_.load(std::memory_order_relaxed);
        if (seconds <= 0.0) {
            spans_.clear();
            return;
        }
        const int64_t cutoff = now - (int64_t) (seconds * 1000000.0);
        size_t first = 0;
        while (first < spans_.size() && spans_[first].ts < cutoff) ++first;
        if (first) spans_.erase(spans_.begin(), spans_.begin() + first);
    }

    std::string finish_error(const std::string& why) {
        dumping_.store(false, std::memory_order_release);
        return "TRACE ERR " + why + "\n";
    }

    mutable std::mutex mu_;
    std::atomic<double> window_s_{0.0};
    std::atomic<double> gap_ms_{0.0};
    std::atomic<bool> dumping_{false};
    std::string custom_dir_;
    std::string dump_dir_;
    int64_t last_gap_dump_us_ = 0;
    std::vector<Span> spans_;
};

}  // namespace strata::program
