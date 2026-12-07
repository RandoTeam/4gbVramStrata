// src/fourgbvram/main.cpp - strata-fourgbvram: GLM 5.3 Flash from its GGUF.
//
//   strata-fourgbvram --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   strata-fourgbvram --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `strata --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "conversations.hpp"
#include "engine.hpp"
#include "guesses.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/program/console_stats.hpp"
#include "strata/program/decode_gaps.hpp"
#include "strata/program/flight_recorder.hpp"
#include "strata/program/grammar/guard.hpp"
#include "strata/program/grammar/tool_form.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef far   // a word of this file's
#endif

#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace {

using strata::fourgbvram::CacheOptions;
using strata::fourgbvram::Conversations;
using strata::fourgbvram::Engine;
using strata::fourgbvram::Guesses;
using strata::fourgbvram::KvFmt;
using strata::fourgbvram::Options;
using strata::program::grammar::Guard;
using strata::program::grammar::PackVocab;
using strata::program::grammar::Redraw;
using strata::program::grammar::ReplyForm;
using strata::program::grammar::ToolForm;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// serve() saves the experts' use after its first answer and then after an answer when the last save is this long
// ago, and not only when it is told to quit: a server that is ended on Windows takes its engine with it at once.
// A save is a file of some 40 KB and a rename.
constexpr double kProfileSaveMs = 10000.0;

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 6;

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.
// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

static int block_window_cap() {
    static const int cap = [] {
        const char* v = std::getenv("STRATA_BLOCK_WINDOW");
        if (!v || !v[0]) return kBlockWindow;
        return std::clamp(std::atoi(v), 1, strata::spec::DraftPolicy::kMaxT);
    }();
    return cap;
}

static int copy_match_min() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_COPY_MATCH");
        if (!v || !v[0]) return kCopyMatch;
        return std::clamp(std::atoi(v), 3, 64);
    }();
    return m;
}

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Strata's engine reads its chunks.
constexpr int kPiece = 8;

// After a BCOK the BGENs of the prompts it names come one after the other, each as soon as the server has the last
// one's BADM: the slots wait this long for the next one before they write a step.  16 clients of Qwen3.6 at 12 GB
// had a step of 35-50 ms between each two of them.
constexpr double kCoWaitMs = 20.0;

// A session file (SAVE, RESTORE) starts with this, moves its rows this many bytes at a time, each followed by a
// SESSION line, and a SAVE leaves this much of its disk free, the default of the other engine's.
constexpr char kSessionMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
constexpr size_t kSessionPiece = 16u << 20;
constexpr uint64_t kSessionFreeMib = 4096;
constexpr uint64_t kSessionFrame = sizeof kSessionMagic + 8 + 8;   // around the conversation's bytes: the magic,
                                                                   // what the file is bound to, the hash

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    float tfs = 1.f, typical = 1.f, top_a = 0.f;
    float xtc_prob = 0.f, xtc_thresh = 0.1f;
    float dyna_low = 0.f, dyna_high = 0.f, dyna_exp = 1.f;
    float smooth_factor = 0.f, smooth_curve = 1.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

// The host-side sampler chain, in the order shared with KoboldCPP/Basalt.
class Sampler {
public:
    /// pick() is most_likely() of the logits as they are: no temperature and no penalty.
    static bool greedy(const Sampling& s) {
        return s.temperature <= 0.f && s.xtc_prob <= 0.f && !penalizes(s);
    }

    int pick(const float* logits, int n_vocab, const Sampling& s, const int32_t* hist, size_t hist_n,
             std::mt19937_64& rng, const float* bias = nullptr) {
        if (penalizes(s) || bias) {
            pen_.assign(logits, logits + n_vocab);
            if (penalizes(s)) penalize(s, hist, hist_n);
            if (bias)
                for (int i = 0; i < n_vocab; ++i) pen_[(size_t) i] += bias[i];
            logits = pen_.data();
        }

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (!std::isfinite(logits[i])) continue;
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        if (cand_.empty()) return -1;
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);

        if (s.top_a > 0.f && cand_.size() > 1) {
            softmax();
            const double floor = p_[0] * s.top_a;
            size_t keep = 1;
            while (keep < cand_.size() && p_[keep] >= floor) ++keep;
            cand_.resize(keep);
        }
        if (s.tfs < 1.f && cand_.size() > 2) {
            softmax();
            double total = 0.0;
            std::vector<double> curvature(cand_.size(), 0.0);
            for (size_t i = 1; i + 1 < p_.size(); ++i) {
                curvature[i] = std::abs((p_[i - 1] - p_[i]) - (p_[i] - p_[i + 1]));
                total += curvature[i];
            }
            if (total > 0.0) {
                double cum = 0.0;
                size_t keep = 1;
                for (size_t i = 1; i + 1 < curvature.size(); ++i) {
                    cum += curvature[i] / total;
                    if (cum > s.tfs) break;
                    keep = i + 1;
                }
                cand_.resize(keep);
            }
        }
        if (s.typical < 1.f && cand_.size() > 1) {
            softmax();
            double entropy = 0.0;
            for (double p : p_)
                if (p > 0.0) entropy -= p * std::log(p);
            std::vector<std::pair<double, Cand>> order;
            order.reserve(cand_.size());
            for (size_t i = 0; i < cand_.size(); ++i)
                order.push_back({std::abs(-std::log(std::max(p_[i], std::numeric_limits<double>::min())) - entropy),
                                 cand_[i]});
            std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < order.size(); ++keep) {
                const double p = std::exp((double) (order[keep].second.logit - cand_[0].logit));
                cum += p;
                if (cum >= s.typical) { ++keep; break; }
            }
            keep = std::max<size_t>(1, keep);
            cand_.clear();
            for (size_t i = 0; i < keep; ++i) cand_.push_back(order[i].second);
            std::sort(cand_.begin(), cand_.end(), by_logit);
        }
        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }

        float temperature = s.temperature;
        if (s.dyna_high > 0.f) {
            softmax();
            double entropy = 0.0;
            for (double p : p_)
                if (p > 0.0) entropy -= p * std::log(p);
            const double max_entropy = std::log((double) std::max<size_t>(cand_.size(), 2));
            const double confidence = std::max(0.0, std::min(1.0, 1.0 - entropy / max_entropy));
            temperature = s.dyna_low + (s.dyna_high - s.dyna_low) *
                                         (float) std::pow(confidence, s.dyna_exp);
        }
        if (temperature <= 0.f) {
            if (s.xtc_prob > 0.f && cand_.size() > 1 && std::uniform_real_distribution<float>(0.f, 1.f)(rng) < s.xtc_prob) {
                softmax();
                size_t keep = 1;
                while (keep < cand_.size() && p_[keep] > s.xtc_thresh) ++keep;
                cand_.resize(keep);
            }
            return cand_[0].id;
        }
        for (Cand& c : cand_) {
            if (s.smooth_factor > 0.f) {
                const float shaped = std::copysign(std::pow(std::abs(c.logit), s.smooth_curve), c.logit);
                c.logit = c.logit * (1.f - s.smooth_factor) + shaped * s.smooth_factor;
            }
            c.logit /= temperature;
        }
        if (s.xtc_prob > 0.f && cand_.size() > 1 &&
            std::uniform_real_distribution<float>(0.f, 1.f)(rng) < s.xtc_prob) {
            softmax();
            size_t first_kept = 0;
            while (first_kept + 1 < cand_.size() && p_[first_kept] > s.xtc_thresh) ++first_kept;
            if (first_kept > 0) cand_.erase(cand_.begin(), cand_.begin() + (std::ptrdiff_t) first_kept);
        }
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const int32_t* hist, size_t hist_n) {
        const size_t n = s.penalty_last_n < 0 ? hist_n : std::min(hist_n, (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = hist_n - n; i < hist_n; ++i) ++seen_[hist[i]];
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

int32_t guarded_pick(Sampler& sampler, const float* logits, int n_vocab, const Sampling& s,
                     const int32_t* hist, size_t hist_n, std::mt19937_64& rng, Guard* guard) {
    const auto draw = [&](const float* row, const float* bias) {
        return (int32_t) sampler.pick(row, n_vocab, s, hist, hist_n, rng, bias);
    };
    int32_t token = draw(logits, nullptr);
    if (!guard || !guard->on() || token < 0) return token;
    if (guard->scan(&token, 1, 0) < 0) return token;
    const Redraw result = guard->redraw(
        {}, [&](const std::vector<float>& bias, int32_t& picked) {
            picked = draw(logits, bias.data());
            return picked >= 0;
        }, [&](std::vector<float>& row) {
            row.assign(logits, logits + n_vocab);
            return true;
        }, token);
    return result == Redraw::dead || result == Redraw::failed ? -1 : token;
}

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<strata::fourgbvram::Image> at;
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out) {
    struct Record {
        int n, nx;
        size_t off;
    };
    std::vector<Record> records;
    out = Pictures{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string err;
    for (;;) {
        int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
            break;
        }
        const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
        out.rows.resize(off + count);
        if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
            err = "short embeddings file";
            break;
        }
        records.push_back({hdr[1], hdr[2], off});
    }
    std::fclose(f);
    if (!err.empty()) return err;

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = out.rows.data() + r.off;
        const int32_t grid[2] = {r.n, r.nx};
        const uint64_t h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), fnv1a(grid, sizeof grid));
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return !q_.empty(); });
        std::string s = std::move(q_.front());
        q_.pop_front();
        return s;
    }
    /// The next line when there is one.
    bool try_pop(std::string& s) {
        std::lock_guard<std::mutex> l(m_);
        if (q_.empty()) return false;
        s = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// The next line when one comes within `ms`.
    bool pop_for(std::string& s, double ms) {
        std::unique_lock<std::mutex> l(m_);
        if (!cv_.wait_for(l, std::chrono::duration<double, std::milli>(ms), [this] { return !q_.empty(); }))
            return false;
        s = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// The lines waiting that start with `head`, out of the queue, the others left in their order.
    std::vector<std::string> take(const char* head) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<std::string> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->rfind(head, 0) == 0) {
                out.push_back(std::move(*it));
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    std::atomic<bool> stop{false};
    std::atomic<int> stats_req{0};
    std::atomic<bool> trace_req{false};

private:
    void read() {
        std::string l;
        bool quit = false;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            quit = quit || l == "QUIT";
            if (l == "STOP") stop.store(true);
            else if (l == "STATS" || l == "STATS 1") { stats_req.store(1); push(l); }
            else if (l == "NOSTATS" || l == "STATS 0") { stats_req.store(-1); push(l); }
            else if (l == "TRACE") { trace_req.store(true); push(l); }
            else push(l);
        }
        // The server closes the input after its QUIT; without one, the server is gone (#195: the engine then
        // ended with nothing in its log)
        if (!quit)
            std::fprintf(stderr, "strata-fourgbvram: the engine's input closed without a QUIT (the server ended, or was "
                                 "ended); the engine ends\n");
        push("QUIT");
    }
    void push(std::string s) {
        { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(s)); }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::thread th_;
};

// logprobs=K: one `LP` line for the token just emitted, from the logits it was picked from (before sampling,
// penalties and temperature).  The format is the one src/program/generate.cpp's emit_lp_line prints, so one
// server-side reader serves both engines.  A logit that is not finite carries no probability: it counts as
// -INFINITY and is left off the line, and a row with no finite logit at all is the same `LP nan` that function
// prints when it cannot read the row.
static void emit_lp_line_raw(int tid, const float* logits, int n_vocab, int logprobs_top) {
    if (logprobs_top < 0 || logits == nullptr || n_vocab <= 0) return;
    if (tid < 0 || tid >= n_vocab) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (int v = 0; v < n_vocab; ++v) {
        const float x = logits[v];
        if (std::isfinite(x) && x > mx) mx = x;
    }
    const float own = logits[tid];
    if (!std::isfinite(mx) || !std::isfinite(own)) {
        std::printf("LP nan\n");
        return;
    }
    double se = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        const float x = logits[v];
        if (std::isfinite(x)) se += std::exp((double) x - (double) mx);
    }
    const double lse = (double) mx + std::log(se);
    std::printf("LP %.6f", (double) own - lse);
    if (logprobs_top > 0) {
        static std::vector<int32_t> ord;
        ord.resize((size_t) n_vocab);
        for (int v = 0; v < n_vocab; ++v) ord[(size_t) v] = (int32_t) v;
        const int kk = std::min<int>(logprobs_top, n_vocab);
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(), [logits](int32_t a, int32_t b) {
            const float xa = std::isfinite(logits[a]) ? logits[a] : -INFINITY;
            const float xb = std::isfinite(logits[b]) ? logits[b] : -INFINITY;
            return xa > xb;
        });
        for (int j = 0; j < kk; ++j) {
            const int32_t id = ord[(size_t) j];
            if (!std::isfinite(logits[id])) continue;   // no probability mass: left off the line
            std::printf(" %d:%.6f", (int) id, (double) logits[id] - lse);
        }
    }
    std::printf("\n");
}

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
};

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    std::shared_ptr<const PackVocab> grammar_vocab;
    bool grammar_enabled = false, more_samplers = false;
    ReplyForm reply_form;
    ToolForm tool_form;
    const float* picked_from = nullptr;             // the logits of the last token picked
    bool reads_logits = false;                      // something reads picked_from (--top-probs)
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (strata/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    strata::spec::SuffixDrafter repeats;
    strata::spec::DraftPolicy policy;
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`
    std::string pinned;                   // --pinned-session: the file serve() pins before its first request
    std::vector<Engine::CoRead> co_read;  // BCO: prompts for generate()'s first read() to take along
    bool co_done = false;                 // and that read took them
    double trace_ring_s = 0.0, gap_warn_ms = 50.0;
    std::string trace_dir;
    double trace_gap_ms = 0.0;
    bool gap_warn_on = true;
    bool gap_warn_all = false;

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, int lookup)
        : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f)),
          most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), strata::spec::DraftPolicy::kMaxT) : 1),
          look(lookup > 0 && most > 1),
          repeats(std::max(lookup, 3), 64, (size_t) e.max_context() + 4096), policy(most) {}

    static CacheOptions with_floor(const CacheFlags& f) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, floor);
        };
        return o;
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between = nullptr,
                    int logprobs_top = -1,
                    const std::function<void(int, int, int, double)>* on_window = nullptr,
                    bool emit_reused = false, Guard* gguard = nullptr) {
        // logprobs=K: every token's LP line reads the logits its pick came from, so the card must not pick greedily
        // by itself (card_picks below would leave picked_from a token behind).  The flag goes back to what it was on
        // every way out, as --top-probs sets it for the whole run.
        struct LogitsGuard {
            bool& flag;
            const bool had;
            LogitsGuard(bool& f, const bool on) : flag(f), had(f) {
                if (on) flag = true;
            }
            ~LogitsGuard() { flag = had; }
        } logits_guard(reads_logits, logprobs_top >= 0 || (gguard && gguard->on()));
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        engine.images(pictures.at.data(), (int) pictures.at.size());
        r.resume = kept.resume(ids);
        if (const size_t freed = engine.trim_kv(n)) {
            const int had = engine.cached_experts();
            engine.mind_vram();
            std::fprintf(stderr, "strata-fourgbvram: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        kept.turn_at(turn_at);
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if (s.seed != 0) rng.seed(s.seed);

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A stretch of prompt without pictures goes in several calls' worth at once,
        // which the engine reads faster than the calls (read()), and the checkpoints due inside are the engine's
        // to write.  A stretch with a picture in it goes in eval() calls, a picture whole, up to the checkpoint;
        // the text before and after that picture is read like a prompt without pictures.
        const bool pictures_any = !pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            const int64_t most = between ? (int64_t) piece_calls * engine.max_rows() : INT64_MAX;
            // How far the text from i runs: to the next picture's first row, or to the last token, which goes in
            // alone.  read() takes no row of a picture, so only a run of text can go through it.  A run shorter
            // than a call keeps to eval(): its pieces are the calls it would take anyway.
            int64_t picture_at = n;
            bool in_picture = false;
            for (const auto& im : pictures.at) {
                if (i >= im.at && i < im.at + im.n) in_picture = true;
                else if (im.at > i && im.at < picture_at) picture_at = im.at;
            }
            const int64_t text_run = in_picture ? 0 : std::min<int64_t>(picture_at, n - 1) - i;
            const bool text = !pictures_any || text_run >= engine.max_rows();
            const int64_t room = std::min<int64_t>({text ? text_run : n - 1 - i,
                                                    text ? engine.max_read() : engine.max_rows(), most});
            const int64_t m = last ? 1 : text ? room : engine.whole(i, kept.until_checkpoint(i, room));
            kept.before(i, last);
            if (text && !last) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                // the prompts co_read holds go in the same pass as this request's first read (Strata's BCO)
                const bool with_co = !co_read.empty();
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn,
                                 with_co ? co_read.data() : nullptr, (int) co_read.size())) {
                    co_read.clear();
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
                co_done = with_co;
                co_read.clear();
            } else {
                // A request with nothing to read but its last token (the server's: one that wrote alone and goes on
                // in a slot, its prompt in the conversation) reads the BCO prompts on their own first.
                if (last && !co_read.empty()) {
                    co_done = engine.read(ids.data() + i, 0, nullptr, 0, nullptr, co_read.data(), (int) co_read.size());
                    co_read.clear();
                }
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last);
            }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
            if (between && i < n - 1 && !(*between)(i)) {
                r.gave_way = i;
                r.finish = "cancel";
                break;
            }
        }
        engine.end_read();
        kept.prompt_was(n);
        if (emit_reused) {
            std::printf("REUSED %lld\n", (long long) r.resume);
            std::fflush(stdout);
        }
        r.prompt_ms = ms_since(t0);
        if (std::strcmp(r.finish, "cancel") == 0) return r;

        t0 = Clock::now();
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        // The penalties count the reply's own tokens, as llama.cpp's do.  Counting the prompt's last tokens instead
        // makes a new task avoid the words of the old one: on a 4-message conversation the previous JSON came back in
        // 13 of 32 seeds with the prompt counted and 4 of 32 without (Strata #4590).  STRATA_PENALTY_PROMPT=1 brings
        // the old window back, to compare against.
        static const bool prompt_penalties = [] {
            const char* v = std::getenv("STRATA_PENALTY_PROMPT");
            return v && std::atoi(v) != 0;
        }();
        std::vector<int32_t> reply;
        if (look) {
            repeats.reset();
            repeats.append(history.data(), history.size());
        }
        const auto pick = [&](const float* logits) {
            picked_from = logits;
            if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
            return prompt_penalties
                       ? guarded_pick(sampler, logits, engine.n_vocab(), s, history.data(), history.size(), rng, gguard)
                       : guarded_pick(sampler, logits, engine.n_vocab(), s, reply.data(), reply.size(), rng, gguard);
        };
        // Shows a token.  False when the answer ends with it.
        const auto show = [&](int32_t t) {
            if (t < 0) {
                r.finish = "stop";
                return false;
            }
            on_token(t);
            ++r.produced;
            history.push_back(t);
            reply.push_back(t);
            if (look) repeats.append(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        // a greedy pick that nothing else reads the logits for: a token at a time the card picks it.  Not with a
        // draft block that guesses a token at a time: Qwen3.6 with its MTP block wrote 0.4% slower after a short
        // prompt (RTX 5090, UD-Q3_K_M).
        const bool card_picks =
            Sampler::greedy(s) && !follow && !reads_logits && (!engine.drafts() || engine.guesses_at_once());
        if (max_new > 0) {
            int32_t w[strata::spec::DraftPolicy::kMaxT], d[strata::spec::DraftPolicy::kMaxT];
            const int bw_cap = block_window_cap();
            const int cm_min = copy_match_min();
            const int block_window = engine.guesses_at_once() ? most : bw_cap;
            int32_t t = pick(engine.logits());   // picked, and not shown yet
            while (show(t)) {
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                const bool room = engine.pos() + most <= engine.max_context();
                const bool grammar_on = gguard && gguard->on();
                const int offered = look && room && !grammar_on ? repeats.propose(most - 1, w + 1) : 0;
                const int match = repeats.last_match();
                const int repeat_widest = match >= cm_min ? most : std::min(most, bw_cap);
                const int widest = match >= cm_min ? most : std::min(most, block_window);   // this round's window
                const int k = std::min(offered, repeat_widest - 1);
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                const bool blocks = engine.drafts() && room && !(k == widest - 1 && policy.lookup_rate(match) >= 0.9);
                const bool ask = guesses.begin(blocks, policy, engine.guesses_at_once());
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
                const auto count = [&](int in, int n) {
                    return guesses.end(in, n, ms_since(round), engine.took_record());
                };
                strata::spec::DraftPolicy::Pick use = policy.choose(1, k, match);
                if (ask) {
                    int n_d = 0;
                    for (int32_t from = t; n_d < std::min(most, block_window) - 1 && guesses.wants(n_d); from = d[n_d++]) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        d[n_d] = engine.draft(from, n_d, &p);
                        if (!guesses.takes(n_d, p, ms_since(asked_at))) break;
                    }
                    if (grammar_on) {
                        const int max_drafts = std::min(most, block_window) - 1;
                        n_d = gguard->refine_drafts(d, n_d, max_drafts).n;
                    }
                    use = policy.choose(1 + n_d, k, match);
                }
                if (grammar_on) use.lookup = false;
                if (use.t == 1) {
                    if (card_picks) engine.eval_picks();
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = card_picks ? engine.picked(0) : pick(engine.logits());
                    const double wms = ms_since(round);
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    if (on_window) (*on_window)(1, 0, 0, wms);
                    continue;
                }
                w[0] = t;
                if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                if (card_picks) engine.eval_picks();
                engine.window(w, use.t);
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                t = card_picks ? engine.picked(0) : pick(engine.logits_of(0));
                while (right < use.t - 1 && t == w[right + 1] && (more = show(t)))
                    t = card_picks ? engine.picked(++right) : pick(engine.logits_of(++right));
                engine.keep(right + 1);
                kept.read(w, right + 1);
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                policy.observe(use.lookup, use.t, right, match, count(use.t, right + 1));
                if (on_window) (*on_window)(right + 1, use.t - 1, right + (more ? 0 : 1), ms_since(round));
                if (!more) break;
            }
        }
        r.decode_ms = ms_since(t0);
        return r;
    }
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  turn_at is the place in the ids
// where the prompt's last turn begins (the server knows the template's turn tokens): a checkpoint goes there.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, int64_t& turn_at,
               std::string& pictures, std::vector<int32_t>& ids, int& logprobs_top,
               std::string& grammar_json, size_t& gprompt, bool more_samplers, bool grammar_enabled,
               std::string& error) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    if (max_new < 1) { error = "bad max_new"; return false; }
    pad = -1;
    turn_at = -1;
    grammar_json.clear();
    gprompt = 0;
    error.clear();
    logprobs_top = -1;   // the request's logprobs=K, clamped to -1..20: -1, the default, prints no LP line
    bool used_more_sampler = false;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "tfs") { s.tfs = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "typ") { s.typical = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "top_a") { s.top_a = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "xtc_p") { s.xtc_prob = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "xtc_t") { s.xtc_thresh = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "dyna_lo") { s.dyna_low = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "dyna_hi") { s.dyna_high = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "dyna_exp") { s.dyna_exp = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "sm_f") { s.smooth_factor = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "sm_c") { s.smooth_curve = std::strtof(v, nullptr); used_more_sampler = true; }
        else if (key == "grammar") grammar_json = v;
        else if (key == "gprompt") {
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || n < 0) { error = "ERR grammar: gprompt must be a non-negative token count"; return false; }
            gprompt = (size_t) n;
        }
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
        else if (key == "logprobs") logprobs_top = std::max(-1, std::min(20, std::atoi(v)));
        // other keys belong to the other engine and are skipped
    }
    if (used_more_sampler && !more_samplers) {
        error = "ERR sampling: advanced samplers require --more-samplers on";
        return false;
    }
    if (s.top_k < 1 || s.top_k > 64) {
        error = "ERR sampling: top_k must be in 1..64";
        return false;
    }
    const auto in01 = [](float x) { return std::isfinite(x) && x >= 0.f && x <= 1.f; };
    if (!in01(s.tfs) || !in01(s.typical) || !in01(s.top_a) || !in01(s.xtc_prob) || !in01(s.xtc_thresh) ||
        !std::isfinite(s.dyna_low) || !std::isfinite(s.dyna_high) || s.dyna_low < 0.f || s.dyna_high < 0.f ||
        s.dyna_low > 10.f || s.dyna_high > 10.f || s.dyna_low > s.dyna_high ||
        !std::isfinite(s.dyna_exp) || s.dyna_exp <= 0.f || s.dyna_exp > 10.f ||
        !in01(s.smooth_factor) || !std::isfinite(s.smooth_curve) || s.smooth_curve <= 0.f || s.smooth_curve > 10.f) {
        error = "ERR sampling: sampler values are outside their supported ranges";
        return false;
    }
    if (!grammar_json.empty() && grammar_json != "off" && grammar_json != "null" && !grammar_enabled) {
        error = "ERR grammar: grammar was not enabled at startup";
        return false;
    }
    if (!grammar_json.empty() && grammar_json != "off" && grammar_json != "null" && grammar_json.front() != '{') {
        error = "ERR grammar: grammar must be a JSON object, null, or off";
        return false;
    }
    pictures.clear();
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    if (!parse_ids(p, ids)) { error = "bad token ids"; return false; }
    if (gprompt > ids.size()) {
        error = "ERR grammar: gprompt exceeds the prompt token count";
        return false;
    }
    return true;
}

// A batch slot (--batch): a request that goes on in a sequence of its own, slot b in sequence b + 1, written with
// the others a token each at a time (Engine::step()).  Its prompt is read in sequence 0, which the conversation
// cache knows, and copied over.
struct Slot {
    bool active = false, stop = false;
    int32_t next = 0;               // picked and not fed yet
    long long produced = 0, max_new = 0;
    Sampling s;
    std::mt19937_64 rng{std::random_device{}()};
    std::unique_ptr<Guard> gguard;
    std::vector<int32_t> held;      // what its sequence has read: the prompt and the tokens fed since
    std::vector<float> first;       // a prompt read ahead (BCO), all of it: the logits its first token is picked from
    Clock::time_point t0;
};

// What a session file is bound to: this engine version, the model's files (each one's size, first and last MiB,
// read from where the engine has them mapped) and what decides the bytes of a row and of a state.  A change in
// the middle of a model file that keeps its size is not seen.
uint64_t session_binds(const Engine& engine) {
    strata::core::SessionIdentityBuilder b(0x504f4c5953455353ull);
    b.str("engine", STRATA_VERSION);
    for (const auto& [data, size] : engine.model_views()) {
        const size_t edge = std::min<size_t>(size, 1u << 20);
        b.u64("size", size);
        b.bytes("head", data, edge);
        b.bytes("tail", data + (size - edge), edge);
    }
    b.i64("kv", engine.kv_format());
    b.u64("row", engine.row_bytes());
    b.u64("state", engine.state_bytes());
    return b.digest();
}

// A session file's name as the server sends it and a command line gives it: UTF-8.
std::filesystem::path session_path(const std::string& name) {
    std::u8string utf8(name.size(), u8'\0');
    std::memcpy(utf8.data(), name.data(), name.size());
    return std::filesystem::path(utf8);
}

// Whether a file of `total` bytes starts as this engine's session files do: the magic and the binding, read with
// get().  Returns what is wrong with it, or nothing.
template<class Get>
std::string session_starts(uint64_t total, uint64_t binds, Get&& get) {
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    if (total < kSessionFrame || !get(magic, sizeof magic) || std::memcmp(magic, kSessionMagic, sizeof magic) != 0)
        return "not a strata-fourgbvram session file";
    if (!get(&bound, 8) || bound != binds) return "the file was saved with another model, engine version or --kv";
    return {};
}

// --pinned-session FILE before the first request, and PIN <path> between requests: the file's conversation becomes
// the pinned one (Conversations::pin()), a system prompt that was read once and saved, in place of one pinned
// before.  Returns what is wrong with the file, or nothing; then nothing is pinned.  `io`: it could not be read.
std::string pin_session(Session& ss, const std::string& name, bool& io) {
    namespace fs = std::filesystem;
    using Restored = Conversations<Engine>::Restored;
    const Clock::time_point t0 = Clock::now();
    io = false;
    const auto no = [&](const std::string& why) {
        ss.kept.unpin();
        return why;
    };
    std::error_code ec;
    const fs::path path = session_path(name);
    const uint64_t total = fs::file_size(path, ec);
    io = true;
    if (ec) return no("the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return no("the file cannot be opened");
    io = false;
    strata::core::SessionHasher hash;
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        return true;
    };
    if (const std::string why = session_starts(total, session_binds(ss.engine), get); !why.empty()) return no(why);
    const Restored r = ss.kept.pin(total - kSessionFrame, ss.engine.max_context(), kSessionPiece, get);
    if (r == Restored::other) return no("the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return no("no memory for it");
    uint64_t want = 0;
    if (r == Restored::ok) in.read((char*) &want, 8);
    if (r != Restored::ok || in.gcount() != 8 || want != hash.digest()) return no("the file is damaged");
    std::fprintf(stderr, "strata-fourgbvram: pinned session: %lld tokens, %zu MiB of rows and states beside the conversation "
                         "cache, read in %.0f ms; a prompt that starts with them goes on from there\n",
                 (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes() >> 20, ms_since(t0));
    return {};
}

// SAVE <path> | RESTORE <path> between requests, answered as the Strata project's engine answers them
// (docs/DETAILS.md, Session files): SAVED / RESTORED <tokens> <bytes> <ms>, SESSION <done> <total> on the way, and
// SERR <invalid|storage|memory|io> 0 <reason> for a file that is refused or fails, after which the engine goes on.
// The file: kSessionMagic, what it is bound to (session_binds()), Conversations::save()'s bytes, and a hash of all
// that.  It is written beside its name and renamed.  It is not flushed to the disk: a file that a power loss cut
// short fails its hash and is refused.  False: the engine cannot go on, and FATAL was answered.
bool session_file(Session& ss, bool save, const std::string& name, bool batch) {
    namespace fs = std::filesystem;
    using strata::core::SessionError;
    using Restored = Conversations<Engine>::Restored;
    Engine& engine = ss.engine;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, std::string why) {
        for (char& c : why)
            if (c == '\n' || c == '\r') c = ' ';
        std::fprintf(stderr, "strata-fourgbvram: session %s %s: %s\n", save ? "save" : "restore", name.c_str(), why.c_str());
        std::printf("SERR %s 0 %s\n", strata::core::session_error_name(kind), why.c_str());
        std::fflush(stdout);
        return true;
    };
    if (name.empty()) return refuse(SessionError::invalid, "missing path");
    if (batch) return refuse(SessionError::invalid, "session files do not support --batch (parallel requests)");
    const uint64_t binds = session_binds(engine);
    const fs::path path = session_path(name);
    const uint64_t frame = kSessionFrame;
    std::error_code ec;
    strata::core::SessionHasher hash;
    uint64_t done = 0, said = 0, total = 0;
    const auto moved = [&] {
        std::printf("SESSION %llu %llu\n", (unsigned long long) (said = done), (unsigned long long) total);
        std::fflush(stdout);
    };

    if (save) {
        const uint64_t body = ss.kept.save_bytes();
        if (body == 0 || engine.pos() != (int64_t) ss.kept.seq().size())
            return refuse(SessionError::invalid, "no complete conversation to save");
        total = frame + body;
        const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
        const fs::space_info room = fs::space(dir, ec);
        if (ec) return refuse(SessionError::io, "the folder of the file: " + ec.message());
        if (room.available < total + (kSessionFreeMib << 20))
            return refuse(SessionError::storage,
                          "the file takes " + std::to_string(total >> 20) + " MiB and has to leave " +
                              std::to_string(kSessionFreeMib) + " MiB free; the disk has " +
                              std::to_string(room.available >> 20) + " MiB");
        fs::path part = path;
        part += ".part";
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        // a conversation is its owner's to read, as the other engine's session files are (mode 0600)
        fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, ec);
        const auto put = [&](const void* p, size_t n) {
            out.write((const char*) p, (std::streamsize) n);
            hash.update(p, n);
            done += n;
            if (done - said >= kSessionPiece) moved();
            return out.good();
        };
        std::string why;
        bool ok = out.is_open() && put(kSessionMagic, sizeof kSessionMagic) && put(&binds, 8), no_memory = false;
        try {
            if (ok && !ss.kept.save(kSessionPiece, put)) ok = false, no_memory = out.good();
        } catch (const std::exception& e) {
            ok = false;
            why = e.what();
        }
        const uint64_t h = hash.digest();
        if (ok) out.write((const char*) &h, 8);
        out.close();
        ok = ok && !out.fail();
        if (ok) {
            fs::rename(part, path, ec);
            if (ec) ok = false, why = ec.message();
        }
        if (!ok) {
            fs::remove(part, ec);
            if (no_memory) return refuse(SessionError::memory, "no memory to move the conversation's rows");
            const fs::space_info left = fs::space(dir, ec);
            return refuse(!ec && left.available < total ? SessionError::storage : SessionError::io,
                          why.empty() ? "the file cannot be written" : why);
        }
        done = total;
        moved();
        std::fprintf(stderr, "strata-fourgbvram: session saved: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                     (unsigned long long) (total >> 20), ms_since(t0));
        std::printf("SAVED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
        std::fflush(stdout);
        return true;
    }

    total = fs::file_size(path, ec);
    if (ec) return refuse(SessionError::io, "the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return refuse(SessionError::io, "the file cannot be opened");
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        done += n;
        if (done - said >= kSessionPiece) moved();
        return true;
    };
    uint64_t want = 0;
    if (const std::string why = session_starts(total, binds, get); !why.empty())
        return refuse(SessionError::invalid, why);
    Restored r = Restored::other;
    try {
        r = ss.kept.restore(total - frame, engine.max_context(), kSessionPiece, get);
        if (r == Restored::ok) {
            in.read((char*) &want, 8);
            if (in.gcount() != 8 || want != hash.digest()) {
                ss.kept.drop();
                engine.reset();
                r = Restored::cut;
            }
        }
    } catch (const std::exception& e) {
        // the engine's state is unknown now, as after a request that failed
        ss.kept.drop();
        try {
            engine.reset();
        } catch (const std::exception& again) {
            std::printf("FATAL %s\n", again.what());
            std::fflush(stdout);
            return false;
        }
        return refuse(SessionError::io, std::string(e.what()) + "; the engine holds no conversation now");
    }
    if (r == Restored::other)
        return refuse(SessionError::invalid, "the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return refuse(SessionError::memory, "no memory for the session's checkpoints");
    if (r == Restored::cut)
        return refuse(SessionError::invalid, "the file is damaged; the engine holds no conversation now");
    done = total;
    moved();
    std::fprintf(stderr, "strata-fourgbvram: session restored: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                 (unsigned long long) (total >> 20), ms_since(t0));
    std::printf("RESTORED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
    std::fflush(stdout);
    return true;
}

int serve(Session& ss) {
    Engine& engine = ss.engine;
    std::vector<Slot> slots((size_t) engine.sequences() - 1);
    if (!ss.pinned.empty()) {
        // A file that cannot be used is named and the engine starts without it: the first request that brings the
        // prompt reads it then.
        bool io = false;
        if (const std::string why = pin_session(ss, ss.pinned, io); !why.empty())
            std::fprintf(stderr, "strata-fourgbvram: --pinned-session %s: %s; the engine starts without it\n",
                         ss.pinned.c_str(), why.c_str());
    }
    const auto ram_exp_mib = [&]() -> long long {
        return engine.ram_experts_mib() >= 0
                   ? (long long) engine.ram_experts_mib()
                   : (long long) std::llround(engine.outside_gib() * 1024.0);
    };
    std::string last_cards_sent;
    const auto emit_cards_info = [&](bool force) {
        const auto facts = engine.card_facts();
        std::string cards;
        for (const auto& card : facts) {
            if (card.bus.empty()) continue;
            if (!cards.empty()) cards += ';';
            char gbps[32];
            if (card.h2d_gbps > 0.0)
                std::snprintf(gbps, sizeof(gbps), "%.1f", card.h2d_gbps);
            else
                std::snprintf(gbps, sizeof(gbps), "-");
            char entry[256];
            std::snprintf(entry, sizeof(entry), "%s/%d/%s/%lld/%lld", card.bus.c_str(), card.expert_slots, gbps,
                          (long long) (card.expert_bytes >> 20), (long long) (card.kv_bytes >> 20));
            cards += entry;
        }
        if (!cards.empty() && (force || cards != last_cards_sent)) {
            std::printf("INFO cards=%s\n", cards.c_str());
            last_cards_sent = cards;
        }
    };
    engine.trim();
    std::printf("INFO context=%d expert_slots=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld vram_free_mib=%lld vram_elastic=1 "
                "batch_slots=%d co_read=%d sessions=1 pinned_tokens=%lld experts=%d kv_mib=%lld ram_experts_mib=%lld "
                "grammar=%d more_samplers=%d engine=" STRATA_VERSION "\n",
                engine.max_context(), engine.cached_experts(), (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                (long long) engine.vram_free_mib(), (int) slots.size(), !slots.empty() && engine.co_reads() ? 1 : 0,
                (long long) ss.kept.pinned_tokens(), engine.total_experts(),
                 (long long) (engine.kv_placement().vram_bytes >> 20), ram_exp_mib(),
                 ss.grammar_enabled ? 1 : 0, ss.more_samplers ? 1 : 0);
    emit_cards_info(true);
    std::printf("READY %d stop stats\n", engine.max_context());
    std::fflush(stdout);
    // READY goes to the server alone: without this line the log of an engine that waits for its first request ends
    // where the log of one that hangs before READY does (#195)
    std::fprintf(stderr, "strata-fourgbvram: ready for requests (context %d); an engine that waits for one uses no CPU\n",
                 engine.max_context());

    static Lines lines;   // its thread may still be in a read when this function returns
    strata::program::ConsoleStats console_stats;
    strata::program::GapWarnings gap_warn(ss.gap_warn_ms, true);
    gap_warn.configure(ss.gap_warn_on, ss.gap_warn_ms, ss.gap_warn_all);
    const strata::program::GapClock::time_point engine_start_tp = strata::program::GapClock::now();
    double xgap_decode_busy_s = 0.0;
    int64_t xgap_decode_tokens = 0;
    strata::program::FlightRecorder flight_rec;
    flight_rec.configure(ss.trace_ring_s);
    flight_rec.set_dir(ss.trace_dir);
    flight_rec.set_gap_ms(ss.trace_gap_ms);
    auto emit_xmap = [&]() {
        int64_t total = 0;
        std::vector<uint8_t> homes;
        std::vector<uint32_t> routed;
        if (!engine.expert_map(total, homes, routed)) return;
        const std::string ml = strata::program::ConsoleStats::map_line(total, homes, routed);
        std::fwrite(ml.data(), 1, ml.size(), stdout);
    };
    auto poll_async_cmds = [&]() {
        if (const int sr = lines.stats_req.exchange(0); sr != 0) {
            if (sr > 0) {
                console_stats.set_on(true);
                emit_xmap();
                const std::string gl = gap_warn.xgap_line(strata::program::GapClock::now(), engine_start_tp,
                                                           xgap_decode_busy_s, xgap_decode_tokens);
                std::fwrite(gl.data(), 1, gl.size(), stdout);
                std::fflush(stdout);
            } else {
                console_stats.set_on(false);
            }
        }
        if (lines.trace_req.exchange(false)) {
            const std::string rep = flight_rec.handle_trace_command();
            std::fwrite(rep.data(), 1, rep.size(), stdout);
            std::fflush(stdout);
        }
    };
    auto tick_telemetry = [&](bool force) {
        poll_async_cmds();
        emit_cards_info(false);
        const auto now = strata::program::GapClock::now();
        if (console_stats.due(now, force)) {
            const std::string sls = console_stats.slot_lines();
            if (!sls.empty()) std::fwrite(sls.data(), 1, sls.size(), stdout);
            emit_xmap();
            if (force || gap_warn.xgap_due(now)) {
                const std::string gl = gap_warn.xgap_line(now, engine_start_tp, xgap_decode_busy_s, xgap_decode_tokens);
                std::fwrite(gl.data(), 1, gl.size(), stdout);
            }
            for (const std::string& wl : gap_warn.take_lines())
                std::fprintf(stderr, "%s\n", wl.c_str());
            std::fflush(stdout);
        }
    };
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    // the experts' use (--expert-profile): as if it was last saved long ago, so that the first answer saves it
    Clock::time_point saved = Clock::now() - std::chrono::milliseconds((long long) kProfileSaveMs);
    const auto writing = [&] {
        return std::any_of(slots.begin(), slots.end(), [](const Slot& sl) { return sl.active; });
    };
    // A token for every slot that writes: BT <slot> <token> each, and BDONE <slot> <produced> <finish> <ms> for a
    // slot that ends with it.  False when the engine failed, which leaves it in no known state.
    std::vector<Sampler> samplers(slots.size());
    std::vector<int> seqs, kept, row_of;
    std::vector<int32_t> feed, guess, picked;
    std::vector<size_t> which;
    bool first_batch_win = true;
    auto prev_batch_end = strata::program::GapClock::now();
    double prev_batch_cpu_ms = engine.stats().cpu_ms;
    const auto step = [&] {
        const auto step_t0 = strata::program::GapClock::now();
        const strata::fourgbvram::Stats before_step = engine.stats();
        prev_batch_cpu_ms = before_step.cpu_ms;
        seqs.clear();
        feed.clear();
        which.clear();
        guess.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        // --batch-mtp: each slot's draft block guesses the token after its next one, and the step checks it
        const bool guessing = engine.steps_guesses();
        // every slot greedy with no penalty: the card picks, Sampler::pick()'s most_likely() to the token
        const bool on_card = std::all_of(which.begin(), which.end(), [&](size_t b) {
            const Sampling& s = slots[b].s;
            return (!slots[b].gguard || !slots[b].gguard->on()) && s.temperature <= 0.f &&
                   s.xtc_prob <= 0.f &&
                   (s.penalty_last_n == 0 ||
                    (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
        });
        try {
            if (guessing) {
                guess.resize(seqs.size());
                engine.draft_many(seqs.data(), feed.data(), (int) seqs.size(), guess.data());
                // a step of more rows reads them as a prompt batch, whose kernels round otherwise: the slots past
                // that many check no guess this step
                for (size_t i = 0, rows = seqs.size(); i < guess.size(); ++i)
                    if (guess[i] >= 0 && (int) ++rows > engine.step_rows_alone()) guess[i] = -1;
                for (size_t i = 0; i < guess.size(); ++i) {
                    Slot& sl = slots[which[i]];
                    if (!sl.gguard || !sl.gguard->on()) continue;
                    int32_t draft = guess[i];
                    const int n_in = draft >= 0 ? 1 : 0;
                    const int n = sl.gguard->refine_drafts(&draft, n_in, 1).n;
                    guess[i] = n > 0 ? draft : -1;
                }
                if (on_card) engine.step_picks();
                engine.step(seqs.data(), feed.data(), (int) seqs.size(), guess.data());
            } else {
                if (on_card) engine.step_picks();
                engine.step(seqs.data(), feed.data(), (int) seqs.size());
            }
        } catch (const strata::fourgbvram::KvFull& e) {
            // The attention caches could not grow for the step, and what they hold is as it was: the step's answers
            // end here, as at the end of the context, and the engine takes the next requests.
            std::fprintf(stderr, "strata-fourgbvram: batch: %s; the step's %zu answers end here\n", e.what(), which.size());
            for (size_t b : which) {
                Slot& sl = slots[b];
                std::printf("BDONE %zu %lld length %.1f\n", b, sl.produced, ms_since(sl.t0));
                sl.active = false;
            }
            std::fflush(stdout);
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-fourgbvram: batch: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return false;
        }
        kept.assign(which.size(), 1);
        row_of.resize(which.size());
        picked.resize(2 * which.size());
        for (size_t i = 0, row = 0; i < which.size(); ++i) {
            slots[which[i]].held.push_back(feed[i]);
            row_of[i] = (int) row;
            row += guessing && guess[i] >= 0 ? 2 : 1;
        }
        // whether a slot's answer ends with t, its next token
        const auto ends = [&](const Slot& sl, int32_t t) {
            return ss.is_eos(t) || sl.stop || sl.produced + 1 >= sl.max_new ||
                   (long long) sl.held.size() + 2 > engine.max_context();
        };
        // A slot's picks are its own (its sampler, history and generator), and a pick reads the whole vocabulary:
        // the CPU's threads take a slot each, where one thread took 1.1 ms of a 16-slot step.  A guess that is what
        // was picked has been through the model already, so the token after it is picked too, unless the answer ends
        // with the first; the token an answer ends with is shown and never fed, as without guesses.
        engine.on_threads((int) which.size(), [&](int i) {
            Slot& sl = slots[which[(size_t) i]];
            Sampler& sp = samplers[which[(size_t) i]];
            const auto pick = [&](int row) {
                return on_card ? engine.picked(row)
                               : guarded_pick(sp, engine.logits_of(row), engine.n_vocab(), sl.s, sl.held.data(),
                                              sl.held.size(), sl.rng, sl.gguard.get());
            };
            const int32_t t = pick(row_of[(size_t) i]);
            picked[2 * (size_t) i] = t;
            picked[2 * (size_t) i + 1] = -1;
            if (t < 0 || !guessing || guess[(size_t) i] != t || ends(sl, t)) return;
            sl.held.push_back(t);
            picked[2 * (size_t) i + 1] = pick(row_of[(size_t) i] + 1);
            sl.held.pop_back();
        });
        bool any_ended = false;
        std::vector<int> emitted_i(which.size(), 1);
        std::vector<int> offered_i(which.size());
        std::vector<int> accepted_i(which.size());
        for (size_t j = 0; j < which.size(); ++j) {
            offered_i[j] = guessing && guess[j] >= 0 ? 1 : 0;
            accepted_i[j] = picked[2 * j + 1] >= 0 ? 1 : 0;
        }
        const auto emit_t0 = strata::program::GapClock::now();
        for (size_t i = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            // a token for the slot: false when its answer ends with it
            const auto emit = [&](int32_t t) {
                if (t < 0) {
                    std::printf("BDONE %zu %lld stop %.1f\n", which[i], sl.produced, ms_since(sl.t0));
                    sl.active = false;
                    any_ended = true;
                    return false;
                }
                ++sl.produced;
                std::printf("BT %zu %d\n", which[i], (int) t);
                const char* fin = ss.is_eos(t) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %zu %lld %s %.1f\n", which[i], sl.produced, fin, ms_since(sl.t0));
                    sl.active = false;
                    any_ended = true;
                }
                return fin == nullptr;
            };
            int32_t t = picked[2 * i];
            if (emit(t) && picked[2 * i + 1] >= 0) {
                sl.held.push_back(t);
                kept[i] = 2;
                t = picked[2 * i + 1];
                emitted_i[i] = 2;
                emit(t);
            }
            sl.next = t;
        }
        if (guessing) {
            try {
                engine.keep_step(kept.data());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-fourgbvram: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return false;
            }
        }
        std::fflush(stdout);
        const double emit_ms = std::chrono::duration<double, std::milli>(
                                   strata::program::GapClock::now() - emit_t0).count();
        const strata::fourgbvram::Stats after_step = engine.stats();
        const double step_ms = std::chrono::duration<double, std::milli>(strata::program::GapClock::now() - step_t0).count();
        const auto now = strata::program::GapClock::now();
        const double gap_ms = first_batch_win ? -1.0
            : std::chrono::duration<double, std::milli>(now - prev_batch_end).count();
        first_batch_win = false;
        prev_batch_end = now;
        const double cpu_delta_ms = std::max(0.0, after_step.cpu_ms - prev_batch_cpu_ms);
        prev_batch_cpu_ms = after_step.cpu_ms;
        console_stats.lookups_begin({before_step.gpu_experts, before_step.gpu_experts + before_step.cpu_experts, 0, 0});
        for (size_t i = 0; i < which.size(); ++i)
            console_stats.window((int) which[i], offered_i[i], accepted_i[i], emitted_i[i]);
        console_stats.lookups_end({after_step.gpu_experts, after_step.gpu_experts + after_step.cpu_experts, 0, 0});
        int total_emitted = 0;
        for (int n : emitted_i) total_emitted += n;
        xgap_decode_busy_s += step_ms / 1000.0;
        xgap_decode_tokens += total_emitted;
        strata::program::WindowRecord wr;
        wr.slot = which.size() == 1 ? (int) which[0] : 0;
        wr.site = "batch_step";
        wr.emitted = now;
        wr.gap_ms = gap_ms;
        wr.window_ms = step_ms;
        wr.have_parts = true;
        wr.parts.cpu_offload_ms = cpu_delta_ms;
        wr.emit_ms = emit_ms;
        const bool warned = gap_ms >= 0.0 && gap_warn.judge(wr);
        char args[128];
        std::snprintf(args, sizeof(args), "{\"window_ms\":%.3f,\"cpu_ms\":%.3f,\"tokens\":%d}",
                      step_ms, cpu_delta_ms, total_emitted);
        flight_rec.record(-1, "decode", "batch_step", (int64_t) (step_ms * 1000.0), args);
        if (gap_ms >= 0.0 && (warned || (ss.trace_gap_ms > 0.0 && gap_ms >= ss.trace_gap_ms))) {
            const std::string path = flight_rec.maybe_dump_on_gap(gap_ms);
            if (!path.empty()) std::fprintf(stderr, "strata trace: dump %s\n", path.c_str());
        }
        if (any_ended) {
            for (size_t b : which) {
                if (slots[b].active) continue;
                const std::string summary = gap_warn.summary((int) b);
                if (!summary.empty()) std::fprintf(stderr, "%s\n", summary.c_str());
            }
        }
        tick_telemetry(any_ended);
        return true;
    };
    // A prompt that goes on from what a slot's sequence holds, further than from what sequence 0 holds, starts
    // from a copy of that: a request that left its slot to write alone again (with guesses), or the next turn of
    // a conversation a slot answered.
    const auto from_slot = [&](const std::vector<int32_t>& ids) {
        const auto common = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < ids.size() && a[n] == ids[n]) ++n;
            return n;
        };
        size_t best = slots.size(), most = common(ss.kept.seq());
        for (size_t b = 0; b < slots.size(); ++b) {
            const std::vector<int32_t>& h = slots[b].held;
            if (!h.empty() && h.size() < ids.size() && common(h) == h.size() && h.size() > most) best = b, most = h.size();
        }
        if (best == slots.size()) return;
        engine.bind(0);
        ss.kept.leave();
        engine.copy_seq((int) best + 1, 0);
        ss.kept.adopt(slots[best].held);
    };
    // Between two pieces of a prompt read (Session::generate()): BSTOPs that came meanwhile, a BYIELD <slot> that
    // stops the read there to wait in that slot (YIELDED <slot> <tokens read>), and the slots' tokens for half the
    // time the piece took.  A read gives way only to a slot that does not write, with text alone, and with more than
    // a piece left: the rest is read the same way after it.
    int admit = -1, gives_to = -1;
    // BCO <slot> <id,id,...> (Strata's protocol; STRATA_COALESCE_PREFILL on the server): a waiting request's prompt,
    // read into that idle slot's sequence in the same pass as the next BGEN's.  All but its last token: its own BGEN
    // finds the rest in the slot (from_slot()) and reads that one.  BCOK <slot> <tokens> says the slot holds them.
    struct CoReq {
        int slot;
        std::vector<int32_t> ids;
    };
    std::vector<CoReq> co_pending;
    size_t co_due = 0;   // the BGENs still to come of the slots the last BCOK named (kCoWaitMs)
    long long ids_n = 0;
    bool text = true, failed = false;
    Clock::time_point piece_t0;
    const std::function<bool(int64_t)> between = [&](int64_t at) {
        for (const std::string& l : lines.take("BSTOP ")) {
            const int b = std::atoi(l.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
        }
        int to = -1;
        for (const std::string& l : lines.take("BYIELD")) to = l.size() > 7 ? std::atoi(l.c_str() + 7) : -1;
        if (to >= 0 && to < (int) slots.size() && !slots[(size_t) to].active && (admit < 0 || to == admit) && text &&
            ids_n - at > (long long) engine.max_rows()) {
            gives_to = to;
            return false;
        }
        const double piece_ms = ms_since(piece_t0);
        const Clock::time_point t0 = Clock::now();
        while (writing() && ms_since(t0) < 0.5 * piece_ms)
            if (!step()) {
                failed = true;
                throw std::runtime_error("a batch step failed");
            }
        ss.piece_calls = writing() ? 1 : kPiece;
        piece_t0 = Clock::now();
        return true;
    };
    for (;;) {
        std::string line;
        if (!writing()) {
            line = lines.pop();
        } else if (!lines.try_pop(line) && !(co_due > 0 && lines.pop_for(line, kCoWaitMs))) {
            co_due = 0;   // (they stopped coming: the slots go on)
            if (!step()) return 1;
            continue;
        }
        if (line == "QUIT") break;
        if (line.empty()) continue;
        if (line == "STATS" || line == "STATS 1" || line == "STATS 0" || line == "NOSTATS" || line == "TRACE") {
            poll_async_cmds();
            continue;
        }
        // BSTOP <slot>: the slot ends with its next token.  BYIELD: a long read gives way to a shorter one in the
        // other engine only; this one reads it to its end.
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;
        if (line.rfind("BCO ", 0) == 0) {   // kept for the next BGEN; one it cannot take says nothing
            CoReq cr;
            char* e1 = nullptr;
            cr.slot = (int) std::strtol(line.c_str() + 4, &e1, 10);
            for (const char* q = e1; q != nullptr && *q != '\0';) {
                while (*q == ' ' || *q == ',') ++q;
                if (*q == '\0') break;
                char* e2 = nullptr;
                const long long t = std::strtoll(q, &e2, 10);
                if (e2 == q || t < 0 || t >= engine.n_vocab()) {
                    cr.ids.clear();
                    break;
                }
                cr.ids.push_back((int32_t) t);
                q = e2;
            }
            if (cr.slot >= 0 && cr.slot < (int) slots.size() && cr.ids.size() >= 3) co_pending.push_back(std::move(cr));
            continue;
        }
        lines.stop.store(false);   // a STOP that came between requests is stale
        // BGEN <slot> <max_new> ... reads the prompt and picks its first token as GEN 1 does, then the request goes
        // on in that slot (BADM <slot> 1), or ends there (BADM <slot> 0)
        admit = -1;
        gives_to = -1;
        long long admit_max = 0;
        std::vector<CoReq> co_set = std::move(co_pending);   // the BCOs before this line are this line's alone
        co_pending.clear();
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            co_due -= co_due > 0;
            const bool img = line[4] == 'I';
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", (int) slots.size());
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(img ? "GENI 1" : "GEN 1") + e2;
        }
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        int64_t turn_at = -1;
        int logprobs_top = -1;   // the request's logprobs=K: an LP line after every T it emits
        std::string file;
        static long long last_vram_reserve = -1;
        const auto emit_vram_line = [&] {
            std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld "
                        "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d kv_mib=%lld "
                        "ram_experts_mib=%lld\n",
                        engine.reserve_mib(), engine.cached_experts(), engine.full_experts(),
                        (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                        (long long) engine.vram_free_mib(), engine.max_rows(),
                        (long long) (engine.kv_placement().vram_bytes >> 20), ram_exp_mib());
        };
        if (line == "SLEEP") {
            if (writing()) {
                std::printf("ERR SLEEP: not while batch slots are writing\n");
            } else {
                engine.unfreeze_experts();
                engine.resize_cache(1 << 20);
                engine.refreeze_experts();
                engine.trim();
                emit_vram_line();
                emit_cards_info(true);
            }
            std::fflush(stdout);
            continue;
        }
        if (line == "WAKE") {
            if (writing()) {
                std::printf("ERR WAKE: not while batch slots are writing\n");
            } else {
                engine.unfreeze_experts();
                engine.resize_cache((int) last_vram_reserve);
                engine.refreeze_experts();
                emit_vram_line();
                emit_cards_info(true);
            }
            std::fflush(stdout);
            continue;
        }
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            if (writing()) {
                std::printf("ERR VRAM: not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            last_vram_reserve = reserve;
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (STRATA_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                std::fprintf(stderr, "strata-fourgbvram: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                              engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                              engine.cached_gib(), engine.full_gib(), (long long) engine.vram_free_mib(), ms_since(t0));
                emit_vram_line();
                emit_cards_info(true);
            } catch (const std::exception& e) {
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        // A refusal is in the session protocol's own words: a bare ERR is a reply out of step there, and the server
        // ended this engine for it (issue 114).
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            if (!session_file(ss, save, line.substr(save ? 5 : 8), !slots.empty())) return 1;
            continue;
        }
        // PIN <path>: the start's --pinned-session, between requests (a server that has just saved the prompt).
        // PINNED <tokens> <bytes> <ms>, or SERR as a session file's
        if (line.rfind("PIN ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            bool io = false;
            const std::string why = slots.empty() ? pin_session(ss, line.substr(4), io)
                                                  : "session files do not support --batch (parallel requests)";
            if (why.empty()) {
                std::printf("PINNED %lld %zu %.1f\n", (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes(),
                            ms_since(t0));
            } else {
                std::fprintf(stderr, "strata-fourgbvram: session pin %s: %s\n", line.c_str() + 4, why.c_str());
                std::printf("SERR %s 0 %s\n", io ? "io" : "invalid", why.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        std::string grammar_json, parse_error;
        size_t gprompt = 0;
        if (!parse_gen(line, max_new, s, pad, turn_at, file, ids, logprobs_top, grammar_json, gprompt,
                       ss.more_samplers, ss.grammar_enabled, parse_error)) {
            std::printf("ERR %s\n", parse_error.empty() ? "bad request" : parse_error.c_str());
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, pictures);
        if (!wrong.empty()) {
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

        const strata::fourgbvram::Stats before = engine.stats();
        int64_t resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
        std::vector<const CoReq*> co_used;
        bool co_ok = false;   // and the BCO prompts went with it: their last tokens go in a step after its BADM
        // A BGEN whose slot holds its whole prompt, read with another's and its last token in the step after that
        // (Slot::first), reads nothing: its first token is picked from what that step left
        std::unique_ptr<Guard> gguard;
        if (!grammar_json.empty() && grammar_json != "off" && grammar_json != "null") {
            gguard = std::make_unique<Guard>(*ss.grammar_vocab);
            std::string gerr;
            std::vector<int64_t> prompt_suffix;
            if (gprompt > 0) {
                prompt_suffix.reserve(gprompt);
                for (size_t i = ids.size() - gprompt; i < ids.size(); ++i) prompt_suffix.push_back(ids[i]);
            }
            if (!gguard->begin(grammar_json, prompt_suffix.data(), prompt_suffix.size(), gerr)) {
                std::printf("ERR grammar: %s\n", gerr.c_str());
                std::fflush(stdout);
                continue;
            }
        }
        const bool ahead = admit >= 0 && !slots[(size_t) admit].first.empty() && slots[(size_t) admit].held == ids &&
                           pictures.at.empty();
        try {
            if (ahead) {
                r.resume = n;
                std::printf("RESUME %lld\n", n);
                if (s.seed != 0) ss.rng.seed(s.seed);
                first = guarded_pick(ss.sampler, slots[(size_t) admit].first.data(), engine.n_vocab(), s, ids.data(),
                                     ids.size(), ss.rng, gguard.get());
                std::printf("T %d\n", (int) first);
                emit_lp_line_raw((int) first, slots[(size_t) admit].first.data(),
                                 (int) std::min<size_t>(slots[(size_t) admit].first.size(), (size_t) engine.n_vocab()),
                                 logprobs_top);
                std::fflush(stdout);
                r.produced = 1;
                r.finish = ss.is_eos(first) ? "stop" : lines.stop.load() ? "cancel" : "length";
            } else {
                engine.bind(0);
                from_slot(ids);
                // The BCO prompts of idle slots go with this read when it is text and they all fit in the read with
                // it.  A slot's sequence starts again for its prompt: what it held is gone (the server gave the slot
                // to them).
                ss.co_read.clear();
                ss.co_done = false;
                int64_t co_rows = n;
                for (const CoReq& c : co_set) {
                    if (admit < 0 || !pictures.at.empty() || !engine.co_reads() || c.slot == admit ||
                        slots[(size_t) c.slot].active || co_rows + (int64_t) c.ids.size() - 1 > engine.max_read() ||
                        (int64_t) c.ids.size() + 1 > engine.max_context() ||
                        std::any_of(co_used.begin(), co_used.end(), [&](const CoReq* u) { return u->slot == c.slot; }))
                        continue;
                    engine.bind(c.slot + 1);
                    engine.images(nullptr, 0);
                    engine.reset();
                    slots[(size_t) c.slot] = Slot{};
                    co_used.push_back(&c);
                    co_rows += (int64_t) c.ids.size() - 1;
                    ss.co_read.push_back({c.slot + 1, c.ids.data(), (int) c.ids.size() - 1});
                }
                engine.bind(0);
                ids_n = n;
                text = pictures.at.empty();
                ss.piece_calls = writing() ? 1 : kPiece;
                piece_t0 = Clock::now();
                const int had = engine.cached_experts();
                if (engine.mind_vram())
                    std::fprintf(stderr, "strata-fourgbvram: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                         "now, %lld MiB left\n",
                                 had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
                const int stat_slot = admit >= 0 ? admit : 0;
                console_stats.start(stat_slot);
                gap_warn.reset_request(stat_slot);
                strata::fourgbvram::Stats prev_st = engine.stats();
                double prev_cpu_ms = prev_st.cpu_ms;
                auto prev_win_end = strata::program::GapClock::now();
                bool first_win = true;
                const std::function<void(int, int, int, double)> on_window = [&](int produced_w, int offered, int accepted, double win_ms) {
                    const strata::fourgbvram::Stats cur_st = engine.stats();
                    const auto now = strata::program::GapClock::now();
                    const double gap_ms = first_win ? -1.0 : std::chrono::duration<double, std::milli>(now - prev_win_end).count();
                    const double cpu_delta_ms = cur_st.cpu_ms - prev_cpu_ms;
                    prev_cpu_ms = cur_st.cpu_ms;
                    first_win = false;
                    prev_win_end = now;
                    const int64_t prev_pcie = prev_st.ahead_pred_used + prev_st.pcie_own_used;
                    const int64_t prev_cache = std::max<int64_t>(0, prev_st.gpu_experts - prev_pcie);
                    const int64_t cur_pcie = cur_st.ahead_pred_used + cur_st.pcie_own_used;
                    const int64_t cur_cache = std::max<int64_t>(0, cur_st.gpu_experts - cur_pcie);
                    console_stats.lookups_begin({prev_cache, prev_cache + prev_st.cpu_experts, prev_pcie, 0});
                    console_stats.window(stat_slot, offered, accepted, produced_w);
                    console_stats.lookups_end({cur_cache, cur_cache + cur_st.cpu_experts, cur_pcie, 0});
                    prev_st = cur_st;
                    strata::program::WindowRecord wr;
                    wr.slot = stat_slot;
                    wr.site = "decode_window";
                    wr.emitted = now;
                    wr.gap_ms = gap_ms;
                    wr.window_ms = win_ms;
                    wr.have_parts = true;
                    wr.parts.cpu_offload_ms = cpu_delta_ms;
                    bool warned = false;
                    if (gap_ms >= 0.0) {
                        xgap_decode_busy_s += win_ms / 1000.0;
                        xgap_decode_tokens += produced_w;
                        warned = gap_warn.judge(wr);
                    }
                    char args[128];
                    std::snprintf(args, sizeof(args), "{\"window_ms\":%.3f,\"cpu_ms\":%.3f,\"tokens\":%d}",
                                  win_ms, cpu_delta_ms, produced_w);
                    flight_rec.record(stat_slot, "decode", "window", (int64_t) (win_ms * 1000.0), args);
                    if (gap_ms >= 0.0 && (warned || (ss.trace_gap_ms > 0.0 && gap_ms >= ss.trace_gap_ms))) {
                        const std::string path = flight_rec.maybe_dump_on_gap(gap_ms);
                        if (!path.empty()) std::fprintf(stderr, "strata trace: dump %s\n", path.c_str());
                    }
                    tick_telemetry(false);
                };
                r = ss.generate(
                    ids, pictures, pad, turn_at, max_new, s, lines.stop,
                    [&](int32_t t) {
                        first = t;
                        std::printf("T %d\n", (int) t);
                        emit_lp_line_raw((int) t, ss.picked_from, engine.n_vocab(), logprobs_top);
                        std::fflush(stdout);
                    },
                    [&](int64_t at, int64_t total, double ms, bool first) {
                        if (first) {
                            resume = at;
                            std::printf("RESUME %lld\n", (long long) at);
                        } else {
                            std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                                        ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0);
                        }
                        std::fflush(stdout);
                    },
                     slots.empty() ? nullptr : &between, logprobs_top, &on_window, true, gguard.get());
                co_ok = ss.co_done;
                ss.co_read.clear();
            }
            if (r.gave_way >= 0) {
                engine.copy_seq(0, gives_to + 1);
                slots[(size_t) gives_to] = Slot{};
                slots[(size_t) gives_to].held = ss.kept.seq();
                std::printf("YIELDED %d %lld\n", gives_to, (long long) r.gave_way);
            }
        } catch (const std::exception& e) {
            if (failed) return 1;   // step() said ERR: the slots' sequences are in no known state
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.end_read(); } catch (const std::exception&) {}
            try { engine.reset(); } catch (const std::exception&) {}
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        const strata::fourgbvram::Stats& now = engine.stats();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        const long long hits = now.gpu_experts - before.gpu_experts;
        const long long misses = now.cpu_experts - before.cpu_experts;
        const long long swapped = now.swapped_experts - before.swapped_experts;
        const long long pcie_used = (now.ahead_pred_used - before.ahead_pred_used) +
                                    (now.pcie_own_used - before.pcie_own_used);
        const long long cache_hits = std::max<long long>(0, hits - pcie_used);
        const long long ahead_sent = now.ahead_pred_sent - before.ahead_pred_sent;
        const long long ahead_used = now.ahead_pred_used - before.ahead_pred_used;
        const double ahead_mb = double(now.ahead_pred_bytes - before.ahead_pred_bytes) / 1e6;
        const long long own_sent = now.pcie_own_sent - before.pcie_own_sent;
        const long long own_used = now.pcie_own_used - before.pcie_own_used;
        const long long own_stalls = now.pcie_own_stalls - before.pcie_own_stalls;
        const long long own_checks = now.pcie_own_checks - before.pcie_own_checks;
        const double cpu_ms = r.produced > 0 ? (now.cpu_ms - before.cpu_ms) / (double) r.produced : 0.0;
        const double wait_ms = r.produced > 0 ? (now.route_wait_ms - before.route_wait_ms) / (double) r.produced : 0.0;
        // STRATA_REQUEST_LINES=1: one stdout line per finished request, like Strata's own engine (the same summary, to
        // the log on stderr so echo_requests picks it up): prompts, cached, fresh tokens read, and both rates.  Any
        // drafts go in the tail (the server reads them from that; DONE below is what it uses for its figures).
        const double pp = r.prompt_ms > 0 ? 1000.0 * r.read / r.prompt_ms : 0.0;
        const double tg = r.decode_ms > 0 ? 1000.0 * r.produced / r.decode_ms : 0.0;
        std::fprintf(stderr, "strata serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s)",
                     n, (long long) r.resume, (long long) r.read, r.prompt_ms, pp, (long long) r.produced, r.decode_ms, tg);
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld", (long long) r.guessed_right, (long long) r.guessed);
        if (hits + misses > 0)
            std::fprintf(stderr, "; experts from VRAM %.1f%% (%lld/%lld), CPU experts %.1f ms/tok, router wait %.1f ms/tok, %lld swapped",
                         100.0 * (double) hits / (double) (hits + misses), hits, hits + misses, cpu_ms, wait_ms, swapped);
        const auto kvp = engine.kv_placement();
        if (kvp.vram_bytes + kvp.host_bytes > 0)
            std::fprintf(stderr, "; KV %.0f MiB VRAM / %.0f MiB RAM",
                         double(kvp.vram_bytes) / double(1ull << 20),
                         double(kvp.host_bytes) / double(1ull << 20));
        if (hits + misses > 0)
            std::fprintf(stderr, "; pcie %.1f%% (cache %lld, ahead %lld/%lld %.1f MB, own %lld/%lld, stalls %lld/%lld)",
                         100.0 * (double) pcie_used / (double) (hits + misses), cache_hits, ahead_used, ahead_sent,
                         ahead_mb, own_used, own_sent, own_stalls, own_checks);
        std::fprintf(stderr, "\n");
        const std::string gap_summary = gap_warn.summary(admit >= 0 ? admit : 0);
        if (!gap_summary.empty()) std::fprintf(stderr, "%s\n", gap_summary.c_str());
        if (console_stats.on()) tick_telemetry(true);
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld %lld\n", (long long) r.produced, n,
                    r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right, (long long) r.guessed,
                    (long long) r.resume, cache_hits, cache_hits + misses, (long long) r.read, pcie_used);
        std::fflush(stdout);
        engine.trim();
        ss.kept.release();
        if (admit >= 0) {
            Slot& sl = slots[(size_t) admit];
            const bool goes_on = std::strcmp(r.finish, "length") == 0 && first >= 0 && admit_max > 1 &&
                                 n + 2 <= engine.max_context();
            sl = Slot{};
            try {
                if (!ahead) engine.copy_seq(0, admit + 1);   // (one read ahead is in its slot's sequence already)
                sl.held = ahead ? ids : ss.kept.seq();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-fourgbvram: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            if (goes_on) {
                sl.active = true;
                sl.next = first;
                sl.produced = 1;
                sl.max_new = admit_max;
                sl.s = s;
                if (gguard) sl.gguard = std::make_unique<Guard>(*gguard);
                if (s.seed != 0) sl.rng.seed(s.seed + 1);
                sl.t0 = Clock::now();
            }
            std::printf("BADM %d %d\n", admit, goes_on ? 1 : 0);
            std::fflush(stdout);
        }
        // The BCO prompts read with this one: their last tokens in one step, so that each slot holds its whole prompt
        // and the logits of its first token (Slot::first).  Each on its own in its BGEN took 14 ms of Qwen3.6 at
        // 12 GB, and the slots waited for all of them.
        if (co_ok && !co_used.empty()) {
            std::vector<int> seqs;
            std::vector<int32_t> last;
            for (const CoReq* c : co_used) {
                seqs.push_back(c->slot + 1);
                last.push_back(c->ids.back());
            }
            try {
                engine.step(seqs.data(), last.data(), (int) seqs.size());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-fourgbvram: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            for (size_t i = 0; i < co_used.size(); ++i) {
                Slot& sl = slots[(size_t) co_used[i]->slot];
                const float* lg = engine.logits_of((int) i);
                sl.held = co_used[i]->ids;
                sl.first.assign(lg, lg + engine.n_vocab());
                std::printf("BCOK %d %zu\n", co_used[i]->slot, sl.held.size());
            }
            std::fflush(stdout);
            co_due = co_used.size();
        }
        if (ms_since(saved) >= kProfileSaveMs) {
            try {
                engine.save_profile();
            } catch (const std::exception& e) {   // the next start's cache is the worse for it, this run is not
                std::fprintf(stderr, "strata-fourgbvram: %s\n", e.what());
            }
            saved = Clock::now();
        }
    }
    std::fprintf(stderr, "strata-fourgbvram: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs) {
    std::atomic<bool> stop{false};
    std::string out;
    ss.reads_logits = top_probs > 0;
    const Session::Result r = ss.generate(
        ids, pictures, pad, -1, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) print_top(ss.picked_from, ss.engine.n_vocab(), top_probs);
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {});
    std::printf("%s\n", out.c_str());
    const strata::fourgbvram::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld experts uploaded ahead for %lld uses, %lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.ahead_sent, (long long) st.ahead_used, (long long) st.tail_experts,
                 (long long) r.guessed_right, (long long) r.guessed);
    return 0;
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) strata::fourgbvram::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k);
    std::vector<int> seqs((size_t) k);
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        const std::vector<int32_t> p(ids.begin() + j, ids.end());
        engine.bind(0);
        int32_t t = read(p);
        for (long long n = 0; n < max_new; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) strata::fourgbvram::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    const Clock::time_point t0 = Clock::now();
    for (int j = 0; j < k; ++j) {
        seqs[(size_t) j] = j + 1;
        engine.bind(j + 1);
        next[(size_t) j] = read(std::vector<int32_t>(ids.begin() + j, ids.end()));
    }
    engine.bind(0);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    // --batch-mtp: each sequence guesses the token after its next one, a step checks the guesses, and a sequence
    // that has its max_new tokens leaves the steps
    const bool guessing = engine.steps_guesses();
    long long steps = 0, offered = 0, right = 0;
    std::vector<int> live, kept;
    std::vector<int32_t> feed, guess;
    while (true) {
        live.clear();
        feed.clear();
        guess.clear();
        for (int j = 0; j < k; ++j)
            if ((long long) got[(size_t) j].size() < max_new) {
                got[(size_t) j].push_back(next[(size_t) j]);
                live.push_back(j + 1);
                feed.push_back(next[(size_t) j]);
            }
        if (live.empty()) break;
        if (guessing) {
            guess.resize(live.size());
            engine.draft_many(live.data(), feed.data(), (int) live.size(), guess.data());
            for (size_t i = 0, rows = live.size(); i < live.size(); ++i) {
                if ((long long) got[(size_t) live[i] - 1].size() >= max_new) guess[i] = -1;   // no token wanted after
                if (guess[i] >= 0 && (int) ++rows > engine.step_rows_alone()) guess[i] = -1;   // as the batch loop
                offered += guess[i] >= 0;
            }
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size(), guess.data());
        } else {
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size());
        }
        ++steps;
        kept.assign(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const size_t j = (size_t) live[i] - 1;
            int32_t t = engine.picked((int) row);
            const bool guessed = guessing && guess[i] >= 0;
            if (guessed && t == guess[i]) {
                got[j].push_back(t);
                kept[i] = 2;
                ++right;
                t = engine.picked((int) row + 1);
            }
            next[j] = t;
            row += guessed ? 2 : 1;
        }
        if (guessing) engine.keep_step(kept.data());
    }
    for (int j = 0; j < k; ++j) got[(size_t) j].resize((size_t) max_new);
    const double step_ms = ms_since(t1);
    if (guessing)
        std::fprintf(stderr, "check-batch: --batch-mtp: %lld steps, %lld of %lld guesses right\n", steps, right,
                     offered);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     max_new);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %d tokens in %.0f ms (%.1f tok/s "
                         "together)\n",
                 k, read_ms, max_new, k, step_ms, step_ms > 0 ? 1000.0 * (double) (max_new * k) / step_ms : 0.0);
    return rc;
}

void usage() {
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "Metal defaults: optimized expert overlap and compact MMQ (disable: --no-metal-optimize), "
                         "--metal-memory legacy|balanced (default balanced)\n");
#endif
    std::fprintf(stderr,
                 "usage: strata-fourgbvram --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-gpu N         Inkling 2: CUDA device N holds the routed experts the first card has no room\n"
                 "                         for, as many as fit, and computes them for an answer's tokens; the CPU\n"
                 "                         takes the rest (default: none)\n"
                 "  --expert-gpu-reserve-mib N  VRAM that device keeps free beside them (default 512)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3, and 4 for GLM 5.3 Flash)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n"
                 "                         for Gemma 4, its draft model (a gemma4-assistant file)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv-resident N        attention-cache cells kept resident in VRAM, streaming the rest from host\n"
                 "                         RAM (default: 0 = all of them in VRAM; with --kv-whole, fully resident)\n"
                 "  --kv-policy MODE       KV placement when VRAM is tight (CUDA VMM): host (default: keep expert cache\n"
                 "                         whole and spill KV overflow to pinned RAM) or hybrid (opt-in: prefer keeping KV\n"
                 "                         in VRAM while shrinking cold experts down to floor; overflow falls back to RAM;\n"
                 "                         also STRATA_KV_POLICY)\n"
                 "  --kv-vram-min-experts-mib N\n"
                 "                         with --kv-policy hybrid: minimum expert cache MiB kept in VRAM while KV grows\n"
                 "                         (default: auto = min(25%% of initial cache, 256 MiB); 0 = no floor;\n"
                 "                         also STRATA_KV_VRAM_MIN_EXPERTS_MIB)\n"
                 "  --kv fmt               the K and V attention caches' format, opt-in: fp16 (default,\n"
                 "                         unchanged); q8_0 (ggml Q8_0 blocks: half the KV VRAM, slightly\n"
                 "                         different answers; qwen35moe's, kolibri1's, Flint's and Inkling 2's,\n"
                 "                         which takes it on CUDA and HIP, not Metal); q4_0 (ggml Q4_0\n"
                 "                         blocks: 4-bit KV cache, 47%% smaller Host/PCIe footprint with --kv-resident);\n"
                 "                         int8 / int8k (Gemma 4's:\n"
                 "                         the same Q8_0 rule with the codes and their deltas in two arrays, so a\n"
                 "                         reader takes four codes to a load; int8k keeps the keys' side\n"
                 "                         quantized and the values' in fp16); fp8 (Inkling 2's: the caches in\n"
                 "                         8 bits, about 0.7 GB less VRAM at a 32K context); k8v5 (opt-in\n"
                 "                         Gemma 4 / Clover: WHT256-rotated Q8_0 K + Q5_1 V, CUDA only)\n"
#if defined(STRATA_GPU_METAL)
                 "                         Metal default: q8_0 for a compatible Qwen35MoE geometry, else fp16\n"
#endif
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, Inkling 2: 128;\n"
                 "                         up to 256; 0 = the cache stays as it was loaded)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)\n"
                 "  --lock-experts         keep the experts outside VRAM in RAM, so the system cannot give it to other\n"
                 "                         programs: copied into pinned memory for the card where the RAM that is free\n"
                 "                         holds them, else their pages in the model file locked (Linux: up to ulimit -l)\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-ring 0|1       a batch's staged experts go through the staging buffer's two halves in turn,\n"
                 "                         each round copied while the one before it is multiplied (default 0; also\n"
                 "                         STRATA_FOURGBVRAM_STAGE_RING=1); no more VRAM, needs --stage-ahead\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts) with VRAM the expert cache lends it until the\n"
                 "                         answer starts (default 2048 with the 128 MiB --stage-mib default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n"
                 "                         0 = a prompt is read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,\n"
                 "                         a system prompt read once: a prompt that starts with it goes on from\n"
                 "                         its end, whatever took the engine since; it is never pushed out\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 16);\n"
                 "                         --slots N is the same\n"
                 "  --batch-mtp            with --batch and a draft block: each answer written together guesses its\n"
                 "                         next token and the step checks it, a guess right gives two tokens\n"
                 "                         (Qwen3.6's family; STRATA_BATCH_MTP=1 does the same)\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole and\n"
                 "                         --cpu-share 0 and freezes the experts' split, so the expert cache stays as\n"
                 "                         it is)\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                  "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                  "  --grammar on|off       enable constrained JSON and tool-call grammar for --serve (default off)\n"
                  "  --grammar-vocab DIR   tokenizer directory for grammar (default: model tokenizer or GGUF)\n"
                  "  --more-samplers on|off enable advanced request samplers (default off)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings (--tokens, --follow\n"
                 "                         and --eos-ids also take @FILE: the list in that file)\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives Qwen3.6 6)\n"
                 "  --route-top N          a token's experts from place N+1 on are left out, in VRAM or not, where\n"
                 "                         the host routes (default 0 = none is)\n"
                 "  --attn-requant TYPE    Inkling 2: its attention's matrices quantized again to TYPE (q5_k, q6_k,\n"
                 "                         q5_0, q4_0 or iq4_nl) at load: fewer bytes a token, and the answers move\n"
                 "                         a little (default: the file's types; setup gives an 8 GB card q5_k); off\n"
                 "                         or none says the default (the last --attn-requant counts)\n"
                 "  --loop-bf16            Inkling 2: its loop controllers' matrices in BF16, not F32;\n"
                 "                         --no-loop-bf16 says the default (F32; the last one counts)\n"
                 "  --prompt-int8          Inkling 2 on an RTX 20 (Turing): its prompt products on the int8 tensor\n"
                 "                         cores as on RTX 30 and newer, not as halves and cuBLAS (the default on\n"
                 "                         Turing): faster prompts, and the answers move more, activations int8 a\n"
                 "                         32 values; --no-prompt-int8 says the default; STRATA_PF_I8MMA=0 turns the\n"
                 "                         int8 kernel off on every card; with it, a prompt batch's experts in VRAM\n"
                 "                         go in one launch a class of rows, the same numbers in fewer launches\n"
                 "                         (STRATA_FOURGBVRAM_EXPERT_TILES=0: a launch a run of slots again)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                  "  --cache-bias F         qwen35moe and Inkling 2: a token's router scores (Inkling 2: its gate\n"
                  "                         plus bias) get F added for each expert in VRAM before it picks, as it\n"
                  "                         comes a few at a time; the weights stay the router's own: fewer\n"
                  "                         experts on the CPU, and the answers move (default 0 = off)\n"
                  "  --trace-ring SEC       keep a flight recorder ring (default 0)\n"
                  "  --trace-dir DIR        write flight-recorder dumps to DIR\n"
                  "  --trace-gap-ms MS      dump a flight-recorder trace on gaps at least MS milliseconds\n"
                  "  --gap-warnings[=N|=all] warn on decode gaps (default threshold 50 ms; --gap-warn-ms is an alias)\n"
                  "  --reproducible         freeze the expert split for repeatable greedy answers\n"
                  "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

}  // namespace

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

// An exception that nothing catches (on a thread other than main()'s, whose catch says what it was) ends the process
// through std::terminate, which writes nothing: the log of such an engine just stops.  The default handler aborts too.
void on_terminate() {
    std::string why = "std::terminate() without an exception";
    if (const std::exception_ptr e = std::current_exception()) {
        why = "an exception that nothing caught";
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            why += ": ";
            why += x.what();
        } catch (...) {
        }
    }
    std::fprintf(stderr, "strata-fourgbvram: %s; the engine ends\n", why.c_str());
    std::fflush(stderr);
    std::abort();
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--list-flags") {
            std::vector<std::string> flags = {
                "--any-node", "--attn-requant", "--batch", "--batch-mtp", "--cache-bias", "--check-batch",
                "--conversation-cache-min-free-mib", "--conversation-cache-min-tokens", "--conversation-cache-mib",
                "--conversation-cache-slots", "--cpu-share", "--draft-model", "--draft-vocab", "--dump-layers",
                "--eos-ids", "--expert-gpu", "--expert-gpu-reserve-mib", "--expert-profile", "--expert-swaps",
                "--follow", "--gap-warn-ms", "--gap-warnings", "--help", "--image-pad", "--images", "--kv",
                "--kv-policy", "--kv-resident", "--kv-vram-min-experts-mib", "--kv-whole", "--layer-split",
                "--list-flags", "--lock-experts", "--lookup", "--loop-bf16", "--max-context", "--max-new",
                "--min-p", "--metal-memory", "--metal-optimize", "--model", "--no-draft", "--no-gpu-experts",
                "--no-graphs", "--no-loop-bf16", "--no-metal-optimize", "--no-prompt-int8", "--prompt-batch",
                "--prompt-cache", "--prompt-cache-every", "--prompt-int8", "--pinned-session", "--ram-experts-mib",
                "--reproducible", "--route-top", "--seed", "--serve", "--skip-weight", "--slots", "--stage-ahead",
                "--stage-mib", "--stage-read-mib", "--stage-ring", "--tail-skip", "--temperature", "--threads",
                "--top-k", "--top-p", "--top-probs", "--tokens", "--trace-dir", "--trace-gap-ms", "--trace-ring",
                "--vram-pool", "--vram-reserve-mib", "--window"
            };
            std::sort(flags.begin(), flags.end());
            for (const std::string& flag : flags) std::printf("%s\n", flag.c_str());
            return 0;
        }
    }
    std::set_terminate(on_terminate);
    no_power_throttling();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // The cached experts' warp kernel and 32 of them a launch (native_mmvq_slots_wide()), the HIP build's default,
    // here too unless STRATA_SLOTS_WARP says otherwise: the same bits, and on lab-pro6000 (RTX PRO 6000) Qwen3.6
    // UD-Q3_K_M wrote 380-391 tokens/s where 353-360 with every expert in VRAM, 267-269 where 232-238 held to 12 GB.
    if (!std::getenv("STRATA_SLOTS_WARP")) {
#ifdef _WIN32
        _putenv_s("STRATA_SLOTS_WARP", "1");
#else
        setenv("STRATA_SLOTS_WARP", "1", 0);
#endif
    }
#endif
    Options o;
    if (const char* e = std::getenv("STRATA_KV_POLICY"); e && *e) {
        if (!strata::fourgbvram::parse_kv_policy(e, o.kv_policy))
            std::fprintf(stderr, "strata-fourgbvram: unknown STRATA_KV_POLICY=%s (use host or hybrid); keeping host\n",
                         e);
    }
    if (const char* e = std::getenv("STRATA_KV_VRAM_MIN_EXPERTS_MIB"); e && *e) {
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0')
            std::fprintf(stderr, "strata-fourgbvram: ignoring invalid STRATA_KV_VRAM_MIN_EXPERTS_MIB=%s\n", e);
        else
            o.kv_min_experts_mib = v < 0 ? -1 : (v > 2147483647LL ? 2147483647 : (int) v);
    }
    CacheFlags cache;
    Sampling s;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, lookup = 3, image_pad = -1, check = 0;
    bool grammar_enabled = false, more_samplers = false;
    double trace_ring_s = 0.0, gap_warn_ms = 50.0, trace_gap_ms = 0.0;
    bool gap_warn_on = false, gap_warn_all = false;
    std::string images, pinned, trace_dir, grammar_vocab_dir;
    std::vector<int32_t> ids, eos, follow;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-fourgbvram: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = val();
        else if (a == "--serve") want_serve = true;
        else if (a == "--trace-ring") trace_ring_s = std::atof(val());
        else if (a == "--trace-dir") trace_dir = val();
        else if (a == "--trace-gap-ms") trace_gap_ms = std::atof(val());
        else if (a == "--gap-warnings" || a.rfind("--gap-warnings=", 0) == 0) {
            gap_warn_on = true;
            gap_warn_all = false;
            gap_warn_ms = 50.0;
            std::string threshold;
            if (a == "--gap-warnings") {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    threshold = argv[i + 1];
                    if (threshold == "all") {
                        gap_warn_all = true;
                        ++i;
                    } else {
                        char* end = nullptr;
                        const double ms = std::strtod(threshold.c_str(), &end);
                        if (end == threshold.c_str() || *end != '\0') {
                            std::fprintf(stderr, "strata-fourgbvram: --gap-warnings expects all or milliseconds\n");
                            return 2;
                        }
                        gap_warn_ms = ms;
                        ++i;
                    }
                }
            } else {
                threshold = a.substr(std::strlen("--gap-warnings="));
                if (threshold == "all") {
                    gap_warn_all = true;
                } else {
                    char* end = nullptr;
                    const double ms = std::strtod(threshold.c_str(), &end);
                    if (threshold.empty() || end == threshold.c_str() || *end != '\0') {
                        std::fprintf(stderr, "strata-fourgbvram: --gap-warnings expects all or milliseconds\n");
                        return 2;
                    }
                    gap_warn_ms = ms;
                }
            }
        }
        else if (a == "--gap-warn-ms") {
            gap_warn_on = true;
            gap_warn_all = false;
            gap_warn_ms = std::atof(val());
        }
        else if (a == "--reproducible") o.freeze_experts = true;
#if defined(STRATA_GPU_METAL)
        else if (a == "--metal-optimize") o.metal_optimize = true;
        else if (a == "--no-metal-optimize") o.metal_optimize = false;
        else if (a == "--metal-memory") {
            const std::string policy = val();
            if (policy != "legacy" && policy != "balanced") {
                std::fprintf(stderr, "strata-fourgbvram: --metal-memory requires legacy or balanced\n");
                return 2;
            }
            o.metal_balanced = policy == "balanced";
        }
#endif
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--pinned-session") pinned = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv-resident") o.kv_resident = std::atoi(val());
        else if (a == "--kv-policy") {
            const char* p = val();
            if (!strata::fourgbvram::parse_kv_policy(p, o.kv_policy)) {
                std::fprintf(stderr, "strata-fourgbvram: --kv-policy %s: unknown policy (use host or hybrid)\n", p);
                return 2;
            }
        } else if (a == "--kv-vram-min-experts-mib") {
            const char* v = val();
            char* end = nullptr;
            const long long mib = std::strtoll(v, &end, 10);
            if (!*v || end == v || *end != '\0') {
                std::fprintf(stderr, "strata-fourgbvram: --kv-vram-min-experts-mib %s: expected an integer\n", v);
                return 2;
            }
            o.kv_min_experts_mib = mib < 0 ? -1 : (mib > 2147483647LL ? 2147483647 : (int) mib);
        }
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "q4_0") o.kv_format = KvFmt::kQ4_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else if (fmt == "fp8") o.kv_format = KvFmt::kFp8;
            else if (fmt == "k8v5") o.kv_format = KvFmt::kK8V5;
            else {
                std::fprintf(stderr,
                             "strata-fourgbvram: --kv %s: unknown format (use fp16, q8_0, q4_0, int8, int8k, fp8 or k8v5)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--route-top") o.route_top = std::atoi(val());
        else if (a == "--attn-requant") {
            // off / none: the file's types, so a flag appended to a run config can undo setup's q5_k
            std::string t = val(), low = t;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            o.attn_requant = (low == "off" || low == "none") ? std::string() : t;
        }
        else if (a == "--loop-bf16") o.loop_bf16 = true;
        else if (a == "--no-loop-bf16") o.loop_bf16 = false;
        else if (a == "--prompt-int8") o.prompt_int8 = 1;
        else if (a == "--no-prompt-int8") o.prompt_int8 = 0;
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--expert-gpu") o.expert_gpu = std::atoi(val());
        else if (a == "--expert-gpu-reserve-mib") o.expert_gpu_reserve_mib = std::atoi(val());
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-ring") o.stage_ring = std::atoi(val()) != 0;
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--grammar" || a == "--more-samplers") {
            const std::string v = val();
            if (v != "on" && v != "off") {
                std::fprintf(stderr, "strata-fourgbvram: %s requires on or off\n", a.c_str());
                return 2;
            }
            if (a == "--grammar") grammar_enabled = v == "on";
            else more_samplers = v == "on";
        }
        else if (a == "--grammar-vocab") grammar_vocab_dir = val();
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            // @FILE: the list is that file's text (a long prompt's list outgrows Windows' 32K command line)
            std::string v = val();
            if (v.size() > 1 && v[0] == '@') {
                std::ifstream f(v.substr(1));
                v.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
            }
            if (!parse_ids(v.c_str(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-fourgbvram: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") std::fprintf(stderr, "strata-fourgbvram: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (trace_ring_s <= 0.0)
        if (const char* v = std::getenv("STRATA_TRACE_RING")) trace_ring_s = std::atof(v);
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        usage();
        return 2;
    }
    if (o.batch < 0 || o.batch > 16 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "strata-fourgbvram: --batch takes 0 to 16, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    if (const char* v = std::getenv("STRATA_BATCH_MTP"); v && std::string(v) == "1") o.batch_mtp = true;
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    // The cache moves between prompts too, --expert-swaps 0 or not: it takes a prompt's buffers between reads
    // (Engine::lend_prompt()), and a long read takes them and a wider staging buffer back.  So the split is frozen
    // for the run, and a prompt's experts go to the CPU by no share of the time it took (--cpu-share 0): with them,
    // Qwen3.6 UD-Q3_K_M at 12 GiB wrote 1 to 47 of 64 tokens as alone, poly.10 64 of 64; frozen, 64 of 64.
    if (check > 0) {
        o.kv_grow = false;
        o.freeze_experts = true;
        o.cpu_share = 0;
    }
    if (!o.kv_grow && o.kv_resident > 0) {
        std::fprintf(stderr, "strata-fourgbvram: --kv-whole takes precedence over --kv-resident (caches fully resident in VRAM)\n");
        o.kv_resident = 0;
    }
    if (o.batch > 0 && o.kv_resident > 0) {
        std::fprintf(stderr, "strata-fourgbvram: --batch takes precedence over --kv-resident (caches resident in VRAM)\n");
        o.kv_resident = 0;
    }
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most) {
        std::fprintf(stderr, "strata-fourgbvram: a cache option is negative or too large\n");
        return 2;
    }

    std::unique_ptr<Engine> loaded;
    try {
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o);
        Engine& engine = *loaded;
        std::fprintf(stderr, "strata-fourgbvram: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        if (engine.ram_experts_mib() >= 0)
            std::fprintf(stderr, "strata-fourgbvram: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                 "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib());
        if (o.cache_bias > 0)
            std::fprintf(stderr, "strata-fourgbvram: cache bias %.2f: a token that comes a few at a time routes with %.2f "
                                 "added to the score of each expert in VRAM; the weights stay the router's own\n",
                         o.cache_bias, o.cache_bias);
        if (o.skip_weight > 0)
            std::fprintf(stderr, "strata-fourgbvram: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)\n",
                         o.skip_weight, 100.0 * o.skip_weight);
        else if (o.tail_skip > 0)
            std::fprintf(stderr, "strata-fourgbvram: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                                 "it off\n",
                         o.tail_skip, o.tail_skip + 1);
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0)
            std::fprintf(stderr, "strata-fourgbvram: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        else if (far)
            std::fprintf(stderr, "strata-fourgbvram: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        if (eos.empty())
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
        std::shared_ptr<const PackVocab> grammar_vocab;
        ReplyForm reply_form{};
        ToolForm tool_form{};
        if (want_serve) {
            try {
                strata::GgufFile gf(o.model);
                const auto* av = gf.get("general.architecture");
                const std::string architecture =
                    (av && av->type == strata::MetaType::STRING) ? av->s : std::string();
                if (architecture == "gemma4") {
                    reply_form.header = "<|channel>";
                    reply_form.answer_open = "<channel|>";
                } else if (architecture == "inkling2" || architecture == "inkling2_loop") {
                    reply_form.header = "<|block_start|>";
                    reply_form.answer_open = "<|block_end|>";
                }
                strata::program::grammar::set_reply_form(reply_form);
                strata::program::grammar::set_tool_form(tool_form);
                if (grammar_enabled) {
                    PackVocab pack_vocab;
                    std::string gerr;
                    const std::filesystem::path vocab_file =
                        std::filesystem::path(o.model).parent_path() / "tokenizer" / "vocab.json";
                    const bool from_dir = !grammar_vocab_dir.empty() || std::filesystem::exists(vocab_file);
                    const std::filesystem::path vocab_dir = grammar_vocab_dir.empty()
                        ? vocab_file.parent_path() : std::filesystem::path(grammar_vocab_dir);
                    const bool loaded_vocab = from_dir
                        ? strata::program::grammar::vocab_from_dir(vocab_dir.string(), (size_t) engine.n_vocab(),
                                                                   eos, pack_vocab, gerr)
                        : strata::program::grammar::vocab_from_gguf(gf, eos, pack_vocab, gerr);
                    if (!loaded_vocab) throw std::runtime_error("grammar vocabulary: " + gerr);
                    grammar_vocab = std::make_shared<PackVocab>(std::move(pack_vocab));
                }
            } catch (const std::exception& e) {
                throw std::runtime_error(e.what());
            }
        }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            std::optional<uint64_t> free_b = strata::core::available_host_bytes();
#ifdef _WIN32
            // the card's experts' pages, let go to the standby list, as the RAM budget counts them (Engine::load())
            if (free_b) free_b = *free_b - std::min<uint64_t>(*free_b, engine.cached_file_bytes());
#endif
            cache.o.park_mib = strata::core::auto_conversation_cache_mib(free_b, cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "strata-fourgbvram: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "strata-fourgbvram: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        if (want_serve) {
            cache.o.on_conv = [](size_t parked, size_t bytes, size_t evictions, size_t refused, int64_t restored, double restored_ms) {
                if (restored >= 0)
                    std::printf("CONV parked=%zu bytes=%zu evictions=%zu refused=%zu restored=%lld restored_ms=%.1f\n",
                                parked, bytes, evictions, refused, (long long) restored, restored_ms);
                else
                    std::printf("CONV parked=%zu bytes=%zu evictions=%zu refused=%zu\n",
                                parked, bytes, evictions, refused);
                std::fflush(stdout);
            };
        }
        Session ss(engine, eos, cache, lookup);
        ss.grammar_enabled = grammar_enabled;
        ss.more_samplers = more_samplers;
        ss.grammar_vocab = std::move(grammar_vocab);
        ss.reply_form = std::move(reply_form);
        ss.tool_form = std::move(tool_form);
        ss.trace_ring_s = trace_ring_s;
        ss.gap_warn_ms = gap_warn_ms;
        ss.trace_dir = trace_dir;
        ss.trace_gap_ms = trace_gap_ms;
        ss.gap_warn_on = gap_warn_on;
        ss.gap_warn_all = gap_warn_all;
        ss.pinned = pinned;
        int rc = 0;
        if (want_serve) {
            rc = serve(ss);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else if (check > 0) {
            rc = check_batch(engine, ids, check, max_new);
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            if (!follow.empty()) ss.follow = &follow;
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs);
        }
        engine.save_profile();
        // with the catch below and on_terminate(), every way out the engine takes itself leaves a last line: a log
        // that stops without one is of a process that crashed or that something else ended (#195)
        if (want_serve) std::fprintf(stderr, "strata-fourgbvram: the engine ends (exit code %d)\n", rc);
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-fourgbvram: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
