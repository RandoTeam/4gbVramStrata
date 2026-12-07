// src/fourgbvram/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include "spin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>

#ifdef __linux__
#include <cstdio>
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::fourgbvram {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsStep = 4;   // a gate and up task's rows are a multiple of this, from it up to kRowsPerTask
constexpr int kRowsPerDownTask = 16;
constexpr int kMaxDownRows = 256;
constexpr int kRowsOnCaller = 4;   // up to this many rows' activations are quantized by the caller's thread
constexpr int kSpinsBeforeSleep = 20000;   // about a millisecond of pause instructions

struct alignas(32) Chunk32 {
    uint8_t b[32];
};

namespace Q = strata::quant;

// A weight type's rows: its dot product and the quantizer of the activations that product reads, from Strata's quant
// layer (src/quant) in the arithmetic this CPU's ggml-cpu build runs, so the products are the ones ggml-cpu gave.
// The layer has no rows for the float types (F32, F16, BF16): those are multiplied here, a value at a time, with the
// activations left as floats and the sum kept in a double.  That is not ggml-cpu's order of additions.
using ActFn = void (*)(const float* x, void* y, int64_t n);
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

void act_floats(const float* x, void* y, int64_t n) { std::memcpy(y, x, (size_t) n * sizeof(float)); }

void dot_f32(int n, float* s, const void* w, const void* a) {
    const float* wf = (const float*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) wf[i] * af[i];
    *s = (float) acc;
}

void dot_f16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wh = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::fp16_to_fp32(wh[i]) * af[i];
    *s = (float) acc;
}

void dot_bf16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wb = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::f32_from_bits((uint32_t) wb[i] << 16) * af[i];
    *s = (float) acc;
}

struct Rows {
    DotFn dot = nullptr;
    Q::DotRowsFn dots = nullptr;   // the same products for several activation rows at once, where there is one
    Q::DotX4Fn x4 = nullptr;       // four weight rows against one activation row, each value dot's bits, where there is one
    ActFn act = nullptr;
    Q::Arith arith = Q::Arith::Generic;
    int blck = 1;          // values a block of the weights
    int act_blck = 1;      // values a block of the activations
    size_t act_block = 4;  // bytes a block of the activations
    int act_type = 0;      // which activations: two types with the same one share a row of them
    size_t row(int64_t n) const { return (size_t) (n / act_blck) * act_block; }
};

Rows rows_of(int type) {
    Rows r;
    const Q::TypeInfo* t = Q::type_info(type);
    if (t == nullptr) return r;
    if (t->type == Q::Type::F32 || t->type == Q::Type::F16 || t->type == Q::Type::BF16) {
        r.dot = t->type == Q::Type::F32 ? dot_f32 : t->type == Q::Type::F16 ? dot_f16 : dot_bf16;
        r.act = act_floats;
        return r;
    }
    const Q::TypeInfo* a = t->has_dot ? Q::type_info(t->act) : nullptr;
    if (a == nullptr) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (dot == nullptr || act == nullptr) return r;
    r.arith = arith;
    r.dot = dot->fn;
    r.dots = Q::dot_rows_kernel(t->type, arith);
    // the layer's four-row kernel of dot's own level only: one of another level (AVX-512 beside the AVX2 Q4_K the
    // table keeps) need not give dot's bits.  cpu_x4_test checks that each one taken here does.
    const Q::DotX4Kernel* x4 = Q::dot_x4_kernel(t->type, arith, dot->isa);
    if (x4 != nullptr && x4->isa == dot->isa) r.x4 = x4->fn;
    r.act = act->fn;
    r.blck = t->blck;
    r.act_blck = a->blck;
    r.act_block = a->bytes;
    r.act_type = (int) t->act;
    return r;
}

inline float activate(float g, float u, float limit, bool gelu, float situ_beta, float situ_lb) {
    if (situ_beta > 0.f) {
        if (situ_lb > 0.f) u = situ_lb * std::tanh(u / situ_lb);
        return situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * u;
    }
    if (gelu) return 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
    return g / (1.f + std::exp(-g)) * u;
}

thread_local bool in_task = false;   // this thread is running a task of a batch

constexpr int kUses = 8;   // an expert's uses taken together by the gate and up products

// s[q][k] = weight row q of the nr rows at w (row_bytes apart) times activation row a[k], for k < m: four rows a call
// where the format has a four-row kernel and no several-activations kernel covers the uses, else a row a call.  Every
// value is the bits of t.dot's for that pair, whichever way it is taken.
void products(const Rows& t, int n, int nr, int m, float (*s)[kUses], const uint8_t* w, size_t row_bytes,
              const void* const* a) {
    if (nr == 4 && t.x4 && !(m > 1 && t.dots)) {
        for (int k = 0; k < m; ++k) {
            float o[4];
            t.x4(n, o, w, row_bytes, a[k]);
            for (int q = 0; q < 4; ++q) s[q][k] = o[q];
        }
        return;
    }
    for (int q = 0; q < nr; ++q) {
        const uint8_t* row = w + (size_t) q * row_bytes;
        if (m > 1 && t.dots) t.dots(n, m, s[q], row, a);
        else for (int k = 0; k < m; ++k) t.dot(n, s[q] + k, row, a[k]);
    }
}

bool q4_batched_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4_0_BATCHED");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

bool q4_prepped_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4_PREPPED");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

int gu_rows_cap() {
    static const int cap = [] {
        const char* v = std::getenv("STRATA_CPU_GU_ROWS");
        const int requested = v ? std::atoi(v) : 64;
        const int clamped = std::clamp(requested, kRowsStep, 128);
        return clamped - clamped % kRowsStep;
    }();
    return cap;
}

int down_rows_per() {
    static const int per = [] {
        const char* v = std::getenv("STRATA_CPU_DOWN_ROWS");
        return std::clamp(v ? std::atoi(v) : 64, kRowsPerDownTask, kMaxDownRows);
    }();
    return per;
}

}  // namespace

CpuDotX4 cpu_dot_x4(int type) {
    const Rows r = rows_of(type);
    CpuDotX4 out;
    if (r.x4 != nullptr) out.one = r.dot, out.four = r.x4;
    return out;
}

Workers::Workers(int threads) : busy_((size_t) std::max(threads - 1, 0)) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this, i] { loop(i - 1); });
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

void Workers::pin_to_topology() {
    // Opt-in (STRATA_CPU_AFFINITY=1): pinning workers 1..N-1 while leaving calling thread 0 unpinned collides on
    // 6C/12T SMT laptops when threads() == physical cores (measured +4.7 tok/s on Clover with affinity off).
    const char* env = std::getenv("STRATA_CPU_AFFINITY");
    if (!(env != nullptr && env[0] == '1' && env[1] == '\0')) return;
#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    const int allowed_count = CPU_COUNT(&allowed);
    if (threads() < 2 || allowed_count <= 1) return;

    struct PhysCore {
        int l3;
        int pkg;
        int core;
        int cpu;
    };
    auto read_int = [](const char* path, int fallback) {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return fallback;
        int v = fallback;
        if (std::fscanf(f, "%d", &v) != 1) v = fallback;
        std::fclose(f);
        return v;
    };
    std::vector<PhysCore> phys;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        const int pkg = read_int(path, -1);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        const int core = read_int(path, -1);
        if (pkg < 0 || core < 0) continue;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", c);
        const int l3 = read_int(path, 0);
        bool seen = false;
        for (PhysCore& p : phys) {
            if (p.pkg == pkg && p.core == core) {
                if (c < p.cpu) p.cpu = c;
                seen = true;
                break;
            }
        }
        if (!seen) phys.push_back({l3, pkg, core, c});
    }
    if (threads() <= (int) phys.size() && (int) phys.size() < allowed_count) {
        std::sort(phys.begin(), phys.end(), [](const PhysCore& a, const PhysCore& b) {
            if (a.l3 != b.l3) return a.l3 < b.l3;
            if (a.pkg != b.pkg) return a.pkg < b.pkg;
            return a.core < b.core;
        });
        // Pin worker threads only (i >= 1). Do not restrict pthread_self() so child threads spawned later by
        // Engine::load() (aside_, follower_, mapper_, stagers_) do not inherit a 1-core mask.
        for (int i = 1; i < threads(); ++i) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(phys[(size_t) i].cpu, &cs);
            (void) pthread_setaffinity_np(th_[(size_t) (i - 1)].native_handle(), sizeof(cs), &cs);
        }
    }
#endif
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.  The tasks it ran come off left together, once it finds no more.
bool Workers::drain(Batch& b) {
    int ran = 0;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        ++ran;
    }
    if (ran) b.left.fetch_sub(ran, std::memory_order_release);
    return ran > 0;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing its Batch free for long.  When a batch has been posted since the worker last looked, it raises its
// Busy mark and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more: the mark
// is stored and cur_ loaded in that order, and run() stores cur_ and loads the marks in that order (all seq_cst), so
// either the worker finds cur_ empty or run() finds the mark up.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop(int i) {
    std::atomic<int>& busy = busy_[(size_t) i].on;
    int idle = 0;
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                busy.store(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                busy.store(0, std::memory_order_release);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (++idle < kSpinsBeforeSleep) {
            spin_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) spin_pause();
    for (Busy& w : busy_)
        while (w.on.load() != 0) spin_pause();
}

Aside::Aside() : th_([this] { loop(); }) {}

Aside::~Aside() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    th_.join();
}

// It pauses between functions, as an idle worker does, and sleeps once that has gone on for long: the next comes a
// few hundred microseconds after the last while a model answers.
void Aside::loop() {
    uint32_t seen = 0;
    int idle = 0;
    while (true) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (quit_.load(std::memory_order_relaxed)) return;
        if (now != seen) {
            seen = now;
            try {
                (*fn_)();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(now, std::memory_order_release);
            idle = 0;
            continue;
        }
        if (++idle < kSpinsBeforeSleep) {
            spin_pause();
            continue;
        }
        // start() counts posted_ up before it reads sleeping_, and wait() returns at once when posted_ has moved
        sleeping_.store(true);
        posted_.wait(seen);
        sleeping_.store(false);
        idle = 0;
    }
}

void Aside::start(const std::function<void()>& fn) {
    finish();   // one function at a time: the one before is done first
    fn_ = &fn;
    posted_.fetch_add(1);
    if (sleeping_.load()) posted_.notify_one();
}

void Aside::finish() {
    const uint32_t want = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != want) spin_pause();
    if (failed_) std::rethrow_exception(std::exchange(failed_, nullptr));
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    for (const int type : {gu_type, d_type}) {
        const Rows t = rows_of(type);
        if (t.dot == nullptr) {
            err = "the CPU has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % t.blck || n % t.act_blck) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

static void quantize_act_rows(Workers& workers, int rows, const ActFn act_from, const ActFn au_from, bool own_act,
                              int n_embd, size_t a_bytes, size_t au_bytes, const float* x, uint8_t* actp,
                              uint8_t* actup) {
    const auto quantize = [&](int t) {
        act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
        if (own_act) au_from(x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
    };
    if (rows <= kRowsOnCaller)
        for (int t = 0; t < rows; ++t) quantize(t);
    else
        workers.run(rows, quantize);
}

void cpu_prequant_act(Workers& workers, PreQuantAct& pq, int gu_type, int u_type, int n_embd, int rows, const float* x) {
    const Rows tg = rows_of(gu_type), tu = rows_of(u_type);
    pq.rows = rows;
    pq.n_embd = n_embd;
    pq.gu_type = gu_type;
    pq.u_type = u_type;
    pq.a_bytes = tg.row(n_embd);
    pq.au_bytes = tu.row(n_embd);
    pq.own_act = tu.act_type != tg.act_type;
    pq.act.resize((size_t) rows * pq.a_bytes);
    if (pq.own_act) pq.act_u.resize((size_t) rows * pq.au_bytes);
    uint8_t* actp = pq.act.data();
    uint8_t* actup = pq.own_act ? pq.act_u.data() : actp;
    quantize_act_rows(workers, rows, tg.act, tu.act, pq.own_act, n_embd, pq.a_bytes, pq.au_bytes, x, actp, actup);
    pq.valid = true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb, const PreQuantAct* prequant) {
    const Rows tg = rows_of(gu_type), tu = rows_of(u_type), td = rows_of(d_type);
    const size_t gu_row = Q::row_bytes(gu_type, n_embd);
    const size_t u_row = Q::row_bytes(u_type, n_embd);
    const size_t d_row = Q::row_bytes(d_type, n_ff);
    const size_t a_bytes = tg.row(n_embd);
    const size_t au_bytes = tu.row(n_embd);
    const size_t h_bytes = td.row(n_ff);
    const bool own_act = tu.act_type != tg.act_type;   // up's dot product takes another quantization

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    const uint8_t* actp = nullptr;
    const uint8_t* actup = nullptr;
    if (prequant && prequant->valid && prequant->rows == rows && prequant->n_embd == n_embd &&
        prequant->gu_type == gu_type && prequant->u_type == u_type && prequant->a_bytes == a_bytes &&
        prequant->au_bytes == au_bytes) {
        actp = prequant->act.data();
        actup = own_act ? prequant->act_u.data() : actp;
    } else {
        act.resize((size_t) rows * a_bytes);
        if (own_act) act_u.resize((size_t) rows * au_bytes);
        // Quantizing the activations takes about a microsecond a row.  A few rows are done here: sharing them out cost
        // a round of the workers, more than the rows.  Many rows on one thread kept the others waiting.
        uint8_t* mut_act = act.data();
        uint8_t* mut_actu = own_act ? act_u.data() : mut_act;
        quantize_act_rows(workers, rows, tg.act, tu.act, own_act, n_embd, a_bytes, au_bytes, x, mut_act, mut_actu);
        actp = mut_act;
        actup = mut_actu;
    }
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    // Rows a task: about four tasks a thread, so the last round leaves few threads idle.  At 6 GB a call has two or
    // three experts on the CPU, which at 32 rows a task were two rounds of 32 threads, the second one mostly idle.
    const int threads = std::max(workers.threads(), 1);
    int per = (n_run * n_ff) / (4 * threads);
    per = std::clamp(per - per % kRowsStep, kRowsStep, gu_rows_cap());
    const int gu_tasks = (n_ff + per - 1) / per;
    // The task that finishes an expert's run quantizes its uses' rows for the down products: a round of the workers
    // less than doing it after all of them.
    uint8_t* hqp = hq.data();
    const ActFn hq_from = td.act;
    static thread_local std::unique_ptr<std::atomic<int>[]> left_of;
    static thread_local std::unique_ptr<std::atomic<uint8_t>[]> ready_of;
    static thread_local size_t left_cap = 0;
    if (left_cap < (size_t) n_run) {
        left_of = std::make_unique<std::atomic<int>[]>((size_t) n_run);
        ready_of = std::make_unique<std::atomic<uint8_t>[]>((size_t) n_run);
        left_cap = (size_t) n_run;
    }
    for (int u = 0; u < n_run; ++u) {
        left_of[(size_t) u].store(gu_tasks, std::memory_order_relaxed);
        ready_of[(size_t) u].store(0, std::memory_order_relaxed);
    }
    std::atomic<int>* leftp = left_of.get();
    std::atomic<uint8_t>* readyp = ready_of.get();
    const int gu_total = n_run * gu_tasks;
    const int d_per = down_rows_per();
    const int d_tasks = (n_embd + d_per - 1) / d_per;
    static thread_local std::vector<Chunk32> gu_prep_buf, down_prep_buf;
    size_t gp_stride = 0, dp_stride = 0;
    uint8_t* gu_prep_ptr = nullptr;
    uint8_t* down_prep_ptr = nullptr;
    bool use_gu_prep = false;
    bool try_down_prep = false;
    if (q4_batched_on() && q4_prepped_on() && gu_type == (int) Q::Type::Q4_0 &&
        u_type == (int) Q::Type::Q4_0 && (n_embd % 32) == 0) {
        gp_stride = Q::q4_0_prep_row_bytes(n_embd);
        gu_prep_buf.resize((size_t) rows * gp_stride / 32);
        gu_prep_ptr = gu_prep_buf.empty() ? nullptr : gu_prep_buf[0].b;
        use_gu_prep = true;
        for (int t = 0; t < rows; ++t) {
            if (!Q::q4_0_prep_row(tg.arith, actp + (size_t) t * a_bytes, n_embd,
                                  gu_prep_ptr + (size_t) t * gp_stride)) {
                use_gu_prep = false;
                break;
            }
        }
    }
    if (q4_batched_on() && q4_prepped_on() && d_type == (int) Q::Type::Q4_0 && (n_ff % 32) == 0) {
        dp_stride = Q::q4_0_prep_row_bytes(n_ff);
        down_prep_buf.resize((size_t) n * dp_stride / 32);
        down_prep_ptr = down_prep_buf.empty() ? nullptr : down_prep_buf[0].b;
        try_down_prep = true;
    }
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    workers.run(first + gu_total + d_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        if (t < gu_total) {
            const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
            if (late && late[byp[i0]]) (*wait)(byp[i0]);
            const CpuExpert& e = experts[byp[i0]];
            const int r0 = (t % gu_tasks) * per, r1 = std::min(n_ff, r0 + per);
            const int nr_tot = r1 - r0;
            bool handled_batched = false;
            const bool is_nvfp4_gu = gu_type == (int) Q::Type::NVFP4 && u_type == (int) Q::Type::NVFP4;
            const bool is_q4_0_gu = q4_batched_on() && gu_type == (int) Q::Type::Q4_0 && u_type == (int) Q::Type::Q4_0;
            if (nr_tot > 0 && (is_nvfp4_gu || is_q4_0_gu)) {
                static thread_local std::vector<float> gbuf, ubuf;
                gbuf.resize((size_t) kUses * (size_t) nr_tot);
                ubuf.resize((size_t) kUses * (size_t) nr_tot);
                handled_batched = true;
                for (int i = i0; i < i1;) {
                    const int m = std::min(kUses, i1 - i);
                    const void* as[kUses];
                    for (int k = 0; k < m; ++k) {
                        const int j = byp[i + k];
                        as[k] = use_gu_prep ? gu_prep_ptr + (size_t) experts[j].row * gp_stride
                                            : actp + (size_t) experts[j].row * a_bytes;
                    }
                    const bool ok = is_nvfp4_gu
                        ? Q::nvfp4_gu_rows(tg.arith, e.gate, gu_row, e.up, u_row, n_embd, as, m, gbuf.data(), ubuf.data(),
                                           r0, r1)
                        : use_gu_prep
                              ? Q::q4_0_gu_rows_prepped(tg.arith, e.gate, gu_row, e.up, u_row, n_embd, as, m, gbuf.data(),
                                                       ubuf.data(), r0, r1)
                              : Q::q4_0_gu_rows(tg.arith, e.gate, gu_row, e.up, u_row, n_embd, as, m, gbuf.data(),
                                               ubuf.data(), r0, r1);
                    if (!ok) {
                        handled_batched = false;
                        break;
                    }
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        float* dst = hp + (size_t) j * n_ff + r0;
                        const float* gp = gbuf.data() + (size_t) k * (size_t) nr_tot;
                        const float* up = ubuf.data() + (size_t) k * (size_t) nr_tot;
                        for (int dr = 0; dr < nr_tot; ++dr)
                            dst[dr] = activate(gp[dr] * e.gate_scale, up[dr] * e.up_scale, limit, gelu, situ_beta, situ_lb);
                    }
                }
            }
            // Four weight rows at a time (Rows::x4, a format's four-row kernel), the last few one by one.  The expert's
            // uses kUses at a time: where the format has a kernel for several activation rows (Rows::dots), a weight row
            // is decoded once for all of them.  Each product is the bits of its own.
            if (!handled_batched) {
                for (int r = r0; r < r1;) {
                    const int nr = r + 4 <= r1 ? 4 : 1;
                    const uint8_t* gate = e.gate + (size_t) r * gu_row;
                    const uint8_t* up = e.up + (size_t) r * u_row;
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        float gs[4][kUses], us[4][kUses];
                        const void *as[kUses], *aus[kUses];
                        for (int k = 0; k < m; ++k) {
                            as[k] = actp + (size_t) experts[byp[i + k]].row * a_bytes;
                            aus[k] = actup + (size_t) experts[byp[i + k]].row * au_step;
                        }
                        products(tg, n_embd, nr, m, gs, gate, gu_row, as);
                        products(tu, n_embd, nr, m, us, up, u_row, aus);
                        for (int k = 0; k < m; ++k, ++i) {
                            const int j = byp[i];
                            for (int q = 0; q < nr; ++q)
                                hp[(size_t) j * n_ff + r + q] =
                                    activate(gs[q][k] * e.gate_scale, us[q][k] * e.up_scale, limit, gelu, situ_beta, situ_lb);
                        }
                    }
                    r += nr;
                }
            }
            // the last of the run's tasks sees every other one's rows (release by each, acquire by the last)
            if (leftp[u].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                bool down_ok = try_down_prep;
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
                    if (try_down_prep) {
                        const bool ok = Q::q4_0_prep_row(td.arith, hqp + (size_t) j * h_bytes, n_ff,
                                                         down_prep_ptr + (size_t) j * dp_stride);
                        down_ok = ok && down_ok;
                    }
                }
                readyp[u].store(down_ok ? 2 : 1, std::memory_order_release);
            }
            return;
        }

        const int dt = t - gu_total;
        static thread_local std::vector<float> block, dtmp;   // L1-resident slice [use][r - r0]
        const int r0 = dt * d_per, r1 = std::min(n_embd, r0 + d_per);
        const int nr = r1 - r0;
        if (nr <= 0) return;
        block.resize((size_t) n * (size_t) nr);
        dtmp.resize((size_t) kUses * (size_t) nr);
        float* blk = block.data();
        for (int ou = 0; ou < n_run; ++ou) {
            const int u = orderp[ou];
            uint8_t rstate;
            while ((rstate = readyp[u].load(std::memory_order_acquire)) == 0) spin_pause();
            const int u0 = runp[u], u1 = runp[u + 1];
            const uint8_t* down_base = experts[byp[u0]].down;
            for (int i = u0; i < u1;) {
                const int m = std::min(kUses, u1 - i);
                if (q4_batched_on() && d_type == (int) Q::Type::Q4_0 && rstate == 2) {
                    const void* hqs_p[kUses];
                    float* outs_p[kUses];
                    for (int k = 0; k < m; ++k) {
                        const int j = byp[i + k];
                        hqs_p[k] = down_prep_ptr + (size_t) j * dp_stride;
                        outs_p[k] = blk + (size_t) j * (size_t) nr;
                    }
                    if (Q::q4_0_down_rows_prepped(td.arith, down_base, d_row, n_ff, hqs_p, m, outs_p, r0, r1)) {
                        i += m;
                        continue;
                    }
                }
                const void* hqs[kUses];
                for (int k = 0; k < m; ++k) hqs[k] = hqp + (size_t) byp[i + k] * h_bytes;
                if ((d_type == (int) Q::Type::NVFP4 &&
                     Q::nvfp4_down_rows(td.arith, down_base, d_row, n_ff, hqs, m, dtmp.data(), r0, r1)) ||
                    (q4_batched_on() && d_type == (int) Q::Type::Q4_0 &&
                     Q::q4_0_down_rows(td.arith, down_base, d_row, n_ff, hqs, m, dtmp.data(), r0, r1))) {
                    for (int k = 0; k < m; ++k)
                        std::memcpy(blk + (size_t) byp[i + k] * (size_t) nr, dtmp.data() + (size_t) k * (size_t) nr,
                                    (size_t) nr * sizeof(float));
                } else if (m == 1 && td.x4) {
                    float* dst = blk + (size_t) byp[i] * (size_t) nr;
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) td.x4(n_ff, dst + (r - r0), down_base + (size_t) r * d_row, d_row, hqs[0]);
                    for (; r < r1; ++r) td.dot(n_ff, dst + (r - r0), down_base + (size_t) r * d_row, hqs[0]);
                } else if (m > 1 && td.dots) {
                    float tmp[kUses];
                    for (int r = r0; r < r1; ++r) {
                        td.dots(n_ff, m, tmp, down_base + (size_t) r * d_row, hqs);
                        const int dr = r - r0;
                        for (int k = 0; k < m; ++k) blk[(size_t) byp[i + k] * (size_t) nr + dr] = tmp[k];
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t* down = down_base + (size_t) r * d_row;
                        const int dr = r - r0;
                        for (int k = 0; k < m; ++k) td.dot(n_ff, &blk[(size_t) byp[i + k] * (size_t) nr + dr], down, hqs[k]);
                    }
                }
                i += m;
            }
        }
        // a token's sum in the order its experts were given: the order it has in a call of its own
        int j0 = 0;
        for (int row = 0; row < rows; ++row) {
            int j1 = j0;
            while (j1 < n && experts[j1].row == row) ++j1;
            float acc[kMaxDownRows] = {};
            for (int j = j0; j < j1; ++j) {
                const float w = experts[j].weight;
                const float* src = blk + (size_t) j * (size_t) nr;
                for (int dr = 0; dr < nr; ++dr) acc[dr] += w * src[dr];
            }
            float* dst = out + (size_t) row * n_embd + r0;
            for (int dr = 0; dr < nr; ++dr) dst[dr] = acc[dr];
            j0 = j1;
        }
    });
}

}  // namespace strata::fourgbvram
