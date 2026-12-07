// src/kernels/cpu/kq256_parity.cpp - the AVX-2 multi-token expert rows (kq_avx2.cpp: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
// gate/up against Q8_K; Q5_0 and Q8_0 against Q8_0, Q5_1 against Q8_1) against the build's one-token dot, BIT FOR BIT:
// all eight types, three widths each, 72 rows (past the kernel's 64-row gate/up tile) and 1 to 13 tokens (past its
// 8-token group), on blocks whose fp16 scale fields are finite and random-signed and whose payload bytes are random.
// --bench: one expert's gate/up and down rows, 5 threads reading distinct blobs from DRAM.
//
//     kq256_parity [--bench]          exits 77 (skipped) on a CPU without AVX2
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace pq = strata::kernels::cpu::pq;

namespace {

uint32_t g_seed = 20261206u;
uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

uint16_t half_bits(float f) {   // a normal f16 for f in [2^-14, 2^15]
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) (((u >> 16) & 0x8000) | ((uint32_t) e << 10) | ((u >> 13) & 0x3ff));
}
void put_half(uint8_t* p, float f) {
    const uint16_t h = half_bits(f);
    std::memcpy(p, &h, 2);
}
// a finite fp16 scale of either sign, +-0.05 .. +-0.15: no block value can overflow an fp32 accumulator, and the sign
// keeps the 5-/6-bit signed codes on both sides of zero
float scale_mag() {
    const float m = 0.05f + (float) (rnd() % 1001) * 0.0001f;
    return (rnd() & 1u) ? m : -m;
}

// The fp16 scale fields of each block, as kq_avx2.cpp reads them (the kernels decode a block from these offsets):
//   Q2_K  (10) 84 B: scales[16] + qs[64],   fp16 d at +80, fp16 dmin at +82
//   Q3_K  (11) 110 B: hmask[32] + qs[64] + scales[12], fp16 d at +108
//   Q4_K  (12) 144 B: fp16 d at +0, fp16 dmin at +2, scales[12], qs[128]
//   Q5_K  (13) 176 B: fp16 d at +0, fp16 dmin at +2, scales[12], qh[32], qs[128]
//   Q6_K  (14) 210 B: ql[128] + qh[64] + scales[16], fp16 d at +208
//   Q5_0  (6)  22 B: fp16 d at +0, qh[4], qs[16]
//   Q5_1  (7)  24 B: fp16 d at +0, fp16 m at +2, qh[4], qs[16]
//   Q8_0  (8)  34 B: fp16 d at +0, qs[32]
int d_off_of(int type) {
    switch (type) {
        case 10: return 80;
        case 11: return 108;
        case 14: return 208;
        case 6: case 7: case 8: case 12: case 13: return 0;
    }
    return -1;
}
int dmin_off_of(int type) {   // the second fp16 field, where the block has one
    switch (type) {
        case 10: return 82;
        case 7: case 12: case 13: return 2;
    }
    return -1;
}
int block_bytes_of(int type) {
    switch (type) {
        case 10: return 84;
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 6: return 22;
        case 7: return 24;
        case 8: return 34;
    }
    return 0;
}
bool layout_ok(int type) {   // the block the kernels decode is the block this build's quant layer sizes
    const size_t bb = pq::type_size_of(type);
    const int d = d_off_of(type), m = dmin_off_of(type), n = block_bytes_of(type);
    return bb == (size_t) n && d >= 0 && d + 2 <= n && (m < 0 || m + 2 <= n);
}

const char* tname(int t) {
    switch (t) {
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
    }
    return "?";
}

// random weights of `rows` rows (n values): every byte random (so every 5-bit, 6-bit and int8 code occurs), then the
// block's fp16 scale fields overwritten with sane finite values (random payload bytes there would be NaN or 0)
std::vector<uint8_t> make_weights(int type, int rows, int n, size_t& rb) {
    rb = pq::row_size_of(type, n);
    const size_t bb = pq::type_size_of(type), nb = rb / bb;
    const int d_off = d_off_of(type), m_off = dmin_off_of(type);
    std::vector<uint8_t> w((size_t) rows * rb);
    size_t i = 0;
    for (; i + 4 <= w.size(); i += 4) {
        const uint32_t v = rnd();
        std::memcpy(&w[i], &v, 4);
    }
    for (; i < w.size(); ++i) w[i] = (uint8_t) rnd();
    for (int r = 0; r < rows; ++r)
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* d = &w[(size_t) r * rb + k * bb];
            put_half(d + d_off, scale_mag());
            if (m_off >= 0) put_half(d + m_off, scale_mag());
        }
    return w;
}

// the activation rows of the type's dot: `real` = quantized from random floats by the layer's quantizer, else raw
// random bytes with sane scale fields (every int8 value of a Q8 block then occurs)
std::vector<std::vector<uint8_t>> make_acts(int type, int n, int nt, bool real) {
    const pq::Tr tr = pq::traits(type);
    const int at = tr.vec_dot_type;
    const pq::Tr ta = pq::traits(at);
    const size_t ab = pq::row_size_of(at, n);
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(ab));
    for (int t = 0; t < nt; ++t) {
        if (real) {
            std::vector<float> x((size_t) n);
            const float scale = (t % 5 == 0) ? 8.f : 1.f;
            for (auto& v : x) v = (((float) (rnd() % 2001) - 1000.f) * 0.001f) * scale;
            ta.from_float(x.data(), acts[(size_t) t].data(), n);
        } else {
            for (auto& b : acts[(size_t) t]) b = (uint8_t) rnd();
            const size_t bb = pq::type_size_of(at), nbk = ab / bb;
            for (size_t k = 0; k < nbk; ++k) {
                uint8_t* d = acts[(size_t) t].data() + k * bb;
                if (at == pq::kTQ8_K) {   // block_q8_K: float d, int8 qs[256], int16 bsums[16]
                    const float f = 0.001f + (float) (rnd() % 100) * 0.001f;
                    std::memcpy(d, &f, 4);
                    for (int i = 0; i < 16; ++i) {   // bsums as a quantizer writes them (the sums of 16 values)
                        int s = 0;
                        for (int j = 0; j < 16; ++j) s += (int8_t) d[4 + i * 16 + j];
                        const int16_t s16 = (int16_t) s;
                        std::memcpy(d + 260 + 2 * i, &s16, 2);
                    }
                } else {   // block_q8_1: half d, half s, qs[32]  /  block_q8_0: half d, qs[32]
                    put_half(d, 0.001f + (float) (rnd() % 100) * 0.001f);
                    if (at == 9) put_half(d + 2, 0.01f + (float) (rnd() % 500) * 0.01f);
                }
            }
        }
    }
    return acts;
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!(d <= m)) m = d;   // a NaN counts as a difference rather than hiding one
    }
    return m;
}

constexpr int kRows = 72;   // > kq256_gu_rows' 64-row tile, so a row range crosses a tile boundary

int check(int type, int n, int& cases) {
    if (!layout_ok(type)) {
        std::printf("  FAIL %s (%d): block layout is not the one the kernel decodes\n", tname(type), type);
        return 1;
    }
    const pq::Tr tr = pq::traits(type);
    if (!tr.has_dot() || !cpu::kq256_supported(type)) {
        std::printf("  FAIL %s (%d): no dot in this build\n", tname(type), type);
        return 1;
    }
    size_t rb = 0;
    const std::vector<uint8_t> w = make_weights(type, 2 * kRows, n, rb);   // gate rows, then up rows
    const size_t up_off = (size_t) kRows * rb;
    int bad = 0;
    for (const bool real : {true, false}) {
        const auto acts = make_acts(type, n, 13, real);
        const void* ap[13];
        for (int t = 0; t < 13; ++t) ap[t] = acts[(size_t) t].data();
        for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8, 13}) {
            std::vector<float> got((size_t) nt * kRows), want((size_t) nt * kRows);
            std::vector<float> gugot((size_t) nt * kRows), guwant((size_t) nt * kRows);
            std::vector<float*> gp((size_t) nt), gup((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                gp[(size_t) t] = &got[(size_t) t * kRows];
                gup[(size_t) t] = &gugot[(size_t) t * kRows];
            }
            cpu::kq256_rows(type, w.data(), rb, n, ap, nt, gp.data(), 0, kRows);
            cpu::kq256_gu_rows(type, w.data(), rb, up_off, n, ap, nt, gup.data(), 0, kRows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < kRows; ++r) {   // the one-token dot called once per token, as the pool's fallback does
                    float g = 0.f, u = 0.f;
                    tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                    tr.dot(n, &u, w.data() + up_off + (size_t) r * rb, ap[t]);
                    want[(size_t) t * kRows + r] = g;
                    guwant[(size_t) t * kRows + r] = (g / (1.f + std::exp(-g))) * u;
                }
            const bool rows_same = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
            const bool gu_same = std::memcmp(gugot.data(), guwant.data(), gugot.size() * sizeof(float)) == 0;
            ++cases;
            if (!rows_same || !gu_same) {
                ++bad;
                std::printf("  FAIL %s (%d) n=%d nt=%d%s rows max_abs_diff=%.9g gu max_abs_diff=%.9g\n", tname(type),
                            type, n, nt, real ? " real activations" : " raw bytes",
                            rows_same ? 0.f : max_abs_diff(got.data(), want.data(), got.size()),
                            gu_same ? 0.f : max_abs_diff(gugot.data(), guwant.data(), gugot.size()));
            }
        }
    }
    return bad;
}

constexpr int kThreads = 5;

template <typename Fn>
double median_sweep(int reps, const Fn& fn) {   // us of one full sweep, the median of `reps`
    std::vector<double> t((size_t) reps);
    for (int rep = 0; rep < reps; ++rep) {
        const double t0 = now_s();
        std::vector<std::thread> th;
        th.reserve(kThreads);
        for (int i = 0; i < kThreads; ++i) th.emplace_back([&, i] { fn(i); });
        for (auto& x : th) x.join();
        t[(size_t) rep] = now_s() - t0;
    }
    std::sort(t.begin(), t.end());
    return t[(size_t) (reps / 2)] * 1e6;
}

void bench() {
    const int gu_type = 13, d_type = 14, n_embd = 2048, n_ff = 512;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, n_embd, n_ff, f, err)) {
        std::printf("kq256_parity --bench: SKIP, %s\n", err.c_str());
        return;
    }
    const char* env = std::getenv("STRATA_KQ256");
    const bool kq = env == nullptr || std::atoi(env) != 0;
    std::printf("kq256_parity --bench: %s, STRATA_KQ256=%s (%s)\n", cpu::cpu_name().c_str(), kq ? "on" : "off",
                kq ? "the dispatch takes the AVX-2 multi-token rows from 2 tokens"
                   : "the dispatch keeps the per-token dot at every token count");
    const int per_thread = 64, total = kThreads * per_thread;
    const size_t gb = pq::type_size_of(gu_type), db = pq::type_size_of(d_type);
    const size_t nb_g = f.gu_row / gb, nb_d = f.d_row / db;
    const int dg = d_off_of(gu_type), mg = dmin_off_of(gu_type), dd = d_off_of(d_type), md = dmin_off_of(d_type);
    std::vector<std::vector<uint8_t>> blobs((size_t) total);
    for (int e = 0; e < total; ++e) {
        std::vector<uint8_t>& b = blobs[(size_t) e];
        b.resize(f.bytes);
        size_t i = 0;
        for (; i + 4 <= b.size(); i += 4) {
            const uint32_t v = rnd();
            std::memcpy(&b[i], &v, 4);
        }
        for (; i < b.size(); ++i) b[i] = (uint8_t) rnd();
        for (int r = 0; r < n_ff; ++r)   // the gate rows and the up rows of this blob
            for (size_t k = 0; k < nb_g; ++k) {
                uint8_t* p = &b[(size_t) r * f.gu_row + k * gb];
                put_half(p + dg, scale_mag());
                if (mg >= 0) put_half(p + mg, scale_mag());
                uint8_t* q = &b[f.up_off + (size_t) r * f.gu_row + k * gb];
                put_half(q + dg, scale_mag());
                if (mg >= 0) put_half(q + mg, scale_mag());
            }
        for (int r = 0; r < n_embd; ++r)   // the down rows
            for (size_t k = 0; k < nb_d; ++k) {
                uint8_t* p = &b[f.down_off + (size_t) r * f.d_row + k * db];
                put_half(p + dd, scale_mag());
                if (md >= 0) put_half(p + md, scale_mag());
            }
    }
    std::vector<float> x((size_t) n_embd), h((size_t) n_ff);
    for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
    for (auto& v : h) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
    const double bytes_gu = 2.0 * (double) f.gu_row * n_ff;   // gate + up
    const double bytes_d = (double) f.d_row * n_embd;
    std::printf("  expert: Q5_K (13) gate/up %d -> %d rows, Q6_K (14) down %d -> %d rows; blob %.2f MiB, %d experts a"
                " thread, %d threads, %.0f MiB of distinct blobs (cold DRAM), median of 5 sweeps\n",
                n_embd, n_ff, n_ff, n_embd, (double) f.bytes / 1048576.0, per_thread, kThreads,
                (double) f.bytes * total / 1048576.0);
    for (const int nt : {1, 2, 4, 8}) {
        std::vector<std::vector<uint8_t>> act((size_t) nt, std::vector<uint8_t>(f.act_bytes));
        std::vector<std::vector<uint8_t>> hq((size_t) nt, std::vector<uint8_t>(f.h_bytes));
        std::vector<const void*> ap((size_t) nt), hp((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
            ap[(size_t) t] = act[(size_t) t].data();
            hp[(size_t) t] = hq[(size_t) t].data();
        }
        std::vector<std::vector<float>> ff((size_t) kThreads, std::vector<float>((size_t) nt * n_ff));
        std::vector<std::vector<float>> out((size_t) kThreads, std::vector<float>((size_t) nt * n_embd));
        std::vector<std::vector<float*>> ffp((size_t) kThreads, std::vector<float*>((size_t) nt));
        std::vector<std::vector<float*>> outp((size_t) kThreads, std::vector<float*>((size_t) nt));
        for (int i = 0; i < kThreads; ++i)
            for (int t = 0; t < nt; ++t) {
                ffp[(size_t) i][(size_t) t] = &ff[(size_t) i][(size_t) t * n_ff];
                outp[(size_t) i][(size_t) t] = &out[(size_t) i][(size_t) t * n_embd];
            }
        const double gu_us = median_sweep(5, [&](int i) {
            for (int e = i * per_thread; e < (i + 1) * per_thread; ++e)
                cpu::native_gu_rows(f, blobs[(size_t) e].data(), ap.data(), nt, ffp[(size_t) i].data(), 0, n_ff);
        });
        const double d_us = median_sweep(5, [&](int i) {
            for (int e = i * per_thread; e < (i + 1) * per_thread; ++e)
                cpu::native_down_rows(f, blobs[(size_t) e].data(), hp.data(), nt, outp[(size_t) i].data(), 0, n_embd);
        });
        std::printf("  nt %d: gu %7.3f ms/expert (%9.1f us, %5.1f GB/s)   down %7.3f ms/expert (%9.1f us, %5.1f GB/s)\n",
                    nt, gu_us / per_thread / 1000.0, gu_us / per_thread, bytes_gu * total / (gu_us * 1e-6) / 1e9,
                    d_us / per_thread / 1000.0, d_us / per_thread, bytes_d * total / (d_us * 1e-6) / 1e9);
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) do_bench = do_bench || std::string(argv[i]) == "--bench";
    // kq_avx2.cpp is compiled with -mavx2 -mfma -mf16c: nothing below it may run on a CPU without both
    if (!cpu::cpu_avx2_ok()) {
        std::printf("kq256_parity: SKIP, this CPU (%s) has no AVX2 + FMA + F16C\n", cpu::cpu_name().c_str());
        return 77;
    }
    std::printf("kq256_parity: %s\n", cpu::cpu_name().c_str());
    int cases = 0, bad = 0;
    auto run_type = [&](int type, int n0, int n1, int n2) {
        int tcases = 0, tbad = 0;
        tbad += check(type, n0, tcases);
        tbad += check(type, n1, tcases);
        tbad += check(type, n2, tcases);
        std::printf("%s %s (%d): %d cases, %d differ\n", tbad == 0 ? "PASS" : "FAIL", tname(type), type, tcases, tbad);
        cases += tcases;
        bad += tbad;
    };
    run_type(10, 256, 512, 2048);   // the K-quant gate/up rows (Q8_K activations)
    run_type(11, 256, 512, 2048);
    run_type(12, 256, 512, 2048);
    run_type(13, 256, 512, 2048);
    run_type(14, 256, 512, 2048);
    run_type(6, 32, 96, 512);       // the 32-value formats (Q8_0 / Q8_1 activations)
    run_type(7, 32, 96, 512);
    run_type(8, 32, 96, 512);
    std::printf("kq256_parity: %d cases, %d differ: %s\n", cases, bad, bad == 0 ? "PASS" : "FAIL");
    if (do_bench) bench();
    return bad == 0 ? 0 : 1;
}
