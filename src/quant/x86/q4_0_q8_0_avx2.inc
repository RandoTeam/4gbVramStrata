// src/quant/x86/q4_0_q8_0_avx2.inc - Bit-exact AVX2 opt, x4, and multi-token rows kernels for Q4_0 and Q8_0.
// Included inside namespace strata::quant::avx2 in dot_avx2.cpp. Zero EVEX/ZMM instructions, 0 ULP vs x86_dots.inc.

void dot_q4_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m256i lowMask = _mm256_set1_epi8(0x0f);
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    int ib = 0;

    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
            _mm_prefetch((const char*) &y[ib + 4], _MM_HINT_T0);
        }
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
        const uint32_t hx = (uint32_t) x[ib + 0].d | ((uint32_t) x[ib + 1].d << 16);
        const uint32_t hy = (uint32_t) y[ib + 0].d | ((uint32_t) y[ib + 1].d << 16);
        const __m128 d01 = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int) hx)),
                                      _mm_cvtph_ps(_mm_cvtsi32_si128((int) hy)));
        const __m256 d0 = _mm256_broadcastss_ps(d01);
        const __m256 d1 = _mm256_broadcastss_ps(_mm_shuffle_ps(d01, d01, 0x55));
#else
        const __m256 d0 = _mm256_set1_ps(h2f(x[ib + 0].d) * h2f(y[ib + 0].d));
        const __m256 d1 = _mm256_set1_ps(h2f(x[ib + 1].d) * h2f(y[ib + 1].d));
#endif

        const __m128i raw0 = _mm_loadu_si128((const __m128i*) x[ib + 0].qs);
        const __m128i raw1 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs);
        const __m256i qx0 = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw0, 4), raw0), lowMask), off);
        const __m256i qx1 = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw1, 4), raw1), lowMask), off);

        const __m256i qy0 = _mm256_loadu_si256((const __m256i*) y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i*) y[ib + 1].qs);

        const __m256i p16_0 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx0, qx0), _mm256_sign_epi8(qy0, qx0));
        const __m256i p16_1 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx1, qx1), _mm256_sign_epi8(qy1, qx1));
        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16_0));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16_1));

        acc = _mm256_fmadd_ps(d0, q0, acc);
        acc = _mm256_fmadd_ps(d1, q1, acc);
    }
    for (; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(h2f(x[ib].d) * h2f(y[ib].d));
        const __m128i raw = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m256i qx = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask), off);
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc);
    }
    *s = hsum_float_8(acc);
}

void dot_q4_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_q4_0* STRATA_RESTRICT r0 = (const block_q4_0*) (wb + 0 * row_bytes);
    const block_q4_0* STRATA_RESTRICT r1 = (const block_q4_0*) (wb + 1 * row_bytes);
    const block_q4_0* STRATA_RESTRICT r2 = (const block_q4_0*) (wb + 2 * row_bytes);
    const block_q4_0* STRATA_RESTRICT r3 = (const block_q4_0*) (wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m256i lowMask = _mm256_set1_epi8(0x0f);
    const __m256i eights = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        // Unsigned q4 identity (real Q8_0 activations are in [-127, 127]): maddubs(q4, qy) - maddubs(8, qy).
        // Hoists activation s16 once across all 4 weight rows and keeps live YMM pressure <= 13 registers.
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256i s16 = _mm256_maddubs_epi16(eights, qy);
#if (defined(__F16C__) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        const uint64_t hd4 = (uint64_t) r0[ib].d | ((uint64_t) r1[ib].d << 16) |
                             ((uint64_t) r2[ib].d << 32) | ((uint64_t) r3[ib].d << 48);
        const __m128 d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi64_si128((long long) hd4)),
                                     _mm_set1_ps(h2f(y[ib].d)));
        auto step_row = [&](const block_q4_0& bx, const __m128 di, __m256& acc) {
            const __m128i raw = _mm_loadu_si128((const __m128i*) bx.qs);
            const __m256i q4 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask);
            const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q4, qy), s16);
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(di),
                                  _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc);
        };
        step_row(r0[ib], d4, acc0);
        step_row(r1[ib], _mm_shuffle_ps(d4, d4, 0x55), acc1);
        step_row(r2[ib], _mm_shuffle_ps(d4, d4, 0xaa), acc2);
        step_row(r3[ib], _mm_shuffle_ps(d4, d4, 0xff), acc3);
#else
        const float dy = h2f(y[ib].d);
        auto step_row = [&](const block_q4_0& bx, __m256& acc) {
            const __m128i raw = _mm_loadu_si128((const __m128i*) bx.qs);
            const __m256i q4 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask);
            const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q4, qy), s16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(bx.d) * dy),
                                  _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc);
        };
        step_row(r0[ib], acc0);
        step_row(r1[ib], acc1);
        step_row(r2[ib], acc2);
        step_row(r3[ib], acc3);
#endif
    }
    out[0] = hsum_float_8(acc0);
    out[1] = hsum_float_8(acc1);
    out[2] = hsum_float_8(acc2);
    out[3] = hsum_float_8(acc3);
}

template <int R>
void rows_q4_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q4_0* STRATA_RESTRICT x = (const block_q4_0*) vx;
    const block_q8_0* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_0*) vy[r];

    const __m256i lowMask = _mm256_set1_epi8(0x0f);
    const __m256i off = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
        const float dx = h2f(x[ib].d);
        const __m128i raw = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m256i qx = _mm256_sub_epi8(_mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask), off);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
#if (defined(__F16C__) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        const __m128 vdx = _mm_set1_ps(dx);
        auto pack4 = [&](int base) {
            uint64_t h = 0;
            for (int k = 0; k < 4 && base + k < R; ++k) h |= (uint64_t) y[base + k][ib].d << (16 * k);
            return _mm_mul_ps(vdx, _mm_cvtph_ps(_mm_cvtsi64_si128((long long) h)));
        };
        const __m128 dlo = pack4(0);
        __m128 dhi = _mm_setzero_ps();
        if constexpr (R > 4) dhi = pack4(4);
        for (int r = 0; r < R; ++r) {
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i p16 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
            const __m128 dv = r < 4 ? dlo : dhi;
            __m256 df;
            switch (r & 3) {
            case 0: df = _mm256_broadcastss_ps(dv); break;
            case 1: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0x55)); break;
            case 2: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0xaa)); break;
            default: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0xff)); break;
            }
            acc[r] = _mm256_fmadd_ps(df, _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc[r]);
        }
#else
        for (int r = 0; r < R; ++r) {
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i p16 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * h2f(y[r][ib].d)),
                                     _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc[r]);
        }
#endif
    }
    for (int r = 0; r < R; ++r) s[r] = hsum_float_8(acc[r]);
}

template <int R>
void rows_q8_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q8_0* STRATA_RESTRICT x = (const block_q8_0*) vx;
    const block_q8_0* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_0*) vy[r];

    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
        const float dx = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int r = 0; r < R; ++r) {
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i p16 = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(qy, qx));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx * h2f(y[r][ib].d)),
                                     _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, p16)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = hsum_float_8(acc[r]);
}

namespace q4_0_detail {

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

struct alignas(32) TokBlk {
    __m256i qy;
    __m256i s32;
};
static_assert(sizeof(TokBlk) == 64);

struct alignas(32) TokDy {
    float v[kMaxT];
};

inline void prep_one_row(const block_q8_0* y, int nb, void* out) {
    TokBlk* tb = (TokBlk*) out;
    float* dy = (float*) ((uint8_t*) out + (size_t) nb * sizeof(TokBlk));
    const __m256i eights = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const __m256i s32 = _mm256_madd_epi16(ones, _mm256_maddubs_epi16(eights, qy));
        _mm256_storeu_si256(&tb[ib].qy, qy);
        _mm256_storeu_si256(&tb[ib].s32, s32);
        dy[ib] = h2f(y[ib].d);
    }
}

inline TokBlk* tok_buf() {
    alignas(32) static thread_local TokBlk buf[kMaxT * (kMaxN / QK8_0)];
    return buf;
}

inline TokDy* dy_buf() {
    alignas(32) static thread_local TokDy buf[kMaxN / QK8_0];
    return buf;
}

// Pre-unpack activation qs and hoisted 8*qy pair-sums once per task ([r0, r1)), eliminating per-row vpsignb and y.d F16C.
template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb, TokDy* dy) {
    const __m256i eights = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int ib = 0; ib < nb; ++ib) {
        for (int t = 0; t < NT; ++t) {
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
            TokBlk& dst = tb[(size_t) ib * NT + t];
            dst.qy = qy;
            dst.s32 = _mm256_madd_epi16(ones, _mm256_maddubs_epi16(eights, qy));
            dy[ib].v[t] = h2f(y[t][ib].d);
        }
        for (int t = NT; t < kMaxT; ++t) dy[ib].v[t] = 0.0f;
    }
}

template <int R, int NT>
inline void rows_dot(const block_q4_0* const* w, int nb, const TokBlk* tb, const TokDy* dy, float (*res)[kMaxT]) {
    const __m256i lowMask = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const TokBlk* tk = tb + (size_t) ib * NT;
        const __m128 dylo = _mm_loadu_ps(&dy[ib].v[0]);
        __m128 dyhi = _mm_setzero_ps();
        if constexpr (NT > 4) dyhi = _mm_loadu_ps(&dy[ib].v[4]);

        for (int k = 0; k < R; ++k) {
            if (ib + 6 < nb) _mm_prefetch((const char*) &w[k][ib + 6], _MM_HINT_T0);
            const __m128i raw = _mm_loadu_si128((const __m128i*) w[k][ib].qs);
            const __m256i q4 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask);
            const __m128 dw = _mm_set1_ps(h2f(w[k][ib].d));
            const __m128 dlo = _mm_mul_ps(dw, dylo);
            __m128 dhi = _mm_setzero_ps();
            if constexpr (NT > 4) dhi = _mm_mul_ps(dw, dyhi);

            for (int t = 0; t < NT; ++t) {
                const __m256i p16 = _mm256_maddubs_epi16(q4, tk[t].qy);
                const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(ones, p16), tk[t].s32);
                const __m128 dv = t < 4 ? dlo : dhi;
                __m256 df;
                switch (t & 3) {
                case 0: df = _mm256_broadcastss_ps(dv); break;
                case 1: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0x55)); break;
                case 2: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0xaa)); break;
                default: df = _mm256_broadcastss_ps(_mm_shuffle_ps(dv, dv, 0xff)); break;
                }
                acc[k][t] = _mm256_fmadd_ps(df, _mm256_cvtepi32_ps(p32), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum_float_8(acc[k][t]);
}

template <int R, int NT>
inline void rows_dot_prepped(const block_q4_0* const* w, int nb, const uint8_t* const* prepped,
                             float (*res)[kMaxT]) {
    const __m256i lowMask = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    const TokBlk* tb[NT];
    const float* dy[NT];
    for (int t = 0; t < NT; ++t) {
        tb[t] = (const TokBlk*) prepped[t];
        dy[t] = (const float*) (prepped[t] + (size_t) nb * sizeof(TokBlk));
    }
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        for (int k = 0; k < R; ++k) {
            if (ib + 6 < nb) _mm_prefetch((const char*) &w[k][ib + 6], _MM_HINT_T0);
            const __m128i raw = _mm_loadu_si128((const __m128i*) w[k][ib].qs);
            const __m256i q4 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), lowMask);
            const float dw = h2f(w[k][ib].d);
            for (int t = 0; t < NT; ++t) {
                const __m256i qy = _mm256_loadu_si256(&tb[t][ib].qy);
                const __m256i s32 = _mm256_loadu_si256(&tb[t][ib].s32);
                const __m256i p16 = _mm256_maddubs_epi16(q4, qy);
                const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(ones, p16), s32);
                const __m256 df = _mm256_set1_ps(dw * dy[t][ib]);
                acc[k][t] = _mm256_fmadd_ps(df, _mm256_cvtepi32_ps(p32), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum_float_8(acc[k][t]);
}

template <int NT>
void gu_rows_nt(const uint8_t* gate, size_t g_row, const uint8_t* up, size_t u_row, int n,
                const void* const* act, float* g_out, float* u_out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK8_0;
    TokBlk* tb = tok_buf();
    TokDy* dy = dy_buf();
    prep_tokens<NT>(y, nb, tb, dy);
    const size_t nr = (size_t) (r1 - r0);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_q4_0* w[2] = {(const block_q4_0*) (gate + (size_t) r * g_row),
                                  (const block_q4_0*) (up + (size_t) r * u_row)};
        if constexpr (NT <= 2) {
            rows_dot<2, NT>(w, nb, tb, dy, res);
        } else {
            rows_dot<1, NT>(&w[0], nb, tb, dy, &res[0]);
            rows_dot<1, NT>(&w[1], nb, tb, dy, &res[1]);
        }
        const size_t dr = (size_t) (r - r0);
        for (int t = 0; t < NT; ++t) {
            g_out[(size_t) t * nr + dr] = res[0][t];
            u_out[(size_t) t * nr + dr] = res[1][t];
        }
    }
}

template <int NT>
void gu_rows_prepped_nt(const uint8_t* gate, size_t g_row, const uint8_t* up, size_t u_row, int n,
                        const uint8_t* const* pr, float* g_out, float* u_out, int r0, int r1) {
    const int nb = n / QK8_0;
    const size_t nr = (size_t) (r1 - r0);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_q4_0* w[2] = {(const block_q4_0*) (gate + (size_t) r * g_row),
                                  (const block_q4_0*) (up + (size_t) r * u_row)};
        if constexpr (NT <= 2) {
            rows_dot_prepped<2, NT>(w, nb, pr, res);
        } else {
            rows_dot_prepped<1, NT>(&w[0], nb, pr, &res[0]);
            rows_dot_prepped<1, NT>(&w[1], nb, pr, &res[1]);
        }
        const size_t dr = (size_t) (r - r0);
        for (int t = 0; t < NT; ++t) {
            g_out[(size_t) t * nr + dr] = res[0][t];
            u_out[(size_t) t * nr + dr] = res[1][t];
        }
    }
}

template <int NT>
void down_rows_nt(const uint8_t* down, size_t d_row, int n, const void* const* act, float* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK8_0;
    TokBlk* tb = tok_buf();
    TokDy* dy = dy_buf();
    prep_tokens<NT>(y, nb, tb, dy);
    const size_t nr = (size_t) (r1 - r0);
    float res[2][kMaxT];
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 2 <= r1; r += 2) {
            const block_q4_0* w[2] = {(const block_q4_0*) (down + (size_t) r * d_row),
                                      (const block_q4_0*) (down + (size_t) (r + 1) * d_row)};
            rows_dot<2, NT>(w, nb, tb, dy, res);
            const size_t dr = (size_t) (r - r0);
            for (int t = 0; t < NT; ++t) {
                out[(size_t) t * nr + dr + 0] = res[0][t];
                out[(size_t) t * nr + dr + 1] = res[1][t];
            }
        }
    }
    for (; r < r1; ++r) {
        const block_q4_0* w[1] = {(const block_q4_0*) (down + (size_t) r * d_row)};
        rows_dot<1, NT>(w, nb, tb, dy, res);
        const size_t dr = (size_t) (r - r0);
        for (int t = 0; t < NT; ++t) out[(size_t) t * nr + dr] = res[0][t];
    }
}

template <int NT>
void down_rows_prepped_nt(const uint8_t* down, size_t d_row, int n, const void* const* prepped,
                          float* const* out_ptrs, int r0, int r1) {
    const uint8_t* pr[NT];
    for (int t = 0; t < NT; ++t) pr[t] = (const uint8_t*) prepped[t];
    const int nb = n / QK8_0;
    float res[2][kMaxT];
    int r = r0;
    if constexpr (NT <= 2) {
        for (; r + 2 <= r1; r += 2) {
            const block_q4_0* w[2] = {(const block_q4_0*) (down + (size_t) r * d_row),
                                      (const block_q4_0*) (down + (size_t) (r + 1) * d_row)};
            rows_dot_prepped<2, NT>(w, nb, pr, res);
            const size_t dr = (size_t) (r - r0);
            for (int t = 0; t < NT; ++t) {
                out_ptrs[t][dr + 0] = res[0][t];
                out_ptrs[t][dr + 1] = res[1][t];
            }
        }
    }
    for (; r < r1; ++r) {
        const block_q4_0* w[1] = {(const block_q4_0*) (down + (size_t) r * d_row)};
        rows_dot_prepped<1, NT>(w, nb, pr, res);
        const size_t dr = (size_t) (r - r0);
        for (int t = 0; t < NT; ++t) out_ptrs[t][dr] = res[0][t];
    }
}

}  // namespace q4_0_detail
