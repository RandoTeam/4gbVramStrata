// src/fourgbvram/kv_k8v5.cuh - CUDA WHT256 Hadamard transform and asymmetric Q5_1 V-cache primitives (--kv k8v5).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::fourgbvram {

struct block_q5_1_kv {
    __half d;
    __half m;
    uint32_t qh;
    uint8_t qs[16];
};
static_assert(sizeof(block_q5_1_kv) == 24, "block_q5_1_kv must be 24 bytes per 32 values");

__global__ void wht256_rows_kernel(float* __restrict__ x, int n_chunks) {
    const int c = blockIdx.x;
    if (c >= n_chunks) return;
    const int lane = threadIdx.x;
    float* xp = x + (size_t) c * 256 + lane * 8;
    float v[8];
    if ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0) {
        const float4 a4 = *reinterpret_cast<const float4*>(xp);
        const float4 b4 = *reinterpret_cast<const float4*>(xp + 4);
        v[0] = a4.x;
        v[1] = a4.y;
        v[2] = a4.z;
        v[3] = a4.w;
        v[4] = b4.x;
        v[5] = b4.y;
        v[6] = b4.z;
        v[7] = b4.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = xp[i];
    }

#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = v[i + j], b = v[i + j + 2];
            v[i + j] = a + b;
            v[i + j + 2] = a - b;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = other + sign * v[i];
        }
    }

    constexpr float kInv16 = 1.0f / 16.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kInv16;

    if ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0) {
        *reinterpret_cast<float4*>(xp) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(xp + 4) = make_float4(v[4], v[5], v[6], v[7]);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) xp[i] = v[i];
    }
}

__device__ __forceinline__ void store_q5_1_block(const float* __restrict__ src32, block_q5_1_kv* dst, int lane) {
    const float v = src32[lane];
    float mn = v, mx = v;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, m));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
    }
    const __half mh = __float2half(mn);
    const float mn_q = __half2float(mh);
    const float df = fmaxf(0.0f, mx - mn_q) * (1.0f / 31.0f);
    const __half dh = __float2half(df);
    const float df_q = __half2float(dh);
    const float inv_d = df_q > 0.0f ? 1.0f / df_q : 0.0f;
    int q = __float2int_rn((v - mn_q) * inv_d);
    q = q < 0 ? 0 : (q > 31 ? 31 : q);
    const unsigned qh_bits = __ballot_sync(0xffffffffu, (q & 16) != 0);
    const int ql_hi = __shfl_down_sync(0xffffffffu, q & 0x0f, 16);
    if (lane < 16) dst->qs[lane] = (uint8_t) ((q & 0x0f) | (ql_hi << 4));
    if (lane == 0) {
        dst->d = dh;
        dst->m = mh;
        dst->qh = (uint32_t) qh_bits;
    }
}

__global__ void store_q5_1_kernel(const float* __restrict__ x, block_q5_1_kv* __restrict__ cache, int per_row,
                                  int64_t pos, int rows) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + warp;
    const size_t total = (size_t) rows * (size_t) per_row;
    if (b >= total) return;
    const size_t row = b / (size_t) per_row;
    const size_t blk = b % (size_t) per_row;
    store_q5_1_block(x + b * 32, cache + (size_t) (pos + (int64_t) row) * (size_t) per_row + blk, lane);
}

__global__ void store_q5_1_at_kernel(const float* __restrict__ x, block_q5_1_kv* __restrict__ cache, int per_row,
                                     int rows, const long long* __restrict__ at, int ring) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + warp;
    const size_t total = (size_t) rows * (size_t) per_row;
    if (b >= total) return;
    const size_t row = b / (size_t) per_row;
    const size_t blk = b % (size_t) per_row;
    long long p = at[2 * row];
    if (ring > 0) p %= ring;
    store_q5_1_block(x + b * 32, cache + (size_t) p * (size_t) per_row + blk, lane);
}

__global__ void dequant_q5_1_to_f16_kernel(const block_q5_1_kv* __restrict__ src, __half* __restrict__ dst,
                                           int64_t n_blocks) {
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + warp;
    if (b >= n_blocks) return;
    const block_q5_1_kv blk = src[b];
    const float d = __half2float(blk.d);
    const float m = __half2float(blk.m);
    const uint8_t qbyte = blk.qs[lane & 15];
    const int q4 = (lane < 16) ? (qbyte & 0x0f) : (qbyte >> 4);
    const int q5 = q4 | (((blk.qh >> lane) & 1u) << 4);
    dst[(size_t) b * 32 + lane] = __float2half(m + d * (float) q5);
}

template <int N, int VD, int VS>
__device__ __forceinline__ void attn_values_q5_1(const float* __restrict__ w, const block_q5_1_kv* __restrict__ vb,
                                                 size_t row_b, size_t head_b, long long row, int ring, int d,
                                                 int span, float* sums) {
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) acc[i] = 0.0f;
    const int in = d & 31, qs_idx = in & 15;
    const block_q5_1_kv* bp = vb + (size_t) row * row_b + head_b + (d >> 5);
    for (int j = threadIdx.x / VD; j < span; j += VS) {
        const block_q5_1_kv b = *bp;
        const uint8_t qbyte = b.qs[qs_idx];
        const int q4 = (in < 16) ? (qbyte & 0x0f) : (qbyte >> 4);
        const int q5 = q4 | (((b.qh >> in) & 1u) << 4);
        const float x = __half2float(b.m) + __half2float(b.d) * (float) q5;
        const float weight = w[j];
#pragma unroll
        for (int i = 0; i < N; ++i) acc[i] += __shfl_sync(0xffffffffu, weight, i) * x;
        bp += VS * row_b;
        row += VS;
        if (ring > 0 && row >= ring) row -= ring, bp -= (size_t) ring * row_b;
    }
#pragma unroll
    for (int i = 0; i < N; ++i) sums[i] = acc[i];
}

template <int N, int VD, int VS>
__device__ __forceinline__ void attn_values_for_q5_1(int n, const float* __restrict__ w,
                                                     const block_q5_1_kv* __restrict__ vb, size_t row_b,
                                                     size_t head_b, long long row, int ring, int d, int span,
                                                     float* sums) {
    if constexpr (N > 1)
        if (n <= N / 2)
            return attn_values_for_q5_1<N / 2, VD, VS>(n, w, vb, row_b, head_b, row, ring, d, span, sums);
    attn_values_q5_1<N, VD, VS>(w, vb, row_b, head_b, row, ring, d, span, sums);
}

}  // namespace strata::fourgbvram
