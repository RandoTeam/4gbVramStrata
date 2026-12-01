// src/fourgbvram/kv_k8v5_test.cu - CUDA WHT256 + Q8_0 K / Q5_1 V KV cache verification (--kv k8v5).
#include "strata/fourgbvram/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::fourgbvram;

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

float h2f(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

uint16_t f2h(float v) {
    __half h = __float2half(v);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "cosine_sim size match");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

std::vector<float> make_outlier_data(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.7f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = norm(rng);
        // Inject structured channel outliers every 64 elements to stress quantization before WHT256.
        if ((i % 64) == 7) x *= 18.0f;
        v[i] = x;
    }
    return v;
}

void test_wht256_involution_and_dot() {
    constexpr int n_vec = 16;
    const size_t n = (size_t) n_vec * 256;
    std::vector<float> q0 = make_outlier_data(n, 101);
    std::vector<float> k0 = make_outlier_data(n, 202);
    float* dq = dalloc<float>(n);
    float* dk = dalloc<float>(n);
    ck(cudaMemcpy(dq, q0.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy q");
    ck(cudaMemcpy(dk, k0.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy k");

    wht256_rows(dq, n_vec, nullptr);
    wht256_rows(dk, n_vec, nullptr);
    std::vector<float> hq(n), hk(n);
    ck(cudaMemcpy(hq.data(), dq, n * sizeof(float), cudaMemcpyDeviceToHost), "read Hq");
    ck(cudaMemcpy(hk.data(), dk, n * sizeof(float), cudaMemcpyDeviceToHost), "read Hk");

    // Inner product invariance: (Hq).(Hk) == q.k for every 256-float chunk.
    double max_rel_dot_err = 0.0;
    for (int c = 0; c < n_vec; ++c) {
        double ref_dot = 0.0, rot_dot = 0.0, norm_sq = 0.0;
        for (int i = 0; i < 256; ++i) {
            const size_t idx = (size_t) c * 256 + i;
            ref_dot += (double) q0[idx] * k0[idx];
            rot_dot += (double) hq[idx] * hk[idx];
            norm_sq += (double) q0[idx] * q0[idx] + (double) k0[idx] * k0[idx];
        }
        const double scale = std::max(1.0, std::sqrt(norm_sq));
        max_rel_dot_err = std::max(max_rel_dot_err, std::abs(rot_dot - ref_dot) / scale);
    }
    check(max_rel_dot_err < 1e-4, "wht256 dot product invariance");

    // Involution: H(H(x)) == x.
    wht256_rows(dq, n_vec, nullptr);
    std::vector<float> q2(n);
    ck(cudaMemcpy(q2.data(), dq, n * sizeof(float), cudaMemcpyDeviceToHost), "read HHq");
    float max_inv_err = 0.0f;
    for (size_t i = 0; i < n; ++i) max_inv_err = std::max(max_inv_err, std::fabs(q2[i] - q0[i]));
    std::printf("[kv_k8v5] wht256 max_inv_err=%.2e max_rel_dot_err=%.2e\n", max_inv_err, max_rel_dot_err);
    check(max_inv_err < 1e-5f, "wht256 involution H(H(x)) == x");

    cudaFree(dq);
    cudaFree(dk);
}

void test_store_and_dequant_q5_1() {
    constexpr int kv_heads = 2, dim = 256, rows = 9;
    const size_t row_elems = (size_t) kv_heads * dim;
    const size_t n = row_elems * rows;
    const size_t row_blks = (size_t) kv_heads * (dim / 32);
    const size_t total_blks = row_blks * rows;

    std::vector<float> src = make_outlier_data(n, 303);
    float* dx = dalloc<float>(n);
    ck(cudaMemcpy(dx, src.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy src");
    wht256_rows(dx, (int) (n / 256), nullptr);
    std::vector<float> rot(n);
    ck(cudaMemcpy(rot.data(), dx, n * sizeof(float), cudaMemcpyDeviceToHost), "read rot");

    void* cache = dalloc<uint8_t>(total_blks * kQ5_1BlockBytes);
    uint16_t* deq = dalloc<uint16_t>(n);
    store_q5_1(dx, cache, kv_heads, dim, 0, rows, nullptr);
    dequant_q5_1_to_f16(cache, deq, (int64_t) total_blks, nullptr);

    std::vector<uint16_t> hdeq(n);
    ck(cudaMemcpy(hdeq.data(), deq, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read deq");
    std::vector<float> fdeq(n);
    for (size_t i = 0; i < n; ++i) fdeq[i] = h2f(hdeq[i]);
    const double cos = cosine_sim(rot, fdeq);
    std::printf("[kv_k8v5] q5_1 store+dequant cosine=%.6f\n", cos);
    check(cos > 0.9994, "q5_1 dequant cosine");

    // Verify store_q5_1_at with ring wrapping matches store_q5_1 row-for-row.
    constexpr int ring = 5;
    void* cache_ring = dalloc<uint8_t>((size_t) ring * row_blks * kQ5_1BlockBytes);
    long long* at = dalloc<long long>(2 * rows);
    std::vector<long long> hat(2 * rows);
    for (int r = 0; r < rows; ++r) {
        hat[2 * r] = 10 + r;
        hat[2 * r + 1] = 10 + r;
    }
    ck(cudaMemcpy(at, hat.data(), 2 * rows * sizeof(long long), cudaMemcpyHostToDevice), "copy at");
    store_q5_1_at(dx + 5 * row_elems, cache_ring, kv_heads, dim, 4, at + 2 * 5, ring, nullptr);   // rows 5..8 -> pos 15..18 -> slots 0,1,2,3
    uint16_t* deq_ring = dalloc<uint16_t>((size_t) ring * row_elems);
    dequant_q5_1_to_f16(cache_ring, deq_ring, (int64_t) ring * row_blks, nullptr);
    std::vector<uint16_t> hring((size_t) ring * row_elems);
    ck(cudaMemcpy(hring.data(), deq_ring, hring.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read deq_ring");
    for (int i = 0; i < 4; ++i) {
        const long long slot = (15 + i) % ring;
        const size_t ref_off = (size_t) (5 + i) * row_elems;
        const size_t got_off = (size_t) slot * row_elems;
        for (size_t j = 0; j < row_elems; ++j)
            check(hring[got_off + j] == hdeq[ref_off + j], "store_q5_1_at ring wrap exact match");
    }

    cudaFree(dx);
    cudaFree(cache);
    cudaFree(deq);
    cudaFree(cache_ring);
    cudaFree(at);
    cudaFree(deq_ring);
}

void test_attend_roundtrip(cublasHandle_t blas, int dim, int n_head, int n_kv, int keys, int rows, int ring,
                           bool batch_path) {
    const int cache_rows = ring > 0 ? ring : keys;
    const size_t q_elems = (size_t) rows * n_head * dim;
    const size_t kv_elems = (size_t) keys * n_kv * dim;
    const size_t cache_elems = (size_t) cache_rows * n_kv * dim;
    const int64_t pos = keys - rows;
    const float scale = 1.0f / std::sqrt((float) dim);

    std::vector<float> hq = make_outlier_data(q_elems, 400 + dim + rows);
    std::vector<float> hk = make_outlier_data(kv_elems, 500 + dim + keys);
    std::vector<float> hv = make_outlier_data(kv_elems, 600 + dim + keys);
    std::vector<uint16_t> hkf16(cache_elems), hvf16(cache_elems);
    for (int t = 0; t < keys; ++t) {
        const int slot = ring > 0 ? (t % ring) : t;
        for (int i = 0; i < n_kv * dim; ++i) {
            hkf16[(size_t) slot * n_kv * dim + i] = f2h(hk[(size_t) t * n_kv * dim + i]);
            hvf16[(size_t) slot * n_kv * dim + i] = f2h(hv[(size_t) t * n_kv * dim + i]);
        }
    }

    float *dq_ref = dalloc<float>(q_elems), *dq_rot = dalloc<float>(q_elems);
    float *dk = dalloc<float>(kv_elems), *dv = dalloc<float>(kv_elems);
    uint16_t *dk16 = dalloc<uint16_t>(cache_elems), *dv16 = dalloc<uint16_t>(cache_elems);
    float *dout_ref = dalloc<float>(q_elems), *dout_rot = dalloc<float>(q_elems);
    float* dscore = dalloc<float>((size_t) rows * n_head * std::max(keys, 64));

    ck(cudaMemcpy(dq_ref, hq.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice), "dq_ref");
    ck(cudaMemcpy(dq_rot, hq.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice), "dq_rot");
    ck(cudaMemcpy(dk, hk.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice), "dk");
    ck(cudaMemcpy(dv, hv.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice), "dv");
    ck(cudaMemcpy(dk16, hkf16.data(), cache_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "dk16");
    ck(cudaMemcpy(dv16, hvf16.data(), cache_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "dv16");

    const size_t k_blks_row = (size_t) n_kv * (dim / 32);
    const size_t k_q8_elems = (size_t) cache_rows * n_kv * dim;
    const size_t k_q8_blks = (size_t) cache_rows * k_blks_row;
    int8_t* kc = dalloc<int8_t>(k_q8_elems);
    uint16_t* kd = dalloc<uint16_t>(k_q8_blks);
    int8_t* q8c = dalloc<int8_t>(q_elems);
    uint16_t* q8d = dalloc<uint16_t>(q_elems / 32);
    void* vq5 = dalloc<uint8_t>(k_q8_blks * kQ5_1BlockBytes);

    wht256_rows(dq_rot, (int) (q_elems / 256), nullptr);
    wht256_rows(dk, (int) (kv_elems / 256), nullptr);
    wht256_rows(dv, (int) (kv_elems / 256), nullptr);
    for (int t = 0; t < keys; ++t) {
        const int slot = ring > 0 ? (t % ring) : t;
        store_int8(dk + (size_t) t * n_kv * dim, kc, kd, n_kv, dim, slot, 1, nullptr);
        store_q5_1(dv + (size_t) t * n_kv * dim, vq5, n_kv, dim, slot, 1, nullptr);
    }

    const int window = ring > 0 ? ring - rows : 0;
    attend(dq_ref, dk16, dv16, pos, rows, dscore, rows, dout_ref, dim, n_head, n_kv, scale, nullptr, window, ring);

    if (batch_path) {
        const size_t work_halves = (size_t) keys * n_kv * dim;
        uint16_t* q8w = dalloc<uint16_t>(2 * work_halves);
        float* awork = dalloc<float>((size_t) rows * n_head * dim * 2 + 4 * (size_t) rows * n_head + 16);
        attend_batch(blas, dq_rot, nullptr, nullptr, pos, rows, dscore, (size_t) rows * n_head * std::max(keys, 64),
                     awork, dout_rot, dim, n_head, n_kv, scale, nullptr, window, ring, false, Kvq8{kc, kd, 0},
                     Kvq8{}, q8w, q8w + work_halves, work_halves, nullptr, nullptr, nullptr, vq5);
        cudaFree(q8w);
        cudaFree(awork);
    } else {
        attend_k8v5(dq_rot, KvInt8{q8c, q8d}, KvInt8{kc, kd}, vq5, pos, rows, dscore, rows, dout_rot, dim, n_head,
                    n_kv, scale, nullptr, window, ring);
    }
    wht256_rows(dout_rot, (int) (q_elems / 256), nullptr);

    std::vector<float> ref(q_elems), got(q_elems);
    ck(cudaMemcpy(ref.data(), dout_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "read ref");
    ck(cudaMemcpy(got.data(), dout_rot, q_elems * sizeof(float), cudaMemcpyDeviceToHost), "read got");
    const double cos = cosine_sim(ref, got);
    std::printf("[kv_k8v5] dim=%d n_head=%d n_kv=%d keys=%d rows=%d ring=%d %s cosine=%.6f\n", dim, n_head, n_kv,
                keys, rows, ring, batch_path ? "batch" : "k8v5", cos);
    check(cos > 0.999, "attend_k8v5 roundtrip cosine > 0.999");

    cudaFree(dq_ref);
    cudaFree(dq_rot);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dk16);
    cudaFree(dv16);
    cudaFree(dout_ref);
    cudaFree(dout_rot);
    cudaFree(dscore);
    cudaFree(kc);
    cudaFree(kd);
    cudaFree(q8c);
    cudaFree(q8d);
    cudaFree(vq5);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return 77;
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 77;

    test_wht256_involution_and_dot();
    test_store_and_dequant_q5_1();

    for (int dim : {256, 512}) {
        test_attend_roundtrip(blas, dim, 16, 2, 64, 1, 0, false);
        test_attend_roundtrip(blas, dim, 16, 2, 512, 1, 0, false);
        test_attend_roundtrip(blas, dim, 16, 2, 512, 8, 0, false);
        test_attend_roundtrip(blas, dim, 16, 2, 512, 1, 256, false);
        test_attend_roundtrip(blas, dim, 16, 2, 512, 64, 0, true);
    }

    cublasDestroy(blas);
    std::printf("[kv_k8v5] %d checks PASS\n", checks);
    return 0;
}
