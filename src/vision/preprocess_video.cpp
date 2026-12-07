// Video's deterministic image sizing and bicubic resize, shared with the vision preprocessing API.
#include "strata/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::vision {

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens <= 0) return {0, 0};
    const int64_t f = (int64_t)g.patch * g.merge;
    const int64_t min_px = (int64_t)std::max(0, g.min_tokens) * f * f;
    const int64_t max_px = (int64_t)g.max_tokens * f * f;
    auto round_f = [f](double x) { return (int64_t)std::nearbyint(x / (double)f) * f; };
    auto ceil_f = [f](double x) { return (int64_t)std::ceil(x / (double)f) * f; };
    auto floor_f = [f](double x) { return (int64_t)std::floor(x / (double)f) * f; };
    int64_t wb = round_f((double)w), hb = round_f((double)h);
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double)h * (double)w / (double)max_px);
        hb = std::max(f, floor_f((double)h / beta));
        wb = std::max(f, floor_f((double)w / beta));
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double)min_px / ((double)h * (double)w));
        hb = ceil_f((double)h * beta);
        wb = ceil_f((double)w * beta);
    }
    hb = std::max(f, hb);
    wb = std::max(f, wb);
    while ((hb / f) * (wb / f) > g.max_tokens) {
        if (hb == f && wb == f) break;
        if (hb == f) wb = std::max(f, (int64_t)g.max_tokens * f);
        else if (wb == f) hb = std::max(f, (int64_t)g.max_tokens * f);
        else {
            const double beta = std::sqrt((double)hb * (double)wb / (double)max_px);
            const int64_t h2 = std::max(f, floor_f((double)hb / beta));
            const int64_t w2 = std::max(f, floor_f((double)wb / beta));
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f;
                else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int)wb, (int)hb};
}

namespace {

struct Taps {
    int ksize = 0;
    std::vector<int> start, count;
    std::vector<int32_t> weights;
};

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

Taps make_taps(int in, int out) {
    constexpr int kBits = 22;
    const double scale = (double)in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    Taps taps;
    taps.ksize = (int)std::ceil(support) * 2 + 1;
    taps.start.resize(out);
    taps.count.resize(out);
    taps.weights.assign((size_t)out * taps.ksize, 0);
    std::vector<double> tmp((size_t)taps.ksize);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5);
        int hi = (int)(center + support + 0.5);
        lo = std::max(lo, 0);
        hi = std::min(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[(size_t)i] = cubic((i + lo - center + 0.5) * ss);
            sum += tmp[(size_t)i];
        }
        for (int i = 0; i < hi; ++i) {
            const double value = sum != 0.0 ? tmp[(size_t)i] / sum : tmp[(size_t)i];
            const double scaled = value * (double)(1 << kBits);
            taps.weights[(size_t)o * taps.ksize + i] = (int32_t)(scaled + (value < 0 ? -0.5 : 0.5));
        }
        taps.start[(size_t)o] = lo;
        taps.count[(size_t)o] = hi;
    }
    return taps;
}

uint8_t clip8(int value) { return (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value); }

std::vector<uint8_t> resample_x(const uint8_t* src, int iw, int ih, int ow, const Taps& taps) {
    constexpr int kBits = 22;
    std::vector<uint8_t> dst((size_t)ow * ih * 3);
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t)y * iw * 3;
        uint8_t* d = dst.data() + (size_t)y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &taps.weights[(size_t)x * taps.ksize];
            const uint8_t* p = row + (size_t)taps.start[(size_t)x] * 3;
            int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < taps.count[(size_t)x]; ++i, p += 3) {
                s0 += p[0] * k[i];
                s1 += p[1] * k[i];
                s2 += p[2] * k[i];
            }
            d[x * 3] = clip8(s0 >> kBits);
            d[x * 3 + 1] = clip8(s1 >> kBits);
            d[x * 3 + 2] = clip8(s2 >> kBits);
        }
    }
    return dst;
}

std::vector<uint8_t> resample_y(const uint8_t* src, int iw, int oh, const Taps& taps) {
    constexpr int kBits = 22;
    const size_t row = (size_t)iw * 3;
    std::vector<uint8_t> dst(row * oh);
    std::vector<int32_t> acc(row);
    for (int y = 0; y < oh; ++y) {
        std::fill(acc.begin(), acc.end(), 1 << (kBits - 1));
        const int32_t* k = &taps.weights[(size_t)y * taps.ksize];
        for (int i = 0; i < taps.count[(size_t)y]; ++i) {
            const uint8_t* s = src + (size_t)(taps.start[(size_t)y] + i) * row;
            for (size_t j = 0; j < row; ++j) acc[j] += s[j] * k[i];
        }
        for (size_t j = 0; j < row; ++j) dst[(size_t)y * row + j] = clip8(acc[j] >> kBits);
    }
    return dst;
}

Image resize_bicubic(const Image& src, int ow, int oh) {
    Image dst;
    dst.w = ow;
    dst.h = oh;
    const bool hx = ow != src.w, hy = oh != src.h;
    if (hx && hy) {
        const auto mid = resample_x(src.rgb.data(), src.w, src.h, ow, make_taps(src.w, ow));
        dst.rgb = resample_y(mid.data(), ow, oh, make_taps(src.h, oh));
    } else if (hx) {
        dst.rgb = resample_x(src.rgb.data(), src.w, src.h, ow, make_taps(src.w, ow));
    } else if (hy) {
        dst.rgb = resample_y(src.rgb.data(), src.w, oh, make_taps(src.h, oh));
    } else {
        dst.rgb = src.rgb;
    }
    return dst;
}

}  // namespace

Image resize_bicubic_to(const Image& src, int w, int h) { return resize_bicubic(src, w, h); }
Image to_canvas(const Image& src, Size target) { return resize_bicubic(src, target.w, target.h); }

}  // namespace strata::vision
