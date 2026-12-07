// The small image surface shared by the video decoder and its deterministic resize path.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
};

struct Geometry {
    int patch = 16;
    int merge = 2;
    int min_tokens = 64;
    int max_tokens = 4096;
};

struct Size {
    int w = 0, h = 0;
    bool operator==(const Size& other) const { return w == other.w && h == other.h; }
};

Size fit_size(int w, int h, const Geometry& geometry);
Image resize_bicubic_to(const Image& src, int w, int h);
Image to_canvas(const Image& src, Size target);

}  // namespace strata::vision
