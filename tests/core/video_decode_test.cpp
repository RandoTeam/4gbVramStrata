#include "strata/vision/ffmpeg_api.hpp"
#include "strata/vision/preprocess.hpp"
#include "strata/vision/video.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main() {
    using namespace strata::vision;
    std::string err;

    VideoOptions options;
    const std::vector<int64_t> sampled = sample_indices(8, 8.0, options);
    assert((sampled == std::vector<int64_t>{0, 2, 5, 7}));

    const Size fitted = fit_video(4, 160, 120, options);
    assert(fitted.w > 0 && fitted.h > 0);
    assert(fitted.w % 32 == 0 && fitted.h % 32 == 0);
    const Size image_fit = fit_size(160, 120, Geometry{});
    assert(image_fit.w > 0 && image_fit.h > 0);
    Image image{2, 2, std::vector<uint8_t>(12, 127)};
    const Image canvas = to_canvas(image, {32, 32});
    assert(canvas.w == 32 && canvas.h == 32 && canvas.rgb.size() == 32u * 32u * 3u);

    const std::vector<double> times = group_times({0, 2, 5}, 8.0);
    assert(times.size() == 2);
    assert(std::fabs(times[0] - 0.125) < 1e-12);
    assert(std::fabs(times[1] - 0.625) < 1e-12);

    VideoOptions parsed;
    std::string video_path, output_path;
    assert(parse_encv("ENCV /tmp/opencode/test_vid.mp4 /tmp/opencode/test.sve fps=4 max_frames=6 max_tokens=128",
                      video_path, output_path, parsed, err));
    assert(video_path == "/tmp/opencode/test_vid.mp4");
    assert(output_path == "/tmp/opencode/test.sve");
    assert(parsed.fps == 4.0 && parsed.max_frames == 6 && parsed.max_tokens == 128);
    assert(!parse_encv("ENCV /tmp/opencode/test_vid.mp4 /tmp/opencode/test.sve unknown=1",
                       video_path, output_path, parsed, err));

    Ffmpeg loaded;
    const std::vector<ff::AbiRow> rows(std::begin(ff::kAbiRows), std::end(ff::kAbiRows));
    if (!load_ffmpeg(rows, loaded, err)) {
        std::cout << "SKIP: FFmpeg runtime libraries are unavailable: " << err << '\n';
        return 77;
    }
    if (!std::ifstream("/tmp/opencode/test_vid.mp4").good()) {
        std::cout << "SKIP: sample clip /tmp/opencode/test_vid.mp4 is unavailable\n";
        return 77;
    }
    assert(loaded.abi.avformat >= 60 && loaded.abi.avformat <= 63);
    assert(video_line().rfind("VIDEO on FFmpeg ", 0) == 0);

    VideoOptions decode_options;
    decode_options.fps = 2.0;
    decode_options.min_frames = 4;
    decode_options.max_frames = 8;
    Video decoded;
    if (!read_video("/tmp/opencode/test_vid.mp4", decode_options, decoded, err)) {
        std::cerr << "read_video failed: " << err << '\n';
        return 1;
    }
    assert(decoded.total == 8);
    assert(decoded.src_w == 160 && decoded.src_h == 120);
    assert(decoded.indices.size() == 4);
    assert(decoded.groups() == 2);
    assert(decoded.canvas.w > 0 && decoded.canvas.h > 0);
    assert(decoded.frames.size() == decoded.indices.size() * (size_t)decoded.canvas.w * decoded.canvas.h * 3);
    assert(decoded.decoder == "cpu");
    std::cout << "video decode tests passed: " << loaded.version << ", " << decoded.indices.size()
              << " frames, " << decoded.canvas.w << "x" << decoded.canvas.h << '\n';
    return 0;
}
