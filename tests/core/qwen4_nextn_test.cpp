// tests/core/qwen4_nextn_test.cpp - Qwen4-35B-A3B's in-file MTP tail (PR #7774).
//
// block_count = 41, nextn_predict_layers = 1 -> 40 trunk layers + blk.40.  The trunk is what the kernels and the
// layer split see; n_mtp_layers is file layout, not a compiled shape.  compress_ratios may list either the 40
// trunk entries or all 41 blocks.  Synthetic GGUF, no model, no GPU.
#include "gguf_fixture.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace fixture;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-88s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

fs::path temp_file() {
    static int n = 0;
    return fs::temp_directory_path() /
           ("strata-qwen4-nextn-" + std::to_string(++n) + "-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
}

std::vector<std::string> tokens() {
    std::vector<std::string> t(16);
    for (size_t i = 0; i < t.size(); ++i) t[i] = "t" + std::to_string(i);
    return t;
}

std::vector<Kv> keys(int64_t block_count, int64_t nextn, int64_t ratio_count) {
    const std::string p = "qwen4exp.";
    std::vector<uint64_t> ratios((size_t) ratio_count, 0);
    for (int64_t l = 0; l < ratio_count; ++l)
        if ((l < block_count - nextn && l % 4 == 3) || l >= block_count - nextn) ratios[(size_t) l] = 4;
    std::vector<Kv> kv = {
        str("general.architecture", "qwen4exp"),
        u32(p + "block_count", block_count),
        u32(p + "embedding_length", 2048),
        u32(p + "attention.head_count", 16),
        u32(p + "attention.head_count_kv", 2),
        u32(p + "attention.key_length", 256),
        u32(p + "attention.value_length", 256),
        u32(p + "expert_count", 256),
        u32(p + "expert_used_count", 8),
        u32(p + "expert_feed_forward_length", 512),
        u32(p + "expert_shared_feed_forward_length", 512),
        u32(p + "ssm.conv_kernel", 4),
        u32(p + "ssm.state_size", 128),
        u32(p + "ssm.group_count", 16),
        u32(p + "ssm.time_step_rank", 32),
        u32(p + "ssm.inner_size", 4096),
        u32(p + "full_attention_interval", 4),
        u32(p + "rope.dimension_count", 64),
        u32(p + "hyper_connection.count", 4),
        u32(p + "hyper_connection.low_rank", 256),
        u32(p + "attention.indexer.head_count", 4),
        u32(p + "attention.indexer.key_length", 128),
        u32(p + "attention.indexer.top_k", 2048),
        u32s(p + "attention.compress_ratios", ratios),
        str("tokenizer.ggml.model", "gpt2"),
        strs("tokenizer.ggml.tokens", tokens()),
    };
    if (nextn > 0) kv.push_back(u32(p + "nextn_predict_layers", nextn));
    return kv;
}

struct Read {
    std::string err, unsupported;
    strata::core::ModelGeometry g;
};

Read read(const fs::path& path) {
    strata::GgufFile f(path.string());
    Read r;
    r.err = strata::read_geometry(f, r.g);
    if (r.err.empty()) r.unsupported = strata::geometry_unsupported(r.g);
    return r;
}
}  // namespace

int main() {
    std::printf("qwen4_nextn_test\n");
    const std::string p = "qwen4exp.";
    {
        const fs::path path = temp_file();
        write(path, keys(41, 1, 41), {});
        const Read r = read(path);
        check(r.err.empty() && r.g.n_layers == 40 && r.g.n_mtp_layers == 1,
              "block_count 41 + nextn 1 reads as 40 trunk + 1 MTP");
        if (strata::core::kCompiledGeometry.n_layers == 40)
            check(r.unsupported.empty(), "the q4_lite kernels run the 40-layer trunk");
        else
            check(r.unsupported == "qwen4exp.block_count = 40, the kernels are compiled for 48",
                  "the flash_next kernels refuse the 40-layer trunk by name");
    }
    {
        const fs::path path = temp_file();
        write(path, keys(41, 1, 40), {});
        const Read r = read(path);
        check(r.err.empty() && r.g.n_layers == 40 && r.g.n_mtp_layers == 1,
              "a 40-entry compress_ratios (trunk view) is accepted");
    }
    {
        const fs::path path = temp_file();
        write(path, keys(41, 1, 39), {});
        const Read r = read(path);
        check(!r.err.empty() && r.err.find("one entry for each of the 40 layers") != std::string::npos,
              "39 compress_ratios entries are refused");
    }
    {
        const fs::path path = temp_file();
        write(path, keys(41, 0, 41), {});
        const Read r = read(path);
        check(r.err.empty() && r.unsupported.find("block_count = 41") != std::string::npos,
              "a 41-block file without nextn is a 41-layer trunk, not the 40-layer shape");
    }
    std::printf(g_fail ? "qwen4_nextn_test: %d FAILED\n" : "qwen4_nextn_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
