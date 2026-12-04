#include "strata/core/native_dense.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/run_manifest.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
constexpr uint64_t kSlabAlign = 256;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
uint64_t slab_align(uint64_t bytes) {
    return (bytes + kSlabAlign - 1) / kSlabAlign * kSlabAlign;
}
bool native_dense_slab_enabled() {
    const char* v = std::getenv("STRATA_NATIVE_DENSE_SLAB");
    return !(v != nullptr && v[0] == '0');
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0; also on for gfx1151 (Strix Halo, STRATA_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // STRATA_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "strata: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); STRATA_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        {   // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102): Q8_0 hyper-connection projections halve verify HC memory traffic
            if (!strata::core::gfx11_wmma_defaults_disabled(strata::qwen_defaults_026())) {
                int dev11 = 0;
                cudaDeviceProp p11;
                const bool g11 = cudaGetDevice(&dev11) == cudaSuccess && cudaGetDeviceProperties(&p11, dev11) == cudaSuccess &&
                                 !p11.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p11.gcnArchName);
                (void) cudaGetLastError();
                if (g11) {
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, "
                                         "decode faster, answers can differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n");
                    return true;
                }
            }
        }
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); STRATA_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES"); return !(v != nullptr && v[0] == '1'); }();
    return on;
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct DensePlan {
    size_t shard_idx = 0;
    const strata::TensorInfo* tensor = nullptr;
    WeightRef* ref = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    bool is_bf16_q8 = false;
    bool inplace_packed = false;
    bool has_packed = false;
    uint64_t data_off = 0;
    uint64_t packed_off = 0;
};
struct HcGgufPlan {
    size_t shard_idx = 0;
    const strata::TensorInfo* tensor = nullptr;
    WeightRef* ref = nullptr;
    uint64_t bytes = 0;
    bool f32_inject = false;
    uint64_t off = 0;
};
struct HcPackPlan {
    std::string name;
    WeightRef* ref = nullptr;
    uint64_t bytes = 0;
    bool skipped = false;
    uint64_t off = 0;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs either one single slab (default) or one
// cudaMalloc per matrix (STRATA_NATIVE_DENSE_SLAB=0, #1238).  The two have to stay in step.  A repeated name is
// skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen, hc_seen;
        uint64_t payload_total = 0, slab_total = 0, per_alloc_total = 0;
        auto add_matrix = [&](uint64_t b) {
            payload_total += b;
            slab_total += slab_align(b);
            per_alloc_total += alloc_bytes(b);
        };
        auto in_stage = [&](const std::string& name) {   // a blk.<l>. tensor of layers [lb, le); the rest belongs to every stage
            if (name.rfind("blk.", 0) != 0) return true;
            const long l = std::strtol(name.c_str() + 4, nullptr, 10);
            return l >= lb && l < le;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                // STRATA_HC_Q8: `load` copies the GGUF's Q8_0 hyper-connection rows of its layers (and the final mixer's)
                // to the card, and the pack's bf16 rows get a Q8_0 copy below: priced as `load` makes them
                if (hc_q8_env() && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type == 8 || f32_inject) && (!hc_q8_stage_local() || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            add_matrix((uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1);
                    }
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0 && tensor.name.find("ple") == std::string::npos) {   // `load` takes the PLE key on every stage
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    add_matrix((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                add_matrix(strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1));
            }
        }
        if (hc_q8_env())   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) add_matrix((uint64_t) ref.elements / 32 * 34);
            }
        out = native_dense_slab_enabled() ? (slab_total < kSmallAlloc ? payload_total : alloc_bytes(slab_total))
                                          : per_alloc_total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    if (hc_scratch_slab_ != nullptr) {
        if (hc_scratch_dev_ >= 0 && hc_scratch_dev_ < 64)
            for (auto& cl : g_hc_scratch[hc_scratch_dev_])
                for (void*& b : cl) b = nullptr;
        cudaFree(hc_scratch_slab_);
        hc_scratch_slab_ = nullptr;
        hc_scratch_dev_ = -1;
    }
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    if (slab_) cudaFree(slab_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    slab_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
    allocated_ = 0;
    tensor_count_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    auto layer_of = [&](const std::string& name) -> int64_t {   // the layer of a blk.<l>. tensor, -1 otherwise
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::strtoll(name.c_str() + 4, nullptr, 10);
    };
    if (scratch_ || slab_ || hc_scratch_slab_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<std::unique_ptr<strata::GgufFile>> open_shards;
        open_shards.reserve(shards.size());
        std::vector<DensePlan> dense_plans;
        std::vector<HcGgufPlan> hc_gguf_plans;
        std::vector<HcPackPlan> hc_pack_plans;
        std::set<std::string> seen, hc_planned;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        uint64_t slab_cursor = 0, priced_slab_bytes = 0, per_alloc_total = 0;
        auto plan_slab = [&](uint64_t bytes, bool in_price) -> uint64_t {
            const uint64_t off = slab_cursor;
            const uint64_t aligned = slab_align(bytes);
            slab_cursor += aligned;
            if (in_price) {
                priced_slab_bytes += aligned;
                per_alloc_total += alloc_bytes(bytes);
            }
            return off;
        };
        std::vector<uint64_t> per_layer;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        const bool hc_on = hc_q8_env();

        // Phase 1: open and validate every shard, check spans, advise OS pages, and plan exact slab offsets.
        for (const auto& path : shards) {
            auto gguf_up = std::make_unique<strata::GgufFile>(path);
            const strata::GgufFile& gguf = *gguf_up;
            const size_t shard_idx = open_shards.size();
            open_shards.push_back(std::move(gguf_up));

            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t q8_bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8_bytes;
                    DensePlan dp;
                    dp.shard_idx = shard_idx;
                    dp.tensor = &tensor;
                    dp.ref = &ref;
                    dp.type = 8;
                    dp.bytes = q8_bytes;
                    dp.is_bf16_q8 = true;
                    dp.data_off = plan_slab(q8_bytes, true);
                    dense_plans.push_back(dp);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                const bool do_inplace = tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                        strata::kernels::native_q8_0_inplace_enabled() &&
                                        strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                const bool do_packed = !do_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                       strata::kernels::native_q8_0_packed_enabled() &&
                                       strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1);
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                {
                    const int64_t layer = layer_of(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += bytes;
                    }
                }
                DensePlan dp;
                dp.shard_idx = shard_idx;
                dp.tensor = &tensor;
                dp.ref = &ref;
                dp.type = (int) tensor.type;
                dp.bytes = bytes;
                dp.inplace_packed = do_inplace;
                dp.has_packed = do_packed;
                dp.data_off = plan_slab(bytes, true);
                if (do_packed) dp.packed_off = plan_slab(bytes, false);
                if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::ggml_type_name((uint32_t) tensor.type), 1, bytes);
                    if (do_packed) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, bytes);
                }
                dense_plans.push_back(dp);
            }
            if (strata::core::manifest::enabled()) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_on,
                    hc_on ? (v != nullptr && v[0] == '1' ? "STRATA_HC_Q8=1" : "architecture default (gfx12 / gfx1151 HIP)")
                          : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                         : "off by default on this backend"));
            }
            if (hc_on)
                for (const auto& tensor : gguf.tensors()) {
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // STRATA_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    // a trimmed layer split: another stage's layers are never read here, so their rows are not copied (the upload
                    // loop above and the bf16 pack path below already filter this way; PR #3559, havok2-htwo).
                    // STRATA_HC_Q8_ALL_STAGES=1 copies them as before.
                    if (hc_q8_stage_local() && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr || !hc_planned.insert(tensor.name).second) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    hc_gguf_plans.push_back(HcGgufPlan{shard_idx, &tensor, &ref, bytes, f32_inject, plan_slab(bytes, true)});
                    hc_q8_bytes += bytes;
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
        }
        if (hc_on) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || hc_planned.count(name) || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                hc_pack_plans.push_back(HcPackPlan{name, &ref, bytes, skipped, plan_slab(bytes, true)});
                hc_q8_bytes += bytes;
            }
        }
        if (dense_plans.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }

        uint64_t hc_scratch_elems = 0;
        if (hc_on) {
            for (const auto& hp : hc_gguf_plans)
                if (hp.ref->data == nullptr) hc_scratch_elems = (std::max)(hc_scratch_elems, (uint64_t) hp.ref->elements);
            for (const auto& hp : hc_pack_plans)
                if (hp.ref->data == nullptr) hc_scratch_elems = (std::max)(hc_scratch_elems, (uint64_t) hp.ref->elements);
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) hc_scratch_elems = (std::max)(hc_scratch_elems, (uint64_t) ref.elements);
        }

        // Phase 2: allocate (single slab by default, per-matrix fallback with STRATA_NATIVE_DENSE_SLAB=0) and upload.
        const bool use_slab = native_dense_slab_enabled();
        DevicePtr slab_alloc;
        std::vector<DevicePtr> legacy_allocs;
        if (use_slab) {
            void* p = nullptr;
            const auto st = cudaMalloc(&p, slab_cursor);
            slab_alloc.reset(p);
            if (st != cudaSuccess) {
                err = std::string("native dense slab alloc: ") + cudaGetErrorString(st); return false;
            }
        } else {
            legacy_allocs.reserve(dense_plans.size() * 2 + hc_gguf_plans.size() + hc_pack_plans.size() + 4);
        }
        auto alloc_dst = [&](uint64_t bytes, uint64_t off, void*& out_ptr, std::string& cuda_err) -> bool {
            if (use_slab) {
                out_ptr = (uint8_t*) slab_alloc.get() + off;
                return true;
            }
            void* p = nullptr;
            const auto st = cudaMalloc(&p, bytes);
            if (st != cudaSuccess) { cuda_err = cudaGetErrorString(st); return false; }
            legacy_allocs.emplace_back(p);
            out_ptr = p;
            return true;
        };

        std::vector<void*> dense_data_ptrs(dense_plans.size(), nullptr);
        std::vector<void*> dense_packed_ptrs(dense_plans.size(), nullptr);
        for (size_t i = 0; i < dense_plans.size(); ++i) {
            const DensePlan& dp = dense_plans[i];
            const strata::GgufFile& gguf = *open_shards[dp.shard_idx];
            void* dst = nullptr;
            std::string cuda_err;
            if (!alloc_dst(dp.bytes, dp.data_off, dst, cuda_err)) {
                err = "native dense upload " + dp.tensor->name + ": " + cuda_err; return false;
            }
            cudaError_t st = cudaSuccess;
            if (dp.is_bf16_q8) {
                const uint64_t n = (uint64_t) dp.ref->ne0 * (uint64_t) dp.ref->ne1;
                const std::vector<uint8_t> q8 = q8_0_of_bf16((const uint16_t*) gguf.tensor_data(*dp.tensor), n);
                st = cudaMemcpy(dst, q8.data(), dp.bytes, cudaMemcpyHostToDevice);
                if (st == cudaSuccess)
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 dp.tensor->name.c_str());
            } else if (dp.inplace_packed) {
                std::vector<uint8_t> host(dp.bytes);
                strata::kernels::native_q8_0_pack_host(gguf.tensor_data(*dp.tensor), host.data(), (int) dp.ref->ne0,
                                                       (int) dp.ref->ne1);
                st = cudaMemcpy(dst, host.data(), dp.bytes, cudaMemcpyHostToDevice);
            } else {
                st = cudaMemcpy(dst, gguf.tensor_data(*dp.tensor), dp.bytes, cudaMemcpyHostToDevice);
            }
            if (st != cudaSuccess) {
                err = "native dense upload " + dp.tensor->name + ": " + cudaGetErrorString(st); return false;
            }
            dense_data_ptrs[i] = dst;

            if (dp.has_packed) {
                void* packed_dst = nullptr;
                if (!alloc_dst(dp.bytes, dp.packed_off, packed_dst, cuda_err)) {
                    err = "native dense packed upload " + dp.tensor->name + ": " + cuda_err; return false;
                }
                std::vector<uint8_t> host(dp.bytes);
                strata::kernels::native_q8_0_pack_host(gguf.tensor_data(*dp.tensor), host.data(), (int) dp.ref->ne0,
                                                       (int) dp.ref->ne1);
                const auto pst = cudaMemcpy(packed_dst, host.data(), dp.bytes, cudaMemcpyHostToDevice);
                if (pst != cudaSuccess) {
                    err = "native dense packed upload " + dp.tensor->name + ": " + cudaGetErrorString(pst);
                    return false;
                }
                dense_packed_ptrs[i] = packed_dst;
            }
        }

        std::vector<void*> hc_gguf_ptrs(hc_gguf_plans.size(), nullptr);
        for (size_t i = 0; i < hc_gguf_plans.size(); ++i) {
            const HcGgufPlan& hp = hc_gguf_plans[i];
            const strata::GgufFile& gguf = *open_shards[hp.shard_idx];
            void* dst = nullptr;
            std::string cuda_err;
            std::vector<uint8_t> q8;
            if (hp.f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(*hp.tensor), (uint64_t) hp.ref->ne0 * (uint64_t) hp.ref->ne1);
            if (!alloc_dst(hp.bytes, hp.off, dst, cuda_err) ||
                cudaMemcpy(dst, hp.f32_inject ? (const void*) q8.data() : gguf.tensor_data(*hp.tensor), hp.bytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "native dense (STRATA_HC_Q8) upload " + hp.tensor->name; return false;
            }
            hc_gguf_ptrs[i] = dst;
        }

        std::vector<void*> hc_pack_ptrs(hc_pack_plans.size(), nullptr);
        for (size_t i = 0; i < hc_pack_plans.size(); ++i) {
            const HcPackPlan& hp = hc_pack_plans[i];
            void* dst = nullptr;
            std::string cuda_err;
            if (!alloc_dst(hp.bytes, hp.off, dst, cuda_err)) {
                err = "native dense (STRATA_HC_Q8) alloc " + hp.name; return false;
            }
            if (hp.skipped) {
                std::vector<uint16_t> host;
                if (!table.read_bf16_host(hp.name, host, err)) return false;
                const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                if (cudaMemcpy(dst, q8.data(), hp.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "native dense (STRATA_HC_Q8) upload " + hp.name; return false;
                }
            } else {
                strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) hp.ref->data, (uint8_t*) dst,
                                                        (int64_t) (hp.ref->elements / 32), nullptr);
            }
            hc_pack_ptrs[i] = dst;
        }
        if (!hc_pack_plans.empty() && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
            err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
        }

        int hc_dev = -1;
        DevicePtr hc_scratch_slab_ptr;
        void* hc_slots[2][2] = {};
        uint64_t hc_scratch_saved = 0;
        if (hc_on && hc_scratch_elems != 0) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                hc_dev = dev;
                const uint64_t slot_bytes = (uint64_t) hc_scratch_elems * 2;
                if (use_slab) {
                    const uint64_t stride = slab_align(slot_bytes);
                    const uint64_t total_hc_scratch = 4 * stride;
                    void* p = nullptr;
                    if (cudaMalloc(&p, (size_t) total_hc_scratch) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch alloc"; return false;
                    }
                    hc_scratch_slab_ptr.reset(p);
                    for (int c = 0; c < 2; ++c)
                        for (int idx = 0; idx < 2; ++idx)
                            hc_slots[c][idx] = (uint8_t*) p + ((size_t) (c * 2 + idx) * stride);
                    const uint64_t legacy_hc = 4 * alloc_bytes(slot_bytes);
                    const uint64_t slab_hc = alloc_bytes(total_hc_scratch);
                    if (legacy_hc > slab_hc) hc_scratch_saved = legacy_hc - slab_hc;
                } else {
                    for (int c = 0; c < 2; ++c)
                        for (int idx = 0; idx < 2; ++idx) {
                            void* b = nullptr;
                            if (cudaMalloc(&b, (size_t) slot_bytes) != cudaSuccess) {
                                err = "native dense (STRATA_HC_Q8): scratch alloc"; return false;
                            }
                            legacy_allocs.emplace_back(b);
                            hc_slots[c][idx] = b;
                        }
                }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }

        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }

        // All checks and allocations finish before publishing any reference.
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        for (size_t i = 0; i < dense_plans.size(); ++i) {
            const DensePlan& dp = dense_plans[i];
            void* data_ptr = dense_data_ptrs[i];
            void* packed_ptr = dense_packed_ptrs[i];
            dp.ref->native_data = data_ptr;
            dp.ref->native_type = dp.type;
            dp.ref->native_bytes = dp.bytes;
            dp.ref->native_q8_1 = scratch.get();
            if (dp.inplace_packed) {
                strata::kernels::native_q8_0_packed_register(data_ptr, data_ptr, (int) dp.ref->ne0, (int) dp.ref->ne1);
                packed_keys_.push_back(data_ptr);
                inplace_bytes += dp.bytes;
                ++inplace_count;
            } else if (dp.has_packed) {
                strata::kernels::native_q8_0_packed_register(data_ptr, packed_ptr, (int) dp.ref->ne0, (int) dp.ref->ne1);
                packed_keys_.push_back(data_ptr);
                packed_bytes += dp.bytes;
                ++packed_count;
            }
        }
        for (size_t i = 0; i < hc_gguf_plans.size(); ++i) hc_gguf_plans[i].ref->hc_q8 = hc_gguf_ptrs[i];
        for (size_t i = 0; i < hc_pack_plans.size(); ++i) hc_pack_plans[i].ref->hc_q8 = hc_pack_ptrs[i];
        if (hc_dev >= 0)
            for (int c = 0; c < 2; ++c)
                for (int idx = 0; idx < 2; ++idx)
                    g_hc_scratch[hc_dev][c][idx] = hc_slots[c][idx];

        if (use_slab) {
            slab_ = slab_alloc.release();
            if (hc_scratch_slab_ptr) {
                hc_scratch_slab_ = hc_scratch_slab_ptr.release();
                hc_scratch_dev_ = hc_dev;
            }
        } else {
            weights_.reserve(legacy_allocs.size());
            for (auto& up : legacy_allocs) weights_.push_back(up.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        tensor_count_ = dense_plans.size() + hc_gguf_plans.size() + hc_pack_plans.size();
        layer_bytes_ = std::move(per_layer);
        allocated_ = use_slab ? (slab_cursor < kSmallAlloc ? bytes_ : alloc_bytes(priced_slab_bytes)) : per_alloc_total;
        if (use_slab && slab_cursor >= kSmallAlloc) {
            const uint64_t slab_saved = per_alloc_total > allocated_ ? per_alloc_total - allocated_ : 0;
            std::fprintf(stderr, "native dense: single slab %.2f MiB (%zu matrices, saved ~%.1f MiB of 2 MiB granule slack; STRATA_NATIVE_DENSE_SLAB=0 disables)\n",
                         (double) slab_cursor / 1048576.0, tensor_count_, (double) (slab_saved + hc_scratch_saved) / 1048576.0);
        }
        if (hc_q8_skipped != 0 && strata::core::manifest::enabled())   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (hc_on)
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    if (std::getenv("STRATA_HC_Q8") != nullptr || !gguf_carries_q8_hc(shards)) return false;
#if !defined(STRATA_USE_HIP)
    {
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
            p.major == 8 && p.minor == 6) {
            return false;
        }
    }
#endif
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8", "1");
#else
    setenv("STRATA_HC_Q8", "1", 0);
#endif
    return true;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
