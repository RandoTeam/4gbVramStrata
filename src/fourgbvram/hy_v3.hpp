// src/fourgbvram/hy_v3.hpp - Tencent Hunyuan hy_v3 MoE (e.g. tencent/Hy-MT3-30B-A3B, llama.cpp arch "hy_v3").
//
// Full causal self-attention in every layer with Q/K RMS norm, NeoX RoPE, and GQA; leading dense FFN block(s) where
// ffn_gate_inp.weight is absent, followed by sigmoid-gated MoE layers with optional exp_probs_b routing bias and
// optional ungated shared expert (ffn_*_shexp.weight).
#pragma once

#include "engine.hpp"

namespace strata::fourgbvram {

class HyV3 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    bool scratch_layouts() const override { return true; }
    int widest() const override { return std::max({n_head_ * head_dim_, n_ff_, n_ff_exp_, n_ff_shexp_, 256}); }
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    size_t extra_bytes() const override { return 0; }
    void save_layer(int, int64_t, uint8_t*) override {}
    void load_extra(const uint8_t*, int64_t) override {}
    int head_key(int, int n) const override { return room_key(n); }
    bool batch_heads() const override { return true; }

private:
    struct Block {
        bool has_shexp = true;
        Dev wq, wk, wv, wo, q_norm, k_norm;
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
        Dev ffn_gate, ffn_up, ffn_down;   ///< dense layer FFN when ffn_gate_inp is absent
        std::vector<float> probs_b;       ///< expert routing selection bias (zeros when absent)
        Dev probs_b_dev;
    };

    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    void dense_ffn(Block& B, int il, int n);

    std::vector<Block> blocks_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    float theta_scale_ = 0;
    bool w_norm_ = true;
    float w_scale_ = 0;
    int chunk_ = 1;

    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    size_t score_n_ = 0;
    float* awork_ = nullptr;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;
};

}  // namespace strata::fourgbvram
