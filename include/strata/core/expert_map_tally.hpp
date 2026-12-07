#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

struct ExpertMapTally {
    static constexpr int kDefaultSample = 640;

    void init(int64_t n_layers, int64_t n_expert, int sample_n = kDefaultSample) {
        enabled_ = false;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        total_ = n_layers * n_expert;
        sample_layers_.clear();
        sample_experts_.clear();
        index_of_.clear();
        counts_.clear();
        if (total_ <= 0 || sample_n <= 0) return;

        const int M = (int) std::min<int64_t>(total_, sample_n);
        index_of_.assign((size_t) total_, -1);
        counts_.assign((size_t) M, 0);
        sample_layers_.reserve((size_t) M);
        sample_experts_.reserve((size_t) M);
        for (int i = 0; i < M; ++i) {
            const int64_t flat = ((int64_t) i * total_) / M;
            sample_layers_.push_back(flat / n_expert_);
            sample_experts_.push_back(flat % n_expert_);
            index_of_[(size_t) flat] = (int16_t) i;
        }
    }

    inline bool active() const { return enabled_ && !counts_.empty(); }

    void set_enabled(bool v) {
        enabled_ = v;
        if (!v) std::fill(counts_.begin(), counts_.end(), 0u);
    }

    inline void note(int64_t layer, int64_t expert) {
        if (!enabled_) return;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return;
        const int16_t idx = index_of_[(size_t) (layer * n_expert_ + expert)];
        if (idx >= 0) ++counts_[(size_t) idx];
    }

    template <class TierFn>
    bool drain(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed, TierFn&& tier_of) {
        if (!enabled_ || counts_.empty()) return false;
        total = total_;
        homes.resize(counts_.size());
        routed.resize(counts_.size());
        for (size_t i = 0; i < counts_.size(); ++i) {
            homes[i] = tier_of(sample_layers_[i], sample_experts_[i]);
            routed[i] = std::exchange(counts_[i], 0);
        }
        return true;
    }

private:
    bool enabled_ = false;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t total_ = 0;
    std::vector<int64_t> sample_layers_;
    std::vector<int64_t> sample_experts_;
    std::vector<int16_t> index_of_;
    std::vector<uint32_t> counts_;
};

}  // namespace strata::core
