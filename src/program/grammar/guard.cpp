// src/program/grammar/guard.cpp - the pack's vocabulary and the per-request window check.
#include "strata/program/grammar/guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <utility>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/program/grammar/schema.hpp"
#include "strata/program/json_scan.hpp"

namespace strata::program::grammar {

namespace {

using json::next_cp;
using json::put_utf8;
using json::Scan;

// the byte-level BPE spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
const std::unordered_map<uint32_t, uint8_t>& char_to_byte() {
    static const std::unordered_map<uint32_t, uint8_t> table = [] {
        std::unordered_map<uint32_t, uint8_t> t;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            t[plain ? (uint32_t) b : next++] = (uint8_t) b;
        }
        return t;
    }();
    return table;
}

ReplyForm g_reply_form;

// True when a control token's literal text appears in the active tool-call form (so the grammar trie and lazy trigger
// can match it by bytes). Single-character tokens are excluded so punctuation cannot collide.
bool in_tool_form(const ToolForm& tf, const std::string& key) {
    if (key.size() < 2) return false;
    for (const std::string* s : {&tf.call_open, &tf.call_close, &tf.fn_open, &tf.fn_mid, &tf.fn_close,
                                 &tf.param_open, &tf.param_mid_text, &tf.param_mid_value, &tf.param_close,
                                 &tf.text_end, &tf.trigger}) {
        if (!s->empty() && s->find(key) != std::string::npos) return true;
    }
    return false;
}

bool sentencepiece_model(std::string_view model) {
    return model == "gemma4" || model == "llama" || model == "spm" || model == "sentencepiece";
}

bool skip_json_value(Scan& sc) {
    sc.ws();
    if (sc.i >= sc.s.size()) return false;
    if (sc.s[sc.i] == '"') {
        std::string ignored;
        return sc.str(ignored);
    }
    if (sc.s[sc.i] == '{') {
        if (!sc.eat('{')) return false;
        if (sc.eat('}')) return true;
        do {
            std::string key;
            if (!sc.str(key) || !sc.eat(':') || !skip_json_value(sc)) return false;
        } while (sc.eat(','));
        return sc.eat('}');
    }
    if (sc.s[sc.i] == '[') {
        if (!sc.eat('[')) return false;
        if (sc.eat(']')) return true;
        do {
            if (!skip_json_value(sc)) return false;
        } while (sc.eat(','));
        return sc.eat(']');
    }
    const size_t start = sc.i;
    while (sc.i < sc.s.size() && sc.s[sc.i] != ',' && sc.s[sc.i] != ']' && sc.s[sc.i] != '}' &&
           sc.s[sc.i] != ' ' && sc.s[sc.i] != '\n' && sc.s[sc.i] != '\t' && sc.s[sc.i] != '\r')
        ++sc.i;
    return sc.i != start;
}

bool tokenizer_model_type(std::string_view tokenizer_json, std::string& model) {
    Scan sc{tokenizer_json};
    if (!sc.eat('{')) return false;
    if (sc.eat('}')) return false;
    do {
        std::string key;
        if (!sc.str(key) || !sc.eat(':')) return false;
        if (key != "model") {
            if (!skip_json_value(sc)) return false;
            continue;
        }
        if (!sc.eat('{')) return false;
        if (sc.eat('}')) return false;
        do {
            std::string model_key;
            if (!sc.str(model_key) || !sc.eat(':')) return false;
            if (model_key == "type") return sc.str(model);
            if (!skip_json_value(sc)) return false;
        } while (sc.eat(','));
        return false;
    } while (sc.eat(','));
    return false;
}

bool read_file(const std::filesystem::path& path, std::string& contents, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path.string();
        return false;
    }
    contents.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (!in.eof() && in.fail()) {
        err = "cannot read " + path.string();
        return false;
    }
    return true;
}

bool parse_tokenizer_types(std::string_view types_json, size_t n_vocab, std::vector<int8_t>& types,
                           std::string& err) {
    types.assign(n_vocab, -1);
    if (types_json.empty()) return true;
    Scan sc{types_json};
    if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
    size_t id = 0;
    if (!sc.eat(']')) {
        do {
            int64_t t = 0;
            if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
            if (id < n_vocab) types[id] = (int8_t) t;
            ++id;
        } while (sc.eat(','));
        if (!sc.eat(']')) { err = "token_type.json: unterminated"; return false; }
    }
    return true;
}

bool make_vocab(std::vector<std::string> tokens, const std::vector<int8_t>& types, size_t n_vocab,
                const std::vector<int32_t>& end_ids, PackVocab& out, std::string_view model, std::string& err) {
    std::vector<uint8_t> is_end_id(n_vocab, 0);
    for (int32_t e : end_ids)
        if (e >= 0 && (size_t) e < n_vocab) is_end_id[(size_t) e] = 1;
    tokens.resize(n_vocab);
    out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    const ReplyForm& form = reply_form();
    const ToolForm& tform = tool_form();
    const bool blocks = !form.header.empty();
    const bool spm = sentencepiece_model(model);
    const auto& to_byte = char_to_byte();
    for (size_t id = 0; id < n_vocab; ++id) {
        const std::string& key = tokens[id];
        const int ty = id < types.size() ? types[id] : -1;
        if (ty == 3 || ty == 4) {
            if (blocks && key == form.header) out.block_header = (int32_t) id;
            else if (key == form.think_open) out.think_open = (int32_t) id;
            else if (key == form.think_close) out.think_close = (int32_t) id;
            else if (blocks && key == form.answer_open) out.answer_open = (int32_t) id;
        }
        if (ty == 5) { tokens[id].clear(); continue; }
        if (ty == 6) {
            if (!spm) { tokens[id].clear(); continue; }
            if (key.size() == 6 && key.compare(0, 3, "<0x") == 0 && key[5] == '>') {
                const auto hex = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    return -1;
                };
                const int hi = hex(key[3]), lo = hex(key[4]);
                if (hi < 0 || lo < 0) { err = "invalid SentencePiece byte token: " + key; return false; }
                tokens[id].assign(1, (char) ((hi << 4) | lo));
            } else {
                tokens[id].clear();
            }
            continue;
        }
        if (ty == 3) {
            if (!is_end_id[id] && in_tool_form(tform, key)) tokens[id] = key;
            else tokens[id].clear();
            continue;
        }
        if (ty == 4) continue;
        if (spm) {
            std::string decoded;
            for (size_t i = 0; i < key.size();) {
                const uint32_t cp = next_cp(key, i);
                if (cp == 0x2581) decoded += ' ';
                else put_utf8(decoded, cp);
            }
            tokens[id] = std::move(decoded);
        } else {
            std::string decoded;
            for (size_t i = 0; i < key.size();) {
                const uint32_t cp = next_cp(key, i);
                const auto it = to_byte.find(cp);
                if (it != to_byte.end()) decoded += (char) it->second;
                else put_utf8(decoded, cp);
            }
            tokens[id] = std::move(decoded);
        }
    }
    std::vector<int32_t> ends = end_ids;
    if (blocks && (out.block_header < 0 || out.think_close < 0))
        out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    if (out.block_header >= 0 && out.think_close >= 0 && tokens[(size_t) out.think_close].empty() &&
        std::find(ends.begin(), ends.end(), out.think_close) == ends.end())
        ends.push_back(out.think_close);
    out.vocab = std::make_shared<const Vocab>(std::move(tokens), std::move(ends));
    return true;
}

class GgufMetadataReader {
public:
    explicit GgufMetadataReader(const std::string& path) : in_(path, std::ios::binary) {}

    bool load(std::vector<std::string>& tokens, std::vector<int8_t>& types, std::string& model, std::string& err) {
        if (!in_) { err = "cannot open GGUF metadata"; return false; }
        char magic[4];
        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!read_bytes(magic, sizeof magic) || std::string(magic, 4) != "GGUF" || !read_u32(version) ||
            (version != 2 && version != 3) || !read_u64(n_tensors) || !read_u64(n_kv)) {
            err = "invalid GGUF header";
            return false;
        }
        (void) n_tensors;
        bool have_tokens = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t raw_type = 0;
            if (!read_string(key) || !read_u32(raw_type) || raw_type > 12) { err = "invalid GGUF metadata"; return false; }
            const auto type = (strata::MetaType) raw_type;
            if (key == "tokenizer.ggml.tokens" && type == strata::MetaType::ARRAY) {
                uint32_t elem = 0;
                uint64_t count = 0;
                if (!read_u32(elem) || !read_u64(count) || elem != (uint32_t) strata::MetaType::STRING ||
                    count > (1u << 24)) {
                    err = "invalid GGUF tokenizer tokens array";
                    return false;
                }
                tokens.clear();
                tokens.reserve((size_t) count);
                for (uint64_t n = 0; n < count; ++n) {
                    std::string token;
                    if (!read_string(token)) { err = "truncated GGUF tokenizer tokens"; return false; }
                    tokens.push_back(std::move(token));
                }
                have_tokens = true;
            } else if (key == "tokenizer.ggml.token_type" && type == strata::MetaType::ARRAY) {
                uint32_t elem = 0;
                uint64_t count = 0;
                if (!read_u32(elem) || !read_u64(count) || count > (1u << 24)) {
                    err = "invalid GGUF token type array";
                    return false;
                }
                types.assign((size_t) count, -1);
                for (uint64_t n = 0; n < count; ++n) {
                    uint64_t value = 0;
                    if (elem < 8 || elem == 10 || elem == 11) {
                        if (!read_number((strata::MetaType) elem, value)) { err = "invalid GGUF token type"; return false; }
                        types[(size_t) n] = (int8_t) value;
                    } else if (!skip_value((strata::MetaType) elem, 1)) {
                        err = "invalid GGUF token type";
                        return false;
                    }
                }
            } else if (key == "tokenizer.ggml.model" && type == strata::MetaType::STRING) {
                if (!read_string(model)) { err = "invalid GGUF tokenizer model"; return false; }
            } else if (!skip_value(type, 0)) {
                err = "invalid GGUF metadata value";
                return false;
            }
        }
        if (!have_tokens) { err = "GGUF has no tokenizer.ggml.tokens array"; return false; }
        return true;
    }

private:
    bool read_bytes(char* out, size_t n) {
        in_.read(out, (std::streamsize) n);
        return (size_t) in_.gcount() == n;
    }
    bool read_u32(uint32_t& v) {
        uint8_t b[4];
        if (!read_bytes((char*) b, sizeof b)) return false;
        v = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        return true;
    }
    bool read_u64(uint64_t& v) {
        uint8_t b[8];
        if (!read_bytes((char*) b, sizeof b)) return false;
        v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
        return true;
    }
    bool read_string(std::string& s) {
        uint64_t n = 0;
        if (!read_u64(n) || n > (1u << 28) || n > (uint64_t) (std::numeric_limits<std::streamsize>::max)()) return false;
        s.resize((size_t) n);
        return n == 0 || read_bytes(&s[0], (size_t) n);
    }
    bool read_number(strata::MetaType type, uint64_t& value) {
        uint8_t b[8] = {};
        size_t n = 0;
        switch (type) {
            case strata::MetaType::U8: case strata::MetaType::I8: case strata::MetaType::BOOL: n = 1; break;
            case strata::MetaType::U16: case strata::MetaType::I16: n = 2; break;
            case strata::MetaType::U32: case strata::MetaType::I32: case strata::MetaType::F32: n = 4; break;
            case strata::MetaType::U64: case strata::MetaType::I64: case strata::MetaType::F64: n = 8; break;
            default: return false;
        }
        if (!read_bytes((char*) b, n)) return false;
        value = 0;
        for (size_t i = n; i-- > 0;) value = (value << 8) | b[i];
        return true;
    }
    bool skip_value(strata::MetaType type, int depth) {
        if (depth > 2) return false;
        uint64_t ignored = 0;
        if (type == strata::MetaType::STRING) {
            std::string s;
            return read_string(s);
        }
        if (type == strata::MetaType::ARRAY) {
            uint32_t elem = 0;
            uint64_t count = 0;
            if (!read_u32(elem) || !read_u64(count) || elem > 12 || count > (1u << 24)) return false;
            for (uint64_t i = 0; i < count; ++i)
                if (!skip_value((strata::MetaType) elem, depth + 1)) return false;
            return true;
        }
        return read_number(type, ignored);
    }
    std::ifstream in_;
};

}  // namespace

void set_reply_form(const ReplyForm& form) { g_reply_form = form; }
const ReplyForm& reply_form() { return g_reply_form; }

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err, std::string_view model) {
    std::vector<int8_t> types(n_vocab, -1);
    if (!parse_tokenizer_types(types_json, n_vocab, types, err)) return false;
    std::vector<std::string> tokens(n_vocab);
    Scan sc{vocab_json};
    if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
    std::string key;
    if (!sc.eat('}')) {
        do {
            int64_t id = 0;
            if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
            if (id >= 0 && (size_t) id < n_vocab) tokens[(size_t) id] = key;
        } while (sc.eat(','));
    }
    if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
    return make_vocab(std::move(tokens), types, n_vocab, end_ids, out, model, err);
}

bool vocab_from_dir(const std::string& tok_dir, size_t n_vocab, const std::vector<int32_t>& end_ids,
                    PackVocab& out, std::string& err) {
    err.clear();
    const std::filesystem::path dir(tok_dir);
    std::string vocab_json, types_json, tokenizer_json;
    if (!read_file(dir / "vocab.json", vocab_json, err) ||
        !read_file(dir / "token_type.json", types_json, err)) return false;
    std::string model = "gpt2";
    if (read_file(dir / "tokenizer.json", tokenizer_json, err)) {
        std::string model_type;
        if (tokenizer_model_type(tokenizer_json, model_type)) {
            if (model_type == "Unigram" || model_type == "SentencePiece") model = "spm";
            else model = "gpt2";
        } else if (vocab_json.find("▁") != std::string::npos || vocab_json.find("<0x0A>") != std::string::npos) {
            model = "gemma4";
        }
    } else {
        err.clear();
        if (vocab_json.find("▁") != std::string::npos || vocab_json.find("<0x0A>") != std::string::npos)
            model = "gemma4";
    }
    err.clear();
    return vocab_from_pack(vocab_json, types_json, n_vocab, end_ids, out, err, model);
}

bool vocab_from_gguf(const strata::GgufFile& gguf, const std::vector<int32_t>& end_ids,
                     PackVocab& out, std::string& err) {
    err.clear();
    std::vector<std::string> tokens;
    std::vector<int8_t> types;
    std::string model;
    GgufMetadataReader reader(gguf.path());
    if (!reader.load(tokens, types, model, err)) return false;
    if (model.empty()) {
        const auto* model_meta = gguf.get("tokenizer.ggml.model");
        if (model_meta && model_meta->type == strata::MetaType::STRING) model = model_meta->s;
    }
    if (model.empty()) {
        model = std::any_of(tokens.begin(), tokens.end(), [](const std::string& s) {
            return s.find("▁") != std::string::npos || s == "<0x0A>";
        }) ? "gemma4" : "gpt2";
    }
    const size_t n_vocab = tokens.size();
    return make_vocab(std::move(tokens), types, n_vocab, end_ids, out, model, err);
}

bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err) {
    err.clear();
    on_ = false;
    windows_ = misses_ = fallbacks_ = drafts_pruned_ = drafts_proposed_ = ns_ = 0;
    state_ = {};
    RequestGrammar rg = grammar_from_request(grammar_json, err);
    if (!err.empty()) return false;
    // A reply that may not think, outside a grammar that holds the block structure: the guard only keeps the thinking
    // block from opening.
    ban_think_ = (pv_.block_header >= 0 || pv_.think_open >= 0) && !rg.think;
    call_names_ = rg.call_names;
    must_call_ = rg.must_call;
    first_mask_.clear();
    state_.after_header = n_prompt > 0 && prompt[n_prompt - 1] == pv_.block_header;
    has_grammar_ = (bool) rg.grammar;
    if (!rg.grammar) {
        if (!ban_think_) return true;
        state_.blocks = state_.thinking = false;
        text_only_ = !rg.calls && pv_.answer_open >= 0;
        state_.phase = Phase::answer;
        on_ = true;
        return true;
    }
    state_.st = GrammarState(rg.grammar, rg.triggers);
    // A reply of blocks under a grammar from the first answer token: thinking blocks, then the answer block. A lazy
    // grammar (tool calls) finds its own start.
    state_.blocks = pv_.block_header >= 0 && !rg.triggers.lazy();
    const bool has_header_text = pv_.block_header >= 0 && (size_t) pv_.block_header < pv_.vocab->size() &&
                                 !pv_.vocab->bytes(pv_.block_header).empty();
    if (state_.blocks && has_header_text && state_.st.allows(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
        state_.header_starts_call = true;
    } else if (!state_.blocks && state_.after_header && has_header_text) {
        state_.st.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header);
    }
    allow_think_ = rg.think;
    ban_think_ = ban_think_ && !state_.blocks;   // a grammar of blocks bans thinking through its phases
    state_.phase = state_.blocks ? Phase::between : Phase::answer;
    // generation starts inside a thinking block when the prompt's last think tag opens one (a reply of blocks: after
    // the prompt's last block marker), unless thinking is off: then the grammar holds the reply from its first token
    state_.thinking = false;
    for (size_t i = n_prompt; i-- > 0;) {
        const int64_t t = prompt[i];
        if (t == pv_.think_close) break;
        if (t == pv_.think_open) { state_.thinking = rg.think; break; }
        if (state_.blocks && t == pv_.block_header) { state_.phase = Phase::opened; break; }
        if (state_.blocks && t == pv_.answer_open) { state_.phase = Phase::answer; break; }
    }
    on_ = true;
    return true;
}

bool Guard::is_end(int32_t token) const {
    const auto& ends = pv_.vocab->end_ids();
    return token != pv_.think_close && std::find(ends.begin(), ends.end(), token) != ends.end();
}

void Guard::build_first_mask() {
    if (!first_mask_.empty()) return;
    const size_t n = pv_.vocab->size();
    first_mask_.assign(n, (uint8_t) 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string& b = pv_.vocab->bytes((int32_t) i);
        if (b.empty()) continue;
        for (const std::string& name : call_names_)
            if (name.compare(0, b.size(), b) == 0) { first_mask_[i] = 1; break; }
    }
}

// the first token of a block that is not a text block: the start of a tool call's name
bool Guard::opens_block(int32_t token) const {
    if (text_only_ || call_names_.empty()) return !text_only_;
    if (!first_mask_.empty())
        return token >= 0 && (size_t) token < first_mask_.size() && first_mask_[(size_t) token];
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return false;
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) return false;
    for (const std::string& name : call_names_)
        if (name.compare(0, b.size(), b) == 0) return true;
    return false;
}

bool Guard::feed_state(State& s, int32_t token) const {
    const bool next_after = token == pv_.block_header;
    if (ban_think_) {
        if (token == pv_.think_open) return false;
        if (s.after_header && !(token == pv_.answer_open && !must_call_) && !opens_block(token)) return false;
        if (!has_grammar_) {
            s.after_header = next_after;
            return true;
        }
    }
    auto accept_ok = [&]() {
        if (ban_think_) s.after_header = next_after;
        return true;
    };
    if (s.thinking) {
        if (token == pv_.think_close) {
            s.thinking = false;
            if (s.blocks) s.phase = Phase::between;
            return accept_ok();
        }
        if (!s.blocks) return accept_ok();
        if (token == pv_.block_header) {   // the next block opened without closing this one
            s.thinking = false;
            s.phase = Phase::opened;
            return accept_ok();
        }
        return !is_end(token) ? accept_ok() : false;   // the reply does not end before its answer
    }
    if (s.blocks) {
        if (s.phase == Phase::between) {
            if (token != pv_.block_header) return false;
            s.phase = Phase::opened;
            return accept_ok();
        }
        if (s.phase == Phase::done) return is_end(token) ? accept_ok() : false;
        if (s.phase == Phase::opened) {
            if (token == pv_.think_open && allow_think_) { s.thinking = true; return accept_ok(); }
            if (token == pv_.answer_open) { s.phase = Phase::answer; return accept_ok(); }
            // else the answer's first text, or a tool call starting right after the header
        }
        if (token == pv_.block_header) return false;
        if (token == pv_.think_close) {
            if (s.st.active() && !s.st.allows_end()) return false;
            s.phase = Phase::done;   // the answer block ended
            return accept_ok();
        }
    }
    const auto& ends = pv_.vocab->end_ids();
    if (std::find(ends.begin(), ends.end(), token) != ends.end()) {
        if (s.st.active() && !s.st.allows_end()) return false;
        if (s.blocks && token == pv_.think_close) s.phase = Phase::done;   // the answer block ended
        return accept_ok();
    }
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return !s.st.active() ? accept_ok() : false;
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) {
        if (s.st.active()) return false;   // a control token is not text
        // A non-text control token (such as a block content tag) breaks any partial trigger prefix in tail_.
        s.st.reset();
        return accept_ok();
    }
    if (s.st.accept(b, token)) {
        if (s.blocks) s.phase = Phase::answer;
        return accept_ok();
    }
    if (s.blocks && s.phase == Phase::opened && s.header_starts_call) {
        GrammarState cs = s.st.clone();
        if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header) && cs.accept(b, token)) {
            s.st = std::move(cs);
            s.blocks = false;
            s.header_starts_call = false;
            s.phase = Phase::answer;
            return accept_ok();
        }
    }
    return false;
}

int Guard::propose_from(State& cur, int max_add, int32_t* out) const {
    if (!on_ || max_add <= 0 || out == nullptr || !pv_.vocab) return 0;
    int added = 0;
    while (added < max_add) {
        if (cur.thinking) break;
        if (cur.blocks) {
            if (cur.phase == Phase::between) {
                if (pv_.block_header < 0 || !feed_state(cur, pv_.block_header)) break;
                out[added++] = pv_.block_header;
                continue;
            }
            if (cur.phase != Phase::answer) break;
        }
        if (!has_grammar_ || !cur.st.active() || cur.st.dead() || cur.st.accepting()) break;
        int32_t tok = -1;
        if (cur.st.forced_token(tok)) {
            if (!feed_state(cur, tok)) break;
            out[added++] = tok;
            continue;
        }
        const size_t max_bytes = (size_t) (max_add - added) * 32;
        const std::string forced = cur.st.forced_prefix(max_bytes);
        if (forced.empty()) break;
        size_t off = 0;
        bool progress = false;
        while (added < max_add && off < forced.size()) {
            size_t len = 0;
            const int32_t id = pv_.vocab->longest_match(std::string_view(forced).substr(off), len);
            if (id < 0 || len == 0) break;
            if (!feed_state(cur, id)) break;
            out[added++] = id;
            off += len;
            progress = true;
        }
        if (!progress || off < forced.size()) break;
    }
    return added;
}

int Guard::propose_drafts(int max_k, int32_t* out) const {
    if (!on_ || max_k <= 0 || out == nullptr || state_.thinking) return 0;
    const bool block_hdr = state_.blocks && state_.phase == Phase::between;
    if (!block_hdr && (!has_grammar_ || !state_.st.active() || state_.st.dead() || state_.st.accepting())) return 0;
    State cur = state_;
    return propose_from(cur, max_k, out);
}

Guard::DraftRefinement Guard::refine_drafts(int32_t* drafts, int n_in, int max_k, bool allow_append,
                                            bool allow_extend, bool record_stats, int max_extend_kept) {
    if (n_in < 0) n_in = 0;
    if (max_k < 0) max_k = 0;
    DraftRefinement res{n_in, n_in, false, false};
    if (!on_ || drafts == nullptr || (n_in == 0 && max_k == 0)) return res;
    auto check_ban_only = [&]() -> int {
        bool after = state_.after_header;
        int kept = 0;
        for (; kept < n_in; ++kept) {
            const int32_t tok = drafts[kept];
            if (tok == pv_.think_open) break;
            if (after && !(tok == pv_.answer_open && !must_call_) && !opens_block(tok)) break;
            after = tok == pv_.block_header;
        }
        return kept;
    };
    // Fast paths that avoid cloning GrammarState (whose inactive trigger tail/pieces can be large):
    // 1. ban_think_-only (no grammar attached)
    if (!has_grammar_) {
        if (!ban_think_ || n_in == 0) return res;
        const int kept = check_ban_only();
        res.n = res.kept = kept;
        res.pruned = kept < n_in;
        if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
        return res;
    }
    // 2. Inside a thinking block: unless a draft closes the block (or opens a new block / ends the reply), every
    //    draft passes untouched and no grammar token can be forced.
    if (state_.thinking) {
        if (n_in == 0) return res;
        bool need_full = false;
        if (ban_think_) {
            need_full = true;
        } else {
            for (int i = 0; i < n_in; ++i) {
                const int32_t tok = drafts[i];
                if (tok == pv_.think_close || (state_.blocks && (tok == pv_.block_header || is_end(tok)))) {
                    need_full = true;
                    break;
                }
            }
        }
        if (!need_full) return res;
    }
    // 3. Inactive lazy grammar: nothing can be proposed while inactive, and copying unbounded regex trigger tails
    //    on every free-text window would scale with generated length.
    if (!state_.st.active() && !state_.blocks) {
        if (n_in == 0) return res;
        if (state_.st.has_patterns() || state_.st.tail_size() > 64) {
            if (!ban_think_) return res;
            const int kept = check_ban_only();
            res.n = res.kept = kept;
            res.pruned = kept < n_in;
            if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
            return res;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    State cur = state_;
    int kept = 0;
    while (kept < n_in && feed_state(cur, drafts[kept])) ++kept;
    res.kept = kept;
    res.pruned = kept < n_in;
    if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
    int added = 0;
    const bool can_extend = allow_extend && (max_extend_kept < 0 || kept <= max_extend_kept);
    if (allow_append && kept < max_k && (kept == 0 || can_extend)) {
        added = propose_from(cur, max_k - kept, drafts + kept);
        if (added > 0) {
            res.added = true;
            if (record_stats) drafts_proposed_ += (int64_t) added;
        }
    }
    res.n = kept + added;
    if (record_stats)
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

int Guard::scan(const int32_t* out, int rows, int first, bool count_window) {
    const auto t0 = std::chrono::steady_clock::now();
    int miss = -1;
    for (int t = first; t < rows; ++t)
        if (!feed(out[t])) { miss = t; break; }
    if (count_window) ++windows_;
    if (miss >= 0) ++misses_;
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return miss;
}

bool Guard::mask_bias(const std::vector<float>& user_bias, bool use_cache, std::vector<float>& bias) {
    const size_t n = pv_.vocab->size();
    if (!ban_think_ && !state_.blocks) {
        const uint8_t* m = state_.st.fill_mask_view(*pv_.vocab, mask_, use_cache);
        bias.resize(n);
        bool any = false;
        if (user_bias.size() == n) {
            for (size_t i = 0; i < n; ++i) {
                const float v = m[i] ? user_bias[i] : -INFINITY;
                bias[i] = v;
                if (v > -INFINITY) any = true;
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                if (m[i]) {
                    bias[i] = 0.0f;
                    any = true;
                } else {
                    bias[i] = -INFINITY;
                }
            }
        }
        return any;
    }
    const auto allow = [&](int32_t t) { if (t >= 0 && (size_t) t < n) mask_[(size_t) t] = 1; };
    if (ban_think_) {
        if (has_grammar_) state_.st.fill_mask(*pv_.vocab, mask_, use_cache);
        else mask_.assign(n, (uint8_t) 1);
        if (state_.after_header && (text_only_ || !call_names_.empty()) && !(has_grammar_ && state_.st.active())) {
            mask_.assign(n, (uint8_t) 0);
            if (!must_call_) allow(pv_.answer_open);
            if (!text_only_) {
                build_first_mask();
                for (size_t i = 0; i < n; ++i) if (first_mask_[i]) mask_[i] = 1;
            }
        }
        if (pv_.think_open >= 0 && (size_t) pv_.think_open < n) mask_[(size_t) pv_.think_open] = 0;
    } else if (state_.blocks && state_.thinking) {
        mask_.assign(n, (uint8_t) 1);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e) && e >= 0 && (size_t) e < n) mask_[(size_t) e] = 0;
    } else if (state_.blocks && state_.phase == Phase::between) {
        mask_.assign(n, (uint8_t) 0);
        allow(pv_.block_header);
    } else if (state_.blocks && state_.phase == Phase::done) {
        mask_.assign(n, (uint8_t) 0);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) allow(e);
    } else {
        state_.st.fill_mask(*pv_.vocab, mask_, use_cache);
        if (state_.blocks && state_.phase == Phase::opened && state_.header_starts_call) {
            GrammarState cs = state_.st.clone();
            if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
                std::vector<uint8_t> call_mask;
                cs.fill_mask(*pv_.vocab, call_mask, use_cache);
                for (size_t i = 0; i < n; ++i) mask_[i] |= call_mask[i];
            }
        }
        if (state_.blocks) {
            const auto forbid = [&](int32_t t) { if (t >= 0 && (size_t) t < n) mask_[(size_t) t] = 0; };
            forbid(pv_.block_header);
            if (state_.st.allows_end()) allow(pv_.think_close);
            else forbid(pv_.think_close);
            if (state_.phase == Phase::opened) {   // the grammar's first text, or a block's tag
                allow(pv_.answer_open);
                if (allow_think_) allow(pv_.think_open);
            }
        }
    }
    bias.resize(n);
    const bool u = user_bias.size() == n;
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const float v = mask_[i] ? (u ? user_bias[i] : 0.0f) : -INFINITY;
        bias[i] = v;
        if (v > -INFINITY) any = true;
    }
    return any;
}

std::string Guard::describe() const {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%zu live stacks, %s, %s", state_.st.stack_elements().size(),
                  state_.st.accepting() ? "complete" : "incomplete", state_.st.dead() ? "dead end" : "open");
    return buf;
}

Redraw Guard::redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](Redraw r) {
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };
    const auto dead = [&] {
        std::fprintf(stderr, "grammar: no token is allowed here (%s); the reply ends\n", describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    };
    std::vector<float>& bias = bias_;
    if (!mask_bias(user_bias, true, bias)) return dead();
    int32_t t = 0;
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    std::fprintf(stderr, "grammar: masked draw refused by the grammar (token %d, %s); drawing again\n", (int) t,
                 describe().c_str());
    if (!mask_bias(user_bias, false, bias)) return dead();
    if (!draw(bias, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    // still refused: the likeliest token the grammar accepts, tried best first (a few, in case the mask and accept differ)
    std::vector<float> lg;
    if (!logits(lg) || lg.size() != bias.size()) return done(Redraw::failed);
    std::vector<uint32_t> cand;
    for (size_t i = 0; i < bias.size(); ++i) {
        if (!(bias[i] > -INFINITY)) continue;
        lg[i] += bias[i];
        if (lg[i] > -INFINITY) cand.push_back((uint32_t) i);   // finite or +inf (not -inf, not nan)
    }
    if (cand.empty()) {
        std::fprintf(stderr, "grammar: every allowed token has a non-finite logit (%s); the reply ends\n",
                     describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    }
    const size_t k = std::min<size_t>(cand.size(), 8);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) k, cand.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) {
        if (!feed((int32_t) cand[i])) continue;
        token = (int32_t) cand[i];
        ++fallbacks_;
        std::fprintf(stderr, "grammar: draw refused again; token %d is the likeliest accepted token\n", (int) token);
        return done(Redraw::fallback);
    }
    return dead();
}

}  // namespace strata::program::grammar
