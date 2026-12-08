#include "strata/program/grammar/guard.hpp"
#include "strata/program/grammar/schema.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::program::grammar;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool accepts(const std::shared_ptr<const Grammar>& grammar, const std::string& text) {
    GrammarState state(grammar);
    return state.accept(text) && state.accepting();
}

void test_schema_conversion() {
    std::string err;
    const RequestGrammar object = grammar_from_request(R"({"kind":"json_object"})", err);
    check(err.empty() && object.grammar, "json_object did not produce a grammar");
    check(accepts(object.grammar, R"({"answer":42})"), "json_object rejected an object");
    check(!accepts(object.grammar, R"([42])"), "json_object accepted an array");

    const std::string schema = R"({
        "type":"object",
        "properties":{
            "name":{"type":"string","enum":["Ada","Lin"]},
            "items":{"type":"array","items":{"$ref":"#/$defs/item"},"minItems":1},
            "meta":{"$ref":"#/$defs/meta"}
        },
        "required":["name","items","meta"],
        "additionalProperties":false,
        "$defs":{
            "item":{
                "type":"object",
                "properties":{"count":{"type":"integer","minimum":1}},
                "required":["count"],
                "additionalProperties":false
            },
            "meta":{
                "type":"object",
                "properties":{"ok":{"type":"boolean"}},
                "required":["ok"],
                "additionalProperties":false
            }
        }
    })";
    const std::string gbnf = json_schema_to_gbnf(schema, err);
    check(err.empty() && !gbnf.empty(), "json_schema conversion failed");
    const auto parsed = Grammar::parse(gbnf, err);
    check(err.empty() && parsed, "generated schema GBNF did not parse");

    const RequestGrammar request = grammar_from_request(
        std::string(R"({"kind":"json_schema","schema":)") + schema + "}", err);
    check(err.empty() && request.grammar, "json_schema request did not produce a grammar");
    const std::string valid = R"({"name":"Ada","items":[{"count":2}],"meta":{"ok":true}})";
    check(accepts(request.grammar, valid), "schema grammar rejected valid nested JSON");
    check(!accepts(request.grammar, R"({"name":"Grace","items":[{"count":2}],"meta":{"ok":true}})"),
          "schema grammar accepted a value outside enum");
    check(!accepts(request.grammar, R"({"name":"Ada","items":[{"count":2}],"meta":{"ok":true},"extra":0})"),
          "schema grammar accepted an additional property");
    check(!accepts(request.grammar, R"({"name":"Ada","items":[{"count":2}]})"),
          "schema grammar accepted missing required properties");
}

void test_pack_vocab() {
    PackVocab vocab;
    std::string err;
    check(vocab_from_pack(R"({"Ġ":0,"Ċ":1})", "[]", 2, {}, vocab, err),
          "GPT-2 vocab parse failed");
    check(err.empty() && vocab.vocab, "GPT-2 vocab missing");
    check(vocab.vocab->bytes(0) == " ", "GPT-2 Ġ did not decode to space");
    check(vocab.vocab->bytes(1) == "\n", "GPT-2 Ċ did not decode to newline");

    const std::string gemma_tokens = R"({"▁hello":0,"<0x0A>":1,"<|channel>":2,"<channel|>":3})";
    check(vocab_from_pack(gemma_tokens, "[0,6,4,4]", 4, {}, vocab, err, "gemma4"),
          "Gemma 4 vocab parse failed");
    check(vocab.vocab->bytes(0) == " hello", "SentencePiece ▁ did not decode to space");
    check(vocab.vocab->bytes(1) == "\n", "SentencePiece newline byte token did not decode");
    check(vocab.vocab->bytes(2) == "<|channel>", "Gemma added token did not remain literal");
    check(vocab.vocab->bytes(3) == "<channel|>", "Gemma added token did not remain literal");
}

void test_real_tokenizer_dirs() {
    const char* env = std::getenv("STRATA_TEST_TOKENIZER_DIRS");
    if (env == nullptr || *env == '\0') {
        std::cout << "SKIP tokenizer directories (STRATA_TEST_TOKENIZER_DIRS not set)\n";
        return;
    }
    std::vector<std::string> dirs;
    std::string current;
    const std::string value(env);
    for (std::size_t i = 0; i <= value.size(); ++i) {
        const char c = i < value.size() ? value[i] : '\0';
        // ';' separates entries on Windows; ':' on POSIX. A Windows drive letter
        // ("C:\...") is not a separator.
        const bool drive_colon =
            c == ':' && i + 1 < value.size() && (value[i + 1] == '\\' || value[i + 1] == '/');
        if (c == '\0' || c == ';' || (c == ':' && !drive_colon)) {
            if (!current.empty()) dirs.push_back(current);
            current.clear();
            if (c == '\0') break;
        } else {
            current.push_back(c);
        }
    }
    if (dirs.empty()) {
        std::cout << "SKIP tokenizer directories (STRATA_TEST_TOKENIZER_DIRS is empty)\n";
        return;
    }
    for (const std::string& dir : dirs) {
        if (!std::filesystem::is_directory(dir)) {
            std::cout << "SKIP tokenizer directory (absent): " << dir << '\n';
            continue;
        }
        PackVocab vocab;
        std::string err;
        check(vocab_from_dir(dir, 262144, {}, vocab, err), ("vocab_from_dir failed: " + err).c_str());
        check(vocab.vocab != nullptr, "vocab_from_dir returned no vocabulary");
    }
}

PackVocab guard_vocab() {
    PackVocab vocab;
    vocab.vocab = std::make_shared<const Vocab>(std::vector<std::string>{"a", "b", "x"}, std::vector<int32_t>{});
    return vocab;
}

void test_guard() {
    const std::string request = R"({"kind":"gbnf","bnf":"root ::= \"a\" \"b\""})";
    std::string err;
    Guard scanner(guard_vocab());
    check(scanner.begin(request, nullptr, 0, err), "Guard::begin failed");
    const int32_t allowed[] = {0, 1};
    check(scanner.scan(allowed, 2, 0) == -1, "Guard::scan rejected allowed tokens");
    check(scanner.windows() == 1, "Guard did not count the scan window");

    Guard drafts_guard(guard_vocab());
    check(drafts_guard.begin(request, nullptr, 0, err), "Guard::begin for drafts failed");
    int32_t drafts[] = {0, 2};
    const auto refined = drafts_guard.refine_drafts(drafts, 2, 2);
    check(refined.kept == 1 && refined.n == 2 && refined.pruned && refined.added,
          "refine_drafts did not prune and append the forced token");
    check(drafts[0] == 0 && drafts[1] == 1, "refine_drafts produced unexpected tokens");

    Guard drawn_guard(guard_vocab());
    check(drawn_guard.begin(request, nullptr, 0, err), "Guard::begin for drawn redraw failed");
    const int32_t refused = 2;
    check(drawn_guard.scan(&refused, 1, 0) == 0, "Guard::scan did not report refused row");
    int32_t token = -1;
    const auto draw_allowed = [](const std::vector<float>& bias, int32_t& result) {
        check(bias.size() == 3 && bias[0] > -INFINITY, "draw did not receive grammar mask");
        result = 0;
        return true;
    };
    check(drawn_guard.redraw({}, draw_allowed, {}, token) == Redraw::drawn && token == 0,
          "redraw did not accept a masked draw");

    Guard fallback_guard(guard_vocab());
    check(fallback_guard.begin(R"({"kind":"gbnf","bnf":"root ::= \"a\""})", nullptr, 0, err),
          "Guard::begin for fallback redraw failed");
    check(fallback_guard.scan(&refused, 1, 0) == 0, "fallback test did not report refused row");
    const auto draw_refused = [](const std::vector<float>&, int32_t& result) {
        result = 2;
        return true;
    };
    const auto read_logits = [](std::vector<float>& logits) {
        logits = {3.0f, 0.0f, 9.0f};
        return true;
    };
    token = -1;
    check(fallback_guard.redraw({}, draw_refused, read_logits, token) == Redraw::fallback && token == 0,
          "redraw did not fall back to the highest-logit allowed token");

    Guard dead_guard(guard_vocab());
    check(dead_guard.begin(R"({"kind":"gbnf","bnf":"root ::= \"a\""})", nullptr, 0, err),
          "Guard::begin for dead redraw failed");
    std::vector<float> no_allowed(3, -std::numeric_limits<float>::infinity());
    token = 2;
    check(dead_guard.redraw(no_allowed, draw_allowed, read_logits, token) == Redraw::dead,
          "redraw did not report a dead end when bias excluded every allowed token");
    check(!dead_guard.on() && token == 2, "dead redraw did not turn the guard off safely");
}

}  // namespace

int main() {
    try {
        test_schema_conversion();
        test_pack_vocab();
        test_real_tokenizer_dirs();
        test_guard();
        std::cout << "grammar_guard_test: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "grammar_guard_test: " << e.what() << '\n';
        return 1;
    }
}
