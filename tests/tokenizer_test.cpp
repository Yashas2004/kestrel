#include "kestrel/tokenizer.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "golden.hpp"

using kestrel::Tokenizer;
namespace kt = kestrel::test;

namespace {

constexpr std::size_t kVocabSize = 32000;  // stories15M / llama2.c tokenizer.bin

// Concatenates decode(prev, token) over every token after the first, which
// is how run.c turns tokens back into text.
std::string decode_all(const Tokenizer& tokenizer, const std::vector<int>& tokens) {
    std::string text;
    for (std::size_t i = 1; i < tokens.size(); ++i) {
        text += tokenizer.decode(tokens[i - 1], tokens[i]);
    }
    return text;
}

class TokenizerTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!kt::model_files_present()) {
            GTEST_SKIP() << "missing models/ files (run tools/download_models.sh)";
        }
    }
};

}  // namespace

TEST_F(TokenizerTest, EncodeMatchesGoldenIds) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    const auto cases = kt::load_golden();
    ASSERT_FALSE(cases.empty());
    for (const auto& c : cases) {
        SCOPED_TRACE(c.prompt);
        EXPECT_EQ(tokenizer.encode(c.prompt, true, false), c.prompt_tokens);
    }
}

TEST_F(TokenizerTest, DecodeRoundTrips) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    std::vector<std::string> texts;
    for (const auto& c : kt::load_golden()) {
        texts.push_back(c.prompt);
    }
    texts.push_back("Hello, world!\nA new line\tand a tab.");
    texts.push_back("  two leading spaces");
    texts.push_back("naïve 日本語 Ωmega 🍕🍕");
    for (const std::string& text : texts) {
        SCOPED_TRACE(text);
        EXPECT_EQ(decode_all(tokenizer, tokenizer.encode(text, true, false)), text);
    }
}

TEST_F(TokenizerTest, ByteFallbackAndByteDecoding) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    // 🍕 is U+1F355 = F0 9F 8D 95; not in the vocabulary, so each byte b
    // becomes token b + 3, and decoding a byte token gives the raw byte.
    const std::vector<int> tokens = tokenizer.encode("🍕", false, false);
    EXPECT_EQ(tokens, (std::vector<int>{29871, 0xF0 + 3, 0x9F + 3, 0x8D + 3, 0x95 + 3}));
    EXPECT_EQ(tokenizer.decode(0, 0x0A + 3), "\n");
    EXPECT_EQ(tokenizer.decode(0, 0xF0 + 3), "\xF0");
}

TEST_F(TokenizerTest, BosEosAndEmptyText) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    EXPECT_EQ(tokenizer.encode("", true, false), (std::vector<int>{Tokenizer::kBos}));
    EXPECT_EQ(tokenizer.encode("", false, false), (std::vector<int>{}));
    const std::vector<int> tokens = tokenizer.encode("Once", true, true);
    EXPECT_EQ(tokens.front(), Tokenizer::kBos);
    EXPECT_EQ(tokens.back(), Tokenizer::kEos);
    // Generation stops at BOS (as run.c) and at EOS.
    EXPECT_EQ(tokenizer.stop_ids(), (std::vector<int>{Tokenizer::kBos, Tokenizer::kEos}));
}

TEST_F(TokenizerTest, DecodeStripsLeadingSpaceOnlyAfterBos) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    const int once = 9038;  // " Once"
    EXPECT_EQ(tokenizer.piece(once), " Once");
    EXPECT_EQ(tokenizer.decode(Tokenizer::kBos, once), "Once");
    EXPECT_EQ(tokenizer.decode(2501, once), " Once");
}

TEST_F(TokenizerTest, RejectsBadIds) {
    const Tokenizer tokenizer(kt::kTokenizerPath, kVocabSize);
    EXPECT_THROW(tokenizer.piece(-1), std::out_of_range);
    EXPECT_THROW(tokenizer.decode(1, 32000), std::out_of_range);
}

TEST(Tokenizer, IsPrintableMatchesSafePrintf) {
    EXPECT_FALSE(Tokenizer::is_printable(""));
    EXPECT_FALSE(Tokenizer::is_printable("\x01"));
    EXPECT_FALSE(Tokenizer::is_printable("\xF0"));  // lone UTF-8 lead byte
    EXPECT_TRUE(Tokenizer::is_printable("\n"));
    EXPECT_TRUE(Tokenizer::is_printable("a"));
    EXPECT_TRUE(Tokenizer::is_printable("\xF0\x9F"));  // multi-byte pieces always print
}

TEST(Tokenizer, RejectsMissingOrTruncatedFile) {
    EXPECT_THROW(Tokenizer("/nonexistent/tokenizer.bin", 10), std::runtime_error);
    if (kt::model_files_present()) {
        // The real file holds 32000 entries; asking for more runs off its end.
        EXPECT_THROW(Tokenizer(kt::kTokenizerPath, 32001), std::runtime_error);
    }
}
