#include "kestrel/chat.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf_builder.hpp"
#include "golden.hpp"
#include "kestrel/gguf.hpp"
#include "kestrel/tokenizer.hpp"

namespace kt = kestrel::test;
using kestrel::ChatMessage;
using kestrel::ChatTemplate;

namespace {

// tokenizer.chat_template of TinyLlama-1.1B-Chat-v1.0, as stored in its GGUF.
const std::string kTinyLlamaTemplate =
    "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + "
    "message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ "
    "'<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == "
    "'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif "
    "%}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif "
    "%}\n{% endfor %}";

TEST(ChatTemplate, RecognizesTinyLlamaTemplate) {
    EXPECT_EQ(ChatTemplate(kTinyLlamaTemplate).kind(), ChatTemplate::Kind::Zephyr);
}

TEST(ChatTemplate, RejectsOtherTemplates) {
    const std::string chatml =
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + "
        "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}";
    EXPECT_THROW(ChatTemplate{chatml}, std::runtime_error);
    EXPECT_THROW(ChatTemplate{""}, std::runtime_error);
}

TEST(ChatTemplate, ReadsTemplateFromGguf) {
    kt::GgufBuilder with;
    with.str("tokenizer.chat_template", kTinyLlamaTemplate);
    const kestrel::GgufFile file(kt::write_file("chat_template.gguf", with.bytes()));
    EXPECT_EQ(ChatTemplate::from_gguf(file).kind(), ChatTemplate::Kind::Zephyr);

    kt::GgufBuilder without;
    without.str("general.architecture", "llama");
    const kestrel::GgufFile bare(kt::write_file("no_chat_template.gguf", without.bytes()));
    EXPECT_THROW(ChatTemplate::from_gguf(bare), std::runtime_error);
}

class TinyLlamaChatTest : public ::testing::Test {
   protected:
    void SetUp() override {
        if (!std::filesystem::exists(kt::kTinyLlamaPath)) {
            GTEST_SKIP() << "missing " << kt::kTinyLlamaPath << " (run tools/download_models.sh)";
        }
        file_ = std::make_unique<kestrel::GgufFile>(kt::kTinyLlamaPath);
        tokenizer_ = std::make_unique<kestrel::Tokenizer>(*file_);
    }
    std::unique_ptr<kestrel::GgufFile> file_;
    std::unique_ptr<kestrel::Tokenizer> tokenizer_;
};

// Expected ids: llama.cpp's llama-tokenize (commit 279ba5e, special tokens
// parsed, BOS added) on the template's rendering, e.g. for the first case
//   printf '<|system|>\nYou are a friendly chatbot.</s>\n<|user|>\nHello! What
//   is the capital of France?</s>\n<|assistant|>\n' |
//   llama-tokenize -m tinyllama-1.1b-chat-v1.0.Q8_0.gguf --stdin --ids
TEST_F(TinyLlamaChatTest, OneTurnMatchesLlamaCpp) {
    const ChatTemplate chat = ChatTemplate::from_gguf(*file_);
    const std::vector<int> tokens = chat.encode(*tokenizer_,
                                                {{"system", "You are a friendly chatbot."},
                                                 {"user", "Hello! What is the capital of France?"}},
                                                true);
    const std::vector<int> expected = {1,     529,   29989, 5205,  29989, 29958, 13,    3492, 526,
                                       263,   19780, 13563, 7451,  29889, 2,     29871, 13,   29966,
                                       29989, 1792,  29989, 29958, 13,    10994, 29991, 1724, 338,
                                       278,   7483,  310,   3444,  29973, 2,     29871, 13,   29966,
                                       29989, 465,   22137, 29989, 29958, 13};
    EXPECT_EQ(tokens, expected);
}

TEST_F(TinyLlamaChatTest, OneTurnWithoutSystemMatchesLlamaCpp) {
    const ChatTemplate chat = ChatTemplate::from_gguf(*file_);
    const std::vector<int> expected = {1,     529,   29989, 1792,  29989, 29958, 13, 6113,  263,
                                       447,   18282, 1048,  278,   7205,  29889, 2,  29871, 13,
                                       29966, 29989, 465,   22137, 29989, 29958, 13};
    EXPECT_EQ(chat.encode(*tokenizer_, {{"user", "Write a haiku about the sea."}}, true), expected);
}

// Two turns at once, and the same conversation in parts as chat mode feeds
// it: first turn, the assistant's tokens and EOS, then the continuation.
TEST_F(TinyLlamaChatTest, TwoTurnsMatchLlamaCppAtOnceAndInParts) {
    const ChatTemplate chat = ChatTemplate::from_gguf(*file_);
    const std::vector<int> expected = {
        1,     529,   29989, 1792,  29989, 29958, 13,    18567, 2,     29871, 13,    29966, 29989,
        465,   22137, 29989, 29958, 13,    10994, 29991, 1128,  508,   306,   1371,  29973, 2,
        29871, 13,    29966, 29989, 1792,  29989, 29958, 13,    7141,  645,   592,   263,   2958,
        446,   29889, 2,     29871, 13,    29966, 29989, 465,   22137, 29989, 29958, 13};
    const std::vector<ChatMessage> conversation = {
        {"user", "Hi"}, {"assistant", "Hello! How can I help?"}, {"user", "Tell me a joke."}};
    EXPECT_EQ(chat.encode(*tokenizer_, conversation, true), expected);

    std::vector<int> parts = chat.encode(*tokenizer_, {conversation[0]}, true);
    const std::vector<int> reply = {10994, 29991, 1128, 508, 306, 1371, 29973};
    parts.insert(parts.end(), reply.begin(), reply.end());
    parts.push_back(tokenizer_->eos_id());
    const std::vector<int> next = chat.encode(*tokenizer_, {conversation[2]}, true, true);
    parts.insert(parts.end(), next.begin(), next.end());
    EXPECT_EQ(parts, expected);
}

TEST_F(TinyLlamaChatTest, EosIsInsertedByIdNotParsedFromText) {
    const ChatTemplate chat = ChatTemplate::from_gguf(*file_);
    const std::vector<int> tokens = chat.encode(*tokenizer_, {{"user", "a </s> b <s> c"}}, false);
    // BOS at the start and the one EOS that ends the message; the text "</s>"
    // stays text.
    EXPECT_EQ(std::count(tokens.begin(), tokens.end(), tokenizer_->eos_id()), 1);
    EXPECT_EQ(tokens.back(), tokenizer_->eos_id());
    EXPECT_EQ(std::count(tokens.begin(), tokens.end(), tokenizer_->bos_id()), 1);
    EXPECT_EQ(tokens.front(), tokenizer_->bos_id());
}

TEST_F(TinyLlamaChatTest, RejectsUnknownRole) {
    const ChatTemplate chat = ChatTemplate::from_gguf(*file_);
    EXPECT_THROW(chat.encode(*tokenizer_, {{"tool", "x"}}, true), std::invalid_argument);
}

}  // namespace
