// kestrel command-line runner for Llama models: llama2.c checkpoints and
// GGUF files (F32 / Q8_0 / Q4_0 / Q6_K weights).
//
//   kestrel_cli --model models/stories15M.bin --tokenizer models/tokenizer.bin
//               --prompt "Once upon a time" --steps 256 [--threads N]
//   kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf
//               --prompt "Once upon a time" --steps 68
//   kestrel_cli --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf --chat
//
// Generates greedily, or samples with --temp/--top-p/--seed exactly as run.c
// does, streaming text to stdout as each token is chosen. The prompt is
// processed in batches (Transformer::prefill). At the end it prints to stderr
// the prompt's prefill speed and decode-only speed: the forward() calls
// after the prompt, like llama.cpp's "eval time".
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "kestrel/chat.hpp"
#include "kestrel/gguf.hpp"
#include "kestrel/gguf_model.hpp"
#include "kestrel/model.hpp"
#include "kestrel/sampler.hpp"
#include "kestrel/threading.hpp"
#include "kestrel/tokenizer.hpp"
#include "kestrel/transformer.hpp"
#include "kestrel/version.hpp"
#include "kestrel/weights.hpp"

namespace {

constexpr long kDefaultCtx = 2048;

void print_usage(std::FILE* out) {
    std::fprintf(out,
                 "kestrel %.*s\n"
                 "usage: kestrel_cli --model PATH [--tokenizer PATH] [options]\n"
                 "  --model PATH      llama2.c checkpoint (e.g. models/stories15M.bin) or a\n"
                 "                    GGUF file (llama architecture, F32/Q8_0/Q4_0/Q6_K weights)\n"
                 "  --tokenizer PATH  llama2.c tokenizer.bin (llama2.c models only; GGUF\n"
                 "                    files carry their own tokenizer)\n"
                 "  --prompt TEXT     prompt to continue (default: empty)\n"
                 "  --steps N         positions to run, prompt included (default 256;\n"
                 "                    0 or more than the context size means the context size)\n"
                 "  --ctx N           KV cache size in positions (default: %ld, or the\n"
                 "                    model's training context if smaller)\n"
                 "  --threads N       threads for matvec and attention (default: all)\n"
                 "  --kv-type T       KV cache element type: f32 (default) or f16 (half\n"
                 "                    the memory; llama.cpp's default)\n"
                 "  --batch N         prompt tokens processed together (default %zu;\n"
                 "                    1: one at a time; same logits either way)\n"
                 "  --temp T          sampling temperature (default 0: greedy argmax)\n"
                 "  --top-p P         nucleus sampling threshold in [0, 1] (default 0.9;\n"
                 "                    0 or 1 samples from the whole distribution)\n"
                 "  --seed N          RNG seed for sampling (default 0: the current time)\n"
                 "  --chat            interactive chat with the model's chat template (GGUF);\n"
                 "                    --steps then limits each reply (0: no limit). In chat,\n"
                 "                    /reset starts a new conversation, /exit quits\n"
                 "  --system TEXT     system prompt for --chat (default: none)\n"
                 "  --debug-logits    print token ids, and the top-2 logits at every\n"
                 "                    generated step, to stderr\n"
                 "  --version         print the version and exit\n",
                 static_cast<int>(kestrel::version().size()), kestrel::version().data(),
                 kDefaultCtx, kestrel::Transformer::kDefaultMaxBatch);
}

struct Options {
    std::string model;
    std::string tokenizer;
    std::string prompt;
    long steps = 256;
    long ctx = 0;      // 0: default
    long threads = 0;  // 0: leave the default
    long batch = 0;    // 0: Transformer::kDefaultMaxBatch
    float temperature = 0.0f;
    float top_p = 0.9f;
    unsigned long long seed = 0;  // 0: the current time, as run.c
    bool debug_logits = false;
    kestrel::ops::KVType kv_type = kestrel::ops::KVType::F32;
    bool chat = false;
    std::string system_prompt;
};

long parse_count(const char* flag, const char* text) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0) {
        throw std::invalid_argument(std::string(flag) + " needs a non-negative integer, got '" +
                                    text + "'");
    }
    return value;
}

float parse_float(const char* flag, const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(flag) + " needs a number, got '" + text + "'");
    }
    return value;
}

// Returns false if the program should exit right away (help/version).
bool parse_args(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            return false;
        }
        if (arg == "--version") {
            std::printf("kestrel %.*s\n", static_cast<int>(kestrel::version().size()),
                        kestrel::version().data());
            return false;
        }
        if (arg == "--debug-logits") {
            options.debug_logits = true;
            continue;
        }
        if (arg == "--chat") {
            options.chat = true;
            continue;
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(arg));
        }
        const char* value = argv[++i];
        if (arg == "--model") {
            options.model = value;
        } else if (arg == "--tokenizer") {
            options.tokenizer = value;
        } else if (arg == "--prompt") {
            options.prompt = value;
        } else if (arg == "--system") {
            options.system_prompt = value;
        } else if (arg == "--steps") {
            options.steps = parse_count("--steps", value);
        } else if (arg == "--ctx") {
            options.ctx = parse_count("--ctx", value);
            if (options.ctx == 0) {
                throw std::invalid_argument("--ctx must be positive");
            }
        } else if (arg == "--threads") {
            options.threads = parse_count("--threads", value);
        } else if (arg == "--batch") {
            options.batch = parse_count("--batch", value);
            if (options.batch == 0) {
                throw std::invalid_argument("--batch must be at least 1");
            }
        } else if (arg == "--kv-type") {
            const std::string_view type = value;
            if (type == "f32") {
                options.kv_type = kestrel::ops::KVType::F32;
            } else if (type == "f16") {
                options.kv_type = kestrel::ops::KVType::F16;
            } else {
                throw std::invalid_argument("--kv-type must be f32 or f16, got '" +
                                            std::string(type) + "'");
            }
        } else if (arg == "--temp") {
            options.temperature = parse_float("--temp", value);
            if (options.temperature < 0.0f) {
                throw std::invalid_argument("--temp must be >= 0");
            }
        } else if (arg == "--top-p") {
            options.top_p = parse_float("--top-p", value);
            if (options.top_p < 0.0f || options.top_p > 1.0f) {
                throw std::invalid_argument("--top-p must be in [0, 1]");
            }
        } else if (arg == "--seed") {
            options.seed = static_cast<unsigned long long>(parse_count("--seed", value));
        } else {
            throw std::invalid_argument("unknown option " + std::string(arg));
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument("--model is required");
    }
    if (options.chat && !options.prompt.empty()) {
        throw std::invalid_argument("--prompt is not used with --chat: type messages instead");
    }
    if (!options.chat && !options.system_prompt.empty()) {
        throw std::invalid_argument("--system needs --chat");
    }
    return true;
}

bool is_gguf(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    return in.read(magic, 4) && std::string_view(magic, 4) == "GGUF";
}

void print_ids(const char* label, const std::vector<int>& ids) {
    std::fprintf(stderr, "%s (%zu):", label, ids.size());
    for (int id : ids) {
        std::fprintf(stderr, " %d", id);
    }
    std::fprintf(stderr, "\n");
}

// The --chat REPL: one line from stdin per user message. The session keeps
// the KV cache, so each turn forwards only its new tokens.
void run_chat(kestrel::Transformer& transformer, const kestrel::Tokenizer& tokenizer,
              const kestrel::ChatTemplate& chat_template, kestrel::Sampler& sampler,
              const Options& options) {
    using Reply = kestrel::ChatSession::Reply;
    kestrel::ChatSession session(transformer, tokenizer, chat_template, sampler,
                                 options.system_prompt);
    const auto max_tokens = static_cast<std::size_t>(options.steps);
    std::fprintf(stderr,
                 "chat: %zu positions of context. /reset starts a new conversation, "
                 "/exit or Ctrl-D quits.\n",
                 session.context_size());
    std::string line;
    for (;;) {
        std::printf("> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) {
            std::printf("\n");
            return;
        }
        if (line.empty()) {
            continue;
        }
        if (line == "/exit" || line == "/quit") {
            return;
        }
        if (line == "/reset") {
            session.reset();
            std::printf("(new conversation)\n");
            continue;
        }
        try {
            bool at_start = true;
            const Reply reply = session.send(line, max_tokens, [&](std::string_view text) {
                if (at_start) {  // the reply's first piece may carry the leading space
                    const std::size_t begin = text.find_first_not_of(' ');
                    text =
                        begin == std::string_view::npos ? std::string_view{} : text.substr(begin);
                    at_start = text.empty();
                }
                std::fwrite(text.data(), 1, text.size(), stdout);
                std::fflush(stdout);
            });
            std::printf("\n");
            std::fflush(stdout);  // before any note on stderr
            if (reply.end == Reply::End::MaxTokens) {
                std::fprintf(stderr, "[reply cut at --steps %zu tokens]\n", max_tokens);
            } else if (reply.end == Reply::End::ContextFull) {
                std::fprintf(stderr,
                             "[context full: all %zu positions used; /reset starts a new "
                             "conversation]\n",
                             session.context_size());
            }
        } catch (const kestrel::ContextFullError& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        if (!parse_args(argc, argv, options)) {
            return 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n\n", e.what());
        print_usage(stderr);
        return 2;
    }

    try {
        if (options.threads > 0) {
            kestrel::set_num_threads(static_cast<int>(options.threads));
        }

        // Whichever model is loaded must outlive the Transformer.
        std::unique_ptr<kestrel::Model> llama2c_model;
        std::unique_ptr<kestrel::GgufModel> gguf_model;
        std::unique_ptr<kestrel::Tokenizer> tokenizer;
        kestrel::ModelConfig config;
        kestrel::LlamaWeights weights;
        if (is_gguf(options.model)) {
            gguf_model = std::make_unique<kestrel::GgufModel>(options.model);
            tokenizer = std::make_unique<kestrel::Tokenizer>(gguf_model->file());
            config = gguf_model->config();
            weights = gguf_model->weights();
        } else {
            if (options.tokenizer.empty()) {
                throw std::invalid_argument("--tokenizer is required for llama2.c models");
            }
            llama2c_model = std::make_unique<kestrel::Model>(options.model);
            tokenizer = std::make_unique<kestrel::Tokenizer>(options.tokenizer,
                                                             llama2c_model->config().vocab_size);
            config = llama2c_model->config();
            weights = llama2c_model->weights();
        }

        std::size_t ctx = options.ctx > 0 ? static_cast<std::size_t>(options.ctx)
                                          : std::min<std::size_t>(kDefaultCtx, config.seq_len);
        if (ctx > config.seq_len) {
            std::fprintf(stderr, "warning: --ctx %zu is past the model's training context %zu\n",
                         ctx, config.seq_len);
        }
        const std::size_t bytes_per_token = kestrel::bytes_per_token(weights);
        kestrel::Transformer transformer(config, std::move(weights), ctx, options.kv_type);
        if (options.batch > 0) {
            transformer.set_max_batch(static_cast<std::size_t>(options.batch));
        }

        const std::vector<int> prompt_tokens = tokenizer->encode(options.prompt, true, false);
        if (options.debug_logits) {
            std::fprintf(stderr, "kv cache: %s, %zu positions, %.1f MB\n",
                         kestrel::ops::kv_type_name(transformer.kv_type()), ctx,
                         static_cast<double>(transformer.kv_cache_bytes()) / 1e6);
            print_ids("prompt tokens", prompt_tokens);
        }

        using Clock = std::chrono::steady_clock;
        Clock::time_point decode_start{};
        std::size_t position = 0;  // of the token just chosen, minus one
        std::vector<int> generated;

        if (options.seed == 0) {
            options.seed = static_cast<unsigned int>(std::time(nullptr));  // as run.c
        }
        kestrel::Sampler sampler(config.vocab_size, options.temperature, options.top_p,
                                 options.seed);

        if (options.chat) {
            if (!gguf_model) {
                throw std::invalid_argument("--chat needs a GGUF model with a chat template");
            }
            run_chat(transformer, *tokenizer, kestrel::ChatTemplate::from_gguf(gguf_model->file()),
                     sampler, options);
            return 0;
        }

        const Clock::time_point start = Clock::now();
        const std::vector<int> tokens = kestrel::generate(
            transformer, prompt_tokens, static_cast<std::size_t>(options.steps), sampler,
            [&](int prev, int next) {
                const std::string_view piece = tokenizer->decode(prev, next);
                if (kestrel::Tokenizer::is_printable(piece)) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                const Clock::time_point now = Clock::now();
                // The prefill of the prompt produces the first generated
                // token: decode timing starts after it.
                const bool is_generated = position + 1 >= prompt_tokens.size();
                if (is_generated) {
                    if (generated.empty()) {
                        decode_start = now;
                    }
                    generated.push_back(next);
                    if (options.debug_logits) {
                        const kestrel::TopTwo top =
                            kestrel::top_two(transformer.logits(), transformer.config().vocab_size);
                        std::fprintf(stderr,
                                     "\n[step %zu] next %d (%.6f) runner-up %d (%.6f) "
                                     "margin %.6f\n",
                                     generated.size() - 1, top.first, top.first_logit, top.second,
                                     top.second_logit, top.first_logit - top.second_logit);
                    }
                }
                ++position;
            },
            tokenizer->stop_ids());
        const Clock::time_point end = Clock::now();
        std::printf("\n");

        if (options.debug_logits) {
            print_ids("generated tokens", generated);
            if (tokens.size() > prompt_tokens.size() &&
                std::find(tokenizer->stop_ids().begin(), tokenizer->stop_ids().end(),
                          tokens.back()) != tokenizer->stop_ids().end()) {
                std::fprintf(stderr, "stopped at token %d\n", tokens.back());
            }
        }

        // Prefill: the prompt positions run, up to the first generated token.
        const std::size_t prefilled = std::min(prompt_tokens.size(), tokens.size() - 1);
        if (prefilled > 1) {
            const Clock::time_point prefill_end = generated.empty() ? end : decode_start;
            const double seconds = std::chrono::duration<double>(prefill_end - start).count();
            std::fprintf(stderr, "prefill: %zu tokens in %.3f s = %.2f tok/s\n", prefilled, seconds,
                         static_cast<double>(prefilled) / seconds);
        }
        if (generated.size() > 1) {
            const double seconds = std::chrono::duration<double>(end - decode_start).count();
            const auto decoded = static_cast<double>(generated.size() - 1);
            const double tok_per_s = decoded / seconds;
            std::fprintf(stderr,
                         "decode: %zu tokens in %.3f s = %.2f tok/s, %.1f GB/s of weights "
                         "(%.1f MB per token)\n",
                         generated.size() - 1, seconds, tok_per_s,
                         tok_per_s * static_cast<double>(bytes_per_token) / 1e9,
                         static_cast<double>(bytes_per_token) / 1e6);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
