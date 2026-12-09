// kestrel command-line runner for llama2.c checkpoints.
//
//   kestrel_cli --model models/stories15M.bin --tokenizer models/tokenizer.bin
//               --prompt "Once upon a time" --steps 256 [--threads N]
//
// Generates greedily, streaming text to stdout as each token is chosen, and
// prints the achieved tokens/second to stderr at the end (timed from the
// first token on, like llama2.c's run.c).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "kestrel/model.hpp"
#include "kestrel/threading.hpp"
#include "kestrel/tokenizer.hpp"
#include "kestrel/transformer.hpp"
#include "kestrel/version.hpp"

namespace {

void print_usage(std::FILE* out) {
    std::fprintf(out,
                 "kestrel %.*s\n"
                 "usage: kestrel_cli --model PATH --tokenizer PATH [options]\n"
                 "  --model PATH      llama2.c checkpoint (e.g. models/stories15M.bin)\n"
                 "  --tokenizer PATH  llama2.c tokenizer.bin\n"
                 "  --prompt TEXT     prompt to continue (default: empty)\n"
                 "  --steps N         positions to run, prompt included (default 256;\n"
                 "                    0 or more than the model's seq_len means seq_len)\n"
                 "  --threads N       threads for matmul and attention (default: all)\n"
                 "  --version         print the version and exit\n",
                 static_cast<int>(kestrel::version().size()), kestrel::version().data());
}

struct Options {
    std::string model;
    std::string tokenizer;
    std::string prompt;
    long steps = 256;
    long threads = 0;  // 0: leave the default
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
        } else if (arg == "--steps") {
            options.steps = parse_count("--steps", value);
        } else if (arg == "--threads") {
            options.threads = parse_count("--threads", value);
        } else {
            throw std::invalid_argument("unknown option " + std::string(arg));
        }
    }
    if (options.model.empty() || options.tokenizer.empty()) {
        throw std::invalid_argument("--model and --tokenizer are required");
    }
    return true;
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
        const kestrel::Model model(options.model);
        const kestrel::Tokenizer tokenizer(options.tokenizer, model.config().vocab_size);
        kestrel::Transformer transformer(model);

        using Clock = std::chrono::steady_clock;
        Clock::time_point start{};
        bool timing = false;

        const std::vector<int> prompt_tokens = tokenizer.encode(options.prompt, true, false);
        const std::vector<int> tokens = kestrel::generate_greedy(
            transformer, prompt_tokens, static_cast<std::size_t>(options.steps),
            [&](int prev, int next) {
                const std::string_view piece = tokenizer.decode(prev, next);
                if (kestrel::Tokenizer::is_printable(piece)) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                // Start timing after the first token, which can be slower.
                if (!timing) {
                    start = Clock::now();
                    timing = true;
                }
            });
        std::printf("\n");

        const std::size_t forward_calls = tokens.size() - 1;
        if (timing && forward_calls > 1) {
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            std::fprintf(stderr, "achieved tok/s: %f\n",
                         static_cast<double>(forward_calls - 1) / seconds);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
