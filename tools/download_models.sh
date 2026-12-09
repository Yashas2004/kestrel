#!/usr/bin/env bash
# Downloads the stories15M model, the llama2.c tokenizer and TinyLlama 1.1B
# Chat (GGUF Q8_0 and Q4_0) into models/, and clones + builds the reference
# implementations into tools/ref/: Karpathy's llama2.c (run.c) and llama.cpp.
# Both directories are gitignored.
#
# Usage: tools/download_models.sh   (run from anywhere; safe to re-run)
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
models_dir="${repo_root}/models"
ref_dir="${repo_root}/tools/ref/llama2.c"

mkdir -p "${models_dir}"

download() {
    local url="$1"
    local dest="$2"
    if [[ -s "${dest}" ]]; then
        echo "exists: ${dest}"
        return
    fi
    echo "downloading: ${url}"
    curl --fail --location --retry 3 --output "${dest}.part" "${url}"
    mv "${dest}.part" "${dest}"
}

download "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin" \
    "${models_dir}/stories15M.bin"
download "https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin" \
    "${models_dir}/tokenizer.bin"
# TinyLlama 1.1B Chat, GGUF Q8_0 (~1.2 GB).
download "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q8_0.gguf" \
    "${models_dir}/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
# The same model in GGUF Q4_0 (~640 MB); see gguf_dump for its tensor types.
download "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf" \
    "${models_dir}/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

if [[ ! -d "${ref_dir}/.git" ]]; then
    mkdir -p "$(dirname "${ref_dir}")"
    git clone --depth 1 https://github.com/karpathy/llama2.c.git "${ref_dir}"
fi

# run: plain -O3 build, the correctness reference (`make run`).
# runomp: OpenMP build for speed comparisons, with the flags of llama2.c's
# `make runomp`. That target writes its output to `run` too, so it is
# compiled directly here under its own name. It uses -Ofast (fast-math), so
# its numbers can differ slightly from `run`; use `run` for verification.
make -B -C "${ref_dir}" run  # -B: rebuild even if a `make runomp` left a run binary
(cd "${ref_dir}" && ${CC:-gcc} -Ofast -fopenmp -march=native run.c -lm -o runomp)

# llama.cpp: CPU-only Release build, the reference for GGUF models.
# llama-simple does greedy generation; llama-bench measures speed.
llama_dir="${repo_root}/tools/ref/llama.cpp"
if [[ ! -d "${llama_dir}/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${llama_dir}"
fi
cmake -S "${llama_dir}" -B "${llama_dir}/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build "${llama_dir}/build" --target llama-simple llama-bench llama-tokenize

echo
echo "Reference binaries: ${ref_dir}/run and ${ref_dir}/runomp"
echo "  ${llama_dir}/build/bin/llama-simple, llama-bench, llama-tokenize"
echo "Example: ${ref_dir}/run ${models_dir}/stories15M.bin -t 0.0 -n 256 -i \"Once upon a time\""
