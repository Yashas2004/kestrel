cmake_minimum_required(VERSION 3.25)
project(kestrel VERSION 0.1.0 LANGUAGES CXX)

# --- Language settings -------------------------------------------------
set(CMAKE_CXX_STANDARD 20)            # use C++20
set(CMAKE_CXX_STANDARD_REQUIRED ON)   # fail if the compiler can't do C++20
set(CMAKE_CXX_EXTENSIONS OFF)         # standard C++ only, no GNU extensions
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # lets VS Code understand our build

# --- Warnings: treat every warning as an error ---------------------------
add_library(kestrel_warnings INTERFACE)
target_compile_options(kestrel_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow -Werror)

# --- Sanitizers: AddressSanitizer + UndefinedBehaviorSanitizer -----------
# On by default for Debug builds; turn off with -DKESTREL_SANITIZE=OFF.
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(KESTREL_SANITIZE_DEFAULT ON)
else()
    set(KESTREL_SANITIZE_DEFAULT OFF)
endif()
option(KESTREL_SANITIZE "Build with ASan and UBSan" ${KESTREL_SANITIZE_DEFAULT})

add_library(kestrel_sanitizers INTERFACE)
if(KESTREL_SANITIZE)
    set(KESTREL_SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_compile_options(kestrel_sanitizers INTERFACE ${KESTREL_SANITIZER_FLAGS})
    target_link_options(kestrel_sanitizers INTERFACE ${KESTREL_SANITIZER_FLAGS})
endif()

# --- Native CPU tuning ----------------------------------------------------
# -march=native lets the compiler use every instruction set this CPU has
# (AVX2, FMA, ...). The binary may then not run on older CPUs, so it is only
# on by default for Release builds. Turn off with -DKESTREL_NATIVE=OFF.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(KESTREL_NATIVE_DEFAULT ON)
else()
    set(KESTREL_NATIVE_DEFAULT OFF)
endif()
option(KESTREL_NATIVE "Compile with -march=native" ${KESTREL_NATIVE_DEFAULT})

add_library(kestrel_native INTERFACE)
if(KESTREL_NATIVE)
    target_compile_options(kestrel_native INTERFACE -march=native)
endif()

# --- The core library ----------------------------------------------------
add_library(kestrel
    src/version.cpp
    src/tensor.cpp
    src/ops.cpp
    src/threading.cpp
    src/llama_ops.cpp
    src/model.cpp
    src/tokenizer.cpp
    src/transformer.cpp
    src/gguf.cpp
    src/quant.cpp
    src/weights.cpp
    src/gguf_model.cpp
    src/sampler.cpp
    src/chat.cpp)
target_include_directories(kestrel PUBLIC include)
# quant.cpp must not fuse a multiply and an add into one FMA unless it says
# so (std::fma, _mm256_fmadd_ps): ggml's quantize_row_q8_K rounds iscale * x
# before adding its rounding constant, and a fused version rounds some ties
# the other way. GCC contracts by default in C++, even with -std=c++20.
set_source_files_properties(src/quant.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_link_libraries(kestrel PRIVATE kestrel_warnings kestrel_sanitizers kestrel_native)

# --- OpenMP threads -------------------------------------------------------
# Parallelizes matmul. With -DKESTREL_OPENMP=OFF everything still builds and
# runs on a single thread (the code guards OpenMP use with #ifdef _OPENMP).
#
# There is deliberately no ThreadSanitizer option: GCC's libgomp is not built
# with TSan instrumentation, so TSan cannot see its internal barriers and
# reports false data races in correct OpenMP code.
option(KESTREL_OPENMP "Use OpenMP threads in matmul" ON)
if(KESTREL_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(kestrel PRIVATE OpenMP::OpenMP_CXX)
endif()

# --- Command-line program ------------------------------------------------
add_executable(kestrel_cli src/main.cpp)
target_link_libraries(kestrel_cli PRIVATE kestrel kestrel_warnings kestrel_sanitizers)

# --- Tools ----------------------------------------------------------------
add_executable(gguf_dump tools/gguf_dump.cpp)
target_link_libraries(gguf_dump PRIVATE kestrel kestrel_warnings kestrel_sanitizers)

# --- Tests (GoogleTest) --------------------------------------------------
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)  # don't install gtest with our project
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)
add_subdirectory(tests)

# --- Benchmarks (Google Benchmark) ---------------------------------------
# Meaningful numbers need a Release build without sanitizers, see bench/.
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)       # skip benchmark's own tests
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)  # ...and its gtest-based ones
FetchContent_MakeAvailable(googlebenchmark)

add_subdirectory(bench)
