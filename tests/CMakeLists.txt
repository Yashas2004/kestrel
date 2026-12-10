add_executable(kestrel_tests
    version_test.cpp
    tensor_test.cpp
    ops_test.cpp
    llama_ops_test.cpp
    model_test.cpp
    tokenizer_test.cpp
    transformer_test.cpp
    gguf_test.cpp
    quant_test.cpp
    gguf_model_test.cpp
    sampler_test.cpp
    chat_test.cpp)
target_link_libraries(kestrel_tests PRIVATE kestrel kestrel_warnings kestrel_sanitizers
    GTest::gtest_main)
# Lets tests find models/ and tests/data/ regardless of the working directory.
target_compile_definitions(kestrel_tests PRIVATE KESTREL_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# Under a parallel ctest every test process starts a full OpenMP team, and
# with the default (active) wait policy idle workers spin between parallel
# regions: ctest -j N then runs N x 16 spinning threads on 16 hardware threads
# and the slow (sanitized) tests thrash. Passive waiting puts idle workers to
# sleep. It changes no result: every kernel's output is independent of the
# thread schedule.
gtest_discover_tests(kestrel_tests PROPERTIES ENVIRONMENT "OMP_WAIT_POLICY=passive")
