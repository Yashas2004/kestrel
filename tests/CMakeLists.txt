add_executable(kestrel_tests
    version_test.cpp
    tensor_test.cpp
    ops_test.cpp
    llama_ops_test.cpp)
target_link_libraries(kestrel_tests PRIVATE kestrel kestrel_warnings kestrel_sanitizers
    GTest::gtest_main)
gtest_discover_tests(kestrel_tests)
