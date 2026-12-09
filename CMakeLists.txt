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

# --- The core library ----------------------------------------------------
add_library(kestrel
    src/version.cpp)
target_include_directories(kestrel PUBLIC include)
target_link_libraries(kestrel PRIVATE kestrel_warnings)

# --- Command-line program ------------------------------------------------
add_executable(kestrel_cli src/main.cpp)
target_link_libraries(kestrel_cli PRIVATE kestrel kestrel_warnings)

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
