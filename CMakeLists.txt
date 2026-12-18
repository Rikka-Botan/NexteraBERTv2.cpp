cmake_minimum_required(VERSION 3.14)
project(nexterabertv2.cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(NEXTERA_GGML_TAG "v0.9.9" CACHE STRING "ggml git tag / commit to build against")
set(NEXTERA_GGML_DIR "" CACHE PATH "Use an existing ggml checkout instead of fetching one")

# ggml (the tensor library under llama.cpp) supplies the GGUF reader / writer and
# the Q4_0 / Q4_K / Q8_0 ... block formats.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
if(NEXTERA_GGML_DIR)
    add_subdirectory(${NEXTERA_GGML_DIR} ggml EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG        ${NEXTERA_GGML_TAG}
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(ggml)
endif()

add_executable(nexterabertv2-quantize tools/quantize.cpp)
target_link_libraries(nexterabertv2-quantize PRIVATE ggml)

# One output directory for every config, so the Python scripts find the binary.
set_target_properties(nexterabertv2-quantize PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(cfg ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${cfg} CFG)
    set_target_properties(nexterabertv2-quantize PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()
