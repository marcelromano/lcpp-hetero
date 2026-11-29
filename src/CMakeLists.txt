llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

option(LLAMA_BUILD_C1_PP "Build the internal CPU C1 stages runner and test" OFF)
if (LLAMA_BUILD_C1_PP)
    target_compile_definitions(llama PRIVATE LLAMA_C1_PLAN_PROBE_ALLOWED)
    add_executable(test-c1-pp-stages ../tests/test-c1-pp-stages.cpp llama-pp-stages.cpp)
    target_include_directories(test-c1-pp-stages PRIVATE .)
    target_link_libraries(test-c1-pp-stages PRIVATE llama Threads::Threads)
    add_executable(test-c1-owner ../tests/test-c1-owner.cpp)
    target_link_libraries(test-c1-owner PRIVATE llama Threads::Threads)
    add_executable(test-c1-allocator ../tests/test-c1-allocator.cpp)
    target_link_libraries(test-c1-allocator PRIVATE ggml)
endif()

option(LLAMA_BUILD_C0_PP_FIXTURE "Build the CPU-only experimental PP stages fixture" OFF)
if (LLAMA_BUILD_C0_PP_FIXTURE)
    add_executable(test-c0-pp-stages ../tests/test-c0-pp-stages.cpp)
    target_include_directories(test-c0-pp-stages PRIVATE .)
    target_link_libraries(test-c0-pp-stages PRIVATE llama Threads::Threads)
endif()
