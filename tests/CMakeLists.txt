find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-extra-buffer-override.cpp LABEL behavior)
llama_build_and_test(test-vulkan-cpu-prefill.cpp LABEL behavior)
llama_build_and_test(test-moe-cache-context.cpp LABEL behavior LINK ggml)
target_include_directories(test-moe-cache-context PRIVATE ${PROJECT_SOURCE_DIR}/include)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-gemma-hybrid-session-policy.cpp LABEL behavior)
target_include_directories(test-gemma-hybrid-session-policy PRIVATE ${CMAKE_SOURCE_DIR}/tools/gemma-hybrid)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()
llama_build_and_test(test-prefetch-budget.cpp)
if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    llama_build(test-prefetch-lookahead.cpp LINK ggml ggml-cpu)
    set(prefetch_env "GGML_SCHED_PREFETCH_EXPERTS=2;GGML_SCHED_PREFETCH_BUDGET_MIB=1;GGML_SCHED_PREFETCH_RESERVE_MIB=0")
    foreach(mode normal alloc-first alloc reject events pageable callback cap budget short off legacy other)
        llama_test(test-prefetch-lookahead NAME test-prefetch-lookahead-${mode} LABEL behavior ARGS ${mode})
        set_tests_properties(test-prefetch-lookahead-${mode} PROPERTIES ENVIRONMENT "${prefetch_env};GGML_SCHED_PREFETCH_LOOKAHEAD=1")
    endforeach()
    set_tests_properties(test-prefetch-lookahead-budget PROPERTIES ENVIRONMENT
        "GGML_SCHED_PREFETCH_LOOKAHEAD=1;GGML_SCHED_PREFETCH_EXPERTS=2;GGML_SCHED_PREFETCH_BUDGET_MIB=0;GGML_SCHED_PREFETCH_RESERVE_MIB=0")
    set_tests_properties(test-prefetch-lookahead-legacy PROPERTIES ENVIRONMENT "${prefetch_env};GGML_SCHED_PREFETCH_LOOKAHEAD=0")
    set_tests_properties(test-prefetch-lookahead-off PROPERTIES ENVIRONMENT "GGML_SCHED_PREFETCH_LOOKAHEAD=0;GGML_SCHED_PREFETCH_EXPERTS=0")
    llama_test(test-prefetch-lookahead NAME test-prefetch-lookahead-q8 LABEL behavior ARGS normal q8)
    set_tests_properties(test-prefetch-lookahead-q8 PROPERTIES ENVIRONMENT "${prefetch_env};GGML_SCHED_PREFETCH_LOOKAHEAD=1")
    if (GGML_CUDA)
        foreach(mode cuda cuda-control)
            foreach(type f32 q8)
                llama_test(test-prefetch-lookahead NAME test-prefetch-lookahead-${mode}-${type} LABEL "behavior backend" ARGS ${mode} ${type})
                set_tests_properties(test-prefetch-lookahead-${mode}-${type} PROPERTIES SKIP_RETURN_CODE 77)
            endforeach()
        endforeach()
        set_tests_properties(test-prefetch-lookahead-cuda-f32 test-prefetch-lookahead-cuda-q8 PROPERTIES ENVIRONMENT
            "${prefetch_env};GGML_SCHED_PREFETCH_LOOKAHEAD=1;GGML_SCHED_PREFETCH_TRACE=1")
        set_tests_properties(test-prefetch-lookahead-cuda-control-f32 test-prefetch-lookahead-cuda-control-q8 PROPERTIES ENVIRONMENT
            "GGML_SCHED_PREFETCH_LOOKAHEAD=0;GGML_SCHED_PREFETCH_EXPERTS=0")
    endif()
    unset(prefetch_env)
    add_executable(test-q4-tile test-q4-tile.cpp)
    target_link_libraries(test-q4-tile PRIVATE ggml ggml-cpu)
    add_test(NAME test-q4-tile COMMAND test-q4-tile)
    add_executable(test-q6-pair test-q6-pair.cpp)
    target_include_directories(test-q6-pair PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-q6-pair PRIVATE ggml ggml-cpu)
    add_test(NAME test-q6-pair COMMAND ${CMAKE_COMMAND}
        -DTEST_EXE=$<TARGET_FILE:test-q6-pair>
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test-q6-pair.cmake)
    add_executable(test-q5-pair test-q5-pair.cpp)
    target_include_directories(test-q5-pair PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-q5-pair PRIVATE ggml ggml-cpu)
    add_test(NAME test-q5-pair COMMAND ${CMAKE_COMMAND}
        -DTEST_EXE=$<TARGET_FILE:test-q5-pair>
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test-q5-pair.cmake)
    add_executable(test-q8-pair2 test-q8-pair2.cpp)
    target_include_directories(test-q8-pair2 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-q8-pair2 PRIVATE ggml ggml-cpu)
    add_test(NAME test-q8-pair2 COMMAND ${CMAKE_COMMAND}
        -DTEST_EXE=$<TARGET_FILE:test-q8-pair2>
        -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/test-q8-pair2.cmake)
endif()
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-kv-handoff.cpp)
    llama_build_and_test(test-hybrid-handoff.cpp)
    add_test(NAME test-context-handoff-nemotron-destination COMMAND test-context-handoff --nemotron-strict-destination)
    add_test(NAME test-context-handoff-nemotron-moe-destination COMMAND test-context-handoff --nemotron-moe-strict-destination)
    llama_build_and_test(test-hidden-state.cpp)
    llama_build_and_test(test-context-handoff.cpp)
llama_build_and_test(test-flint-handoff.cpp NAME test-flint-handoff-synthetic ARGS ${CMAKE_CURRENT_BINARY_DIR}/test-models/flint-moe.gguf cpu 0 synthetic LABEL "behavior")
set_tests_properties(test-flint-handoff-synthetic PROPERTIES FIXTURES_REQUIRED generate-models)
target_include_directories(test-flint-handoff-synthetic PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    # Manual exact-model qualification harnesses; built on demand and never registered with CTest.
    llama_build(test-qwen-mtp-trained-handoff.cpp)
    llama_build(test-qwen-target-trained-handoff.cpp)
    llama_build(test-nemotron-semantic-handoff.cpp)
    add_test(NAME test-nemotron-schema-transition-predicate COMMAND test-nemotron-semantic-handoff --test-schema-transition)
    set(NEMOTRON_TEST_MODEL "" CACHE FILEPATH "Existing Nemotron GGUF used by the optional sampler lifecycle test")
    if (DEFINED ENV{NEMOTRON_TEST_MODEL} AND NOT "$ENV{NEMOTRON_TEST_MODEL}" STREQUAL "")
        set(NEMOTRON_TEST_MODEL "$ENV{NEMOTRON_TEST_MODEL}")
    endif()
    if (NEMOTRON_TEST_MODEL)
        if (NOT EXISTS "${NEMOTRON_TEST_MODEL}")
            message(FATAL_ERROR "NEMOTRON_TEST_MODEL does not exist: ${NEMOTRON_TEST_MODEL}")
        endif()
        add_test(NAME test-nemotron-schema-transition-lifecycle COMMAND test-nemotron-semantic-handoff --test-schema-lifecycle "${NEMOTRON_TEST_MODEL}")
    else()
        message(STATUS "Nemotron sampler lifecycle CTest disabled; set -DNEMOTRON_TEST_MODEL=<existing GGUF> to enable it")
    endif()
    llama_test(test-context-handoff NAME test-context-handoff-gemma ARGS --gemma)
    llama_test(test-context-handoff NAME test-context-handoff-qwen-strict-destination ARGS --qwen-strict-destination)
    llama_test(test-context-handoff NAME test-context-handoff-qwen-mtp-roundtrip ARGS --qwen-mtp-roundtrip)
endif()
if (GGML_VULKAN AND NOT GGML_BACKEND_DL)
    llama_build_and_test(test-vulkan-cpu-view.cpp LABEL "vulkan")
    target_link_libraries(test-vulkan-cpu-view PRIVATE ggml-vulkan ggml-cpu)
    set_tests_properties(test-vulkan-cpu-view PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME test-vulkan-cpu-view-profiler COMMAND test-vulkan-cpu-view)
    add_test(NAME test-vulkan-cpu-view-profiler-concurrent COMMAND test-vulkan-cpu-view)
    set_tests_properties(test-vulkan-cpu-view-profiler test-vulkan-cpu-view-profiler-concurrent PROPERTIES LABELS "vulkan" SKIP_RETURN_CODE 77 ENVIRONMENT "GGML_VK_PERF_LOGGER=1")
    set_property(TEST test-vulkan-cpu-view-profiler-concurrent APPEND PROPERTY ENVIRONMENT "GGML_VK_PERF_LOGGER_CONCURRENT=1")
endif()
llama_build_and_test(test-sched-async-cpu.cpp)
add_test(NAME test-sched-async-cpu-worker COMMAND test-sched-async-cpu single)
add_test(NAME test-sched-async-cpu-alias COMMAND test-sched-async-cpu alias)
add_test(NAME test-sched-async-cpu-reuse COMMAND test-sched-async-cpu reuse)
add_test(NAME test-sched-async-cpu-failure COMMAND test-sched-async-cpu failure)
add_test(NAME test-sched-async-cpu-moe COMMAND test-sched-async-cpu moe)

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gdn-direct-state.cpp LINK ggml)
    llama_build_and_test(test-ptq1_0-element-map.cpp)
    llama_build_and_test(test-expert-io-plan.cpp)
    target_include_directories(test-expert-io-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    target_link_libraries(test-expert-io-plan PRIVATE ggml-cpu)
    llama_build_and_test(test-x86-quant-dot.cpp)
    target_include_directories(test-x86-quant-dot PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cpu)
    llama_build_and_test(test-ngram-cache.cpp)
    llama_build_and_test(test-ngram-cache-lifecycle.cpp)
    llama_build_and_test(test-ngram-adaptive.cpp)
    llama_build_and_test(test-speculative-buckets.cpp ARGS disabled "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-buckets PROPERTIES ENVIRONMENT "LLAMA_SPEC_VERIFY_BUCKETS=" FIXTURES_REQUIRED speculative-model)
    llama_test(test-speculative-buckets NAME test-speculative-buckets-opt-in ARGS enabled "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-buckets-opt-in PROPERTIES ENVIRONMENT "LLAMA_SPEC_VERIFY_BUCKETS=4,8,12" FIXTURES_REQUIRED speculative-model)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET test-backend-ops)
    add_test(NAME test-backend-ops-semantic-replay
        COMMAND test-backend-ops test -b CPU --test-file ${CMAKE_CURRENT_SOURCE_DIR}/semantic-graph-replay.txt)
    set_tests_properties(test-backend-ops-semantic-replay PROPERTIES LABELS "main")
endif()
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

if (CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    llama_build(test-spacemit-q4k-correctness.cpp)
    llama_build(test-spacemit-iq-moe-correctness.cpp)
    llama_build(test-spacemit-f16-matvec4.cpp)
    target_include_directories(test-spacemit-f16-matvec4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-cpu)
    llama_build(test-spacemit-bf16-proj-q8.cpp)
    llama_build(test-spacemit-f32-proj-q8.cpp)
endif()
