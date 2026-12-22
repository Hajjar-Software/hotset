cmake_minimum_required(VERSION 3.21)
project(hotset_llama C CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp source tree")
set(HOTSET_CAPI "" CACHE FILEPATH "hotset_capi library to link: hotset_capi.dll.lib, libhotset_capi.so or .dylib")
if(NOT LLAMA_CPP_DIR OR NOT HOTSET_CAPI)
    message(FATAL_ERROR "set LLAMA_CPP_DIR to a llama.cpp checkout and HOTSET_CAPI to the built hotset_capi library")
endif()

# hotset-speculate needs llama-common's speculative API (llama.cpp b12992 or
# a compatible later version); hotset-generate needs only llama.h, so older
# checkouts build it with HOTSET_SPECULATE=OFF.
option(HOTSET_SPECULATE "build hotset-speculate (needs llama-common from llama.cpp b12992)" ON)
if(HOTSET_SPECULATE)
    # An older checkout would otherwise fail deep inside the build. Compiling
    # the sources that call llama-common, without linking, tests every call.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    try_compile(HOTSET_SPECULATIVE_API ${CMAKE_BINARY_DIR}/speculative-api
        SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/speculate.cpp ${CMAKE_CURRENT_SOURCE_DIR}/hotset_params.cpp
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_CURRENT_SOURCE_DIR};${CMAKE_CURRENT_SOURCE_DIR}/../../crates/capi/include;${LLAMA_CPP_DIR}/include;${LLAMA_CPP_DIR}/common;${LLAMA_CPP_DIR}/ggml/include"
        CXX_STANDARD 17
        OUTPUT_VARIABLE probe)
    unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
    if(NOT HOTSET_SPECULATIVE_API)
        file(WRITE ${CMAKE_BINARY_DIR}/speculative-api.log "${probe}")
        message(FATAL_ERROR "hotset-speculate does not compile against ${LLAMA_CPP_DIR}; it needs the speculative API "
                            "of llama.cpp b12992: check out b12992 or later, or pass -DHOTSET_SPECULATE=OFF to build "
                            "hotset-generate alone. The compiler's output is in ${CMAKE_BINARY_DIR}/speculative-api.log")
    endif()
endif()

# hotset-server is llama.cpp's llama-server with its model loading hooked,
# so it needs the same llama-common.
option(HOTSET_SERVER "build hotset-server (needs HOTSET_SPECULATE)" OFF)
if(HOTSET_SERVER AND NOT HOTSET_SPECULATE)
    message(FATAL_ERROR "HOTSET_SERVER needs HOTSET_SPECULATE=ON")
endif()

set(CMAKE_CXX_STANDARD 17)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(opt LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_APP LLAMA_OPENSSL LLAMA_CURL)
    set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_COMMON ${HOTSET_SPECULATE} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ${HOTSET_SERVER} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ${HOTSET_SERVER} CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_library(hotset_llama STATIC hotset_llama.cpp)
target_include_directories(hotset_llama PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../crates/capi/include)
target_link_libraries(hotset_llama PUBLIC llama ggml ${HOTSET_CAPI})

add_executable(hotset-generate generate.cpp)
target_link_libraries(hotset-generate PRIVATE hotset_llama)
if(WIN32)
    target_link_libraries(hotset-generate PRIVATE psapi)
endif()

if(HOTSET_SPECULATE)
    add_executable(hotset-speculate speculate.cpp hotset_params.cpp)
    target_link_libraries(hotset-speculate PRIVATE hotset_llama llama-common)
endif()

if(HOTSET_SERVER)
    # The server loads its model through the hooks in server.cpp. The renamed
    # server-context library links only into hotset-server: llama-server and
    # llama-cli of this build tree would not link.
    target_compile_definitions(server-context PRIVATE
        common_init_from_params=hotset_server_init
        common_base_params_to_speculative=hotset_server_spec_params)
    add_executable(hotset-server server.cpp hotset_params.cpp)
    target_link_libraries(hotset-server PRIVATE hotset_llama llama-server-impl)
endif()
