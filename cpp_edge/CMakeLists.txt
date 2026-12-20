cmake_minimum_required(VERSION 3.18)
project(mawna_edge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_ONNXRUNTIME "Enable ONNX Runtime C++ inference backend" ON)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

set(CORE_SOURCES
    src/preprocess.cpp
    src/yolo_postprocess.cpp
    src/astar_core.cpp
    src/c_api.cpp
)

if(ENABLE_ONNXRUNTIME)
    if(EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
        message(STATUS "Found ONNX Runtime C++ SDK at: ${ORT_ROOT}")
        list(APPEND CORE_SOURCES src/onnx_engine.cpp)
    else()
        message(WARNING "ONNX Runtime SDK not found at ${ORT_ROOT}; building without ONNX Runtime backend.")
        set(ENABLE_ONNXRUNTIME OFF)
    endif()
endif()

add_library(mawna_core SHARED ${CORE_SOURCES})
set_target_properties(mawna_core PROPERTIES PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(mawna_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(mawna_core PRIVATE MAWNA_CORE_EXPORTS)

if(MSVC)
    target_compile_options(mawna_core PRIVATE /O2 /W3)
else()
    target_compile_options(mawna_core PRIVATE -O3 -Wall -Wextra)
    if(MINGW)
        target_link_options(mawna_core PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endif()

if(ENABLE_ONNXRUNTIME)
    target_include_directories(mawna_core PUBLIC "${ORT_ROOT}/include")
    target_compile_definitions(mawna_core PUBLIC MAWNA_HAS_ONNXRUNTIME=1)
    if(WIN32)
        if(MINGW)
            target_compile_definitions(mawna_core PUBLIC _stdcall=__stdcall)
            target_link_libraries(mawna_core PUBLIC "${ORT_ROOT}/lib/onnxruntime.dll")
        else()
            target_link_libraries(mawna_core PUBLIC "${ORT_ROOT}/lib/onnxruntime.lib")
        endif()
    else()
        target_link_libraries(mawna_core PUBLIC "${ORT_ROOT}/lib/libonnxruntime.so")
    endif()
endif()

add_executable(mawna_edge_bench src/main_bench.cpp)
target_link_libraries(mawna_edge_bench PRIVATE mawna_core)
if(MSVC)
    target_compile_options(mawna_edge_bench PRIVATE /O2 /W3)
else()
    target_compile_options(mawna_edge_bench PRIVATE -O3 -Wall -Wextra)
    if(MINGW)
        target_link_options(mawna_edge_bench PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endif()

if(ENABLE_ONNXRUNTIME AND WIN32)
    add_custom_command(TARGET mawna_edge_bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_ROOT}/lib/onnxruntime.dll"
            "$<TARGET_FILE_DIR:mawna_edge_bench>/onnxruntime.dll"
        COMMENT "Copying onnxruntime.dll beside executable"
    )
endif()
