cmake_minimum_required(VERSION 3.16)
project(depth_anything_v3_deepstream LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED gstreamer-1.0 gstreamer-video-1.0)

find_package(CUDAToolkit REQUIRED)

# DeepStream root (adjust if needed)
set(DEEPSTREAM_ROOT /opt/nvidia/deepstream/deepstream-8.0)

add_executable(depth_anything_v3_deepstream
    src/main.cpp
    src/probes/depth_probe.cpp
    src/pipeline/pipeline_builder.cpp
    src/utils_cuda/depth.cu
    src/utils_cuda/depth_percentile.cu
)

set_target_properties(depth_anything_v3_deepstream PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(depth_anything_v3_deepstream PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GST_INCLUDE_DIRS}
    ${DEEPSTREAM_ROOT}/sources/includes
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_directories(depth_anything_v3_deepstream PRIVATE
    ${GST_LIBRARY_DIRS}
    ${DEEPSTREAM_ROOT}/lib
)

target_compile_options(depth_anything_v3_deepstream PRIVATE
    ${GST_CFLAGS_OTHER}
)

target_link_libraries(depth_anything_v3_deepstream PRIVATE
    ${GST_LIBRARIES}
    nvdsgst_meta
    nvds_meta
    nvbufsurface
    CUDA::cudart
)
