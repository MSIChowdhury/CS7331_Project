cmake_minimum_required(VERSION 3.22)
project(blackwell_lidar_study LANGUAGES CXX CUDA)

# ============================================================
# Blackwell LiDAR Perception Study CUDA build
# Target hardware: RTX 5080 (GB203, sm_100)
# ============================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES "100")

find_package(CUDAToolkit 12.8 REQUIRED)
find_package(PCL QUIET COMPONENTS io registration filters)

set(CUDA_SOURCES
    src/kernels/voxel_icp.cu
    src/kernels/kdtree_icp.cu
    src/kernels/voxel_nodsm_icp.cu
    src/kernels/fingerprint.cu
)

set(CUDA_HEADERS
    src/kernels/voxel_icp.cuh
    src/kernels/precision_icp.cuh
)

add_library(blackwell_lidar_kernels SHARED ${CUDA_SOURCES})
target_include_directories(blackwell_lidar_kernels
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src/kernels
        ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(blackwell_lidar_kernels PUBLIC CUDA::cudart CUDA::cuda_driver)
target_compile_options(blackwell_lidar_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -gencode=arch=compute_100,code=sm_100
        -O3
        -Xptxas=-v
    >
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(PCL_FOUND)
    add_executable(pcl_icp_baseline src/baselines/pcl_icp.cpp)
    target_include_directories(pcl_icp_baseline PRIVATE ${PCL_INCLUDE_DIRS})
    target_link_libraries(pcl_icp_baseline PRIVATE ${PCL_LIBRARIES})
    target_compile_definitions(pcl_icp_baseline PRIVATE ${PCL_DEFINITIONS})
    message(STATUS "PCL found: building pcl_icp_baseline")
else()
    message(STATUS "PCL not found: skipping pcl_icp_baseline")
endif()

install(TARGETS blackwell_lidar_kernels LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(FILES ${CUDA_HEADERS} DESTINATION include/blackwell_lidar_study)

message(STATUS "==================================")
message(STATUS "Blackwell LiDAR study build")
message(STATUS "  CUDA:          ${CUDAToolkit_VERSION}")
message(STATUS "  Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  PCL:           ${PCL_FOUND}")
message(STATUS "==================================")
