cmake_minimum_required(VERSION 3.22)
project(pcr_bandit LANGUAGES CXX CUDA)

# ============================================================
# CMakeLists.txt — PCR-Bandit CUDA Kernel Build System
# ============================================================
# Targets BOTH sm_80 (LEAP2 A100) and sm_100 (RTX 5080).
# NEVER change these arch flags — dual target is required for
# the architecture transfer study.
# ============================================================

set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)

# ── CUDA compute capabilities ─────────────────────────────────
# sm_80  = A100 (GA100, Ampere)   — LEAP2
# sm_100 = RTX 5080 (GB203, Blackwell) — dev machine
# BOTH must be compiled to enable zero-shot transfer study
set(CMAKE_CUDA_ARCHITECTURES "80;100")

# ── Dependencies ──────────────────────────────────────────────
find_package(CUDAToolkit 12.8 REQUIRED)

# Optional: PCL for baseline (cpp baseline only)
find_package(PCL QUIET COMPONENTS io registration filters)

# ── Source files ──────────────────────────────────────────────
set(CUDA_SOURCES
    src/kernels/voxel_icp.cu
    src/kernels/fingerprint.cu
)

set(CUDA_HEADERS
    src/kernels/voxel_icp.cuh
    src/kernels/precision_icp.cuh
)

# ── Main CUDA library ─────────────────────────────────────────
add_library(pcr_bandit_kernels SHARED ${CUDA_SOURCES})
target_include_directories(pcr_bandit_kernels
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src/kernels
        ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(pcr_bandit_kernels
    PUBLIC CUDA::cudart CUDA::cuda_driver
)

# Compilation flags
target_compile_options(pcr_bandit_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        --generate-code arch=compute_80,code=sm_80
        --generate-code arch=compute_100,code=sm_100
        -O3
        -Xptxas -v     # verbose PTX stats for roofline analysis
    >
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# ── PCL baseline (optional) ───────────────────────────────────
if(PCL_FOUND)
    add_executable(pcl_icp_baseline src/baselines/pcl_icp.cpp)
    target_include_directories(pcl_icp_baseline PRIVATE ${PCL_INCLUDE_DIRS})
    target_link_libraries(pcl_icp_baseline PRIVATE ${PCL_LIBRARIES})
    target_compile_definitions(pcl_icp_baseline PRIVATE ${PCL_DEFINITIONS})
    message(STATUS "PCL found — building pcl_icp_baseline")
else()
    message(STATUS "PCL not found — skipping pcl_icp_baseline (install libpcl-dev)")
endif()

# ── Install ───────────────────────────────────────────────────
install(TARGETS pcr_bandit_kernels
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES ${CUDA_HEADERS} DESTINATION include/pcr_bandit)

# ── Summary ───────────────────────────────────────────────────
message(STATUS "==================================")
message(STATUS "PCR-Bandit build configuration:")
message(STATUS "  CUDA:         ${CUDAToolkit_VERSION}")
message(STATUS "  Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  PCL:          ${PCL_FOUND}")
message(STATUS "==================================")
