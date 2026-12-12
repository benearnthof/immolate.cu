cmake_minimum_required(VERSION 3.24)

project(Immolate LANGUAGES CXX CUDA)

# Filter to compile in: any <name>.cuh next to immolate.cu that defines
#   __device__ i64 filter(instance* inst)
set(FILTER "perkeo_observatory" CACHE STRING "Filter header (without .cuh) to compile in")

add_executable(${PROJECT_NAME} immolate.cu)

set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_STANDARD 14
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES native)

target_compile_definitions(${PROJECT_NAME} PRIVATE FILTER_FILE="${FILTER}.cuh")

# --fmad=false is required: the Lua RNG/pseudohash must use separately rounded
# double operations, so fused multiply-add would change results.
target_compile_options(${PROJECT_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
