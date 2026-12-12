// Immolate (CUDA port): search kernel + host driver.
// The filter is chosen at compile time: -DFILTER_FILE='"perkeo_observatory.cuh"'
// (CMake: -DFILTER=perkeo_observatory). A filter defines
//     __device__ i64 filter(instance* inst)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>

#ifndef FILTER_FILE
#define FILTER_FILE "perkeo_observatory.cuh"
#endif
#include FILTER_FILE  // pulls in functions.cuh -> instance.cuh -> ...

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t e_ = (call);                                                  \
        if (e_ != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,      \
                    __LINE__, cudaGetErrorString(e_));                            \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

// atomicMax for signed 64-bit values, built from atomicCAS.
__device__ inline void atomic_max_i64(i64* addr, i64 val) {
    u64* a = (u64*)addr;
    u64 old = *a, assumed;
    do {
        assumed = old;
        if ((i64)assumed >= val) break;
        old = atomicCAS(a, assumed, (u64)val);
    } while (old != assumed);
}

// Port of search.cl. Each thread walks seeds gid, gid+stride, gid+2*stride, ...
__global__ void search(char8 starting_seed, i64 num_seeds, i64* filter_cutoff) {
    i64 gid = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 stride = (i64)gridDim.x * blockDim.x;

    seed sd = s_new_c8(starting_seed);
    s_skip(&sd, gid);
    for (i64 i = gid; i < num_seeds; i += stride) {
        instance inst;
        i_init(&inst, sd);
        i64 score = filter(&inst);
        i64 cutoff = *(volatile i64*)filter_cutoff;
        if (score >= cutoff) {
            text s_str = s_to_string(&sd);
            printf("%s (%lld)\n", s_str.str, score);
#ifndef FIXED_FILTER_CUTOFF
            if (score > cutoff) atomic_max_i64(filter_cutoff, score);
#endif
        }
        s_skip(&sd, stride);
    }
}

static void print_help() {
    printf(
        "Valid command line arguments:\n"
        "-h        Shows this help dialog.\n"
        "-s <S>    Sets the starting seed to S. Defaults to empty seed. Use \"random\" for a random starting seed.\n"
        "-n <N>    Sets the number of seeds to search to N. Defaults to full seed pool.\n"
        "-c <C>    Sets the cutoff score for a seed to be printed to C. Defaults to 1.\n"
        "-d <D>    Sets the CUDA device ID to D. Defaults to 0.\n"
        "-g <G>    Sets the number of thread blocks to G. Defaults to 16.\n"
        "-t <T>    Sets the number of threads per block to T. Defaults to 128.\n"
        "\n--list_devices   Lists information about the detected CUDA devices.\n"
        "\nThe filter is selected at build time (see README).\n");
}

int main(int argc, char** argv) {
    printf("Immolate (CUDA port) based on Beta v1.0.1f.1\n");

    int deviceID = 0;
    int numBlocks = 16;
    int numThreads = 128;
    char8 startingSeed;
    memset(&startingSeed, 0, sizeof(startingSeed));
    i64 numSeeds = 2318107019761LL;
    i64 cutoff = 1;

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        bool hasVal = (i + 1 < argc);
        if (strcmp(a, "-h") == 0) {
            print_help();
            return 0;
        } else if (strcmp(a, "--list_devices") == 0) {
            int n = 0;
            CUDA_CHECK(cudaGetDeviceCount(&n));
            if (n == 0) printf("No CUDA devices found.\n");
            for (int d = 0; d < n; d++) {
                cudaDeviceProp p;
                CUDA_CHECK(cudaGetDeviceProperties(&p, d));
                int clk_khz = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, d));
                printf("Device ID %d\nName: %s\nCompute Units: %d\nClock Frequency: %dMHz\n",
                       d, p.name, p.multiProcessorCount, clk_khz / 1000);
            }
            return 0;
        } else if (strcmp(a, "-d") == 0 && hasVal) {
            deviceID = atoi(argv[++i]);
        } else if (strcmp(a, "-g") == 0 && hasVal) {
            numBlocks = atoi(argv[++i]);
        } else if (strcmp(a, "-t") == 0 && hasVal) {
            numThreads = atoi(argv[++i]);
        } else if (strcmp(a, "-n") == 0 && hasVal) {
            numSeeds = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(a, "-c") == 0 && hasVal) {
            cutoff = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(a, "-s") == 0 && hasVal) {
            const char* v = argv[++i];
            if (strcmp(v, "random") == 0) {
                srand((unsigned)time(NULL));
                const char chars[] = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
                for (int j = 0; j < 8; j++) startingSeed.s[j] = chars[rand() % 35];
            } else if (strlen(v) <= 8) {
                memset(&startingSeed, 0, sizeof(startingSeed));
                for (size_t j = 0; j < strlen(v); j++) startingSeed.s[j] = v[j];
            } else {
                printf("Warning: Inputted seed is not valid, ignoring...\n");
            }
        } else if (strcmp(a, "-f") == 0 || strcmp(a, "-p") == 0) {
            printf("Note: %s is not supported in the CUDA port (filter is chosen at build time).\n", a);
            if (hasVal) i++;
        }
    }

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        printf("No CUDA devices found.\n");
        return 0;
    }
    if (deviceID < 0 || deviceID >= deviceCount) {
        printf("Device ID %d not found.\n", deviceID);
        return 0;
    }
    CUDA_CHECK(cudaSetDevice(deviceID));

    // Big buffer for device-side printf. (The per-thread stack limit is left at the
    // default; the runtime raises it automatically to what the kernel needs.)
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 * 1024 * 1024));

    i64* d_cutoff = NULL;
    CUDA_CHECK(cudaMalloc(&d_cutoff, sizeof(i64)));
    CUDA_CHECK(cudaMemcpy(d_cutoff, &cutoff, sizeof(i64), cudaMemcpyHostToDevice));

    printf("Starting searcher...\n");
    clock_t begin = clock();
    search<<<numBlocks, numThreads>>>(startingSeed, numSeeds, d_cutoff);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());  // also flushes device printf
    clock_t end = clock();

    CUDA_CHECK(cudaFree(d_cutoff));
    printf("Done in %fs\n", (double)(end - begin) / CLOCKS_PER_SEC);
    return EXIT_SUCCESS;
}