// Immolate (CUDA port): search kernel + host driver.
// The filter is chosen at compile time: -DFILTER_FILE='"perkeo_observatory.cuh"'
// (CMake: -DFILTER=perkeo_observatory). A filter defines
//     __device__ i64 filter(instance* inst)
// A filter header may instead provide its own multi-kernel search by defining
// HAS_STAGED_SEARCH and staged_search(), see perkeo_observatory_staged.cuh.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <chrono>
#include <cuda_runtime.h>
#include "cuda_check.cuh"

#ifndef FILTER_FILE
#define FILTER_FILE "perkeo_observatory.cuh"
#endif
#include FILTER_FILE  // pulls in functions.cuh -> instance.cuh -> ...
#include "search.cuh"

__global__ void search(i64 first, i64 end, i64* filter_cutoff) {
    i64 gid = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    i64 stride = (i64)gridDim.x * blockDim.x;
    search_thread(gid, stride, first, end, filter_cutoff);
}

// Rank of a seed string in search order (inverse of seed_from_rank), or -1 if invalid.
static i64 rank_of_seed(const char* v) {
    const char chars[] = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const size_t len = strlen(v);
    if (len > 8) return -1;
    i64 offset = 0, count = 1, value = 0;
    for (size_t j = 0; j < len; j++) {
        const char* p = strchr(chars, v[j]);
        if (!p) return -1;
        offset += count;               // seeds shorter than j+1 characters
        value += (p - chars) * count;  // first character is the least significant digit
        count *= NUM_CHARS;
    }
    return offset + value;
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
        "-b <B>    Staged filters only: seeds per batch. Defaults to 560 per thread.\n"
        "\n--list_devices   Lists information about the detected CUDA devices.\n"
        "\nThe filter is selected at build time (see README).\n");
}

int main(int argc, char** argv) {
    printf("Immolate (CUDA port) based on Beta v1.0.1f.1\n");

    int deviceID = 0;
    int numBlocks = 16;
    int numThreads = 128;
    i64 firstRank = 0;  // the empty seed
    const i64 poolSize = 2318107019761LL;
    i64 numSeeds = poolSize;
    i64 cutoff = 1;
    i64 batchSize = 0;  // staged filters only, 0 = automatic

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
        } else if (strcmp(a, "-b") == 0 && hasVal) {
            batchSize = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(a, "-c") == 0 && hasVal) {
            cutoff = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(a, "-s") == 0 && hasVal) {
            const char* v = argv[++i];
            char random_seed[9] = {0};
            if (strcmp(v, "random") == 0) {
                srand((unsigned)time(NULL));
                const char chars[] = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
                for (int j = 0; j < 8; j++) random_seed[j] = chars[rand() % 35];
                v = random_seed;
            }
            const i64 rank = rank_of_seed(v);
            if (rank >= 0) firstRank = rank;
            else printf("Warning: Inputted seed is not valid, ignoring...\n");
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

    // Never run past the last 8-character seed.
    if (numSeeds > poolSize - firstRank) numSeeds = poolSize - firstRank;

#ifndef HAS_STAGED_SEARCH
    i64* d_cutoff = NULL;
    CUDA_CHECK(cudaMalloc(&d_cutoff, sizeof(i64)));
    CUDA_CHECK(cudaMemcpy(d_cutoff, &cutoff, sizeof(i64), cudaMemcpyHostToDevice));
#endif

    printf("Starting searcher...\n");
    // Wall clock: clock() only counts CPU time, which can miss time spent waiting on the GPU.
    const auto begin = std::chrono::steady_clock::now();
#ifdef HAS_STAGED_SEARCH
    staged_search(numBlocks, numThreads, firstRank, firstRank + numSeeds, batchSize, cutoff);
#else
    if (batchSize != 0) printf("Note: -b only applies to staged filters.\n");
    search<<<numBlocks, numThreads>>>(firstRank, firstRank + numSeeds, d_cutoff);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());  // also flushes device printf
#endif
    const auto end = std::chrono::steady_clock::now();

#ifndef HAS_STAGED_SEARCH
    CUDA_CHECK(cudaFree(d_cutoff));
#endif
    printf("Done in %fs\n", std::chrono::duration<double>(end - begin).count());
    return EXIT_SUCCESS;
}