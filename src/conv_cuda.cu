// =============================================================================
// conv_cuda.cu  -  CUDA in-place 3x3 convolution (host / CPU side).
// -----------------------------------------------------------------------------
// The GPU kernels are in conv_kernels.cuh. This file:
//   1. parses the command line (which variant to run),
//   2. reads date.txt into the matrix,
//   3. moves the matrix to the GPU, launches the two kernels, moves it back,
//   4. writes output.txt and prints the timings.
//
// Usage:
//   conv_cuda [--block B] [--strips S|auto] [--memory pageable|pinned|managed]
//             [--rows auto|shared|global] [--input date.txt] [--output output.txt]
//
//   --block   threads per block (multiple of 32, 32..1024). Default 256.
//   --strips  how many horizontal strips (= CUDA blocks). "auto" (default) =
//             as many blocks as the GPU can run at the same time, but at
//             least 32 rows per strip (see autoStripCount).
//   --memory  where the host copy of F lives:
//               pageable : new[] on the host + cudaMalloc on the GPU (classic)
//               pinned   : cudaMallocHost (page-locked -> faster transfers)
//               managed  : cudaMallocManaged - ONE allocation visible to both
//                          CPU and GPU; no second copy of F exists at all
//   --rows    where each block keeps its 3 working rows:
//               shared : on-chip shared memory (only if 3*M*4 bytes fit)
//               global : GPU global memory (works for any M)
//               auto   : shared if it fits, otherwise global (default)
// =============================================================================
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "conv_kernels.cuh"  // the kernels + convolution.hpp
#include "matrix_io.hpp"     // InputReader, writeMatrix
#include "timer.hpp"         // Stopwatch, ResultLine

// -----------------------------------------------------------------------------
// CUDA_CHECK: every CUDA runtime call returns an error code. This macro checks
// it and, on failure, prints the file, line and message, then stops.
// -----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t err_ = (call);                                        \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n",         \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// -----------------------------------------------------------------------------
// Program options (one "variant / config" of the CUDA implementation).
// -----------------------------------------------------------------------------
enum class MemoryMode { Pageable, Pinned, Managed };
enum class RowsMode { Auto, Shared, Global };

struct Options {
    int block = 256;                    // threads per block
    int strips = 0;                     // 0 means "auto"
    MemoryMode memory = MemoryMode::Pinned;
    RowsMode rows = RowsMode::Auto;
    std::string input = "date.txt";
    std::string output = "output.txt";
};

static const char* toString(MemoryMode m)
{
    return m == MemoryMode::Pageable ? "pageable" : (m == MemoryMode::Pinned ? "pinned" : "managed");
}

static void usage(const char* prog)
{
    std::fprintf(stderr,
                 "usage: %s [--block B] [--strips S|auto] [--memory pageable|pinned|managed]\n"
                 "          [--rows auto|shared|global] [--input date.txt] [--output output.txt]\n",
                 prog);
    std::exit(2);
}

static Options parseOptions(int argc, char** argv)
{
    Options o;
    for (int a = 1; a < argc; ++a) {
        const std::string key = argv[a];
        if (a + 1 >= argc) usage(argv[0]);           // every option needs a value
        const std::string val = argv[++a];
        if (key == "--block") {
            o.block = std::atoi(val.c_str());
        } else if (key == "--strips") {
            if (val == "auto") {
                o.strips = 0;                                   // 0 = automatic
            } else {
                char* end = nullptr;
                const long s = std::strtol(val.c_str(), &end, 10);
                if (end == val.c_str() || *end != '\0' || s < 1 || s > 1000000) {
                    std::fprintf(stderr, "error: --strips must be 'auto' or a number >= 1\n");
                    std::exit(2);
                }
                o.strips = static_cast<int>(s);
            }
        } else if (key == "--memory") {
            if (val == "pageable") o.memory = MemoryMode::Pageable;
            else if (val == "pinned") o.memory = MemoryMode::Pinned;
            else if (val == "managed") o.memory = MemoryMode::Managed;
            else usage(argv[0]);
        } else if (key == "--rows") {
            if (val == "auto") o.rows = RowsMode::Auto;
            else if (val == "shared") o.rows = RowsMode::Shared;
            else if (val == "global") o.rows = RowsMode::Global;
            else usage(argv[0]);
        } else if (key == "--input") {
            o.input = val;
        } else if (key == "--output") {
            o.output = val;
        } else {
            usage(argv[0]);
        }
    }
    if (o.block < 32 || o.block > 1024 || o.block % 32 != 0) {
        std::fprintf(stderr, "error: --block must be a multiple of 32 in [32, 1024]\n");
        std::exit(2);
    }
    if (o.strips < 0) {
        std::fprintf(stderr, "error: --strips must be positive or 'auto'\n");
        std::exit(2);
    }
    return o;
}

// -----------------------------------------------------------------------------
// prefetchManaged: ask the driver to move managed memory to `device`
// (a GPU id, or cudaCpuDeviceId for the host) ahead of time. The function
// signature changed in CUDA 13, hence the #if.
// -----------------------------------------------------------------------------
static void prefetchManaged(const void* ptr, std::size_t bytes, int device)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location = {};
    location.type = (device == cudaCpuDeviceId) ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    location.id = (device == cudaCpuDeviceId) ? 0 : device;
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, location, 0, 0));
#else
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, device, 0));
#endif
    CUDA_CHECK(cudaDeviceSynchronize());
}

int main(int argc, char** argv)
{
    const Options opt = parseOptions(argc, argv);

    try {
        Stopwatch total;    // whole program
        Stopwatch section;  // one phase at a time

        // =====================================================================
        // 0) CUDA initialisation. The first CUDA call creates the "context"
        //    (driver start-up, ~100-500 ms). cudaFree(0) does nothing else, so
        //    it isolates this one-off cost in its own measurement.
        // =====================================================================
        CUDA_CHECK(cudaFree(0));
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        int concurrentManaged = 0;  // can the CPU and GPU share managed memory + prefetch?
        CUDA_CHECK(cudaDeviceGetAttribute(&concurrentManaged, cudaDevAttrConcurrentManagedAccess, device));
        const double initMs = section.elapsedMs();

        // =====================================================================
        // 1) Read the input. The host matrix is allocated according to the
        //    memory mode, then filled straight from the file.
        // =====================================================================
        section.restart();
        InputReader in(opt.input);
        int N = 0, M = 0;
        Pixel kernel[KERNEL_ELEMS];
        in.readHeader(N, M, kernel);
        const std::size_t count = static_cast<std::size_t>(N) * M;
        const std::size_t matrixBytes = count * sizeof(Pixel);

        Pixel* hostF = nullptr;    // matrix as seen by the CPU
        Pixel* deviceF = nullptr;  // matrix as seen by the GPU
        if (opt.memory == MemoryMode::Pageable) {
            hostF = new Pixel[count];                                 // ordinary C++ heap
        } else if (opt.memory == MemoryMode::Pinned) {
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&hostF), matrixBytes));  // page-locked
        } else {
            CUDA_CHECK(cudaMallocManaged(reinterpret_cast<void**>(&hostF), matrixBytes));  // unified
            deviceF = hostF;  // the SAME pointer works on CPU and GPU
        }
        in.readMatrix(hostF, N, M);
        const double readMs = section.elapsedMs();

        // =====================================================================
        // 2) Choose the launch configuration.
        // =====================================================================
        // Threads per block: never more than needed to cover one row
        // (a 10-column matrix does not need 256 threads per row).
        const int roundedM = ((M + 31) / 32) * 32;                // M rounded up to a warp
        const int block = (opt.block < roundedM) ? opt.block : roundedM;

        // Working rows: shared memory if 3 rows fit in one block's shared memory.
        const std::size_t sharedBytesNeeded = 3 * static_cast<std::size_t>(M) * sizeof(Pixel);
        const bool sharedFits = sharedBytesNeeded <= prop.sharedMemPerBlock;
        if (opt.rows == RowsMode::Shared && !sharedFits) {
            std::fprintf(stderr, "error: 3 rows of M=%d need %zu bytes of shared memory, the GPU "
                                 "allows %zu per block; use --rows global\n",
                         M, sharedBytesNeeded, static_cast<std::size_t>(prop.sharedMemPerBlock));
            return 2;
        }
        const bool rowsInShared = (opt.rows == RowsMode::Shared) ||
                                  (opt.rows == RowsMode::Auto && sharedFits);
        const std::size_t dynamicShared = rowsInShared ? sharedBytesNeeded : 0;

        // Number of strips (= blocks of kernel 2).
        int strips = opt.strips;
        if (strips == 0) {
            // "auto": as many blocks as can be resident on the GPU at the same
            // time (occupancy API) -> one "wave" of blocks, every SM busy...
            int blocksPerSM = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocksPerSM, convolveStripsKernel, block, dynamicShared));
            if (blocksPerSM < 1) blocksPerSM = 1;
            // ...but never fewer than MIN_ROWS_PER_STRIP rows per strip.
            strips = autoStripCount(N, blocksPerSM * prop.multiProcessorCount);
        }
        const StripLayout layout = makeStripLayout(N, strips);    // clamp to [1, N], no empty strip
        strips = layout.strips;
        const int rowsPerStrip = layout.rowsPerStrip;

        // =====================================================================
        // 3) Device allocations: the matrix (unless managed) + the O(M) buffers.
        // =====================================================================
        section.restart();
        if (opt.memory != MemoryMode::Managed) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&deviceF), matrixBytes));
        }
        Pixel* halos = nullptr;       // 2 rows per strip
        Pixel* globalRows = nullptr;  // 3 rows per strip (only if not in shared memory)
        const std::size_t haloBytes = 2 * static_cast<std::size_t>(strips) * M * sizeof(Pixel);
        const std::size_t rowsBytes = rowsInShared ? 0 : 3 * static_cast<std::size_t>(strips) * M * sizeof(Pixel);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&halos), haloBytes));
        if (!rowsInShared) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&globalRows), rowsBytes));
        CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, kernel, sizeof(kernel)));  // kernel -> constant memory
        const double allocMs = section.elapsedMs();

        // =====================================================================
        // 4) Host -> Device transfer of the matrix.
        // =====================================================================
        section.restart();
        if (opt.memory == MemoryMode::Managed) {
            // Move the pages to the GPU in one go (if the platform supports it;
            // otherwise they migrate on first access inside the kernel).
            if (concurrentManaged) prefetchManaged(deviceF, matrixBytes, device);
        } else {
            CUDA_CHECK(cudaMemcpy(deviceF, hostF, matrixBytes, cudaMemcpyHostToDevice));
        }
        const double h2dMs = section.elapsedMs();

        // =====================================================================
        // 5) The two kernels. Timed with CUDA events (GPU-side clock).
        // =====================================================================
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        const std::size_t haloElems = static_cast<std::size_t>(strips) * M;
        int haloBlocks = static_cast<int>((haloElems + 255) / 256);
        const int haloBlocksMax = prop.multiProcessorCount * 32;   // grid-stride loop does the rest
        if (haloBlocks > haloBlocksMax) haloBlocks = haloBlocksMax;

        CUDA_CHECK(cudaEventRecord(start));
        // Kernel 1: save the original boundary rows of every strip.
        saveStripHalosKernel<<<haloBlocks, 256>>>(deviceF, N, M, rowsPerStrip, strips, halos);
        CUDA_CHECK(cudaGetLastError());
        // Kernel 2: one block per strip sweeps down and overwrites its rows.
        convolveStripsKernel<<<strips, block, dynamicShared>>>(deviceF, N, M, rowsPerStrip,
                                                                halos, globalRows, rowsInShared);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));   // wait until the GPU is done
        float kernelMsF = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernelMsF, start, stop));
        const double kernelMs = kernelMsF;

        // =====================================================================
        // 6) Device -> Host transfer of the result.
        // =====================================================================
        section.restart();
        if (opt.memory == MemoryMode::Managed) {
            if (concurrentManaged) prefetchManaged(hostF, matrixBytes, cudaCpuDeviceId);
            else CUDA_CHECK(cudaDeviceSynchronize());   // pages come back on CPU access
        } else {
            CUDA_CHECK(cudaMemcpy(hostF, deviceF, matrixBytes, cudaMemcpyDeviceToHost));
        }
        const double d2hMs = section.elapsedMs();

        // =====================================================================
        // 7) Write output.txt.
        // =====================================================================
        section.restart();
        writeMatrix(opt.output, hostF, N, M);
        const double writeMs = section.elapsedMs();

        // =====================================================================
        // 8) Free everything (every allocation has exactly one matching free).
        // =====================================================================
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(halos));
        if (globalRows) CUDA_CHECK(cudaFree(globalRows));
        if (opt.memory == MemoryMode::Pageable) {
            delete[] hostF;
            CUDA_CHECK(cudaFree(deviceF));
        } else if (opt.memory == MemoryMode::Pinned) {
            CUDA_CHECK(cudaFreeHost(hostF));
            CUDA_CHECK(cudaFree(deviceF));
        } else {
            CUDA_CHECK(cudaFree(hostF));  // managed: one allocation, one free
        }

        // ---- Report ----------------------------------------------------------
        const long long auxBytes = static_cast<long long>(haloBytes + rowsBytes + dynamicShared * strips);
        const double totalMs = total.elapsedMs();
        std::printf("GPU: %s (%d SMs, compute capability %d.%d)\n", prop.name,
                    prop.multiProcessorCount, prop.major, prop.minor);
        std::printf("config: memory=%s rows=%s block=%d strips=%d rows_per_strip=%d\n",
                    toString(opt.memory), rowsInShared ? "shared" : "global", block, strips, rowsPerStrip);
        std::printf("cuda: N=%d M=%d init=%.2f read=%.2f alloc=%.2f h2d=%.2f kernel=%.3f d2h=%.2f "
                    "write=%.2f total=%.2f ms\n",
                    N, M, initMs, readMs, allocMs, h2dMs, kernelMs, d2hMs, writeMs, totalMs);
        std::printf("memory: matrix=%zu bytes, auxiliary=%lld bytes (%.3f%% of the matrix)\n",
                    matrixBytes, auxBytes, 100.0 * static_cast<double>(auxBytes) / static_cast<double>(matrixBytes));

        ResultLine result;
        result.add("program", std::string("cuda"));
        result.add("N", N);
        result.add("M", M);
        result.add("memory", std::string(toString(opt.memory)));
        result.add("rows", std::string(rowsInShared ? "shared" : "global"));
        result.add("block", block);
        result.add("strips", strips);
        result.add("rows_per_strip", rowsPerStrip);
        result.add("init_ms", initMs);
        result.add("read_ms", readMs);
        result.add("alloc_ms", allocMs);
        result.add("h2d_ms", h2dMs);
        result.add("kernel_ms", kernelMs);
        result.add("d2h_ms", d2hMs);
        result.add("write_ms", writeMs);
        result.add("total_ms", totalMs);
        result.add("matrix_bytes", static_cast<long long>(matrixBytes));
        result.add("aux_bytes", auxBytes);
        std::string gpuName = prop.name;                  // "NVIDIA GeForce RTX 3060"
        for (char& ch : gpuName) if (ch == ' ') ch = '_';  // -> no spaces inside key=value
        result.add("gpu", gpuName);
        result.print();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
