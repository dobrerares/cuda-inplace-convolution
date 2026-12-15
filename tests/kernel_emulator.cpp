// =============================================================================
// tests/kernel_emulator.cpp  -  Test the CUDA kernels WITHOUT a GPU.
// -----------------------------------------------------------------------------
// This is a testing tool, not part of the graded programs. It compiles the
// REAL kernel code from src/conv_kernels.cuh with an ordinary C++ compiler by
// "faking" the few CUDA features the kernels use:
//
//   CUDA feature            emulated with
//   ----------------------  --------------------------------------------------
//   one GPU thread          one std::thread
//   threadIdx / blockIdx    thread_local variables set before the kernel body
//   __syncthreads()         std::barrier shared by the threads of one block
//   __constant__ memory     an ordinary global array
//   kernel<<<g, b>>>(...)   launch(g, b, ...) creates g*b std::threads
//
// Blocks of the same kernel run CONCURRENTLY (all threads at once), so if one
// block could disturb another block's data, the test would catch it.
//
// It then compares the in-place result with a brute-force, out-of-place
// reference written directly from the problem's formula, for many matrix
// shapes, strip counts and block sizes (including 1x1, 1xM and Nx1).
//
// Built with ThreadSanitizer (make emulator-test), it ALSO reports every
// pair of accesses to the same memory location (one being a write) that are
// not ordered by a barrier or a kernel boundary = every data race. Zero TSan
// reports + all comparisons PASS => the in-place scheme is race-free.
//
// Build & run:  make emulator-test      (needs g++ with C++20 for std::barrier)
// =============================================================================
#include <barrier>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// ---- Fake the CUDA keywords ---------------------------------------------
#define __global__
#define __device__
#define __host__
#define __constant__
#define __shared__

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 threadIdx;          // differs per emulated thread
static thread_local dim3 blockIdx;           // differs per emulated block
static dim3 blockDim;                        // same for the whole launch
static dim3 gridDim;                         // same for the whole launch
static thread_local std::barrier<>* blockBarrier = nullptr;  // barrier of my block

static void __syncthreads() { blockBarrier->arrive_and_wait(); }

#include "../src/convolution.hpp"

// Dynamic shared memory. A real GPU gives every block its own copy; here we
// have only one, so launches that use it run their blocks one after another.
static const int SHARED_CAPACITY = 1 << 16;
Pixel sharedRows[SHARED_CAPACITY];

#include "../src/conv_kernels.cuh"

// ---- Fake kernel launch: grid x block std::threads ------------------------
template <class Body>
static void launch(int grid, int block, bool blocksConcurrently, Body body)
{
    gridDim = dim3(grid);
    blockDim = dim3(block);
    auto runBlock = [&](int b) {
        std::barrier<> barrier(block);       // __syncthreads() for this block
        std::vector<std::thread> threads;
        for (int t = 0; t < block; ++t) {
            threads.emplace_back([&, b, t] {
                blockIdx = dim3(b);
                threadIdx = dim3(t);
                blockBarrier = &barrier;
                body();
            });
        }
        for (auto& th : threads) th.join();
    };
    if (blocksConcurrently) {
        std::vector<std::thread> blocks;
        for (int b = 0; b < grid; ++b) blocks.emplace_back(runBlock, b);
        for (auto& th : blocks) th.join();
    } else {
        for (int b = 0; b < grid; ++b) runBlock(b);
    }
}

// ---- Reference: out-of-place, straight from the problem statement ---------
static std::vector<Pixel> reference(const std::vector<Pixel>& F, int N, int M, const Pixel* c)
{
    auto f = [&](int i, int j) {  // f with virtual border (clamping)
        i = i < 0 ? 0 : (i >= N ? N - 1 : i);
        j = j < 0 ? 0 : (j >= M ? M - 1 : j);
        return F[static_cast<std::size_t>(i) * M + j];
    };
    std::vector<Pixel> out(F.size());
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < M; ++j)
            out[static_cast<std::size_t>(i) * M + j] =
                f(i, j) * c[4] + f(i - 1, j) * c[1] + f(i, j - 1) * c[3] + f(i - 1, j - 1) * c[0] +
                f(i + 1, j) * c[7] + f(i, j + 1) * c[5] + f(i + 1, j + 1) * c[8] +
                f(i - 1, j + 1) * c[2] + f(i + 1, j - 1) * c[6];
    return out;
}

// ---- One test case: returns true if the in-place GPU algorithm is correct --
static bool runCase(int N, int M, int desiredStrips, int block, bool rowsInShared, unsigned seed)
{
    std::mt19937 rng(seed);
    std::vector<Pixel> F(static_cast<std::size_t>(N) * M);
    for (auto& v : F) v = static_cast<Pixel>(rng() % 256);
    for (int t = 0; t < KERNEL_ELEMS; ++t) c_kernel[t] = static_cast<Pixel>(rng() % 11) - 5;
    const std::vector<Pixel> expected = reference(F, N, M, c_kernel);

    const StripLayout layout = makeStripLayout(N, desiredStrips);
    std::vector<Pixel> halos(2 * static_cast<std::size_t>(layout.strips) * M);
    std::vector<Pixel> globalRows(rowsInShared ? 0 : 3 * static_cast<std::size_t>(layout.strips) * M);
    if (rowsInShared && 3 * M > SHARED_CAPACITY) return false;

    Pixel* dF = F.data();
    // Kernel 1 (2 blocks of 32 threads, grid-stride loop covers the rest).
    launch(2, 32, true, [&] {
        saveStripHalosKernel(dF, N, M, layout.rowsPerStrip, layout.strips, halos.data());
    });
    // Kernel 2 (one block per strip).
    launch(layout.strips, block, !rowsInShared, [&] {
        convolveStripsKernel(dF, N, M, layout.rowsPerStrip, halos.data(),
                             rowsInShared ? nullptr : globalRows.data(), rowsInShared);
    });

    const bool ok = (F == expected);
    std::printf("%s  N=%-4d M=%-4d strips=%-3d (R=%-3d) block=%-3d rows=%s\n", ok ? "PASS" : "FAIL",
                N, M, layout.strips, layout.rowsPerStrip, block, rowsInShared ? "shared" : "global");
    return ok;
}

int main()
{
    const int shapes[][2] = {{1, 1}, {1, 9}, {9, 1}, {2, 2}, {3, 3}, {10, 10},
                             {37, 53}, {64, 40}, {100, 7}, {7, 100}, {33, 65}};
    const int stripCounts[] = {1, 2, 3, 7, 16};
    const int blocks[] = {32, 64};

    int failures = 0, total = 0;

    // "--strips auto" rule: min(hardware blocks, ceil(N / 32)), at least 1.
    const int autoCases[][3] = {{10, 100, 1}, {32, 100, 1}, {33, 100, 2}, {1000, 100, 32},
                                {10000, 168, 168}, {10000, 1000, 313}, {1, 5, 1}};
    for (const auto& a : autoCases) {
        ++total;
        const int got = autoStripCount(a[0], a[1]);
        const bool ok = got == a[2];
        if (!ok) ++failures;
        std::printf("%s  autoStripCount(N=%d, hardwareBlocks=%d) = %d (expected %d)\n",
                    ok ? "PASS" : "FAIL", a[0], a[1], got, a[2]);
    }

    unsigned seed = 1;
    for (const auto& shape : shapes)
        for (int strips : stripCounts)
            for (int block : blocks)
                for (int shared = 0; shared <= 1; ++shared) {
                    ++total;
                    if (!runCase(shape[0], shape[1], strips, block, shared != 0, seed++)) ++failures;
                }
    std::printf("\n%d / %d cases passed\n", total - failures, total);
    return failures == 0 ? 0 : 1;
}
