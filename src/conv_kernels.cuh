// =============================================================================
// conv_kernels.cuh  -  The two CUDA kernels of the in-place convolution.
// -----------------------------------------------------------------------------
// Read docs/DOCUMENTATION.md (sections 2 and 3) for pictures of this scheme.
//
// BIG PICTURE
// -----------
// The matrix is cut into S horizontal STRIPS of R consecutive, full-width
// rows (the last strip may be shorter). CUDA block number s owns strip s:
//
//        +-----------------------------+
//        |  strip 0  -> block 0        |  rows 0 .. R-1
//        +-----------------------------+
//        |  strip 1  -> block 1        |  rows R .. 2R-1
//        +-----------------------------+
//        |  ...                        |
//        +-----------------------------+
//
// Inside its strip a block walks DOWN one row at a time (like the sequential
// program). The threads of the block share the work of a row: thread t
// handles columns t, t + B, t + 2B, ... (B = threads per block). This is the
// "thread aggregation": one thread computes many elements, so a fixed,
// GPU-sized number of threads can process a matrix of any size.
//
// WHY IN-PLACE IS DANGEROUS ON A GPU
// ----------------------------------
// Thousands of threads write into F at the same time. If a thread read a
// neighbour AFTER another thread overwrote it, it would use a filtered value
// instead of the original one (a "race condition"). We avoid every race with:
//
//   (1) saveStripHalosKernel - runs FIRST, before anything is overwritten. For
//       each strip it saves the ORIGINAL row just above the strip and the
//       ORIGINAL row just below it (they belong to neighbouring strips, which
//       will overwrite them). Kernel launches on the same stream run one
//       after the other, so kernel (2) starts only when (1) has finished.
//
//   (2) convolveStripsKernel - each block keeps 3 row buffers of length M:
//           prev = original row i-1,  curr = original row i,
//           next = original row i+1 (filled during step i, used in step i+1)
//       and separates "steps" with __syncthreads() (a barrier for all threads
//       of the block). A block only ever WRITES rows of its own strip, and it
//       only READS rows of other strips through the saved halos.
//
// Auxiliary memory: S * (2 halo rows + 3 working rows) * M integers. S is
// bounded by the GPU size (how many blocks fit on the GPU at once), NOT by
// the input, so the extra space is O(M) = O(n). By default S is also limited
// to ceil(N / 32), which keeps the extra space <= ~16 % of F. See section 5.
// =============================================================================
#ifndef CONV_KERNELS_CUH
#define CONV_KERNELS_CUH

#include <cstddef>

#include "convolution.hpp"  // convolvePixel, Pixel, KERNEL_ELEMS

// The 9 kernel coefficients live in CONSTANT memory: a small, cached,
// read-only memory that is ideal when every thread reads the same values.
// The host fills it with cudaMemcpyToSymbol before launching the kernels.
__constant__ Pixel c_kernel[KERNEL_ELEMS];

// -----------------------------------------------------------------------------
// Helper: rows covered by strip s are [stripBegin, stripEnd).
// -----------------------------------------------------------------------------
__host__ __device__ inline int stripBegin(int s, int rowsPerStrip)
{
    return s * rowsPerStrip;
}
__host__ __device__ inline int stripEnd(int s, int rowsPerStrip, int N)
{
    const int end = (s + 1) * rowsPerStrip;
    return (end < N) ? end : N;
}

// -----------------------------------------------------------------------------
// StripLayout: how the N rows are split into strips (computed on the host).
//   desiredStrips is clamped to [1, N]; rowsPerStrip = ceil(N / strips);
//   strips is then recomputed so that no strip is empty.
//   Example: N = 10, desiredStrips = 4 -> rowsPerStrip = 3, strips = 4
//            (rows 0-2, 3-5, 6-8, 9).
// -----------------------------------------------------------------------------
struct StripLayout {
    int strips;        // number of strips = number of blocks of kernel 2
    int rowsPerStrip;  // R: rows per strip (the last strip may have fewer)
};

// -----------------------------------------------------------------------------
// MIN_ROWS_PER_STRIP and autoStripCount: how many strips "--strips auto" uses.
//
//   S = min( hardwareBlocks ,  ceil(N / MIN_ROWS_PER_STRIP) )
//
//   * hardwareBlocks = blocks the GPU can run at the same time
//     (blocks per SM x number of SMs). More strips would not run in parallel.
//   * Every strip costs 5 rows of auxiliary memory (2 halos + 3 working rows)
//     and 2 halo rows of extra copying. Asking for at least 32 rows per strip
//     keeps the auxiliary memory <= 5/32 (about 16 %) of the matrix even for
//     small matrices, and spreads each block's fixed set-up cost over >= 32 rows.
// -----------------------------------------------------------------------------
constexpr int MIN_ROWS_PER_STRIP = 32;

inline int autoStripCount(int N, int hardwareBlocks)
{
    const int byRows = (N + MIN_ROWS_PER_STRIP - 1) / MIN_ROWS_PER_STRIP;  // ceil(N / 32)
    const int s = (hardwareBlocks < byRows) ? hardwareBlocks : byRows;
    return (s < 1) ? 1 : s;
}

inline StripLayout makeStripLayout(int N, int desiredStrips)
{
    StripLayout layout;
    int s = desiredStrips;
    if (s < 1) s = 1;                                        // at least one strip
    if (s > N) s = N;                                        // at least one row per strip
    layout.rowsPerStrip = (N + s - 1) / s;                   // ceil(N / s)
    layout.strips = (N + layout.rowsPerStrip - 1) / layout.rowsPerStrip;  // no empty strip
    return layout;
}

// -----------------------------------------------------------------------------
// KERNEL 1: saveStripHalosKernel
// -----------------------------------------------------------------------------
// For every strip s it copies two ORIGINAL rows into `halos`:
//     halos[(2s  )*M + j] = F[above][j],  above = max(first row - 1, 0)
//     halos[(2s+1)*M + j] = F[below][j],  below = min(last row + 1, N - 1)
// The max/min implement the top/bottom virtual border (clamping): for strip 0
// the row "above" is row 0 itself, for the last strip the row "below" is
// row N-1 itself.
//
// Thread mapping: a 1D "grid-stride loop" over all numStrips*M elements.
// Each thread starts at its global index and jumps by the total number of
// threads in the grid, so any grid size covers any amount of work.
// -----------------------------------------------------------------------------
__global__ void saveStripHalosKernel(const Pixel* F, int N, int M,
                                     int rowsPerStrip, int numStrips,
                                     Pixel* halos)
{
    const std::size_t total = static_cast<std::size_t>(numStrips) * M;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int s = static_cast<int>(idx / M);   // which strip
        const int j = static_cast<int>(idx % M);   // which column

        const int first = stripBegin(s, rowsPerStrip);
        const int last = stripEnd(s, rowsPerStrip, N) - 1;
        const int above = (first > 0) ? first - 1 : 0;      // clamp at top
        const int below = (last < N - 1) ? last + 1 : N - 1; // clamp at bottom

        halos[(2 * static_cast<std::size_t>(s)) * M + j] =
            F[static_cast<std::size_t>(above) * M + j];
        halos[(2 * static_cast<std::size_t>(s) + 1) * M + j] =
            F[static_cast<std::size_t>(below) * M + j];
    }
}

// -----------------------------------------------------------------------------
// KERNEL 2: convolveStripsKernel
// -----------------------------------------------------------------------------
// Launch with gridDim.x = numStrips blocks (block s <-> strip s).
//
//   F             : the matrix, overwritten in place
//   halos         : output of kernel 1 (2 rows per strip)
//   globalRows    : 3*M*numStrips integers in global memory, used for the
//                   working rows when rowsInShared == false
//   rowsInShared  : true  -> the 3 working rows live in SHARED memory (fast
//                            on-chip memory of the block; needs 3*M*4 bytes
//                            of dynamic shared memory at launch)
//                   false -> they live in `globalRows` (works for any M)
// -----------------------------------------------------------------------------
__global__ void convolveStripsKernel(Pixel* F, int N, int M, int rowsPerStrip,
                                     const Pixel* halos, Pixel* globalRows,
                                     bool rowsInShared)
{
    // Dynamic shared memory: its size is given in the <<< >>> launch.
    extern __shared__ Pixel sharedRows[];

    const int s = blockIdx.x;                          // my strip
    const int first = stripBegin(s, rowsPerStrip);     // my first row
    if (first >= N) return;                            // empty strip (whole block leaves together)
    const int end = stripEnd(s, rowsPerStrip, N);      // one past my last row

    // Pick where my three working rows live (same choice for the whole block).
    Pixel* rows = rowsInShared ? sharedRows
                               : globalRows + static_cast<std::size_t>(s) * 3 * M;
    Pixel* prev = rows;           // original row i-1
    Pixel* curr = rows + M;       // original row i
    Pixel* next = rows + 2 * M;   // original row i+1 (being filled)

    const Pixel* haloAbove = halos + (2 * static_cast<std::size_t>(s)) * M;
    const Pixel* haloBelow = halos + (2 * static_cast<std::size_t>(s) + 1) * M;

    // Copy the 9 coefficients from constant memory into registers once.
    Pixel c[KERNEL_ELEMS];
    for (int t = 0; t < KERNEL_ELEMS; ++t) c[t] = c_kernel[t];

    // ---- Initialisation --------------------------------------------------
    // prev := original row above the strip (saved by kernel 1)
    // curr := original first row of the strip (nobody has written it yet)
    for (int j = threadIdx.x; j < M; j += blockDim.x) {
        prev[j] = haloAbove[j];
        curr[j] = F[static_cast<std::size_t>(first) * M + j];
    }
    __syncthreads();  // all of prev/curr is filled before anyone reads it

    // ---- Sweep down the strip, one row per step ------------------------
    for (int i = first; i < end; ++i) {
        // Original row i+1: still untouched inside F if it belongs to my strip
        // (I write it only in the NEXT step), otherwise the saved halo.
        const Pixel* down = (i + 1 < end) ? F + static_cast<std::size_t>(i + 1) * M
                                          : haloBelow;
        Pixel* out = F + static_cast<std::size_t>(i) * M;  // row i (to overwrite)

        // Each thread handles columns threadIdx.x, +blockDim.x, +2*blockDim.x...
        for (int j = threadIdx.x; j < M; j += blockDim.x) {
            // Reads : prev, curr (buffers) and down (row i+1 / halo).
            // Writes: out[j] (row i of F) and next[j].
            // Nobody reads row i of F in this step and nobody reads `next`
            // in this step, so these writes cannot disturb any reader.
            const Pixel value = convolvePixel(prev, curr, down, j, M, c);
            next[j] = down[j];   // keep the original row i+1 for the next step
            out[j] = value;      // in-place write of the filtered pixel
        }

        // Barrier: (a) every thread has finished reading prev/curr/down, so
        // `prev` may be recycled and row i+1 may now be overwritten;
        // (b) every value written into `next` is visible to all threads.
        __syncthreads();

        // Rotate the three buffers (just pointer swaps, no copying):
        //   prev <- curr,  curr <- next,  next <- old prev (free to reuse)
        Pixel* recycled = prev;
        prev = curr;
        curr = next;
        next = recycled;
    }
}

#endif  // CONV_KERNELS_CUH
