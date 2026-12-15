// =============================================================================
// convolution.hpp  -  The ONE place where the 3x3 convolution formula lives.
// -----------------------------------------------------------------------------
// Both the sequential program (compiled by g++) and the CUDA program (compiled
// by nvcc) include this header and call the very same function
// `convolvePixel`. Because both versions share this code and use integer
// arithmetic, any difference in output.txt can only come from a bug in how
// the data is moved around, never from the formula itself.
// =============================================================================
#ifndef CONVOLUTION_HPP
#define CONVOLUTION_HPP

// -----------------------------------------------------------------------------
// HOST_DEVICE: lets one function run on the CPU *and* on the GPU.
//   * nvcc defines __CUDACC__ and understands `__host__ __device__`, so it
//     compiles the function twice: once for the CPU, once for the GPU.
//   * g++ knows nothing about CUDA, so for g++ the macro expands to nothing
//     and the function is an ordinary C++ inline function.
// -----------------------------------------------------------------------------
#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// The problem fixes the convolution kernel size to k = n = m = 3.
constexpr int KERNEL_SIZE = 3;                         // rows/cols of kernel C
constexpr int KERNEL_ELEMS = KERNEL_SIZE * KERNEL_SIZE;  // 9 coefficients

// Every pixel and every coefficient is a plain `int`. Integer arithmetic is
// exact (no rounding), so the CPU and GPU results are bit-for-bit identical
// and the "output files must be identical" check is meaningful.
using Pixel = int;

// -----------------------------------------------------------------------------
// convolvePixel
//   Computes the new value of ONE pixel F[i][j].
//
//   up   -> ORIGINAL values of row i-1   (already virtually bordered/clamped)
//   mid  -> ORIGINAL values of row i
//   down -> ORIGINAL values of row i+1   (already virtually bordered/clamped)
//   j    -> column of the pixel, 0 <= j < M
//   M    -> number of columns
//   c    -> the 9 kernel coefficients, row-major: c[r*3 + s] == C[r][s]
//
//   The caller is responsible for giving us the right three rows (this is
//   what handles the TOP and BOTTOM virtual border). This function handles
//   the LEFT and RIGHT virtual border by clamping the column index.
//
//   IMPORTANT: the three rows must contain ORIGINAL (not yet filtered)
//   values. Guaranteeing that while writing into F in place is the whole
//   difficulty of this project - see docs/DOCUMENTATION.md, section 3.
// -----------------------------------------------------------------------------
HOST_DEVICE inline Pixel convolvePixel(const Pixel* up, const Pixel* mid,
                                       const Pixel* down, int j, int M,
                                       const Pixel* c)
{
    // Virtual bordering on the columns (clamping):
    //   f[i][-1] = f[i][0]      and      f[i][M] = f[i][M-1]
    const int jl = (j > 0) ? j - 1 : 0;          // left neighbour column
    const int jr = (j < M - 1) ? j + 1 : M - 1;  // right neighbour column

    // Exactly the formula from the problem statement, term by term:
    //   c[1*3+1] is C[1][1], c[0*3+1] is C[0][1], and so on.
    return mid[j]   * c[1 * 3 + 1]    // f[i  ][j  ] * c[1][1]
         + up[j]    * c[0 * 3 + 1]    // f[i-1][j  ] * c[0][1]
         + mid[jl]  * c[1 * 3 + 0]    // f[i  ][j-1] * c[1][0]
         + up[jl]   * c[0 * 3 + 0]    // f[i-1][j-1] * c[0][0]
         + down[j]  * c[2 * 3 + 1]    // f[i+1][j  ] * c[2][1]
         + mid[jr]  * c[1 * 3 + 2]    // f[i  ][j+1] * c[1][2]
         + down[jr] * c[2 * 3 + 2]    // f[i+1][j+1] * c[2][2]
         + up[jr]   * c[0 * 3 + 2]    // f[i-1][j+1] * c[0][2]
         + down[jl] * c[2 * 3 + 0];   // f[i+1][j-1] * c[2][0]
}

#endif  // CONVOLUTION_HPP
