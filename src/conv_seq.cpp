// =============================================================================
// conv_seq.cpp  -  SEQUENTIAL (CPU, one thread) in-place 3x3 convolution.
// -----------------------------------------------------------------------------
// This is the reference ("baseline") implementation:
//   * its output.txt is the ground truth every CUDA run is compared against;
//   * its execution time is T_seq in Speedup = T_seq / T_par.
//
// Usage:   conv_seq [input=date.txt] [output=output.txt]
//
// ---------------------------------------------------------------------------
// THE IN-PLACE PROBLEM (why we need two small row buffers)
// ---------------------------------------------------------------------------
// We overwrite F row by row, from top to bottom. To compute row i we need
// the ORIGINAL values of rows i-1, i and i+1:
//
//      row i-1  : already overwritten in the previous step  -> keep a COPY
//      row i    : we are about to overwrite it               -> keep a COPY
//      row i+1  : not touched yet, still original            -> read F directly
//
// So two vectors of length M are enough:
//      prevRow = original row i-1
//      currRow = original row i
// After finishing row i we swap the two pointers (O(1), no copying) and copy
// the still-original row i+1 into the buffer that just became free.
//
// Extra memory: 2 * M integers  ->  O(M) = O(n).  No temporary matrix.
// =============================================================================
#include <algorithm>  // std::copy, std::swap
#include <cstdio>
#include <exception>
#include <string>

#include "convolution.hpp"  // convolvePixel, Pixel, KERNEL_ELEMS
#include "matrix_io.hpp"    // InputReader, writeMatrix
#include "timer.hpp"        // Stopwatch, ResultLine

// -----------------------------------------------------------------------------
// convolveInPlaceSequential
//   F      : N x M matrix stored row-major (F[i*M + j] is row i, column j).
//            On return it contains the filtered image (postcondition).
//   kernel : 9 coefficients, row-major.
//   Returns the number of bytes of auxiliary memory it used (for the report).
// -----------------------------------------------------------------------------
static long long convolveInPlaceSequential(Pixel* F, int N, int M,
                                           const Pixel kernel[KERNEL_ELEMS])
{
    // The two O(M) auxiliary vectors (dynamic allocation, as required).
    Pixel* prevRow = new Pixel[M];   // original values of row i-1
    Pixel* currRow = new Pixel[M];   // original values of row i

    // Before row 0: the virtual row -1 equals row 0 (top border clamping),
    // so BOTH buffers start as copies of the original row 0.
    std::copy(F, F + M, currRow);
    std::copy(F, F + M, prevRow);

    for (int i = 0; i < N; ++i) {
        Pixel* outRow = F + static_cast<std::size_t>(i) * M;  // row i inside F

        // Row i+1: still original inside F. For the last row the virtual
        // row N equals row N-1 (bottom border clamping) = currRow.
        const Pixel* nextRow = (i + 1 < N) ? outRow + M : currRow;

        // Compute and overwrite row i. Reads only prevRow / currRow / nextRow,
        // never outRow, so writing outRow[j] cannot corrupt later columns.
        for (int j = 0; j < M; ++j) {
            outRow[j] = convolvePixel(prevRow, currRow, nextRow, j, M, kernel);
        }

        // Slide the window down by one row.
        if (i + 1 < N) {
            std::swap(prevRow, currRow);                   // prevRow := original row i
            std::copy(outRow + M, outRow + 2 * M, currRow); // currRow := original row i+1
        }
    }

    delete[] prevRow;  // release the auxiliary vectors
    delete[] currRow;
    return 2LL * M * static_cast<long long>(sizeof(Pixel));
}

int main(int argc, char** argv)
{
    const std::string inputPath = (argc > 1) ? argv[1] : "date.txt";
    const std::string outputPath = (argc > 2) ? argv[2] : "output.txt";

    try {
        Stopwatch total;  // measures the whole program (minus process start-up)

        // ---- 1) Read the input file ------------------------------------
        Stopwatch section;
        InputReader in(inputPath);
        int N = 0, M = 0;
        Pixel kernel[KERNEL_ELEMS];
        in.readHeader(N, M, kernel);
        Pixel* F = new Pixel[static_cast<std::size_t>(N) * M];  // THE matrix (the only one)
        in.readMatrix(F, N, M);
        const double readMs = section.elapsedMs();

        // ---- 2) Convolution (the part we really want to compare) --------
        section.restart();
        const long long auxBytes = convolveInPlaceSequential(F, N, M, kernel);
        const double computeMs = section.elapsedMs();

        // ---- 3) Write the result -----------------------------------------
        section.restart();
        writeMatrix(outputPath, F, N, M);
        const double writeMs = section.elapsedMs();

        delete[] F;

        const long long matrixBytes = static_cast<long long>(N) * M * static_cast<long long>(sizeof(Pixel));
        std::printf("sequential: N=%d M=%d  read=%.2f ms  compute=%.2f ms  write=%.2f ms  total=%.2f ms\n",
                    N, M, readMs, computeMs, writeMs, total.elapsedMs());
        std::printf("memory: matrix=%lld bytes, auxiliary=%lld bytes (2 rows)\n", matrixBytes, auxBytes);

        ResultLine result;
        result.add("program", std::string("seq"));
        result.add("N", N);
        result.add("M", M);
        result.add("read_ms", readMs);
        result.add("compute_ms", computeMs);
        result.add("write_ms", writeMs);
        result.add("total_ms", total.elapsedMs());
        result.add("matrix_bytes", matrixBytes);
        result.add("aux_bytes", auxBytes);
        result.print();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
