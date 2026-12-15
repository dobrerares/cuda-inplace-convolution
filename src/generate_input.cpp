// =============================================================================
// generate_input.cpp  -  Creates date.txt with random numbers.
// -----------------------------------------------------------------------------
// Usage:   generate_input N M [seed] [output_path]
// Example: generate_input 1000 1000 42 date.txt
//
//   * Matrix values  : random integers in [0, 255]   (like grayscale pixels)
//   * Kernel values  : random integers in [-5, 5]
//   * The same seed always produces the same file, on every OS and compiler,
//     because we use the raw output of std::mt19937 (whose sequence is fixed
//     by the C++ standard) instead of std::uniform_int_distribution (whose
//     algorithm differs between standard libraries).
//
// Memory: the matrix is NEVER stored. Numbers are generated and written one
// at a time through a 1 MiB buffer, so even 10000 x 10000 needs ~1 MiB RAM.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>

#include "matrix_io.hpp"  // TextWriter, KERNEL_SIZE
#include "timer.hpp"      // Stopwatch

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s N M [seed] [output_path=date.txt]\n", argv[0]);
        return 2;
    }
    const long long N = std::atoll(argv[1]);                         // rows
    const long long M = std::atoll(argv[2]);                         // columns
    const unsigned seed = (argc > 3) ? static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10)) : 42u;
    const std::string path = (argc > 4) ? argv[4] : "date.txt";

    if (N <= 0 || M <= 0 || N * M > 2000000000LL) {
        std::fprintf(stderr, "error: need 0 < N, 0 < M and N*M <= 2e9\n");
        return 2;
    }

    try {
        Stopwatch timer;
        std::mt19937 rng(seed);  // Mersenne Twister, deterministic for a given seed
        TextWriter out(path);

        // Line 1: matrix size.  Line 2: kernel size.
        out.putInt(N); out.putChar(' '); out.putInt(M); out.putChar('\n');
        out.putInt(KERNEL_SIZE); out.putChar(' '); out.putInt(KERNEL_SIZE); out.putChar('\n');

        // Kernel C: 3 rows of 3 integers in [-5, 5].
        for (int r = 0; r < KERNEL_SIZE; ++r) {
            for (int s = 0; s < KERNEL_SIZE; ++s) {
                if (s > 0) out.putChar(' ');
                out.putInt(static_cast<long long>(rng() % 11) - 5);
            }
            out.putChar('\n');
        }

        // Matrix F: N rows of M integers in [0, 255].
        for (long long i = 0; i < N; ++i) {
            for (long long j = 0; j < M; ++j) {
                if (j > 0) out.putChar(' ');
                out.putInt(static_cast<long long>(rng() % 256));
            }
            out.putChar('\n');
        }
        out.close();

        std::printf("generated %s: N=%lld M=%lld kernel=3x3 seed=%u (%.1f ms)\n",
                    path.c_str(), N, M, seed, timer.elapsedMs());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
