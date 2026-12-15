// =============================================================================
// matrix_io.hpp  -  Reading date.txt and writing output.txt
// -----------------------------------------------------------------------------
// File format of date.txt (plain text, numbers separated by whitespace):
//
//     N M                  <- matrix size: N rows, M columns
//     n m                  <- kernel size: must be 3 3
//     c00 c01 c02          <- kernel C, n rows of m integers
//     c10 c11 c12
//     c20 c21 c22
//     f00 f01 ... f0,M-1   <- matrix F, N rows of M integers
//     ...
//     fN-1,0 ...  fN-1,M-1
//
// File format of output.txt:
//
//     N M
//     <N rows of M integers, separated by one space, each row ends in '\n'>
//
// Why not just use std::ifstream >> value ?
//   A 10000 x 10000 matrix is 100 million numbers (~360 MB of text). The
//   standard streams are slow for that (tens of seconds), so we use a tiny
//   hand-written buffered parser. It reads the file in 1 MiB chunks, so the
//   extra memory it needs is CONSTANT - it never loads the whole file and
//   never creates a second copy of the matrix.
//
// Memory ownership:
//   The reader does NOT allocate the matrix. The caller allocates it (with
//   new[], cudaMallocHost or cudaMallocManaged - whatever it wants) and gives
//   us a pointer. This keeps "who owns which memory" crystal clear.
// =============================================================================
#ifndef MATRIX_IO_HPP
#define MATRIX_IO_HPP

#include <cstddef>
#include <cstdio>
#include <string>

#include "convolution.hpp"  // Pixel, KERNEL_SIZE, KERNEL_ELEMS

// -----------------------------------------------------------------------------
// InputReader - streams integers out of date.txt.
// Usage:
//     InputReader in("date.txt");
//     in.readHeader(N, M, kernel);   // 1) sizes + kernel
//     Pixel* F = new Pixel[N*M];     // 2) caller allocates the matrix
//     in.readMatrix(F, N, M);        // 3) we fill it
// -----------------------------------------------------------------------------
class InputReader {
public:
    explicit InputReader(const std::string& path);  // opens file (throws on error)
    ~InputReader();                                 // closes file, frees buffer

    // Not copyable: the object owns a FILE* and a buffer.
    InputReader(const InputReader&) = delete;
    InputReader& operator=(const InputReader&) = delete;

    // Reads "N M", "n m" and the 3x3 kernel. Throws if n != 3 or m != 3.
    void readHeader(int& N, int& M, Pixel kernel[KERNEL_ELEMS]);

    // Reads N*M integers, row by row, into F[0 .. N*M-1].
    void readMatrix(Pixel* F, int N, int M);

private:
    bool refill();     // loads the next chunk of the file into buffer_
    long long readInteger();  // parses the next (possibly negative) integer

    std::FILE* file_;      // the open input file
    char* buffer_;         // fixed-size chunk buffer (BUFFER_SIZE bytes)
    std::size_t size_;     // how many valid bytes are in buffer_
    std::size_t pos_;      // index of the next unread byte in buffer_
    std::string path_;     // kept only for error messages
};

// -----------------------------------------------------------------------------
// TextWriter - writes integers / characters to a text file through a fixed
// 1 MiB buffer (constant extra memory, much faster than fprintf per number).
// Used by writeMatrix() and by the input generator.
// -----------------------------------------------------------------------------
class TextWriter {
public:
    explicit TextWriter(const std::string& path);  // opens file (throws on error)
    ~TextWriter();                                 // flushes + closes if still open

    TextWriter(const TextWriter&) = delete;
    TextWriter& operator=(const TextWriter&) = delete;

    void putChar(char ch);       // append one character
    void putInt(long long v);    // append an integer in decimal
    void close();                // flush everything and close (throws on error)

private:
    void flush();                // write the buffer contents to the file

    std::FILE* file_;      // the open output file
    char* data_;           // fixed-size buffer
    std::size_t used_;     // bytes currently stored in data_
    std::string path_;     // kept only for error messages
};

// -----------------------------------------------------------------------------
// writeMatrix - writes "N M" and then the matrix to `path` (output.txt).
// -----------------------------------------------------------------------------
void writeMatrix(const std::string& path, const Pixel* F, int N, int M);

#endif  // MATRIX_IO_HPP
