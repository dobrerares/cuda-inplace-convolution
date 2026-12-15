// =============================================================================
// compare_files.cpp  -  Correctness verifier: are two output files identical?
// -----------------------------------------------------------------------------
// Usage:   compare_files <reference_file> <candidate_file>
// Example: compare_files output_seq.txt output.txt
//
// Prints "PASS" and exits with code 0 if the files are byte-for-byte equal.
// Prints "FAIL" (with the line/column of the first difference) and exits
// with code 1 otherwise. Exit code 2 means a file could not be read.
//
// Both programs (sequential and CUDA) write the matrix with the same
// writeMatrix() function and compute with integers, so a correct CUDA run
// must produce EXACTLY the same bytes. A byte comparison is therefore the
// strictest possible check (stricter than comparing numbers with a tolerance).
//
// The files are compared in 1 MiB chunks, so even two 600 MB files need only
// 2 MiB of memory.
// =============================================================================
#include <cstdio>
#include <cstring>
#include <string>

// Result of a comparison, filled in by compareFiles().
struct CompareResult {
    bool identical = false;        // true if both files have exactly the same bytes
    bool ioError = false;          // true if a file could not be opened/read
    long long bytesCompared = 0;   // how many bytes were equal before stopping
    long long line = 0;            // 1-based line of the first difference
    long long column = 0;          // 1-based column (character) of the first difference
    std::string message;           // human-readable explanation
};

// -----------------------------------------------------------------------------
// compareFiles - THE dedicated file-comparison function required by the task.
// -----------------------------------------------------------------------------
CompareResult compareFiles(const std::string& pathA, const std::string& pathB)
{
    CompareResult result;
    std::FILE* a = std::fopen(pathA.c_str(), "rb");
    std::FILE* b = std::fopen(pathB.c_str(), "rb");
    if (a == nullptr || b == nullptr) {
        result.ioError = true;
        result.message = "cannot open '" + (a == nullptr ? pathA : pathB) + "'";
        if (a) std::fclose(a);
        if (b) std::fclose(b);
        return result;
    }

    const std::size_t CHUNK = 1 << 20;   // 1 MiB per read
    char* bufA = new char[CHUNK];
    char* bufB = new char[CHUNK];
    long long line = 1, column = 1;      // position tracker for the report

    for (;;) {
        const std::size_t na = std::fread(bufA, 1, CHUNK, a);
        const std::size_t nb = std::fread(bufB, 1, CHUNK, b);
        const std::size_t common = (na < nb) ? na : nb;

        // Fast path: whole chunk equal -> just update the line counter.
        if (na == nb && std::memcmp(bufA, bufB, na) == 0) {
            for (std::size_t k = 0; k < na; ++k) {
                if (bufA[k] == '\n') { ++line; column = 1; } else { ++column; }
            }
            result.bytesCompared += static_cast<long long>(na);
            if (na == 0) {               // both files ended at the same time
                result.identical = true;
                result.message = "files are identical";
                break;
            }
            continue;
        }

        // Slow path: find the exact first differing byte inside this chunk.
        std::size_t k = 0;
        while (k < common && bufA[k] == bufB[k]) {
            if (bufA[k] == '\n') { ++line; column = 1; } else { ++column; }
            ++k;
        }
        result.bytesCompared += static_cast<long long>(k);
        result.line = line;
        result.column = column;
        if (k < common) {
            result.message = "first difference at line " + std::to_string(line) +
                             ", column " + std::to_string(column);
        } else {
            result.message = "one file is shorter (ends at line " + std::to_string(line) + ")";
        }
        break;
    }

    delete[] bufA;
    delete[] bufB;
    std::fclose(a);
    std::fclose(b);
    return result;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <reference_file> <candidate_file>\n", argv[0]);
        return 2;
    }
    const CompareResult r = compareFiles(argv[1], argv[2]);
    if (r.ioError) {
        std::printf("ERROR %s\n", r.message.c_str());
        return 2;
    }
    std::printf("%s %s (%lld bytes compared)\n", r.identical ? "PASS" : "FAIL",
                r.message.c_str(), r.bytesCompared);
    return r.identical ? 0 : 1;
}
