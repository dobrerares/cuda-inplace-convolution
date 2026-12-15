// =============================================================================
// matrix_io.cpp  -  Implementation of the buffered reader / writer.
// See matrix_io.hpp for the file formats.
// =============================================================================
#include "matrix_io.hpp"

#include <stdexcept>  // std::runtime_error

namespace {
// Size of the I/O chunk. 1 MiB is big enough to make disk access fast and
// small enough to be irrelevant next to the matrix (it does not depend on N/M).
constexpr std::size_t BUFFER_SIZE = 1 << 20;
}  // namespace

// ---------------------------------------------------------------- InputReader

InputReader::InputReader(const std::string& path)
    : file_(nullptr), buffer_(nullptr), size_(0), pos_(0), path_(path)
{
    file_ = std::fopen(path.c_str(), "rb");  // "rb": no newline translation
    if (file_ == nullptr) {
        throw std::runtime_error("cannot open input file '" + path + "'");
    }
    buffer_ = new char[BUFFER_SIZE];  // dynamic allocation, freed in destructor
}

InputReader::~InputReader()
{
    delete[] buffer_;                       // free the chunk buffer
    if (file_ != nullptr) std::fclose(file_);  // close the file
}

bool InputReader::refill()
{
    // Read up to BUFFER_SIZE bytes. Returns false at end of file.
    size_ = std::fread(buffer_, 1, BUFFER_SIZE, file_);
    pos_ = 0;
    return size_ > 0;
}

long long InputReader::readInteger()
{
    // 1) Skip whitespace (spaces, tabs, '\n', '\r').
    for (;;) {
        if (pos_ == size_ && !refill()) {
            throw std::runtime_error("unexpected end of file in '" + path_ + "'");
        }
        const char ch = buffer_[pos_];
        if (ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') break;
        ++pos_;
    }

    // 2) Optional minus sign.
    bool negative = false;
    if (buffer_[pos_] == '-') {
        negative = true;
        ++pos_;
        if (pos_ == size_ && !refill()) {
            throw std::runtime_error("dangling '-' at end of '" + path_ + "'");
        }
    }

    // 3) Digits. A number may be split across two chunks, so refill as needed.
    if (buffer_[pos_] < '0' || buffer_[pos_] > '9') {
        throw std::runtime_error("invalid character in '" + path_ + "'");
    }
    long long value = 0;
    for (;;) {
        if (pos_ == size_ && !refill()) break;  // number ends exactly at EOF
        const char ch = buffer_[pos_];
        if (ch < '0' || ch > '9') break;        // number finished
        value = value * 10 + (ch - '0');
        ++pos_;
    }
    return negative ? -value : value;
}

void InputReader::readHeader(int& N, int& M, Pixel kernel[KERNEL_ELEMS])
{
    N = static_cast<int>(readInteger());   // number of rows of F
    M = static_cast<int>(readInteger());   // number of columns of F
    const long long n = readInteger();      // kernel rows
    const long long m = readInteger();      // kernel columns

    if (N <= 0 || M <= 0) {
        throw std::runtime_error("matrix dimensions must be positive");
    }
    if (n != KERNEL_SIZE || m != KERNEL_SIZE) {
        throw std::runtime_error("this program supports only a 3x3 kernel");
    }
    for (int t = 0; t < KERNEL_ELEMS; ++t) {  // kernel, row-major
        kernel[t] = static_cast<Pixel>(readInteger());
    }
}

void InputReader::readMatrix(Pixel* F, int N, int M)
{
    // size_t: N*M can be 100,000,000 - keep index arithmetic in 64 bits.
    const std::size_t count = static_cast<std::size_t>(N) * static_cast<std::size_t>(M);
    for (std::size_t idx = 0; idx < count; ++idx) {
        F[idx] = static_cast<Pixel>(readInteger());
    }
}

// ---------------------------------------------------------------- TextWriter

TextWriter::TextWriter(const std::string& path)
    : file_(nullptr), data_(nullptr), used_(0), path_(path)
{
    file_ = std::fopen(path.c_str(), "wb");  // "wb": '\n' stays '\n' on Windows too
    if (file_ == nullptr) {
        throw std::runtime_error("cannot open output file '" + path + "'");
    }
    data_ = new char[BUFFER_SIZE];
}

TextWriter::~TextWriter()
{
    // If close() was not called (e.g. an exception happened), still release
    // the resources. Errors are ignored here: destructors must not throw.
    if (file_ != nullptr) {
        if (used_ > 0) std::fwrite(data_, 1, used_, file_);
        std::fclose(file_);
    }
    delete[] data_;
}

void TextWriter::putChar(char ch)
{
    if (used_ == BUFFER_SIZE) flush();  // buffer full -> send it to the file
    data_[used_++] = ch;
}

void TextWriter::putInt(long long v)
{
    // Convert an integer to decimal text without sprintf (much faster).
    char digits[24];
    int count = 0;
    const bool negative = v < 0;
    unsigned long long u = negative ? 0ULL - static_cast<unsigned long long>(v)
                                    : static_cast<unsigned long long>(v);
    do {                                   // produce digits right-to-left
        digits[count++] = static_cast<char>('0' + u % 10);
        u /= 10;
    } while (u != 0);
    if (negative) putChar('-');
    while (count > 0) putChar(digits[--count]);  // emit them left-to-right
}

void TextWriter::flush()
{
    if (used_ > 0 && std::fwrite(data_, 1, used_, file_) != used_) {
        throw std::runtime_error("write error on '" + path_ + "' (disk full?)");
    }
    used_ = 0;
}

void TextWriter::close()
{
    if (file_ == nullptr) return;
    flush();
    const int rc = std::fclose(file_);
    file_ = nullptr;
    if (rc != 0) throw std::runtime_error("error while closing '" + path_ + "'");
}

// ---------------------------------------------------------------- writeMatrix

void writeMatrix(const std::string& path, const Pixel* F, int N, int M)
{
    TextWriter out(path);
    out.putInt(N);          // header line: "N M"
    out.putChar(' ');
    out.putInt(M);
    out.putChar('\n');
    for (int i = 0; i < N; ++i) {
        const Pixel* row = F + static_cast<std::size_t>(i) * M;  // start of row i
        for (int j = 0; j < M; ++j) {
            if (j > 0) out.putChar(' ');  // single space between values
            out.putInt(row[j]);
        }
        out.putChar('\n');                // one matrix row per text line
    }
    out.close();
}
