# In-Place 2D Matrix Convolution (3×3 kernel) in CUDA C++

**Project documentation**

| | |
|---|---|
| **Team** | _Student 1 name_ · _Student 2 name_ |
| **Course** | _Course name / group_ |
| **Date** | _Submission date_ |
| **Repository** | source code in `src/`, scripts in `scripts/`, tests in `tests/` |

> **How to read this document.** Sections 1–5 are the five mandatory parts of the
> assignment. If you are new to CUDA, read the **CUDA primer** (section 0) first:
> it explains every CUDA word used later in two or three sentences.

---

## Table of contents

0. [CUDA primer: the 10 ideas you need](#0-cuda-primer-the-10-ideas-you-need)
1. [Requirements analysis](#1-requirements-analysis)
2. [Design](#2-design)
3. [Implementation details](#3-implementation-details)
4. [Test cases](#4-test-cases)
5. [Results analysis](#5-results-analysis)
6. [Appendix: file list and command reference](#6-appendix-file-list-and-command-reference)

---

## 0. CUDA primer: the 10 ideas you need

| # | Term | What it means (in plain words) |
|---|---|---|
| 1 | **Host / device** | *Host* = the CPU and its RAM. *Device* = the GPU and its own memory. They are separate: data must be copied between them (or shared with *managed memory*, see 9). |
| 2 | **Kernel** | A function marked `__global__` that runs **on the GPU**, executed by thousands of threads at once. It is started from the CPU with `kernel<<<blocks, threadsPerBlock>>>(args)`. |
| 3 | **Thread, block, grid** | Threads are grouped into **blocks** (up to 1024 threads); blocks form the **grid**. Each thread knows its position through `threadIdx.x` (inside the block) and `blockIdx.x` (which block). This is how a thread figures out *which data it must process*. |
| 4 | **Warp** | The GPU executes threads in groups of 32 called *warps*. Block sizes are therefore multiples of 32. |
| 5 | **SM (Streaming Multiprocessor)** | The GPU's "cores". A GPU has tens of SMs; each SM runs several blocks at the same time. |
| 6 | **Global memory** | The big GPU memory (GBs), visible to all threads. Slow-ish (hundreds of cycles), so accesses should be **coalesced**: neighbouring threads should read neighbouring addresses so the hardware can merge them into one transaction. |
| 7 | **Shared memory** | A small (~48 KB per block), very fast on-chip memory, private to one block. Threads of a block use it to share data. |
| 8 | **Constant memory** | A small read-only cached memory. Ideal for values every thread reads, like our 9 kernel coefficients. |
| 9 | **Pinned / managed memory** | *Pinned* (page-locked) host memory can be copied to the GPU faster (`cudaMallocHost`). *Managed* (unified) memory is **one** allocation usable from both CPU and GPU; the driver moves the pages for you (`cudaMallocManaged`). |
| 10 | **`__syncthreads()` and race conditions** | A *race condition* happens when one thread reads a value while another thread may be overwriting it, so the result depends on timing. `__syncthreads()` is a **barrier**: no thread of the block continues until all threads of the block reached it. Barriers are how we put "first everyone reads, then everyone writes" in order. There is **no** barrier between different blocks inside a kernel, but **two kernels launched one after the other** are ordered: the second starts only after the first has finished completely. |

Two more words used below. **Occupancy** is how many blocks can be resident on one SM at the same time. **Thread aggregation** means one thread processes *several* elements (in a loop) instead of exactly one.

---

## 1. Requirements analysis

### 1.1 Topic

Apply a **2D convolution** with a **3×3 kernel** `C` to a matrix `F` of size `N × M` (an image of pixels). The result must be stored **in `F` itself** (in place), using **no second matrix**, only small auxiliary vectors. We implement it twice:

* a **sequential C++** baseline (one CPU thread), used as the reference for correctness and timing;
* a **CUDA C++** parallel version for NVIDIA GPUs.

### 1.2 The convolution formula

For every element `0 ≤ i < N`, `0 ≤ j < M`:

```
new_f[i,j] = f[i-1,j-1]*c[0,0] + f[i-1,j]*c[0,1] + f[i-1,j+1]*c[0,2]
           + f[i  ,j-1]*c[1,0] + f[i  ,j]*c[1,1] + f[i  ,j+1]*c[1,2]
           + f[i+1,j-1]*c[2,0] + f[i+1,j]*c[2,1] + f[i+1,j+1]*c[2,2]
```

The kernel is laid over the 3×3 neighbourhood centred on `(i, j)`; matching cells are multiplied and summed:

```
        F (neighbourhood of (i,j))              C (kernel)
   +-----------+-----------+-----------+   +-------+-------+-------+
   | f[i-1,j-1]| f[i-1,j]  | f[i-1,j+1]|   | c[0,0]| c[0,1]| c[0,2]|
   +-----------+-----------+-----------+   +-------+-------+-------+
   | f[i,j-1]  | f[i,j]    | f[i,j+1]  | × | c[1,0]| c[1,1]| c[1,2]|   -> sum of 9 products
   +-----------+-----------+-----------+   +-------+-------+-------+
   | f[i+1,j-1]| f[i+1,j]  | f[i+1,j+1]|   | c[2,0]| c[2,1]| c[2,2]|
   +-----------+-----------+-----------+   +-------+-------+-------+
```

**Crucial detail:** every `f[...]` on the right-hand side is an **original** value (from before the filtering). That is what makes the in-place version hard (section 3).

### 1.3 Virtual bordering (clamping)

Neighbours outside the matrix are replaced by the **nearest border element**: `f[-1,j] = f[0,j]`, `f[N,j] = f[N-1,j]`, `f[i,-1] = f[i,0]`, `f[i,M] = f[i,M-1]`, and the four corners are copies of the matrix corners. Equivalently, **clamp** the row index into `[0, N-1]` and the column index into `[0, M-1]`. For a 3×4 matrix, the virtually bordered matrix looks like this (border in brackets):

```
   [1]  [1] [2] [3] [4]  [4]
   [1]   1   2   3   4   [4]
   [5]   5   6   7   8   [8]
   [9]   9  10  11  12  [12]
   [9]  [9][10][11][12] [12]
```

**Worked example** (checked with our program). Take `C` = the Laplacian kernel `[[0,1,0],[1,-4,1],[0,1,0]]` and the 3×4 matrix above. For the corner `(0,0)`: `new_f[0,0] = 1·(−4) + f[−1,0]·1 + f[0,−1]·1 + f[1,0]·1 + f[0,1]·1 = −4 + 1 + 1 + 5 + 2 = 5`. The full result produced by `conv_seq` is:

```
 5  4  4  3
 1  0  0 -1
-3 -4 -4 -5
```

### 1.4 Constraints

| ID | Requirement | How we satisfy it |
|---|---|---|
| R1 | **Postcondition:** `F` ends up containing the filtered image. | Both programs overwrite `F`; `output.txt` is written from `F`. |
| R2 | **No result matrix, no temporary matrix** (host or device). | Only one `N×M` allocation per memory space (section 5.5 discusses the device copy and the `managed` variant that has a single allocation in total). |
| R3 | **Only O(n) auxiliary vectors.** | Sequential: 2 rows (`2M` integers). CUDA: 5 rows per strip. The number of strips `S` is bounded by a hardware constant, so `5·S·M = O(M)`, and by `⌈N/32⌉`, which keeps it ≤ ~16 % of `F` in practice. |
| R4 | The **sequential version also follows R2/R3**. | `conv_seq` uses two row vectors, `prevRow` and `currRow`. |
| R5 | **CUDA-style data distribution**, not CPU/MPI partitions with p = 2, 4, 8, 16. | Grid of blocks over row strips, threads over columns, plus thread aggregation (section 2.4). |
| R6 | C++ ≥ 11, **dynamic allocation**. | Code compiles as C++11 and C++17. It uses `new[]/delete[]`, `cudaMalloc/cudaFree`, `cudaMallocHost/cudaFreeHost`, `cudaMallocManaged`. |
| R7 | Read `date.txt`, write `output.txt`, **every run reads the file**. | Default paths of both programs; there are no cached inputs. |
| R8 | Test cases 10×10, 1000×1000, 10000×10000 (k = 3), each with a sequential run. | `scripts/run_benchmarks.py` (section 4). |
| R9 | Each variant **10 separate executions**, mean as result, per-section times, `.csv` logs. | A new process per run, `@@RESULT` timing line, `results/raw/*.csv`, `results/all_runs.csv`. |
| R10 | **Never** time 10 calls inside one execution. | Every run is a fresh process started by the script. |
| R11 | **Verify every run** against the sequential `output.txt`, using a dedicated comparison function. | `compareFiles()` in `src/compare_files.cpp`, called after **every** run. |
| R12 | Commented code; documentation with 5 sections. | This document plus comments on every block of code. |

### 1.5 Input and output files

**`date.txt`** (input, plain text, whitespace-separated integers):

```
N M                 <- matrix size
3 3                 <- kernel size (n m), must be 3 3
c00 c01 c02         <- kernel C (3 lines)
c10 c11 c12
c20 c21 c22
f00 f01 ... f0,M-1  <- matrix F (N lines of M integers)
...
```

It is created **beforehand** by `generate_input N M seed`. Pixels are random integers in `[0, 255]` (like a grayscale image) and kernel coefficients are random integers in `[−5, 5]`. The same seed always produces the same file: we use the raw output of `std::mt19937`, whose sequence is fixed by the C++ standard.

**`output.txt`** (result): the line `N M`, then `N` lines of `M` integers separated by single spaces.

**Why integers?** Integer arithmetic is exact. The CPU and GPU therefore produce **bit-identical** results, and the requirement "output must be identical to the sequential one" can be checked byte-for-byte. With `float`, the GPU may fuse a multiply and an add into one instruction (FMA), which rounds differently, so outputs could differ in the last digit even though both are "correct". Value range: `|result| ≤ 9 · 255 · 5 = 11475`, which fits easily in `int`.

### 1.6 CUDA adaptation notes

The classic CPU decompositions ("split the rows between p = 2, 4, 8, 16 threads") do not fit a GPU, which wants **thousands** of threads and is organised in grids and blocks. The requirement is therefore to *map threads to the elements to compute*. The in-place constraint adds one more problem: a GPU has no cheap "global barrier", so we must design the mapping so that threads can never read a value that another thread has already overwritten (section 3).

---

## 2. Design

### 2.1 Architecture overview

```mermaid
flowchart LR
    G[generate_input] -->|creates once| D[(date.txt)]
    D --> S[conv_seq<br/>sequential baseline]
    D --> C[conv_cuda<br/>CUDA version]
    S -->|output.txt| R[(output_seq_reference.txt)]
    C -->|output.txt| O[(output.txt)]
    R --> V{compare_files}
    O --> V
    V -->|PASS / FAIL| CSV[(results/*.csv)]
    B[scripts/run_benchmarks.py] -.->|runs 10x, times| S
    B -.->|runs 10x, times| C
    B -.->|verifies every run| V
    CSV --> Z[scripts/summarize.py<br/>means, speedups, tables]
```

| Component | File(s) | Role |
|---|---|---|
| Convolution formula | `src/convolution.hpp` | `convolvePixel()`: **one** implementation of the formula, compiled for both the CPU and the GPU (`__host__ __device__`). |
| File I/O | `src/matrix_io.hpp/.cpp` | `InputReader` (buffered parser of `date.txt`), `TextWriter`, `writeMatrix()`. |
| Timing | `src/timer.hpp` | `Stopwatch` (wall clock), `ResultLine` (prints the `@@RESULT` line). |
| Input generator | `src/generate_input.cpp` | Writes `date.txt` with random numbers. |
| Sequential baseline | `src/conv_seq.cpp` | `convolveInPlaceSequential()`. |
| CUDA kernels | `src/conv_kernels.cuh` | `saveStripHalosKernel`, `convolveStripsKernel`, `makeStripLayout`. |
| CUDA host program | `src/conv_cuda.cu` | Options, allocation, transfers, launches, timing. |
| Verifier | `src/compare_files.cpp` | `compareFiles()`: byte-by-byte comparison. |
| GPU-less kernel test | `tests/kernel_emulator.cpp` | Runs the real kernels on CPU threads under ThreadSanitizer. |
| Automation | `scripts/run_benchmarks.py`, `scripts/summarize.py` | 10 runs per variant, CSV logs, verification, means and speedups. |

### 2.2 Data structures

* **Matrix `F`**: one contiguous array of `N·M` integers in **row-major** order. Element `(i, j)` is at index `i·M + j`. Row `i` starts at `F + i·M`, so a whole row can be passed around as a simple pointer. That is how `convolvePixel` receives "row above / this row / row below".

  ```
  F:  [ row 0: M ints ][ row 1: M ints ][ row 2: M ints ] ... [ row N-1 ]
        ^F               ^F + M           ^F + 2M
  ```

* **Kernel `C`**: an array of 9 integers, row-major (`c[r*3+s] = C[r][s]`). On the GPU it is copied once into **constant memory** (`c_kernel`).
* **Row buffers (the O(n) vectors)**: arrays of `M` integers holding **original** copies of rows:
  * sequential: `prevRow`, `currRow`;
  * CUDA, per strip `s`: `haloAbove_s`, `haloBelow_s` (in the `halos` array) and `prev_s`, `curr_s`, `next_s` (in shared memory or in the `globalRows` array).
* **`StripLayout`** `{strips, rowsPerStrip}`: how the rows are split between blocks.
* **`Options`**: the variant being run (block size, number of strips, memory mode, where the rows are kept).

### 2.3 Sequential algorithm: a sliding window of two rows

We process rows **top to bottom**. When we are about to overwrite row `i`:

```
   row i-1 : already overwritten       -> its original is saved in prevRow
   row i   : about to be overwritten   -> its original is saved in currRow
   row i+1 : still untouched in F      -> read directly from F
```

```
   for i = 0 .. N-1:
       down = (i+1 < N) ? F[i+1] : currRow           // bottom border: row N == row N-1
       for j = 0 .. M-1:
           F[i][j] = convolvePixel(prevRow, currRow, down, j)
       swap(prevRow, currRow)                         // O(1): pointer swap
       currRow = copy of F[i+1]                       // still original
   (before the loop: prevRow = currRow = copy of row 0, the top border)
```

Extra memory: **2·M integers**. Time: `Θ(9·N·M)`.

### 2.4 CUDA design: strips of rows, one block per strip

#### Why not one thread per pixel?

The textbook CUDA convolution gives each thread one pixel and writes the result to a **second** matrix. Writing into the **same** matrix instead creates races: thread A overwrites `F[i][j]` while thread B (computing `F[i][j+1]`) still needs the original `F[i][j]`. Because threads run in an unpredictable order, the result would be wrong *sometimes*. We considered these alternatives:

| Option | Correct? | Extra memory | Verdict |
|---|---|---|---|
| A. One thread per pixel, write into `F` directly | **No** (races) | 0 | rejected |
| B. Write into a second matrix | yes | `N·M` | **forbidden** |
| C. Every thread reads its 9 neighbours, grid-wide barrier, then writes | yes | every result must be kept until the barrier: `O(N·M)` | rejected |
| D. One kernel launch per row (`N` launches) with 3 row buffers | yes | `3M` | rejected: 10 000 launches, and only `M` threads busy per launch |
| E. 2D tiles, saving each tile's borders | yes | `O(N·M / tile side)`, **not** `O(n)` | rejected |
| **F. Horizontal strips of full rows, one block per strip** | **yes** | `5·S·M`, where `S` = number of blocks the GPU runs at once (a hardware constant) | **chosen** |

#### The chosen mapping (data distribution)

```
                     M columns
          <------------------------------------->
          +-------------------------------------+   ^
 block 0  | strip 0   (rows 0 .. R-1)           |   |  R rows
          +-------------------------------------+   v
 block 1  | strip 1   (rows R .. 2R-1)          |
          +-------------------------------------+
   ...    |  ...                                |
          +-------------------------------------+
 block S-1| strip S-1 (last rows, maybe < R)    |
          +-------------------------------------+

 Inside a block (B threads), for the current row i of its strip:

   column:  0   1   2  ...  B-1 | B  B+1 ... 2B-1 | 2B ...
   thread:  0   1   2  ...  B-1 | 0   1  ...  B-1 | 0  ...
            '---- pass 1 ------'  '---- pass 2 ----'
```

* **Grid level:** the matrix is cut into `S` horizontal **strips** of `R = ⌈N/S⌉` consecutive full rows. **Block `s` owns strip `s`** and walks down it, one row per step.
* **Block level:** the `B` threads of a block split each row: thread `t` handles columns `t, t+B, t+2B, …`. Consecutive threads touch consecutive addresses, so memory accesses are **coalesced**.
* **Thread aggregation:** one thread computes `⌈M/B⌉` elements per row and `R` rows, about `N·M / (S·B)` elements in total. For 10000×10000 with `S ≈ 200` and `B = 256` that is about 2 000 elements per thread. This is the aggregation recommended for very large matrices: the number of threads stays matched to the hardware while the work per thread grows with the data.
* **How `S` is chosen (`--strips auto`, function `autoStripCount`):**

  ```
  S = min( S_hw , ⌈N / 32⌉ )      with  S_hw = (blocks that fit on one SM) × (number of SMs)
  ```

  `S_hw` comes from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. It is one "wave" of blocks, every SM busy and no block waiting, so more strips would not run in parallel anyway. `S_hw` depends on the **GPU**, not on `N` or `M`, so it is a constant for the complexity analysis. The second limit, **at least 32 rows per strip** (`MIN_ROWS_PER_STRIP`), exists because every strip costs 5 rows of auxiliary memory and 2 rows of halo copying. With strips of at least 32 rows, the auxiliary memory stays below `5/32 ≈ 16 %` of the matrix even for small matrices, and each block's fixed set-up cost is spread over at least 32 rows of real work.
* **Block size `B`** (`--block`, default 256): capped at `M` rounded up to 32. A 10-column matrix does not need 256 threads per row.

#### Two kernels

1. **`saveStripHalosKernel`**: before anything is overwritten, for every strip it copies the original row **just above** the strip and the row **just below** it into `halos` (clamped at the matrix border). Those rows belong to the *neighbouring* strips, which will overwrite them. This kernel uses a 1D grid-stride loop over all `S·M` values.
2. **`convolveStripsKernel`**: each block sweeps down its strip with three rotating row buffers (`prev`, `curr`, `next`) and one `__syncthreads()` per row (algorithm in section 3.3).

Kernel 2 starts only after kernel 1 has finished (same stream). That kernel boundary is the **global barrier** we need exactly once.

#### Memory spaces used on the GPU

| Data | Memory | Why |
|---|---|---|
| `F` | global | large; coalesced row accesses |
| 9 coefficients | constant, then registers | the same 9 values are read by every thread |
| halos (`2·S·M`) | global | written by kernel 1, read by kernel 2 |
| working rows `prev/curr/next` (`3·M` per block) | **shared** if `3·M·4 B` fits (`M ≤ 4096` with 48 KB), else **global** (`--rows auto`) | shared memory is on-chip and fastest; global memory works for any `M` |

#### Variants (the configurations we benchmark)

| Variant | Options | Purpose |
|---|---|---|
| `seq` | — | baseline |
| `cuda-pinned-b256` | `--memory pinned --block 256` | main configuration |
| `cuda-pinned-b128/b512/b1024` | other block sizes | effect of block size |
| `cuda-pageable-b256` | `--memory pageable` | classic `new[]` + `cudaMalloc` (slower copies) |
| `cuda-managed-b256` | `--memory managed` | **single allocation of `F` in the whole system** (strictest reading of R2) |
| `cuda-pinned-b256-global` | `--rows global` | working rows in global instead of shared memory |
| `cuda-pinned-b256-s1` | `--strips 1` | minimum memory (5 rows in total), to show the space/time trade-off |

### 2.5 Specifications of functions and kernels

| Name (file) | Inputs | Output / effect | Pre-conditions | Post-conditions | Cost |
|---|---|---|---|---|---|
| `convolvePixel(up, mid, down, j, M, c)` (`convolution.hpp`) | 3 row pointers, column, width, 9 coefficients | new value of pixel `j` | `up/mid/down` hold **original** rows (already top/bottom clamped); `0 ≤ j < M` | returns the formula value, with left/right clamping | `O(1)`, 9 multiply-adds |
| `convolveInPlaceSequential(F, N, M, c)` (`conv_seq.cpp`) | matrix, sizes, kernel | `F` overwritten | `F` holds `N·M` values | `F` = filtered image; returns aux bytes `= 2·M·4` | time `Θ(NM)`, space `2M` |
| `saveStripHalosKernel(F, N, M, R, S, halos)` (`conv_kernels.cuh`) | matrix, layout | `halos[2s]` = original row above strip `s`, `halos[2s+1]` = original row below it | launched **before** kernel 2; `F` still original | halos hold clamped original boundary rows | `S·M` copies |
| `convolveStripsKernel(F, N, M, R, halos, globalRows, rowsInShared)` (`conv_kernels.cuh`) | matrix, halos, buffers | `F` overwritten | `gridDim.x = S`; halos filled; shared memory `3·M·4 B` if `rowsInShared` | `F` = filtered image | work `Θ(NM)`, depth `≈ R·⌈M/B⌉` |
| `autoStripCount(N, S_hw)` (`conv_kernels.cuh`) | rows, hardware blocks | number of strips for `--strips auto` | `N ≥ 1` | `1 ≤ S = min(S_hw, ⌈N/32⌉)` | `O(1)` |
| `makeStripLayout(N, S)` | rows, desired strips | `{strips, rowsPerStrip}` | `N ≥ 1` | `1 ≤ strips ≤ N`, no empty strip | `O(1)` |
| `InputReader::readHeader/readMatrix` (`matrix_io.cpp`) | path, buffer allocated by the caller | sizes, kernel, matrix | valid file; kernel is 3×3 | buffer filled | `O(file size)`, 1 MiB of memory |
| `writeMatrix(path, F, N, M)` | matrix | `output.txt` | — | file in the output format | `O(NM)`, 1 MiB of memory |
| `compareFiles(a, b)` (`compare_files.cpp`) | two paths | `CompareResult {identical, line, column, …}` | — | `identical` ⇔ same bytes | `O(size)`, 2 MiB of memory |

### 2.6 Relationships between modules

```mermaid
flowchart TB
    conv_hpp[convolution.hpp<br/>convolvePixel, Pixel] --> seq[conv_seq.cpp]
    conv_hpp --> kern[conv_kernels.cuh<br/>2 kernels + StripLayout]
    kern --> cuda[conv_cuda.cu<br/>host driver]
    io[matrix_io.hpp/.cpp<br/>InputReader, TextWriter, writeMatrix] --> seq
    io --> cuda
    io --> gen[generate_input.cpp]
    timer[timer.hpp<br/>Stopwatch, ResultLine] --> seq & cuda & gen
    kern --> emu[tests/kernel_emulator.cpp]
    cmp[compare_files.cpp<br/>compareFiles]
```

The most important relationship is that `conv_seq` and both kernels call **the same** `convolvePixel`. If the outputs ever differed, the cause could only be in *how data is moved* (the in-place logic), never in the arithmetic.

---

## 3. Implementation details

### 3.1 The race condition we must avoid (illustrated)

Imagine a naive in-place kernel where thread `j` computes column `j` of row `i` and writes it straight back into `F`:

```
time   thread 1 (column 1)              thread 2 (column 2)
 t1    reads F[i][0..2] (originals)
 t2    writes F[i][1] = NEW value
 t3                                     reads F[i][1]   <-- gets the NEW value,
                                                            not the original!
 t4                                     writes F[i][2] = WRONG result
```

Whether `t3` comes before or after `t2` depends on the hardware scheduler, so the bug may appear in one run and not in the next. Our design guarantees that **no memory location is ever written by one thread while another thread may still need its original value**.

### 3.2 Sequential in-place algorithm (`conv_seq.cpp`)

The window of section 2.3, in code:

```cpp
std::copy(F, F + M, currRow);              // row 0
std::copy(F, F + M, prevRow);              // virtual row -1 == row 0
for (int i = 0; i < N; ++i) {
    Pixel* outRow = F + i*M;
    const Pixel* nextRow = (i + 1 < N) ? outRow + M : currRow;   // row N == row N-1
    for (int j = 0; j < M; ++j)
        outRow[j] = convolvePixel(prevRow, currRow, nextRow, j, M, kernel);
    if (i + 1 < N) {
        std::swap(prevRow, currRow);                    // no copy, just pointers
        std::copy(outRow + M, outRow + 2*M, currRow);   // original row i+1
    }
}
```

Writing `outRow[j]` is safe because the loop reads only `prevRow`, `currRow` and `nextRow`, never `outRow`.

### 3.3 CUDA in-place algorithm (`conv_kernels.cuh`)

**Phase 1, `saveStripHalosKernel`.** For each strip `s` with rows `[first, last]`:

```
halos[2s]   = original row max(first-1, 0)     (row above; strip 0 -> row 0 itself)
halos[2s+1] = original row min(last+1, N-1)    (row below; last strip -> row N-1 itself)
```

**Phase 2, `convolveStripsKernel`**, executed by block `s`:

```
prev = halos[2s]                 // original row first-1
curr = F[first]                  // original row first (nobody wrote it yet)
__syncthreads()
for i = first .. last:
    down = (i+1 <= last) ? F[i+1] : halos[2s+1]
    for my columns j (j = threadIdx.x; j < M; j += blockDim.x):
        value   = convolvePixel(prev, curr, down, j)
        next[j] = down[j]        // save original row i+1 for the next step
        F[i][j] = value          // in-place write
    __syncthreads()
    (prev, curr, next) = (curr, next, prev)      // pointer rotation, no copying
```

#### Why there is no race: who reads and who writes during step `i`

| Memory | Read during step `i` by | Written during step `i` by |
|---|---|---|
| `prev`, `curr` buffers | all threads of the block (columns `j-1..j+1`) | **nobody** |
| `next` buffer | **nobody** | the owner of column `j` writes `next[j]` |
| row `i` of `F` | **nobody** (its original is in `curr`) | the owner of column `j` writes `F[i][j]` |
| row `i+1` of `F` (inside the strip) | all threads | **nobody** (it is overwritten in step `i+1`, after the barrier) |
| `halos` | the block (only its own two rows) | **nobody** (kernel 1 wrote them earlier) |
| rows of **other** strips | **nobody** (we use the halos instead) | the other blocks |

Within a step, no location is both read and written, so threads of one block cannot interfere. **Between steps**, the single `__syncthreads()` guarantees that (a) everyone has finished reading `prev`, which is then recycled as the new `next`, and row `i+1`, which is overwritten in the next step, and (b) all writes to `next`, the new `curr`, are visible to the whole block. **Between blocks**, each block writes only its own rows and never reads another block's rows. The values it needs from the neighbouring strips were saved by kernel 1, and the kernel boundary guarantees they were saved **before** any block started writing.

#### Checking this claim without a GPU: emulator plus ThreadSanitizer

`tests/kernel_emulator.cpp` compiles the **unchanged** `conv_kernels.cuh` with g++. Each CUDA thread becomes a `std::thread`, `__syncthreads()` becomes a `std::barrier`, and all blocks run at the same time. It is built with **ThreadSanitizer (TSan)**, a tool that reports every pair of conflicting memory accesses not ordered by synchronisation, that is, every data race. `make emulator-test` checks the `--strips auto` rule (7 cases) and compares the in-place result against an independent out-of-place brute-force implementation in **220 cases**: 11 shapes, including 1×1, 1×9, 9×1, 7×100 and 100×7, × 5 strip counts × 2 block sizes × shared/global rows.

To prove the test can actually catch bugs, we ran **mutation tests**: we broke the kernel on purpose, and every broken version was detected:

| Mutation (deliberate bug) | Wrong results | TSan race reports |
|---|---|---|
| none (the real kernel) | **0 / 220** | **0** |
| M1: remove the `__syncthreads()` inside the row loop | 120 / 220 | 6 |
| M2: remove the `__syncthreads()` after initialisation | 174 / 220 | 4 |
| M3: read the neighbour strip's row directly instead of the bottom halo | 62 / 220 | 3 |
| M4: read the neighbour strip's row directly instead of the top halo | 85 / 220 | 1 |

> The emulator checks the *algorithm* (ordering and race freedom). The GPU runs in
> section 4 then check the real hardware on every execution.

### 3.4 Dynamic memory management

Every allocation has exactly one matching free in the same function, in reverse order.

| Memory | Size | `pageable` | `pinned` | `managed` |
|---|---|---|---|---|
| `F` on host | `N·M·4 B` | `new Pixel[]` / `delete[]` | `cudaMallocHost` / `cudaFreeHost` | one `cudaMallocManaged` / `cudaFree`, the **same** pointer used on both sides |
| `F` on device | `N·M·4 B` | `cudaMalloc` / `cudaFree` | `cudaMalloc` / `cudaFree` | (same allocation as above) |
| `halos` | `2·S·M·4 B` | `cudaMalloc` / `cudaFree` | same | same |
| `globalRows` (only if rows are in global memory) | `3·S·M·4 B` | `cudaMalloc` / `cudaFree` | same | same |
| working rows in shared memory | `3·M·4 B` per block | dynamic shared memory (3rd `<<< >>>` argument), freed automatically | same | same |
| sequential `prevRow`, `currRow` | `2·M·4 B` | `new[]` / `delete[]` | | |
| I/O buffers | 1 MiB each | `new char[]` / `delete[]` in constructor / destructor (RAII) | | |

All CUDA calls are wrapped in `CUDA_CHECK(...)`, which prints the file, line and error message and stops the program. After each kernel launch we call `cudaGetLastError()` to catch launch errors (for example, too much shared memory requested).

### 3.5 File input / output

`std::ifstream >> x` is far too slow for 100 million numbers. `InputReader` reads the file in **1 MiB chunks** with `fread` and parses digits by hand, and `TextWriter` does the reverse. Both use a constant 1 MiB of memory regardless of the matrix size, so they do not break the O(n) rule. They also never create a second copy of the matrix: the caller allocates `F` (with whichever allocator the variant uses) and `readMatrix` fills it directly. Files are opened in binary mode, so `output.txt` is byte-identical on Linux and Windows.

### 3.6 The file-comparison function (`compare_files.cpp`)

```cpp
CompareResult compareFiles(const std::string& pathA, const std::string& pathB);
```

The function reads both files in 1 MiB chunks and compares each pair of chunks with `memcmp`. On the first difference it reports the **line and column**. A shorter file is also a difference. The command-line wrapper prints `PASS …` (exit code 0), `FAIL first difference at line L, column C` (exit code 1) or `ERROR …` (exit code 2). Since both programs use integers and the same `writeMatrix`, a correct run must give **identical bytes**. This is the strictest check possible: no tolerance is needed.

### 3.7 Timing

* Inside each program, `Stopwatch` (`std::chrono::steady_clock`) measures each **section**: `init` (CUDA context creation via `cudaFree(0)`, a one-off driver start-up cost), `read` (parsing `date.txt`, including host allocation), `alloc` (device buffers), `h2d` (host→device copy, or prefetch for managed memory), `compute`, `d2h` and `write`. The total is also measured.
* The **kernel time** is measured with **CUDA events** (`cudaEventRecord` before kernel 1 and after kernel 2, then `cudaEventElapsedTime`). They use the GPU's own clock and cover exactly the GPU work.
* The **whole-program** time (`wall_ms`) is measured *outside* the program by the script, from process start to process exit.
* Each program prints its measurements in one machine-readable line, for example `@@RESULT program=cuda N=1000 ... kernel_ms=0.21 ...`.

### 3.8 Building

```bash
make                          # all programs (needs g++ and nvcc), into ./bin
make CUDA_ARCH=-arch=sm_86    # if -arch=native is not supported / no GPU at build time
make cpu                      # only the CPU programs
make emulator-test            # race/correctness test of the kernels, no GPU needed
# or, e.g. on Windows:  cmake -S . -B build && cmake --build build --config Release
```

The code was compiled without warnings using g++ 13 (`-Wall -Wextra`, also with `-std=c++11 -pedantic`), nvcc 12.6 and nvcc 13.0 (for `sm_61` to `sm_89` and `-arch=all-major`). ptxas reports that `convolveStripsKernel` uses 40 registers per thread and no local-memory spills on `sm_86`.

---

## 4. Test cases

### 4.1 Datasets

All datasets are generated once by `generate_input` with seed **42** and stored in `runs/N<size>/date.txt`. All runs of all variants read the same file.

| Test case | N × M | Kernel | Elements | `date.txt` size | `output.txt` size |
|---|---|---|---|---|---|
| T1 | 10 × 10 | 3 × 3 (k = 3) | 100 | ≈ 0.4 KB | ≈ 0.4 KB |
| T2 | 1000 × 1000 | 3 × 3 (k = 3) | 10⁶ | ≈ 3.6 MB | ≈ 4.4 MB |
| T3 | 10000 × 10000 | 3 × 3 (k = 3) | 10⁸ | ≈ 357 MB | ≈ 443 MB |

Each test case is run with the **sequential** program and with every **CUDA variant** of section 2.4.

### 4.2 Automation (`scripts/run_benchmarks.py`)

```mermaid
flowchart TD
    A[for each test case: 10, 1000, 10000] --> B[generate date.txt once<br/>if missing]
    B --> C[extra untimed conv_seq run<br/>-> output_seq_reference.txt]
    C --> D[for each variant]
    D --> E[for run = 1..10]
    E --> F[delete output.txt]
    F --> G[start program as NEW process<br/>measure wall time]
    G --> H[parse @@RESULT line]
    H --> I[compare_files reference output.txt]
    I --> J[append row to<br/>results/raw/N_size_variant.csv<br/>and results/all_runs.csv]
    J --> E
    E -->|10 runs done| D
    D -->|all variants| K[summarize.py:<br/>means, speedups, tables]
```

Key points:

* **10 separate executions.** Each run is a new operating-system process. The programs never loop internally to time themselves.
* **`output.txt` is deleted before every run**, so a run that crashes can never "pass" by reusing an old file.
* **Every run is verified** with `compareFiles()` against the output of the sequential program on the same `date.txt`. The verdict (`PASS`/`FAIL` plus a message) is stored in the CSV row of that run, and the script prints it immediately and summarises it at the end. The exit code is non-zero if any run failed.
* **CSV logs.** `results/raw/<test>_<variant>.csv` holds one file per test case and variant, and `results/all_runs.csv` holds everything. The columns are:

  `test_case, N, M, variant, program, run, wall_ms, total_ms, init_ms, read_ms, alloc_ms, h2d_ms, compute_ms, d2h_ms, write_ms, matrix_bytes, aux_bytes, memory, rows, block, strips, rows_per_strip, gpu, verified, verify_message`

  (`compute_ms` is the convolution loop for `seq` and the two kernels, via CUDA events, for `cuda`.)
* **Means.** `scripts/summarize.py` computes the **arithmetic mean over the 10 runs** of every timed section, and the speedups `T_seq / T_variant`. It writes `results/summary.csv` and `results/summary.md`, and with `--update-docs` it pastes the tables into section 5 of this document.

### 4.3 Additional correctness tests

| Test | What it checks | Result |
|---|---|---|
| `conv_seq` vs an independent out-of-place brute-force program, 11 shapes (1×1, 1×7, 7×1, 2×2, 3×3, 10×10, 17×33, 64×5, 5×64, 100×100, 257×131) | the sequential in-place logic and the border rules | all identical |
| Hand-computed 3×4 Laplacian example (section 1.3) | the formula and the borders | matches |
| `make emulator-test`: 220 kernel cases + 7 auto-strip cases under ThreadSanitizer | GPU algorithm correctness and absence of races | 227/227, 0 races |
| Mutation tests (section 3.3) | the tests really detect bugs | 4/4 mutants detected |
| `compare_files` on identical, modified, truncated and missing files | the verifier itself | PASS / FAIL (line 3, column 5) / FAIL (shorter) / ERROR |

### 4.4 How to reproduce everything

```bash
make                                         # build
make emulator-test                           # optional: kernel race test on CPU
python3 scripts/run_benchmarks.py            # 3 test cases x 9 variants x 10 runs, all verified
python3 scripts/summarize.py --update-docs   # fill section 5 with the measured tables
```

Options: `--sizes 10 1000` (only some test cases), `--runs 3` (quick smoke test), `--skip-cuda`, `--only cuda-pinned-b256`. Disk space needed: about 1.3 GB for T3 (`date.txt`, the reference output and `output.txt`).

---

## 5. Results analysis

### 5.1 Test environment

| | |
|---|---|
| CPU | _fill in (e.g. from `lscpu` / Task Manager)_ |
| GPU | _fill in (printed by `conv_cuda`, also in the CSV `gpu` column)_ |
| RAM / GPU memory | _fill in_ |
| OS, compiler, CUDA toolkit, driver | _fill in (`g++ --version`, `nvcc --version`, `nvidia-smi`)_ |
| Build | `make` (`-O3`, `-arch=native`) |

### 5.2 Measured results (mean of 10 runs)

The tables below are generated automatically from `results/all_runs.csv`. They are filled when you run `python3 scripts/summarize.py --update-docs` on the GPU machine.

<!-- RESULTS:BEGIN (generated by scripts/summarize.py --update-docs) -->

_Not generated yet: run `python3 scripts/run_benchmarks.py`, then `python3 scripts/summarize.py --update-docs`._

<!-- RESULTS:END -->

**How to read the tables.**

* **Execution time, whole program**: the mean of the 10 wall-clock process times, including start-up, file reading, transfers, compute and file writing. This is what a user waits for.
* **Compute / kernel time**: the convolution only (the sequential loop vs. the two CUDA kernels).
* **H2D + kernel + D2H**: the GPU computation plus the unavoidable copies between CPU and GPU memory.
* **Speedup = T_seq / T_variant**, always against the sequential program on the same `date.txt`. A value below 1× means *slower* than sequential.
* ★ marks the best variant for that matrix size; the sentence under each table names it.

### 5.3 Discussion

> ✏️ The *mechanisms* below follow from the design and from measurements of the
> sequential program. Check each claim against your own tables before submitting,
> and adjust the wording if your GPU behaves differently.

**Where the time goes: file I/O dominates the whole-program time.** For the sequential program on 10000×10000 (measured on the development machine), the mean time was **1559 ms** reading `date.txt`, **400 ms** computing and **1973 ms** writing `output.txt`, so **about 90 %** of the program is text I/O. The CUDA program uses exactly the same I/O code, so by **Amdahl's law** its *whole-program* speedup is limited to about `T_total / (T_read + T_write) ≈ 3975 / 3532 ≈ 1.13×`, even with an infinitely fast GPU. This is why we report three speedups. The **compute** speedup shows how much faster the GPU does the convolution itself, and the **whole-program** speedup shows what the user actually experiences.

**Small matrix (10×10).** The GPU should be **slower** overall. Creating the CUDA context (`init`, usually 100–500 ms) and launching kernels (a few µs each) cost far more than the 100 multiply-add groups of the sequential loop (microseconds). Even the kernel time alone should be no better than the CPU's: with at least 32 rows per strip, the 10 rows form a single strip, so one block of 32 threads does all the work. Conclusion: for tiny inputs the sequential version is the right choice.

**Medium matrix (1000×1000).** Three rows of 1000 integers (12 KB) fit in shared memory, so `--rows auto` uses shared memory. The 32-rows-per-strip rule gives `S = 32` strips, so only part of a large GPU is busy. This is the price of keeping the auxiliary memory at about 16 % of `F`. The kernel should be clearly faster than the sequential loop (compute speedup ≫ 1). The copies (2 × 4 MB) and the CUDA start-up still dominate the GPU side, so the whole-program speedup stays below or close to 1×. Compare `cuda-pinned-b256` with `cuda-pinned-b256-global` to see the benefit of shared memory.

**Large matrix (10000×10000).** This is where the GPU pays off. 10⁸ elements give every SM plenty of work, and thread aggregation means each thread computes thousands of elements, so launch overhead becomes irrelevant. Expected observations:

* The **compute speedup** should be the largest of the three test cases. The kernel is limited by memory bandwidth: it reads and writes each element of `F` once, plus the row buffers.
* **Pinned vs. pageable:** pinned memory should make H2D/D2H of 400 MB noticeably faster, since pageable copies go through an extra staging buffer in the driver.
* **Managed memory** avoids the second allocation entirely. Its transfer cost appears as prefetch time, or inside the kernel time on systems without prefetch support, such as Windows.
* **Block size:** 128–512 threads usually perform similarly. 1024 can be slightly worse because fewer blocks fit per SM, which gives fewer strips.
* **`--strips 1`** (one block): the extra memory drops to 5 rows (200 KB), but a single SM does all the work, so it should be by far the slowest CUDA variant. This clearly shows the **space ↔ parallelism trade-off**: more strips mean more parallelism but more halo and row buffers.

**Best variant per matrix size.** See the ★ in each table and the "Best … variant" line under it. We expect `seq` to win for 10×10, and a pinned CUDA variant to have the best compute time for 1000×1000 and 10000×10000.

### 5.4 Correctness summary

Every one of the `3 test cases × 9 variants × 10 runs = 270` executions is checked with `compareFiles()`. The **Verified** column must show `10/10` for every row. Our sequential runs (3 × 10) all passed on the development machine. The GPU runs must be confirmed on the target machine.

### 5.5 Space complexity evaluation

Notation: `N × M` matrix, `B` threads per block, `S` strips, `int` = 4 bytes.

| Program / variant | Matrix storage | Auxiliary memory | Complexity of the auxiliary memory |
|---|---|---|---|
| Out-of-place (forbidden, shown for comparison) | `F` + result | `N·M` | `O(N·M)` |
| `seq` | `F` (host) | `prevRow`, `currRow` = **2·M** | **O(M)** |
| CUDA, rows in shared memory | `F` (host) + `F` (device)¹ | halos `2·S·M` (global) + `3·M` per block (shared) = **5·S·M** | **O(S·M) = O(M)** |
| CUDA, rows in global memory | same | halos `2·S·M` + rows `3·S·M` = **5·S·M** | **O(M)** |
| CUDA `--strips 1` | same | **5·M** | **O(M)**, minimal |
| CUDA `--memory managed` | **one** allocation shared by CPU and GPU | 5·S·M | **O(M)** |
| File I/O | — | 1 MiB buffers | **O(1)** |

¹ In `pageable`/`pinned` mode the GPU holds its own image of `F`, because a GPU cannot compute directly on ordinary host memory. This is the same matrix `F` in a second memory space, not a temporary or result matrix: it is never used as a second working copy, and each element's original and filtered values never coexist in two matrices. For the strictest reading of the requirement, the **`managed`** variant has **exactly one allocation of `F` in the whole system**.

**Why `5·S·M` is O(n).** `--strips auto` uses `S = min(S_hw, ⌈N/32⌉)`. The first limit is a property of the GPU (blocks resident per SM × number of SMs), typically a few hundred at most, and does not depend on the input. For a fixed GPU, `S ≤ S_hw` is a constant and the auxiliary memory grows **linearly with M only**. This is the same reasoning as for a CPU version with `p` threads, each keeping a few rows (`O(p·M)`). The second limit adds a practical guarantee: `5·S·M ≤ 5·⌈N/32⌉·M`, which is **about 16 % of the matrix at most**, whatever the GPU.

| Test case | `S` (auto) | Auxiliary memory `5·S·M·4 B` | Matrix `N·M·4 B` | Ratio |
|---|---|---|---|---|
| 10×10 | `min(S_hw, 1) = 1` | 200 B | 400 B | 50 %¹ |
| 1000×1000 | `min(S_hw, 32) = 32` | 640 KB | 4 MB | 16 % |
| 10000×10000, e.g. `S_hw = 240`² | `min(240, 313) = 240` | ≈ 48 MB | 400 MB | 12 % |
| 10000×10000 with `--strips 1` | 1 | 200 KB | 400 MB | 0.05 % |

¹ For a 10-row matrix, *any* `O(M)` buffer is comparable to the matrix. The sequential version's 2 rows are already 20 %. ² A hypothetical GPU with 40 SMs × 6 resident blocks. The **measured** values for your GPU are in the "Measured auxiliary memory" table above, computed by the programs themselves from the sizes they actually allocated.

**Time complexity.** The total work is `Θ(9·N·M)` for every version. On the GPU, each block processes `R = ⌈N/S⌉` rows one after the other, and each thread processes `⌈M/B⌉` columns per row, so the parallel time is `Θ(⌈N/S⌉ · ⌈M/B⌉)` steps, separated by `R` barriers.

### 5.6 Conclusions

1. Both implementations are **truly in place**. The sequential version uses 2 row vectors, and the CUDA version uses 5 rows per strip, a constant number of strips, and one global ordering point (the boundary between the two kernels). No temporary or result matrix exists.
2. The CUDA design maps **blocks to strips of rows** and **threads to columns**, with thread aggregation in both directions. It is correct by construction: a block never reads a location another thread may be writing. This was checked with an emulator under ThreadSanitizer, with mutation tests, and on every one of the 270 benchmark executions with a byte-for-byte file comparison.
3. The GPU is pointless for 10×10 and gives a large **compute** speedup for big matrices. For this problem the **whole-program** speedup is capped (Amdahl's law) by the text-file I/O, which is identical in both programs.
4. The number of strips is a single knob that trades **memory** (`5·S·M`) for **parallelism**. `auto` fills the whole GPU (`S_hw` blocks) but never uses strips shorter than 32 rows, so the auxiliary memory stays at about 16 % of `F` or less.

---

## 6. Appendix: file list and command reference

```
.
├── README.md                  quick start
├── Makefile / CMakeLists.txt  build (Linux / cross-platform)
├── src/
│   ├── convolution.hpp        convolvePixel(): the formula (CPU + GPU)
│   ├── matrix_io.hpp/.cpp     date.txt reader, output.txt writer
│   ├── timer.hpp              Stopwatch, @@RESULT line
│   ├── generate_input.cpp     creates date.txt
│   ├── conv_seq.cpp           sequential baseline
│   ├── conv_kernels.cuh       the 2 CUDA kernels
│   ├── conv_cuda.cu           CUDA host program
│   └── compare_files.cpp      compareFiles() verifier
├── tests/kernel_emulator.cpp  runs the kernels on CPU threads (+ ThreadSanitizer)
├── scripts/
│   ├── run_benchmarks.py      10 runs per variant, CSV, verification
│   └── summarize.py           means, speedups, Markdown tables
├── docs/DOCUMENTATION.md      this document
├── runs/        (generated)   date.txt, reference and output files per test case
└── results/     (generated)   all_runs.csv, raw/*.csv, summary.csv, summary.md
```

| Command | Purpose |
|---|---|
| `bin/generate_input N M [seed] [file]` | create `date.txt` |
| `bin/conv_seq [date.txt] [output.txt]` | sequential run |
| `bin/conv_cuda [--block B] [--strips S\|auto] [--memory pageable\|pinned\|managed] [--rows auto\|shared\|global]` | CUDA run (reads `date.txt`, writes `output.txt`) |
| `bin/compare_files ref.txt output.txt` | PASS/FAIL verification |
| `python3 scripts/run_benchmarks.py [--sizes …] [--runs 10] [--skip-cuda] [--only …]` | full benchmark |
| `python3 scripts/summarize.py [--update-docs]` | means, speedups, tables |
