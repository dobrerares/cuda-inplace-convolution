# Primer: understand this project from zero

This primer is **for learning, not for grading**. The documentation required by
the assignment is [`DOCUMENTATION.md`](DOCUMENTATION.md). Here we assume you know
basic C++ and nothing about GPUs. Read it top to bottom once, then open the code
with section 6 as a map.

## 1. The problem in plain words

Think of the matrix `F` (`N` rows × `M` columns) as a grayscale image: every
number is a pixel brightness from 0 to 255. The **kernel** `C` is a 3×3 grid of
weights. To filter one pixel, centre the kernel on it, multiply each of the 9
pixels underneath by the weight above it, and add the 9 products: the sum is the
pixel's new value. Doing this for every pixel blurs, sharpens or outlines the
image, depending on the weights.

**Edges.** A pixel in the first row has no row above it. The assignment says to
pretend the image is framed by copies of its nearest edge pixels. In code this
is **clamping**: an index that falls outside the image is moved back to the
nearest valid one (`-1 → 0`, `N → N-1`).

## 2. Why "in place" is the hard part

The result must overwrite `F`; a second image is forbidden, only a few extra
**rows** of memory are allowed. The trap: every new value is computed from the
**original** values of its neighbours. Once a pixel is overwritten, its original is lost, yet the pixel to
its right and the pixels in the row below still need it.

The fix used everywhere in this project: **just before a row is destroyed, keep
a copy of its original; drop the copy once nobody needs it.** A row is only
needed by itself and by the rows directly above and below, so a handful of saved
rows is always enough.

## 3. Just enough CUDA

A **GPU** is a separate processor with its own memory, built to run thousands of
small threads at the same time. Its "cores" are called **SMs** (Streaming
Multiprocessors); a GPU has tens of them, each running several blocks of threads
at once. CUDA is NVIDIA's extension of C++ for programming it.

| Word | Meaning |
|---|---|
| **Host / device** | The CPU with its RAM / the GPU with its own memory. Data must be **copied** between the two. |
| **CUDA kernel** | A function marked `__global__` that runs on the GPU, launched from the CPU as `name<<<blocks, threads>>>(args)`. (Not the same thing as the 3×3 convolution kernel!) |
| **Thread, block, grid** | Threads are grouped into **blocks** (up to 1024 threads each); all blocks of one launch form the **grid**. A thread finds its place with `threadIdx.x` (index in its block) and `blockIdx.x` (index of its block), and uses them to pick its data. |
| **Global memory** | The big GPU memory (gigabytes), seen by every thread; fastest when neighbouring threads access neighbouring addresses (**coalesced** access). |
| **Shared memory** | Small (about 48 KB), very fast memory private to one block. |
| **Constant memory** | Small read-only memory, cached; good for the 9 weights every thread reads. |
| **Pinned / managed memory** | *Pinned* CPU memory is locked in place, so copies to the GPU are faster (`cudaMallocHost`). *Managed* memory is one allocation usable by both CPU and GPU (`cudaMallocManaged`). |
| **`__syncthreads()`** | A **barrier**: no thread of the block continues until all threads of the block have reached it. |
| **Race condition** | Two threads touch the same memory, at least one writes, and nothing orders them. The result then depends on luck. |

Two facts the whole design relies on:

* `__syncthreads()` only synchronises threads **of one block**. Blocks cannot
  wait for each other inside a kernel.
* Two kernels launched one after the other **are** ordered: the second starts
  only after the first has completely finished.

## 4. Data flow: the journey of the numbers

```
 DISK                 CPU MEMORY (host)            GPU MEMORY (device)
 ----                 -----------------            -------------------
 date.txt  --read-->  F (N x M ints)   ----H2D---->  F
 (made once by        kernel C (9 ints) --------->   c_kernel (constant memory)
  generate_input)
                                                     kernel 1: save halo rows
                                                     kernel 2: filter F in place
 output.txt <-write-- F (filtered)     <---D2H-----  F (filtered)

 output.txt --+
              +--> compare_files --> PASS / FAIL
 sequential --+
 output.txt
```

Step by step, as done by `main()` in `src/conv_cuda.cu`:

| # | Step | Function(s) | Data |
|---|---|---|---|
| 0 | Start | `parseOptions`, `cudaFree(0)` | Reads the command-line options; creates the GPU "context" (one-off cost, timed separately). |
| 1 | Read input | `InputReader::readHeader`, `readMatrix` | `date.txt` → `F` in CPU memory. |
| 2 | Choose configuration | `autoStripCount`, `makeStripLayout` | Block size, number of strips, where the working rows live. |
| 3 | Allocate on GPU | `cudaMalloc`, `cudaMemcpyToSymbol` | Room for `F`, the halo rows and (optionally) the working rows; the 9 weights go to `c_kernel`. |
| 4 | Copy to GPU | `cudaMemcpy` (host → device) | CPU `F` → GPU `F`. |
| 5 | Compute | `saveStripHalosKernel`, then `convolveStripsKernel` | GPU `F` is overwritten with the result. |
| 6 | Copy back | `cudaMemcpy` (device → host) | GPU `F` → CPU `F`. |
| 7 | Write output | `writeMatrix` | CPU `F` → `output.txt`. |
| 8 | Clean up | `cudaFree`, `delete[]`, … | Every allocation freed exactly once. |

The sequential program `conv_seq` does steps 1, 5 and 7 only, all on the CPU.
With `--memory managed`, steps 3, 4 and 6 use one allocation shared by CPU and
GPU, and the driver moves the data.

**The benchmark around it** (`scripts/run_benchmarks.py`): for each size it
creates `date.txt` once, makes a reference output with `conv_seq`, then for each
variant runs the program **10 times as separate processes**. After every run it
checks `output.txt` with `compare_files` and appends the times and the
PASS/FAIL verdict to a CSV file. `scripts/summarize.py` then averages the 10
runs and computes the **speedups** (sequential time ÷ parallel time; above 1 means
the GPU version is faster).

## 5. How the two algorithms work

### Sequential: a sliding window of two rows

Walk down the image one row at a time. While row `i` is being overwritten:

```
 row i-1   already filtered      its original is in prevRow
 row i     being written now     its original is in currRow
 row i+1   still original in F   read directly
```

After row `i`, slide the window: `prevRow` and `currRow` swap pointers, and row
`i+1` is copied into `currRow` before it is overwritten. Extra memory: **2 rows**.

### CUDA: strips, halos and one barrier per row

**Why not one thread per pixel?** Thousands of threads would overwrite pixels in
an unpredictable order, so some would read neighbours that were already
overwritten: a race condition.

**Strips.** The image is cut into horizontal strips of whole rows, one **block
per strip**. Each block walks down its strip like the sequential program. The
block's threads share each row: with 256 threads, thread 0 takes columns 0, 256,
512, …, thread 1 takes 1, 257, 513, …. Since one thread handles many pixels,
this is called **thread aggregation**.

**Halos.** Block 1's first row needs the original last row of block 0, which
block 0 may already have overwritten. So **kernel 1** first saves, for every
strip, the original row just above and just below it (the **halos**). **Kernel
2**, which starts only after kernel 1 has finished, does the filtering and sees
neighbouring strips only through these copies.

**Example: 8 rows, 2 strips** (rows 0–3 and 4–7). Kernel 1 saves 4 halos: for
strip 0, row 0 (clamped, no row above) and row 4; for strip 1, row 3 and row 7
(clamped). Then block 0, at the same time as block 1:

```
start   prev = halo above, curr = row 0                       barrier
row 0   write row 0 from prev, curr, row 1; copy row 1 -> next  barrier, rotate
row 1   write row 1 from prev, curr, row 2; copy row 2 -> next  barrier, rotate
row 2   write row 2 from prev, curr, row 3; copy row 3 -> next  barrier, rotate
row 3   write row 3 from prev, curr, HALO BELOW (original row 4)
```

"Rotate" means `prev ← curr ← next`, with the old `prev` reused as the new
`next`: a pointer change, nothing is copied. Within one row step, the threads
only **read** `prev`, `curr` and row `i+1`, and only **write** row `i` and
`next`. Nothing is read and written in the same step, so threads cannot disturb
each other. The barrier closes the step before anything is reused.

**How many strips?** More strips mean more parallel blocks but 5 extra rows
each (2 halos + `prev`/`curr`/`next`). `--strips auto` uses as many blocks as
the GPU can run at once, but never strips shorter than 32 rows, so the extra
memory stays at most about 16 % of the image.

## 6. Function guide

Grouped by file, in the order worth reading them:

* **`convolution.hpp`**: `convolvePixel` computes one new pixel from three
  original rows (above, current, below): the 9 multiply-adds, with left/right
  clamping. It is marked `HOST_DEVICE`, so the **same** code runs on the CPU and
  the GPU.
* **`conv_seq.cpp`**: `convolveInPlaceSequential` is the 2-row sliding window of
  section 5.
* **`conv_kernels.cuh`**:
  * `autoStripCount`, `makeStripLayout` decide how many strips there are and how
    many rows each gets; `stripBegin`, `stripEnd` give the rows of strip `s`.
  * `saveStripHalosKernel` (CUDA kernel 1) copies each strip's original row above
    and below into `halos`.
  * `convolveStripsKernel` (CUDA kernel 2): each block walks down its strip with
    `prev`/`curr`/`next` and one `__syncthreads()` per row.
* **`conv_cuda.cu`**: `parseOptions` reads the command-line options; `main` runs
  and times the steps of section 4. `CUDA_CHECK` stops with a clear message if a
  CUDA call fails.
* **`matrix_io.cpp`**: `InputReader::readHeader` and `readMatrix` read `date.txt`
  in 1 MiB chunks (sizes and weights, then the matrix into a buffer the caller
  allocated); `writeMatrix` writes `F` to `output.txt`.
* **`timer.hpp`**: `Stopwatch` times each section in milliseconds; `ResultLine`
  prints the one-line `@@RESULT key=value …` summary the scripts read.
* **`generate_input.cpp`**: `main` writes a random `date.txt` (pixels 0..255,
  weights −5..5); the same seed always gives the same file.
* **`compare_files.cpp`**: `compareFiles` compares two files byte by byte and
  reports the line and column of the first difference.
* **`run_benchmarks.py`**: `benchmark_variant` runs a variant 10× as new processes
  (`run_and_time`), checks each output (`verify`) and writes the CSV rows.
  **`summarize.py`**: `summarize` averages the runs and computes the speedups.

## 7. How we know the result is right

The CPU and the GPU call the same `convolvePixel` and use integers, so a correct
GPU output is **byte-for-byte identical** to the sequential one. `compareFiles`
checks exactly that after every benchmark run. Without a GPU, `make
emulator-test` runs the real kernels on CPU threads under ThreadSanitizer, a
tool that reports race conditions. When we broke the kernel on purpose in 4
different ways (for example, by removing a barrier), it caught every one.
