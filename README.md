# In-place 3×3 matrix convolution: sequential C++ vs CUDA

This project filters an `N × M` image `F` with a 3×3 kernel `C`, **writing the result back into `F` itself**. It uses no second matrix, only a few row-sized vectors (`O(n)` extra memory). There are two implementations:

* **`conv_seq`**: a sequential C++ baseline (one CPU thread, 2 row buffers).
* **`conv_cuda`**: a CUDA version in which each GPU block sweeps a horizontal strip of rows (5 row buffers per strip, no race conditions).

Both read `date.txt` and write `output.txt`. A verifier checks that every CUDA output is **byte-for-byte identical** to the sequential one.

> 📘 **Documentation for the assignment:** [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md),
> with the 5 required sections (requirements, design, implementation, tests, results).
>
> 🎓 **New to CUDA?** Start with [`docs/PRIMER.md`](docs/PRIMER.md), a short explainer
> (under 5 pages) covering the CUDA basics, the data flow and every function.
> It is not part of the graded documentation.

---

## The idea in 30 seconds

Overwriting a pixel destroys a value that its neighbours still need. The fix is to keep **copies of the original rows** that are still needed, and nothing more:

```
Sequential: walk down the rows; keep the original of the previous row and the
            current row (2 vectors of length M). The next row is still untouched.

CUDA:       cut the matrix into S strips of full rows; block s owns strip s.
            Kernel 1 saves the original row above and below every strip ("halos").
            Kernel 2: each block walks down its strip with 3 rotating row buffers
            (prev/curr/next) and one __syncthreads() barrier per row.
            Threads share each row: thread t handles columns t, t+B, t+2B, ...
```

`S` (the number of strips) is the number of blocks the GPU can run at once (a property of the GPU, not of the input), but never more than `⌈N/32⌉`. The extra memory, `5·S·M` integers, is therefore `O(M)`, and at most about 16 % of the matrix.

## Requirements

* Linux (or Windows with CMake + Visual Studio), `g++` ≥ 5 (C++11 or newer)
* **NVIDIA GPU + CUDA Toolkit ≥ 11.5** for `conv_cuda` (tested to compile with 12.6 and 13.0)
* Python ≥ 3.8 (standard library only) for the benchmark scripts

## Quick start

```bash
# 1. Build everything into ./bin
make                              # if -arch=native fails: make CUDA_ARCH=-arch=sm_86

# 2. (optional) Check the CUDA kernels for race conditions, no GPU needed
make emulator-test                # 227 checks on CPU threads under ThreadSanitizer

# 3. Try it by hand
cd /tmp && mkdir conv && cd conv
~/path/to/repo/bin/generate_input 1000 1000 42      # -> date.txt
~/path/to/repo/bin/conv_seq                          # -> output.txt
cp output.txt output_seq.txt
~/path/to/repo/bin/conv_cuda --memory pinned --block 256
~/path/to/repo/bin/compare_files output_seq.txt output.txt    # -> PASS

# 4. The full benchmark: 3 sizes x 9 variants x 10 runs, every run verified
python3 scripts/run_benchmarks.py
python3 scripts/summarize.py --update-docs       # pastes the tables into the docs
```

Results go to `results/` (`all_runs.csv`, one CSV per test case and variant in `raw/`, `summary.csv`, `summary.md`). Input and output files go to `runs/N<size>/`. The 10000×10000 case needs about 1.3 GB of disk space.

## Repository layout

| Path | What it is |
|---|---|
| `src/convolution.hpp` | `convolvePixel()`: the formula, shared by the CPU and the GPU |
| `src/conv_seq.cpp` | sequential in-place baseline |
| `src/conv_kernels.cuh` | the two CUDA kernels (halo saving + strip sweep) |
| `src/conv_cuda.cu` | CUDA host program: options, memory, transfers, timing |
| `src/matrix_io.*` | fast buffered reader/writer for `date.txt` / `output.txt` |
| `src/generate_input.cpp` | random `date.txt` generator (fixed seed, reproducible) |
| `src/compare_files.cpp` | `compareFiles()`: the PASS/FAIL verifier |
| `src/timer.hpp` | stopwatch and the `@@RESULT` timing line |
| `tests/kernel_emulator.cpp` | runs the real kernels on CPU threads (+ ThreadSanitizer) |
| `scripts/run_benchmarks.py` | 10 separate runs per variant, CSV logging, per-run verification |
| `scripts/summarize.py` | arithmetic means, speedups, Markdown tables |
| `docs/DOCUMENTATION.md` | the full project documentation |
| `docs/PRIMER.md` | beginner primer: CUDA basics, data flow, function guide |

## `conv_cuda` options

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--block` | 32 … 1024 (multiple of 32) | 256 | threads per block |
| `--strips` | number or `auto` | `auto` | strips (= blocks); `auto` = as many as the GPU runs at once, at most ⌈N/32⌉ |
| `--memory` | `pageable`, `pinned`, `managed` | `pinned` | host memory type (`managed` = a single CPU+GPU allocation) |
| `--rows` | `auto`, `shared`, `global` | `auto` | where each block keeps its 3 working rows |
| `--input` / `--output` | paths | `date.txt` / `output.txt` | files |
