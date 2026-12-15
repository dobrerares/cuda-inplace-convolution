#!/usr/bin/env python3
"""
run_benchmarks.py - runs every program variant 10 separate times per test case,
logs each run's timings to .csv files and verifies EVERY run's output.txt.

Usage (from the repository root, after `make`):

    python3 scripts/run_benchmarks.py                 # full benchmark: 10, 1000, 10000
    python3 scripts/run_benchmarks.py --sizes 10 1000 # only some test cases
    python3 scripts/run_benchmarks.py --skip-cuda     # only the sequential program
    python3 scripts/run_benchmarks.py --runs 3        # fewer runs (quick smoke test)

What it does, for every test case N = M = size:

  1. Generates runs/N<size>/date.txt ONCE with bin/generate_input (fixed seed),
     unless it already exists. Every run then reads this same file.
  2. Runs bin/conv_seq once more (an extra, untimed run) and keeps its output as
     runs/N<size>/output_seq_reference.txt: the ground truth.
  3. For every variant (sequential + every CUDA config in VARIANTS below):
        for run = 1 .. 10:
            - delete output.txt
            - start the program as a NEW PROCESS (never 10 calls in one process)
              and measure the wall-clock time of the whole process
            - read the program's own "@@RESULT" line (section timings)
            - call bin/compare_files reference output.txt -> PASS / FAIL
            - append one row to results/raw/<test>_<variant>.csv and to
              results/all_runs.csv
  4. Calls summarize.py to compute the arithmetic means and speedups and writes
     results/summary.csv and results/summary.md.

Only the Python standard library is used (Python >= 3.8).
"""
import argparse
import csv
import os
import platform
import shutil
import subprocess
import sys
import time

# ---------------------------------------------------------------------------
# Paths (all relative to the repository root, whatever the current directory)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if platform.system() == "Windows" else ""
BIN = os.path.join(ROOT, "bin")


def binary(name):
    """Absolute path of a compiled program in ./bin."""
    return os.path.join(BIN, name + EXE)


# ---------------------------------------------------------------------------
# The variants that are benchmarked. Edit this list to add/remove configs.
#   name : short id used in file names and tables
#   args : command-line arguments of the program
#   desc : human description (goes into the tables)
# ---------------------------------------------------------------------------
SEQ_VARIANT = {"name": "seq", "program": "conv_seq", "args": [],
               "desc": "Sequential C++ (1 CPU thread, 2 row buffers)"}

CUDA_VARIANTS = [
    {"name": "cuda-pinned-b256", "args": ["--memory", "pinned", "--block", "256"],
     "desc": "CUDA, pinned host memory, 256 thr/block, auto strips"},
    {"name": "cuda-pinned-b128", "args": ["--memory", "pinned", "--block", "128"],
     "desc": "CUDA, pinned, 128 thr/block, auto strips"},
    {"name": "cuda-pinned-b512", "args": ["--memory", "pinned", "--block", "512"],
     "desc": "CUDA, pinned, 512 thr/block, auto strips"},
    {"name": "cuda-pinned-b1024", "args": ["--memory", "pinned", "--block", "1024"],
     "desc": "CUDA, pinned, 1024 thr/block, auto strips"},
    {"name": "cuda-pageable-b256", "args": ["--memory", "pageable", "--block", "256"],
     "desc": "CUDA, pageable host memory (new[] + cudaMalloc), 256 thr/block"},
    {"name": "cuda-managed-b256", "args": ["--memory", "managed", "--block", "256"],
     "desc": "CUDA, unified/managed memory (single allocation), 256 thr/block"},
    {"name": "cuda-pinned-b256-global", "args": ["--memory", "pinned", "--block", "256", "--rows", "global"],
     "desc": "CUDA, pinned, 256 thr/block, working rows forced to global memory"},
    {"name": "cuda-pinned-b256-s1", "args": ["--memory", "pinned", "--block", "256", "--strips", "1"],
     "desc": "CUDA, pinned, 256 thr/block, ONE strip (minimum memory: 5 rows)"},
]
for v in CUDA_VARIANTS:
    v["program"] = "conv_cuda"

# Columns of every .csv file (one row per program execution).
CSV_COLUMNS = [
    "test_case", "N", "M", "variant", "program", "run",
    "wall_ms",        # whole process, measured by this script
    "total_ms",       # whole program, measured inside the program
    "init_ms", "read_ms", "alloc_ms", "h2d_ms",
    "compute_ms",     # seq: convolution loop; cuda: both kernels (cudaEvent)
    "d2h_ms", "write_ms",
    "matrix_bytes", "aux_bytes",
    "memory", "rows", "block", "strips", "rows_per_strip", "gpu",
    "verified",       # PASS / FAIL from compare_files
    "verify_message",
]


def parse_result_line(stdout):
    """Turns '@@RESULT a=1 b=2' (printed by the programs) into a dict."""
    for line in stdout.splitlines():
        if line.startswith("@@RESULT"):
            fields = {}
            for token in line.split()[1:]:
                key, _, value = token.partition("=")
                fields[key] = value
            return fields
    return None


def run_and_time(cmd, cwd):
    """Runs one program as a separate process. Returns (wall_ms, stdout, stderr, returncode)."""
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return wall_ms, proc.stdout, proc.stderr, proc.returncode


def verify(reference, candidate):
    """Calls the dedicated C++ comparison program. Returns ('PASS'|'FAIL', message)."""
    proc = subprocess.run([binary("compare_files"), reference, candidate],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    text = (proc.stdout + proc.stderr).strip()
    return ("PASS" if proc.returncode == 0 else "FAIL"), text


def ensure_input(case_dir, size, seed, regenerate):
    """Generates date.txt once per test case (reused by every run)."""
    date_txt = os.path.join(case_dir, "date.txt")
    if os.path.exists(date_txt) and not regenerate:
        print("  date.txt already exists, reusing it (use --regenerate for a new one)")
        return
    subprocess.run([binary("generate_input"), str(size), str(size), str(seed), "date.txt"],
                   cwd=case_dir, check=True)


def make_reference(case_dir):
    """One extra (untimed) sequential run -> output_seq_reference.txt."""
    out = os.path.join(case_dir, "output.txt")
    ref = os.path.join(case_dir, "output_seq_reference.txt")
    proc = subprocess.run([binary("conv_seq")], cwd=case_dir, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True)
    if proc.returncode != 0:
        sys.exit("reference run failed:\n" + proc.stderr)
    shutil.move(out, ref)
    return ref


def benchmark_variant(variant, size, runs, case_dir, reference, raw_dir, all_writer):
    """Runs one variant `runs` times. Returns the number of failed verifications."""
    test_case = "N{}".format(size)
    raw_path = os.path.join(raw_dir, "{}_{}.csv".format(test_case, variant["name"]))
    failures = 0
    with open(raw_path, "w", newline="") as raw_file:
        raw_writer = csv.DictWriter(raw_file, fieldnames=CSV_COLUMNS)
        raw_writer.writeheader()
        for run in range(1, runs + 1):
            output = os.path.join(case_dir, "output.txt")
            if os.path.exists(output):
                os.remove(output)  # a stale file must never make a run PASS

            cmd = [binary(variant["program"])] + variant["args"]
            wall_ms, out, err, code = run_and_time(cmd, case_dir)
            result = parse_result_line(out)
            if code != 0 or result is None:
                print("    run {:2d}: PROGRAM ERROR (exit {})\n{}".format(run, code, err.strip()))
                status, message = "FAIL", "program error: " + err.strip().replace("\n", " | ")
                result = result or {}
            else:
                status, message = verify(reference, output)

            row = {key: "" for key in CSV_COLUMNS}
            row.update({k: v for k, v in result.items() if k in CSV_COLUMNS})
            row.update({
                "test_case": test_case, "N": size, "M": size,
                "variant": variant["name"], "program": variant["program"], "run": run,
                "wall_ms": "{:.4f}".format(wall_ms),
                "compute_ms": result.get("compute_ms", result.get("kernel_ms", "")),
                "verified": status, "verify_message": message,
            })
            raw_writer.writerow(row)
            all_writer.writerow(row)
            failures += status != "PASS"
            print("    run {:2d}: wall {:10.2f} ms | compute {:>10} ms | {}".format(
                run, wall_ms, row["compute_ms"] or "-", status))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 1000, 10000],
                        help="test cases (N = M = size). Default: 10 1000 10000")
    parser.add_argument("--runs", type=int, default=10, help="runs per variant (default 10)")
    parser.add_argument("--seed", type=int, default=42, help="seed for date.txt (default 42)")
    parser.add_argument("--regenerate", action="store_true",
                        help="create date.txt again even if it already exists")
    parser.add_argument("--skip-cuda", action="store_true", help="benchmark only the sequential program")
    parser.add_argument("--only", nargs="+", help="only these variant names (seq is always run)")
    args = parser.parse_args()

    for prog in ["generate_input", "conv_seq", "compare_files"]:
        if not os.path.exists(binary(prog)):
            sys.exit("missing {} - run `make` first".format(binary(prog)))
    variants = [SEQ_VARIANT]
    if not args.skip_cuda:
        if not os.path.exists(binary("conv_cuda")):
            sys.exit("missing {} - run `make` (or use --skip-cuda)".format(binary("conv_cuda")))
        variants += [v for v in CUDA_VARIANTS if not args.only or v["name"] in args.only]

    results_dir = os.path.join(ROOT, "results")
    raw_dir = os.path.join(results_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    all_path = os.path.join(results_dir, "all_runs.csv")

    total_failures = 0
    with open(all_path, "w", newline="") as all_file:
        all_writer = csv.DictWriter(all_file, fieldnames=CSV_COLUMNS)
        all_writer.writeheader()
        for size in args.sizes:
            case_dir = os.path.join(ROOT, "runs", "N{}".format(size))
            os.makedirs(case_dir, exist_ok=True)
            print("\n=== Test case N = M = {} (kernel 3x3) ===".format(size))
            ensure_input(case_dir, size, args.seed, args.regenerate)
            reference = make_reference(case_dir)
            for variant in variants:
                print("  variant {}: {}".format(variant["name"], variant["desc"]))
                total_failures += benchmark_variant(variant, size, args.runs, case_dir,
                                                    reference, raw_dir, all_writer)
                all_file.flush()

    # Means, speedups, Markdown tables.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import summarize
    summarize.summarize(all_path, results_dir, {v["name"]: v["desc"] for v in [SEQ_VARIANT] + CUDA_VARIANTS})

    print("\nAll runs logged to {}".format(all_path))
    print("Verification: {}".format("ALL RUNS PASSED" if total_failures == 0
                                    else "{} RUN(S) FAILED".format(total_failures)))
    return 0 if total_failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
