# Benchmarking & parity

This is the measurement infrastructure every speed claim in the project passes
through. Two layers measure two different things:

- **C++ microbenchmark** (`bench/`, Google Benchmark) — pure kernel cost in ns/op,
  with no language-binding overhead. This is where a NEON kernel's per-element
  cost is tracked and regression-gated.
- **PyTorch head-to-head** (`scripts/parity_and_speed.py`) — end-to-end op latency
  including the dispatch/binding overhead, compared against PyTorch eager and
  `torch.compile` on identical inputs. This is where the "beats PyTorch on
  small-op latency" claim is actually decided, because that overhead is the thing
  we are trying to undercut.

A number from one layer is never substituted for the other.

## One command

```
./scripts/run_bench.sh                 # CPU; eager + torch.compile
./scripts/run_bench.sh --device mps    # MPS path (device synced before timing)
./scripts/run_bench.sh --no-compile    # skip the torch.compile column
```

It builds the C++ benchmark and the cppt Python binding, runs the benchmark,
checks the result against the stored baseline, then runs the parity gate +
head-to-head table. The process exits non-zero if the parity gate fails, so it is
safe to wire into CI.

First run creates `.venv` and fetches Google Benchmark + pybind11; all are cached
after.

## How the harness calls cppt

The head-to-head times cppt the same way it times torch: as a normal Python call.
`python/binding.cpp` is a pybind11 module (built as the `cppt_py` target into
`build/python/cppt*.so`) exposing the ops and numpy <-> tensor conversion. The
library itself stays Python-free — the binding is a separate target that links
`cppt_impl`, not part of it. `run_bench.sh` builds it with `-DCPPT_BUILD_PYTHON=ON`
and puts `build/python` on `PYTHONPATH`; the script runs with `--require-cppt` so a
missing binding fails loudly instead of silently falling back to the NumPy stand-in.

numpy <-> tensor conversion is done *outside* every timed region, so the timed call
is only the op itself, matching how torch is timed.

## Methodology (the rules that keep numbers honest)

- **Warm-up is outside the timed region.** `torch.compile`'s JIT compile happens
  during warm-up and is never counted. Measure cold start deliberately, not by
  accident.
- **Median + IQR over many samples**, never a single reading. Each sample times a
  loop of `--inner` invocations to clear timer granularity; `--reps` samples are
  taken and the median/IQR reported.
- **ns/op for small ops.** Small-tensor latency is the arena; report it directly.
- **Device sync before stopping the clock** on MPS/CUDA. CPU paths need no sync.
- **Problem sizes are pinned and printed** on every row.
- **Baseline is named on every result** — eager vs compiled are separate columns.

### Apple Silicon variance

The M1 Pro schedules across performance (P) and efficiency (E) cores, which is
the dominant source of run-to-run variance. Treat a change as real only when it
exceeds the IQR and survives repeat runs; for the C++ layer, watch the `cv`
(coefficient of variation) column and discard runs taken under background load.

## Parity gate

Every op is checked against PyTorch eager (fp32: `rtol=1e-5`, `atol=1e-6`) before
any speed number for it is reported. A failing op is printed and excluded from the
table; the overall run exits non-zero. The gate is the precondition for a speed
claim, not a separate step.

## Regression tracking

`scripts/check_regression.py` compares a benchmark run's median against a stored
baseline in `bench/baselines/` and flags anything slower by more than the
threshold (default 5%). Update a baseline only after an intended, verified
speedup:

```
python scripts/check_regression.py \
    --results build/bench_results/latest.json \
    --baseline bench/baselines/cpu.json --update
```

## Current results

The harness now measures the real cppt ops (Tensor Core + dispatch + NEON/Accelerate
kernels) against PyTorch. Parity passes exactly (0 error) for add, mul, relu, sum,
and matmul.

Speed, M1 Pro CPU, fp32, median ns/op, eager baseline (`cppt/eager` > 1 means cppt
is faster):

| op (n)        | cppt    | torch eager | cppt/eager |
|---------------|---------|-------------|------------|
| add (1)       | ~2.8 us | ~1.1 us     | 0.40x      |
| relu (1)      | ~2.1 us | ~1.0 us     | 0.47x      |
| sum (1)       | ~1.06 us| ~1.47 us    | 1.39x      |
| sum (128)     | ~1.08 us| ~1.58 us    | 1.47x      |
| matmul (8x8)  | ~1.20 us| ~1.41 us    | 1.17x      |
| matmul (32x32)| ~1.44 us| ~1.73 us    | 1.20x      |

Read this honestly:

- **Elementwise add/mul/relu currently *lose* to eager (~0.4–0.5x).** The cost is
  ~2.4 us of fixed per-op overhead, flat from n=1 to n=1024 — it is overhead, not
  compute. The in-place `BM_add_inplace` benchmark isolates it: in-place add (no
  output allocation) is ~1.9 us at n=1 vs ~2.4 us for allocating add, so output
  allocation is ~0.5 us and the remaining ~1.9 us is dispatch + TensorIterator
  setup. Both are the kernels/dispatch layers' target, not the kernel math.
- **sum and matmul already win.** sum beats eager ~1.2–1.5x; matmul edges it
  ~1.05–1.2x at small sizes (both call Accelerate, cppt wins on lower per-call
  overhead).
- **torch.compile is ~17 us/call here and is not a fair small-op baseline** — its
  win is fusing op *chains*, which a single-op microbenchmark does not exercise. It
  is reported for completeness, not as a cppt win.

Bottom line for the milestone: cppt does **not** yet beat PyTorch-eager on
elementwise small ops; the blocker is per-op overhead, not kernel compute, and it
is quantified above for the kernel and dispatch layers to act on. sum and matmul
already pass the "faster + parity" bar.
