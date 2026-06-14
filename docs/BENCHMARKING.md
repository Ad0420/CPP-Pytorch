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

The harness measures the real cppt ops (tensor + dispatch + NEON/Accelerate kernels)
against PyTorch, with exact parity (0 error) for add, mul, relu, sum, and matmul.

### Small ops vs `torch.eager` (M1 Pro, fp32)

After cutting per-op overhead ~6× (a caching allocator, a `TensorIterator` fast path, and
an inline small-vector for shapes), cppt beats torch-eager on small tensors — the regime
where per-op overhead dominates:

| op (small n)     | cppt vs torch-eager |
|------------------|---------------------|
| add / mul / relu | 1.1–1.3× faster |
| sum              | 1.4–2× faster |
| matmul           | 1.1–1.7× faster |

At large tensor sizes the work becomes compute-bound (both call Accelerate) and the two
converge. `torch.compile` (~17 µs/call on a single op) is not a fair single-op baseline —
its win is fusing op *chains*, which a single-op microbenchmark doesn't exercise.

### MNIST — a 784→128→10 MLP vs PyTorch (median of 10 runs)

End to end on a real task (same model, hyperparameters, and data; matching accuracy). cppt is
single-threaded, so PyTorch is shown both pinned to one core (a fair single-thread comparison)
and at its out-of-the-box thread count (normal CPU usage):

| metric | cppt | PyTorch (1 core) | PyTorch (out-of-the-box) |
|--------|------|------------------|--------------------------|
| training (15 epochs)    | **2.8 s**   | 3.6 s   | 6.0 s |
| inference, single image | **12.7 µs** | 14.7 µs | 14.6 µs |
| inference, 10k batch    | **2.1 ms**  | 3.8 ms  | 3.3 ms |
| test accuracy           | 97.58% | 97.66% | 97.66% |

cppt wins every speed metric against both configurations — 20–53% faster on training, ~13% on
single-image, 35–45% on batch (median of 10 runs; cppt's training spread was 2.75 / 2.83 / 2.90 s,
min / median / max). The training win came from vectorizing the in-place SGD update
(`add_scaled_`, a NEON fused multiply-add): profiling showed the optimizer step was ~37% of
training, and vectorizing it cut training from ~4.2 s to ~2.8 s. PyTorch's default
multi-threading is counter-productive at this batch size — slower than its own single thread —
which is why the out-of-the-box column is slowest. cppt is single-threaded; large
multi-threaded training remains PyTorch's domain.
