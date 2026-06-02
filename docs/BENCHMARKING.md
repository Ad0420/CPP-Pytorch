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

It builds the C++ benchmark, runs it, checks the result against the stored
baseline, then runs the parity gate + head-to-head table. The process exits
non-zero if the parity gate fails, so it is safe to wire into CI.

First run creates `.venv` and fetches Google Benchmark; both are cached after.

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

## Status

The harness runs end to end today. cppt has no ops yet, so the candidate is a
NumPy reference stand-in (labelled `REF` in the output) that exercises the gate
and table; its speed column is not a cppt claim. When the cppt Python binding
exists, the script imports it automatically (`--require-cppt` to enforce its
presence). The C++ benchmark currently times scalar baseline loops that the NEON
kernels will replace op-by-op.
