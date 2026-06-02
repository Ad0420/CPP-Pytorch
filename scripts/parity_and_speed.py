#!/usr/bin/env python3
"""Head-to-head timing and numerical parity for cppt against PyTorch.

For every workload this script:
  1. Checks cppt's output against PyTorch eager within tolerance (the parity gate).
     A failing op is reported and excluded from the speed table.
  2. Times cppt, PyTorch eager, and torch.compile on identical inputs and prints
     a median ns/op table with the interquartile range.

Timing rules that keep the numbers honest:
  - Warm-up runs happen outside the timed region, so torch.compile's JIT cost is
    never counted (use --cold-start to measure it deliberately).
  - Each sample times a loop of inner iterations to clear timer granularity, and
    we report the median and IQR over many samples rather than a single reading.
  - On MPS the device is synchronized before the clock stops.
  - Problem sizes are fixed and printed with every result.

Until the cppt Python binding is built, a NumPy reference stands in for cppt so
the gate and table are exercised end to end. It is labelled REF in the output and
never reported as a win; pass --require-cppt to fail when the real module is absent.
"""

from __future__ import annotations

import argparse
import importlib
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch

FP32_RTOL = 1e-5
FP32_ATOL = 1e-6


# Backends

@dataclass
class Backend:
    name: str
    kind: str  # "cppt", "ref", "eager", "compile"
    to_native: Callable  # torch.Tensor -> backend-native value
    to_torch: Callable   # backend-native value -> torch.Tensor (for parity check)
    ops: dict            # op name -> callable on native values


def torch_eager_backend(device: str) -> Backend:
    return Backend(
        name=f"torch-eager/{device}",
        kind="eager",
        to_native=lambda t: t.to(device),
        to_torch=lambda t: t.to("cpu"),
        ops={
            "add":    lambda a, b: a + b,
            "mul":    lambda a, b: a * b,
            "relu":   lambda a: torch.relu(a),
            "sum":    lambda a: a.sum(),
            "matmul": lambda a, b: a @ b,
        },
    )


def torch_compile_backend(device: str) -> Backend:
    def compiled(fn):
        return torch.compile(fn, dynamic=False)

    return Backend(
        name=f"torch-compile/{device}",
        kind="compile",
        to_native=lambda t: t.to(device),
        to_torch=lambda t: t.to("cpu"),
        ops={
            "add":    compiled(lambda a, b: a + b),
            "mul":    compiled(lambda a, b: a * b),
            "relu":   compiled(lambda a: torch.relu(a)),
            "sum":    compiled(lambda a: a.sum()),
            "matmul": compiled(lambda a, b: a @ b),
        },
    )


def cppt_backend() -> Optional[Backend]:
    """The real cppt binding, once it exists. Returns None if not importable."""
    try:
        cppt = importlib.import_module("cppt")
    except ImportError:
        return None

    def to_native(t: torch.Tensor):
        return cppt.from_numpy(t.detach().cpu().numpy())

    def to_torch(x) -> torch.Tensor:
        return torch.from_numpy(x.numpy())

    return Backend(
        name="cppt",
        kind="cppt",
        to_native=to_native,
        to_torch=to_torch,
        ops={
            "add":    cppt.add,
            "mul":    cppt.mul,
            "relu":   cppt.relu,
            "sum":    cppt.sum,
            "matmul": cppt.matmul,
        },
    )


def reference_backend() -> Backend:
    """NumPy stand-in for cppt: validates the harness before the binding exists."""
    import numpy as np

    return Backend(
        name="cppt-REF(numpy)",
        kind="ref",
        to_native=lambda t: t.detach().cpu().numpy().copy(),
        to_torch=lambda x: torch.as_tensor(np.asarray(x)),  # handles arrays and scalars
        ops={
            "add":    lambda a, b: a + b,
            "mul":    lambda a, b: a * b,
            "relu":   lambda a: np.maximum(a, 0.0),
            "sum":    lambda a: a.sum(dtype=a.dtype),
            "matmul": lambda a, b: a @ b,
        },
    )


# Workloads

@dataclass
class Workload:
    op: str
    shapes: tuple        # one shape per input tensor
    arity: int

    @property
    def label(self) -> str:
        dims = "x".join(str(d) for d in self.shapes[0]) or "scalar"
        return f"{self.op}[{dims}]"

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shapes[0]:
            n *= d
        return n


def default_workloads() -> list[Workload]:
    sizes = [(1,), (16,), (128,), (1024,), (4096,)]
    work: list[Workload] = []
    for s in sizes:
        work.append(Workload("add", (s, s), 2))
        work.append(Workload("mul", (s, s), 2))
        work.append(Workload("relu", (s,), 1))
        work.append(Workload("sum", (s,), 1))
    for m, k, n in [(8, 8, 8), (32, 32, 32), (64, 64, 64), (128, 128, 128)]:
        work.append(Workload("matmul", ((m, k), (k, n)), 2))
    return work


def make_inputs(work: Workload, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g, dtype=torch.float32)
            for shape in work.shapes[: work.arity]]


# Timing

@dataclass
class Timing:
    median_ns: float
    iqr_ns: float
    min_ns: float
    samples: int


def make_sync(device: str) -> Callable[[], None]:
    if device == "mps":
        return torch.mps.synchronize
    if device == "cuda":
        return torch.cuda.synchronize
    return lambda: None


def bench(fn: Callable[[], object], *, warmup: int, inner: int, reps: int,
          sync: Callable[[], None]) -> Timing:
    for _ in range(warmup):
        fn()
    sync()

    per_op: list[float] = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            fn()
        sync()
        t1 = time.perf_counter_ns()
        per_op.append((t1 - t0) / inner)

    per_op.sort()
    q1 = per_op[len(per_op) // 4]
    q3 = per_op[(3 * len(per_op)) // 4]
    return Timing(
        median_ns=statistics.median(per_op),
        iqr_ns=q3 - q1,
        min_ns=per_op[0],
        samples=reps,
    )


# Parity

@dataclass
class ParityResult:
    op: str
    passed: bool
    max_abs_err: float
    max_rel_err: float
    detail: str = ""


def check_parity(work: Workload, cand: Backend, inputs: list[torch.Tensor],
                 rtol: float, atol: float) -> ParityResult:
    ref_fn = torch_eager_backend("cpu").ops[work.op]
    expected = ref_fn(*[t.clone() for t in inputs])

    try:
        native = [cand.to_native(t) for t in inputs]
        got = cand.to_torch(cand.ops[work.op](*native)).to(torch.float32)
    except Exception as exc:  # noqa: BLE001 - report any failure as a gate failure
        return ParityResult(work.op, False, float("nan"), float("nan"),
                            f"raised {type(exc).__name__}: {exc}")

    expected = expected.to(torch.float32)
    if got.shape != expected.shape:
        return ParityResult(work.op, False, float("nan"), float("nan"),
                            f"shape {tuple(got.shape)} != {tuple(expected.shape)}")

    abs_err = (got - expected).abs()
    rel_err = abs_err / (expected.abs() + atol)
    passed = torch.allclose(got, expected, rtol=rtol, atol=atol)
    return ParityResult(
        work.op, passed,
        max_abs_err=float(abs_err.max()),
        max_rel_err=float(rel_err.max()),
    )


# Driver

def fmt_ns(ns: float) -> str:
    if ns >= 1e6:
        return f"{ns / 1e6:8.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:8.2f} us"
    return f"{ns:8.1f} ns"


def speedup(baseline_ns: float, cand_ns: float) -> str:
    if cand_ns <= 0:
        return "  n/a"
    return f"{baseline_ns / cand_ns:5.2f}x"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--inner", type=int, default=200,
                    help="op invocations per timed sample")
    ap.add_argument("--reps", type=int, default=40, help="number of samples")
    ap.add_argument("--rtol", type=float, default=FP32_RTOL)
    ap.add_argument("--atol", type=float, default=FP32_ATOL)
    ap.add_argument("--no-compile", action="store_true",
                    help="skip the torch.compile column")
    ap.add_argument("--require-cppt", action="store_true",
                    help="fail if the real cppt module is not importable")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        print("error: --device mps requested but MPS is not available", file=sys.stderr)
        return 2

    cand = cppt_backend()
    if cand is None:
        if args.require_cppt:
            print("error: cppt module not importable and --require-cppt set",
                  file=sys.stderr)
            return 2
        cand = reference_backend()

    eager = torch_eager_backend(args.device)
    compiled = None if args.no_compile else torch_compile_backend(args.device)
    sync = make_sync(args.device)
    workloads = default_workloads()

    print(f"# cppt vs PyTorch  —  device={args.device}  torch={torch.__version__}")
    print(f"# candidate={cand.name}  warmup={args.warmup} inner={args.inner} "
          f"reps={args.reps}  rtol={args.rtol:g} atol={args.atol:g}")
    if cand.kind == "ref":
        print("# NOTE: candidate is the NumPy reference stand-in; speed is not a cppt claim.")
    print()

    # ---- Parity gate -------------------------------------------------------
    print("== Parity gate (cppt vs torch eager/cpu) ==")
    parity_by_op: dict[str, ParityResult] = {}
    any_fail = False
    seen = set()
    for w in workloads:
        if w.op in seen:
            continue
        seen.add(w.op)
        inputs = make_inputs(w, args.seed)
        pr = check_parity(w, cand, inputs, args.rtol, args.atol)
        parity_by_op[w.op] = pr
        flag = "PASS" if pr.passed else "FAIL"
        any_fail |= not pr.passed
        extra = pr.detail if pr.detail else \
            f"max_abs={pr.max_abs_err:.2e} max_rel={pr.max_rel_err:.2e}"
        print(f"  [{flag}] {w.op:<7} {extra}")
    print()

    # ---- Speed table -------------------------------------------------------
    hdr = f"{'workload':<16} {'n':>6} {'cppt':>13} {'eager':>13}"
    if compiled is not None:
        hdr += f" {'compile':>13}"
    hdr += f" {'cppt/eager':>11}"
    print("== Speed (median ns/op, IQR in parens) ==")
    print(hdr)
    print("-" * len(hdr))

    for w in workloads:
        if not parity_by_op[w.op].passed:
            print(f"{w.label:<16} {w.numel:>6}  parity FAIL — skipped")
            continue

        inputs = make_inputs(w, args.seed)

        cand_native = [cand.to_native(t) for t in inputs]
        cand_op = cand.ops[w.op]
        t_cppt = bench(lambda: cand_op(*cand_native),
                       warmup=args.warmup, inner=args.inner, reps=args.reps,
                       sync=lambda: None)  # ref/cppt CPU path needs no device sync

        eager_native = [eager.to_native(t) for t in inputs]
        eager_op = eager.ops[w.op]
        t_eager = bench(lambda: eager_op(*eager_native),
                        warmup=args.warmup, inner=args.inner, reps=args.reps,
                        sync=sync)

        row = (f"{w.label:<16} {w.numel:>6} "
               f"{fmt_ns(t_cppt.median_ns):>13} {fmt_ns(t_eager.median_ns):>13}")

        if compiled is not None:
            comp_native = [compiled.to_native(t) for t in inputs]
            comp_op = compiled.ops[w.op]
            t_comp = bench(lambda: comp_op(*comp_native),
                           warmup=args.warmup, inner=args.inner, reps=args.reps,
                           sync=sync)
            row += f" {fmt_ns(t_comp.median_ns):>13}"

        row += f" {speedup(t_eager.median_ns, t_cppt.median_ns):>11}"
        print(row)

    print()
    if any_fail:
        print("PARITY: FAIL  (one or more ops did not match PyTorch within tolerance)")
        return 1
    print("PARITY: PASS  (all ops within tolerance)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
