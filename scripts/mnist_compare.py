#!/usr/bin/env python3
"""End-to-end MNIST comparison: cppt vs PyTorch, both driven from Python.

Runs each configuration N times (default 10) and reports min/median/max per metric:
  - cppt (Python)     examples/mnist_cppt.py            (cppt is single-threaded)
  - torch (1 thread)  examples/mnist_torch.py --threads 1   (fair single-thread)
  - torch (default)   examples/mnist_torch.py               (out-of-the-box)

Both sides run from Python, so they pay the same language-boundary cost -- an
apples-to-apples comparison. Build the binding first:

  cmake -B build -DCPPT_BUILD_PYTHON=ON && cmake --build build
  python scripts/mnist_compare.py            # or: python scripts/mnist_compare.py 5
"""
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

CONFIGS = {
    "cppt (Python)":    [PY, "examples/mnist_cppt.py"],
    "torch (1 thread)": [PY, "examples/mnist_torch.py", "--threads", "1"],
    "torch (default)":  [PY, "examples/mnist_torch.py"],
}


def parse(text):
    def grab(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else float("nan")
    accs = re.findall(r"(?:Final test accuracy:|test_acc)\s*([\d.]+)%", text)
    return {
        "training_s": grab(r"training:\s+([\d.]+)\s*s"),
        "single_us":  grab(r"single image.*?([\d.]+)\s*us"),
        "batch_ms":   grab(r"full test set.*?([\d.]+)\s*ms"),
        "acc_pct":    float(accs[-1]) if accs else float("nan"),
    }


def main():
    env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "build", "python")}
    data = {name: [] for name in CONFIGS}
    for name, cmd in CONFIGS.items():
        for i in range(N):
            out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            data[name].append(parse(out.stdout + out.stderr))
            print(f"  {name}: run {i + 1}/{N} done", flush=True)

    metrics = [("training_s", "training (s)"), ("single_us", "single img (us)"),
               ("batch_ms", "batch 10k (ms)"), ("acc_pct", "accuracy (%)")]
    print(f"\n=== MNIST, Python vs Python - {N} runs each - min / median / max ===\n")
    print(f"{'metric':16s}" + "".join(f"{n:>22s}" for n in CONFIGS))
    for key, label in metrics:
        row = f"{label:16s}"
        for name in CONFIGS:
            vals = [r[key] for r in data[name] if r[key] == r[key]]
            cell = (f"{min(vals):.2f}/{statistics.median(vals):.2f}/{max(vals):.2f}"
                    if vals else "n/a")
            row += f"{cell:>22s}"
        print(row)


if __name__ == "__main__":
    main()
