# cppt

[![CI](https://github.com/Ad0420/CPP-Pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/Ad0420/CPP-Pytorch/actions/workflows/ci.yml)

**A from-scratch C++ tensor & autograd engine for Apple Silicon** — tensors, reverse-mode
autodiff, and hand-vectorized CPU kernels, built from the ground up with no Python in the
engine. On small-op CPU workloads it **beats PyTorch** by up to 2×, and on an MNIST classifier
it matches or beats it at the same accuracy.

~3,000 lines of C++20 · 90 tests passing · CPU (ARM NEON + Apple Accelerate)

---

## Highlights

- **Tensors** with zero-copy views, broadcasting, and strides (like PyTorch's `TensorImpl`).
- **Compile-time static dispatch** — the op layer resolves dtype/device at compile time; no
  per-op dynamic dispatcher.
- **Vectorized kernels** — ARM **NEON** SIMD for elementwise/reductions, Apple **Accelerate**
  (BLAS) for matmul, plus a fused `linear` (matmul + bias in one BLAS call).
- **Reverse-mode autograd** — it trains real models.
- **A real application** — an MNIST digit classifier at **97.6%** test accuracy.
- **Fast** — beats PyTorch on small ops and on the full MNIST task (numbers below).

## Benchmarks (M1 Pro, fp32, median of 10 runs)

### MNIST — a 784→128→10 MLP, cppt vs PyTorch (both from Python)
Same model, hyperparameters, data, and accuracy. To keep it apples-to-apples, **both run from
Python** (cppt through its pybind binding, `examples/mnist_cppt.py`) so they pay the same
language-boundary cost. cppt is single-threaded, so PyTorch is shown pinned to **1 thread** (the
fair comparison) and at its **out-of-the-box** thread count.

| Metric | cppt | PyTorch (1 thread) | PyTorch (out-of-the-box) |
|---|---|---|---|
| Training (15 epochs) | **3.1 s** | 3.2 s | 5.5 s |
| Inference, single image | 14.5 µs | 14.9 µs | 14.7 µs |
| Inference, 10k batch | **2.1 ms** | 3.6 ms | 3.2 ms |
| Test accuracy | 97.58% | 97.66% | 97.66% |

- **Batch inference: ~35–40% faster** (2.1 ms vs 3.2–3.6 ms) 
- **Out-of-the-box training: ~45% faster** (3.1 s vs 5.5 s) — PyTorch's default threading is counter-productive at this batch size.
- **Single-thread training and single-image inference: on par** with PyTorch (within a few percent).
- **Matching accuracy** (97.58% vs 97.66%).

Run **natively** (no Python at all, `./build/examples/mnist`), cppt is faster still — ~2.8 s training
and ~12.7 µs single-image — since it skips the Python boundary entirely.
Reproduce: `python scripts/mnist_compare.py`.

### Small ops, vs `torch.eager` (both called from Python)
Numerically **identical** to PyTorch (exact parity, 0 error), and faster where per-op overhead dominates:

| Op (small tensors) | cppt vs torch-eager |
|---|---|
| add / mul / relu | 1.1–1.3× faster |
| sum | 1.4–2× faster |
| matmul | 1.1–1.7× faster |

At large tensor sizes the work becomes compute-bound and the two converge.

### Where cppt wins, and how
- **Tiny operations (add, multiply, sum…) — 1.1–2× faster.** cppt picks which kernel to run *at compile time* and reuses memory buffers, so each small op skips the per-call bookkeeping (dynamic dispatch, a fresh allocation) a general framework pays on every call.
- **Batch inference — ~35–40% faster.** A fused `linear` layer (matrix-multiply + bias in one BLAS call) plus minimal per-op overhead make the forward pass almost pure math.
- **Out-of-the-box training — ~45% faster.** cppt is single-threaded, which avoids the thread-coordination cost that slows PyTorch down at this batch size (its own single-thread mode is faster).
- **On par where it's a fair fight.** Single-thread training and single-image inference match PyTorch, at identical accuracy — a from-scratch engine holding even with a mature framework.

cppt does **not** win large multi-threaded workloads or breadth — it's fp32/CPU-only with ~15 ops (see [Scope & limitations](#scope--limitations)).

## How it works

Layered, like a miniature PyTorch:

```
core/      Tensor, Storage, strided views, broadcasting, TensorIterator, a caching allocator
dispatch/  compile-time static op dispatch (add, mul, relu, sum, matmul, softmax, linear, ...)
backend/   NEON CPU kernels + Apple Accelerate GEMM
autograd/  reverse-mode engine + per-op backward nodes
```

The performance came from **measuring, not guessing** — a benchmark harness times every op
against PyTorch. The key wins:

- cut per-op overhead ~6× (a caching allocator, a fast path in `TensorIterator`, and an inline
  small-vector for shapes/strides);
- a fused `linear` (matmul + bias in one `cblas_sgemm` call via the beta trick);
- a transposed-GEMM backward that passes transpose flags to BLAS instead of copying `Wᵀ`/`xᵀ`.

## Build & run

Requires macOS on Apple Silicon, a C++20 compiler (Apple Clang 15+), CMake ≥ 3.30, and
GoogleTest (`brew install googletest`).

```bash
cmake -B build
cmake --build build
ctest --test-dir build/tests     # 90 tests
./build/examples/mnist           # train the digit classifier (downloads MNIST on first run)
./build/examples/mlp_train       # a minimal autograd training demo
```

The PyTorch reference and the op-level benchmark harness live under `examples/` and `scripts/`
(Python + PyTorch).

## Use it from Python

An optional pybind11 binding exposes tensors, ops, **and autograd**, so you can train models on
cppt from Python — while every op, the backward pass, and the optimizer run in C++:

```bash
cmake -B build -DCPPT_BUILD_PYTHON=ON && cmake --build build
PYTHONPATH=build/python python examples/mnist_cppt.py   # trains MNIST to ~97.6% on the cppt engine
```

```python
import cppt
W = cppt.from_numpy(weights).requires_grad_(True)
loss = cppt.cross_entropy(cppt.linear(x, W, b), y)
cppt.backward(loss)
with cppt.no_grad():
    cppt.add_scaled_(W, W.grad(), -lr)   # SGD step
```

## Scope & limitations

This is a focused engine, not a PyTorch replacement — and that's deliberate. It is **fp32 and
CPU only**, with a small op set (~15 ops; no conv, attention, normalization, or the long tail),
and single-threaded. Its measured wins are in the **small-op / low-latency** regime and on the
MLP above; for large multi-threaded training or the broader ML ecosystem, use PyTorch.

## License

[MIT](LICENSE) © Advik Unni
