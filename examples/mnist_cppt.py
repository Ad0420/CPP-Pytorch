#!/usr/bin/env python3
"""Train the MNIST MLP from Python on the cppt engine via the pybind binding.

Same model as examples/mnist.cpp (784->128->10), but driven from Python. Only the
glue (data batching, the training loop) runs in Python; every tensor op, the
autograd backward pass, and the optimizer update run in C++/cppt. Build the binding
first, then run from the repo root:

  cmake -B build -DCPPT_BUILD_PYTHON=ON && cmake --build build
  PYTHONPATH=build/python python examples/mnist_cppt.py
"""
import struct
import time

import numpy as np

import cppt


def load_images(path):
    with open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        a = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
    return a.astype(np.float32) / 255.0


def load_labels(path):
    with open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        a = np.frombuffer(f.read(), dtype=np.uint8)
    return a.astype(np.int64)


def he_uniform(fan_in, fan_out, rng):
    limit = np.sqrt(6.0 / fan_in)
    return rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)


def main():
    Xtr = load_images("data/train-images-idx3-ubyte")
    ytr = load_labels("data/train-labels-idx1-ubyte")
    Xte = load_images("data/t10k-images-idx3-ubyte")
    yte = load_labels("data/t10k-labels-idx1-ubyte")
    print(f"train: {Xtr.shape[0]} images   test: {Xte.shape[0]} images   "
          f"(engine: cppt via pybind)\n")

    rng = np.random.default_rng(42)
    W1 = cppt.from_numpy(he_uniform(784, 128, rng)).requires_grad_(True)
    b1 = cppt.zeros([128]).requires_grad_(True)
    W2 = cppt.from_numpy(he_uniform(128, 10, rng)).requires_grad_(True)
    b2 = cppt.zeros([10]).requires_grad_(True)
    params = [W1, b1, W2, b2]

    def logits(x):
        h = cppt.relu(cppt.linear(x, W1, b1))
        return cppt.linear(h, W2, b2)

    Xte_t = cppt.from_numpy(Xte)
    N, B, epochs, lr = Xtr.shape[0], 100, 15, 0.1

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(N)
        for s in range(0, N - B + 1, B):
            idx = perm[s:s + B]
            xb = cppt.from_numpy(Xtr[idx])
            yb = cppt.from_numpy(ytr[idx])
            for p in params:
                p.zero_grad()
            loss = cppt.cross_entropy(logits(xb), yb)
            cppt.backward(loss)
            with cppt.no_grad():
                for p in params:
                    cppt.add_scaled_(p, p.grad(), -lr)   # p -= lr * grad
        with cppt.no_grad():
            pred = logits(Xte_t).numpy().argmax(1)
        print(f"epoch {ep:2d}   test_acc {(pred == yte).mean() * 100.0:.2f}%")

    train_s = time.perf_counter() - t0

    # Inference timing, matching examples/mnist_torch.py for a like-for-like compare.
    with cppt.no_grad():
        for _ in range(50):                       # warm up
            logits(cppt.from_numpy(Xte[0:1]))
        lat = []
        for k in range(2000):
            i = k % Xte.shape[0]
            x1 = cppt.from_numpy(Xte[i:i + 1])    # convert outside the timed region
            t = time.perf_counter_ns()
            logits(x1)
            lat.append((time.perf_counter_ns() - t) / 1000.0)
        lat.sort()
        med_us = lat[len(lat) // 2]
        b0 = time.perf_counter()
        logits(Xte_t)
        batch_ms = (time.perf_counter() - b0) * 1000.0

    print("\n=== Speed (cppt via Python) ===")
    print(f"  training:                          {train_s:7.2f} s total  "
          f"({train_s / epochs:.3f} s/epoch)")
    print(f"  inference, single image (batch=1): {med_us:7.2f} us/image (median)")
    print(f"  inference, full test set (10k):    {batch_ms:7.1f} ms       "
          f"({Xte.shape[0] * 1000.0 / batch_ms:.0f} images/s)\n")


if __name__ == "__main__":
    main()
