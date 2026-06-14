#!/usr/bin/env python3
"""PyTorch reference for the cppt MNIST classifier — same model, data, and
hyperparameters — so the two can be timed head to head. Run it from the worktree
root (it reads the same data/ IDX files):  python examples/mnist_torch.py
"""
import argparse
import statistics
import struct
import time

import numpy as np
import torch
import torch.nn as nn


def load_images(path):
    with open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        a = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
    return torch.from_numpy(a.astype(np.float32) / 255.0)


def load_labels(path):
    with open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        a = np.frombuffer(f.read(), dtype=np.uint8)
    return torch.from_numpy(a.astype(np.int64))


def main(num_threads=None):
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    Xtr = load_images("data/train-images-idx3-ubyte")
    ytr = load_labels("data/train-labels-idx1-ubyte")
    Xte = load_images("data/t10k-images-idx3-ubyte")
    yte = load_labels("data/t10k-labels-idx1-ubyte")
    print(f"train: {Xtr.shape[0]} images   test: {Xte.shape[0]} images   "
          f"(torch {torch.__version__}, threads={torch.get_num_threads()})\n")

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()
    N, B, epochs = Xtr.shape[0], 100, 15

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        for s in range(0, N - B + 1, B):
            idx = perm[s:s + B]
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item() * 100.0
        print(f"epoch {ep:2d}   test_acc {acc:.2f}%")
    train_s = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        for _ in range(50):                       # warm up
            model(Xte[0:1])
        lat = []
        for k in range(2000):
            i = k % Xte.shape[0]
            x = Xte[i:i + 1]
            t = time.perf_counter_ns()
            model(x)
            lat.append((time.perf_counter_ns() - t) / 1000.0)
        lat.sort()
        med_us = lat[len(lat) // 2]
        b0 = time.perf_counter()
        model(Xte)
        batch_ms = (time.perf_counter() - b0) * 1000.0

    print("\n=== Speed (PyTorch eager) ===")
    print(f"  training:                          {train_s:7.2f} s total  "
          f"({train_s / epochs:.3f} s/epoch)")
    print(f"  inference, single image (batch=1): {med_us:7.2f} us/image (median)")
    print(f"  inference, full test set (10k):    {batch_ms:7.1f} ms       "
          f"({Xte.shape[0] * 1000.0 / batch_ms:.0f} images/s)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PyTorch MNIST reference for the cppt benchmark")
    ap.add_argument("--threads", type=int, default=None,
                    help="pin torch to N intra-op threads (default: torch's own choice)")
    main(num_threads=ap.parse_args().threads)
