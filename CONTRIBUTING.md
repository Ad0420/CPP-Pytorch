# Contributing to CPP-Pytorch

CPP-Pytorch is a fast, Python-free C++ tensor and autograd library for Apple Silicon.
Contributions are welcome — this guide covers how to build the project and the
conventions we follow.

## Getting set up

Requirements:

- macOS on Apple Silicon (arm64)
- A C++20 compiler (Apple Clang 15+)
- CMake 3.30+
- GoogleTest (`brew install googletest`)

Build and run the tests:

```bash
cmake -B build
cmake --build build
ctest --test-dir build
```

## Workflow

`main` is always kept building and releasable, so changes land through a branch and a
pull request rather than direct commits to `main`.

1. Branch off the latest `main`.
2. Make your change in small, focused commits.
3. Open a pull request and fill in the template.
4. Once it's reviewed and checks pass, it's squash-merged into `main`.

### Branch names

`<type>/<short-description>`, where type is one of `feat`, `fix`, `perf`, `refactor`,
`test`, `docs`, `build`, or `chore` — for example `feat/strided-views`,
`perf/neon-elementwise`, or `fix/broadcast-shape`.

### Commit messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): short summary`, written in the imperative mood.

Suggested scopes: `core`, `tensor`, `dispatch`, `ops`, `autograd`, `kernels`, `metal`,
`bench`, `build`.

```
feat(tensor): add strided views and stride-0 broadcasting
perf(kernels): vectorize elementwise add with NEON
fix(dispatch): take the fp32 fast path for contiguous inputs
```

Keep commits small and atomic — one logical change each. Use the body to explain *why*
when it isn't obvious from the diff.

## What we look for

- **Correctness.** New ops should match PyTorch within tolerance. Add tests; the
  numerical parity tests must pass.
- **Performance.** This is a performance-focused library. For performance changes,
  include before/after benchmark numbers and name the baseline you compared against.
- **Tests.** Cover new functionality with GoogleTest. Differentiable ops should include
  gradient checks.

## Public API

The headers under `include/cppt/` are the library's public API. If a change needs to
modify them, open an issue to discuss first, since they affect everything downstream.

## For maintainers

Recommended `main` branch protection before a public release:

- Require a pull request; no direct pushes to `main`.
- Require build and test status checks once CI is in place.
- Require linear history (squash-merge).

---

Tip: to work on more than one thing at a time without switching branches in a single
directory, check a branch out into its own folder with
`git worktree add ../cppt-<name> -b <branch>`.
