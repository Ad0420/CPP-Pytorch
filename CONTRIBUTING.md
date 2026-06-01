# Contributing to CPP-Pytorch

A fast, Python-free C++ ML library for Apple Silicon. This document defines our git
workflow. It is written for both human contributors and the AI subagents building the
project, so the history stays clean enough for an open-source release.

---

## 1. Golden rules

1. **`main` is always green and releasable.** No direct commits to `main` — ever
   (after the initial scaffold). All changes land via Pull Request.
2. **One task = one short-lived branch = one PR.** Keep branches small and focused;
   merge them back quickly to avoid drift.
3. **Never edit a frozen interface header without orchestrator approval.** The public
   headers in `include/cppt/` are the shared contract. Changing one breaks other agents.
   Open an issue / request to the orchestrator instead.
4. **No speed claim without a Referee benchmark; no merge without passing parity.**

---

## 2. Parallel work uses git worktrees — not just branches

Multiple agents cannot share one working directory on separate branches: git has **one
HEAD per working directory**. Switching a branch in a shared directory switches it for
everyone in that directory. To work in parallel, each agent gets its **own worktree**
(its own directory) on its **own branch**:

```bash
# from the main repo directory:
git worktree add ../cppt-tensor   feat/tensor-core
git worktree add ../cppt-bench    feat/benchmark-harness
git worktree add ../cppt-dispatch feat/dispatch-ops
# ...one per active agent. Each is a real working dir on its own branch.

git worktree list           # see all worktrees
git worktree remove ../cppt-tensor   # clean up when the branch is merged
```

Each agent works only inside its own worktree directory. They all share the same `.git`
history, so branches and commits are visible across worktrees, but their working files
are isolated. This is the only safe way to run agents concurrently.

---

## 3. Branch naming

`<type>/<short-kebab-scope>` — types match our commit types:

| Branch | For |
|---|---|
| `feat/tensor-core` | Tensor Core agent |
| `feat/benchmark-harness` | Referee agent |
| `feat/dispatch-ops` | Dispatch & Ops agent |
| `perf/neon-kernels` | CPU Kernels agent |
| `feat/autograd` | Autograd agent |
| `feat/metal-backend` | Metal agent |
| `fix/...`, `docs/...`, `test/...`, `chore/...` | smaller changes |

---

## 4. Commit messages — Conventional Commits

Format: `type(scope): summary in the imperative, lower-case, no trailing period`

**Types:** `feat`, `fix`, `perf`, `refactor`, `test`, `bench`, `docs`, `build`, `chore`.
**Scopes (suggested):** `tensor`, `dispatch`, `ops`, `autograd`, `kernels`, `metal`,
`bench`, `build`, `core`.

Examples:
```
feat(tensor): add strided view and broadcasting via stride-0
perf(kernels): vectorize elementwise add with NEON intrinsics
bench(harness): add parity gate and torch-eager head-to-head timing
fix(dispatch): resolve fp32 fast path without dynamic key lookup
```

Guidelines:
- Small, atomic commits. One logical change each. Don't mix refactor + feature.
- Body (optional) explains **why**, not what — the diff shows what.
- For perf commits, put the Referee number in the body
  (e.g. `cppt 38ns/op vs torch-eager 410ns/op, parity PASS`).

Every commit by an AI agent ends with the co-author trailer:
```
Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
```

---

## 5. Pull Request process

1. Push your branch and open a PR into `main`. Fill in the PR template.
2. The PR must state: **parity result** (PASS + tolerance) and, for perf work, the
   **Referee benchmark** vs PyTorch with the baseline named (eager vs compiled).
3. If the PR touches anything in `include/cppt/` (a frozen interface), it requires
   explicit orchestrator approval and a note explaining the contract change.
4. Review by the orchestrator (integration/interface) and the Referee (parity/perf gate).
5. **Squash-merge** into `main` so history is one clean commit per feature. Delete the
   branch after merge. Remove its worktree.

---

## 6. main branch protection (configure on GitHub before going public)

- Require a PR before merging; no direct pushes to `main`.
- Require status checks (build + tests + parity) once CI exists.
- Require linear history (squash-merge).
- Optionally require a review approval.

---

## 7. Quick reference

```bash
# start a task in an isolated worktree
git worktree add ../cppt-<scope> feat/<scope>
cd ../cppt-<scope>

# work, commit small and often
git add -A
git commit -m "feat(<scope>): ..."

# publish and open a PR
git push -u origin feat/<scope>
gh pr create --base main --fill

# after merge
cd ../CPP-Pytorch
git worktree remove ../cppt-<scope>
git branch -d feat/<scope>
```
