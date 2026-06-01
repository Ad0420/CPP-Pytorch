<!-- One task = one PR. Keep it focused. -->

## Summary
<!-- What does this change do and why? -->

## Subsystem / agent
<!-- e.g. Tensor Core, Referee, Dispatch & Ops, CPU Kernels, Autograd, Metal -->

## Correctness — parity gate (required)
- [ ] Numerical parity vs PyTorch verified by the Referee harness
- Tolerance / result: <!-- e.g. fp32 rtol 1e-5, PASS -->

## Performance (required for perf/bench PRs)
- Workload + sizes: <!-- e.g. add() on 64-elem fp32 tensors, batch 1 -->
- Baseline named: <!-- torch eager / torch.compile / torch mps -->
- Result: <!-- e.g. cppt 38 ns/op vs torch-eager 410 ns/op (10.8x) -->

## Interface contract
- [ ] This PR does **not** modify any frozen header in `include/cppt/`
- [ ] OR: it does, and the orchestrator approved the contract change (explain below)

## Tests
- [ ] Unit tests added/updated (GoogleTest)
- [ ] (autograd) finite-difference gradient checks pass

## Checklist
- [ ] Conventional Commit messages
- [ ] No build artifacts committed (covered by `.gitignore`)
- [ ] Branch is short-lived and scoped to one task
