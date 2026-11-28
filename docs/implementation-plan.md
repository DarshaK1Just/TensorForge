# Implementation sequence and gates

The design baseline precedes implementation. Build one coherent vertical slice before increasing model size or introducing distributed dependencies. `STATUS.md` is authoritative for actual progress; this plan defines intended evidence.

| Phase | Work | Exit gate |
| --- | --- | --- |
| TF00 | Run preflight; inspect CPU/RAM/VRAM/driver, supported Torch/CUDA/Triton, disk and licenses; freeze config and test plan | Hardware-specific feasible recipe, dependency lock, no unapproved spend, baseline protocol reviewed |
| TF01 | Implement typed decoder, causal math, small deterministic training loop and checkpoints | Logit/gradient oracle, mask and GQA tests, tiny overfit, interrupted/resumed trajectory, explicit numerical tolerance |
| TF02 | Implement static serving baseline, deterministic scheduler simulator, iteration batching and request lifecycle | Identical seeded or greedy outputs where applicable, bounded queues, fairness, cancellation and workload trace tests |
| TF03 | Implement KV page pool, block table, actual page-aware execution path and streaming | Property tests, page-boundary oracle, randomized churn, OOM/backpressure and no stale memory reads |
| TF04 | Profile on compatible GPU; implement selected fused operator and optional precision ablation | Real GPU numerical parity, synchronized operator microbenchmark and end-to-end matched E1/E3/E4 measurements |
| TF05 | Select licensed pretrained model, pin data splits, SFT/LoRA and checkpoint exporter | Correct masking, adapter and merge checks, reproducible baseline with frozen held-out test set |
| TF06 | Implement/cross-check GRPO objective, grouped rollouts, deterministic verifiers, policy versioning | Gradient/loss tests, zero-variance and malformed-output cases, matched E2 quality study; negative outcome documented |
| TF07 | Real multi-GPU DDP/FSDP2 and measured communication/checkpointing if hardware approved | Actual rank tests, loss/optimizer equivalence within tolerance, teardown/restart, E5 scaling. Otherwise BLOCKED-HARDWARE; no distributed claim |
| TF08 | Release reproducible model/runtime experiments and independent audit | Exact revision, clean setup, commands, raw evidence, failure analysis, model/data/code licensing and publication review |

## Resource gates

- CPU-only: TF00, tiny TF01, deterministic simulator, allocator and reference math; no claims of GPU throughput.
- Compatible single GPU: inspect available VRAM and actual measured peak allocations before selecting model/context/batch. Begin with a small model, not a 7B+ model by default. BF16 requires device support; fallback to a compatible dtype deliberately. Account for optimizer, activations, weights, reference policy and rollouts, not just model size.
- Multiple compatible GPUs: only with actual device access and user approval of any expense. CPU rank tests or fake-device dry runs do not prove multi-GPU performance. Do not block the single-device research release on unavailable hardware; label the distributed extension accurately.
- Training and serving experiments should run sequentially by default on a shared workstation. Coordinate with any other local development processes to prevent GPU contention and invalid measurements. No system-level driver installation or cloud purchases without explicit approval.

## Proposed implementation boundaries (not created yet)

```text
src/tensorforge/
  model/             decoder, tokenizer adapter, reference attention
  runtime/           requests, static baseline, scheduler, streaming
  memory/            block pool, page tables, ownership
  kernels/           reference ops, selected Triton implementation
  training/          SFT, LoRA, rollout, GRPO, checkpoint
  evaluation/        dataset manifests, deterministic verifiers, scoring
  distributed/       DDP/FSDP2 recipes and checkpoint adapters
benchmarks/          load driver, allocator churn, kernel and quality experiments
configs/             pinned model, workload and training recipes
reports/             SHA-bound measured evidence
```

## Quality gate and reviewer protocol

Use one implementation writer. Independent reviewer receives the exact tested commit, commands, expected invariants and observed results in an isolated checkout. Reproduce failures before fixes; use independent numerical/adversarial probes. Reject stale review evidence. For each failure: root cause, failing regression, scoped fix, full affected suite, new review. No weakening tolerance or dropping failed trials to achieve a pass. Limit repeated attempts and stop on a genuine blocker. Define `PASS`, `FAIL`, `BLOCKED-HARDWARE`, `BLOCKED-PERMISSION` with evidence; milestone PASS is not production certification.

## First concrete assignment

Read `AGENTS.md`, `STATUS.md`, the research and experiment docs. Run hardware preflight and its tests. Verify local Git branch and inspect available tooling. Prepare TF00 lock/environment plan and model scope without large downloads. Identify one compatible dependency set from current official docs. Submit a testable TF01 implementation plan and resource budget. After approved setup, implement TF01 with TDD; keep later phases gated. No unrelated projects or credentials.
