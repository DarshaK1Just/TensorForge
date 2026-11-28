# Training design: verifiable improvements, not reward curves alone

**Status:** research plan; no training run or quality improvement is claimed.

![Post-training loop](../assets/post-training.svg)

## 1. Two model tracks

- Tiny reference decoder (initial target roughly 10–50M parameters, reduce on CPU if needed): exercise tokenizer, forward/backward, overfit, loss parity, reproducible data ordering, optimizer and checkpoint behavior. It is a correctness oracle, not a competitive reasoning model.
- Small pretrained checkpoint (candidate 0.5B–1.5B, subject to measured VRAM, compatible architecture, model card and license): evaluate actual SFT and RL with verifiable rewards. Pin model, tokenizer, chat template and revision/digest. Select one before tuning; do not move to a larger model to hide an unsuccessful experiment.

Use PyTorch for autograd and optimizers. For LoRA, understand and test the update W + (alpha/r) B A, base-weight freezing, adapter-only trainable parameter counts, merge parity and checkpoint export. A framework implementation can be a reference; explicitly label what TensorForge owns.

## 2. Data and SFT

Use a licensed small math/code-reasoning dataset or independently generated arithmetic/programmatic reasoning problems with deterministic answer checks. Record source, generation seed, license, normalized IDs and fingerprints. Deduplicate near-identical examples across train/dev/test; group by template/problem family to reduce leakage. Freeze an unseen test set (initial target at least 500 items, 1,000 if feasible) before policy tuning; use development data for design. Avoid running arbitrary generated code on the host; executable code verifiers need an isolated, resource-bounded sandbox with no secrets/network. Start with arithmetic verifier to reduce safety complexity.

SFT predicts completion tokens under causal masking; prompt/padding positions do not contribute to the completion objective. Verify label shifts, EOS boundaries, packing masks, gradient accumulation normalization and mixed-precision behavior. Report validation loss and task exact-match, not training loss alone. Save model/adapter, optimizer, scheduler, RNG (CPU/device), dataloader progress and recipe revision; atomic checkpoint publication with checksum and completed marker. A resumed run should match the reference within stated tolerance under the same environment, not necessarily across hardware.

## 3. GRPO-style objective

Start with a testable synchronous rollout loop. For each prompt x, sample G >= 2 completions from a frozen behavior policy version. Save tokens, masks, old log-probabilities, policy version, generation config and reward version. Deterministic reward verifies the final answer; separate formatting diagnostics from correctness. Treat malformed, timed-out and truncated completions explicitly.

For one chosen group-normalized variant:

```
A_i = (r_i - mean_group(r)) / (std_group(r) + epsilon)
rho_it = exp(log pi_theta(y_it | x,y_<t) - log pi_old(y_it | x,y_<t))
policy term = min(rho_it * A_i, clip(rho_it,1-eps,1+eps) * A_i)
loss = - masked_mean(policy term) + beta * masked_mean(KL estimator)
```

This is a proposed simplified clipped token-level objective, not a complete reproduction of every GRPO variant. Define the group standard deviation convention, epsilon, token-vs-sequence normalization, clipping, reference KL estimator, beta, truncation policy and optimizer in the pinned experiment. Use an explicit frozen reference policy when KL regularization is enabled. For a sampled token, a commonly used nonnegative estimator is exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1; check numerical stability and whether sampling assumptions hold. Zero-variance groups must have zero relative advantage (KL may still contribute). Use stable log ratios and masks; count all groups. Differential-test against a pinned TRL configuration with matching loss variant, including gradient checks on tiny tensors and an all-equal-reward case.

Keep rollout and optimizer policy identities consistent. Never treat stale-policy tokens as on-policy without a documented correction. Pause generation or refresh rollout weights at a synchronization boundary. The serving backend used to generate rollouts must match trainer logits/log-probability semantics within pre-registered tolerances. Start sequentially on one GPU; overlap rollouts and updates only when stale-policy behavior is understood and measured.

## 4. Primary quality experiment

- Starting point: one frozen SFT checkpoint, same model/tokenizer and dev/test split.
- Arms: (A) frozen starting SFT checkpoint, (B) continued SFT, (C) GRPO with verifiable rewards. Primary claim compares C vs B; A measures base lift. Additional objective/data ablations only after core experiment.
- Choose matched resource budget (e.g. accelerator-seconds plus logged training and rollout tokens); identical decoding, max tokens, verifier, dataset split. If using different supervision or data for SFT and RL, state it; do not claim pure algorithm causality unless controlled.
- Pre-register target +5 percentage points in held-out pass@1 exact-match, sample size, scoring, seeds and statistical method. Use paired evaluation per item and report confidence intervals plus variation across training seeds. Budget three independent training seeds if possible; single-seed runs are exploratory.
- Report reward mean, all-equal groups, truncation/invalid rates, length, KL, entropy, clipping fraction, grad norm, validation and held-out accuracy, wall time, peak memory, rollout/update tokens/sec. Inspect failure classes and reward hacking. Reward increase alone is not model-quality improvement.

No test-set-driven tuning, no best-seed cherry-picking, no pass@k compared with pass@1. Use fixed decoding for evaluation; report any uncontrollable nondeterminism. Keep model safety/behavior regressions separate from benchmark accuracy.

## 5. Distributed training (hardware-gated)

Prove single-device math first. Add PyTorch DDP as the replication baseline with identical effective global batch and correct loss scaling. CPU/Gloo two-rank tests can exercise collectives and synchronization, but are not GPU performance evidence. On approved compatible multi-GPU hardware, use FSDP2 `fully_shard` with explicit mesh/shard policy; verify parameter/state layout, all-gather before compute, reduce-scatter of gradients, mixed precision and distributed checkpoint compatibility. Test resumed optimizer trajectory, uneven batch handling, rank failure/timeout, and clean collective teardown. Report communication overlap, per-rank peak memory, training tokens/sec, speedup and efficiency = throughput(N)/(N × throughput(1)) for a comparable strong-scaling workload. If the single-device baseline cannot fit, use a separately identified capacity comparison instead of a scaling efficiency claim.

Tensor/pipeline parallelism or advanced async RL stacks are later research, not required to finish a correct single-GPU demonstrator. No rented GPU or paid API without approval.
