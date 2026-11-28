# Experimental protocol and acceptance criteria

Status: **pre-registration draft**. The JSON files in [experiments](../experiments/) are proposed configurations, not run outputs. Fill unresolved hardware/model/SLO fields and freeze the completed protocol before measured trials. Version changes; never rewrite the baseline after observing the test set.

## E1 — SLO-constrained inference goodput

**Hypothesis:** iteration-level scheduling and paged KV allocation increase latency-qualified serving capacity by at least 30% versus a tuned static-batching baseline on the same device and model.

**Controls:** one exact model checkpoint, tokenizer, precision, backend (except the isolated operator under test), context limit, KV budget, decoding policy, workload seed, warm-up and measurement window. Test both the same fixed generated-token budget (synthetic) and natural EOS workloads (realistic); don't silently shorten completions. Use stable per-request RNG or greedy decoding for parity. No external API is involved.

### Workload grid

| Axis | Initial proposed settings (adjust to hardware in TF00, then freeze) |
| --- | --- |
| Input/output tokens | Short 128/64; mixed 128–1024/32–256; long 2048/128 (if feasible) |
| Arrival process | Open-loop Poisson and burst trace with fixed seeds; closed-loop concurrency separately labeled |
| Load | Pilot to find saturation; fixed ascending rates around capacity and identical rate grid for variants |
| Repetitions | At least 5 independent measured trials per core configuration; at least 1,000 offered requests per core configuration across trials if resource budget permits |
| Timing | Warm-up outside measured window; fixed arrival window followed by bounded drain; time all offered requests from scheduled arrival |
| Variants | Static tuned; continuous + contiguous KV; continuous + paged KV; optional kernel ablation |

Pre-register TTFT and TPOT thresholds from a separate calibration workload and intended use case, not from the final benchmark. A request is SLO-qualified only if successfully completed, TTFT and TPOT satisfy their thresholds (single-token TPOT is explicitly not applicable), and any configured end-to-end deadline is met. Errors, timeouts, cancellations initiated by the system, queue overflow and rejected requests fail qualification. User-driven cancellations are separately reported with a frozen denominator policy. Do not exclude overload failures or compute percentiles only for the convenient subset without reporting counts.

Define per-trial goodput = number of SLO-qualified requests from the measured offered set divided by elapsed measured wall seconds including bounded drain. Report offered rate, achieved completion rate and qualified/total offered fraction. Capacity score = highest measured mean goodput among rates meeting at least 95% qualification in every repeat (report full curve; do not extrapolate). If no rate qualifies or the baseline score is zero, report target comparison undefined. Relative gain = (candidate capacity score / baseline capacity score − 1) × 100%. Pilot tuning is separated from final results. Report variability and bootstrap uncertainty; claim target only with repeatable evidence and explicitly state whether uncertainty supports it.

Latency definitions:
- TTFT: first output token receipt minus scheduled arrival time (includes queueing).
- TPOT: (last token time − first token time)/(output token count − 1) for outputs longer than one token.
- ITL: distribution of successive token arrival gaps; E2E: final completion minus arrival.
- Report p50/p95/p99, tokens/s, request goodput, offered/completed/qualified/failed counts, peak allocated and reserved VRAM, cache occupancy/waste, queue depth and starvation.

Use the [vLLM benchmark](https://github.com/vllm-project/vllm-bench) conventions as a reference but disclose differences in denominator or SLO calculation. A secondary vLLM/SGLang comparison may be added on the same hardware where supported, with matched configurations and no implication that a prototype is a production replacement.

## E2 — post-training quality

**Hypothesis:** GRPO improves held-out pass@1 by at least +5 percentage points over continued SFT from the same SFT checkpoint. See [post-training.md](post-training.md) for loss semantics. Pre-register exact data IDs, train/dev/test fingerprints, grading rules, starting model digest, budget, group size, truncation, objective variant, training/evaluation seeds and decoding. Primary resource matching includes generation and optimization accelerator time; also publish tokens and wall time. Use identical test prompts for each arm. Report exact-match rates and absolute difference (100 × (p_RL − p_SFT) pp). Report paired bootstrap intervals at item level and independent training-seed variance, not an inflated sample size from repeated completions of the same prompt. Test set never enters model selection. If underpowered or single-seed, mark exploratory. A reward curve is not the primary endpoint.

## E3 — allocator and memory

Track live tokens, block occupancy, pending frees, peak actual allocated/reserved bytes and memory budget. Property-test alloc/free/cancel/rollback over random traces, validate page accounting and compare page-addressed outputs with contiguous reference. Use a long-churn workload and report peak, waste and throughput; no percentage claimed in advance. Measure optional sharing separately and test isolation.

## E4 — kernel and precision

Profile eager and supported optimized backend; select one hot operator such as residual + RMSNorm. Freeze dtype, tolerances and shape grid (include non-power-of-two widths, small and large batches). Verify outputs against reference including extremes before timing; use GPU events/synchronization, warm-up, multiple repeats, distinguish compile overhead, report bytes/launches and whole-model latency. For quantized experiments report accuracy or perplexity and numerical changes. Do not imply kernel-only speedup is end-to-end speedup.

## E5 — distributed scaling (conditional)

Two-rank CPU tests establish semantics only. Use real supported GPUs and documented topology for performance. Compare DDP and FSDP2 with same effective global batch, training recipe, model and precision. Record per-rank memory, collective time, training tokens/sec, checkpoint size/time and restart correctness. Measure strong-scaling efficiency only where a comparable one-GPU run fits. If hardware is unavailable mark BLOCKED-HARDWARE; do not fabricate multi-GPU results.

## Result artifact contract

Publish source SHA, clean/dirty flag, config digest, hardware/driver/runtime, model and data licenses/digests, exact commands, seeds, workload and timing protocol, sample counts, raw per-request or per-example results, errors, resource measurements, aggregate estimates/uncertainty, deviations, limitations and reviewer verdict. Store raw results separately from charts and link the immutable revision. Use sanitized synthetic data and no host identifiers or secrets.
