# Inference design: from logits to goodput

**Status:** proposed contracts. No GPU execution path is implemented in this design release.

![Runtime blueprint](../assets/system-blueprint.svg)

## 1. Reference model and execution contract

Begin with a decoder-only causal model: embeddings, pre-norm residual blocks, RMSNorm, RoPE, grouped-query attention (GQA), SwiGLU MLP, final norm and language-model head. Use explicit tensor shapes and mask semantics; separate training (full sequence) from inference (prefill and incremental decode). Select one compatible licensed checkpoint only after the tiny model passes reference tests. PyTorch provides tensor/autograd primitives; do not reimplement cuBLAS or distributed collectives.

Contract: inputs are token IDs, sequence lengths, absolute positions, cache handles and per-request sampling config. Outputs are logits and a new committed cache length, or a typed failure. No forward may expose partially initialized KV rows. Use FP32 accumulation where appropriate. Define dtype/shape-specific tolerances before optimizing; greedy parity only when logits are sufficiently separated (tie handling specified), not a bitwise equality claim for all mixed-precision hardware.

Tests: causal masking, position offsets, grouped-head mapping, padded/unpadded equivalence, incremental/full-context logits, chunked/full prefill parity, finite gradients, numerical extremes, determinism within supported constraints, checkpoint roundtrip and incompatible weights/config rejection. Compare to a simple PyTorch implementation and a matching trusted model implementation with identical weights.

## 2. Iteration scheduler

Request states (proposed): QUEUED → PREFILL → DECODE → FINISHED, with explicit CANCELLED/FAILED exits. Each request has an opaque ID, immutable input, maximum generated tokens, cache length, deadline and isolated RNG state. Streaming delivery is associated with the request and monotonic output index.

Start with a static batch implementation that is tuned fairly. Then build an iteration-level scheduler. Admission is bounded by available cache blocks, context limit, maximum active sequences and per-tick token budget. Prioritize decode within a budget; allocate bounded prefill chunks using age/deadline-aware fairness to avoid starvation. Define explicit overflow rejection or bounded queuing. Never hide queue time from the client latency measurement.

```text
repeat while work exists:
    drain completion/cancellation notifications
    reclaim pages only after last GPU consumer completes
    select decode work within token and KV budgets
    allocate bounded prefill chunks from eligible queued requests
    reserve pages and construct validated batch metadata
    submit batch to device; wait on completion event
    publish committed outputs and advance per-request state
    finish EOS/length-limited requests; account for failures
```

The precise scheduler is a design choice to be verified with a deterministic simulator before GPU integration. Under OOM or device failure, fail affected requests explicitly and invalidate partial allocations; do not retry indefinitely. Preemption by recomputation or CPU spill is optional after capacity is measured; neither is part of the initial gate.

![Scheduling timeline](../assets/scheduling-timeline.svg)

## 3. KV page allocator

Allocate fixed-size logical blocks, initially test 16 and 32 tokens/block (choose by measured workload). Maintain per-request block tables mapping logical block indexes to physical block IDs. Within a block, offset = position mod block size. Track valid token count, ownership/generation and live GPU consumers; do not recycle before completion. Layout and alignment depend on kernel/head shape; specify strides explicitly instead of assuming a single vendor layout.

![Cache mapping](../assets/kv-memory.svg)

Required invariants:

- Each logical token resolves to exactly one valid physical location within its owning request; no read beyond committed length.
- Allocated + free + pending-free pages equals total page pool capacity; physical IDs are unique unless deliberate read-only sharing is enabled.
- A failed reservation rolls back all changes. Cancellation, errors and EOS reclaim every page eventually; double-free/stale handle are rejected.
- Reused pages cannot expose old request data; validate ownership/length and clear where required by the isolation threat model.
- Allocate within a hard memory budget with explicit workspace and allocator reserve; instrument peak allocated/reserved bytes.
- Optional prefix reuse only for exact matching model/tokenizer/adapter/dtype/cache layout/token IDs/position metadata and permitted isolation domain. Immutable shared pages are reference-counted; write uses copy-on-write. Do not enable cross-tenant prefix sharing by default.

Ideal KV bytes for standard dense/GQA = 2 × L × Hkv × D × T × b; block-rounded estimate = replace T with ceil(T/B) × B. This excludes weights, intermediate buffers, framework overhead and page tables. MLA, quantized caches and sliding-window/hybrid architectures require different models.

## 4. GPU execution and kernel work

Profile eager and PyTorch SDPA first (warm/cold separate). Use CUDA events or synchronized wall-clock for device measurements; Nsight Systems/Compute or torch.profiler for launch gaps, memory transfers, achieved bandwidth and occupancy. Roofline intuition: achievable performance is bounded by peak FLOPs and bandwidth × arithmetic intensity; distinguish measured utilization from theoretical ceilings. Prefill is often compute-heavy, decode often memory-heavy, but profile each shape rather than assert universally.

Initial operator: fused residual + RMSNorm (or another measured hot operator). Use a reference decomposition and best supported library/compiled path. Handle irregular widths, noncontiguous inputs by explicit support or fallback, zero/large values, BF16/FP16/FP32, FP32 reductions, masks and tail blocks. Test numerical parity on seeded randomized inputs and model-level outputs. Time compilation separately; sweep representative batch and hidden dimensions, report median and tail, bytes moved and full-model impact. If no measurable end-to-end benefit, publish that limitation. A tutorial kernel copied unchanged is not an original performance contribution.

Paged attention starts with gather/reference semantics, then an actual page-aware backend only after differential tests. Never claim FlashAttention, quantization, CUDA graph capture or speculative decoding unless executed and validated. Quantization is an optional later ablation (e.g. weight-only INT8 vs baseline), reporting calibration, model quality, memory and latency; do not conflate bit width with real savings. For speculative decoding, validate acceptance/rejection sampling semantics and equal distribution (where promised), not merely accepted token counts.

## 5. Operational and adversarial tests

| Scenario | Acceptance requirement |
| --- | --- |
| Mixed prompt lengths and arrivals | Correct tokens, bounded queue, no starvation under stated policy |
| Cancellation during GPU work | No stale stream event or unsafe page reuse |
| Page exhaustion | Explicit backpressure/rejection, no allocator corruption |
| Long history and block boundary | Reference-logit parity and valid position masks |
| Concurrent independent requests | No RNG or KV cross-contamination |
| Kernel compilation/unsupported shape | Clear fallback or typed failure; never silent incorrect output |
| GPU OOM / process failure | Account for failed work and release resources on teardown |
| Overload | Report rejected and timed-out requests, include them in SLO denominator |

## 6. Scope

A minimal single-device model/runtime is the first research artifact. Tensor/pipeline parallelism, multi-node scheduling, prefill/decode disaggregation, expert parallelism and custom compiler stacks are not mandatory. Study them after actual memory/communication profiles justify extending the boundary. [Experiment protocol](experiments.md) defines comparisons.
