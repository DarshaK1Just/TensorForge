# Research-to-design map

**Snapshot: 28 November 2026.** Representative public role descriptions, papers and open-source engineering documentation. This is a design synthesis, not an exhaustive job-market survey, proprietary reverse engineering, or claim of affiliation. Links are upstream references; reported paper results describe their own experiments.

## Current industry direction

| Public evidence | Observation | Concrete TensorForge decision |
| --- | --- | --- |
| [OpenAI — Software Engineer, Model Runtime](https://openai.com/careers/software-engineer-model-runtime-san-francisco/) | Runtime engineers work across scheduling, KV memory, distributed execution and hardware performance. | Own scheduler/page allocator; measure prefill/decode separately, profile end-to-end. |
| [OpenAI — Research Engineer/Scientist, Post Training](https://openai.com/careers/research-engineerresearch-scientist-post-training-san-francisco/) | Research connects reward signals, evaluation, training and model behavior. | Implement a testable objective, frozen baseline, verifiers and held-out study. |
| [Anthropic — current research and engineering roles](https://www.anthropic.com/careers/jobs) | Open role families include inference performance, TPU performance, RL distributed systems and post-training evaluation. | Combine numerical correctness, measured memory/latency and controlled training; avoid simply integrating agent APIs. |
| [Google Research — Ragged Paged Attention (2026)](https://research.google/pubs/ragged-paged-attention-a-high-performance-and-flexible-llm-inference-kernel-for-tpu/) | Irregular token lengths and cache traffic require hardware-aware attention implementations. | Separate page metadata from model layers; benchmark ragged batches, cache locality and data movement. TPU implementation is outside initial scope. |
| [NVIDIA — Sparse Attention Co-design, 17 Nov 2026](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) | Long-context efficiency depends on memory traffic, selection overhead and hardware-friendly layout. | Establish dense/GQA baseline and IO profiles first; sparse attention is future research, not a check-box feature. |
| [NVIDIA — Nonuniform Tensor Parallelism, 6 Jul 2026](https://developer.nvidia.com/blog/enhancing-goodput-in-large-scale-llm-training-with-nonuniform-tensor-parallelism) | Training utilization and goodput depend on coordination under heterogeneous/interrupted execution. | Record useful training throughput, communication, checkpoint/restart overhead. Rack-scale techniques are explicitly out of local scope. |
| [verl — ByteDance Seed and community](https://github.com/verl-project/verl) | The RL system couples rollout generation, model updates, device placement and observability. The README records a November 2026 trainer transition. | Begin with synchronous versioned rollouts; compare trainer/serving log-probabilities and profile generation vs updates before async work. |
| [Jane Street — ML Performance Engineer](https://www.janestreet.com/join-jane-street/position/7449077002/) | Low-level GPU knowledge and end-to-end training/inference profiling matter even outside frontier LLM labs. | Track actual goodput, bandwidth, launches, device memory and collective overhead; do not imply HFT execution expertise. |
| [PyTorch — torchtitan](https://github.com/pytorch/torchtitan) | Model definitions, sharding, checkpoints and post-training can share a research stack. | Define one stable model/checkpoint contract; use library collectives, verify real FSDP2 on compatible hardware. |

The direction is clear across representative sources: model performance is a systems and experimental-science problem. These signals motivate the design; they do not predict future hiring, salaries or coverage of all ML roles. Specialized robotics, HFT, vision and search roles require separate domain evidence.

## Foundational systems and methods

| Reference | Insight to reproduce at bounded scale | Evidence / limit |
| --- | --- | --- |
| [Orca (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu) | Iteration-level scheduling instead of waiting for the slowest static batch. | Compare tuned static vs dynamic scheduling under identical arrivals. |
| [PagedAttention / vLLM (SOSP 2023)](https://doi.org/10.1145/3600006.3613165) | Map logical KV blocks to physical pages on demand. | Paper reports 2–4× throughput at similar latency in its experiments; our 30% goodput target uses a different metric and baseline. |
| [FlashAttention (NeurIPS 2022)](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html) | Tile computation to reduce expensive device-memory transfers. | Test a selected IO-aware fused operator; do not claim reproduction of the full algorithm. |
| [DistServe (OSDI 2024)](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | Distinguish TTFT and TPOT and optimize goodput instead of unconstrained throughput. | Paper reports up to 7.4× request capacity with its SLO setup. Our target is single-device scheduling first, not disaggregation. |
| [LoRA](https://arxiv.org/abs/2106.09685) | Train low-rank updates to frozen weights. | Verify adapter gradients, parameter count and merge parity; actual memory savings must be measured. |
| [DeepSeekMath / GRPO (2024)](https://arxiv.org/abs/2402.03300) | Group-relative reward signal avoids a separately learned value critic in the described method. | The paper reports 51.7% on MATH for its model/training recipe. Our +5 pp target is a proposed held-out improvement against our own SFT baseline, not a transferred result. |
| [HybridFlow (2024)](https://arxiv.org/abs/2409.19256) | Separate RL computation from dataflow orchestration and placement. | Profile rollout and optimizer phases; asynchronous training is deferred. |
| [PyTorch FSDP2 documentation](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) | Shard parameters; gather for compute and reduce-scatter gradients. | Use pinned compatible APIs, test distributed checkpoint and resume. |

## Engineering repository references

- [nanochat](https://github.com/karpathy/nanochat): readable end-to-end model research and explicit run recipes; adopt concise reproducible scope rather than a framework zoo.
- [vLLM](https://github.com/vllm-project/vllm): serving feature boundaries and separate benchmark tooling; adopt matched, workload-specific performance reports.
- [SGLang](https://github.com/sgl-project/sglang): pluggable attention backends and cache-aware execution; keep model math independent of cache layouts.
- [torchtitan](https://github.com/pytorch/torchtitan): composable parallelism, recipe-based training and observability.
- [Triton fused-softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html): a reference for fusion mechanics, not code to pass off as novel work.
- [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer): cross-check the chosen objective and version-specific behaviors; do not compare mismatched loss variants.
- [vLLM benchmark](https://github.com/vllm-project/vllm-bench): load sweeps, timing and latency qualification.

Read the exact dependency/version documentation before coding. This review used public source descriptions and selected technical publications; it is not a full line-by-line audit of upstream code. Reuse only with compatible licensing and attribution; keep original implementation contributions distinct from borrowed primitives.
