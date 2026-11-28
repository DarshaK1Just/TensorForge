# TensorForge engineering instructions

- This is a separate personal ML systems project. Do not modify AgentFabric or employer repositories. No hidden copy of upstream code or assessment assets; review licenses and cite dependencies.
- Read STATUS.md, docs/implementation-plan.md and experiment contracts first. Only call a feature implemented after executable evidence. Keep README and STATUS in sync with measured facts.
- Start with a tiny reference model and deterministic tests. Own scheduler, page allocator and at least one carefully justified operator; use mature tensor/autograd/collective primitives. Never silently replace the custom engine with a vLLM wrapper.
- Freeze hardware/precision/workload/seed/budget/tolerances before comparisons. Verify numerical correctness before optimization. Profile bottlenecks and record failed experiments. Do not tune held-out test sets or fabricate results.
- Install only justified, locked project dependencies. Never install global GPU drivers, rent GPUs, use paid APIs, download large models/data or expose credentials without approval. Run local GPU workloads serially unless explicitly coordinated.
- Implement by small commits; failing regression → minimal fix → passing tests → independent review. Use an isolated reviewer against the exact SHA. Keep P0/P1 unresolved defects blocking progression. Respect normal usage limits; checkpoint before interruption, no bypassing limits.
- No automatic GitHub push/merge/deploy without user authorization; no force-push. No personal data, private datasets, employer code, tokens, local environment dumps or model weights in public Git history.
- Update STATUS.md with commands, actual results, SHA and next bounded milestone. Hardware-blocked experiments remain blocked; CPU simulation is not GPU evidence.
