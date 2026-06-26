# Real long-horizon traces — tau-bench (1,980 historical agent trajectories)

- trajectories analyzed: **1928**; mean **28.9 messages** (max 62), mean 7.4 tool calls each — genuinely long-horizon.
- **61% of real trajectories contain evidence dependency**: 59% have an assistant turn restating a tool result, 9% re-query an identical (function, args).
- a naive evidential verifier over-counts the agent's grounding: mean inflation **1.08×** (p90 1.19×, p99 1.43×, max 1.73×); on the **1182** dependency-bearing traces, 20.3 → 18.3 independent units (1.12×).
- inflation by task reward: {0.0: 1.086, 1.0: 1.068}; by domain airline>1.06 (airline restates more).

Figure: `artifacts/figures/p2_fig2_taubench.png`.
→ Evidence dependency is **not a synthetic artifact** — it is common (61%) in real frontier-agent traces. Its magnitude here is modest because gpt-4o/sonnet are well-grounded; the synthetic stress tests show the regime (memory-heavy long-horizon agents) where it becomes severe. Our verifier handles both.