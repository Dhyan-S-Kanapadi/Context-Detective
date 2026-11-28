---
name: context-evals
description: Use when changing Context Detective evaluation cases, metrics, prompts, retrieval strategy, or release checks.
---

Evaluate context relevance, groundedness, answer relevance, verdict correctness, image/date/location checks, citations, abstention, robustness, latency, and cost. Keep fixtures separate from real benchmarks; prevent image/event leakage across splits and never expose expected labels to retrieval or generation. Measure uncached quality separately from cache performance. Default tests must not require paid LLM judges or invent thresholds or results.
