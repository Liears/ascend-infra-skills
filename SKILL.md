---
name: ascend-infra-skills
description: Agent-ready skills for AI-infrastructure work on Ascend NPUs (CANN / torch_npu / vLLM-Ascend / MindIE) — open-source port discovery, cross-framework serving benchmarks, NPU profiler analysis, KV/HBM capacity planning, model Day-0 support, accuracy gates, extreme performance campaigns, upstream PR contribution, and deployment runbooks, all under a strict evidence discipline. Use when the user works on Ascend/昇腾 NPU inference or serving, asks to deploy/benchmark/optimize a model on 910B/950, mentions vllm-ascend or MindIE, or says "昇腾适配", "上板", "起服", "压测", "性能优化", "精度验收". This root skill routes to the 12 specialized skills under skills/.
---

# Ascend Infra Skills

Operational memory for AI-infrastructure work on **Ascend NPUs**. This file is
the entry point: pick the specialized skill below, then read its `SKILL.md`
before acting. Every skill obeys the same evidence discipline
([`docs/EVIDENCE-RULES.md`](docs/EVIDENCE-RULES.md)).

## Routing — which skill for which job

| Job | Skill |
|---|---|
| "Has anyone already ported this model to Ascend?" | [`skills/ascend-open-source-finder`](skills/ascend-open-source-finder/SKILL.md) |
| New architecture → Day-0 plan on NPU (PR DAG, validation matrix, gates) | [`skills/model-day0-support`](skills/model-day0-support/SKILL.md) |
| What did upstream already do to this model path? | [`skills/model-pr-history-knowledge`](skills/model-pr-history-knowledge/SKILL.md) |
| Compare vLLM-Ascend / MindIE / SGLang-Ascend under one workload + SLA | [`skills/llm-serving-auto-benchmark`](skills/llm-serving-auto-benchmark/SKILL.md) |
| Where did HBM go; KV budget; how many concurrent requests fit | [`skills/llm-serving-capacity-planner`](skills/llm-serving-capacity-planner/SKILL.md) |
| Read a torch_npu trace: dominant ops, cube/vector split, host/device balance | [`skills/npu-profiler-analysis`](skills/npu-profiler-analysis/SKILL.md) |
| Per-op FLOPs/shapes from a config; MFU against a sourced chip peak | [`skills/ascend-compute-simulation`](skills/ascend-compute-simulation/SKILL.md) |
| Best launch config under an SLA (pruned, ordered trials — no grid sweep) | [`skills/serving-config-search`](skills/serving-config-search/SKILL.md) |
| Whole optimization campaign: theory-ranked levers, gated experiments, honest headroom | [`skills/extreme-perf-campaign`](skills/extreme-perf-campaign/SKILL.md) |
| After serving: accuracy verdict with three gates; refuse protocol-mismatched comparisons | [`skills/llm-serving-accuracy-gate`](skills/llm-serving-accuracy-gate/SKILL.md) |
| Local optimization proven worth keeping → mergeable upstream PR | [`skills/upstream-pr-contribution`](skills/upstream-pr-contribution/SKILL.md) |
| Adaptation done → runbook someone else can follow on a fresh machine | [`skills/model-deployment-runbook`](skills/model-deployment-runbook/SKILL.md) |

Typical order for a new model: finder → day0-support → deployment-runbook →
auto-benchmark / accuracy-gate → (if needed) extreme-perf-campaign →
upstream-pr-contribution.

## The evidence discipline (short version)

- A benchmark row without the CANN/driver version is not a row.
- Cards and devices are different units; say which.
- tok/s on a speculative-decoding model is meaningless without the basis stated.
- A trace is not reused across CANN versions.
- "It works" is not a claim.

Full rules: [`docs/EVIDENCE-RULES.md`](docs/EVIDENCE-RULES.md).

## Verified end-to-end case study

[`examples/deepseek-v4.1-flash-910b/`](examples/deepseek-v4.1-flash-910b/) —
DeepSeek-V4.1-Flash (W4A8) on 8×910B3: port discovery → weight reassembly →
patched image → TP8 serving → 229,642-row real trace → performance campaign
(single-stream decode 27.2 → 174.3 tok/s, 6.4×; GSM8K accuracy in band) →
upstream PR. Read it before trusting any number in this suite.

## Requirements

Python 3.9+ standard library only. Analyzing traces/benchmarks needs no NPU;
capturing them does. Reference map of the Ascend ecosystem:
[`references/ascend-ecosystem.md`](references/ascend-ecosystem.md).
