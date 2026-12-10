---
name: ascend-infra-skills
version: 0.2.0
description: Agent-ready skills for AI-infrastructure work on Ascend NPUs — open-source port discovery, cross-framework serving benchmarks, NPU profiler analysis, KV/HBM capacity planning, and model Day-0 support programs, all under a strict evidence discipline.
author:
  name: Liears
license: Apache-2.0
keywords:
  - ascend
  - npu
  - cann
  - vllm-ascend
  - mindie
  - sglang
  - profiler
  - benchmark
  - day0
  - llm-serving
  - spec-decode
  - perf-campaign
  - deployment-runbook
---

# ascend-infra-skills

English | [中文](README.zh.md)

Skills that give a coding agent the operational memory for AI-infrastructure
work on **Ascend NPUs** (CANN / torch_npu / vLLM-Ascend / MindIE).

## Why a separate project

The original skills assume CUDA: their hardware tables list H200/B200, their
log parsers match `cuda_graph` strings, their profiler readers expect CUPTI
kernel names. On Ascend every one of those is different — not merely renamed,
but structurally different (a cube/vector core split, a cards-vs-devices
distinction, a graph mode that costs real HBM).

These skills encode what actually differs, and refuse to answer when the
evidence is not there.

## Skills

| Skill | Use it when |
|---|---|
| [`ascend-open-source-finder`](skills/ascend-open-source-finder/) | "Has anyone already ported this model to Ascend?" — ranked, evidence-rated candidates before you write anything |
| [`llm-serving-auto-benchmark`](skills/llm-serving-auto-benchmark/) | Compare vLLM-Ascend / MindIE / SGLang-Ascend under one workload and SLA, and refuse comparisons that are not valid |
| [`llm-serving-capacity-planner`](skills/llm-serving-capacity-planner/) | Explain where NPU HBM went, what the KV budget is, how many concurrent requests fit |
| [`npu-profiler-analysis`](skills/npu-profiler-analysis/) | Read a torch_npu trace: which Ascend ops dominate, core split, host/device balance |
| [`model-day0-support`](skills/model-day0-support/) | Turn a new architecture into a Day-0 plan on NPU: PR DAG, validation matrix, release gates |
| [`model-pr-history-knowledge`](skills/model-pr-history-knowledge/) | Before changing a model path, see what upstream already did to it |
| [`ascend-compute-simulation`](skills/ascend-compute-simulation/) | Per-op FLOPs and shapes from a config; MFU only against a sourced chip peak |
| [`llm-serving-accuracy-gate`](skills/llm-serving-accuracy-gate/) | After serving, verdict accuracy with three gates (determinism/smoke, AIME-class detector, coverage); refuses protocol-mismatched comparisons |
| [`extreme-perf-campaign`](skills/extreme-perf-campaign/) | Orchestrate the whole optimization campaign — theory-ranked levers, gated experiments, honest headroom arithmetic, upstream-drift pricing; the discipline layer over the others |
| [`upstream-pr-contribution`](skills/upstream-pr-contribution/) | After the pricing experiment proves your local optimization is worth keeping: turn it into a mergeable upstream PR — branch-base discipline, minimal diff, DCO, the CI fix loop, and the maintainer label gate |
| [`model-deployment-runbook`](skills/model-deployment-runbook/) | After adaptation/optimization is complete: emit the deployment runbook someone else can follow on a fresh machine — weights acquisition, one-time processing, image build, verbatim serve command, acceptance gates, pitfalls; ships a hardcoding linter |
| [`serving-config-search`](skills/serving-config-search/) | Find the best launch config under an SLA: offline-pruned, ordered trials instead of a grid sweep; flags accuracy-coupled knobs |

## Install

### Claude Code plugin

```
/plugin marketplace add Liears/ascend-infra-skills
/plugin install ascend-infra-skills@ascend-infra-skills
```

### Any skill runtime (Claude Code, Codex, Kimi, …)

```bash
git clone https://github.com/Liears/ascend-infra-skills.git
cd ascend-infra-skills
SKILL_DIR=~/.claude/skills          # or ${CODEX_HOME:-~/.codex}/skills
mkdir -p "$SKILL_DIR"
for d in skills/*/; do
  [ -f "$d/SKILL.md" ] && ln -sfn "$PWD/${d%/}" "$SKILL_DIR/$(basename "$d")"
done
```

Skills need only Python 3.9+ with the standard library. Nothing here requires an
NPU to *analyze* — capturing traces and running benchmarks does, but reading
them does not.

## The evidence discipline

Every skill obeys [`docs/EVIDENCE-RULES.md`](docs/EVIDENCE-RULES.md). The short
version:

- a benchmark row without the CANN/driver version is not a row;
- cards and devices are different units; say which;
- tok/s on a speculative-decoding model is meaningless without the basis stated;
- a trace is not reused across CANN versions;
- "it works" is not a claim.

## Relationship to other projects

- **CANNBot** (`gitcode.com/cann/cannbot`) covers the operator/CANN layer and
  NPU model optimization execution: profiling capture, KV cache, fusion,
  quantization, graph mode. These skills **do not duplicate** that; where an
  execution capability exists there, the skill points to it rather than
  reimplementing it. This project supplies the layer above: cross-framework
  benchmark discipline, upstream-PR archaeology, Day-0 program design, and
  open-source-port discovery.

## Verified end-to-end case study

[`examples/deepseek-v4.1-flash-910b/`](examples/deepseek-v4.1-flash-910b/)
records the full journey of DeepSeek-V4.1-Flash (W4A8) on 8×910B3 (A2):
open-source port discovery → audit → weight download and reassembly →
patched image build → TP8 serving → a 229,642-row real trace (83% of device
time is communication — the normal shape of a large MoE under EP/TP on
Ascend, and the opposite of what a GPU-minded analyzer would expect) → an
extreme-performance campaign → contributing back upstream → a deployment
runbook.

Campaign results (one probe basis, traceable end to end): single-stream
decode **27.2 → 174.3 tok/s (6.4×)**, 1.33× on real workload, GSM8K
accuracy in band throughout. The P5 pricing experiment showed upstream had
absorbed 11 of 12 private patches; the remaining 1.81× is condensed into
[vllm-ascend PR #18967](https://github.com/vllm-project/vllm-ascend/pull/18967)
(CI green, awaiting maintainer label). The 1017 weights shipped as
[`DEPLOY-1017.md`](examples/deepseek-v4.1-flash-910b/06-onboard/DEPLOY-1017.md):
GSM8K-100 **100/100**, AISBench (8K/256/3/conc1) E2E 78.25 tok/s.

## References

Repos this project draws on, and what each contributed:

| Repo | Role |
|---|---|
| [BBuf/AI-Infra-Auto-Driven-SKILLS](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) | Methodology source (NVIDIA/CUDA): evidence rules and skill shapes, ported to the Ascend stack |
| [anthropics/skills](https://github.com/anthropics/skills) | SKILL.md format conventions |
| [obra/superpowers](https://github.com/obra/superpowers) | Skills-as-workflow philosophy |
| [CANNBot](https://gitcode.com/cann/cannbot) | Official CANN execution layer (operator dev, profiling, quantization, graph mode) — pointed to, not duplicated |
| [cann-bench](https://gitcode.com/cann/cann-bench) | Eval-harness structure reference |
| [ascend-ai-coding/awesome-ascend-skills](https://github.com/ascend-ai-coding/awesome-ascend-skills) | Closest peer; two ideas absorbed (two-layer config search, phase-scaled SLO search) |
| [Krusty84/triton-ascend-agent-dev-kit](https://github.com/Krusty84/triton-ascend-agent-dev-kit) | Operator-layer task-granularity exemplar |
| [BBuf/KDA-Pilot](https://github.com/BBuf/KDA-Pilot) | Operator-layer boundary reference |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | Upstream serving stack; campaign contributions land here ([PR #18967](https://github.com/vllm-project/vllm-ascend/pull/18967)) |
| [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) | DeepSeek's official Ascend-950 inference stack; boundary map in [P13](examples/deepseek-v4.1-flash-910b/06-onboard/evidence/perf-campaign/P13-DEEPINFER-950-STACK-MAP.md) |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | AscendC sparse-MLA kernel design reference for the P12 fused-decode work |

Full ecosystem map: [`references/ascend-ecosystem.md`](references/ascend-ecosystem.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
