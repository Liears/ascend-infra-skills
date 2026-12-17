---
name: ascend-infra-skills
version: 0.2.0
description: 面向昇腾 NPU 的 AI-Infra 工作技能集——开源移植检索、跨框架推理基准测试、NPU profiler 分析、KV/HBM 容量规划、模型 Day-0 支持程序，全部执行统一的证据纪律。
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

[English](README.md) | 中文

[技能列表](#技能列表) · [安装](#安装) · [已验证的端到端案例](#已验证的端到端案例)

给编码 agent 补上在**昇腾 NPU** 上做 AI-Infra 工作所需的操作记忆
（CANN / torch_npu / vLLM-Ascend / MindIE）。

## 为什么是独立项目

原版技能假设了 CUDA：它的硬件表里是 H200/B200，日志解析器匹配
`cuda_graph` 字符串，profiler 读取器按 CUPTI 内核名解析。在昇腾上这些**每一项都不一样**——
不是改个名字的区别，是结构性的不同（cube/vector 核分离、卡与 device
两种计数单位、图模式要消耗真实的 HBM）。

这套技能编码的是实际差异，并且在证据不足时**拒绝下结论**。

## 技能列表

[推理工具命令示例](./docs/推理工具命令示例.md)包含精度门禁、配置搜索、上游测试、融合收益、通信量和交付检查的输入与预期结果。

| 技能 | 什么时候用 |
|---|---|
| [`ascend-open-source-finder`](skills/ascend-open-source-finder/) | "这个模型有没有人已经移植到昇腾？"——动手之前先拿到按证据评级排序的候选清单 |
| [`llm-serving-auto-benchmark`](skills/llm-serving-auto-benchmark/) | 在同一 workload 和 SLA 下对比 vLLM-Ascend / MindIE / SGLang-Ascend，并拒绝无效对比 |
| [`llm-serving-capacity-planner`](skills/llm-serving-capacity-planner/) | 解释 NPU HBM 去了哪、KV 预算是多少、能装多少并发请求 |
| [`npu-profiler-analysis`](skills/npu-profiler-analysis/) | 读 torch_npu trace：哪些昇腾算子占大头、核类型分布、host/device 平衡 |
| [`model-day0-support`](skills/model-day0-support/) | 把一个新架构变成 NPU 上的 Day-0 计划：PR 依赖图、验证矩阵、发布门禁 |
| [`model-pr-history-knowledge`](skills/model-pr-history-knowledge/) | 改模型代码之前，先看上游已经对它做过什么 |
| [`ascend-compute-simulation`](skills/ascend-compute-simulation/) | 从 config 算逐算子 FLOPs 与形状；MFU 只在有可信来源的峰值下计算 |
| [`llm-serving-accuracy-gate`](skills/llm-serving-accuracy-gate/) | 起服之后的三层精度门禁（确定性/冒烟、AIME 级敏感检测、覆盖门）；拒绝口径不匹配的对比 |
| [`extreme-perf-campaign`](skills/extreme-perf-campaign/) | 编排整场优化战役——理论排序杠杆、门禁随行实验、诚实收益算术、上游漂移定价；是其余 skill 之上的纪律层 |
| [`upstream-pr-contribution`](skills/upstream-pr-contribution/) | 定价实验证明本地优化值得保留之后：把它变成可合入的上游 PR——分支基点纪律、最小 diff、DCO、CI 修复循环、维护者标签门 |
| [`model-deployment-runbook`](skills/model-deployment-runbook/) | 适配/优化全部完成后：产出别人在新机器上可照做的部署指导书——权重获取、一次性处理、镜像构建、逐字起服命令、验收门禁、已知坑；自带硬编码检查器 |
| [`serving-config-search`](skills/serving-config-search/) | 在 SLA 内找最优启动配置：离线剪枝 + 排序试验，不搞网格扫描；精度耦合旋钮自动标记 |

## 安装

### Claude Code 插件

```
/plugin marketplace add Liears/ascend-infra-skills
/plugin install ascend-infra-skills@ascend-infra-skills
```

### 任意技能运行时（Claude Code、Codex、Kimi 等）

```bash
git clone https://github.com/Liears/ascend-infra-skills.git
cd ascend-infra-skills
SKILL_DIR=~/.claude/skills          # 或 ${CODEX_HOME:-~/.codex}/skills
mkdir -p "$SKILL_DIR"
for d in skills/*/; do
  [ -f "$d/SKILL.md" ] && ln -sfn "$PWD/${d%/}" "$SKILL_DIR/$(basename "$d")"
done
```

在同一终端检查每个技能的入口文件。若没有输出，表示这些文件均可读。

~~~sh
for d in skills/*/; do
  [ -f "$d/SKILL.md" ] || continue
  entry="$SKILL_DIR/$(basename "$d")/SKILL.md"
  [ -r "$entry" ] || printf "无法读取 %s\n" "$entry"
done
~~~

技能只需要 Python 3.9+ 标准库。**分析**不需要 NPU——采集 trace 和跑
benchmark 需要，读它们不需要。

## 证据纪律

每个技能都遵守 [`docs/EVIDENCE-RULES.md`](docs/EVIDENCE-RULES.md)。简版：

- 不带 CANN/驱动版本的 benchmark 行，不算一行数据；
- 卡（card）和 device 是两个不同的单位，必须写清是哪个；
- 投机解码模型上的 tok/s，不注明口径就是无意义的数字；
- 一份 trace 不能跨 CANN 版本复用；
- "能跑"不是结论。

## 与其他项目的关系

- **CANNBot**（`gitcode.com/cann/cannbot`）已覆盖算子/CANN 层和 NPU
  模型优化执行：profiling 采集、KV cache、融合算子、量化、图模式。
  本项目**不重复**这些——凡 CANNBot 已有的执行能力，技能直接指向它而不
  重写。本项目提供的是它上面那一层：跨框架 benchmark 纪律、上游 PR 考古、
  Day-0 程序设计、开源移植检索。

## 已验证的端到端案例

[`examples/deepseek-v4.1-flash-910b/`](examples/deepseek-v4.1-flash-910b/)
记录了 DeepSeek-V4.1-Flash（W4A8）在 8×910B3（A2）上的完整旅程：检索开源
实现 → 审计 → 下载重组权重 → 构建补丁镜像 → TP8 起服 → 采集 229,642 行
真实 trace（83% 设备时间是通信——大 MoE 在昇腾 EP/TP 下的正常形态，
GPU 思路的分析器会看反）→ 极致性能战役 → 上游反哺 → 交付部署文档。

战役结果（同一探针口径全程可溯）：单流解码 **27.2 → 174.3 tok/s（6.4×）**，
真实负载 1.33×，GSM8K 精度全程同带；P5 定价实验判定 11/12 个私有补丁的
价值已被上游吸收，剩余 1.81× 凝结为 [vllm-ascend PR #18967](https://github.com/vllm-project/vllm-ascend/pull/18967)
（CI 全绿，等维护者标签）。1017 新权重以
[`DEPLOY-1017.md`](examples/deepseek-v4.1-flash-910b/06-onboard/DEPLOY-1017.md)
交付：GSM8K-100 **100/100**、AISBench(8K/256/3/并发1) E2E 78.25 tok/s。

这个案例同时抓出了两个技能自身的 bug（合成数据抓不到的那种），已修复并
加了回归测试。

## 参考仓库

本项目参考的仓库及各自贡献：

| 仓库 | 角色 |
|---|---|
| [BBuf/AI-Infra-Auto-Driven-SKILLS](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) | 方法学源头（NVIDIA/CUDA）：证据规则与技能形态，移植到昇腾栈 |
| [anthropics/skills](https://github.com/anthropics/skills) | SKILL.md 格式规范 |
| [obra/superpowers](https://github.com/obra/superpowers) | 技能即工作流的理念 |
| [CANNBot](https://gitcode.com/cann/cannbot) | 官方 CANN 执行层（算子开发、profiling、量化、图模式）——指向它，不重复实现 |
| [cann-bench](https://gitcode.com/cann/cann-bench) | 评测框架结构参考 |
| [ascend-ai-coding/awesome-ascend-skills](https://github.com/ascend-ai-coding/awesome-ascend-skills) | 最接近的同类项目；吸收了两个想法（两层配置搜索、分阶段 SLO 搜索） |
| [Krusty84/triton-ascend-agent-dev-kit](https://github.com/Krusty84/triton-ascend-agent-dev-kit) | 算子层任务粒度范例 |
| [BBuf/KDA-Pilot](https://github.com/BBuf/KDA-Pilot) | 算子层边界参考 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 上游推理栈；战役成果反哺到这里（[PR #18967](https://github.com/vllm-project/vllm-ascend/pull/18967)） |
| [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) | DeepSeek 官方昇腾 950 推理栈；边界地图见 [P13](examples/deepseek-v4.1-flash-910b/06-onboard/evidence/perf-campaign/P13-DEEPINFER-950-STACK-MAP.md) |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | P12 融合解码内核的 AscendC 稀疏 MLA 设计参考 |

完整生态地图：[`references/ascend-ecosystem.md`](references/ascend-ecosystem.md)。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。
