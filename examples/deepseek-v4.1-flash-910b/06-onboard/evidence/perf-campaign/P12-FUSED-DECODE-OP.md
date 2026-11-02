# P12 — 立项：target 路径 decode 融合算子（2026-10-28）

> P10 §14 关闭了 torch 物化组合（6.8× 性能劣化，死因=15+ 算子 × 36 层的
> launch/标量开销），但**需求本身没有变小**：P7 归因显示 SparseFlashMla
> 占步长 8.3%（18.6 次/步 × 170µs/次），其 decode 需求仅 0.65MB/63MFLOP
> （MAC 利用率 12.7%，99% 是通用 tiling 机器的固定开销）。
> 本项目用一个**单派发融合核**吃掉这份开销。

## 目标与验收

| 项 | 门槛 |
|---|---|
| 形状 | decode CSA：T∈{6,12,18,24}（R=T/6），W=128+K=512 列，H=16/rank，D=512，bf16 |
| 数值 | 与官方 `npu_sparse_flash_mla` bf16 级一致（离线拟合台，复用 P10 语义规格） |
| 性能（离线） | 图内设备时间比官方 **≥30% 快**（µbench，NPUGraph 捕获计时） |
| 性能（引擎） | 交替 A/B ≥2% tok/s，A=5.89，GSM8K 100/100 |

## 技术路线（按投入递增，逐级设止损）

1. **Triton-Ascend 单内核**（首选）：本仓 vllm_ascend/ops/triton 系已在
   npugraph_ex 生产环境验证；P9 的 `mqa_triton.py` 骨架（online-softmax +
   tl.dot + 索引 gather）直接扩展——加 ori 滑窗/per-token 位置/block table
   两级寻址/sinks/双源拼接。图内单次派发，launch 开销被 replay 消化。
   P9 图外测得的 ~150µs Triton launch 税在图内不存在（vllm 自家 Triton
   核全在图内跑）。
2. **AscendC 定制核**（若 Triton 差）：csrc/attention/sparse_flash_mla/
   有官方 arch22 全源码 + 构建系统，可复制剥离 decode 专路。
3. **止损**：若路线 1 离线性能 < 官方 90%（即更慢），直接转路线 2 评估，
   不做无谓打磨。

## 语义规格（P10 §12-13 逆向成果，施工图）

decode（cseq=原始单位）：
- 行号 = cmp 索引值直用；条目全部消费；`cbt_v>=0` 才有效
- 非有限 score 列跳过（NaN-V 垃圾块防护）
- ori 滑窗 [pos-127, pos] 因果；pos = seq_lens - q_len + (t - cu_start)
- sinks 加分（fp32）→ softmax → 双源 V 加权
- 两级寻址：col → (bt[req, col//128] × 128 + col%128) → 池行

prefill（eager）不动，继续走官方算子。

## 里程碑

| # | 内容 | 产出 |
|---|---|---|
| M1 | 离线 µbench：官方算子图内基线（精确 decode 形状） | ✅ **42-61µs/call**（eager 237-244） |
| M2 | Triton 核 + 数值对拍 | ✅ **med=0.00000 big=0%（四个形状全对）** |
| M3 | 图内性能对决 + 参数扫描 | ❌ **止损触发：最佳 69µs vs 42µs（164%），路线关闭** |
| M4 | 引擎接线 | 不再需要 |
| M5 | 上游化 | — |

## M1-M3 实录（2026-10-28/29）

### 基线（NPUGraph 捕获计时，n=30×20 中位）

| T | R | 官方 graph µs | 官方 eager µs |
|---|---|---|---|
| 6 | 1 | **42.4** | 237.7 |
| 12 | 2 | 44.6 | 236.1 |
| 18 | 3 | 46.5 | 241.1 |
| 24 | 4 | 61.3 | 243.5 |

（P7 引擎归因的 170µs 是混合形状平均；精确 decode 形状的图内真实成本 42-61µs。
eager 237µs 印证图外测量的 launch 税。）

### Triton 路线战报（v1→v4 五轮）

| 版本 | 结构 | 结果 |
|---|---|---|
| v1 | 每 (t,h) program, 元素乘+reduce | 编译过（缩块后）；**274µs**，NaN 防护比官方还干净 |
| v2 | 每 t program, tl.dot 双循环 | bishengir 编译失败 |
| v3 | prep+attn 两核拆分, 双池 where-load | where-of-two-loads 编译失败 |
| v5 | unmasked gather + vm-where | **数值 med=0.00000 big=0%（四形状全对）**；89µs（attn 69 + prep 20） |
| v4 | 列 5 分裂 + merge 核 | attn 部分结果完美、merge 单测完美，**但跨核乱序（eager 10/10、图内同样）** |

**数值目标达成**（P10 语义规格 → 可运行 Triton 核，与官方逐位一致）；
**性能目标未达**：单核上限 69µs（T=6）= 官方 1.65×；赢面需要的列分裂并行被跨核
乱序封死。

### Triton-Ascend 3.2.0 工具链四硬伤（本轮实证）

1. BK≥128 的 dot 块 → MLIR "tiling basic block too large" 编译失败
2. masked + gathered 二维 load 组合 → ConvertLinalgRToBinary/PlanMemory 失败
3. **相邻 Triton 核背靠背发射跨核乱序**（bishengIR 生成核内部侧流异步存储；
   `stream=` 参数已废弃且"当前流"承诺不兑现；eager/图内均复现，重跑时对时错）
4. P9 时代能编译的核（mqa_triton.py）现在编不过——工具链向后不兼容

（"本仓 Triton 已在生产验证"的前提也证伪：rms_norm.py 的 Triton 核无任何
生产引用，生产 norm 走 _C_ascend 融合算子。）

### 判决与路线 2 交接

- **路线 1（Triton）按章程止损关闭**：最佳 69µs < 90%×42µs=37.8µs 门槛
- **路线 2（AscendC 定制核）**：`csrc/attention/sparse_flash_mla/` 有官方
  arch22 CSA 全源码 + 构建系统（ninja/CANN op build 已在用）；复制剥离
  decode 专路（T≤24 固定、W+K=640 列单趟、去掉通用 tiling 机器）。
  预算量级：多天 C++/AscendC 工程。语义规格（P10 §12-13）+ µbench 台
  （tools/ubench_decode.py）+ 数值参考（tools/smla_decode_v4.py 的 torch
  合并版可当独立验证器）全部就绪。

## 2026-10-29 补充：重新归因推翻 M1 的悲观锚——奖金额回到 10%+

用 vLLM profiler（`--profiler-config '{"profiler":"torch"}'` +
`/start_profile`）对**当前生产栈**跑 384-token decode 窗口，rank0 的
`op_statistic`（msprof 导出，CSV 归档 `op_statistic_20261028_current_stack.csv`）：

| 排名 | 算子 | 占设备时间 | 次数 | avg |
|---|---|---|---|---|
| 1 | **SparseFlashMla** | **14.6%** | 2560 | **144.3µs** |
| 2 | HcPre | 11.4% | 5498 | 52.5µs |
| 3 | GroupedMatmulSwigluQuantV2 | 8.7% | 2749 | 80.2µs |
| 4-9 | QuantBMMV3/MatMulV2/aiv_all_reduce/TBMM/HcPost/GMM | 各 4-6% | | |
| — | QuantLightningIndexerV2 | 1.9% | 512 | 92.9µs |
| — | SparseFlashMlaMetadata | 1.1% | 192 | 144.4µs |

**关键修正：引擎内 SparseFlashMla 实测 144.3µs/次**——M1 离线 µbench 的
42µs 低估了 3.4×（MIX_ 型算子的 profiler 计口径含子核流水占用，和/或引擎
调度条件比 µbench 重）。P7 的 170µs 归因反而是准的。

**奖金额重估**：若 AscendC 专核把 144µs 压到 25-30µs（需求仅 0.65MB/63MFLOP，
带宽下限 ~5µs），可省设备时间 369→~75ms / 2529ms 总量 ≈ **10-12%**。
路线 2 的多天投入完全正当。

其余榜单情报：
- 通信机器（HcPre/HcPost/aiv_all_reduce）合计 22.5%——P2 理论地板之上的
  每次调用开销（52µs×5498）可能是另一个杠杆
- MoE grouped matmul 链 19.2%
- TransposeBatchMatMul 5.8%（2749 次 53.5µs）——上游布局问题？

### 路线 2 开工清单（下一会话）

1. csrc 构建链打通：复制 SparseFlashMla 为 decode 专用 op（改名
   `SparseFlashMlaDecode`），CMake 注册，ninja 编译，装进
   ASCEND_CUSTOM_OPP_PATH vendor 目录，离线 µbench 复测（先不改代码，
   确认副本与官方逐位一致 + 计时同口径）
2. 特化剥离：固定 T≤32/W+K=640/单趟调度，去掉 metadata 驱动的多核分派
3. 数值验收：拟合台（bf16 级）→ µbench（对官方 ≥3× 快）→ 引擎三件套

## 路线 2 M1 达成（2026-10-29）：改名副本编译+安装成功

`SparseFlashMlaDecode` 已编过全链并装进 vendor 包（源码补丁归档
`smla-decode-op-m1.patch`，61 文件 +21962 行）：

- 构建链：`build_aclnn.sh`（名单驱动）→ CMake/ninja（增量，csrc/build
  保留）→ CPack .run → 安装到 `_cann_ops_custom/vendors/custom_transformer`
  （会先清空重建，安装前备份了原包 `csrc/_cann_ops_custom.bak`）
- 三个坑（全有解）：
  1. ODR：副本的 `GetOptionalStorageShape`/`SMLATilingCheck::` 等无
     前缀助手与原版撞符号 → infershape 助手加 `static`、全目录
     `SMLA→SMLAD` 类名前缀重命名
  2. 构建中途失败留下陈旧 `aic-ascend910b-ops-info.json`（ninja restat
     时序）→ 删 json 强制从 ini 重生成
  3. 安装会清空 vendor 目录且引擎正在用 → 备份 + 停机安装
- 验收：44 算子注册（`SparseFlashMlaDecode` ✓）、`aclnnSparseFlashMlaDecode`
  符号导出（×2）、内核 `.o` 落 `tbe/kernel/ascend910b/`、
  **重建包驱动生产引擎健康（A=5.89、148.3 tok/s 中位）**

### 下一步（M2：离线驱动）

写 pybind JIT 包装（复刻 cann_ops_transformer 的
`ops/csrc/sparse_flash_mla.cpp` 模式调 `aclnnSparseFlashMlaDecode`），
拟合台对拍副本 vs 原版（应逐位一致——同代码），µbench 同口径计时，
然后开始真正的特化剥离。

## 路线 2 M2 达成（2026-10-29）：副本逐位一致 + 离线驱动就绪

- **pybind JIT 包装**（`tools/smla_decode_wrap.cpp`）：sed 克隆原版包装，
  换 aclnn 调用名；JIT 需 5 个 include/链接修正（graph 头、libascendcl、
  libtorch_npu、vendor lib 的 LD_LIBRARY_PATH）
- **冒烟**（`tools/decode_op_smoke.py`）：
  `T=6: bit-diff max=0.000000 nonzero=0, 41.5µs`；
  `T=24: 0.000000, 60.2µs`——**改名副本经全链与原版逐位一致、同速**
  （JIT 包装→aclnnGetWorkspaceSize/aclnn→自编译内核二进制）
- 开发循环定型：停引擎→改 tiling/kernel→`build_aclnn.sh` 增量→smoke
  对拍+计时→恢复生产

### 下一步（M3：特化剥离——真正开始动刀）

按 144µs 引擎实况 → 25-30µs 目标，剥离方向（对照
`sparse_flash_mla_decode_tiling.cpp` 2539 行的通用机器）：
1. 固定 decode 假设：T≤32、W=128+K=512、H=16、D=512、bf16、PA_BBND
   —— 让 tiling 走单分支（去掉 mode/topk/layout 的全排列组合）
2. 调度简化：`SplitBalanced`/多核分派按 decode 形状特化（S2=512+128
   单趟、G=1 固定）
3. 验收：smoke 逐位（同一语义）→ 拟合台 bf16 级 → µbench ≥3× 快
   → 引擎接线（dsa_v41 调 `_C_ascend` 处换调用）→ 三件套

## M3 前置判定（2026-10-29 夜）：时间对 SEQ 完全平坦——固定开销坐实

K 缩放实验被 checker 锁死（cmp_topk 只允许 512/1024），改 SEQ 缩放
（T=6/R=1/K=512，NPUGraph 图内）：

| SEQ | orig µs |
|---|---|
| 2048 | 41.2 |
| 8676 | 41.0 |
| 32768 | 41.2 |
| 65536 | 41.4 |

**完全平坦**——列数固定 640 时，实际数据搬运/计算可忽略，41µs 全部是
固定机器开销（kernel 启动 + metadata 驱动的分派 + 逐块 mask 机器 +
跨核归约 + FIXPIPE）。P7 的"99% 固定开销"预测被直接测量坐实。

**设计推论**：特化核不需要任何聪明调度——目标是**砍机器**。最小核
（读 q/640 slots → FMA → online softmax → 写出）理论上界 ~5-15µs；
引擎口径 144µs → 15µs = 每步省 ~2.4ms ≈ **8-10% tok/s**。

手术面（kernel 入口已读）：910B3 → `SMLAD_OP_IMPL(SparseFlashMlaDecodeCsa, ...)`
（arch22，979 行 csa_kernel.h + block_cube/vector 头）；tiling 侧
`SplitBalanced`/`DoOpTiling`（2539 行）。多核分派在 **metadata AICPU**
侧（引擎每步构建，共享受原版算子）——特化核可选择忽略 metadata 分派、
内核自算静态列划分（T≤32 时 core i 处理列 [i·64,(i+1)·64) + 定槽归约）。

## M3 手术单（行级锚点，2026-10-29 深夜测绘完成）

`ProcessBalance`（csa_kernel.h:778-873）的通用机器全貌：

```
AIC: 4× CrossCoreSetFlag(MTE2) ──┐ 立方/向量管线握手
for bN2 (批×N2):                 │
  GetActualSeqLenQ/KV/CmpKV  ← GM 逐项标量读
  for gS1 (mBaseSize 块):        │
    掩码四件套(oriMaskL/R, cmpMaskRight)
    GetSparseActualSeqLen → CountValidCmpSparseLen  ← 逐条目走索引表(标量)
    UpdateInnerLoopCond / split 数计算
    for s2 (per-core 列区间, metadata 定):
      PreloadPipeline(gloop, cmpLoop, ...)  ← 预取缓存 + MM1/MM2 流水
AIV: 4× CrossCoreWaitFlag ───────┘
```

**方案：不改这台机器，另起 `SparseFlashMlaDecodeCsaFast`**（同文件新类，
入口按形状运行时分派）：

1. **Init**：只取 q/oriKV/cmpKV/indices/两 bt/sinks/cu_q/seq_lens——
   **完全跳过 metadata 分派解析**；req/pos 由 cu_q/seq_lens 直算
   （Triton v5 已验证的广播比较法）
2. **Process**：静态划分——T≤24 × H=16 = ≤96 个 (t,h) 工作对，~40 核
   2.4 波；每核 128 ori 列 + 512 cmp 条目单趟 online softmax（复用
   `block_cube.h` 的 CopyInKv/MM 块），无 bN2/gS1/s2 通用循环、无预取
   缓存、无 CountValidCmpSparseLen（有效性 = idx≥0 & bt≥0 & 有限，
   即 P10 规格的 decode 语义）
3. **入口分派**：`sparse_flash_mla_decode.cpp` 运行时判
   `s1≤32 && CSA && bf16 && TND && PA_BBND → Fast`，其余形状回落原路径
4. **验收循环**（已定型）：增量构建 → smoke 对拍（decode 形状对官方
   bf16 级，拟合台口径）→ µbench ≥3× → 引擎接线（dsa_v41 的
   `_C_ascend.npu_sparse_flash_mla` 换 `npu_sparse_flash_mla_decode`）
   → 三件套

风险与对策：AscendC 模板契约（SMLAD_OP_IMPL 的 tiling data 消费）从简
——Fast 类只读 baseParams 的少量字段；数值验收以 P10 规格为准
（decode 形状下与官方 bf16 级一致，拟合台三重验证）。

## M3 首刀负结果（2026-10-29 夜）：列分裂粒度不是瓶颈——机器本身是

**假设**：910 分支 `s2BaseSize_=512`（metadata aicpu:443）意味着 decode
的 512 cmp 列单核包办、38 核围观 → 缩粒度可多核分摊。

**实验**：`512U→128U`（950 分支的生产值），重编（.so 确认更新）、
smoke：`T=6: 40.8µs, bit-diff=0；T=24: 60.0µs, bit-diff=0`——
**时间纹丝不动、数值逐位不变**（多分裂合并确定性 ✓）。

**判决**：固定 41µs 不在核吞吐（分裂×4 核数无济于事），而在机器本身
——kernel 启动、跨核旗标握手、标量前置（GM 逐项读 + 索引表扫描）、
流水预取的固定节拍。**廉价两行补丁假设死刑；Fast 核（砍机器）是唯一
路径。** 已回退共享 metadata 改动（保持最小 diff，Fast 核 PR 只碰新
算子目录）。

附注：多分裂合并 bit-exact——Fast 核若用列分裂+归约，数值确定性有据。

## M3 设计修正（2026-10-29 深夜定稿）：向量单趟不可行，Fast = 保留 cube 砍机器

**证据**：Triton v5（向量单趟实现，69µs@T=6）比官方（41µs）还慢——
63 MFLOP × 2（score+accum）÷ 向量核 ~2 TFLOP/s ≈ 63µs，**纯向量路径
计算受限**，与官方的机器开销无关。cube（矩阵核）吞吐高 1-2 个量级：
decode 的 MM1/MM2 实际计算仅 ~1-2µs；41µs 中 ~39µs 是机器。

**修正后的 Fast 核设计**：
- **保留** MM1→softmax→MM2 的 cube/向量四段流水（Ascend 硬件分工所致，
  MM1/MM2 在 AIC、softmax 在 AIV）
- **砍掉**：多核分派（静态**单 AIC+AIV 核对**包办全部 640 列——工作量
  本来就只有 ~5µs）、GM workspace 往返（mm1Res [16,640] f32 = 40KB、
  acc [16,512] f32 = 32KB 全部 **UB 常驻**）、preload/分裂/掩码四件套/
  CountValidCmpSparseLen 的通用循环
- 预算：cube ~2µs + softmax ~5µs + 跨核同步 ×4 ~2µs + 启动 ≈ **10-15µs**
  （vs 41µs 官方；引擎口径 144→15µs）
- 同步极简：单核对间 4 个 flag 律动即可，无 SyncAll 全栅栏

**写作策略**（下会话执行）：克隆 arch22 CSA 类结构，Process 换成静态
单核对循环；复用 SMLADCubeBlock::ComputeMm1/Mm2 与 SMLADVectorBlock::
SoftmaxFlashV2Compute 原语，但 UB 直连（绕过 mm1ResGm/mm2ResGm 的 GM
中转）；入口运行时分派 `qSeqSize≤32 → Fast`。验收循环不变。

**深夜补勘（写作策略修正 ×2）**：
1. `SMLADCubeBlock::ComputeMm1/Mm2` 不是高层 matmul API——是**手写
   MTE/L1/L0 三级流水**（3d load、L1 三缓冲、L0A/B 事件律动、迭代器
   状态），复用门槛极高且自带机器。**Fast 核改用高层
   `matmul::Matmul`（lib/matmul_intf.h）自写两段 MM**——decode 形状
   小、目标松（总预算 10-15µs），高层 API 的封顶开销可接受。
2. per-core 区间（bN2/gS1/s2 的 Start/End）从 **metadata GM** 逐核读出
   （csa_kernel.h:589-596），AIC 与 AIV 两侧配对一致——"单核对集中"
   的盲探针会破坏配对（死锁风险），已放弃；Fast 核自带静态分派不走
   这些区间。核 0 的全零约定（bN2End=gS1End=s2End=0=全量）记录在案。

## 风险

- ~~Triton tl.dot 小块效率~~（已实证：69µs 上限）
- ~~npugraph 捕获约束~~（已实证：捕获可行，乱序是另一回事）
- 路线 2：AscendC 开发周期与 csrc 构建链的学习成本；官方核的 tiling 机器
  剥离后需重验数值（拟合台现成）

## M3 前置收官 + FlashMLA 官方参照收获（2026-10-29，DeepInfer 开源后）

DeepSeek 2026-09-30 开源了 950 平台的完整稀疏注意力 AscendC 核（FlashMLA
`csrc/ascend_kernels`，含中文深潜文档），克隆于 /mnt/local/hbw-work/DeepInfer。
950 专属指令（SIMD VF/SS buffer/gather2/双 AIV）不可直接移植，但**结构与常量
全部可抄**。收获清单（逐条对我们 M3 设计的冲击）：

**1. 静态分派获官方背书**。FlashMLA launch：`num_ctas = min(total_q,
GRID_SHAPE=32)`，**每 q token 一个 AI Core**，超出的核走持久循环——与我们
"每 token 一核对、静态分派不走 metadata"完全同构。910B3 版：GRID=20
（cube_core_cnt=20，vector=40，split 模式，CANN platform_config 权威值）。

**2. skip-scale 常量与判决逻辑**（kernel_body.h softmax_vf）：
- `RESCALE_THRESHOLD = 6`，比较单位是**未乘 scale 的 logits 差**（阈值
  实际 = 6/sm_scale）
- 双 max 结构：`row_max`（真最大，块块更新）与 `row_max_for_o`（softmax
  缩放基准，**滞后跟随**——Δ=max(new_max−old_for_o) 不超阈就不换）
- 判决取"行间最大 Δ"广播到全行（一行要刷全刷）
- S=exp(p·s−for_o·s) 直接出 bf16 喂 MM2；exp 容忍上溢 e^6≈403

**3. 无效索引技巧**：索引全按 uint32 处理，负数→巨数，只需 `idx < s_kv`
一个比较（decode 取 s_kv=0x7FFFFFFF，即只滤 −1）。P10 语义的官方版。

**4. UB 256KB 施工图**（config.h UnifiedBufferMemoryPlan，整份逐字节预算）：
output_accum [MMA_M_PER_V][512]f32 是最大件；NZ 中转 buffer 多 pad 一行防
bank conflict；`MMA_M = ceil(H_Q,32)` 补到 32 的理由（L0C fractal 高 16×2 +
FixPipe 拷贝怪癖）——我们 16 head 单核无需补，但 L0C/fixpipe 对齐留意。

**5. 屋顶线重算（910B3 版，tools/roofline_910b3.py）——瓶颈定性反转**：
```
T= 6: cube=1.9µs  mem: L2 miss 9.8µs / L2 80% 命中 2.3µs   （kv 3.9MB）
T=24: cube=3.8µs  mem: L2 miss 39µs  / L2 80% 命中 9.4µs   （kv 15.7MB）
```
我们在 910B3（16 head）**访存 bound**——KV gather（640KB/token）是唯一
大件；950 上他们（64 head）算力 bound。优化优先级修正为：
**gather 读效率（MTE2 发射合并、窗口段块拷贝）> 砍机器 > cube 吞吐**。
引擎实际中同请求 6 个 draft token 的 topk 高度重叠 → L2 命中率显著高于
µbench 随机索引，T=6 真实预期 5-8µs + 机器 3-5µs ≈ **8-13µs**（3-5×）。

**6. M3 设计修订（吸收 1+2+5）**：
- 分派：`核 i ← token i mod 20`（T≤20 一核一 token，≤32 两轮），无 metadata
- 主循环：分块 online-softmax（B=64/128 列一块），**砍掉 mm1Res [16,640]
  物化**——P [16,B] 逐块即产即消，UB 只驻 acc [16,512]f32=32KB + 双 max/
  sum + KV 块 buffer，192KB 绰绰有余
- skip-scale 阈值 6/sm_scale 照抄；Δ 判决行间取 max
- 窗口段（W=128 列）：block table 连续时用整块拷贝（128KB/块）替代逐 token
  gather；topk 段逐 token（1KB/个）MTE2
- 两段 MM 仍走高层 matmul::Matmul（SetLocalBuffer 全 UB 常驻，无 GM 往返）

## M3 实作日志（2026-10-29，构建-调试循环实录）

**内核落地**：`op_kernel/arch22/sparse_flash_mla_decode_csa_fast_kernel.h`
（~430 行）：静态分派（token 轮转 20 核对，MIX_AIC_1_2 偶数 AIV 干活）、
5×128 列块 online-softmax（统一公式免 chunk0 分支）、AIC 双 matmul::Matmul
（MM1 B 带转置）、AIC/AIV GM workspace 双缓冲中转、无效列清零+屏蔽。
宿主 gate：arch22+CSA+bf16+TND/PA_BBND+T≤32+形状常量全匹配（W=128/K=512/
块 128/ratio 2/heads 16）→ fastFlag；tiling struct 增 fastParams
（flag/totalQ/numAic + 两个 TCubeTiling），opParaSize 232→648。

**循环实录**（编译 2 轮 + 运行 ~6 轮）：
1. 编译：include 路径（arch22 common）、REGISTER_TILING_DATA_CLASS 注册缺失
   （框架按 XOp 名反查）——2 轮过编译。
2. 安装链三坑（全部与"ninja restat 陈旧产物"同族）：
   a. gen/*.sh 只查文件存在不查opc退出码——陈旧 .o 掩盖真实编译失败
   b. per-op bin/<op>.json（binList/SoC 表）与 binary_info_config.json 整套
      陈旧——`ninja ops_config_ascend910b` 重生成 46 个 json 才齐
   c. 手拷单个 .so 破坏包一致性（"tiling function does not exist"）——必须
      CPack 全树重装
3. 测试环境关键：冒烟必须带 `ASCEND_CUSTOM_OPP_PATH=<vendor>`（vendor 注册）
   + LD_LIBRARY_PATH——否则 aclnn 解析到内置 CANN 算子（ratio=4 拒绝 +
   不认识新核）。此前会话的冒烟跑在 vllm-ascend bootstrap 环境里所以没踩过。
4. gate 未触发（decode 计时=官方 41µs）→ 探针强制 fastFlag=1 → **507014
   同步超时**：fast 路径确认可达，内核死锁/陷阱。
5. 已修：跨核旗标 tag 从 10..17 压到 2..9（官方上限 9）；本地事件改
   FetchEventID 托管 + 用后 Release（防每 token 泄漏耗尽）。仍死锁。
6. 进行中：纯协议模式隔离实验（跳过 matmul/softmax，只走旗标律动）。

**死锁隔离实验梯**（每轮 = 内核重编+打包+安装+冒烟 ≈ 8 分钟）：

| # | 变体 | matmul | 旗标 | 结果 |
|---|---|---|---|---|
| 1 | 全功能（裸旗标 tag10-17） | ✓ | 裸 | 死锁 507014 |
| 2 | 全功能（旗标压 2..9 + FetchEventID 本地事件） | ✓ | 模板 | 死锁 |
| 3 | 纯协议（无 mm 调用，mm.Init 仍在） | Init only | 模板 | 死锁 |
| 4 | 无旗标（AIC 空转 + 跳 mm.Init，AIV 全管线：gather 128×DataCopyPad + 128KB DataCopy + softmax + Finalize） | ✗ | ✗ | **跑通** |
| 5 | 纯协议（无 mm.Init） | ✗ | 模板 | 死锁 |
| 6 | 全功能 + 奇数 AIV 镜像伴舞 | ✓ | 模板 | 判决中 |

**已确证**：AIV 全管线（UB 185KB 布局/gather/128KB 单条 DataCopy/softmax 向量链/
Finalize/本地事件）全部健康；死锁与跨核旗标强绑定。
**主理论**：KERNEL_TYPE_MIX_AIC_1_2 下 mode2 跨核旗标是组同步（1 AIC+2 AIV），
奇数 AIV 提前退出破坏 rendezvous（官方核双 AIV 都全程参与，subblock 分工）。
对策：奇数 AIV 同序"伴舞"全部旗标（#6 在测）；备选 GM 自旋锁替代旗标。
另：AIC 等 AIV 旗标官方证据为 `<2, PIPE_MTE3>`（ComputeMm2:907），AIV 等
AIC 的 FIX 旗标为 `<2, PIPE_FIX>`（csa_block_vector:722）——裸调用默认
mode0/PIPE_S 不可用于跨核。

## M3 会话终局（2026-10-29 晚）

**内核完成度**：`SparseFlashMlaDecodeCsaFast`（容器 `1554b9b09`，源码归档
assets/sparse_flash_mla_decode_csa_fast_kernel.h）——**数值逐位一致（含 NaN
模式，T=6/T=24）**，但性能未过：T=6 快核 65.1µs vs 官方 43.1µs（-51%）。
原因明确：每块 4 次跨核握手 × 5 块 = 20 次串行往返，无流水重叠
（设计里有双缓冲槽位，但 AIV/AIC 循环还是纯串行顺序）。

**突破链**（详见上表实验梯）：
1. 死锁根因 = MIX_AIC_1_2 的 mode2 跨核旗标是**组语义**：AIC+双 AIV 三体，
   AIV→AIC 旗标需两个 AIV 各 set 一次才 fire；奇数 AIV 提前退出 = 死锁；
   单 AIV set + ghost 只 wait = 死锁；ghost 全 set = 数据陈旧错。
2. 正解 = **双 AIV 真工人**（官方同构）：行 0-7/8-15 分工 + 列 64/64 分半
   gather，旗标天然满足组语义（fire=两者到齐=数据就绪）。
3. 数值 bug = mask2d 复用为行移位缓冲跨块污染（另一 AIV 半区读到 −m 残留，
   个别行 den 失效归零）→ 独立 shiftUb 4KB 修复 → 逐位一致。
4. 残留：非确定性 NaN（偶发，与 bench 重播种相关，待追——疑似 ScalarExp
   tmpUb 标量/向量竞争或 sinks 半区读）。

**生产安全态**：gate 已强制 fastFlag=0（10 条形状条件全部显式 break），
所有形状走官方路径 = M2 已验证逐位一致态；引擎已恢复。注：宿主诊断
日志保留（INFO 级）。

**下一轮 M3-2 计划**（性能达标路径，预算回到 10-15µs）：
- 流水展开：AIV 循环重排为 gather(c+1) 先行（在等 MM1(c) 之前），
  AIC 循环重排为 MM1(c+1) 先于 MM2(c)（读已就绪的 KV/P 槽）；
  双缓冲槽位已在位，只动循环顺序 + 旗标时机。
- 追非确定性 NaN（umpire：ScalarExp 通道独立 tmp；sinks 半区
  DataCopy 32B 对齐核对）。
- 达标判据不变：µbench ≥3×（<14µs @T=6）→ 恢复 gate → M4 引擎接线。

## M3-2 会话终局（2026-10-29 深夜）

**v2.1 达成**（容器 `1554b9b09` + 本轮工作树，源码同步 assets/）：
- **幽灵竞争根治**：ScalarExp 的 `SetValue→Exp→GetValue`（标量写→向量读同地址
  无屏障）= v2 时代"非确定 NaN"与漂移单行归零（head 12 换行）的共同根因；
  改 `Duplicate(立即数)→Exp→GetValue` 后 **6 连跑逐位一致（含 NaN 模式）**。
  机理：Duplicate 的标量走向量指令立即数通道，无标量存储。
- **双 token 路径修复**：T>20（每核 2 token）时 RunVector 每次 InitBuffer
  重复分配 UB（v2 95KB×2=190KB 压线侥幸，v2.1 加 mm2 缓冲后 222KB 必炸
  aicore exception）→ 分配挪到 Init() 一次性执行。
- **流水重排**：gather(c+1) 预取移到 softmax(c) 后、独立 mm2 读缓冲、
  掩码重置随预取前移。**全形状（T=6/12/21/24）图内稳定，无死锁无陷阱。**

**性能现状 vs 官方**（NPUGraph 中位）：
```
T= 6: 官方 41.7µs  fast 54.1µs (-30%)   [v2 串行 65.1 → v2.1 54.1]
T=12: 官方 43.0µs  fast 55.9µs (-30%)
T=21: 官方 45.3µs  fast 89.7µs (双 token 路径崩，-98%)
T=24: 官方 60.0µs  fast 91.8µs (-53%)
```

**瓶颈定量**：AIC 串行 10 次 IterateAll（每次固定开销 ~1.5-2µs）≈ 15-20µs
地板 + 每块 4 次跨核握手残差。**过 3× 门槛（<14µs）必须砍 MM 调用次数**。

**v3 教训（3-call 全物化，已放弃本轮）**：N=640 全宽 MM1 后 mm1 内容错位
（诊断被 mm1Ub 就地变换污染未定位根因）+ 向量 count 非 8 倍数陷阱
（树归约 20/10 → aicore exception，40 以下标量化）。两个坑都已记录。

**M3-3 计划**（下轮，达标路径明确）：
1. MM2 L0C 累积：matmul API SetTensorC + Iterate 累加模式（5 次 MM1 +
   1 次 MM2 输出）——MM 调用 10→6，免 per-chunk mm2 GM 往返+acc 累加
2. 若 API 不支持跨调用累积 → 回 3-call 全物化（v3 复活，先修 mm1 链路：
   用独立诊断缓冲直写 GM 而非就地变换区）
3. T>20 双 token：token 级并行改为列块级分核（2 核对/请求，各 320 列，
   GM 归并 lse——FlashMLA 的 split-KV 模式）

**生产**：gate 已 safe-state（fastFlag=0 全形状走官方逐位一致路径），引擎恢复中。

## M3-3 会话终局（2026-10-31，v4 三调用全物化攻坚，暂停落档）

**目标**：MM 调用 10→2（v4 = gather 640 列全物化 → 单次 MM1(16,640,512) →
单趟 softmax → 单次 MM2(16,512,640)），握手 20→4，预算直指 <14µs。

**实验梯（~15 轮，全部入容器 git `e08468f31` message）**：

| # | 变体 | 结果 |
|---|---|---|
| 1 | v4 基线（MultiCore tiling, N=640） | mm1 内容错位（诊断被就地变换污染未定位） |
| 2 | + MatmulApiTiling（单核，替代 MultiCore） | head 2+ 达 bf16 级，head 0/1 仍大错——多核切分论部分成立 |
| 3 | + 固定 64MB 分区（绕开 totalQ 偏移计算） | 未修复——workspace 基址碰撞论排除 |
| 4 | 纯 gather 转储（AIC 空转） | wsKv 前行错且非确定 |
| 5 | + 批间 MTE3→MTE2 屏障（v4c） | 未修复 |

**关键悬案**：diag5 转储自身的屏障用错了事件类型（ev23=MTE2→MTE3 的 id
被用于 MTE3→MTE2 SetFlag）——**gather 可能一直是好的，测量装置坏了**。
下轮第一件事：修正 diag 屏障复核 gather；若 gather 无罪 → AIC 的
MM(N=640) 写/读 wsKv 有框架级问题（mm1 点积与 wsKv 前值重合的巧合
[3.5, -5.06, 6.906] 仍无解释）。

**本轮方法论教训（入长期记忆）**：
- 诊断代码也要过"已固化陷阱"清单（本轮诊断自身踩了标量/向量竞争 ×2、
  事件类型错配 ×1、bf16→bf16 Cast 不支持 ×1）
- workspace 参照必须走块表映射（直接索引的参考会冤枉内核）

**生产**：v2.1 已恢复（官方路径逐位一致），引擎重启中。
**v2.1 仍为最优可达**：全形状稳定、逐位一致、-30%（54 vs 42µs@T=6）。

## M4 引擎接线判决（2026-10-31，负结果落档）

**接线全链路**（全部落地、可复用）：
- `dsa_v41.py` 调用点 → `_smla_fast.py` shim（JIT 包装 aclnnSparseFlashMlaDecode，
  env `VLLM_ASCEND_SMLA_FAST` 门控，**默认 0=关**）；算子 gate 恢复真实形状条件
  （T≤64 覆盖引擎 T≈36），decode 形状自动走 Fast。
- 预检：逐位一致（含 T=36 引擎形状），离线 fast 44µs vs 官方 41µs。

**A/B 判决**（单流 384tok×4 中位，同机同配置只切换 env）：
```
fast(v2.1核):  111.1 tok/s
official:      117.0 tok/s     → fast 慢 5%
```

**归因（修正 P12 早期归因）**：引擎侧 144µs 的大头是 AICPU metadata（每步一次
全层共享，非每层可省）+ launch 机器，替换算子入口不消除它们；内核自身
44 vs 41µs 的劣势直接传导。**奖金只能来自内核真正跑赢 41µs**——即 M3-3
三调用全物化（v4 线，握手 20→4、MM 10→2）——而非绕过引擎机器。

**生产态**：shim 默认关（不设 env 即官方路径）；引擎已按默认恢复。
**复用资产**：M4 接线保持就位——M3-3 内核达标后 `VLLM_ASCEND_SMLA_FAST=1`
一键开启，无需再改代码。

## M3-4 v5 破局（2026-11-02）：v4 悬案定性 + N=320 三调用内核达成

**v4 悬案终结**（diag7/8/9 证据链）：
- 同一二进制连跑两次结果完全一致（构建内确定）；Muls 前的 mm1Ub 就是
  ±0.05 噪声（不是 QK 点积）——rowMax≈0.03 只是对噪声取 max，一切下游
  异常（分组 max、P 缩小、sum 异常）全部由它解释；
- wsMm1 在内核收尾时（t2）仍是噪声 → 非落盘时序问题；
- 结论：**高层 matmul 在本栈（CANN 9.1.0 / 910B3 / 自定义算子链）N=640
  单次调用不可靠**——跨构建漂移、构建内确定。N=128（v2.1）稳定。

**v5 = 2×MM1(N=320) + 1×MM2(K=640)**（MM 调用 10→3，握手 20→5，
gather/wsKv 复用 v4 已证代码）：
- **一次构建即逐位一致，4 连跑全零差异（含 T=36 引擎形状）**
- 计时：T=6 44.1µs vs 官方 42.9µs（-3%）；T=36 63.7 vs 62.9（-1%）→ **打平**

**剩余瓶颈定量**：MM 已从 10 次砍到 3 次仍打平 → 瓶颈不在 MM，在
gather（640 次 DataCopyPad 过 64KB 批缓冲，串行 MTE2）+ 5 次跨核握手。
下一杠杆：v5 流水化（AIV 边 gather 边出，AIC 边算边等）——预期 <35µs。

**状态**：v5 已进容器 git（`8ae4bae05`）+ 归档 assets/；gate 真实条件在位
（引擎 shim 默认关=官方路径，M4 开关随时可换 v5 验收）。
