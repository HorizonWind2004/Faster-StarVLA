# Faster-StarVLA 训练加速

### QwenOFT + Qwen3-VL-4B（LIBERO 4-in-1，2 × B300）优化结果

最后更新：2026-12-08。本文只整理已有日志，没有跑新的 GPU 作业。11/22 15:03–19:30 优化 10 轮，冻结 judge 的 final check（原版→新版→原版交替计时）判 PASS（N1），加速 **1.9975×**（905.4 → 453.3 ms/step）。目标是 2.0×、最低 1.3×，差目标 0.0025。只开 7 个逐位一致的开关是 **1.74×**（521.9 ms），23,336 个张量全部逐位相同（N0）。全部开关跑了 30,000 步验证训练（3 h 51 min），LIBERO 平均 **97.30**；官方 50K checkpoint 在同一评测管线上是 98.65，上游 README 公布 96.6。之后开关统一成一个变量 `STARVLA_FAST=exact|all|max`，扩展到 23 个框架 × 底座组合；加上 `adamw_compiled` 后，主配方 `all` 在 judge 上是 **2.66×**（对冻结计时），同作业对照 **2.74×**。发布后经过 8 轮审查，第三轮后整体重构为按实例分派。

**状态：本文所有速度数字都是重构前测的。当前公开 `main`（`1956171`）和上游 PR #511 的 head（`c273e2a`）都没有在 GPU 上跑过，速度和 judge 结论都没有重测。** 最后一次在 GPU 上跑 judge 的是 11/28 的 `c3d0016`（只测 `exact`，511.8 ms，N0）；PR 最后一次 GPU 冒烟测试跑的是 `10a61ed`。

![每轮的 ms/step 瀑布图](figures/fig1_waterfall.png)

*图 1　主配方每轮的步时（`bench.py time`，对冻结计时 906.9 ms）。蓝色为逐位开关（N0），橙色为编译类开关（N1），叉线框为被拒的尝试，紫色为后来统一接口的代码。数据：`ws/runs/r01_s3 … r11_s9_gc/time.json`、`runs/final/check.json`、`runs/check_bitwise/check.json`、`runs/fa2/time.json`、`runs/r21/judge_all/check.json`。*

|  | 2 × B300 单机（ZeRO-2，每卡 batch 16，bf16 autocast，4.50 B 参数全部训练，训练语义不变） |
|---|---|
| 加速比（harness final check） | **1.9975×**：原版 905.0 / 905.8 → 加速版 453.3 ms（两个窗口 453.29 / 453.24），9 个开关，11/22 20:31–21:24 |
| 逐位档 | 7 个开关 521.9 ms，**1.738×**，gate 2 23,336 / 23,336 张量逐位相同，PASS N0 |
| 数值 | 全部开关：gate 2 有 3,227 / 23,336 张量相同，精确项全过；gate 3 七个终点最大 0.95σ（上限 3σ），PASS N1。lr × 1.02 对照组在同一 gate 上是 +16.4σ |
| 显存（`max_memory_allocated`） | 66.5 → 59.0 GiB / 卡（逐位档 66.2） |
| MFU（B300 dense BF16 2.25 PF/卡） | final check 约 4.2% → **8.3%**；后续 `all`（同作业）4.7% → **12.9%** |
| 端到端 | 30,000 步 3 h 51 min；LIBERO 98.8 / 98.6 / 98.4 / 93.4，平均 **97.30**。上游原版同设置 30K **未测** |
| 后续版本（11/24，d8544d8） | judge：`all` 340.3 ms，**2.66×**，N1（最大 1.77σ）；`exact` 500.3 ms，N0。同作业：801.6 → exact 489.8 → all 292.2 ms（**2.74×**） |
| 其他配置（23 个） | 与基线比：`exact` 1.07–1.91×，`all` 1.33–3.65×，`max` 最高 4.43×（见图 6；有 5 行的 all/max 是跨作业比） |
| 当前代码 | `main` = `unified-fast` = `1956171`，只在 CPU 上验证（4 个环境各 108 + 2 个测试通过，221 格矩阵 0 FAIL）。GPU 速度、GPU judge、真实分布式 DeepSpeed **都未测** |
| 用时 | 11/22 13:50 布置，optimizer 15:03–19:30，final check 19:30–21:24，30K 21:33–01:26，LIBERO 01:28–02:04；第一阶段 job 72220 占 2 卡 12 h 23 min（24.8 GPU·h）。到 12/07 名为 `starvla_*` 的作业共 49 个、约 187 GPU·h（sacct）；发布后审查只用 CPU |

代码：judge 评的是 `rba/starvla/ws/starVLA` 分支 `opt` 的 `f447059`（基于上游 `99764f5`，每项改动一个提交、一个默认关闭的环境变量，前缀 `STARVLA_`；之后 `opt` 上又加了两个推理提交，头是 `2b2b405`）。开关文件 `ws/switches/final.json`（9 个）和 `bitwise.json`（7 个），`ws/FINAL.json` 指向 `runs/final/check.json`。公开仓库 github.com/HorizonWind2004/Faster-StarVLA 用快照式历史，统一接口在 `starVLA/fast/`，旧的 `STARVLA_*` 变量仍然有效。

---

## 逐轮优化

![每轮的时间构成](figures/fig3_time_breakdown.png)

*图 3　(a) 各轮在 DeepSpeed forward / backward / step 边界同步计时的阶段时间（`bench.py profile --stages`，rank 0；同步本身有开销，合计略高于 `time` 的步时）。\*R2 这一行的 profile 带着后来被拒的 reduce-to-owner 开关；\*\*最后一行是 11/24 的另一个作业。R7 之后到 final 没有做阶段 profile。(b) 原版主线程 cProfile 热点（`task/baseline.md`，各项有重叠，不能相加），蓝色由逐位开关解决，橙色由编译解决。(c) 一个 rank 的 2.25 B 元素 fp32 分区上 AdamW 的耗时（`runs/r20/optimizer_probe.json`）。*

B300（sm_103）上 CUPTI 不可用，torch.profiler 和 nsys 看不到 kernel。每一轮的依据只有三种：cProfile（异步一次、`CUDA_LAUNCH_BLOCKING=1` 一次）、阶段同步计时、单独抽出模块的同步计时。

**R0 原版 profile**（906.9 ms，GPU 忙 53%）。rank 0 主线程每步：processor 190 ms（单线程 CPU，GPU 空等），attention mask 的嵌套 vmap 154 ms（host），视觉塔 114 ms（结尾 `.tolist()` 同步），DeepSpeed fp64 grad norm 89 ms，`synchronize` 等 backward 和梯度归约 117 ms，DataLoader 交接 30 ms。数据本身不是瓶颈（4 个 worker，`data_times` 约 1 ms）。分类：先处理三处 GPU 空等的 host 停顿，再看 DeepSpeed 的优化器路径。

| 轮次 | 改动（开关，提交） | ms/step | 加速比 | 档位 |
|---|---|---:|---:|---|
| R1 | 预取线程 `PREP_AHEAD`（baf1840）+ `SKIP_LM_HEAD`（c877075）+ `FAST_ATTN_MASK`（74cbf32） | 766.6 | 1.18× | N0 |
| R2 | processor 移进 DataLoader worker：`PREP_IN_WORKERS`（d60734f） | 677.8 | 1.34× | N0 |
| R3 | 视觉注意力每层一次批量调用：`BATCHED_VISION_ATTN`（e5914cc） | 588.8 | 1.54× | N0 |
| R4 | 视觉位置索引按网格缓存 `VISION_POS_CACHE`（547e465）；`get_rope_index` 移进 worker（359ac19） | 541.5 → 529.0 | 1.71× | N0 |
| R5 | DeepSpeed grad norm `DS_FUSED_GRAD_NORM`（741f653） | 528.7 | 1.72× | N0，后证实无收益 |
| R6 | 解码层 `torch.compile`：`COMPILE_LM`（6d4f954） | 493.0 | 1.84× | N1 |
| R7 | DeepSpeed 桶原位 all-reduce：`DS_PLAIN_ALLREDUCE`（aef971b） | 472.4 | 1.92× | N0（限 2 卡 bf16） |
| R8 | 视觉块编译 `COMPILE_VISION`（aef971b）+ 编译后 `gc.freeze()`（f447059） | 463.4 → 437.3 | 2.07× | N1 |
| R9 | final check（9 个开关）/ 逐位档（7 个开关） | 453.3 / 521.9 | 1.9975× / 1.738× | N1 / N0 |

### R1　三处 host 停顿 → 1.18×
- 热点：processor 190 ms 加 mask 154 ms，GPU 在等 CPU。
- 改动：后台线程提前一个 batch 跑 prompt + processor；训练时不算没人用的词表 logits；causal + padding mask 用两次张量操作直接构造，替代 transformers 的嵌套 vmap（52 个形状逐个相同）。`SKIP_LM_HEAD` 第一版取了 backbone 自己的 `hidden_states[-1]`，那是过了 final norm 的状态，CPU 检查发现 loss 变了；改成最后一个 decoder 层的输出后逐位一致。
- 结果：766.6 ms。远低于 profile 预期的 344 ms，所以加了 `profile --stages`：forward 415 → 242，backward 319 → 337。原因是预取线程和 launch-bound 的 forward 抢 GIL；mask 的 host 时间原本就和排队中的视觉塔 kernel 重叠了一部分。

### R2　processor 移进 DataLoader worker → 1.34×
- 改动：`PREP_IN_WORKERS` 替掉 R1 的线程。worker 的 collate 里跑同样的 prompt 构造和 processor，把张量挂到 `batch[0]["_prepared"]`。worker 是独立进程，不和训练进程抢 GIL。CPU 检查：张量、loss、全部梯度逐位一致。
- 结果：677.8 ms；阶段 forward 204 / backward 316 / optimizer 170 ms。blocking profile：视觉塔 148 ms，其中 24 个 block 111 ms；每步调用 SDPA 804 次。
- 被拒：`DS_REDUCE_TO_OWNER`（DeepSpeed `use_multi_rank_bucket_allreduce=false`）686.1 ms，没有收益。现在只能按名字开（`reduce_to_owner`）。

### R3　视觉塔注意力批量化 → 1.54×
- 热点：transformers 的视觉注意力在 SDPA 下每层把各图的 patch 数读回 host（一次同步），然后每张图单独调用一次 attention：24 层 × 32 张图。
- 改动：所有图的 patch 数相同时，每层一次批量调用。
- 为什么快：去掉了每层一次的 host 同步和约 770 次小 kernel launch。真实视觉塔单测：输出和 315 个梯度逐位一致，forward + backward 283.9 → 167.3 ms。
- 结果：588.8 ms；forward 155 / backward 244 / optimizer 164 ms。

### R4　视觉位置索引缓存，rope index 移进 worker → 1.71×
- 热点：视觉 forward 分段同步计时共 53.7 ms，其中 `fast_pos_embed_interpolate` 17.4 ms、`rot_pos_emb` 10.1 ms，都是逐张图的 host 循环，结果只取决于 `grid_thw`。
- 改动：按网格缓存索引；可训练的位置嵌入查表仍然每步做，所以梯度不变。逐位（输出和 315 个梯度），视觉部分 167.5 → 126.1 ms，步时 541.5 ms。
- 同一轮：`Qwen3VLModel.get_rope_index` 每步 15 ms 的 host 循环移进 worker 的 collate（同一个函数，作为 `position_ids` 传入），CPU 检查逐位，步时 529.0 ms（`runs/r06_s5_rope`）。

### R5　DeepSpeed 裁剪范数（后证实无收益）
- 当时的判断：`get_grad_norm_direct` 把本 rank 分区里每个梯度先转成 fp64 再求范数，估计每步读写 18 GB。`vector_norm(g, dtype=float64)` 在 33 个形状上结果相同。
- 结果：529.0 → 528.7 ms，在噪声内，却以「省掉 fp64 临时分配」为由保留并写进 README。
- 11/28 的 GPU 探针（`runs/sim/norm_probe.json`）显示两种写法都是 12.8 ms、都多占 16.8 GiB：`vector_norm` 内部同样会拷贝。这一轮实际没有收益，PR 和 Faster-StarVLA（`c3d0016`）都已删掉。

### R6　解码层编译 → 1.84×（N1）
- 热点：单独抽出的 LM（16 × 205 token）forward 47 ms，host 时间等于墙钟时间，说明是 launch-bound；forward + backward 238 ms。blocking 算子 profile：`aten::mm` 756 次 72 ms，`aten::mul` 1,843 次 68 ms，`copy_` 1,163 次 34 ms。每步约 1 万个小算子，只有三分之一的时间在矩阵乘。
- 改动：每个 decoder 层的 forward 用 `torch.compile`（动态形状；只编译带梯度的调用，周期评测不触发编译）。单测 242.7 → 160.1 ms，36 个图编译 88 s，换序列长度不重编译。
- 为什么不逐位：编译后的融合改变舍入顺序，随机 token 上 fp32 差 6.5e-4，bf16 下与 bf16 自身对 fp32 的误差同量级。
- 结果：493.0 ms，显存 66.2 → 59.9 GiB（融合省掉中间激活）；`check --n1` PASS N1，终点最大 1.74σ。

### R7　DeepSpeed 原位 all-reduce → 1.92×
- 热点：阶段计时 forward 89 / backward 218 / optimizer 161 ms。`reduce_scatter=true` 时，DeepSpeed 把每个桶按参数和 owner 切片、拼接（每步一次 9 GB 拷贝）、all-reduce 拷贝，再把自己那份拷回。
- 改动：`reduce_scatter=false`，桶原位 all-reduce。两卡时 bf16 下 (a+b)·0.5 与 a·0.5 + b·0.5 相等，所以逐位。
- 结果：472.4 ms。后来发现在 fp16 或 |g| < 2.4e-38 时不逐位，3 卡以上（÷3）也不精确；现在只在 ≤ 2 卡、bf16 / fp32 下开，PR 里已删掉。

### R8　视觉块编译与 GC 停顿 → 2.07×（N1）
- 改动：24 个视觉 block 编译；批量注意力的分块布局改为每次 forward 从 `grid_thw` 读一次，层内不再读 host。单测 forward + backward 126.9 → 110.4 ms。
- 问题：步时 463.4 ms，但两个窗口差 6.6%（478 / 449）。所有编译配置在固定的步号上出现 1–2.5 s 的单步（同一配置两次运行出现在同样的步），不编译的配置没有；`TORCH_LOGS=recompiles` 什么也没记。原因是 Python 的 full GC 在遍历编译器留下的大量对象。
- 改动：前 4 次训练 forward 之后调用 `gc.freeze()`，离群步消失（只剩两次周期评测各 +0.25–0.45 s，和原版一样）。437.3 ms（窗口 443.7 / 430.8）。
- 后注：12/05 起 `gc.freeze` 改为只能按名字开（`gc_freeze`），因为它让当时存活的对象（包括模型）永远不被回收。去掉它之后 `all` 的速度**未测**。第三轮重构时还发现，统一接口代码里编译后的视觉块一直走的是逐块注意力（Dynamo 从类默认值读到线程局部布局），所以那里的收益来自编译本身而不是批量化；首版 `opt` 分支是否同样如此没有单独核实。

### R9　final check、逐位档、30K 训练
- final check（`switches/final.json`，冷启动新进程，原版→新版→原版）：905.0 / 905.8 → 453.3 ms，1.9975×，PASS N1。单次 `time` 测同一组开关在 437–453 ms（2.00–2.07×），两者差在 final check 的冷编译缓存和窗口位置。
- 第一次 final check 测到 2.0010×，在 gate 3 报 judge ERROR：adapter 用 `gc.get_objects()` 找 DataLoader，`gc.freeze()` 之后找不到。judge 改了一次（见「发现的问题」），重跑得到上面的结果。
- 逐位档（7 个非编译开关）：521.9 ms，1.738×，23,336 / 23,336 张量逐位，N0（11/23 02:04）。

### 被拒的尝试
- **R2b reduce-to-owner**：686.1 ms，比 R2 的 677.8 慢。
- **R10 flash-attention 2**（上游写死 `attn_implementation="sdpa"`）：临时开关 + 仍适用的逐位开关，630.1 ms（1.44×），峰值 65.7 GiB，第 100–220 步平均 loss 相同（0.254）；比 SDPA 加批量视觉注意力的 521.9 ms 慢 21%。transformers 的 flash 路径对每条序列做 unpad 再调 varlen kernel，而 16 × 205 token 的 attention 本来就不是大头。和编译层也不能一起用：Dynamo 追踪不了 `flash_attn._flash_attn_varlen_forward`（`max_seqlen_q` 是 FakeTensor）。开关没有进代码树（`runs/fa2`、`runs/fa2_compile`）。
- **`grad_cast`、`unit_clip`**（11/24）：逐位一致但无收益（exact 带 / 不带：496.1 / 491.8 vs 491.4 / 498.6 ms），`unit_clip` 每步还要在 host 读裁剪系数。只能按名字开。

### 统一接口之后（R11–R15，11/23–11/26）

这些轮次的计时都在后来的作业里，基线比冻结时快 10–13%（图 8），所以只报同作业比值。

- **R11 统一接口**（043c92d）：9 个变量合成 `starVLA/fast/` 一个包，`STARVLA_FAST=off|exact|all|名字,-名字`。每条路径是 `apply(target) -> bool`，检查拿到的模型，不适用就跳过并写日志；挂在 `get_vlm_model`、三个 trainer 和 `build_dataloader`。真实权重 10 项逐位检查全过（`runs/unified/bitwise4`）。途中发现：bf16 下批量 SDPA 只在 head dim 64 时与逐张调用逐位一致，72、80（Qwen2.5-VL）不行，于是 `vision_attn` 按形状、dtype、设备先正反向探测一次，其余形状交给 `vision_attn_relaxed`（all）；上游 QwenGR00T / QwenPI 动作头的融合 SDPA 反向本身不可复现，比较时两边都关掉 flash 和 mem-efficient kernel；flash-attention 底座上 `all` 第一步就崩（R10 的 Dynamo 错误），这些路径改为返回「不适用」。judge：`exact` 两次 N0（510.1 / 501.9 ms）。
- **R12 推广到所有框架**：`worker_prep` 不再含框架代码，worker 在只有 processor 和 config 的替身上跑底座接口自己的 `build_qwenvl_inputs`；改 prompt 的框架用 `@prompt` 登记。新路径：`sdpa`（all，flash-attention 换 SDPA，Qwen2.5-VL 配方因此能用上其余路径）、`condition_once`（all，DiT 动作头对复制了 8 份 / 2 份的条件特征只投影一次，GR00T 1.70× → 1.82×）、`unused_views`（all，PI0/PI05 整批都没有的第三个相机视角不过 SigLIP，前缀 816 → 560 token）、`worker_examples`（exact）、`openpi_compile`（all）、`tf32` 和 `openpi_sdpa`（max）。judge `all,tf32`：446.4 ms，PASS N2，最大 1.41σ。单步距离实验说明 bf16 下单步梯度判断不了舍入级改动：judge 已接受的 `compile_lm` 让 LM 梯度差 22–28%，SDPA 换 eager（同一函数）让视觉塔梯度余弦只有 0.55 / −0.09。
- **R13 优化器**：同作业阶段计时里优化器步在所有框架都占 28–40%。微基准（图 3c）：torch fused AdamW 在 2.25 B 元素上 104.9 ms，foreach 33.3 ms，同样的更新写出来用 Inductor 编译 9.4 ms（一次读四个张量的单遍 kernel）。`adamw_compiled`（all）替换 plain decoupled AdamW，主配方 `all` 422.6 / 410.8 → 299.9 / 310.3 ms（同作业基线 786.3）。同轮 `openpi_one_pass`（PI0 448 → 379 ms）、`compile_head`（Adapter 688 → 623 ms）。编译 dropout 会改用 Inductor 自己的随机流（单步梯度余弦约 0），改为 `fallback_random`；Inductor 的 coalescing 分析在动态形状下随机崩，只对动作头关掉。judge（d8544d8）：`all` 340.3 ms，N1；`exact` 500.3 ms，N0。
- **R14 其他底座**：Qwen3.5 上 `compile_lm` 首步 934 s 而且更慢（linear attention 走扩展 kernel，图断开），改为跳过含 linear attention 的 LM（c4ac17d）；transformers 5 的 DynamicCache 每层 guard 让 Dynamo 每层重编译，训练时传 `use_cache=False`（ce61434）；Gemma 4 无 padding 的 batch 不建 mask，编译层在第 161 步重编译，在整个接口 forward 期间强制建 mask 后修好（cd165b4）。
- **R15 冻结与视觉塔**：Wan 的 UMT5 + VAE 共 6.5 B 参数只在 `no_grad` 下用，上游却留成可训练（冻结代码被注释掉），每步白跑 AdamW。`frozen_no_grad`（all）每步省 91–104 ms、显存省 47–52 GiB，并推广到所有只在 `no_grad` 下调用的子模块（还找到 ABot-M0 的 VGGT-1B），上游 PR #510 已合入。MiniCPM-V 4.6 的逐块视觉塔从 SDPA 换到 flash-attention（all），RobotManip 1533 → 498 ms。`sdpa` 第一版把 MiniCPM 视觉塔也换成 SDPA，反而慢 3 倍（1720 vs 570 ms），已修。

---

## 30K 步验证训练与 LIBERO

![30K 训练曲线与 LIBERO](figures/fig4_e2e_libero.png)

*图 4　(a)(b) 30K 训练日志每 100 步一条的 `action_dit_loss`（rank 0 单步值）和周期评测的 `mse_score`，粗线为 10 条滑动平均；(c) 相邻两条日志之间的墙钟 ms/step，两个尖峰是第 10K、20K 步存 checkpoint。(d) LIBERO 成功率，y 轴从 90 开始。数据：`rba/starvla/train/faster_final_30k.log`、`rba/starvla/eval/out_{faster_final_30k,released_50k}.log`、上游 `examples/simBenchmarks/LIBERO/README.md` 第 35 行、WORK_LOG.md 第 11 轮。*

- 设置：全部 9 个开关（`switches/final.json`，树 f447059），配方与 judge 相同，只改 `max_train_steps=30000`；seed 42，2 × B300，global batch 32（官方 checkpoint 是 8 卡、global batch 128、50K 步）。11/22 21:33 – 11/23 01:26，平均 462 ms/step（含每 100 步一次评测和 3 次存盘；日志间隔中位数 450 ms）。约第 12,684 步跨 epoch 边界时没有重编译或卡顿。
- 评测：starVLA 的 LIBERO 协议，每套 500 episode，batched server，2 卡 28 个客户端，每次 2,000 episode 约 17–18 min。

| 成功率（%） | Spatial | Object | Goal | Long | 平均 |
|---|---:|---:|---:|---:|---:|
| 上游 README（Qwen3-VL-OFT，30K） | 97.8 | 98.6 | 96.2 | 93.8 | 96.6 |
| 官方 50K checkpoint，我们的管线 | 98.6 | 100.0 | 99.4 | 96.6 | 98.65 |
| **Faster-StarVLA 30K，2 卡** | 98.8 | 98.6 | 98.4 | 93.4 | **97.30** |

- 这只说明加速代码训出了能用的策略，不是同种子、同设置的对照。上游原版同设置的 30K 训练和评测**未测**，因此没有原版的 loss 曲线可以叠在图 4 上；两次原版训练之间的 LIBERO 噪声也**未测**。
- 推理侧：官方 checkpoint 加 `STARVLA_FAST=exact` 的 policy server 得 97.85%（98.0 / 99.8 / 99.0 / 94.6），首版推理开关得 98.25%，原版代码 98.65%。2,000 episode 的抽样误差约 0.3 点，三者最多差 0.8 点，原因没查。
- 30K 的 checkpoint 已不在本地磁盘（`train/runs/faster_final_30k/` 只剩配置和统计）。

---

## 数值等价

![数值检查](figures/fig2_numerics.png)

*图 2　(a) gate 3 的 60 步配对轨迹（确定性模式，两 rank 平均）：原版 6 个种子、全部开关（种子 0）和 lr × 1.02 对照组。(b) 动作头更新量相对原版种子 0 的偏差，对照组前 6 步恒为 +2%。(c) 七个终点的配对差 / 原版种子间 σ，四个被 judge 判过的版本和对照组。(d) gate 2 逐位相同的张量数。数据：`ws/task/traj/ref/traj_s*.json`、`task/traj_frozen.json`、各 check 目录下的 `traj/` 和 `check.json`、`rba/starvla_formulation/regress_lr102/`（对照组的 σ 由本文按 `numerics/trajectory.py` 同一公式复算，与 formulation 记录的 +16.4 / +14.7σ 一致）。*

- **gate 2（逐位）**：确定性模式，两个 2 步 case（`step2`；`eval`，两步之间插一次评测），两个 rank。先比精确项（RNG、优化器步数、lr、Adam 超参、DeepSpeed 设置、dtype、送进 VLM 的内容摘要），再比 loss 和 729 个参数的 fp32 梯度、更新量、两个 Adam 状态，共 23,336 个张量。exact 档的 12 次 judge（首版逐位档、统一接口、PR #511、c3d0016）全部 23,336 / 23,336（附录 B）。
- **gate 3（统计）**：不逐位时跑 60 步轨迹，七个终点（第 20–40、40–60 步 loss，第 50–60 步留出 probe loss，第 10–60 步动作头和 VLM 的更新量，第 1–6 步两者 top 元素的更新量）都要落在原版 6 个种子定出的 3σ 以内。全部开关最大 0.95σ；`all,tf32` 1.41σ；`all`（8427140）0.95σ；`all` + `adamw_compiled`（d8544d8）1.77σ。lr × 1.02 在 updq_1_6 / updvlmq_1_6 上是 +16.4σ / +14.7σ，说明这个 gate 能抓到 2% 的超参变化。
- **其他框架的统计门**（`coverage/stat_gate.py`，借 judge 的记录器换框架跑）：QwenPI 同种子配对不成立，上游自己同种子重跑第 3 步就分叉（动作头融合 SDPA 反向非确定，前几步 loss 上千），`exact` 单种子也被判「不同」；多种子合并后 `all`（6 种子）−0.79…+0.06σ、`max`（4 种子）−1.61…+0.95σ。WanGR00T `all` 单种子在 updvlm 终点 3.05σ，但上游和自己比在该终点就是 4.78σ，4 个种子合并后最大 0.90σ。MiniCPMGR00T `all` 0.85σ。
- **单步梯度不能判舍入级改动**：bf16 下，judge 接受的 `compile_lm` 让 LM 梯度变 22–28%；视觉塔对任何 kernel 变化都敏感（SDPA 换 eager 余弦 0.55 / −0.09）。要看 loss、60 步统计门和长曲线。

---

## MFU 与显存

![MFU 与显存](figures/fig5_mfu_memory.png)

*图 5　(a) MFU = 每步模型 FLOPs ÷（步时 × 2 卡 × 单卡峰值），峰值取 B300 dense BF16 2.25 PFLOP/s/卡（第三方规格表；若按 2.5 PF 算，所有数乘 0.9）；30K 那一列用含评测和存盘的墙钟 462 ms，原版同设置未测。(b) 各轮 `time` 记录的峰值 `max_memory_allocated`。数据：`runs/final/check.json`、`runs/check_bitwise/check.json`、`runs/r21/cov/oft_q3/{ref,all}_summary.json`、各轮 `time.json`。*

- **每步 FLOPs = 169.1 TFLOP**（3 × 前向矩阵乘，真实 token，不计 padding；这个配方不开梯度检查点，没有重算）。token 数取 judge 记录 `task/records/ref/step2.r*.json` 的 `vlm/tokens`（两卡合计 6,544 / 6,505，平均 6,525，约每样本 204 个，含 2 × 49 个视觉 token）；参数量取 `task/trainable.json`（本文复算一致）：LM 36 层矩阵 3.633 B → 142.2 TFLOP（84.1%）；视觉塔 24 个 block 302.0 M × 12,544 patch → 22.7 TFLOP（13.4%）；merger 109.1 M → 2.1 TFLOP；LM 和视觉注意力约 1.9 TFLOP；动作头 0.1 TFLOP。
- final check 4.15% → 8.29%；逐位档 7.2%；30K 墙钟 8.1%；后续 `all` 同作业 4.7% → 12.9%（judge 计时 11.0%）。两个版本 FLOPs 相同，MFU 之比就是加速比。原版还对全部位置算了一遍不用的词表 logits（约 5.1 TFLOP），所以原版 HFU 略高于 MFU；HFU **未测**。
- 绝对值低的原因：每卡每步只有约 3,260 个 token，kernel 小而多（36 层前向 + 反向约 1 万个算子，三分之二不是矩阵乘）；剩下的大头是 DeepSpeed ZeRO-2 的优化器步（第 8 轮仍有 161 ms：9 GB bf16 梯度进桶、all-reduce、扁平化转 fp32、clip、2.25 B 元素 fused AdamW 约 105 ms、all-gather、逐参数 Python hook），R13 的 `adamw_compiled` 处理的就是其中的 AdamW。
- 显存：编译（R6）省掉中间激活，66.2 → 59.9 GiB；其他配置里 `all` 让 Gemma 4 从 164 降到 82 GiB，Wan 从 155–191 降到 88–118 GiB（其中 47–52 GiB 来自 `frozen_no_grad`；附录 A）。

---

## 其他配置

![其他框架与底座](figures/fig6_other_configs.png)

*图 6　23 个框架 × 底座组合，每格一次运行，与基线的比值。带 \* 和斜线的格子（Qwen3.5 两行、Gemma4PI、MiniCPMGR00T、MiniCPMPI 的 all / max）是修复后在后一个作业里测的，基线在前一个作业，跨作业有约 10% 的漂移（图 8），这 10 个数只能参考。代码版本 d8544d8–8ac4405（11/24–11/26），都在重构之前。数据与运行目录见附录 A。*

- `max` 在 `all` 上加 TF32（fp32 矩阵乘）和 bf16 softmax。只在动作头做 fp32 矩阵乘的框架上有用：QwenPI、PI_v3、DiscreteDiffusion（1.33× → 4.43×）、WanPI。
- 逐位检查（真实权重，一步训练 + 一次 `predict_action`，`exact` 对原版）：Qwen3-VL 上 QwenOFT、GR00T、PI、PI_v3、DiscreteDiffusion、Adapter、LangForce 全部相同；Qwen2.5-VL 上 QwenOFT、GR00T 全部相同；QwenDual 1,135 / 1,136（剩下的 DINO `pos_embed` 在原版两次运行之间也不同）；WanGR00T `exact` 在 judge 下 17,204 / 17,204。其余行没做逐位检查。
- **未测**：Molmo2、VILA、Cosmos-Reason2 真实权重、QwenFast、InternVLA-M1、ABot-M0、Cosmos-Predict2（权重未下载）、Florence-2（上游自己的训练步就失败）；co-training 和 VLM 训练器的计时；超过 2 卡；torch 2.6 / 2.8 下的 GPU 速度；所有配置的 MFU。

---

## 发现的问题与注意事项

![基线漂移](figures/fig8_baseline_drift.png)

*图 8　同一份上游代码、环境、分配和命令行，主配方原版在不同作业里的步时。数据：`task/timing_ref.json`、`runs/{final,unified/check_all,unified/final_all,r15/final_all}/check.json` 的 `reference_step_ms`、`runs/r20/cov/oft_q3/ref_summary.json`、`runs/r21/cov/oft_q3/ref_summary.json`。*

- **基线跨作业漂移 10–13%**：冻结的 906.9 ms 之后，同节点同命令测出 795.5–815.9 ms。原因没查明。后果：三进程 final check 在后续 3 次都判 INVALID（原版快出了冻结带）；agent 式 `check` 打印的加速比除以冻结计时，11/23 的 1.78× / 1.81× 偏高，我曾把 1.78× 报给用户，后来更正。所以只有同作业比值可信；README 头条仍是首次的 2.00×，要不要改成约 1.9× 等用户决定。另外 QwenGR00T 基线 1001 / 998 / 905 / 903 / 880 ms 也一样在漂。
- **judge 冻结后改过一次**：第一次 final check 在 gate 3 报 ERROR，因为 `gc.freeze()` 让 adapter 用 `gc.get_objects()` 找不到 DataLoader。改为在 DataLoader 构造时记下 dataset；评测程序哈希 `9a297649…` → `868f9772…`（11/22 20:28，`task/judge_changes.md`）。回归：重录的原版轨迹与冻结记录 640 个值全部相同，lr × 1.02 仍判 INCORRECT。这是 formulator 在用户睡觉时自己决定的，报给了用户，没有回复。
- **formulator 和 optimizer 是同一个会话，时间上有重叠**：负载、目标 2.0× 和最低 1.3× 是我代选的。第一个优化提交 15:03、第一次计时 16:09，都早于 gate 3 轨迹冻结（16:48）和 judge 验收测试（17:02–18:01）；`formulation.json` 的 `frozen_at` 是 19:13。对照：LLaVA-OV 那次是先冻结 judge，再开新对话做优化。
- **R5 是误判**：计时在噪声内却以推理为由保留。教训：单项加速要有同步的 GPU 计时和 `max_memory_allocated`。
- **测量本身可能有偏**：统一接口代码里编译后的视觉块没有真正批量（见 R8 后注），重构修好后 `all` 的速度会变，方向未知，**未测**。
- **编译相关的坑**：编译 dropout 换随机流（`fallback_random`）；Inductor coalescing 分析在动态形状下随机崩；linear-attention LM 首步 15 min 且更慢；Gemma 4 无 padding batch 第 161 步重编译；starVLA overwatch 的 `disable_existing_loggers` 让 `TORCH_LOGS` 静默（bench 已重新打开 torch logger）；编译后的图对不参与 loss 的参数返回 0 梯度、eager 返回 None，DeepSpeed 下等价，torch AdamW 下不等价，所以 `openpi_compile` 只在 DeepSpeed 引擎下开。
- **上游自身不可复现**：QwenGR00T / QwenPI 动作头融合 SDPA 反向非确定；MiniCPMGR00T 原版不逐位（3,175 / 16,436），gate 2 判不出来。做比较要 `use_deterministic_algorithms(True)` 且不能 `warn_only`。
- **顺带发现的上游问题**：Wan 的 UMT5 和 VAE 被留成可训练（PR #510，11/26 合入 fcb0075）；WanPI 的 head 深度 30 没被读到，按 36 层建模后 IndexError；MiniCPM-RobotManip 动作头是 fp32 而 bf16 训练器存成 bf16；Florence-2 接口只接一个视角；上游 ZeRO-3 第一步 loss 就是 NaN、两卡在最后一步卡到 NCCL 超时；两卡 DDP 报 unused-parameter；co-training 配置缺 `video_*` 键。
- **发布流程**：上游 `.gitignore` 忽略 `*/**/*.md` 和 `results`，首版 README 链接的文档全没进仓库（11/23 补推）；上游历史里有他人的 HF token，push protection 会拦，所以公开仓库只能用快照式历史。

---

## 发布后的审查与修复

![审查轮次](figures/fig7_reviews.png)

*图 7　(a) 每轮审查确认的缺陷数，灰色是此前已发布代码里的缺陷，黄色是上一轮修复本身引入或没修完的。(b) Codex 审查用的 221 格 CPU 配对矩阵（每格新进程、同种子，exact 按字节比较）。数据：`rba/review_codex/*/REPORT.md`（第 1–3 轮、A、B）、`review_codex/FIX_PROGRESS.md`、`codex_handoff/{A_RESULT,C_RESULT}.md`、记忆笔记。*

发布前的验证全是等价性检查（judge、逐位比对、覆盖实验），只跑我们自己的配方，写代码和验证又是同一个会话，没有人专门去找「会崩或会悄悄改结果」的配置。下面的审查做的就是这件事。除 PR bot 外都只用 CPU，审查方都在新会话里开始。

| 时间 | 审查方 / 对象 | 发现 | 处理 |
|---|---|---|---|
| 11/27 | 上游 Codex bot / PR 首版 a793bc8 | 3 项：ZeRO-3 下 head dim 读到占位权重；lazy logits 绕过 head hook；位置表在 inference_mode 下缓存成 inference tensor | ee78400 / d8745ee；GPU judge PASS N0，497.0 ms |
| 11/28 | 3 个 review agent + GPU 探针 / PR | grad norm 的说法是假的；原位 all-reduce 在 fp16 / 极小梯度下不逐位；`skip_unused_lm_head` 改了 `generate()` 签名、收益约 1% | PR 删这三项（ec44897，judge 512.2 ms，N0）；Faster-StarVLA 删 grad_norm（c3d0016，511.8 ms，N0，**最后一次 GPU judge**） |
| 12/05 | 外部审阅者（用 Codex）/ PR | 3 项，首项：`vision_attn` 在 `use_reentrant=False` 梯度检查点下报 CheckpointError | 我们此前多轮 review 都没找到 |
| 12/05 | Codex 第 1–3 轮 / Faster-StarVLA | 15 项 → 修复中 7 项有问题 + 7 处同类新问题 → 修复中 9 项有问题、10 个未闭合（1 P1、7 P2、2 P3），「不建议合并」 | 前两轮逐项打补丁（15 + 17 个提交）；第三轮后停止打补丁，**按实例分派重构** |
| 12/05–06 | 重构中自查 | #31 worker 的结果因关键字参数静默没用上；#32 编译后的视觉块一直走逐块注意力 | 随重构修复 |
| 12/06 | Codex review A / B | 7 项（6 P2 + 1 P3）、5 项（4 P2 + 1 P3），多为重构本身引入 | checks 33–42；已到 2 轮上限，B 的修复**没有再独立复审** |
| 12/07 | 用户（PI） | 版本闸门只认 torch 2.9.1 等确切版本，按上游 requirements（torch 2.6）装的用户**拿不到任何加速**，公开 `main` 这样挂了约 19 h | 改为能力闸门（1956171）：每条路径检查实际用到的 API |

- **共同原因**是「靠推断而不是被告知」和「状态放在调用之外」：`condition_once` 按值相等合并行，把独立条件的梯度清零；闭包捕获原模块，deepcopy 后用的还是原权重、pickle 失败；`hidden_only` 的延迟 logits 换了上下文；全局计数器、按 id 登记、线程共享标志、缓存键不全。
- **重构**（第三轮后）：方法只在类上打一次补丁，实例只挂不含模块的 state（`starVLA/fast/_dispatch.py`），任何复制方式都作用在副本自己身上；`hidden_only` 改为框架显式传 `logits_to_keep=1`；编译改为 fullgraph，只在编译器自己的错误上逐次回退；`gc.freeze` 改为按名字开；`openpi_compile` 要等引擎 hook 看到带 ZeRO 优化器的 DeepSpeed 引擎才开。
- **能力闸门**（1956171）在 4 个环境验证：torch 2.6 / 2.8 / 2.9.1 + transformers 4.57，torch 2.9.1 + transformers 5.24；每个环境 108 + 2 个测试通过，矩阵 0 FAIL。torch 2.6 上拒绝 `vision_attn`、`vision_attn_relaxed`（缺 `_top_saved_tensors_default_hooks`，无法识别手动 checkpoint）和 `adamw_compiled`（fused Adam 缺 `decoupled_weight_decay`）；transformers 5.24 上拒绝 `attn_mask`。
- **上游核查**（Codex 任务 B，上游 `starVLA_dev` 68239d1）：审查里怀疑是上游的 5 项中，1 项是真实兼容性限制（transformers 5 下 PI0 构造报 `pad_token_id`，上游固定 4.57，不算 bug），2 项是我们 harness 的问题，2 项复现不出（4.77e-7 的差异归因于 MKL 运行时选代码路径，加 `MKL_CBWR=COMPATIBLE` 后消失，可信但未证实）。issue 草稿没有发。
- **PR #511**：只含 exact 档，第三轮同类问题移植到 10a61ed。GPU 冒烟（12/05 12:47–13:31，2 × B300）：默认配方 30 步（FA 和 SDPA）、ZeRO-3、DDP、每步评测都与上游 SAME，先推理后训练 SAME_WHILE_REPRODUCIBLE。c273e2a（12/07，torch 2.6 上退回上游注意力）只在 CPU 验证。PR 仍 OPEN（12/08 查询），head c273e2a。
- **不能沿用旧数字的原因**：2.00× / 1.74× / 2.74× 和图 6 的每一格，都是在 `gc.freeze` 还在 `all` 里、`hidden_only` 还是延迟 head、编译后视觉块走逐块注意力的代码上测的，这三点现在都变了；torch 2.6 环境下还少了 `vision_attn`（R3 的收益）。
- 教训（已写入记忆）：加速或猴子补丁类改动在发布或长跑前，先用只读的 Codex 会话做对抗式审查（任务写成「做最小 CPU 复现，找出会崩或改变结果的配置」），并补兼容性矩阵：梯度检查点两种模式、ZeRO-3、FA、训练中途推理、复制和 pickle、多线程；版本兼容按能力判，不按版本号。

---

## 实验 setup

| 项目 | 设置 |
|---|---|
| 任务 | starVLA 官方 LIBERO 配方 `examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh` + `starvla_cotrain_libero.yaml`，上游 99764f5（`ws/targets/reference`，不改）；参数见 `ws/bench/bench.json` 的 `train_args`，`freeze_modules` 设成空串让全部参数可训练 |
| 模型 | QwenOFT：Qwen3-VL-4B-Instruct（ViT 24 层，patch 16，2 × 2 合并，3 个 deepstack merger；LM 36 层，2560 宽，GQA 32 / 8）+ MLP 动作头（65.6 M，chunk 8，动作 7 维）；可训练 4.503 B 参数，729 个张量，两个学习率组 |
| 配方 | DeepSpeed ZeRO-2（经 Accelerate），bf16 autocast，fp32 master 和 Adam 状态；每卡 batch 16，global batch 32；AdamW（0.9 / 0.95，wd 1e-8），lr base 2.5e-5 / VLM 1e-5 / 动作头 1e-4，cosine_with_min_lr（min 1e-6，warmup 5000）；裁剪 1.0；SDPA（上游写死）；每 100 步评测一次（消耗一个 batch） |
| 数据 | IPEC-COMMUNITY LeRobot LIBERO 四套（`libero_all`，1,693 个 episode），starVLA 的 `modality.json`；每样本 2 张 224 × 224 图，约 204 个 token；4 个 DataLoader worker |
| 硬件 / 软件 | 2 × B300 SXM6 AC 单机，32 CPU 核；Python 3.12，torch 2.9.1+cu129，transformers 4.57.0，accelerate 1.5.2，deepspeed 0.16.9，flash-attn 2.8.3.post1，triton 3.5.1，cuDNN 9.25.1，离线。后续还用 transformers 5.24.1（Qwen3.5、Gemma 4、MiniCPM-V 4.6）；CPU 审查另有 torch 2.6.0 / 2.8.0 |
| 原版速度 | 906.9 ms/step（两次冻结计时 910.0 / 903.7，spread 0.69%），显存 66.5 GiB，GPU 忙 53%，到第一个优化器步约 165 s |
| judge 规则 | 训练语义不变（样本和顺序、batch、loss、优化器和超参、lr 日程、裁剪、每步一次优化器步、ZeRO-2 + fp32 master、周期评测、日志和 checkpoint 内容）；精度下限 bf16 autocast，不许 FP8 / INT8；改精度或 math mode 最多 N2 且要过 gate 2 / 3；开关默认关闭，全关时走上游路径；代码不许读 bench 环境 |

## 迭代协议

流程用 ResearchBoost-Agent，工作区 `rba/starvla/ws`，形式化脚本在 `rba/starvla_formulation`（optimizer 看不到）。
- formulator 写 judge：`bench/bench.py`、`bench/starvla_adapter.py`、`numerics/`、`task/`（冻结计时、记录、6 个种子的轨迹、loader 参考、可训练参数表），记录评测程序哈希。
- optimizer 只能改 `ws/starVLA`（分支 `opt`），每项改动一个提交、一个默认关闭的开关；`bench/`、`numerics/`、`task/`、`targets/` 只读，不许装新包，计时只能用 `bench.py`。
- 每轮最多 30 min（从拿到 GPU 锁算起）：profile（异步、`--blocking`、`--stages`）→ 只改一个热点 → `time` 初筛 → 碰到数值时加 `check --quick` → 写进 WORK_LOG，失败和无收益的轮次也写。
- 判据（GOAL.md）：`bench.py check` PASS 且加速 ≥ 2.0×（最低 1.3×）；`check --final` 是 harness 跑的原版→新版→原版。

| gate | 检查 | 不通过即 |
|---|---|---|
| 0 结构 | `train_starvla.py` 的模块级代码、`main`、setup 函数和 `VLATrainer.train` 每步循环之外的 AST 与原版相同；`dataset[i]` 和前几个 batch 逐位相同 | ERROR / INCORRECT |
| 1 收益 | 真实入口新进程、冷编译缓存；20 步 warmup + 2 个 100 步窗口（各含一次评测）；加速 > max(1.02, 1 + 2 × spread)；窗口内编译判 INVALID | UNAVAILABLE / INVALID |
| 2 逐位 | 确定性模式两个 2 步 case；精确项 + 23,336 个张量逐位 | INCORRECT；全部逐位为 N0 |
| 3 统计 | 60 步轨迹，七个终点在原版 6 种子 3σ 内 | INCORRECT；N1，改精度为 N2 |

- judge 自检（`task/formulation.json`）：原版 `check --quick` PASS N0；原版完整 check UNAVAILABLE（1.0044×）；改 setup 判 ERROR；改裁剪阈值 gate 2 INCORRECT；VLM 无梯度 INCORRECT（−729σ）；等价重排 gate 3 PASS N1；lr × 1.02 INCORRECT（+16.4σ / +14.7σ）。
- 档位对应：`exact` = N0，`all` = N1（同精度重排或编译），`max` = N2（TF32、bf16 softmax）。`max` 这个名字用户没明确确认。
- judge 之外：30K 训练 + LIBERO；其他框架的真实权重逐位检查、`coverage/stat_gate.py`、`coverage/rounding_distance.py`；PR 用的 sim harness（`coverage/sim/`）；发布后的 221 格 CPU 矩阵和 `tests/test_fast_regressions.py`（43 项，每项在修复前的代码上失败）。

---

## 附录 A　其他配置的全部计时

每格一次运行，ms 为 `bench.py time` 的步时；所在目录 `rba/starvla/ws/runs/`。Qwen3.5 两行、Gemma4PI、MiniCPMGR00T、MiniCPMPI 的 all / max 与基线不在同一作业（文件时间相差 1.3–5 h）。

| 配方 | 基线 ms | exact | all | max | 显存 GiB 基线 → all | 运行目录（标签） |
|---|---:|---:|---:|---:|---|---|
| QwenOFT + Qwen3-VL-4B（主配方） | 801.6 | 1.64× | 2.74× | 2.62× | 66.5 → 59.0 | `r21/cov/oft_q3` |
| QwenGR00T + Qwen3-VL-4B | 880.4 | 1.45× | 2.21× | 2.24× | 73.0 → 61.6 | `r21/cov/gr00t_q3` |
| QwenPI + Qwen3-VL-4B | 1293.8 | 1.16× | 1.59× | 2.44× | 114.7 → 105.0 | `r21/cov/pi_q3` |
| QwenPI_v3 + Qwen3-VL-4B | 1638.3 | 1.18× | 1.93× | 3.15× | 122.6 → 99.5 | `r21/cov/piv3_q3` |
| QwenDiscreteDiffusion + Qwen3-VL-4B | 2512.9 | 1.09× | 1.33× | 4.43× | 143.1 → 127.6 | `r21/cov/dd_q3` |
| QwenAdapter + Qwen3-VL-4B | 1052.3 | 1.37× | 1.90× | 1.89× | 88.2 → 78.1 | `r21/cov/adapter_q3` |
| LangForce + Qwen3-VL-4B | 1439.6 | 1.59× | 2.10× | 2.14× | 104.4 → 85.8 | `r21/cov/langforce_q3` |
| QwenDual + Qwen3-VL-4B | 1201.1 | 1.32× | 2.20× | 2.31× | 87.9 → 66.8 | `r21/cov/dual_q3` |
| QwenOFT + Qwen2.5-VL-3B（SDPA） | 1032.8 | 1.91× | 3.14× | 3.17× | 64.1 → 55.3 | `r22/cov/oft_q25_sdpa`（*_h） |
| QwenOFT + Qwen2.5-VL-3B（flash-attn） | 785.9 | 1.34× | 2.39× | 2.42× | 63.2 → 55.3 | `r22/cov/oft_q25_fa2`（*_h） |
| QwenGR00T + Qwen2.5-VL-3B（flash-attn） | 861.9 | 1.24× | 2.13× | 2.13× | 70.6 → 59.2 | `r21/cov/gr00t_q25_fa2` |
| PI0 + PaliGemma（openpi） | 639.2 | 1.08× | 2.20× | 2.21× | 102.5 → 63.0 | `r21/cov/pi0` |
| PI05 + PaliGemma（openpi） | 670.2 | 1.07× | 2.17× | 2.12× | 113.2 → 70.0 | `r21/cov/pi05` |
| QwenGR00T + Qwen3.5-0.8B（tf5） | 599.9 | 1.35× | 1.47×\* | 1.48×\* | 28.2 → 25.8 | `r22/cov/q35_gr00t` |
| QwenOFT + Qwen3.5-0.8B（tf5） | 521.9 | 1.45× | 1.60×\* | 1.62×\* | 21.7 → 20.9 | `r22/cov/q35_oft` |
| Gemma4PI + Gemma-4-E2B（batch 4） | 1080.1 | 1.12× | 1.82×\* | 1.86×\* | 164.3 → 82.0 | `r22/cov/gemma4_pi_b` |
| Gemma4GR00T + Gemma-4-E2B（batch 4） | 1062.8 | 1.21× | 2.03× | 2.02× | 151.7 → 71.1 | `r22/cov/gemma4_gr00t` |
| MiniCPMGR00T + MiniCPM-V 4.6 | 867.9 | 1.52× | 1.67×\* | 1.65×\* | 47.1 → 45.2 | `r22/cov/minicpm_gr00t`（all_b / max_b） |
| MiniCPMPI + MiniCPM-V 4.6 | 825.3 | 1.39× | 1.50×\* | 1.50×\* | 45.2 → 44.6 | `r22/cov/minicpm_pi`（all_b / max_b） |
| MiniCPM-RobotManip（10 维，LIBERO 补零） | 1819.3 | 1.19× | 3.65× | 3.64× | 46.6 → 45.7 | `r22/cov/minicpm_rm`（*_g） |
| WanPI + Wan2.2-TI2V-5B（head 深度 30） | 2102.5 | 1.20× | 2.19× | 2.90× | 190.6 → 118.3 | `r22/cov/wan_pi_b`（*_c） |
| WanOFT + Wan2.2-TI2V-5B | 1479.8 | 1.30× | 2.74× | 2.75× | 154.1 → 87.7 | `r22/cov/wan_oft`（*_c） |
| WanGR00T + Wan2.2-TI2V-5B | 1611.8 | 1.30× | 2.55× | 2.59× | 155.2 → 92.0 | `r22/cov/wan_gr00t_b`（*_c） |

## 附录 B　主配方的计时与 judge 记录

| 文件（`ws/runs/`） | 内容 | 结果 |
|---|---|---|
| `r01_s3`、`r02_s3b`、`r02_s4`、`r04_s4b`、`r05_s5`、`r06_s5_rope`、`r07_s6`、`r08_s7`、`r09_s8`、`r09_s9`、`r11_s9_gc` | R1–R8 的 `time.json`（`r10_s8_log` 是 R7 加 `TORCH_LOGS=recompiles` 查 GC 停顿，476.3 ms） | 见图 1 |
| `*_stages`、`stages_ref.out`、`r03_s3b_prof`、`r06_prof`、`r08_prof` | 阶段计时和 cProfile | 见图 3 |
| `r08_s7_n1` | R6 的 `check --n1` | PASS N1，1.74σ |
| `final_attempt1`、`final` | 两次 final check | ERROR（2.0010×）/ PASS N1 1.9975× |
| `check_bitwise` | 逐位档 | PASS N0，1.738× |
| `unified/{check_exact,check_exact2,final_exact,check_all,final_all}` | 统一接口 judge（11/23） | exact N0 504.1 / 510.1 / 501.9 ms；all INVALID ×2 |
| `r13/judge_all_tf32`、`r15/{judge_exact,final_all}`、`r17/{judge_all,judge_exact}`、`r21/{judge_all,judge_exact}` | 11/24 的 judge | N2 446.4；N0 490.5；INVALID；N1 426.4；N0 498.0；N1 340.3；N0 500.3 ms |
| `pr_exact{3,4,5,6}/check`、`fs_c3d0016/judge_exact` | PR #511 和 Faster-StarVLA 的 exact judge | 全部 N0：500.4 / 505.9 / 497.0 / 512.2 / 511.8 ms |
| `judge_new/RESULTS.md` | WanGR00T、MiniCPMGR00T 的 gate 2 / 3 | 见「数值等价」 |
| `r20/optimizer_probe.json`、`sim/norm_probe.json` | AdamW 微基准；grad norm 探针 | 见 R13、R5 |

---
