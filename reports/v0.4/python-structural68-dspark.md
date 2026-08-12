# Python structural68 接入 K3-DSpark

## English summary

K3-DSpark is integrated as an explicit, default-off option in the existing
Python structural68 path. The structural68 target remains the final authority
for every emitted token. The 8- and 64-token P0/P1 comparisons passed token-ID
exactness, while the 32-token internal audit/replay-oracle gate passed. Across
three qualified 64-token pairs on the
[published fixed math prompt](../../evaluation/prompts/math-short.prompt.txt),
P1 improved decode throughput over P0 by **12.6%–17.8%**.

This result is exact only relative to structural68 P0, not equivalent to the
Full93 model, and it is not a universal speedup claim across prompts. The path
remains disabled by default. Reproduce the performance result with the release
runner, or set `K3_SPEC_AUDIT=0` explicitly for a manual run; the runtime's
conservative `auto` mode enables diagnostic auditing when speculative decoding
is active and therefore lowers measured performance.

## 结论

K3-DSpark 已接入现有 Python structural68 推理路径，形成同一程序内可开关的
P0/P1 对照。正式配对运行中，P1 的 64 个输出 Token ID 与 P0 逐位一致；在一个固定
短提示的三次合格配对中，解码吞吐提升范围为 **12.6%–17.8%**。

该能力作为**正式但默认关闭**的可选路径进入仓库：现有 structural68 仍是默认运行档，
只有显式配置 DSpark、通过模型与资源检查后才启用。这里的“精确”只表示相对于同提示、
同参数的 structural68 P0 逐 Token 一致，不表示 structural68 等价于完整 93 层模型。

机器可读结果见
[`python-structural68-dspark-results.json`](python-structural68-dspark-results.json)，
运行环境见 [`environment.json`](environment.json)。原始 events、guard、stdout/stderr、
内部诊断样本保存在 Git 忽略的本地证据目录，不随仓库发布。正式性能
提示词已单独公开在
[`evaluation/prompts/math-short.prompt.txt`](../../evaluation/prompts/math-short.prompt.txt)。

## P0 与 P1

| 实验臂 | target 程序 | 运行档 | DSpark | 用途 |
|---|---|---|---|---|
| P0 | Python `kimi_run.py` | structural68 + row-INT8 | 关闭 | 现有成熟基线 |
| P1 | 同一 Python `kimi_run.py` | structural68 + row-INT8 | 显式开启 | 测量 DSpark 的净增益 |

两臂使用相同提示、thinking chat 模板、greedy target、Top-16、68 层 mask、
`MemoryMax=100G`、`MemorySwapMax=0` 和同一 CUDA MoE 路径。P1 额外加载固定
revision `cf6b8244620e7ea4b0651d214f28e89eac75bed6` 的
`Inferact/Kimi-K3-DSpark`，从 target 物理层 `2,23,47,71,89` 获取 BF16 hidden
rows，并由 structural68 target 认证每个候选 Token。
正式配对脚本固定使用 `K3_DSPARK_TARGET_COMMIT=row-exact-T`、
`K3_ROW_EXACT_T=1`、`K3_KDA_RECURRENT_T=1` 与 `K3_SPEC_AUDIT=0`。手工开启
DSpark 时，运行时默认的 `K3_SPEC_AUDIT=auto` 会同时开启诊断审计，因此不能
与本报告的性能数字直接对比。

## 关键实现

1. **target 是唯一裁判**：Native DSpark 只提出候选，Python target 验证后才输出；
   未通过验证的候选不会改变最终 Token 序列。
2. **按真实 68 层状态集合审计**：KDA、MLA、ShortConv 的 snapshot、verify、rollback
   和 cache audit 使用实际 active roster，不再错误要求被裁掉的 25 层提供状态。
3. **回放捕获不可变**：事务边界捕获的数据脱离后续原位更新，避免“记录正确、使用时已被
   改写”的隐蔽状态污染。
4. **row-exact-T 重建**：宽验证完成候选决策后，只提交已接受前缀，并按 T=1 数值语义重建
   KDA、MLA、ShortConv 与 AttnRes 状态；完全接受、部分接受、完全拒绝和 EOS 均由
   fail-closed 契约覆盖。
5. **Native admission 回传**：Python 消费 Native 的继续/停止提议决策；桥接、状态或资源
   条件不满足时立即停止 DSpark，回到 target-only 路径。

## 正式配对结果

三组均为同一 64-Token 短提示；A/C 采用 P0→P1，B 采用 P1→P0，以降低运行顺序和缓存
热度的单向偏差。三组的 DSpark 接受数均为 43/83，且
`runtime_disables=0`、`state_failures=0`、`proposal_aborts=0`。

| 配对 | 顺序 | P0 TPS | P1 TPS | 解码吞吐变化 | 模型总耗时变化 | 读取近似量变化 |
|---|---|---:|---:|---:|---:|---:|
| A | P0→P1 | 0.097317 | 0.113492 | +16.62% | -10.11% | -41.61% |
| B | P1→P0 | 0.096671 | 0.113852 | +17.77% | -10.36% | -41.28% |
| C | P0→P1 | 0.096683 | 0.108851 | +12.59% | -7.69% | -39.07% |

因此本报告只给出 **12.6%–17.8%** 的实测范围，不用三次中位数包装成更高精度的
稳定结论。`decode_physical_read_bytes` 是 Linux 进程级读取近似量，不是块设备真实字节。

## 正确性与资源资格门

- 8、64 Token 通过 structural68 P0/P1 Token ID 精确性门；
- 32 Token 通过内部 audit/replay-oracle 精确性门；
- 正式性能样本为 64/64 Token，诊断 audit、oracle、value trace 均关闭；
- structural68 为 68 个 active、25 个 skipped physical layers；
- CUDA MoE 生效且同步 fallback 为 0；
- cgroup 和进程 swap 为 0，`MemorySwapMax=0`；
- P1 的 bridge/state/proposal-abort failure 为 0；
- 任一 Token、状态、资源或后端条件不满足即拒绝性能资格。

## 适用边界

这三次运行只证明：在当前 GB10 环境、固定 structural68 配置和该短提示轨迹上，P1 保持
相对于 P0 的逐 Token 一致，并取得上述吞吐范围。它不是 Full93 质量等价证明，也不是对
任意提示、并发、长上下文或服务负载的普遍加速承诺。DSpark checkpoint 与权重不在仓库内，
使用者需按 [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) 自行取得并遵守许可。

## 发布决策

- 保留 P0 为默认；P1 仅显式启用；
- 合入 active-roster、不可变 capture、row-exact-T、Native bridge 和资格门；
- 正式说明只引用通过资格门的配对数据；
- 后续扩大提示覆盖、重复次数和服务态测量后，再评估是否允许自动准入或默认开启。
