<h1 align="center">Kimi K3 自适应 MoE 推理</h1>

<p align="center"><strong>面向超内存模型的专家流式、可逆运行档与可复现实证</strong></p>

<p align="center">
  <a href="README.md"><img alt="简体中文（当前）" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-1f6feb?style=flat"></a>
  <a href="README.en.md"><img alt="English README" src="https://img.shields.io/badge/English-README-57606a?style=flat"></a>
</p>

<p align="center">
  <img alt="Kimi K3 checkpoint c5d1dd4" src="https://img.shields.io/badge/Kimi_K3-c5d1dd4-24292f?style=flat-square">
  <img alt="当前实测参考：NVIDIA GB10×1" src="https://img.shields.io/badge/%E5%BD%93%E5%89%8D%E5%AE%9E%E6%B5%8B%E5%8F%82%E8%80%83-1x_NVIDIA_GB10-76b900?style=flat-square">
  <img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square">
  <img alt="PyTorch 2.11.0 plus cu130" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c?style=flat-square">
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-57606a?style=flat-square"></a>
</p>

<p align="center"><strong>2.78T 参数</strong> · 93 层 · 896+2 专家 · Top-16 路由</p>

---

本项目面向 Kimi K3 这类权重规模远大于设备内存的超大规模 MoE 模型，公开按路由的专家流式、可逆运行档与可复现实证。**核心方法不以单一机型为项目边界**；当前公开实现与实测基于 NVIDIA GB10 与 CUDA，首个完成端到端实测的参考平台是一台配备 128 GB 统一内存的 GB10 设备，在其上这款 **2.78T 参数、每 Token 激活 104.2B** 的模型执行完整 93 层路径，保留 896 个路由专家、2 个共享专家与 Top-16 路由。

约 1.56 TB 的权重是设备内存的十倍以上，因此推理不是“把模型装进显存”，而是在统一内存与 NVMe 之间做**按路由的超内存专家流式推理**。本仓库公开实现方式、验证状态、实测对比与回退边界；下一阶段将面向 H200、H20 及更多国内外计算平台扩展验证。

## 技术亮点与特色机制

### 1. 按路由的超内存专家流式

根据每个 Token 的路由结果，从 NVMe 读取所需专家，并流水衔接存储读取、内存传输与计算。

- **当前状态**：约 1.56 TB 权重在 128 GB 统一内存设备上完成端到端运行，93 层完整档保留 896+2 专家与 Top-16 路由。

### 2. 93 层完整档与 68 层裁剪档

93 层完整档和 68 层裁剪档共用同一份模型权重，运行时切换且不删除权重；68 层裁剪档属于近似运行档。

- **当前状态**：两档合计 36 次单流运行均已实测；68 层的层掩码由算术自证——活跃层调用数 = 68 × 输出 Token 数，24 次逐题闭合。

### 3. 共享专家常驻

让每层都会使用的共享专家保持在内存中，减少重复读取。

- **当前状态**：[完整结构路径的组件级实测](overlays/deltafin-exact/tools/baselines/full93-shared-resident-ROUND_SUMMARY.md)已通过短输出逐 Token 一致性检查，并将继续扩展质量验证。

### 4. 固定等长四路逐行一致批处理

四个请求共享主干和专家读取，同时逐行核对各自单请求输出。

- **当前状态**：[三次确认运行](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md)均通过 4/4 行逐 Token 一致性与资源门，已冻结为面向固定等长批量任务的可复验路径。

### 5. structural68 + K3-DSpark 精确投机解码

DSpark 先提出候选 Token，structural68 负责最终验证；未通过验证的候选
不会输出。

- 8 和 64 Token 对照中，开启与关闭 DSpark 的输出 Token ID 逐位一致；
  32 Token 内部 audit/replay-oracle 门也已通过。
- 在[公开的固定数学提示](evaluation/prompts/math-short.prompt.txt)、64 Token 输出和
  三次合格配对中，解码吞吐提升 **12.6%–17.8%**。
- 该路径默认关闭。复现性能请使用发布脚本；手工运行需显式设置
  `K3_SPEC_AUDIT=0`，否则诊断审计会降低测得速度。

上述一致性相对于 structural68 基线，不代表与 Full93 等价；性能区间也不
外推到任意提示。详细范围与限制见
[v0.4 技术报告](reports/v0.4/python-structural68-dspark.md)。

## 技术对标与实测提升

**93 层完整档 → 68 层裁剪档**，同机、同权重、统一协议 v2。两种统计口径并列：

| 统计口径 | 样本 | 解码吞吐 | 首 Token 延迟 | 进程级存储读取代理/Token |
|---|---|---:|---:|---:|
| 分档中位数之比 | 12 + 24 次单流运行 | +37.2% | -27.8% | -31.2% |
| 同题配对变化中位数 | 两档都回答过的 12 个请求 | **+37.33%**（12/12 更高） | **-29.95%**（12/12 更低） | **-30.81%**（11/12 更低） |

两行是两种统计方式，不是同一数字的两次表述：上行分别取两档各自的中位数再相比，下行只在两档都回答过的同一批请求上逐题配对后取变化中位数。

此外，**68 层裁剪档固定等长四路对标其单请求路径**：聚合吞吐提升 103.5%，进程级存储读取代理/Token 下降 57.9%；对应的单请求吞吐约下降 49%，即每 Token 延迟接近翻倍。共享专家常驻的组件级对标属于官方机制落地结果，见下节。

> 验证范围：本节数据均来自当前 GB10 参考环境的同环境测试。

## 与官方 K3 报告机制的对照

Kimi K3 官方技术报告涉及的相关机制已按本地验证状态逐项映射：已实测方向给出结果与取舍，尚未实测方向列入后续计划。

| 官方机制 | 本地验证状态 | 结论 |
|---|---|---|
| 共享专家重叠 | 在约 11.324 GiB 常驻内存投入下，常驻档解码吞吐 +10.27%，进程级存储读取代理/Token -17.31%，预加载等待 -36.15%；旁路流重叠中性偏负 | 采纳常驻，否决重叠 |
| FlashKDA 分块 Prefill | T=32/128/512 微基准加速 41.85×/78.10×/101.45×，但输出与当前 FP32 递推不一致 | 否决进入精确路径，保留为长上下文候选 |
| WarpDecode Token 中心 MXFP4 | 逐位一致性门全部通过，但 warp8 实测仅 1.045× | 停在布局转换之前，不生成 1.45 TB 离线重排副本 |
| KDA 感知前缀缓存 | 单前缀 93 层验证约 1.57×，TTFT 约 -36% | 扩展到多前缀、稀疏检查点与服务化缓存 |
| Latent 路由 / AttnRes 融合 | 尚未本地实测 | 排在 WarpDecode 之后；累计端到端估计低于 5% 即停 |
| EAGLE-3 / MTP draft | 官方检查点 `num_nextn_predict_layers=0`，无官方配套 draft 权重；社区 K3-DSpark 已作为独立外部 checkpoint 接入 structural68 | 官方 MTP 仍阻塞；社区 DSpark 作为默认关闭的精确投机路径单独报告 |
| MXFP8 激活 | 与当前 FP32 精确合同冲突 | 仅进入近似分支 |

完整对照与判定依据见 [官方报告优化映射](overlays/deltafin-exact/tools/baselines/k3-official-report-optimization-map.md)。

## 平台与硬件适配

1. **不以单一机型为边界**：按路由的专家流式、可逆运行档与资源门协议约束的是权重供给路径与正确性验证方式，可在不同内存层次与互联结构上重新参数化；当前公开实现基于 CUDA，迁移到其他加速器需要相应的算子适配。
2. **首个实测参考**：本次在一台 NVIDIA DGX Spark（GB10×1，128 GB 统一内存）上完成完整部署、调优和端到端测量；它是首个实测参考平台，不是项目边界。
3. **平台拓展方向**：项目将逐步面向 NVIDIA H200、H20、更多 NVIDIA GPU 及国产 GPU/NPU 平台推进适配与验证，并沿用统一的环境、正确性、性能和资源评估体系。
4. **国产计算环境适配**：本项目欢迎提供国产 GPU/NPU 计算环境，也欢迎国产算力厂商、系统软件团队和社区贡献者提交议题（Issue）或代码合并请求（PR），共同开展算子适配与优化验证。

## 详细协议与补充证据

### 1. 单流基线与资源门

以下为统一协议 v2 下的 **36 次单流运行汇总**。

| 配置 | 有效运行 | TTFT 中位 | decode 中位 | 进程级存储读取代理/Token 中位 |
|---|---:|---:|---:|---:|
| 93 层完整档（896+2 专家，Top-16） | 12 | 212.7 s | 0.0699 token/s | 71.3 GiB |
| 68 层裁剪档 | 24 | 153.5 s | 0.0959 token/s | 49.0 GiB |

- 36 次运行**资源门全部通过**，cgroup 与进程 swap 全程为 0，CUDA MoE 同步回退为 0。
- 内存硬上限 100 GiB（`MemoryMax=100G`、`MemorySwapMax=0`），峰值未触发 OOM。
- 两档每输出 Token 的进程级存储读取代理中位分别为 71.3 GiB 和 49.0 GiB；结合专家取数等待，专家权重供给与 I/O 路径仍是最有价值的吞吐优化抓手。

68 层裁剪档的运行时层掩码由算术自证：活跃层调用数 = 68 × 输出 Token 数，24 次运行逐题闭合。

### 2. 运行档选择

93 层完整档用作结构参考；68 层裁剪档面向高效运行与部署探索，并需显式启用。

在独立层数筛选协议中，裁到 84 层带来约 +9.91%，裁到 68 层提升至 **+35.75%、进程级存储读取代理/Token -31.23%**。随后，单流 68↔66 三配对的解码吞吐中位增益为 3.27%；另一套固定四路 [B4 近似探索](overlays/deltafin-pruning/tools/baselines/max-throughput-66-b4-ROUND_SUMMARY.md#result)为 2.34%。两者协议不同，且均未通过 5% 晋级门，因此保留 68 层裁剪档作为当前平衡点。同题配对结果见上文「技术对标与实测提升」。

cgroup 内存峰值的触顶情况也不同：93 层完整档的 12 次运行全部触及 100 GiB 上限；68 层裁剪档的 24 次中 18 次触及，最低为 87.4 GiB。

### 3. 固定等长四路批处理

公开冻结路径采用 68 层裁剪档、固定等长四路和短输出协议。四个请求共享同一次权重读取，进程级存储读取代理/Token 从 58.5 GB 降至 24.6 GB；每轮 4/4 行均与各自 68 层裁剪档单流参考输出逐 Token 一致。这里的逐行一致性以 68 层裁剪档为参考，相对 93 层完整档仍属于近似运行档；其单请求延迟代价使该路径定位于批量任务而非交互聊天。

该路径已完成三次有效确认运行，聚合吞吐范围为 0.192–0.214 token/s；两次轮换结果较未轮换结果低约 9–10%，该离散度作为公开区间保留。完整合同与复验记录见 [冻结摘要](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md)与[逐行一致性摘要](overlays/deltafin-pruning/tools/baselines/b4-row-exact-batched-ROUND_SUMMARY.md)。

### 4. structural68 + K3-DSpark

P0 是现有 Python structural68 row-INT8 路径；P1 是同一 target 显式开启
Native K3-DSpark。DSpark 只提出候选，structural68 target 是唯一可以输出 Token
的裁判。

8 和 64 Token 通过 P0/P1 Token ID 一致性门，32 Token 通过内部
audit/replay-oracle 门。在一个[公开固定提示](evaluation/prompts/math-short.prompt.txt)
的三次合格 64-Token 配对中，P1 与 P0 逐 Token 一致，解码吞吐提升
**12.6%–17.8%**。复现该数字时需使用发布脚本，或显式设置
`K3_SPEC_AUDIT=0`。这是相对 structural68 的精确性，不是 Full93 质量等价，
也不是对任意提示的普遍加速承诺。
详见 [v0.4 报告](reports/v0.4/python-structural68-dspark.md)。

## 质量验证

当前质量核查基于 GB10 参考环境，采用面向日常问答的短题抽查。

完整 93 层路径在当前同题抽查中完成逐题核对，与官方云端回答的核心结论总体一致，表明本地推理链路在当前验证范围内保持了稳定质量。

68 层裁剪档在当前日常短问答抽查中展现出良好的可用潜力，主要观察是回答更充分、更长：同题输出中位数由完整档的 53 个 Token 增至 119 个 Token，后续将继续优化表达收敛。

本版不公开质量评测素材与逐题结果；公开可复现的质量评测列为后续工作。

## 模型版本

- **模型检查点**：Moonshot AI 官方 [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3/tree/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **版本修订**：[`c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721`](https://huggingface.co/moonshotai/Kimi-K3/commit/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **权重形式**：96 个 Safetensors 分片（约 1.56 TB）；路由专家保持官方 MXFP4 表示，常驻主干在本地运行时转为 packed INT8。
- **运行档**：68 层裁剪档是运行时配置，不是独立模型检查点或微调模型。

## 当前参考环境与环境锁

以下为当前 GB10 参考环境；93 层完整档与 68 层裁剪档使用同一套环境锁：

| 组件 | 实际版本 |
|---|---|
| 系统 | Ubuntu 24.04.4 LTS · Linux 6.17.0-1029-nvidia · aarch64 |
| 加速器 | NVIDIA GB10 ×1 · Compute Capability 12.1 · 128 GB 统一内存 |
| NVIDIA 栈 | Driver 580.173.02 · CUDA Toolkit 13.0.3 · NVCC 13.0.88 |
| Python 栈 | CPython 3.12.3 · PyTorch 2.11.0+cu130 · cuDNN 9.19.0 |
| 编译链 | GCC/G++ 13.3.0 · glibc 2.39 · CUDA 目标 `sm_121` + portable `sm_75` |

关键依赖版本、SOABI、CUDA 运行时和源码树哈希均固定在 [`environment-lock.json`](environment-lock.json)。用 `DELTAFIN_PYTHON` 指向目标虚拟环境后执行离线只读校验：

```bash
"$DELTAFIN_PYTHON" tools/verify_environment.py
```

## 模型结构与优化约束

Kimi K3 官方配置中，MoE 的 latent 维度 `routed_expert_hidden_size` 为 `3584`，恰为隐藏维度 `7168` 的一半，而单个专家的中间维度 `moe_intermediate_size` 为 `3072`：模型先降到一半维度，再在低维空间使用更大的专家池，`896 选 16` 的稀疏度仍是 `1/56`。因此专家数翻倍不等于存在可以免费砍掉的冗余——这一点约束了裁剪路线的预期收益。

## 后续工作与预期提升空间

下表给出各方向的**已实测依据**与**预期空间**。尚未实测的方向只给方法与判据，不给数字。

| 方向 | 已实测依据 | 预期空间与技术手段 |
|---|---|---|
| 专家供给与读取复用 | 共享专家常驻与固定四路共享读取均已实测正收益；后者把进程级存储读取代理/Token 压到 24.6 GB | 单流侧读取代理/Token 仍在 49.0–71.3 GiB 量级，批处理已证明同一份权重可被多请求摊薄；继续推进专家预取与读取-计算流水 |
| KDA 状态与长上下文 | 单前缀前缀缓存已实测正收益（见上节对照表） | 扩展到多前缀、稀疏轮次检查点、只读快照与多会话 LRU，并继续评估 FlashKDA |
| 动态批处理 | 固定等长四路聚合吞吐 +103.5% | 评估该收益在不等长请求、动态加入与独立结束场景中能保留多少 |
| 多 Token 生成 | 官方检查点无 MTP draft 权重；社区 K3-DSpark 已在 structural68 上通过 8/32/64 精确性门并完成三次合格配对 | 扩大提示、长上下文和服务态覆盖；官方 MTP/EAGLE-3 在具备兼容权重后单独评估 |
| 算子与内核 | FlashKDA 与 WarpDecode 的实测结果见上节对照表 | 已测的这两条路线尚未同时满足精确性合同与端到端晋级条件，因此当前优先级低于供给侧优化 |
| 质量与复现 | 当前仅内部短题抽查 | 扩展长上下文与多轮验证，建立公开可复现的质量评测，并增加重复运行与方差统计 |

**晋级门槛与目标口径**：候选方案原则上需取得至少 5% 的可重复端到端提升，同时满足输出验证、无交换空间占用、无内存溢出、无静默回退和可回退要求；其中供给侧方向以双位数提升为目标。不同协议下的收益不直接相加。

## 仓库结构

- [`overlays/`](overlays/)：基于固定 Deltafin commits 的 exact、pruning 与 native structural68 源码增量。
- [`evaluation/`](evaluation/)：P0/P1 资格门与可恢复配对运行脚本。
- [`reports/`](reports/)：版本化技术报告与机器可读结果。
- [`environment-lock.json`](environment-lock.json)：当前 GB10 参考环境的 CUDA、PyTorch、Python、编译链、依赖与源码身份锁。
- [`tools/verify_environment.py`](tools/verify_environment.py)：不联网、不写文件的环境锁校验器。

覆盖层的上游 commit、文件数、哈希与重建信息见 [overlays/manifest.json](overlays/manifest.json)。

## 许可证

**本仓库的项目许可证是 Apache License 2.0。** 原创代码、文档及贡献均按 [Apache License 2.0](LICENSE) 发布。
