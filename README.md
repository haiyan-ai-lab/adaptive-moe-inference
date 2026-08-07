<h1 align="center">Kimi K3 自适应 MoE 推理</h1>

<p align="center"><strong>面向超内存模型的专家流式、可逆运行档与可复现实证</strong></p>

<p align="center">
  <a href="README.md"><img alt="简体中文（当前）" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-%E5%BD%93%E5%89%8D-1f6feb?style=flat"></a>
  <a href="README.en.md"><img alt="English README" src="https://img.shields.io/badge/English-README-57606a?style=flat"></a>
</p>

<p align="center">
  <img alt="Kimi K3 checkpoint c5d1dd4" src="https://img.shields.io/badge/Kimi_K3-c5d1dd4-24292f?style=flat-square">
  <img alt="当前实测参考：单卡 NVIDIA GB10" src="https://img.shields.io/badge/%E5%BD%93%E5%89%8D%E5%AE%9E%E6%B5%8B%E5%8F%82%E8%80%83-1x_NVIDIA_GB10-76b900?style=flat-square">
  <img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square">
  <img alt="PyTorch 2.11.0 plus cu130" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c?style=flat-square">
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-57606a?style=flat-square"></a>
</p>

<p align="center"><strong>2.78T 参数</strong> · 93 层 · 896+2 专家 · Top-16 路由</p>

---

本项目面向 Kimi K3 这类权重规模远大于设备内存的超大规模 MoE 模型，公开按路由的专家流式、可逆运行档和可复现实证。当前首个端到端实测平台是一台配备 128 GB 统一内存的 NVIDIA DGX Spark（GB10）；在该平台上，这款 **2.78T 参数、每 Token 激活 104.2B** 的模型能够执行完整 93 层路径，保留 896 个路由专家、2 个共享专家和 Top-16 路由。

约 1.56 TB 的权重远大于当前实测设备内存，因此推理不是“把模型装进显存”，而是在统一内存与 NVMe 之间做**按路由的超内存专家流式推理**。这个仓库公开实现方式、验证状态、实测对比与回退边界。

## 技术亮点与特色机制

### 1. 按路由的超内存专家流式

根据每个 Token 的路由结果，从 NVMe 读取所需专家，并流水衔接存储读取、内存传输与计算。

- **当前状态**：约 1.56 TB 权重可在 128 GB 统一内存设备上运行，完整 93 层路径保留 896+2 专家和 Top-16 路由。

### 2. 完整结构路径与可逆效率档

完整结构路径（Full93）和可逆效率档（Structural68）共用同一份模型权重，运行时切换且不删除权重。

- **当前状态**：两档均已实测；Structural68 明确属于近似运行档。

### 3. 共享专家常驻

让每层都会使用的共享专家保持在内存中，减少重复读取。

- **当前状态**：[完整结构路径的组件级实测](overlays/deltafin-exact/tools/baselines/full93-shared-resident-ROUND_SUMMARY.md)已通过短输出逐 Token 一致性检查，并将继续扩展质量验证。

### 4. 固定等长四路逐行一致批处理

四个请求共享主干和专家读取，同时逐行核对各自单请求输出。

- **当前状态**：[三次确认运行](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md)均通过 4/4 行逐 Token 一致性和资源门，当前面向固定等长批量任务。

## 技术对标与实测提升

1. **可逆效率档对标完整结构路径**：在同机、同权重、统一协议下，相对 Full93，Structural68 的解码吞吐提升 37.2%，首个 Token 延迟下降 27.8%，每 Token 进程读取量近似值下降 31.2%。
2. **共享专家常驻对标顺序读取**：在约 11.324 GiB 常驻内存投入下，解码吞吐提升 10.27%，每 Token 进程读取量近似值下降 17.31%，预加载等待下降 36.15%。
3. **固定等长四路批处理对标单请求路径**：相对 Structural68 单请求路径，聚合吞吐提升 103.5%，每 Token 进程读取量近似值下降 57.9%；对应的单请求吞吐约下降 49%。

> 验证范围：本节数据均来自单台 NVIDIA GB10 的同环境测试；更多平台和扩展场景将在后续适配中继续验证。

## 后续工作与预期提升空间

当前场景级实测已分别显示约 10% 量级的完整路径组件增益、固定前缀状态复用约 1.57× 的方向性潜力，以及固定四路批处理约 2.03× 的聚合吞吐。后续目标是把这些点状收益扩展为更完整、可复现的端到端能力。

1. **专家供给与读取复用**：继续优化共享专家常驻、专家预取和存储读取与计算流水，降低完整结构路径的等待时间。
2. **KDA 状态与长上下文**：把[固定前缀验证](overlays/deltafin-exact/tools/baselines/k3-official-report-optimization-map.md)扩展到多前缀、稀疏检查点和服务化缓存，并继续评估 FlashKDA。
3. **动态批处理**：从固定等长四路扩展到不等长请求、动态加入和独立结束，把聚合吞吐优势带到真实服务场景。
4. **多 Token 生成**：仓库已具备由 Kimi K3 逐 Token 验证的[投机解码框架](overlays/deltafin-exact/tools/spec_decode.py)；MTP/EAGLE-3 在具备兼容预测层权重后进入端到端评估。
5. **质量与复现**：扩展长上下文和多轮验证，建立更完整的公开可复现质量评测，并增加重复运行与方差统计。
6. **统一晋级条件**：候选方案原则上需取得至少 5% 的可重复端到端提升，同时满足输出验证、无交换空间占用、无内存溢出、无静默回退和可回退要求。

## 平台扩展

1. **当前实测部署**：本次在一台 NVIDIA DGX Spark（GB10）上完成完整部署、调优和端到端测量；它是首个实测参考平台，不是项目边界。
2. **平台拓展方向**：项目将逐步面向 NVIDIA H200、H20、更多 NVIDIA GPU 及国产 GPU/NPU 平台推进适配与验证，并沿用统一的环境、正确性、性能和资源评估体系。
3. **国产计算环境适配**：本项目欢迎提供国产 GPU/NPU 计算环境，也欢迎国产算力厂商、系统软件团队和社区贡献者提交议题（Issue）或代码合并请求（PR），共同开展算子适配与优化验证。

## 模型版本

- **Checkpoint**：Moonshot AI 官方 [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3/tree/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **Revision**：[`c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721`](https://huggingface.co/moonshotai/Kimi-K3/commit/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **权重形式**：96 个 Safetensors 分片（约 1.56 TB）；路由专家保持官方 MXFP4 表示，常驻主干在本地运行时转为 packed INT8。
- **运行档**：Full93 与 Structural68 共用同一份锁定权重；68 层是运行时配置，不是另一个 checkpoint 或微调模型。

> 在当前同题 canary 中，完整 93 层路径与官方云端服务的主要答案结论保持一致，未观察到明显的系统性退化。

## 锁定运行环境

Full93 与 Structural68 使用同一套锁定环境：

| 组件 | 实际版本 |
|---|---|
| 系统 | Ubuntu 24.04.4 LTS · Linux 6.17.0-1029-nvidia · aarch64 |
| 加速器 | NVIDIA GB10 ×1 · Compute Capability 12.1 · 128 GB 统一内存 |
| NVIDIA 栈 | Driver 580.173.02 · CUDA Toolkit 13.0.3 · NVCC 13.0.88 |
| Python 栈 | CPython 3.12.3 · PyTorch 2.11.0+cu130 · cuDNN 9.19.0 |
| 编译链 | GCC/G++ 13.3.0 · glibc 2.39 · CUDA 目标 `sm_121` + portable `sm_75` |

关键依赖版本、SOABI、CUDA runtime 和源码树哈希均固定在 [`environment-lock.json`](environment-lock.json)。用 `DELTAFIN_PYTHON` 指向目标虚拟环境后执行离线只读校验：

```bash
"$DELTAFIN_PYTHON" tools/verify_environment.py
```

## 实测结果

以下为统一协议 v2 下的 **36 次单流运行汇总**。

| 配置 | 有效运行 | TTFT 中位 | decode 中位 | 进程读取代理/Token 中位 |
|---|---:|---:|---:|---:|
| 93 层完整（896+2 专家，Top-16） | 12 | 212.7 s | 0.0699 token/s | 71.3 GiB |
| 68 层结构裁剪 | 24 | 153.5 s | 0.0959 token/s | 49.0 GiB |

- 36 次运行**资源门全部通过**，cgroup 与进程 swap 全程为 0，CUDA MoE 同步回退为 0。
- 内存硬上限 100 GiB（`MemoryMax=100G`、`MemorySwapMax=0`），峰值未触发 OOM。
- 两档每输出 Token 的进程级存储读取代理中位分别为 71.3 GiB 和 49.0 GiB，结合专家取数等待，说明专家权重供给与 I/O 路径是当前最关键的性能约束之一。减少读取与提高复用，正是最有价值的吞吐优化抓手。

裁剪档以运行时层掩码实现，权重不删除，可随时退回完整路径。掩码生效由算术自证：活跃层调用数 = 68 × 输出 Token 数，24 次运行逐题闭合。

### 两档的分工

完整档验证结构完整路线，68 层是面向本地高效运行与部署探索的显式 opt-in 档——同一套权重，两种运行模式，随时可切。

68 层不是随手挑的层数，而是裁剪曲线的效率拐点：裁到 84 层带来约 +9.91%，裁到 68 层提升至 **+35.75%、进程读取代理/Token -31.23%**。在独立的单流层数筛选中，68↔66 三配对的解码吞吐中位增益为 3.27%；另一次固定四路 [B4 近似探索](overlays/deltafin-pruning/tools/baselines/max-throughput-66-b4-ROUND_SUMMARY.md#result)为 2.34%。两者协议不同，且均未通过 5% 晋级门，因此 68 层仍是当前性能、读取量与回答质量之间更有价值的平衡点。

它在三项核心效率指标上全面领先完整档：生成速度 **+37.2%**、首 Token 延迟 **-27.8%**、每 Token 进程读取代理 **-31.2%**。这些改进显著提升了数据供给效率，并为进一步降低 I/O 开销和单位 Token 运行成本打开空间。

在两档都回答过的 12 个请求上，**同题配对**结果显示：68 层的首 Token 延迟 12/12 更低（配对变化中位 **-29.95%**），解码吞吐 12/12 更高（**+37.33%**），每 Token 进程读取代理 11/12 更低（**-30.81%**）。

内存余量也不同：完整档 12 次运行**全部**顶到 100 GiB 上限，裁剪档 24 次中 18 次触顶、最低 87.4 GiB。长期服务的稳健性差别在这里。

在公开冻结的 68 层固定等长 4 路 row-exact 短输出批处理路径上，聚合吞吐达到 **+103.5%**，每 Token 进程读取代理从 58.5 GB 降到 24.6 GB（**-57.9%**，四个请求共享同一次权重读取），每轮 4/4 rows 均与各自 68 层单流 oracle 逐 Token 一致。代价是单请求吞吐下降约 49%，即每 Token 延迟接近翻倍，因此它面向批量任务而非交互聊天。

该路径已完成三次有效确认运行，聚合吞吐范围为 0.192–0.214 token/s；两次轮换结果较未轮换结果低约 9–10%，该离散度作为公开区间保留。完整合同与复验记录见 [冻结摘要](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md) 与 [row-exact 摘要](overlays/deltafin-pruning/tools/baselines/b4-row-exact-batched-ROUND_SUMMARY.md)。

## 质量

当前质量核查基于单机 DGX Spark 的首个实测路径，采用面向日常问答的短题 canary。

完整 93 层路径在当前同题 canary 中完成逐题核对，与官方云端回答的核心结论总体一致，表明本地推理链路在当前验证范围内保持了稳定质量。

68 层裁剪档在当前日常短问答抽查中展现出良好的可用潜力，主要观察是回答更充分、更长：同题输出中位数由完整档的 53 个 Token 增至 119 个 Token，后续将继续优化表达收敛。

仓库同时公开小规模质量 oracle、prompt 和方法材料，用于复核当前结果。

## 模型结构与优化约束

Kimi K3 官方配置中，MoE 的 latent 维度 `routed_expert_hidden_size` 为 `3584`，恰为隐藏维度 `7168` 的一半，而单个专家的中间维度 `moe_intermediate_size` 为 `3072`：模型先降到一半维度，再在低维空间使用更大的专家池，`896 选 16` 的稀疏度仍是 `1/56`。因此专家数翻倍不等于存在可以免费砍掉的冗余——这一点约束了裁剪路线的预期收益。

## 仓库结构

- [`overlays/`](overlays/)：基于指定 Deltafin commit 的 Kimi K3 变更覆盖层（474 个 payload + 来源元数据）。
- [`environment-lock.json`](environment-lock.json)：DGX Spark 的 CUDA、PyTorch、Python、编译链、依赖与源码身份锁。
- [`tools/verify_environment.py`](tools/verify_environment.py)：不联网、不写文件的环境锁校验器。

覆盖层的上游 commit、文件数、哈希与重建信息见 [overlays/manifest.json](overlays/manifest.json)。

## 许可证

**本仓库的项目许可证是 Apache License 2.0。** 原创代码、文档及贡献均按 [Apache License 2.0](LICENSE) 发布。
