**简体中文** | [English](ARCHITECTURE.md)

# 架构与内存账

## 1. 硬件与模型

| 项 | 值 |
|---|---|
| GPU | CMP 170HX = GA100，**sm_80**，81920 MiB（已解锁 80G），PCIe Gen3 x16，功耗墙 200~300 W |
| 驱动 | 615.71.09（CUDA UMD 13.4）；不需要系统 CUDA toolkit（用 venv 里 torch 自带的 cu132 库） |
| 模型 | Qwen4-35B-A3B-FP8：40 层 = 10 × (3 × Gated DeltaNet → MoE) + 1 × Qwen Sparse Attention；含视觉塔（patch 16、空间合并 2） |
| 专家 | 256 路由专家，每 token 激活 8 + 1 共享；含 MTP 投机层 |
| 上下文 | 原生 1,048,576（不需要 YaRN） |
| 权重 | 33 分片 / 64361 张量 / 56.03 GiB（F8_E4M3 49.82 + BF16 6.19） |

## 2. 显存账（为什么 56 GiB 权重能进 80G 卡）

```
磁盘 56.03 GiB
├── ngram(PLE) 表 19.07 GiB ─────────────► 主机内存（pin，不占显存）
├── vision 权重 0.83 GiB ────────────────► VISION=on（默认）时进显存；--language-model-only 跳过
└── 其余 ~36.1 GiB ─────────────────────► 显存常驻（FP8，1 字节/参数）
                                            实测 vLLM 报告：开视觉 37.71 GiB / 纯文本 36.87 GiB
显存预算（--gpu-memory-utilization 0.92 → 72.95 GiB），开视觉：
├── 权重              37.71 GiB
├── KV cache 池       32.48 GiB  → 2,433,139 tokens（fp8_e4m3），262k 下 9.28×
├── encoder cache     0.06 GiB   → 16,384 图片 token，从 KV 池划出
└── 激活/工作区/图     其余        → 总占用实测 76,710 / 81,920 MiB
纯文本档：权重 36.87 GiB，KV 池 33.36 GiB → 2,497,752 tokens，9.53×
```

细化到权重类别（GiB）：MoE 专家 30.76、PLE 表 19.07（→主机）、attn/hyperconnection 3.23、
embed + lm_head 1.89、vision 0.83、shared 0.24。

## 3. FP8 在 sm_80 上怎么跑

- `is_fp8_marlin_supported()` 的判据是 `has_device_capability(75)`（不是 89），所以 sm_80 可用。
- 权重 **保持 fp8 存留显存**；`MarlinFP8ScaledMMLinearKernel` 负责 `kFp8Static128BlockSym`
  （block 128×128 对称量化）的反量化 GEMM；MoE 走 `MarlinExperts`。
- 启动日志实证：
  ```
  WARNING marlin_utils_fp8.py:222 Your GPU does not have native support for FP8 computation
          but FP8 quantization is being used. Weight-only FP8 compression will be used ...
  INFO    utils.py:415  moe | 40 | MarlinExperts [w=float8_e4m3fn, a=none] | layers.[0-39]...
  ```
- 代价：MoE 层的激活按未量化处理（`MarlinExperts runs ... activations as unquantized`），
  即算力按 BF16 走。sm_80 本来就没有 FP8 张量核，这不是损失，是唯一可行路径。

## 4. ngram(PLE) 表的主机侧 offload

- 开关：`--engram-config '{"cpu_offload": true, "disk_offload": false}'` → `EngramConfig(cpu_offload=True, disk_offload=False)`。
- 实测这张 ~19 GiB 的表表现为**匿名 shared 内存**（`free` 的 `shared` 列），`/dev/shm` 始终只有 12 KiB，
  说明不是 tmpfs 而是 pin 住的普通内存。
- 表按 token 的 ngram 索引 gather，走 PCIe Gen3 x16 读主机内存；这是本方案的性能特征之一
  （内容重复度高时命中模式更友好）。
- 主机内存不够时可 `ENG_DISK_OFFLOAD=true`：改为按步从权重文件读取，靠页缓存（NTFS 盘上会明显变慢）。
- `VLLM_USE_THP` / `use_thp` 字段存在，但在本机未启用（默认 false）。

## 4.1 视觉通路与 encoder cache

- 开视觉就是**不加** `--language-model-only`，此时 0.83 GiB 视觉塔算在权重里（总共 37.71 GiB）。
- 图片 token 数 = `(宽/32) × (高/32)`（patch 16 + 空间合并 2）。256×256 → 64 token，1024×1024 → 1,024，
  4096×4096 → 16,384。
- encoder cache 的大小由"单张最大图"决定，并从 KV 预算里扣除：
  `Encoder cache can hold 16384 tokens of image embeddings across requests (0.06 GiB, taken from the
  KV cache)`。多张图共用这个额度（两张 256² 合计 128 token）。
- 启动时 `qwen_vl_triton_warmup.py` 会在网格 `[(1,16,16), (1,16,2), (1,2,16), (1,2,2)]` 上预热位置
  编码与视觉 rotary kernel，首张图不必等 JIT。
- MTP 草稿层是纯文本的：`Draft model Qwen4ExpMTP does not support external multimodal embeddings.
  Embeddings from the target model will not be passed to the drafter; using text-only draft inputs
  instead.` 投机仍然生效，只是草稿看不到图像 embedding。

## 5. KV cache 与混合架构

- `--kv-cache-dtype fp8_e4m3` 让 KV 池从 635,075 tokens（bf16，纯文本档）翻到 **2,497,752 tokens**，
  开视觉则是 **2,433,139 tokens**。
- vLLM 把 GDN 的 mamba 状态与 attention KV 放进**同一个页池**：
  启动日志会 `Setting attention block size to 2176 tokens` 并 `Padding mamba page size by 2.26%`
  让两者页大小对齐；布局为 BLNHC。
- 因此 262,144 上下文下并发上限 = 2,433,139 / 262,144 ≈ **9.28×**（开视觉；纯文本 9.53×），即面板里的
  `kv_cache_max_concurrency`。
- 99% 的显存调优都在"权重固定 37 GiB 之后剩下多少给池子"这一个自由度上：
  `UTIL`（占比）、`LEN`（每请求上限）、`KV`（字节/token）三者互相牵制。

## 6. 启动时间线（热启动 ≈ 8.5 分钟）

| 阶段 | 耗时 | 说明 |
|---|---|---|
| 进程起来 → `world_size=1` | ~30 s | 解析 config、加载 tokenizer、拉起 EngineCore |
| 目标权重 33 分片 | ~341 s | 56 GiB 从 NTFS 读，约 9~11 s/分片 |
| MTP 草稿权重 | ~77 s | 同一份 checkpoint 的第二段加载（0.85 GiB 张量） |
| KV 池 sizing + JIT warmup | ~60 s | flashinfer sampling JIT、GDN/QSA warmup |
| CUDA 图捕获 | ~6 s | breakable prefill 网格 + decode/verify 网格 |
| API 就绪 | ~20 s | uvicorn 起来、`/health` 200 |

冷启动（首次）额外要编译 flashinfer 的 sampling 模块等，13~15 分钟。

## 7. 与两个参考仓库的差异

| | snailbrainx/qwen4-35b-sm80 | g4bwy/qwen3.8-flash-next-cmp-170hx | 本方案 |
|---|---|---|---|
| 运行方式 | docker 镜像 `vllm/vllm-openai:qwen4` | uv venv + vLLM mainline | uv venv + vLLM nightly wheel |
| 权重 | W4A16 | 官方 FP8 | 官方 FP8 |
| 卡数 | 1 | 4（PP=4） | 1 |
| 投机 | DFlash2 | DFlash，MTP-4 | MTP-2 |
| 补丁 | 10 个整文件覆盖 | 9 个补丁（基于更早提交） | **0 个** |
| ngram 表 | 主机内存 | 主机内存 | 主机内存 |
| 日志/面板 | — | — | sglang 同款格式 + 同款面板 |

本方案不采用补丁的原因：repo1 的补丁是整文件替换，绑定它自己的镜像构建；repo2 的补丁针对
Qwen3.8-Flash-Next（`Qwen4Exp`）且基线提交尚未注册 `Qwen4MoeForConditionalGeneration`。
本方案选的是第一个同时具备「Qwen4Moe 注册 + `--engram-config` + 预编译 cu132 wheel」的提交。
