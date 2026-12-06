**简体中文** | [English](MEASUREMENTS.md)

# 实测数据与测量方法

环境：CMP 170HX 80G / sm_80 / 驱动 615.71.09 / 主机内存 46.9 GiB / 权重在 NTFS3 盘
模型：Qwen4-35B-A3B-FP8；服务参数：`LEN=262144 UTIL=0.92 SEQS=8 BATCH=8192 KV=fp8_e4m3 MTP=mtp SPECTOK=2`

## 1. 容量

| 指标 | 值 | 来源 |
|---|---|---|
| 权重常驻显存 | 36.87 GiB（vLLM 报告）/ 37.08 GiB（nvidia-smi 增量） | `Model loading took 36.87 GiB memory` |
| 可用 KV 显存 | 33.36 GiB | `Available KV cache memory: 33.36 GiB` |
| KV token 池 | **2,497,752 tokens** | `GPU KV cache size: 2,497,752 tokens` |
| 262,144 上下文并发 | **9.53×** | 同上（`kv_cache_max_concurrency`） |
| bf16 KV 对照 | 635,075 tokens（≈1/3.9） | `KV=auto` 冒烟档实测 |
| 服务总显存 | ≈75.8 / 80 GiB | nvidia-smi |
| 主机内存 | used ≈39 GiB（含 pin 19.07 GiB）、available ≈7 GiB | `free -g` |
| 页大小对齐 | attention/mamba block = 2176 tokens | `Setting attention block size to 2176` |

## 2. 解码（`scripts/05-bench.sh`，随机 512 入 / 256 出，`vllm bench serve`）

| 并发 | TPOT (ms) | 单流 tok/s | 聚合 tok/s | MTP 接受率 | 接受长度 |
|---|---|---|---|---|---|
| 1 | 4.12 | ≈243 | ≈243 | 83.3% | 2.67 |
| 4 | 8.11 | ≈123 | ≈493 | 61.5% | 2.23 |
| 8 | 12.20 | ≈82 | ≈656 | 45.5% | 1.91 |

单流端到端（HTTP，含首 token）：470 tokens / 2.71 s ≈ **173 tok/s**。

**MTP 接受率与内容强相关**：同一套参数下，正常文本 83%（c=1）/ TPOT 4.12 ms，
而纯随机 token 语料只有 23%、TPOT 退化到 7.4 ms。评估速度务必用真实语料。

## 3. Prefill（`scripts/06-prefill-probe.py`，唯一内容，无缓存命中）

| 输入 tokens | TTFT | 吞吐 |
|---|---|---|
| 8,552 | 0.68 s | 12,624 tok/s |
| 34,578 | 2.58 s | 13,394 tok/s |
| 68,977 | 5.23 s | 13,190 tok/s |
| 137,377 | 10.64 s | 12,909 tok/s |
| 262,144（外推） | ≈20 s | ≈13k tok/s |

### ⚠️ prefix cache 会骗人

`vllm bench serve --dataset-name random` 用固定种子生成 token 流，**短提示词是长提示词的前缀**。
按 8k → 32k → 65k → 131k → 261k 的顺序连测，每一轮都命中上一轮缓存：

```
实测（错误）：  65k TTFT 2.75s(23.6k tok/s)  131k 5.64s(23.2k)  261k 11.7s(22.3k)
判断依据：      110k tok/s 的 prefill 在这张卡上物理上不可能
```

正确做法：每次用唯一内容（`06-prefill-probe.py` 用 UUID salt），或每轮换 `--seed`/长度且不重复。

prefix cache 本身是真实收益：137k 提示词二次访问 TTFT **0.80 s**。测吞吐要排除它，实际使用要利用它。

## 4. 与参考实现的对比

| 来源 | 8k | 32k | 65k | 131k |
|---|---|---|---|---|
| snailbrainx/qwen4-35b-sm80（W4A16 + 全套 sm80 补丁，同卡） | 11,095 | 10,481 | 10,301 | 10,028 |
| **本方案（FP8 + 官方实现，0 补丁）** | **12,624** | **13,394** | **13,190** | **12,909** |

即 prefill 快 20~30%，且权重按 FP8 存留（显存占用更低）。

## 5. 功能区

| 功能 | 状态 | 验证方式 |
|---|---|---|
| 非思考对话 | ✅ | `enable_thinking=false`，17×23=391、37×89=3293 均正确 |
| 思考模式 | ✅ | `usage.completion_tokens_details.reasoning_tokens ≈ 223`（300 token 上限时） |
| 工具调用 | ✅ | `tool_choice=auto` → `get_weather{"city":"北京"}` |
| 长上下文 | ✅ | 137k 提示词正常返回；KV 池支持 9.53× 于 262k |
| OpenAI 兼容 | ✅ | `/v1/models`、`/v1/chat/completions`（含 stream、stream_options.include_usage） |

## 6. 启动耗时

| 场景 | 耗时 |
|---|---|
| 热启动（cache 已就绪） | 约 8.5 分钟 |
| 冷启动（首次 JIT 编译 flashinfer sampling 等） | 13~15 分钟 |
| 其中权重加载 | 341.7 s（33 分片，约 10 s/分片） |
| 其中 MTP 草稿加载 | 77.3 s |
