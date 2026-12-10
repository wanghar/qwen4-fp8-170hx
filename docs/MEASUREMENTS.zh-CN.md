**简体中文** | [English](MEASUREMENTS.md)

# 实测数据与测量方法

环境：CMP 170HX 80G / sm_80 / 驱动 615.71.09 / 主机内存 46.9 GiB / 权重在 NTFS3 盘
模型：Qwen4-35B-A3B-FP8；服务参数：`LEN=262144 UTIL=0.92 SEQS=8 BATCH=8192 KV=fp8_e4m3 MTP=mtp SPECTOK=2`

## 1. 容量

| 指标 | 值 | 来源 |
|---|---|---|
| 权重常驻显存 | **开视觉 37.71 GiB** / 纯文本 36.87 GiB | `Model loading took 37.71 GiB memory` |
| encoder cache | 16,384 图片 token（0.06 GiB，从 KV 池划出） | `Encoder cache can hold 16384 tokens ...` |
| 可用 KV 显存 | **开视觉 32.48 GiB**（纯文本 33.36 GiB） | `Available KV cache memory: 32.48 GiB` |
| KV token 池 | **开视觉 2,433,139 tokens** / 纯文本 2,497,752 | `GPU KV cache size: 2,433,139 tokens` |
| 262,144 上下文并发 | **开视觉 9.28×** / 纯文本 9.53× | `Maximum concurrency for 262,144 tokens per request: 9.28x` |
| bf16 KV 对照 | 635,075 tokens（≈1/3.9） | `KV=auto` 冒烟档实测 |
| 服务总显存 | **76,710 / 81,920 MiB** | nvidia-smi |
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

## 3.1 功耗墙 —— 比较任何 tok/s 之前先看这里

CMP 170HX 是 300 W 级被动散热卡，**实际生效的功耗上限**决定 SM 时钟；prefill 是算力型负载，
所以功耗墙几乎线性地影响 prefill，而 decode 基本不动：

| 功耗上限 | 负载时 SM 时钟 | 降频原因 | Prefill 8k / 32k / 136k | 解码 TPOT |
|---|---|---|---|---|
| **250 W**（驱动默认） | 1275–1320 MHz | 无（`0x0`） | 16,261 / 16,043 tok/s | — |
| **200 W**（`sudo nvidia-smi -pl 200`） | 945–1020 MHz | `0x4` SW Power Cap | **13,168 / 13,635 / 13,087 tok/s** | 5.5 ms ≈ 181 tok/s |

用 `scripts/11-power-profile.py` 测得（每请求随机 nonce，`cached_tokens=0`）。
吞吐比 1.23× 与时钟比 1.27× 吻合，即算力型负载的线性关系。**报 tok/s 时必须同时报功耗上限和
当时的时钟**，否则数字不可比。

```bash
sudo nvidia-smi -pl 200          # 压到 200 W（需要 root，重启后失效）
sudo nvidia-smi -pl 250          # 恢复默认
python scripts/11-power-profile.py        # 一张表打印 cap + 时钟 + prefill + TPOT
python scripts/11-power-profile.py --quick
```

注意：这张卡的 `nvidia-smi --query-gpu=power.limit` 会谎报 300 W，而 `nvidia-smi -q -d POWER`
报的是正确的 200 W —— 以 `-q -d POWER`、降频位掩码和实测 `power.draw` 为准，不要信单行查询。

### ⚠️ prefix cache 会骗人

`vllm bench serve --dataset-name random` 用固定种子生成 token 流，**短提示词是长提示词的前缀**。
按 8k → 32k → 65k → 131k → 261k 的顺序连测，每一轮都命中上一轮缓存：

```
实测（错误）：  65k TTFT 2.75s(23.6k tok/s)  131k 5.64s(23.2k)  261k 11.7s(22.3k)
判断依据：      110k tok/s 的 prefill 在这张卡上物理上不可能
```

正确做法：每次用唯一内容（`06-prefill-probe.py` 用 UUID salt），或每轮换 `--seed`/长度且不重复。

prefix cache 本身是真实收益：137k 提示词二次访问 TTFT **0.80 s**。测吞吐要排除它，实际使用要利用它。

## 3.2 投机宽度（`num_speculative_tokens`）—— MTP 2 vs 3

用 `scripts/12-spec-bench.py` 测得：贪心解码、固定 3 条负载、每请求带随机 nonce 保证 `cached_tokens=0`，
其余配置完全一致（`fp8` 权重、`fp8_e4m3` KV、262k 上下文、200 W 功耗上限、运行中 `sm` 时钟约 1140–1410 MHz）。

| 宽度 | accept_len | TPOT（5 次 / 1 次采样） | 解码 | 结论 |
|---|---|---|---|---|
| **2**（默认） | 2.40 – 2.48 | 4.08、4.34、4.57、4.57、4.57 ms | 219 – 245 tok/s | ✅ 保持 |
| 3 | 2.468 | 4.98 ms | 201 tok/s | ❌ 没有收益 |

MTP 宽度从 2 加到 3，会让 MTP 层每一步多跑一遍前向，但多出来的那个草稿 token 几乎不被接受，
所以接受长度基本不动（2.40–2.48 → 2.468），每步成本却上去了。**宽度 2 就是这套配置的最优点**，
加到 4 只会更差。

幅度上要注意：这套负载是 3 条 × 256 token，MTP/2 重复测量落在 4.08–4.57 ms（约 12% 抖动），
所以跟宽度 3 的差距（典型 4.57 → 4.98 ms，约 9%）只能当方向性结论。要认真比，就多跑几遍取中位数。

```bash
SPECTOK=3 bash scripts/04-serve.sh     # 试验（恢复只需 bash scripts/04-serve.sh 不带变量）
python scripts/12-spec-bench.py --tag mtp3
```

报接受率时必须同时报**功耗上限**和**投机宽度**：宽度变大会机械性压低 accept_rate，
而 accept_len 可能几乎不变，只看 accept_rate 会得出错误结论。

## 3.3 DFlash2 草稿、`humming` MoE 后端与 BF16 KV（参考仓库口径实测）

用 `scripts/13-vs-reference.py` 测，它复刻了
[snailbrainx/qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80) 的负载口径，所以数字能直接落进它的表：
`lists` = "从 1 数到 200"、`code` = 一个 Python 任务、`prose` = 解释哈希表，各 400 token、temperature 0、
thinking off；**whole** 含 TTFT，**stream** 只算首 token 之后。单卡 CMP 170HX，**300 W**，官方 FP8 权重，262k 上下文，
`max-num-seqs 8`，vision 开。

| 轮次 | MoE 后端 | 草稿 | KV | 1u lists / code / prose（whole） | 8u lists / code / prose | prefill 8k / 32k | TPOT | accept_len |
|---|---|---|---|---:|---:|---:|---:|---:|
| A | 默认（Marlin） | MTP ×2 | fp8 | 236 / 222 / 209 | 1369 / 1159 / 1074 | 15,345 / 16,444 | 4.48 ms | 2.36 |
| B | **humming** | MTP ×2 | fp8 | 209 / 217 / 215 | 1286 / 1172 / 1093 | **16,536 / 17,382** | 4.37 ms | 2.43 |
| C | humming | **DFlash2 ×7** | fp8 | 390 / 440 / 315 | 2429 / 1884 / 1272 | 16,774 / 17,740 | 3.29 ms | 3.65 |
| **D** | humming | **DFlash2 ×7** | **bf16** | **543 / 499 / 308** | **2503 / 2088 / 1251** | 16,766 / 16,263 | **3.07 ms** | **3.68** |

**功耗口径注意**：这四轮是 **300 W**（`nvidia-smi -q -d POWER` 实测 `Current Power Limit: 300 W`，默认 250 W），
而参考仓库的 FP8 行是 **180 W**。prefill 的优势（16.8k vs 11.7k）大部分来自多出来的功耗预算——本机光是从
200 W 提到 250 W，prefill 就 +23%。decode 是带宽瓶颈、对功耗不敏感，所以 decode 的对比基本成立；
要严格对齐就把墙设到 180 W 再测一轮。

每一步各自买到什么（用另一套固定负载 `12-spec-bench.py` 交叉验证）：

- **B（humming MoE）**：prefill **+6…+8 %**，decode 基本不动（4.48 → 4.37 ms，在噪声内）。零成本：同一份权重，只换一个 flag。
- **C（DFlash2 ×7）**：TPOT 4.37 → 3.29 ms（**−25 %**），接受长度 2.43 → 3.65。`lists` 负载上草稿接受率 **91 %**（AL 7.38），
  prose 上 38 %（AL 3.67）。
- **D（BF16 KV）**：TPOT 3.29 → 3.07 ms，1u `lists` 390 → 543 tok/s。代价是 KV 容量 **2.43M → 1.36M token**
  （262k 的 `9.3x` → `5.2x`）。32k prefill 反向变化（17.7k → 16.3k tok/s）——单次采样，当噪声看。
- A → D 累计：1u `lists` **2.3×**、`code` **2.2×**、`prose` **1.5×**；8u `lists` **1.8×**、`code` **1.8×**、`prose` **1.2×**。

对比参考仓库自己的「FP8 + Humming + 170HX 调优」行（180 W）：1u `lists` 543 vs 615（88 %）、`code` 499 vs 514（97 %）、
`prose` 308 vs 266（**116 %**）；8u `lists` 2503 vs 2546、`code` 2088 vs 1506（**139 %**）、`prose` 1251 vs 964（**130 %**）；
冷 prefill 16.8k vs 11.7k。也就是说：没上它的 `sm80_marlin_v3` INT8 `lm_head`、W8A16 草稿 Marlin、融合
hyper-connection/QSA 内核，代价只是「对接受率友好的 `lists` 少约 12 %」，其余持平或更好——而且我们是 200 W、他们是 180 W。

### 怎么开

```bash
# 一次性：让 vLLM 允许 Qwen4Exp 用 DFlash 草稿（拆 guard + 加 aux hidden-state taps）
python scripts/14-apply-dflash2-patch.py

# 启动：现在是默认档（humming + DFlash2 + BF16 KV）
bash scripts/04-serve.sh

# 退回 MTP×2，或要更大的 fp8 KV 池：
DRAFT= bash scripts/04-serve.sh
KV=fp8_e4m3 bash scripts/04-serve.sh
```

补丁改的是已安装 vLLM 里的两个文件（`model_executor/models/config.py`、`models/qwen4_exp/nvidia/model.py`），
备份留 `run/c-dflash-backup/`，`--revert` 可回滚；重装 vLLM 后需重跑。草稿由目标模型逐 token 校验，输出等价性不变：
贪心抽查（`48*37 = 1776`、首都、算术）与 MTP 版一致。

## 4. 与参考实现的对比

| 来源 | 8k | 32k | 65k | 131k |
|---|---|---|---|---|
| snailbrainx/qwen4-35b-sm80（W4A16 + 全套 sm80 补丁，同卡） | 11,095 | 10,481 | 10,301 | 10,028 |
| **本方案（FP8 + 官方实现，0 补丁）** | **12,624** | **13,394** | **13,190** | **12,909** |

即 prefill 快 20~30%，且权重按 FP8 存留（显存占用更低）。

## 4.1 视觉（已开图像识别）

图片 token 数 = `(宽/32) × (高/32)`；耗时是单请求、短回答、temperature 0、关闭思考、服务空闲时测的：

| 分辨率 | 图片 token | prompt token | 端到端 |
|---|---|---|---|
| 256 × 256 | 64 | 94 | 0.65 s |
| 512 × 512 | 256 | 286 | 0.37 s |
| 1024 × 1024 | 1,024 | 1,054 | 0.42 s |
| 2048 × 2048 | 4,096 | 4,126 | 1.32 s |
| 4096 × 4096 | 16,384 | 16,411 | 7.26 s（编码器瓶颈，正好顶满 encoder cache） |

- 单请求多图可用：2 张 256² = 128 图片 token，回答正确。
- 识别准确性抽测：256² 测试图（左上红方块、右下蓝方块、左下数字 7）三处全部答对。
- 加载视觉塔不影响纯文本吞吐：116 token 的回答约 141 tok/s（含首 token）。
- MTP 投机对文本仍生效；图像请求时草稿层只拿到文本部分
  （`Draft model Qwen4ExpMTP does not support external multimodal embeddings ...`）。

## 5. 功能区

| 功能 | 状态 | 验证方式 |
|---|---|---|
| 非思考对话 | ✅ | `enable_thinking=false`，17×23=391、37×89=3293 均正确 |
| 思考模式 | ✅ | `usage.completion_tokens_details.reasoning_tokens ≈ 223`（300 token 上限时） |
| 工具调用 | ✅ | `tool_choice=auto` → `get_weather{"city":"北京"}` |
| 长上下文 | ✅ | 137k 提示词正常返回；开视觉时 KV 池支持 9.28× 于 262k |
| 图像输入 | ✅ | 64~16,384 图片 token；支持单请求多图；见 §4.1 |
| OpenAI 兼容 | ✅ | `/v1/models`、`/v1/chat/completions`（含 stream、stream_options.include_usage） |

## 6. 启动耗时

| 场景 | 耗时 |
|---|---|
| 热启动（cache 已就绪） | 约 8.5 分钟 |
| 冷启动（首次 JIT 编译 flashinfer sampling 等） | 13~15 分钟 |
| 其中权重加载 | 341.7 s（33 分片，约 10 s/分片） |
| 其中 MTP 草稿加载 | 77.3 s |
