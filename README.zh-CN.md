**简体中文** | [English](README.md)

# Qwen4-35B-A3B-FP8 单卡 CMP 170HX（80G）部署方案

> 仓库地址：<https://github.com/wanghar/qwen4-fp8-170hx>


在**一张 CMP 170HX（GA100 / sm_80 / 80 GB）** 上把 **Qwen4-35B-A3B-FP8**（56.03 GiB 权重）
跑起来：**FP8 权重常驻显存、19 GiB 的 ngram(PLE) 表放进主机内存、BF16 KV cache、DFlash2 草稿（MTP 可退回）、
图像输入**，上下文 262,144（可开 1M），OpenAI 兼容 API。

不依赖 docker、不需要编译 CUDA kernel、不 sudo、不改系统 python —— 全部装在一个目录里，
`rm -rf` 就是完整回滚。

```
服务      http://127.0.0.1:8080/v1        （OpenAI 兼容，模型名 qwen4-35b-fp8）
面板      http://127.0.0.1:8093/           （实时状态/吞吐/KV/GPU/CPU/磁盘）
日志      logs/launch_qwen4.log            （sglang 同款格式）+ logs/serve.log（原始输出）
```

---

## 1. 为什么这张卡能装下（两个关键点）

**① FP8 权重在 sm_80 上不会被展开成 BF16。**
CMP 170HX 是 GA100，没有 FP8 张量核，但 vLLM 有专门路径：`is_fp8_marlin_supported()` 只要
`compute_capability >= 7.5` 就成立，权重**以 1 字节/参数留在显存里**，Marlin kernel 在计算时
反量化。启动日志会明确写：

```
Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
Weight-only FP8 compression will be used leveraging the Marlin kernel.
moe | 40 | MarlinExperts [w=float8_e4m3fn, a=none] | layers.[0-39].mlp.experts.routed_experts
```

如果换成 BF16 权重（约 74 GiB）或让框架把 FP8 展开成 BF16，这张卡装不下。

**② 19.07 GiB 的 ngram(PLE) 表放在主机内存，不占显存。**
`--engram-config '{"cpu_offload": true, "disk_offload": false}'` 会把这张表 pin 在主机内存
（实测是匿名 `shared` 内存，不是 `/dev/shm`）。扣掉它和视觉权重后，显存里只剩 **37 GiB 权重**：

| 项目 | 大小 |
|---|---|
| 权重总计（磁盘） | 56.03 GiB（F8_E4M3 49.82 + BF16 6.19） |
| 其中 MoE 专家 | 30.76 GiB |
| 其中 ngram(PLE) 表 | 19.07 GiB → **进主机内存** |
| 其中 attn/hyperconnection | 3.23 GiB |
| 其中 embed + lm_head | 1.89 GiB |
| 其中 vision | 0.83 GiB → `VISION=on`（默认）时进显存；`--language-model-only` 跳过 |
| **实际占显存的权重** | **37.71 GiB（开视觉）/ 36.87 GiB（纯文本）** |

模型是混合架构：40 层 = 10 × (3 × Gated DeltaNet → MoE) + 1 × Qwen Sparse Attention，
256 专家、每 token 激活 8+1；原生上下文 1,048,576，不需要 YaRN。

---

## 2. 验证环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA CMP 170HX，81920 MiB（已解锁 80G），sm_80，PCIe Gen3 x16 |
| 驱动 | 615.71.09（CUDA UMD 13.4） |
| 权重盘 | NTFS3（只读用；venv/cache 必须放 ext4） |
| 主机内存 | 46.9 GiB + 8 GiB swap（**最紧的资源**） |
| 系统盘 | ext4，可用 ≥20 GiB |
| 权重 | `/path/to/Qwen4-35B-A3B-FP8`，33 分片 / 64361 张量 / 56.03 GiB |
| Python | 3.12.3（venv 内） |
| 版本组合 | 见 `versions.txt`（vLLM nightly `0.35.0rc1.dev292+ge7aed8301`、torch 2.14.0+cu132） |

---

## 3. 快速开始

### 3.1 前置条件

```bash
# 1) NVIDIA 驱动（CUDA 13.x 运行时；本项目自带 torch 的 CUDA 13.2 库，不需要系统 CUDA toolkit）
nvidia-smi                       # 能看到卡，且 memory.total ≈ 81920 MiB

# 2) python3.12（用于建 venv；不需要装任何 pip 包）
python3.12 -V

# 3) 磁盘：/ 上至少 20 GiB（venv ≈ 11 GiB + cache ≈ 4 GiB）
df -h /
```

### 3.2 拿权重（56 GiB，二选一）

```bash
# ModelScope（国内快）
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir /data/models/Qwen4-35B-A3B-FP8
# 或 HuggingFace
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/models/Qwen4-35B-A3B-FP8
```

> 权重目录里**没有普通 `tokenizer.json`**（只有 `tiktoken.model` / `encoding_qwen4.py` /
> `processing_qwen4.py` 等），所以必须 `--trust-remote-code`（脚本已带）。

### 3.3 安装 + 启动

```bash
git clone https://github.com/wanghar/qwen4-fp8-170hx.git qwen4-fp8-170hx && cd qwen4-fp8-170hx

cp config.env.example config.env
vi config.env                    # 至少改 MODEL=/data/models/Qwen4-35B-A3B-FP8

bash install.sh                  # venv + vLLM wheel + 依赖 + 自检（10~30 分钟，取决于网速）
bash serve.sh                    # 后台启动并等就绪（首次 13~15 分钟，之后 ~8.5 分钟）
```

### 3.4 验证

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-fp8",
  "messages": [{"role":"user","content":"用一句话说明你是什么模型，并计算 17*23。"}],
  "max_tokens": 128, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}'

bash scripts/03-smoke.sh          # 或者跑完整冒烟：起 8k 档 → 对话 → 关键证据 → 停
```

图像输入默认已启用，用法见 §3.5。


思考模式默认开启，`usage.completion_tokens_details.reasoning_tokens` 会显示思考用量；
工具调用已启用（`--enable-auto-tool-choice --tool-call-parser qwen4`）。

## 3.5 图像输入（多模态）

只要**不加** `--language-model-only` 就是开视觉（本仓库默认 `VISION=on`）。视觉塔多占 0.84 GiB 权重，
KV 池因此略减（见 §4）。

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-fp8",
  "messages": [{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'"$IMG"'"}},
    {"type":"text","text":"图里是什么？"}]}],
  "max_tokens": 256,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

也支持直接给 `https://...` 图片地址。返回里能看到图片占多少 token：

```json
"prompt_tokens_details": {"multimodal_tokens": {"image": 64}}
```

图片 token 数 = `(宽/32) × (高/32)`（patch 16 × 空间合并 2）：

| 分辨率 | 图片 token | prompt token | 备注 |
|---|---|---|---|
| 256 × 256 | 64 | 94 | 端到端约 0.5 s |
| 512 × 512 | 256 | 286 | |
| 1024 × 1024 | 1,024 | 1,054 | |
| 2048 × 2048 | 4,096 | 4,126 | 1.3 s |
| 4096 × 4096 | 16,384 | 16,411 | 7.3 s —— 单张图正好顶到 encoder cache 上限 |

一个请求可以放多张图（实测 2 张 256² = 128 图片 token）；它们共用 16,384 token 的 encoder cache，
这 0.06 GiB 是从 KV 池里划出来的。

---

## 4. 实测性能（CMP 170HX 80G，单卡）

| 指标 | 实测值 |
|---|---|
| 显存占用 | 权重 37.71 GiB + KV 池 32.48 GiB + 激活/图 ≈ 总计 **74.9 / 80 GiB（76,710 MiB）** |
| 主机内存 | ngram 表 19.07 GiB pin + 加载期页缓存 ≈ 39 / 46.9 GiB |
| KV cache | fp8_e4m3，池 **2,433,139 tokens**；262,144 上下文下并发 **9.28×**（纯文本档 2,497,752 / 9.53×；bf16 KV 仅 635k） |
| 单流解码 | **173 tok/s**（含首 token）；纯解码 TPOT **4.12 ms ≈ 243 tok/s** |
| 并发吞吐 | c=4 ≈ **493 tok/s**，c=8 ≈ **656 tok/s**（TPOT 8.11 / 12.20 ms） |
| Prefill | **≈ 13,000 tok/s**：8.5k→0.68 s、34.6k→2.58 s、69k→5.23 s、137k→10.6 s |
| MTP 投机 | 接受率 83%(c1)/61%(c4)/45%(c8)，平均接受长度 2.67/2.23/1.91 |
| 启动耗时 | 热启动 ~8.5 分钟（权重 341 s + 草稿 77 s + 图捕获/JIT ~120 s）；冷启动 13~15 分钟 |

> ⚠️ **测 prefill 一定要用唯一内容**：`vllm bench serve --dataset-name random` 同种子生成的
> token 流里，短提示词是长提示词的前缀，按 8k→32k→64k→128k 顺序测会连续命中 prefix cache，
> 得到 22k tok/s 这种物理上不可能的读数。用 `scripts/06-prefill-probe.py`（每次 UUID salt 造
> 唯一内容）测才是真值 ≈13k tok/s。
>
> 另外：prefix cache 本身是真实收益——137k 提示词二次访问 TTFT 仅 0.80 s。测吞吐要排除它，
> 用起来要利用它。

对比参考：仓库 `snailbrainx/qwen4-35b-sm80` 在同一张卡上公布 W4A16 + 全套 sm80 补丁的成绩是
8k 11,095 / 32k 10,481 / 65k 10,301 / 131k 10,028 tok/s。本方案是**官方实现 + FP8，没打任何补丁**，
prefill 反而快 20~30%。

---

## 5. 参数（`config.env` / 环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL` | `models/Qwen4-35B-A3B-FP8` | 权重目录（**必填**） |
| `PORT` / `HOST` | `8080` / `127.0.0.1` | 监听地址；服务无鉴权，别绑 0.0.0.0 暴露公网 |
| `LEN` | `262144` | 上下文。`1048576` = 原生 1M（并发 9.28× → 2.3×） |
| `UTIL` | `0.92` | 显存占比 |
| `SEQS` / `BATCH` | `8` / `8192` | 最大并发 / 每步 token 预算 |
| `KV` | `auto`(bf16) | 1.36M token 池、decode 更快；`fp8_e4m3` 池翻倍到 2.43M |
| `DRAFT` / `DFLASH_TOK` | DFlash2 目录 / `7` | 默认启用 DFlash2 草稿；`DRAFT=` 退回 MTP |
| `MTP` / `SPECTOK` | `mtp` / `2` | MTP 投机解码（`DRAFT` 为空时使用）；`MTP=none` 关闭 |
| `MOE` | `humming` | sm_80 FP8 MoE 后端：`humming`（默认，prefill +6~8%）/ `auto`(Marlin) / `marlin` |
| `ENG_CPU_OFFLOAD` | `true` | ngram 表 pin 主机内存（本方案要求） |
| `ENG_DISK_OFFLOAD` | `false` | 改 `true`：按步从权重文件读，省 19 GiB 主机内存、慢一些 |
| `VISION` | `on` | `on` = 支持图像输入（多占 0.84 GiB 显存、少 6.5 万 KV token）；`off` = `--language-model-only` |

常用组合：

```bash
LEN=1048576 bash scripts/04-serve.sh                 # 1M 上下文（并发 2.4x）
MTP=none bash scripts/04-serve.sh                    # 关投机（省 0.85 GiB 显存，速度降）
ENG_DISK_OFFLOAD=true bash scripts/04-serve.sh       # 主机内存紧张时
KV=auto bash scripts/04-serve.sh                     # bf16 KV（精度对照）
```

---

## 6. 日志与监控面板

### 6.1 日志：`logs/launch_qwen4.log`（sglang 同款格式）

启动脚本把 vLLM 的输出全部经过 `scripts/07-sglang-log.py` 翻译成 sglang 的日志格式，
与参考样本（sglang `--log-level info` 的 launch log）**逐字段对齐**：`[时间戳]` 前缀、
`server_args=ServerArgs(...)`、`Init torch distributed`、`Load weight begin/end`、
`KV Cache is allocated`、`Capture target prefill/verify CUDA graph`、`max_total_num_tokens=`、
`Engine startup timings`、`The server is fired up and ready to roll!`，以及运行期每秒一条的
`Prefill batch, ...` / `Decode batch, ...`。

字段的数据来源写在 `scripts/07-sglang-log.py` 头部注释里（`#new-token`=Δ(prompt−cached)、
`mamba num`=ceil(#full token/mamba_block_size)、`accept len`=Δaccepted/Δdrafts+1 等）。
vLLM 没有对应来源的行（`Mamba Cache is allocated`、DFLASH 专有行）**不输出**，不编数。

原始 vLLM 输出完整保留在 `logs/serve.log`，排查时看它。

有**一种行型是本项目新增的、sglang 原版没有**：加载权重期间每 10% 打一行
`Load weight progress. pct=50%, shards=17/33, elapsed=170.2 s, avail mem=39.1 GB.`，
保证 56 GiB 权重那 6 分钟里日志不会一片空白（上游 sglang 在 `Load weight begin` 和
`Load weight end` 之间什么都不打）。其余行型逐字对齐；`scripts/10-log-parity.py` 会把
这一行标成"参考无此行型"，是有意为之。

两个日志文件**每次启动都会先清空**，因此文件里永远只有本次运行的内容（要留旧日志请先自己拷一份）。

格式自检（需自备一份 sglang 的 launch log 作参考）：

```bash
python scripts/10-log-parity.py ~/sglang-launch.log logs/launch_qwen4.log
```

> 已知行为：启动早期有一段静默（本机实测 `server_args` → `Init torch distributed` 相隔约 30 s，
> 权重加载期间静默 341 s）。sglang 自己在权重加载期间也是静默的（参考样本静默 125 s），
> 差别在于本项目权重 56 GiB 且从 NTFS 读，加载时间更长。

### 6.2 面板：`http://127.0.0.1:8093/`

`dashboard.py` 与 sglang 那套面板同款 UI（状态机 Idle / Reading prompt / Generating / Queued、
Decode/Prefill 实时速率、KV 用量与 token 池、权重显存、GPU 利用率/显存/温度/功耗/PCIe、CPU、磁盘、
配置与在线对话弹窗）。数据源：`/metrics` + `nvidia-smi` + `/proc`，
权重/KV 显存等静态事实来自 `run/engine_facts.json`。

```bash
bash scripts/09-dashboard.sh start    # → http://127.0.0.1:8093/
bash scripts/09-dashboard.sh status
bash scripts/09-dashboard.sh stop
```

---

## 7. 目录结构

```
qwen4-fp8-170hx/
├── README.md                 # English
├── README.zh-CN.md           # 简体中文（本文件）
├── LICENSE
├── install.sh                # 一步安装（= 01 + 02）
├── serve.sh                  # 一步启动（= 04）
├── dashboard.py              # 监控面板
├── config.env.example        # 配置模板（复制成 config.env）
├── versions.txt              # 实测通过的版本组合
├── scripts/
│   ├── 00-mount-model.sh     # 确保权重盘已挂载（自动 udisksctl 挂载）
│   ├── 01-install.sh         # 隔离 venv + vLLM wheel + flashinfer 依赖 + CUDA 软链
│   ├── 02-preflight.sh       # 启动前自检（GPU/端口/磁盘/内存/权重完整性）
│   ├── 03-smoke.sh           # 冒烟：8k 档起 → 对话 → 证据 grep → 停
│   ├── 04-serve.sh           # 启动正式服务（日志管道 + 等就绪）
│   ├── 05-bench.sh           # 并发压测 1/4/8
│   ├── 06-prefill-probe.py   # 干净的 prefill 探针（唯一内容，避开 prefix cache）
│   ├── 07-sglang-log.py      # vLLM → sglang 格式日志翻译器
│   ├── 09-dashboard.sh       # 面板启停
│   ├── 10-log-parity.py      # 日志格式逐字段自检
│   ├── 11-power-profile.py   # 一张表打印 功耗墙 + 时钟 + prefill + TPOT
│   ├── 12-spec-bench.py      # 指定投机宽度下的接受长度 + TPOT
│   ├── 13-vs-reference.py    # 复刻 snailbrainx/qwen4-35b-sm80 的负载，数字可直接对比
│   ├── 14-apply-dflash2-patch.py  # 让 vLLM 的 Qwen4Exp 支持 DFlash2 草稿（可回滚）
│   ├── 99-stop.sh            # 停服 + 等显存释放
│   └── 98-teardown.sh        # 完整回滚（停 + 删目录）
├── docs/
│   ├── ARCHITECTURE.md       # 显存/内存账、FP8-Marlin、PLE offload、启动时间线
│   ├── MEASUREMENTS.md       # 全部实测数据与测量方法（含 prefix cache 陷阱）
│   ├── TROUBLESHOOTING.md    # 踩过的坑，症状 → 根因 → 修法
│   └── *.zh-CN.md            # 上面三份文档的中文版
├── logs/                     # launch_qwen4.log（sglang 格式）、serve.log（原始）
├── run/                      # pidfile、serve-cmd.sh、engine_facts.json
├── cache/                    # triton/torch/hf/flashinfer/uv 缓存（全在本目录）
└── models/                   # 可选：把权重放这里
```

| 命令 | 作用 |
|---|---|
| `bash scripts/00-mount-model.sh` | 权重盘掉了就自动挂回来（启动时也会自动调用） |
| `bash install.sh` | 安装 + 自检 |
| `bash serve.sh` | 启动（后台，等就绪） |
| `bash scripts/99-stop.sh` | 停止（只按本项目 pidfile，不动别人进程） |
| `bash scripts/05-bench.sh` | 压测 |
| `bash scripts/09-dashboard.sh start` | 面板 |
| `YES=1 bash scripts/98-teardown.sh` | 完整回滚 |

---

## 8. 已知限制

1. **主机内存是最紧的一环**：46 GiB 里 19 GiB 被 pin 给 ngram 表。实测 used ≈39 GiB、
   available ≈7 GiB。要跑别的吃内存任务，用 `ENG_DISK_OFFLOAD=true`。
2. **单卡独占**：服务占 75 GiB 显存，和其它 GPU 服务（如 sglang）不能同时跑。
   `scripts/99-stop.sh` 会等显存真正回落后再返回。
3. **不支持多卡/张量并行**：本方案针对单卡 80G 抠出来的内存预算，多卡没有验证。
4. **没有鉴权**：默认绑 `127.0.0.1`。要对外必须自己加反向代理 + 鉴权。
5. **启动慢**（8~15 分钟）：56 GiB 权重逐分片加载 + JIT kernel 编译 + CUDA 图捕获。
   这不是故障；看 `logs/serve.log` 的分片进度。
6. **开视觉会吃掉一点上下文空间**：默认开视觉要多占 0.84 GiB 权重，并从 KV 池划走 16,384 token
   的 encoder cache（0.06 GiB），池子从 2,497,752 降到 2,433,139 token。MTP 草稿层不接受多模态
   embedding，图像请求只用文本部分做草稿（启动时有明确 WARNING）。单张 4096×4096 图就顶满
   encoder cache。
7. **未移植第三方 sm80 性能补丁**：本方案是官方实现 + Marlin FP8 的干净路径。参考仓库的
   整文件替换式补丁绑定各自的镜像/提交，未采用（详见 `docs/ARCHITECTURE.md` §6）。

---

## 9. 回滚

```bash
bash scripts/99-stop.sh            # 停服务（含面板）
bash scripts/98-teardown.sh        # 删目录（YES=1 跳过确认）
```

系统侧零残留：无 apt / 无 docker / 未改系统 python 与 pip / 未改 `~/.bashrc`。
所有 cache 都被重定向到项目目录内（包括 `HF_HOME`、`TRITON_CACHE_DIR`、
`FLASHINFER_WORKSPACE_BASE`、`VLLM_CONFIG_ROOT`），不会污染 `~/.cache`、`~/.config`。

---

## 10. 参考与差异

- [`snailbrainx/qwen4-35b-sm80`](https://github.com/snailbrainx/qwen4-35b-sm80)：
  docker 镜像 + 10 个整文件覆盖补丁，权重用 W4A16。本方案**只借它的参数口径**
  （`--engram-config`、MTP 投机、qwen4 parser、262k 上下文），没采用它的镜像与补丁。
- [`g4bwy/qwen3.8-flash-next-cmp-170hx`](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx)：
  **本方案的主路线来源**——无 docker、uv venv、vLLM mainline + 预编译 cu132 wheel、
  官方 FP8 权重在 170HX 上跑通、PLE 表 pin 主机内存、fp8 KV。它的 9 个补丁针对
  Qwen3.8-Flash-Next 且基于更早的提交（该提交尚未注册 `Qwen4MoeForConditionalGeneration`），
  所以本方案一个补丁都没打，只用了它的方法论。

差异点：单卡、MTP-2（原为 4 卡 PP=4 + MTP-4）、Qwen4Moe 架构、并额外做了
sglang 同款日志与面板。

## License

MIT，见 `LICENSE`。


### 绑定地址

服务默认监听 **`0.0.0.0:8080`**，所以局域网内其它机器可以直接访问 `http://<本机IP>:8080/v1`。
健康检查、指标抓取和面板内部一律走 `127.0.0.1`（loopback），只在本机用也不会出问题。

`PORT` 与 `HOST` 仍可覆盖：

```bash
HOST=127.0.0.1 bash scripts/04-serve.sh     # 只监听本机
PORT=9000 bash scripts/04-serve.sh          # 换端口
```

vLLM 本身**没有鉴权**。如果机器处在不受信任的网络里，要么绑回 loopback（`HOST=127.0.0.1`），
要么在防火墙上只放行可信网段（`sudo ufw allow from 192.168.0.0/24 to any port 8080 proto tcp`）。
