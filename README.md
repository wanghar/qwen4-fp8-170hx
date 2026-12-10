**English** | [简体中文](README.zh-CN.md)

# Qwen4-35B-A3B-FP8 on a single CMP 170HX (80 GB) with vLLM

> Repo: <https://github.com/wanghar/qwen4-fp8-170hx>


Run **Qwen4-35B-A3B-FP8** (56.03 GiB of weights) on **one CMP 170HX** (GA100 / sm_80 / 80 GB):
FP8 weights stay resident in VRAM, the 19 GiB ngram (PLE) table lives in host RAM, fp8 KV cache,
a **DFlash2 drafter** (`humming` MoE backend, BF16 KV by default), MTP as a fallback, **image input**,
262,144 context (1M-capable), OpenAI-compatible API.

No docker, no CUDA compilation, no sudo, no changes to the system python — everything lives in one
directory, and `rm -rf` of that directory is the complete rollback.

```
service    http://127.0.0.1:8080/v1        (OpenAI-compatible, model name qwen4-35b-fp8)
dashboard  http://127.0.0.1:8093/           (live state / throughput / KV / GPU / CPU / disk)
logs       logs/launch_qwen4.log            (sglang-compatible format) + logs/serve.log (raw vLLM)
```

---

## 1. Why this card can hold it (two key facts)

**① FP8 weights are not expanded to BF16 on sm_80.**
The CMP 170HX is a GA100: no FP8 tensor cores. But vLLM has a dedicated path —
`is_fp8_marlin_supported()` only requires `compute_capability >= 7.5`, weights **stay 1 byte per
parameter in VRAM**, and the Marlin kernel dequantizes inside the GEMM. The startup log states it:

```
Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
Weight-only FP8 compression will be used leveraging the Marlin kernel.
moe | 40 | MarlinExperts [w=float8_e4m3fn, a=none] | layers.[0-39].mlp.experts.routed_experts
```

BF16 weights (~74 GiB), or a framework that upcasts FP8 to BF16, would not fit.

**② The 19.07 GiB ngram (PLE) table is pinned in host RAM, not VRAM.**
`--engram-config '{"cpu_offload": true, "disk_offload": false}'` keeps that table in host memory
(measured as anonymous `shared` memory — not `/dev/shm`). After removing it and the vision weights,
only **37 GiB of weights** remain in VRAM:

| Item | Size |
|---|---|
| Weights on disk | 56.03 GiB (F8_E4M3 49.82 + BF16 6.19) |
| … MoE experts | 30.76 GiB |
| … ngram (PLE) table | 19.07 GiB → **host RAM** |
| … attn / hyper-connection | 3.23 GiB |
| … embed + lm_head | 1.89 GiB |
| … vision | 0.83 GiB → VRAM when `VISION=on` (default); `--language-model-only` skips it |
| **Weights actually in VRAM** | **37.71 GiB with vision** (36.87 GiB text-only) |

The model is a hybrid architecture: 40 layers = 10 × (3 × Gated DeltaNet → MoE) + 1 × Qwen Sparse
Attention, 256 experts with 8+1 active per token; native context 1,048,576 (no YaRN needed).

---

## 2. Verified environment

| Item | Value |
|---|---|
| GPU | NVIDIA CMP 170HX, 81920 MiB (80G unlocked), sm_80, PCIe Gen3 x16 |
| Driver | 615.71.09 (CUDA UMD 13.4) |
| Weight storage | NTFS3 (read-only use; venv/cache must live on ext4) |
| Host RAM | 46.9 GiB + 8 GiB swap (**the tightest resource**) |
| System disk | ext4, ≥20 GiB free |
| Weights | `/path/to/Qwen4-35B-A3B-FP8`, 33 shards / 64361 tensors / 56.03 GiB |
| Python | 3.12.3 (inside the venv) |
| Versions | see `versions.txt` (vLLM nightly `0.35.0rc1.dev292+ge7aed8301`, torch 2.14.0+cu132) |

---

## 3. Quick start

### 3.1 Prerequisites

```bash
# 1) NVIDIA driver (CUDA 13.x runtime; this project ships torch's own CUDA 13.2 libs,
#    so a system CUDA toolkit is NOT required)
nvidia-smi                       # card visible, memory.total ≈ 81920 MiB

# 2) python3.12 (only to create the venv; no pip packages needed system-wide)
python3.12 -V

# 3) Disk: ≥20 GiB free on / (venv ≈ 11 GiB + cache ≈ 4 GiB)
df -h /
```

### 3.2 Get the weights (56 GiB, pick one)

```bash
# HuggingFace
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/models/Qwen4-35B-A3B-FP8
# ModelScope (faster in mainland China)
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir /data/models/Qwen4-35B-A3B-FP8
```

> The directory has **no regular `tokenizer.json`** (only `tiktoken.model`, `encoding_qwen4.py`,
> `processing_qwen4.py`, …), so `--trust-remote-code` is mandatory — the scripts already pass it.

### 3.3 Install and serve

```bash
git clone https://github.com/wanghar/qwen4-fp8-170hx.git qwen4-fp8-170hx && cd qwen4-fp8-170hx

cp config.env.example config.env
vi config.env                    # at least set MODEL=/data/models/Qwen4-35B-A3B-FP8

bash install.sh                  # venv + vLLM wheel + deps + preflight (10-30 min by network)
bash serve.sh                    # start in background and wait (13-15 min cold, ~8.5 min warm)
```

### 3.4 Verify

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-fp8",
  "messages": [{"role":"user","content":"What model are you? Also compute 17*23."}],
  "max_tokens": 128, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}'

bash scripts/03-smoke.sh          # or the full smoke test: 8k profile -> chat -> evidence -> stop
```

Image input is enabled by default — see §3.5.

Thinking mode is on by default — `usage.completion_tokens_details.reasoning_tokens` reports the
reasoning budget consumed. Tool calling is enabled
(`--enable-auto-tool-choice --tool-call-parser qwen4`).

## 3.5 Image input (multimodal)

Vision is enabled by **not** passing `--language-model-only` (this repo's default is now `VISION=on`).
The vision tower adds 0.84 GiB of weights, so the KV pool shrinks a little (see §4).

```bash
IMG=$(base64 -w0 photo.jpg)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-fp8",
  "messages": [{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'"$IMG"'"}},
    {"type":"text","text":"What is in this image?"}]}],
  "max_tokens": 256,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

`https://...` URLs work as well. The response reports the image token count:

```json
"prompt_tokens_details": {"multimodal_tokens": {"image": 64}}
```

Image tokens = `(width/32) × (height/32)` (patch 16 × spatial merge 2):

| Resolution | Image tokens | Prompt tokens | Notes |
|---|---|---|---|
| 256 × 256 | 64 | 94 | ~0.5 s end-to-end |
| 512 × 512 | 256 | 286 | |
| 1024 × 1024 | 1,024 | 1,054 | |
| 2048 × 2048 | 4,096 | 4,126 | 1.3 s |
| 4096 × 4096 | 16,384 | 16,411 | 7.3 s — this is the encoder-cache ceiling for one image |

Several images per request work (2 × 256² = 128 image tokens measured); they share the 16,384-token
encoder cache, which is carved out of the KV pool (0.06 GiB).

---

## 4. Measured performance (one CMP 170HX 80G)

| Metric | Value |
|---|---|
| VRAM | weights 37.71 GiB + KV pool 32.48 GiB + activations/graphs ≈ **74.9 / 80 GiB (76,710 MiB)** |
| Host RAM | 19.07 GiB pinned for the ngram table + page cache ≈ 39 / 46.9 GiB |
| KV cache | fp8_e4m3, pool of **2,433,139 tokens**; **9.28×** concurrency at 262,144 (text-only build: 2,497,752 / 9.53×) |
| Single-stream decode | **173 tok/s** end-to-end (incl. TTFT); pure decode TPOT **4.12 ms ≈ 243 tok/s** |
| Aggregate throughput | c=4 ≈ **493 tok/s**, c=8 ≈ **656 tok/s** (TPOT 8.11 / 12.20 ms) |
| Prefill | **≈ 13,000 tok/s**: 8.5k→0.68 s, 34.6k→2.58 s, 69k→5.23 s, 137k→10.6 s |
| MTP acceptance | 83 % (c1) / 61 % (c4) / 45 % (c8); mean accept length 2.67 / 2.23 / 1.91 |
| Startup | warm ~8.5 min (weights 341 s + draft 77 s + graph capture/JIT ~120 s); cold 13-15 min |

> ⚠️ **Always measure prefill with unique content.** `vllm bench serve --dataset-name random`
> generates a seeded token stream in which shorter prompts are prefixes of longer ones; measuring
> 8k→32k→64k→128k back-to-back keeps hitting the prefix cache and yields 22k tok/s, which is
> physically impossible on this card. Use `scripts/06-prefill-probe.py` (UUID-salted unique
> content) to get the honest ≈13k tok/s.
>
> Prefix caching itself is a real win: a 137k-token prompt served a second time has a TTFT of
> **0.80 s**. Exclude it when benchmarking, exploit it in production.

For reference, `snailbrainx/qwen4-35b-sm80` reports 8k 11,095 / 32k 10,481 / 65k 10,301 /
131k 10,028 tok/s on the same card with W4A16 weights plus a full sm80 patch set. This project
uses the **unpatched official implementation with FP8** and is still 20-30 % faster on prefill.

---

## 5. Parameters (`config.env` / environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `models/Qwen4-35B-A3B-FP8` | weight directory (**required**) |
| `PORT` / `HOST` | `8080` / `127.0.0.1` | listen address; there is no auth, never bind 0.0.0.0 on a public host |
| `LEN` | `262144` | context length. `1048576` = native 1M (concurrency 9.28× → 2.3×) |
| `UTIL` | `0.92` | GPU memory utilization |
| `SEQS` / `BATCH` | `8` / `8192` | max concurrent requests / per-step token budget |
| `KV` | `auto` (bf16) | 1.36 M-token pool, faster decode; `fp8_e4m3` doubles the pool to 2.43 M |
| `DRAFT` / `DFLASH_TOK` | the DFlash2 folder / `7` | DFlash2 drafter (default); `DRAFT=` falls back to MTP |
| `MTP` / `SPECTOK` | `mtp` / `2` | MTP speculative decoding, used when `DRAFT` is empty; `MTP=none` disables it |
| `MOE` | `humming` | sm_80 FP8 MoE backend: `humming` (default, +6-8 % prefill), `auto` (Marlin), `marlin` |
| `ENG_CPU_OFFLOAD` | `true` | pin the ngram table in host RAM (required by this recipe) |
| `ENG_DISK_OFFLOAD` | `false` | `true` reads it from the weight file per step: saves 19 GiB host RAM, slower |
| `VISION` | `on` | `on` = image input (+0.84 GiB VRAM, −64.6k KV tokens); `off` = `--language-model-only` |

Common variations:

```bash
LEN=1048576 bash scripts/04-serve.sh                 # 1M context (concurrency 2.4x)
MTP=none bash scripts/04-serve.sh                    # no speculation (frees 0.85 GiB, slower)
ENG_DISK_OFFLOAD=true bash scripts/04-serve.sh       # when host RAM is tight
KV=auto bash scripts/04-serve.sh                     # bf16 KV (precision comparison)
```

---

## 6. Logs and dashboard

### 6.1 Log: `logs/launch_qwen4.log` (sglang-compatible)

`scripts/04-serve.sh` pipes every vLLM line through `scripts/07-sglang-log.py`, which rewrites it in
sglang's launch-log format, field by field against a reference sglang log: the `[timestamp]` prefix,
`server_args=ServerArgs(...)`, `Init torch distributed`, `Load weight begin/end`,
`KV Cache is allocated`, `Capture target prefill/verify CUDA graph`, `max_total_num_tokens=`,
`Engine startup timings`, `The server is fired up and ready to roll!`, and — at runtime — one
`Prefill batch, ...` / `Decode batch, ...` line per second.

Where each field comes from is documented in the header of `scripts/07-sglang-log.py`
(`#new-token` = Δ(prompt−cached), `mamba num` = ceil(#full token/mamba_block_size),
`accept len` = Δaccepted/Δdrafts+1, ...). Lines that have no data source in vLLM
(`Mamba Cache is allocated`, DFLASH-specific lines) are **omitted, never fabricated**.

The raw vLLM output is kept verbatim in `logs/serve.log` — look there when debugging.

One line type is **our addition, not sglang's**: while weights load, `Load weight progress.
pct=50%, shards=17/33, elapsed=170.2 s, avail mem=39.1 GB.` is printed at every 10 %, so the
log is never silent for the ~6 minutes a 56 GiB checkpoint takes (upstream sglang prints
nothing between `Load weight begin` and `Load weight end`). Everything else is byte-compatible;
`scripts/10-log-parity.py` flags this line as reference-absent on purpose.

Both log files are **truncated at every startup**, so they only ever contain the current run
(save a copy first if you need to keep an old one).

Format check (bring your own sglang launch log as the reference):

```bash
python scripts/10-log-parity.py ~/sglang-launch.log logs/launch_qwen4.log
```

> Known behavior: the log is silent early in startup (on this machine ~30 s between `server_args`
> and `Init torch distributed`, and 341 s while the weights load). sglang behaves the same way —
> its own log is silent for 125 s during weight loading; here the 56 GiB on NTFS simply takes longer.

### 6.2 Dashboard: `http://127.0.0.1:8093/`

`dashboard.py` shares the UI of the sglang dashboard (state machine Idle / Reading prompt /
Generating / Queued, live decode/prefill rates, KV usage and token pool, weight VRAM, GPU util /
memory / temperature / power / PCIe, CPU, disk, plus config and chat dialogs). Data sources: the
`/metrics` endpoint, `nvidia-smi`, `/proc`; static facts (weight/KV VRAM) come from
`run/engine_facts.json`.

```bash
bash scripts/09-dashboard.sh start    # -> http://127.0.0.1:8093/
bash scripts/09-dashboard.sh status
bash scripts/09-dashboard.sh stop
```

---

## 7. Layout

```
qwen4-fp8-170hx/
├── README.md                 # English (this file)
├── README.zh-CN.md           # 简体中文
├── LICENSE
├── install.sh                # one-step install (= 01 + 02)
├── serve.sh                  # one-step serve   (= 04)
├── dashboard.py              # monitoring dashboard
├── config.env.example        # config template (copy to config.env)
├── versions.txt              # verified version combination
├── scripts/
│   ├── 00-mount-model.sh     # ensure the weights volume is mounted (auto udisksctl mount)
│   ├── 01-install.sh         # isolated venv + vLLM wheel + flashinfer deps + CUDA symlinks
│   ├── 02-preflight.sh       # pre-start checks (GPU/ports/disk/RAM/weight integrity)
│   ├── 03-smoke.sh           # smoke test: 8k profile -> chat -> evidence grep -> stop
│   ├── 04-serve.sh           # start the service (log pipeline + readiness wait)
│   ├── 05-bench.sh           # concurrency 1/4/8 benchmark
│   ├── 06-prefill-probe.py   # honest prefill probe (unique content, bypasses prefix cache)
│   ├── 07-sglang-log.py      # vLLM -> sglang-format log translator
│   ├── 09-dashboard.sh       # dashboard start/stop/status
│   ├── 10-log-parity.py      # field-by-field log format self-check
│   ├── 11-power-profile.py   # power cap + clock + prefill + TPOT in one table
│   ├── 12-spec-bench.py      # acceptance length + TPOT at a given speculative width
│   ├── 13-vs-reference.py    # the workload of snailbrainx/qwen4-35b-sm80, so numbers are comparable
│   ├── 14-apply-dflash2-patch.py  # let vLLM's Qwen4Exp use the DFlash2 drafter (reversible)
│   ├── 99-stop.sh            # stop + wait for VRAM release
│   └── 98-teardown.sh        # full rollback (stop + delete directory)
├── docs/
│   ├── ARCHITECTURE.md       # memory accounting, FP8-Marlin, PLE offload, startup timeline
│   ├── MEASUREMENTS.md       # all measurements + methodology (incl. the prefix-cache trap)
│   ├── TROUBLESHOOTING.md    # every pitfall hit here: symptom -> cause -> fix
│   └── *.zh-CN.md            # Chinese versions of the three docs / 三份文档的中文版
├── logs/                     # launch_qwen4.log (sglang format), serve.log (raw)
├── run/                      # pidfile, serve-cmd.sh, engine_facts.json
├── cache/                    # triton/torch/hf/flashinfer/uv caches, all inside this directory
└── models/                   # optional: put the weights here
```

| Command | Purpose |
|---|---|
| `bash scripts/00-mount-model.sh` | mount the weights volume if it dropped off (also automatic) |
| `bash install.sh` | install + preflight |
| `bash serve.sh` | start in background and wait until ready |
| `bash scripts/99-stop.sh` | stop (only this project's pidfile, never anyone else's processes) |
| `bash scripts/05-bench.sh` | benchmark |
| `bash scripts/09-dashboard.sh start` | dashboard |
| `YES=1 bash scripts/98-teardown.sh` | full rollback |

---

## 8. Known limitations

1. **Host RAM is the bottleneck**: 19 GiB of the 46 GiB is pinned for the ngram table; measured
   used ≈39 GiB, available ≈7 GiB. Use `ENG_DISK_OFFLOAD=true` if you need RAM elsewhere.
2. **Single GPU only**: the service occupies 75 GiB of VRAM, so it cannot coexist with other GPU
   services (e.g. an sglang stack). `scripts/99-stop.sh` waits for VRAM to actually drop.
3. **No multi-GPU / tensor parallelism**: the budget was tuned for one 80 GB card; multi-GPU is
   untested here.
4. **No authentication**: binds `127.0.0.1` by default. Put a reverse proxy with auth in front
   before exposing it.
5. **Slow startup** (8-15 min): 56 GiB of shards + JIT kernel compilation + CUDA graph capture.
   This is normal — watch shard progress in `logs/serve.log`.
6. **Vision costs a little context room**: enabling it (the default) adds 0.84 GiB of weights and
   carves a 16,384-token encoder cache (0.06 GiB) out of the KV pool, so the pool drops from
   2,497,752 to 2,433,139 tokens. The MTP drafter does not accept multimodal embeddings, so image
   requests are drafted from text-only inputs (a startup warning says so). One 4096×4096 image
   already fills the whole encoder cache.
7. **Third-party sm80 performance patches are not included**: this is the clean path (official
   implementation + Marlin FP8). The reference repos distribute whole-file replacement patches tied
   to their own images/commits — see `docs/ARCHITECTURE.md` section 7.

---

## 9. Rollback

```bash
bash scripts/99-stop.sh            # stop service (and dashboard)
bash scripts/98-teardown.sh        # delete the directory (YES=1 skips the prompt)
```

Nothing leaks into the system: no apt, no docker, no system python/pip changes, no `~/.bashrc`
edits. Every cache is redirected into the project directory (`HF_HOME`, `TRITON_CACHE_DIR`,
`FLASHINFER_WORKSPACE_BASE`, `VLLM_CONFIG_ROOT`), so `~/.cache` and `~/.config` stay clean.

---

## 10. References and differences

- [`snailbrainx/qwen4-35b-sm80`](https://github.com/snailbrainx/qwen4-35b-sm80): docker image +
  10 whole-file patches, W4A16 weights. Only its parameter conventions were borrowed
  (`--engram-config`, MTP speculation, the qwen4 parser, 262k context); neither its image nor its
  patches are used.
- [`g4bwy/qwen3.8-flash-next-cmp-170hx`](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx):
  **the main lineage of this project** — no docker, uv venv, mainline vLLM with a prebuilt cu132
  wheel, official FP8 weights running on the 170HX, PLE table pinned in host RAM, fp8 KV. Its nine
  patches target Qwen3.8-Flash-Next on an older commit that does not yet register
  `Qwen4MoeForConditionalGeneration`, so this project carries **zero patches** and only reuses its
  methodology.

Differences: single GPU, MTP-2 (vs. 4-GPU PP=4 + MTP-4), the `Qwen4Moe` architecture, and the added
sglang-compatible log plus dashboard.

## License

MIT — see `LICENSE`.


### Bind address

The server listens on **`0.0.0.0:8080`** by default, so other machines on the LAN can reach
`http://<host-ip>:8080/v1`. Health checks, metrics scraping and the dashboard all talk to
`127.0.0.1` internally (loopback), so nothing breaks if you keep it local.

`PORT` and `HOST` are still overridable:

```bash
HOST=127.0.0.1 bash scripts/04-serve.sh     # loopback only
PORT=9000 bash scripts/04-serve.sh          # different port
```

vLLM itself has **no authentication**. If the machine is on an untrusted network, either bind
loopback (`HOST=127.0.0.1`) or make sure the firewall only lets trusted hosts reach 8080
(`sudo ufw allow from 192.168.0.0/24 to any port 8080 proto tcp`).
