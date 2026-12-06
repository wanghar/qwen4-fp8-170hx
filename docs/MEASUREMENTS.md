**English** | [简体中文](MEASUREMENTS.zh-CN.md)

# Measurements and methodology

Environment: CMP 170HX 80G / sm_80 / driver 615.71.09 / host RAM 46.9 GiB / weights on NTFS3.
Model: Qwen4-35B-A3B-FP8; service flags:
`LEN=262144 UTIL=0.92 SEQS=8 BATCH=8192 KV=fp8_e4m3 MTP=mtp SPECTOK=2`.

## 1. Capacity

| Metric | Value | Source |
|---|---|---|
| Weights in VRAM | 36.87 GiB (vLLM) / 37.08 GiB (nvidia-smi delta) | `Model loading took 36.87 GiB memory` |
| Available KV memory | 33.36 GiB | `Available KV cache memory: 33.36 GiB` |
| KV token pool | **2,497,752 tokens** | `GPU KV cache size: 2,497,752 tokens` |
| Concurrency at 262,144 | **9.53x** | `kv_cache_max_concurrency` |
| bf16 KV comparison | 635,075 tokens (~1/3.9) | measured with `KV=auto` |
| Total VRAM in service | ~75.8 / 80 GiB | nvidia-smi |
| Host RAM | used ~39 GiB (incl. 19.07 GiB pinned), available ~7 GiB | `free -g` |
| Page alignment | attention/mamba block = 2176 tokens | `Setting attention block size to 2176` |

## 2. Decode (`scripts/05-bench.sh`, random 512 in / 256 out, `vllm bench serve`)

| Concurrency | TPOT (ms) | per-stream tok/s | aggregate tok/s | MTP acceptance | accept length |
|---|---|---|---|---|---|
| 1 | 4.12 | ~243 | ~243 | 83.3 % | 2.67 |
| 4 | 8.11 | ~123 | ~493 | 61.5 % | 2.23 |
| 8 | 12.20 | ~82 | ~656 | 45.5 % | 1.91 |

Single-stream end-to-end over HTTP (including TTFT): 470 tokens / 2.71 s ~ **173 tok/s**.

**MTP acceptance is content-dependent**: with the same flags, real text gives 83 % (c=1) and
TPOT 4.12 ms, while purely random token corpora drop to 23 % and TPOT 7.4 ms. Always benchmark with
realistic content.

## 3. Prefill (`scripts/06-prefill-probe.py`, unique content, no cache hits)

| Input tokens | TTFT | Throughput |
|---|---|---|
| 8,552 | 0.68 s | 12,624 tok/s |
| 34,578 | 2.58 s | 13,394 tok/s |
| 68,977 | 5.23 s | 13,190 tok/s |
| 137,377 | 10.64 s | 12,909 tok/s |
| 262,144 (extrapolated) | ~20 s | ~13k tok/s |

### The prefix cache will fool you

`vllm bench serve --dataset-name random` uses a seeded token stream in which **shorter prompts are
prefixes of longer ones**. Measuring 8k -> 32k -> 65k -> 131k -> 261k in sequence hits the cache
every round:

```
measured (WRONG):  65k TTFT 2.75s (23.6k tok/s)  131k 5.64s (23.2k)  261k 11.7s (22.3k)
why it is wrong:   110k tok/s prefill is physically impossible on this card
```

Do it properly: use unique content each round (`06-prefill-probe.py` salts with a UUID), or change
`--seed`/length so prefixes never repeat.

Prefix caching is a real win in production: a 137k prompt served a second time has a TTFT of
**0.80 s**. Exclude it when benchmarking, exploit it in production.

## 4. Comparison with the reference implementation

| Source | 8k | 32k | 65k | 131k |
|---|---|---|---|---|
| snailbrainx/qwen4-35b-sm80 (W4A16 + full sm80 patch set, same card) | 11,095 | 10,481 | 10,301 | 10,028 |
| **this project (FP8, official, 0 patches)** | **12,624** | **13,394** | **13,190** | **12,909** |

That is 20-30 % faster prefill while keeping FP8 weights resident (lower VRAM).

## 5. Functional checks

| Feature | Status | How it was verified |
|---|---|---|
| Non-thinking chat | OK | `enable_thinking=false`; 17x23=391 and 37x89=3293 both correct |
| Thinking mode | OK | `usage.completion_tokens_details.reasoning_tokens ~ 223` (with a 300-token cap) |
| Tool calling | OK | `tool_choice=auto` -> `get_weather{"city":"Beijing"}` |
| Long context | OK | 137k prompt answered; KV pool supports 9.53x at 262k |
| OpenAI compatibility | OK | `/v1/models`, `/v1/chat/completions` (stream, stream_options.include_usage) |

## 6. Startup cost

| Scenario | Duration |
|---|---|
| Warm (caches ready) | ~8.5 min |
| Cold (first run, JIT of flashinfer sampling etc.) | 13-15 min |
| of which weight loading | 341.7 s (33 shards, ~10 s each) |
| of which MTP draft loading | 77.3 s |
