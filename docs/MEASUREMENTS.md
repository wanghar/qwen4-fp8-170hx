**English** | [简体中文](MEASUREMENTS.zh-CN.md)

# Measurements and methodology

Environment: CMP 170HX 80G / sm_80 / driver 615.71.09 / host RAM 46.9 GiB / weights on NTFS3.
Model: Qwen4-35B-A3B-FP8; service flags:
`LEN=262144 UTIL=0.92 SEQS=8 BATCH=8192 KV=fp8_e4m3 MTP=mtp SPECTOK=2`.

## 1. Capacity

| Metric | Value | Source |
|---|---|---|
| Weights in VRAM | **37.71 GiB with vision** / 36.87 GiB text-only | `Model loading took 37.71 GiB memory` |
| Encoder cache | 16,384 image tokens (0.06 GiB, taken from the KV pool) | `Encoder cache can hold 16384 tokens ...` |
| Available KV memory | **32.48 GiB with vision** (33.36 GiB text-only) | `Available KV cache memory: 32.48 GiB` |
| KV token pool | **2,433,139 tokens with vision** / 2,497,752 text-only | `GPU KV cache size: 2,433,139 tokens` |
| Concurrency at 262,144 | **9.28x with vision** / 9.53x text-only | `Maximum concurrency for 262,144 tokens per request: 9.28x` |
| bf16 KV comparison | 635,075 tokens (~1/3.9) | measured with `KV=auto` |
| Total VRAM in service | **76,710 / 81,920 MiB** | nvidia-smi |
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

## 3.1 Power cap — read this before comparing any tok/s

The CMP 170HX is a 300 W-class passive card. Its **enforced power limit** is what decides SM clock,
and prefill is compute-bound, so the limit moves prefill almost linearly while leaving decode alone:

| Power cap | SM clock under load | Throttle reason | Prefill 8k / 32k / 136k | Decode TPOT |
|---|---|---|---|---|
| **250 W** (driver default) | 1275–1320 MHz | none (`0x0`) | 16,261 / 16,043 tok/s | — |
| **200 W** (`sudo nvidia-smi -pl 200`) | 945–1020 MHz | `0x4` SW Power Cap | **13,168 / 13,635 / 13,087 tok/s** | 5.5 ms ≈ 181 tok/s |

Measured with `scripts/11-power-profile.py` (unique nonce per request, `cached_tokens=0`).
Throughput ratio 1.23x matches the clock ratio 1.27x, i.e. linear as expected for a compute-bound
phase. **Never publish a tok/s number without the cap and the clock it was measured at.**

```bash
sudo nvidia-smi -pl 200          # cap it (needs root; lost on reboot)
sudo nvidia-smi -pl 250          # back to default
python scripts/11-power-profile.py        # cap + clock + prefill + TPOT in one table
python scripts/11-power-profile.py --quick
```

`nvidia-smi --query-gpu=power.limit` has been observed reporting a bogus 300 W on this card while
`nvidia-smi -q -d POWER` correctly reported 200 W — trust `-q -d POWER`, the throttle-reason bitmask
and the measured `power.draw`, not the one-line query.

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

## 3.2 Speculative width (`num_speculative_tokens`) — MTP 2 vs 3

Measured with `scripts/12-spec-bench.py`: greedy decoding, a fixed 3-prompt workload, a fresh nonce
per request so `cached_tokens=0`. Everything else identical (`fp8` weights, `fp8_e4m3` KV, 262k ctx,
200 W power cap, `sm` clock ~1140–1410 MHz during the runs).

| Width | accept_len | TPOT (5 / 1 samples) | decode | verdict |
|---|---|---|---|---|
| **2** (default) | 2.40 – 2.48 | 4.08, 4.34, 4.57, 4.57, 4.57 ms | 219 – 245 tok/s | ✅ keep |
| 3 | 2.468 | 4.98 ms | 201 tok/s | ❌ no gain |

Widening MTP from 2 to 3 forwards the MTP layer a third time on every step, but the extra draft token
is almost never accepted, so the acceptance length stays put (2.40–2.48 → 2.468) while the per-step
cost rises. **Width 2 is the optimum here** and widening to 4 can only be worse.

Caveat on the magnitude: this workload is 3 prompts × 256 tokens, and repeated MTP/2 runs spread over
4.08–4.57 ms (≈ 12 %), so treat the gap to width 3 (typically 4.57 → 4.98 ms, ≈ 9 %) as directional,
not precise. For anything important, run the harness several times and compare medians.

```bash
SPECTOK=3 bash scripts/04-serve.sh     # experiment; revert with plain `bash scripts/04-serve.sh`
python scripts/12-spec-bench.py --tag mtp3
```

Always report acceptance numbers together with the power cap **and** the speculative width:
a wider window mechanically lowers `accept_rate` at the same `accept_len`, so `accept_rate` alone
invites the wrong conclusion.

## 3.3 DFlash2 drafter, `humming` MoE backend and BF16 KV (on reference-style workload)

Measured with `scripts/13-vs-reference.py`, which reproduces the workload of
[snailbrainx/qwen4-35b-sm80](https://github.com/snailbrainx/qwen4-35b-sm80) so the numbers land in its table:
`lists` = "count from 1 to 200", `code` = one Python task, `prose` = explain a hash map, 400 tokens each,
temperature 0, thinking off; **whole** includes TTFT, **stream** is after the first token. One CMP 170HX at
**300 W**, official FP8 weights, 262k ctx, `max-num-seqs 8`, vision on.

| Round | MoE backend | Drafter | KV | 1u lists / code / prose (whole) | 8u lists / code / prose | prefill 8k / 32k | TPOT | accept_len |
|---|---|---|---|---:|---:|---:|---:|---:|
| A | default (Marlin) | MTP ×2 | fp8 | 236 / 222 / 209 | 1369 / 1159 / 1074 | 15,345 / 16,444 | 4.48 ms | 2.36 |
| B | **humming** | MTP ×2 | fp8 | 209 / 217 / 215 | 1286 / 1172 / 1093 | **16,536 / 17,382** | 4.37 ms | 2.43 |
| C | humming | **DFlash2 ×7** | fp8 | 390 / 440 / 315 | 2429 / 1884 / 1272 | 16,774 / 17,740 | 3.29 ms | 3.65 |
| **D** | humming | **DFlash2 ×7** | **bf16** | **543 / 499 / 308** | **2503 / 2088 / 1251** | 16,766 / 16,263 | **3.07 ms** | **3.68** |

**Power caveat:** these four rounds ran at a **300 W** cap (`nvidia-smi -q -d POWER` reports `Current Power Limit: 300 W`;
the card's default is 250 W), while the reference repo's FP8 rows are at **180 W**. Most of the prefill advantage
(16.8k vs 11.7k) is that extra budget — locally, 200 W -> 250 W alone buys ~+23 % prefill. Decode is bandwidth-bound and
barely moves with the cap, so the decode comparison stands; for a strict comparison, re-run with the cap set to 180 W.

What each step bought, on the fixed `12-spec-bench.py` set (separate from the table above):

- **B (humming MoE):** prefill **+6…+8 %**, decode unchanged (4.48 → 4.37 ms, inside noise). Free: same weights, one flag.
- **C (DFlash2 ×7):** TPOT 4.37 → 3.29 ms (**−25 %**), accept length 2.43 → 3.65. On the `lists` workload the drafter
  accepts **91 %** of its tokens (AL 7.38); on prose it accepts 38 % (AL 3.67).
- **D (BF16 KV):** TPOT 3.29 → 3.07 ms, 1u `lists` 390 → 543 tok/s. Cost: KV capacity **2.43 M → 1.36 M tokens**
  (`9.3x` → `5.2x` of 262k). 32k prefill moves the other way (17.7k → 16.3k tok/s) — single samples, treat as noise.
- Cumulative A → D: 1u `lists` **2.3x**, `code` **2.2x**, `prose` **1.5x**; 8u `lists` **1.8x**, `code` **1.8x**, `prose` **1.2x**.

Against the reference repo's own FP8 + Humming + 170HX-tuning row (180 W): 1u `lists` 543 vs 615 (88 %), `code` 499 vs 514
(97 %), `prose` 308 vs 266 (**116 %**); 8u `lists` 2503 vs 2546, `code` 2088 vs 1506 (**139 %**), `prose` 1251 vs 964
(**130 %**); cold prefill 16.8k vs 11.7k. So the departure from their recipe — no `sm80_marlin_v3` INT8 `lm_head`,
no W8A16 draft Marlin, no fused hyper-connection/QSA kernels — costs us ~12 % on the acceptance-friendly `lists`
workload and nothing on the rest, at 200 W instead of 180 W.

### Enabling it

```bash
# one-time: teach vLLM that Qwen4Exp may use a DFlash drafter (guard + aux hidden-state taps)
python scripts/14-apply-dflash2-patch.py

# serve — this is now the default profile (humming + DFlash2 + BF16 KV)
bash scripts/04-serve.sh

# fall back to MTP-2, or ask for the bigger fp8 KV pool:
DRAFT= bash scripts/04-serve.sh
KV=fp8_e4m3 bash scripts/04-serve.sh
```

The patch edits two files inside the installed vLLM (`model_executor/models/config.py`, `models/qwen4_exp/nvidia/model.py`),
keeps `.orig` backups next to itself in `run/c-dflash-backup/`, and reverts with `--revert`. Re-apply after any vLLM
reinstall. The drafter is verified by the target, so output equivalence is preserved: greedy spot checks (`48*37 = 1776`,
capitals, arithmetic) match the MTP build.

## 4. Comparison with the reference implementation

| Source | 8k | 32k | 65k | 131k |
|---|---|---|---|---|
| snailbrainx/qwen4-35b-sm80 (W4A16 + full sm80 patch set, same card) | 11,095 | 10,481 | 10,301 | 10,028 |
| **this project (FP8, official, 0 patches)** | **12,624** | **13,394** | **13,190** | **12,909** |

That is 20-30 % faster prefill while keeping FP8 weights resident (lower VRAM).

## 4.1 Vision (image input enabled)

Image tokens follow `(width/32) x (height/32)`; end-to-end times are one request with a short answer,
temperature 0, `enable_thinking=false`, on an otherwise idle server:

| Resolution | Image tokens | Prompt tokens | End-to-end |
|---|---|---|---|
| 256 x 256 | 64 | 94 | 0.65 s |
| 512 x 512 | 256 | 286 | 0.37 s |
| 1024 x 1024 | 1,024 | 1,054 | 0.42 s |
| 2048 x 2048 | 4,096 | 4,126 | 1.32 s |
| 4096 x 4096 | 16,384 | 16,411 | 7.26 s (encoder-bound, exactly fills the encoder cache) |

- Two images in one request work: 2 x 256x256 = 128 image tokens, answered correctly.
- Accuracy spot check: a 256x256 test image with a red square top-left, a blue square bottom-right and
  a digit "7" bottom-left was described correctly (colors, positions and the digit).
- Text-only throughput is unaffected by loading the vision tower: a 116-token completion ran at
  ~141 tok/s end-to-end (including TTFT).
- MTP speculation keeps running for text; for image requests the drafter receives text-only inputs
  (`Draft model Qwen4ExpMTP does not support external multimodal embeddings ...`).

## 5. Functional checks

| Feature | Status | How it was verified |
|---|---|---|
| Non-thinking chat | OK | `enable_thinking=false`; 17x23=391 and 37x89=3293 both correct |
| Thinking mode | OK | `usage.completion_tokens_details.reasoning_tokens ~ 223` (with a 300-token cap) |
| Tool calling | OK | `tool_choice=auto` -> `get_weather{"city":"Beijing"}` |
| Long context | OK | 137k prompt answered; KV pool supports 9.28x at 262k with vision |
| Image input | OK | 64-16,384 image tokens; multi-image per request; see §4.1 |
| OpenAI compatibility | OK | `/v1/models`, `/v1/chat/completions` (stream, stream_options.include_usage) |

## 6. Startup cost

| Scenario | Duration |
|---|---|
| Warm (caches ready) | ~8.5 min |
| Cold (first run, JIT of flashinfer sampling etc.) | 13-15 min |
| of which weight loading | 341.7 s (33 shards, ~10 s each) |
| of which MTP draft loading | 77.3 s |
