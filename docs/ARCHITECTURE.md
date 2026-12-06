**English** | [简体中文](ARCHITECTURE.zh-CN.md)

# Architecture and memory accounting

## 1. Hardware and model

| Item | Value |
|---|---|
| GPU | CMP 170HX = GA100, **sm_80**, 81920 MiB (80G unlocked), PCIe Gen3 x16, power limit 200-300 W |
| Driver | 615.71.09 (CUDA UMD 13.4); no system CUDA toolkit needed (torch in the venv ships cu132 libs) |
| Model | Qwen4-35B-A3B-FP8: 40 layers = 10 x (3 x Gated DeltaNet -> MoE) + 1 x Qwen Sparse Attention; vision tower (patch 16, spatial merge 2) |
| Experts | 256 routed, 8 + 1 shared active per token; includes an MTP speculative layer |
| Context | native 1,048,576 (no YaRN) |
| Weights | 33 shards / 64361 tensors / 56.03 GiB (F8_E4M3 49.82 + BF16 6.19) |

## 2. Memory accounting (why 56 GiB of weights fits in an 80 GB card)

```
on disk 56.03 GiB
|- ngram (PLE) table 19.07 GiB --------> host RAM (pinned, zero VRAM)
|- vision weights     0.83 GiB --------> VRAM when VISION=on (default); --language-model-only skips it
`- the rest ~36.1 GiB ----------------> resident in VRAM (FP8, 1 byte/param)
                                          vLLM reports 37.71 GiB with vision / 36.87 GiB text-only
VRAM budget (--gpu-memory-utilization 0.92 -> 72.95 GiB), vision ON:
|- weights             37.71 GiB
|- KV cache pool       32.48 GiB  -> 2,433,139 tokens (fp8_e4m3), 9.28x at 262k
|- encoder cache       0.06 GiB   -> 16,384 image tokens, carved out of the KV pool
`- activations/workspace/graphs    -> measured total 76,710 MiB / 81,920 MiB
vision OFF: weights 36.87 GiB, KV pool 33.36 GiB -> 2,497,752 tokens, 9.53x
```

Breakdown by weight class (GiB): MoE experts 30.76, PLE table 19.07 (-> host), attn/hyper-connection
3.23, embed + lm_head 1.89, vision 0.83, shared 0.24.

## 3. How FP8 runs on sm_80

- `is_fp8_marlin_supported()` checks `has_device_capability(75)` (not 89), so sm_80 qualifies.
- Weights **stay fp8 in VRAM**; `MarlinFP8ScaledMMLinearKernel` handles `kFp8Static128BlockSym`
  (128x128 block symmetric quantization) dequantizing GEMMs; MoE goes through `MarlinExperts`.
- Evidence from the startup log:
  ```
  WARNING marlin_utils_fp8.py:222 Your GPU does not have native support for FP8 computation
          but FP8 quantization is being used. Weight-only FP8 compression will be used ...
  INFO    utils.py:415  moe | 40 | MarlinExperts [w=float8_e4m3fn, a=none] | layers.[0-39]...
  ```
- Cost: MoE activations run unquantized (`MarlinExperts runs ... activations as unquantized`), i.e.
  compute is BF16. sm_80 has no FP8 tensor cores anyway: not a loss, but the only viable path.

## 4. Host-side offload of the ngram (PLE) table

- Switch: `--engram-config '{"cpu_offload": true, "disk_offload": false}'` ->
  `EngramConfig(cpu_offload=True, disk_offload=False)`.
- Measured: the ~19 GiB table appears as **anonymous shared memory** (the `shared` column of `free`);
  `/dev/shm` stays at 12 KiB, so it is pinned ordinary RAM, not tmpfs.
- The table is gathered by token ngram index over PCIe Gen3 x16 - one of the defining performance
  characteristics of this recipe (repetitive content hits it more favourably).
- When host RAM is short: `ENG_DISK_OFFLOAD=true` reads it from the weight files per step and relies
  on the page cache (noticeably slower on an NTFS volume).
- `VLLM_USE_THP` / the `use_thp` field exist but were not enabled here (default false).

## 4.1 Vision path and encoder cache

- Turning vision on is simply **omitting** `--language-model-only`; the 0.83 GiB vision tower is then
  part of the loaded weights (37.71 GiB total).
- Image tokens: `(width/32) x (height/32)` — patch size 16 with spatial merge 2. A 256x256 image is
  64 tokens, 1024x1024 is 1,024, and 4096x4096 is 16,384.
- vLLM sizes the multimodal encoder cache from the largest single item and takes it out of the KV
  budget: `Encoder cache can hold 16384 tokens of image embeddings across requests (0.06 GiB, taken
  from the KV cache)`. Several images share that budget (two 256x256 images = 128 tokens together).
- `qwen_vl_triton_warmup.py` pre-warms position-embedding and rotary kernels on grids
  `[(1,16,16), (1,16,2), (1,2,16), (1,2,2)]` at startup, so the first image request is not a cold JIT.
- The MTP drafter is text-only: `Draft model Qwen4ExpMTP does not support external multimodal
  embeddings. Embeddings from the target model will not be passed to the drafter; using text-only
  draft inputs instead.` Speculation still runs, it just cannot see the image embeddings.

## 5. KV cache and the hybrid architecture

- `--kv-cache-dtype fp8_e4m3` grows the pool from 635,075 tokens (bf16, text-only build) to
  **2,497,752 tokens** text-only / **2,433,139 tokens with vision**.
- vLLM puts GDN mamba state and attention KV in **the same page pool**: startup logs
  `Setting attention block size to 2176 tokens` and `Padding mamba page size by 2.26%` so both sides
  share a page size; layout is BLNHC.
- Hence the concurrency ceiling at 262,144 context: 2,433,139 / 262,144 ~ **9.28x** with vision
  (9.53x text-only) — `kv_cache_max_concurrency` on the dashboard.
- Essentially all VRAM tuning reduces to one degree of freedom: how much is left for the pool after
  the fixed 37 GiB of weights. `UTIL` (fraction), `LEN` (per-request ceiling) and `KV` (bytes/token)
  trade off against each other.

## 6. Startup timeline (warm ~ 8.5 min)

| Phase | Time | Notes |
|---|---|---|
| process start -> `world_size=1` | ~30 s | config parsing, tokenizer load, EngineCore spawn |
| target weights, 33 shards | ~341 s | 56 GiB read from NTFS, ~9-11 s per shard |
| MTP draft weights | ~77 s | second load pass over the same checkpoint (0.85 GiB of tensors) |
| KV sizing + JIT warmup | ~60 s | flashinfer sampling JIT, GDN/QSA warmup |
| CUDA graph capture | ~6 s | breakable prefill grid + decode/verify grids |
| API ready | ~20 s | uvicorn up, `/health` returns 200 |

Cold start (first ever run) adds compilation of the flashinfer sampling module etc.: 13-15 min.

## 7. Differences from the two reference repositories

| | snailbrainx/qwen4-35b-sm80 | g4bwy/qwen3.8-flash-next-cmp-170hx | this project |
|---|---|---|---|
| Runtime | docker image `vllm/vllm-openai:qwen4` | uv venv + mainline vLLM | uv venv + nightly vLLM wheel |
| Weights | W4A16 | official FP8 | official FP8 |
| GPUs | 1 | 4 (PP=4) | 1 |
| Speculation | DFlash2 | DFlash, MTP-4 | MTP-2 |
| Patches | 10 whole-file replacements | 9 patches (older commit) | **0** |
| ngram table | host RAM | host RAM | host RAM |
| Log / dashboard | - | - | sglang-compatible log + dashboard |

Why no patches: repo1's patches are whole-file replacements tied to its own image build; repo2's
patches target Qwen3.8-Flash-Next (`Qwen4Exp`) on a baseline commit that does not yet register
`Qwen4MoeForConditionalGeneration`. This project pins the first commit that has all three of
"Qwen4Moe registered", "`--engram-config`", and a prebuilt cu132 wheel.
