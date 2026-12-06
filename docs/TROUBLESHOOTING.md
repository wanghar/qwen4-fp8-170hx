**English** | [简体中文](TROUBLESHOOTING.zh-CN.md)

# Troubleshooting (every pitfall actually hit here)

## During install

### Dependency install hangs
Symptom: `uv pip install` sits on `nvidia-nccl-cu13` or another large wheel.
Cause: default PyPI is slow from some regions, and the nccl wheel is ~300 MB.
Fix:
```bash
# 1) use mirrors (the script already configures two indexes)
# 2) pre-download wheels into dl/ so uv can hit them via --find-links
pip download nvidia-nccl-cu13==<version> -d dl/ -i https://mirrors.aliyun.com/pypi/simple/
bash scripts/01-install.sh
```

### `pkill` kills your own shell
Symptom: after `pkill -f "uv pip install"` your own terminal/job dies too.
Cause: `pkill -f` matches the command line of the shell that issued it.
Fix: kill by pid, or split the pattern:
```bash
ps -eo pid,cmd | awk -v p="boo""tstrap/bin/uv" '$0 ~ p {print $1}' | xargs -r kill
```

## During startup

### Startup hangs on a HuggingFace connection (SYN-SENT)
Symptom: no output for minutes; `ss` shows a SYN-SENT connection to huggingface.co.
Cause: the deprecated `python -m vllm.entrypoints.openai.api_server` entrypoint resolves the
tokenizer online.
Fix: **use `vllm serve`** (the scripts do) and set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

### `FlashInfer kernels are disabled` / sampling falls back to PyTorch
Symptom: `FlashInfer is not available ... flashinfer-cubin is not installed`.
Cause: the venv lacks `flashinfer-cubin` (JIT needs it plus `ninja`).
Fix:
```bash
.venv/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ ninja flashinfer-cubin==0.6.13
```
Afterwards the log shows `Using FlashInfer for top-p & top-k sampling`.

### JIT fails with `cannot find -lcudart`
Cause: torch's nvidia packages only ship `libcudart.so.13`, with no unversioned symlink.
Fix (`01-install.sh` does this automatically):
```bash
SITE=$(.venv/bin/python -c 'import site;print(site.getsitepackages()[0])')
ln -sfn libcudart.so.13 $SITE/nvidia/cu13/lib/libcudart.so
ln -sfn lib $SITE/nvidia/cu13/lib64
```

### `~/.cache/flashinfer` or `~/.config/vllm` gets created
Cause: those tools ignore `XDG_CACHE_HOME`.
Fix (handled by the scripts):
```bash
export FLASHINFER_WORKSPACE_BASE=$ROOT/cache   # note: FLASHINFER_CACHE_DIR is ignored on Linux
export VLLM_CONFIG_ROOT=$ROOT/cache/config/vllm
```

### OOM on host RAM near the end of weight loading
Cause: the 19 GiB pinned ngram table plus weight page cache exhaust 46 GiB.
Fix: `ENG_DISK_OFFLOAD=true bash scripts/04-serve.sh` (do not pin the table), or drop page caches
first (needs root): `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`.

### Absurd weight-VRAM figure in the log after a restart
Symptom: `Load weight end ... mem usage=3.26 GB` instead of ~36-37 GB.
Cause: the new instance started while the previous one was still releasing VRAM, so the baseline
sample was inflated.
Fix: `scripts/99-stop.sh` now waits until VRAM drops below 2 GiB. Check manually before restarting:
```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # should be < 2000 MiB
```

## During operation

### Prefill looks impossibly fast (22k+ tok/s)
Cause: prefix cache hits because `--dataset-name random` reuses a seeded stream (shorter prompts are
prefixes of longer ones).
Fix: use `scripts/06-prefill-probe.py` (unique content); see `MEASUREMENTS.md` section 3.

### `vllm bench serve` hangs before starting
Cause: no `--tokenizer`, so it tries to fetch one online.
Fix: `--tokenizer "$MODEL" --trust-remote-code` (the script passes it) and `HF_HUB_OFFLINE=1`.

### `model not found`
Cause: the request's `model` differs from `--served-model-name`.
Fix: use the `NAME` value from `config.env` (default `qwen4-35b-fp8`).

### Tokenizer errors / garbage output on short prompts
Cause: this checkpoint has no regular tokenizer, only `tiktoken.model` + `encoding_qwen4.py`.
Fix: `--trust-remote-code` is mandatory (the scripts pass it); on success the log prints
`Using tiktoken-based tokenizer`.

### Weight loading takes 341 s - can it be faster?
Cause: 56 GiB read from NTFS3 at ~165 MB/s.
Option: copy the weights to ext4 or a local NVMe (needs >=60 GiB) to save 1-2 minutes. Anything
beyond that is not a path this project has validated.

## Logs and dashboard

### The log is silent for ~30 s early in startup
Cause: the translator only emits lines at event boundaries - the same as sglang, which is silent for
125 s during weight loading. Here loading takes 341 s, so the silence is longer. To confirm progress,
watch shard percentages in `logs/serve.log` or the dashboard on 8093.

### Dashboard port is taken
```bash
DASH_PORT=8094 bash scripts/09-dashboard.sh start
```

### Dashboard shows `kv_gb` / `weights_gb` as 0
Cause: `run/engine_facts.json` is missing (service never started successfully, or an old version).
Fix: start the service once; the file is written on startup.
