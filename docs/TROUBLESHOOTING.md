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

## The weights volume is not mounted

`HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'` at startup usually means the
weights disk disappeared: vLLM fell back to treating the path as a Hugging Face repo id.

A mount made by `udisks` is *transient* — it belongs to no unit, it is not restored at boot, and any udisks unmount or
session teardown drops it. Manage the disk with **fstab + systemd automount** instead:

```
# /etc/fstab
UUID=<volume-uuid> /media/hw/数据 ntfs3 nofail,uid=1000,gid=1000,umask=0022,iocharset=utf8,acl,x-systemd.automount,x-systemd.device-timeout=10 0 0
```

`x-systemd.automount` generates a `.automount` unit that is pulled in by `local-fs.target` and mounts the filesystem on
first access; `nofail` keeps a slow or dead disk from blocking boot. After `systemctl daemon-reload`, a plain
`sudo mount /media/hw/数据` (or just reading the directory) is enough.

If the mount is refused, the NTFS volume is probably dirty (Windows Fast Startup, or an unclean shutdown). Clear it:

```bash
sudo ntfsfix -d /dev/disk/by-uuid/<volume-uuid>
sudo mount /media/hw/数据
```

`scripts/00-mount-model.sh` chains these fallbacks automatically: systemd automount -> `sudo mount` (rw, then ro) ->
`ntfsfix -d` -> `udisksctl mount` -> symlink if the model lives on another volume -> a printed command and a non-zero exit.

## During startup

### `HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/data/models/...'`
Symptom: the service exits within a second and `04-serve.sh` prints `进程已退出，尾部日志` /
"process exited".
Cause: the model directory does not exist — typically the **weights volume is not mounted**
(external USB/NTFS disk got re-plugged, remounted under a UUID name, or after a reboot). vLLM then
treats the path as a HuggingFace repo id.
Fix: `scripts/00-mount-model.sh` now runs automatically from `04-serve.sh` and `02-preflight.sh`:
it mounts the volume by **label** with `udisksctl` (rw, then ro fallback), symlinks an
already-mounted copy if it finds one, and otherwise prints the exact `sudo mount` command and aborts.
By hand:
```bash
lsblk -o NAME,SIZE,LABEL,MOUNTPOINTS     # find the volume, note its LABEL
udisksctl mount -b /dev/sdX2             # rw (no sudo needed)
udisksctl mount -b /dev/sdX2 -o ro       # or read-only
MODEL=/path/to/weights bash scripts/00-mount-model.sh   # or just check
```
A read-only mount is fine for serving (weights are only read), but you cannot write to that disk
until you remount it read-write. To make it permanent, add a UUID-based entry to `/etc/fstab`
(requires root).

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

## Vision / image input

### `model does not support image input` or images are ignored
Cause: the service was started with `--language-model-only` (`VISION=off`) or on an older build.
Fix: start with `VISION=on` (the repo default), i.e. omit `--language-model-only`:
```bash
VISION=on bash scripts/04-serve.sh
```
A vision-enabled startup logs `Warmed position embedding and vision rotary kernels on grids=[...]`
and `Encoder cache will be initialized with a budget of 16384 tokens`.

### `Raising encoder_cache_size from 8192 to 16384 tokens so one image item fits`
Not an error: vLLM sizes the multimodal encoder cache from the largest single item. 16,384 tokens
(0.06 GiB) is the ceiling for one image, which equals a 4096x4096 picture. Anything larger gets
downscaled by the image processor according to the model's pixel limits.

### Image request is slow (several seconds) or huge in prompt tokens
Cause: image tokens = `(width/32) x (height/32)`, so a 4096x4096 image costs 16,384 tokens by itself.
Fix: downscale before sending (1024x1024 = 1,024 tokens is plenty for most questions).

### `Draft model Qwen4ExpMTP does not support external multimodal embeddings`
Expected with vision + MTP speculation: the drafter only receives text inputs, so image requests get
less speculative benefit. Not an error; disable speculation with `MTP=none` if you prefer.

### KV pool shrank after enabling vision
Expected: `2,433,139` tokens instead of `2,497,752` (−2.6 %). That is the 0.84 GiB vision tower plus
the 0.06 GiB encoder cache. Use `VISION=off` to get the pool back.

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
