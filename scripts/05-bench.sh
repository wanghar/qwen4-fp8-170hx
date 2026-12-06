#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Benchmark an already-running service (concurrency 1/4/8, random 512 in / 256 out).
# Usage: bash scripts/05-bench.sh
#        INPUT=1024 OUTPUT=512 CONC=1,2,4 bash scripts/05-bench.sh
# ----------------------------------------------------------------------
# G4 吞吐实测（对已在运行的服做压测，不动服务）
#   bash scripts/05-bench.sh              # 并发 1/4/8，随机 512 入 / 256 出
#   INPUT=1024 OUTPUT=512 bash scripts/05-bench.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"
PORT="${PORT:-18000}"
NAME="${NAME:-qwen4-35b-fp8}"
INPUT="${INPUT:-512}"
OUTPUT="${OUTPUT:-256}"
CONC="${CONC:-1,4,8}"
OUT="$ROOT/logs/bench-$(date +%m%d-%H%M).txt"

export XDG_CACHE_HOME="$ROOT/cache" HF_HOME="$ROOT/cache/hf" TMPDIR="$ROOT/cache/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FLASHINFER_WORKSPACE_BASE="$ROOT/cache"
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "服务未就绪"; exit 1; }

{
  echo "### 压测 $(date)  input=$INPUT output=$OUTPUT conc=$CONC"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  for c in ${CONC//,/ }; do
    echo; echo "--- concurrency=$c ---"
    "$ROOT/.venv/bin/python" -m vllm.entrypoints.cli.main bench serve \
      --backend openai --base-url "http://127.0.0.1:$PORT" --model "$NAME" \
      --tokenizer "${MODEL:?请在 config.env 或环境变量里设置 MODEL}" --trust-remote-code \
      --dataset-name random --random-input-len "$INPUT" --random-output-len "$OUTPUT" \
      --num-prompts $((c * 2)) --max-concurrency "$c" --ignore-eos \
      2>&1 | grep -viE "^INFO|warn"
  done
  echo; echo "### 显存"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
} 2>&1 | tee "$OUT"
echo ">>> 结果已存 $OUT"
