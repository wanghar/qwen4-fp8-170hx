#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Smoke test: start a small 8k profile, send one chat request, grep key evidence, stop.
# Usage: bash scripts/03-smoke.sh
# ----------------------------------------------------------------------
# G2 冒烟测试：最小上下文启动 + 一次对话 + 关键证据检查，然后关停
#   bash scripts/03-smoke.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"
PORT="${PORT:-18000}"
NAME="${NAME:-qwen4-35b-fp8}"
LOG="$ROOT/logs/serve-8192.log"

echo "### 启动冒烟档（LEN=8192, 无投机, kv=auto）"
LEN=8192 MTP=none KV=auto SEQS=4 BATCH=4096 PORT="$PORT" NAME="$NAME" \
  bash "$ROOT/scripts/04-serve.sh" || { echo "启动失败"; tail -50 "$LOG"; exit 1; }

cleanup() { bash "$ROOT/scripts/99-stop.sh" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo
echo "### 对话测试"
curl -sS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "$NAME",
  "messages": [{"role":"user","content":"用一句中文说明你是什么模型，并计算 17*23 的结果。"}],
  "max_tokens": 96, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}' | python3 -c "
import json,sys
d=json.load(sys.stdin)
if 'choices' in d:
    print('回复:', d['choices'][0]['message']['content'].strip()[:400])
    print('用量:', d.get('usage'))
else:
    print('错误:', json.dumps(d, ensure_ascii=False)[:600])
"

echo
echo "### 关键证据（log grep）"
for pat in "FP8 Marlin\|marlin" "engram\|PLE\|ngram" "Qwen4Moe\|Qwen4Exp" "KV cache size\|GPU KV cache" "max_model_len\|max seq len"; do
  echo "--- $pat ---"
  grep -iE "$pat" "$LOG" | tail -4
done
