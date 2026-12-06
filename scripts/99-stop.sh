#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Stop this project's service (by pidfile/process group) and wait until VRAM is released.
# Usage: bash scripts/99-stop.sh
# ----------------------------------------------------------------------
# 停止本项目服务（只按本目录 pidfile 精确 kill，不碰其它进程）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"
NAME="${NAME:-qwen4-35b-fp8}"
PIDFILE="$ROOT/run/$NAME.pid"

# 顺带停掉监控面板（同一项目的辅助进程）
if [ -f "$ROOT/run/dashboard.pid" ]; then
  bash "$ROOT/scripts/09-dashboard.sh" stop 2>/dev/null || true
fi

if [ ! -f "$PIDFILE" ]; then echo ">>> 无 pidfile，未在运行"; exit 0; fi
PID=$(cat "$PIDFILE")
if kill -0 "$PID" 2>/dev/null; then
  echo ">>> 停止 pid $PID（进程组）..."
  kill -TERM -"$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  if kill -0 "$PID" 2>/dev/null; then echo ">>> 未退出，KILL"; kill -KILL -"$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null; fi
  echo ">>> 已停止"
else
  echo ">>> pid $PID 不存在（僵尸 pidfile）"
fi
rm -f "$PIDFILE"

# 等显存真正释放（否则下一轮启动的"权重显存增量"会算错，且可能 OOM）
for i in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ -n "${used:-}" ] && [ "$used" -lt 2000 ] && break
  sleep 1
done
echo ">>> 显存已回落: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)"
