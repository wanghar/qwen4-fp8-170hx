#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Monitoring dashboard control (default http://127.0.0.1:8093/).
# Usage: bash scripts/09-dashboard.sh {start|stop|status}
# ----------------------------------------------------------------------
# 监控面板（与 sglang 那套面板相同的 UI，后端指向本项目 vLLM）
#
#   bash scripts/09-dashboard.sh start     # 启动，默认 http://127.0.0.1:8093
#   bash scripts/09-dashboard.sh stop      # 停止
#   bash scripts/09-dashboard.sh status    # 查看
#   DASH_PORT=8094 bash scripts/09-dashboard.sh start
#
# 数据源全部来自本项目服务：http://127.0.0.1:18000/metrics（推理引擎）+ nvidia-smi + /proc；
# 权重/KV 显存、token 池等静态事实来自 run/engine_facts.json（由 07-sglang-log.py 启动时写入）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"
PORT="${DASH_PORT:-8093}"
HOST="${DASH_HOST:-127.0.0.1}"
BASE="${SGLANG_BASE:-http://127.0.0.1:18000}"
PIDF="$ROOT/run/dashboard.pid"
LOG="$ROOT/logs/dashboard.log"
mkdir -p "$ROOT/run" "$ROOT/logs"

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "${1:-start}" in
  start)
    if running; then echo ">>> 面板已在运行 pid $(cat "$PIDF")  http://$HOST:$PORT"; exit 0; fi
    DASH_PORT="$PORT" DASH_HOST="$HOST" SGLANG_BASE="$BASE" \
      Q4_FACTS="$ROOT/run/engine_facts.json" \
      setsid nohup "$ROOT/.venv/bin/python" "$ROOT/dashboard.py" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for i in $(seq 1 20); do
      if curl -sf "http://$HOST:$PORT/api/metrics" > /dev/null 2>&1; then
        echo ">>> 面板就绪 ✅  http://$HOST:$PORT/   (后端 $BASE)"
        exit 0
      fi
      sleep 0.5
    done
    echo ">>> 面板启动超时，日志："; tail -20 "$LOG"; exit 1
    ;;
  stop)
    if ! running; then echo ">>> 面板未在运行"; rm -f "$PIDF"; exit 0; fi
    PID=$(cat "$PIDF")
    kill -TERM -"$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null
    for i in $(seq 1 10); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$PID" 2>/dev/null && kill -KILL "$PID" 2>/dev/null
    rm -f "$PIDF"
    echo ">>> 面板已停止"
    ;;
  status)
    if running; then
      echo ">>> 运行中 pid $(cat "$PIDF")  http://$HOST:$PORT/"
      curl -s "http://$HOST:$PORT/api/metrics" | head -c 400; echo
    else
      echo ">>> 未运行"
    fi
    ;;
  *) echo "用法: bash scripts/09-dashboard.sh {start|stop|status}"; exit 1 ;;
esac
