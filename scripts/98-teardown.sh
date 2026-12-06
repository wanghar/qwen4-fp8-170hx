#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Full rollback: stop the service and delete this project directory.
# Usage: bash scripts/98-teardown.sh        # asks first
#        YES=1 bash scripts/98-teardown.sh  # no prompt
# ----------------------------------------------------------------------
# 完整回滚：停服务 + 删除本项目目录（系统零残留：无 apt/docker/系统 pip 改动）
#   bash scripts/98-teardown.sh            # 询问后删除
#   YES=1 bash scripts/98-teardown.sh      # 直接删除
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"
bash "$ROOT/scripts/99-stop.sh" || true
echo ">>> 本项目目录：$ROOT"
du -sh "$ROOT" 2>/dev/null
if [ "${YES:-0}" != "1" ]; then
  read -r -p "确认删除以上目录？会同时删除 venv/缓存/日志（权重文件不受影响）[yes/N] " a
  [ "$a" = "yes" ] || { echo "已取消"; exit 0; }
fi
cd /
rm -rf "$ROOT"
echo ">>> 已删除。权重目录（${MODEL:-models/}）未改动。"
