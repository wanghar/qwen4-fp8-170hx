#!/usr/bin/env bash
# 一步启动（后台运行并等就绪，约 8~15 分钟）
#   bash serve.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/04-serve.sh" "$@"
