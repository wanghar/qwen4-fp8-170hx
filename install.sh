#!/usr/bin/env bash
# 一步安装：建 venv + 装 vLLM + 自检
#   cp config.env.example config.env && vi config.env   # 先填 MODEL
#   bash install.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$ROOT/scripts/01-install.sh"
bash "$ROOT/scripts/02-preflight.sh"
