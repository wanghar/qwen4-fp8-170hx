#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Ensure the weights volume is mounted before the service starts.
# If $MODEL is missing: mount the volume by LABEL with udisksctl (rw, then ro fallback);
# if the model lives elsewhere, symlink it back to the expected mount point; otherwise
# print the exact sudo command to run and exit non-zero (never continue silently).
# Usage:  bash scripts/00-mount-model.sh      # 手动检查/挂载
#         . scripts/00-mount-model.sh         # 其它脚本 source 后调用 ensure_model_mount
# ----------------------------------------------------------------------
# 00-mount-model.sh —— 启动前确保"权重盘"已挂载
#
# 背景：权重放在外置 NTFS 盘上时，盘没挂上 → 模型目录消失 → vLLM 把路径当 HF 仓库名，
#       报 `HFValidationError` 然后 1 秒退出，看起来像"启动不起来"。
#
#   单独用： bash scripts/00-mount-model.sh
#   被复用： . scripts/00-mount-model.sh  →  ensure_model_mount
#
# 判断顺序：
#   1) $MODEL 已存在                                   → 通过
#   2) 按挂载点名字（= 卷标）用 udisksctl 挂载（免 sudo） → 再试只读
#   3) /media /mnt 下已有同名模型目录                    → 建软链指回期望路径
#   4) 都不行                                          → 打印 sudo 命令并返回 1
set -uo pipefail

MODEL="${MODEL:-}"

_mnt_log() { printf '>>> [mount] %s\n' "$*" >&2; }

# 期望挂载点：模型路径去掉最后两级  .../<挂载点>/models/<模型名>
_expected_mountpoint() {
  printf '%s' "$1" | awk -F/ '{ n=NF-2; if (n<2) n=2; s=""; for(i=2;i<=n;i++) s = s "/" $i; print s }'
}

# 按卷标找块设备
_device_by_label() {
  lsblk -rno NAME,LABEL 2>/dev/null | awk -v l="$1" '$2==l {print "/dev/"$1; exit}'
}

ensure_model_mount() {
  local model="${MODEL:-}"
  if [ -z "$model" ]; then
    _mnt_log "未设置 MODEL，跳过挂载检查"
    return 0
  fi
  if [ -d "$model" ]; then
    return 0
  fi

  local base mp label dev alt first
  base="$(basename "$model")"
  mp="$(_expected_mountpoint "$model")"
  label="$(basename "$mp")"
  _mnt_log "权重目录不存在：$model"
  _mnt_log "期望挂载点：$mp（卷标推断：$label）"

  # ---- 2) 按卷标挂载（免 sudo 路径）----
  dev="${MOUNT_DEV:-$(_device_by_label "$label")}"
  if [ -z "$dev" ]; then
    _mnt_log "lsblk 里找不到卷标为 '$label' 的设备"
  elif ! command -v udisksctl >/dev/null 2>&1; then
    _mnt_log "没有 udisksctl，无法免密挂载（dev=$dev）"
  else
    _mnt_log "尝试读写挂载 $dev → $mp"
    udisksctl mount -b "$dev" 2>&1 | sed 's/^/    /' >&2
    if [ -d "$model" ]; then
      _mnt_log "挂载成功：$(findmnt -no SOURCE,OPTIONS --target "$mp" 2>/dev/null)"
      return 0
    fi
    _mnt_log "读写挂载未生效，改试只读挂载"
    udisksctl mount -b "$dev" -o ro 2>&1 | sed 's/^/    /' >&2
    if [ -d "$model" ]; then
      _mnt_log "只读挂载成功：$(findmnt -no SOURCE,OPTIONS --target "$mp" 2>/dev/null)"
      _mnt_log "如需写入该盘：udisksctl unmount -b $dev && udisksctl mount -b $dev -o rw"
      return 0
    fi
    _mnt_log "只读挂载也没成功"
  fi

  # ---- 3) 模型是否挂在别的地方 ----
  alt="$(timeout 20 find /media /mnt -maxdepth 5 -type d -name "$base" 2>/dev/null | grep -vx "$model" | head -3)"
  if [ -n "$alt" ]; then
    first="$(printf '%s\n' "$alt" | head -1)"
    [ "$(printf '%s\n' "$alt" | wc -l)" -gt 1 ] && _mnt_log "发现多个同名目录，取：$first"
    if mkdir -p "$(dirname "$mp")" 2>/dev/null && ln -sfn "$first" "$mp" 2>/dev/null && [ -d "$model" ]; then
      _mnt_log "模型实际在 $first，已建软链：$mp -> $first"
      return 0
    fi
    _mnt_log "模型实际在 $first；要么把 MODEL 改成它，要么手工挂载到 $mp"
    return 1
  fi

  # ---- 4) 失败：给出可复制的手工命令 ----
  _mnt_log "自动挂载失败 ❌"
  if [ -n "${dev:-}" ]; then
    _mnt_log "请执行（需要 root）："
    _mnt_log "    sudo mkdir -p '$mp' && sudo mount -t ntfs3 '$dev' '$mp'"
    _mnt_log "  或者把该磁盘插拔一次 / 在桌面点开一次，让它自动挂载"
  else
    _mnt_log "请用 lsblk -o NAME,SIZE,LABEL,MOUNTPOINTS 找到权重盘，再以 MOUNT_DEV=/dev/sdXn 重试"
  fi
  return 1
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  if [ -z "${MODEL:-}" ]; then
    echo "用法：MODEL=/media/hw/数据/models/Qwen4-35B-A3B-FP8 bash scripts/00-mount-model.sh" >&2
    echo "说明：scripts/04-serve.sh、scripts/02-preflight.sh 会自动调用本检查，通常不用手动跑。" >&2
    exit 2
  fi
  ensure_model_mount || exit 1
  echo ">>> [mount] OK：$MODEL"
fi
