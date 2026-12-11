#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Ensure the weights volume is mounted before the service starts.
# The primary path is the /etc/fstab entry with x-systemd.automount, so a plain
# directory access mounts the disk on demand (no udisks session, no boot ordering).
# If that fails we retry through sudo mount (rw, then ro), repair a dirty NTFS
# journal with ntfsfix, fall back to udisksctl, then symlink the model if it lives
# on another volume; otherwise print the exact command and exit non-zero.
# Usage:  bash scripts/00-mount-model.sh      # 手动检查/挂载
#         . scripts/00-mount-model.sh         # 其它脚本 source 后调用 ensure_model_mount
# ----------------------------------------------------------------------
# 00-mount-model.sh —— 启动前确保"权重盘"已挂载
#
# 背景：权重放在外置 NTFS 盘（卷标 数据）上。盘没挂上 → 模型目录消失 → vLLM 把路径当
#       HF 仓库名，报 `HFValidationError` 然后 1 秒退出，看起来像"启动不起来"。
#
# 彻底方案（已在本机落地，见 DEPLOY.md §7.9）：
#   /etc/fstab 里给该卷加了 x-systemd.automount —— systemd 生成 .automount 单元，
#   开机由 local-fs.target 拉起，第一次访问 /media/hw/数据 时才真正 mount。
#   这样既不依赖 udisks 会话（以前的失败根源），也不会因为盘慢而卡住开机（nofail）。
#   本脚本在此基础上再兜几层，用于盘脏了（Windows 快速启动/非正常关机）等异常。
#
#   单独用： bash scripts/00-mount-model.sh
#   被复用： . scripts/00-mount-model.sh  →  ensure_model_mount
#
# 判断顺序：
#   1) $MODEL 已存在                                        → 通过
#   2) 触发 systemd automount（stat 挂载点）                → 通过
#   3) sudo mount <fstab 挂载点>（rw → ro）                 → 通过
#   4) NTFS 脏标志：sudo ntfsfix -d <设备> 后重试           → 通过
#   5) udisksctl mount（免 sudo，rw → ro）                  → 通过
#   6) /media /mnt 下已有同名模型目录                        → 建软链指回期望路径
#   7) 都不行                                              → 打印命令并返回 1
set -uo pipefail

MODEL="${MODEL:-}"

_mnt_log() { printf '>>> [mount] %s\n' "$*" >&2; }
_mnt_root() { command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; }

# 期望挂载点：模型路径去掉最后两级  .../<挂载点>/models/<模型名>
_expected_mountpoint() {
  printf '%s' "$1" | awk -F/ '{ n=NF-2; if (n<2) n=2; s=""; for(i=2;i<=n;i++) s = s "/" $i; print s }'
}

# 按卷标找块设备
_device_by_label() {
  lsblk -rno NAME,LABEL 2>/dev/null | awk -v l="$1" '$2==l {print "/dev/"$1; exit}'
}

# 挂载点是否真的挂上了某个文件系统
_is_mounted() {
  findmnt -no SOURCE --target "$1" >/dev/null 2>&1 &&
    [ "$(findmnt -no TARGET --target "$1" 2>/dev/null)" = "$(readlink -f "$1")" ]
}

# 内核日志里是否有 NTFS 脏/不一致的痕迹
_ntfs_looks_dirty() {
  _mnt_root || return 1
  sudo -n dmesg 2>/dev/null | tail -40 |
    grep -qiE "dirty|inconsistent|unclean|needs? (a )?chkdsk|run ntfsfix" && return 0
  return 1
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

  local base mp label dev
  base="$(basename "$model")"
  mp="$(_expected_mountpoint "$model")"
  label="$(basename "$mp")"
  dev="${MOUNT_DEV:-$(_device_by_label "$label")}"
  _mnt_log "权重目录不存在：$model"
  _mnt_log "期望挂载点：$mp（卷标推断：$label"$([ -n "$dev" ] && printf '，设备 %s' "$dev")"）"

  local mkdir_ok=1
  if [ ! -d "$mp" ]; then
    mkdir -p "$mp" 2>/dev/null || { _mnt_root && sudo -n mkdir -p "$mp" && mkdir_ok=1 || mkdir_ok=0; }
    [ "$mkdir_ok" = 1 ] || _mnt_log "无法创建挂载点 $mp（需要 root）"
  fi

  # ---- 2) systemd automount：访问即挂载（fstab 的 x-systemd.automount）----
  if ! _is_mounted "$mp"; then
    _mnt_log "触发 systemd automount：stat $mp"
    timeout 20 stat "$mp" >/dev/null 2>&1
  fi
  if [ -d "$model" ]; then
    _mnt_log "已通过 automount 挂上：$(findmnt -no SOURCE,OPTIONS --target "$mp" 2>/dev/null)"
    return 0
  fi

  # ---- 3) sudo mount（走 fstab，先 rw 再 ro）----
  if _mnt_root && [ -d "$mp" ]; then
    _mnt_log "尝试 sudo mount $mp"
    sudo -n mount "$mp" 2>&1 | sed 's/^/    /' >&2
    [ -d "$model" ] && { _mnt_log "挂载成功：$(findmnt -no SOURCE,OPTIONS --target "$mp")"; return 0; }
    _mnt_log "读写挂载未生效，改试只读"
    sudo -n mount -o ro "$mp" 2>&1 | sed 's/^/    /' >&2
    [ -d "$model" ] && {
      _mnt_log "只读挂载成功（本次启动只能读权重，够用）：$(findmnt -no SOURCE,OPTIONS --target "$mp")"
      return 0
    }
  fi

  # ---- 4) NTFS 脏标志修复 ----
  if [ -n "$dev" ] && command -v ntfsfix >/dev/null 2>&1 && _mnt_root; then
    if _ntfs_looks_dirty || [ "${NTFSFIX:-0}" = "1" ]; then
      _mnt_log "检测到 NTFS 脏标志/不一致，尝试 sudo ntfsfix -d $dev"
      sudo -n umount "$mp" >/dev/null 2>&1
      sudo -n ntfsfix -d "$dev" 2>&1 | sed 's/^/    /' >&2
      sudo -n mount "$mp" 2>&1 | sed 's/^/    /' >&2
      [ -d "$model" ] && { _mnt_log "修复后挂载成功：$(findmnt -no SOURCE,OPTIONS --target "$mp")"; return 0; }
      _mnt_log "ntfsfix 之后仍然挂不上"
    fi
  fi

  # ---- 5) udisksctl（免 sudo，老路，兜底）----
  if [ -n "$dev" ] && command -v udisksctl >/dev/null 2>&1; then
    _mnt_log "尝试 udisksctl mount -b $dev"
    udisksctl mount -b "$dev" 2>&1 | sed 's/^/    /' >&2
    [ -d "$model" ] && { _mnt_log "挂载成功：$(findmnt -no SOURCE,OPTIONS --target "$mp")"; return 0; }
    udisksctl mount -b "$dev" -o ro 2>&1 | sed 's/^/    /' >&2
    [ -d "$model" ] && { _mnt_log "只读挂载成功"; return 0; }
  fi

  # ---- 6) 模型是否挂在别的地方 ----
  local alt first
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

  # ---- 7) 失败：给出可复制的手工命令 ----
  _mnt_log "自动挂载失败 ❌"
  if _ntfs_looks_dirty; then
    _mnt_log "看内核日志像是 NTFS 卷脏了（Windows 快速启动/非正常关机导致）："
    [ -n "$dev" ] && _mnt_log "    sudo ntfsfix -d '$dev'   # 清脏标志并重放日志，然后重试"
    _mnt_log "    （根治：Windows 里关掉「快速启动」并完全关机，别用休眠）"
  fi
  if [ -n "${dev:-}" ]; then
    _mnt_log "请执行（需要 root）："
    _mnt_log "    sudo mount '$mp'        # 已写进 /etc/fstab，一条就够"
    _mnt_log "  仍不行： sudo ntfsfix -d '$dev' && sudo mount '$mp'"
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
