#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Read-only pre-start checks: GPU/arch/VRAM, ports, disk, host RAM, weight integrity.
# Usage: bash scripts/02-preflight.sh   (exit 0 = safe to start)
# ----------------------------------------------------------------------
# ============================================================================
# 02-preflight.sh —— 启动前自检：确认这台机器 / 这份权重能安全跑起来
#
#   bash scripts/02-preflight.sh
#
# 只读检查，绝不终止别人的进程。发现 GPU 被占用/端口冲突会直接报错让你处理。
# 退出码 0 = 可以启动；非 0 = 按 [FAIL] 项处理后重试。
# ============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

MODEL="${MODEL:-$ROOT/models/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-18000}"
MIN_DISK_GB="${MIN_DISK_GB:-20}"
MIN_MEM_GB="${MIN_MEM_GB:-18}"
fail=0
NAME="${NAME:-qwen4-35b-fp8}"
PIDFILE="$ROOT/run/$NAME.pid"

# 本项目服务是否已经在跑（在跑时 GPU/端口/内存 三项本来就会被自己占用，改判为 INFO）
OWN_RUNNING=0
OWN_PID=""
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
  OWN_RUNNING=1; OWN_PID="$(cat "$PIDFILE")"
fi

say() { printf '%s\n' "$*"; }
bad() { printf '  [FAIL] %s\n' "$*"; fail=1; }
ok()  { printf '  [ OK ] %s\n' "$*"; }
info(){ printf '  [INFO] %s\n' "$*"; }
warn(){ printf '  [WARN] %s\n' "$*"; }

say "== 0. weights volume / 权重盘挂载 =="
. "$ROOT/scripts/00-mount-model.sh"
if ensure_model_mount; then
  ok "weight dir available: $MODEL / 权重目录可用"
else
  bad "weight dir missing (volume not mounted?) / 权重目录不可用（权重盘未挂载？见 [mount] 提示）"
fi

say "== 0.1 runtime / 运行环境 =="
[ -x "$ROOT/.venv/bin/python" ] && ok "venv 存在（$("$ROOT/.venv/bin/python" -V 2>&1)）" \
  || bad "未找到 $ROOT/.venv（先跑 bash scripts/01-install.sh）"
[ -f "$ROOT/.venv/bin/vllm" ] && ok "vllm 可执行文件存在" || bad "venv 内无 vllm"
[ -e "$MODEL/config.json" ] && ok "权重目录存在：$MODEL" || bad "权重目录不存在：$MODEL（改 config.env 里的 MODEL）"

say "== 1. GPU =="
if ! command -v nvidia-smi >/dev/null 2>&1; then bad "没有 nvidia-smi（装驱动）"; else
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
  gpu_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
  gpu_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  say "     设备: $gpu_name | compute_cap $gpu_cap | 显存 ${gpu_mem} MiB"
  case "$gpu_cap" in
    8.0) ok "sm_80：本方案验证过的目标架构（FP8 走 Marlin 反量化路径）" ;;
    *)   warn "compute_cap=$gpu_cap 非 8.0；本方案只在 sm_80（CMP 170HX / A100 同代）实测过，别处不保证" ;;
  esac
  [ "${gpu_mem:-0}" -ge 70000 ] && ok "显存 ≥70 GiB（FP8 权重 ~37 GiB + KV 池）" \
    || bad "显存 ${gpu_mem} MiB 不足：FP8 权重需 ~37 GiB，另需 KV cache 空间"
  procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
  heavy=$(printf '%s\n' "$procs" | grep -viE "awesun|Xorg|/usr/lib/xorg" | grep -E "[0-9]+ *MiB" \
          | awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0 > 900) print}')
  # 把 pid 分成"本项目的"和"别人的"：本项目含 vLLM 的 EngineCore 子进程（pid 与 pidfile 不同）
  mine=""; other=""
  while read -r pid _rest; do
    [ -z "${pid:-}" ] && continue
    case "$pid" in *[!0-9]*) continue ;; esac
    if [ "$pid" = "$OWN_PID" ] || grep -qaF "$ROOT" "/proc/$pid/cmdline" 2>/dev/null; then
      mine="$mine $pid "
    else
      other="$other $pid "
    fi
  done <<< "$heavy"
  if [ -n "$other" ]; then
    if [ "$OWN_RUNNING" = "1" ]; then
      warn "GPU 上除本项目外还有其它进程（本服务独占 ~75 GiB，可能 OOM）："
      printf '%s\n' "$heavy" | awk -v o="$other" 'NF {for (i=2;i<=NF;i++) if (index(o, " " $1 " ")) {print; break}}'
    else
      bad "GPU 上已有其它计算进程（本服务要独占 75 GiB，请先停掉它）："
      printf '%s\n' "$heavy"
    fi
  elif [ -n "$mine" ]; then
    info "GPU 上只有本项目服务在跑（pid${mine}）；要重启请先 bash scripts/99-stop.sh"
  else
    ok "GPU 无其它重负载进程"
  fi
  say "     当前显存占用: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)"
fi

say "== 2. 端口 =="
for p in "$PORT" 3080 8080; do
  n=$(ss -lnt "sport = :$p" 2>/dev/null | tail -n +2 | wc -l)
  if [ "$p" = "$PORT" ]; then
    if [ "$n" -eq 0 ]; then ok "端口 $p 空闲"
    elif [ "$OWN_RUNNING" = "1" ]; then info "端口 $p 被本项目服务占用（正常）"
    else bad "端口 $p 已被占用（改 config.env 里的 PORT，或先停掉占用者）"; fi
  else
    [ "$n" -eq 0 ] && info "旁路端口 $p 空闲" || info "旁路端口 $p 在用（非本项目，勿动）"
  fi
done

say "== 3. 磁盘 =="
avail=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
[ "${avail:-0}" -ge "$MIN_DISK_GB" ] && ok "/ 可用 ${avail}G" \
  || bad "/ 可用仅 ${avail}G（需 ≥${MIN_DISK_GB}G；venv 约 11G + cache 约 4G）"
fs=$(stat -f -c %T / 2>/dev/null)
[ "$fs" = "ext2/ext3" ] || warn "/ 文件系统识别为 $fs（建议 ext4：NTFS/网络盘跑 venv 会很慢）"
mfs=$(stat -f -c %T "$MODEL" 2>/dev/null || true)
[ -n "$mfs" ] && info "权重盘文件系统: $mfs（只读用；不要把 venv/cache 放上去）"

say "== 4. 内存 =="
mem=$(free -g | awk '/^内存|^Mem/ {print $7}')
if [ "${mem:-0}" -ge "$MIN_MEM_GB" ]; then
  ok "可用内存 ${mem}G"
elif [ "$OWN_RUNNING" = "1" ]; then
  info "可用内存 ${mem}G（偏低，但本项目服务在跑时 19G 表已 pin，属正常）"
else
  bad "可用内存仅 ${mem}G（需 ≥${MIN_MEM_GB}G：ngram 表要 pin ~19G）；可用 ENG_DISK_OFFLOAD=true 绕过"
fi
say "     注意：ngram(PLE) 表 19 GiB 常驻主机内存，这是本方案最紧的资源"

say "== 5. 权重完整性 =="
if [ ! -f "$MODEL/model.safetensors.index.json" ]; then
  bad "缺 model.safetensors.index.json（目录填错或没下全）"
else
  "$ROOT/.venv/bin/python" - "$MODEL" <<'PY' || fail=1
import json, os, struct, sys
m = sys.argv[1]
idx = json.load(open(os.path.join(m, "model.safetensors.index.json")))
total = idx["metadata"]["total_size"]
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(m, s))]
if missing:
    print("  [FAIL] 缺分片:", missing[:5]); sys.exit(1)
seen = tensors = 0
for s in shards:
    p = os.path.join(m, s)
    with open(p, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    tensors += len(hdr) - ("__metadata__" in hdr)
    seen += os.path.getsize(p)
print(f"  [ OK ] {len(shards)} 分片 / {tensors} 张量 / 磁盘 {seen/1024**3:.2f} GiB / index total_size {total/1024**3:.2f} GiB")
if tensors != len(idx["weight_map"]):
    print(f"  [WARN] 张量数 {tensors} != index 条目 {len(idx['weight_map'])}")
PY
fi
for f in config.json tokenizer_config.json tiktoken.model encoding_qwen4.py processing_qwen4.py configuration.json; do
  [ -e "$MODEL/$f" ] && ok "存在 $f" || info "缺 $f（这份权重没有普通 tokenizer.json，需 --trust-remote-code）"
done

echo
if [ "$fail" -eq 0 ]; then
  say "预检通过 ✅  可以 bash scripts/04-serve.sh 启动"
else
  say "预检未通过 ❌  —— 按上面的 [FAIL] 项处理后重试"
fi
exit "$fail"
