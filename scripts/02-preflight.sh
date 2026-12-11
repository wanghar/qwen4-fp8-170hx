#!/usr/bin/env bash
# G0 预检：确认可以安全启动（不触碰任何他人服务）
#   bash scripts/02-preflight.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/media/hw/数据/models/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-8080}"
MIN_DISK_GB="${MIN_DISK_GB:-20}"
MIN_MEM_GB="${MIN_MEM_GB:-24}"
fail=0

say() { printf '%s\n' "$*"; }
bad() { printf '  [FAIL] %s\n' "$*"; fail=1; }
ok()  { printf '  [ OK ] %s\n' "$*"; }

say "== 0. 权重盘挂载 =="
. "$ROOT/scripts/00-mount-model.sh"
if ensure_model_mount; then ok "权重目录可用：$MODEL"; else bad "权重目录不可用（权重盘未挂载？见上面的 [mount] 提示）"; fi

say "== 1. GPU 占用 =="
gpu_procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
heavy=$(printf '%s\n' "$gpu_procs" | grep -viE "awesun|Xorg|/usr/lib/xorg" | grep -E "[0-9]+ *MiB" | awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0 > 900) print}')
if [ -n "$heavy" ]; then bad "GPU 上有其它计算进程，拒绝启动："; printf '%s\n' "$heavy"; else ok "GPU 无其它重负载进程"; fi
say "     当前显存: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)/$(nvidia-smi --query-gpu=memory.total --format=csv,noheader)"

say "== 2. 端口 =="
for p in "$PORT" 3080; do
  n=$(ss -lnt "sport = :$p" 2>/dev/null | tail -n +2 | wc -l)
  if [ "$p" = "$PORT" ]; then
    [ "$n" -eq 0 ] && ok "端口 $p 空闲" || bad "端口 $p 已被占用"
  else
    [ "$n" -eq 0 ] && say "  [ -- ] 旁路端口 $p 空闲" || say "  [INFO] 旁路端口 $p 在用（非本项目，勿动）"
  fi
done

say "== 3. 磁盘（venv 在 ext4）=="
avail=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
[ "$avail" -ge "$MIN_DISK_GB" ] && ok "/ 可用 ${avail}G" || bad "/ 可用仅 ${avail}G（需 ≥${MIN_DISK_GB}G）"
fs=$(stat -f -c %T /)
[ "$fs" = "ext2/ext3" ] || say "  [WARN] / 文件系统识别为 $fs"
if [ "$(stat -f -c %T "$(dirname "$MODEL")" 2>/dev/null)" = "UNKNOWN" ]; then say "  [INFO] 模型盘为 NTFS：只读用，勿把 venv/cache 放上去"; fi

say "== 4. 内存 =="
mem=$(free -g | awk '/^内存|^Mem/ {print $7}')
[ "${mem:-0}" -ge "$MIN_MEM_GB" ] && ok "可用内存 ${mem}G" || bad "可用内存仅 ${mem}G（需 ≥${MIN_MEM_GB}G，PLE 表要 pin ~19G）"

say "== 5. 权重完整性 =="
if [ ! -f "$MODEL/model.safetensors.index.json" ]; then bad "缺 model.safetensors.index.json"
else
  python3 - "$MODEL" <<'PY'
import json,os,struct,sys
m=sys.argv[1]
idx=json.load(open(os.path.join(m,'model.safetensors.index.json')))
total=idx['metadata']['total_size']
shards=sorted(set(idx['weight_map'].values()))
missing=[s for s in shards if not os.path.exists(os.path.join(m,s))]
if missing: print("  [FAIL] 缺分片:",missing[:5]); sys.exit(1)
seen=0; tensors=0
for s in shards:
    p=os.path.join(m,s)
    with open(p,'rb') as f:
        hlen=struct.unpack('<Q',f.read(8))[0]
        hdr=json.loads(f.read(hlen))
    tensors+=len(hdr)-('__metadata__' in hdr)
    seen+=os.path.getsize(p)
print(f"  [ OK ] {len(shards)} 分片 / {tensors} 张量 / 磁盘 {seen/1024**3:.2f} GiB / index total_size {total/1024**3:.2f} GiB")
if tensors != len(idx['weight_map']): print(f"  [WARN] 张量数 {tensors} != index 条目 {len(idx['weight_map'])}")
PY
  [ $? -ne 0 ] && fail=1
fi
for f in config.json tokenizer_config.json tiktoken.model encoding_qwen4.py processing_qwen4.py configuration.json; do
  [ -e "$MODEL/$f" ] && ok "存在 $f" || say "  [INFO] 缺 $f（可能不必要，--trust-remote-code 时留意）"
done

# ---- 权重盘挂载归属检查（"盘又挂不上"的根因排查）----
if [ -d "$MODEL" ]; then
  mp="$(printf '%s' "$MODEL" | awk -F/ '{n=NF-2; if(n<2)n=2; s=""; for(i=2;i<=n;i++) s=s"/"$i; print s}')"
  if fm=$(findmnt -no SOURCE,FSTYPE --target "$mp" 2>/dev/null); then
    src="${fm%% *}"
    if grep -qE "^[^#]*[[:space:]]${mp// /[[:space:]]}[[:space:]]" /etc/fstab 2>/dev/null ||
       grep -q "$(blkid -s UUID -o value "$src" 2>/dev/null)" /etc/fstab 2>/dev/null; then
      ok "权重盘 $mp 由 fstab/systemd 管理（$fm）—— 开机会自动按需挂载"
    else
      warn "权重盘 $mp 是临时挂载（$fm），不在 /etc/fstab：重启/会话退出后会掉"
      say "        永久修：把它的 UUID 写进 /etc/fstab 并加 x-systemd.automount（见 DEPLOY.md §7.9）"
    fi
  else
    warn "权重盘挂载点 $mp 没有挂载任何文件系统"
  fi
fi

echo
if [ "$fail" -eq 0 ]; then say "预检通过 ✅"; else say "预检未通过 ❌ —— 按上面的 FAIL 项处理后重试"; fi
exit "$fail"
