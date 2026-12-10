#!/usr/bin/env bash
# 启动 Qwen4-35B-A3B-FP8 (vLLM / 单卡 CMP 170HX 80G / FP8 + ngram 表 pin 主机内存)
#
#   bash scripts/04-serve.sh                     # 正式档：DFlash2×7 草稿 + humming MoE + bf16 KV（推荐），后台启动
#   DRAFT= bash scripts/04-serve.sh              # 退回 MTP×2（不加载外部草稿，KV 也随之走默认 bf16）
#   KV=fp8_e4m3 bash scripts/04-serve.sh         # 想要 >1.4M token 的 KV 池时（decode 略慢）
#   FOREGROUND=1 bash scripts/04-serve.sh        # 前台启动（调试用，Ctrl-C 退出）
#   LEN=8192 DRAFT= bash scripts/04-serve.sh     # 冒烟档
#
# 可用环境变量：MODEL PORT HOST LEN UTIL SEQS BATCH KV MTP SPECTOK VISION NAME CORS PTD
# 所有 cache 落在本目录 cache/ 下，不写 ~/.cache；不碰任何既有服务。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-/media/hw/数据/models/Qwen4-35B-A3B-FP8}"
# 绑定地址：默认 0.0.0.0（局域网可访问）；只想本机用就 HOST=127.0.0.1
HOST="${HOST:-0.0.0.0}"
# 本机探活/取指标统一走 loopback，绑 0.0.0.0 时也能可靠连通
PROBE_HOST="${PROBE_HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
NAME="${NAME:-qwen4-35b-fp8}"
LEN="${LEN:-262144}"
UTIL="${UTIL:-0.92}"
SEQS="${SEQS:-8}"
BATCH="${BATCH:-8192}"
KV="${KV:-auto}"              # auto(=bf16，默认) | fp8_e4m3 | bf16 —— 默认档 decode 更快，KV 池 1.36M token
MTP="${MTP:-mtp}"             # mtp | none  (vLLM 的 MTP 投机解码头)
SPECTOK="${SPECTOK:-2}"
MOE="${MOE:-humming}"         # humming(默认，prefill +6~8%) | auto | marlin | default：sm_80 FP8 MoE 后端
DRAFT="${DRAFT-/media/hw/数据/models/Qwen4-35B-A3B-Dflash2}"  # 默认 DFlash2 草稿；显式 DRAFT= （空值）退回 MTP。
                              # 注意用 ${DRAFT-…} 而非 ${DRAFT:-…}：只有"未设置"才取默认，空值表示关闭
DFLASH_TOK="${DFLASH_TOK:-7}" # DFlash2 每步草稿 token 数
VISION="${VISION:-on}"        # on = 加载 vision 权重（支持图像输入，DSH read_image 需要）；off = 纯文本（--language-model-only，省显存）
CORS="${CORS:-on}"            # on = --allowed-origins '["*"]'：浏览器测速工具（本地大模型推理速度测试工具.html）需要跨域访问；
                              # off = 不开跨域（vLLM 默认）；也可直接给 JSON 列表，如 '["http://127.0.0.1:8093"]'
PTD="${PTD:-on}"              # on = --enable-prompt-tokens-details：响应 usage 带 prompt_tokens_details.cached_tokens，
                              # DSH/前端靠它显示 prefix cache 命中（本 vLLM 构建默认 False，导致 DSH 缓存命中恒为 0）
ENG_CPU_OFFLOAD="${ENG_CPU_OFFLOAD:-true}"    # ngram(PLE) 表 pin 在主机内存
ENG_DISK_OFFLOAD="${ENG_DISK_OFFLOAD:-false}"
FOREGROUND="${FOREGROUND:-0}"
WAIT="${WAIT:-1800}"          # 等就绪的秒数（首次含 JIT 编译）

# 启动前确保权重盘已挂载（盘掉了会让 vLLM 把路径当 HF 仓库名并秒退）
. "$ROOT/scripts/00-mount-model.sh"
ensure_model_mount || {
  echo ">>> 权重目录不可用，已中止启动。修好挂载后重试。" >&2
  exit 1
}

# DFlash2 前置检查：草稿目录在不在、vLLM 侧补丁打了没（没打会在引擎配置阶段报 NotImplementedError）
if [ -n "$DRAFT" ]; then
  if [ ! -f "$DRAFT/config.json" ]; then
    echo ">>> DRAFT=$DRAFT 不可用（缺 config.json）。检查挂载，或用 DRAFT= 退回 MTP/2。" >&2; exit 1
  fi
  if ! grep -q "qwen4-dflash-taps" "$ROOT/.venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/model.py" 2>/dev/null; then
    echo ">>> 已安装的 vLLM 还没有 DFlash2 补丁（重装/升级后需重跑）：" >&2
    echo "    .venv/bin/python run/c-dflash-backup/apply.py      # 或者用 DRAFT= 退回 MTP/2" >&2
    exit 1
  fi
fi

LOG="$ROOT/logs/serve$( [ "$LEN" = "262144" ] && echo "" || echo "-$LEN" ).log"
# sglang 格式日志（与 ~/deploy/logs/launch_a100.log 同款，由 scripts/07-sglang-log.py 生成）
SLOG="$ROOT/logs/launch_qwen4$( [ "$LEN" = "262144" ] && echo "" || echo "-$LEN" ).log"
PIDFILE="$ROOT/run/$NAME.pid"

# ---- 隔离环境变量：cache/tmp 全部重定向到本项目目录 ----
export XDG_CACHE_HOME="$ROOT/cache"
export HF_HOME="$ROOT/cache/hf"
export TRITON_CACHE_DIR="$ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/torch/inductor"
export TORCH_HOME="$ROOT/cache/torch"
export TMPDIR="$ROOT/cache/tmp"
export CUDA_CACHE_PATH="$ROOT/cache/torch/cuda"
export VLLM_CACHE_ROOT="$ROOT/cache/vllm"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1                 # 纯本地权重，禁止访问 huggingface.co
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export VLLM_USE_RUST_FRONTEND=0                # Python 前端更稳（工具调用/结构化输出）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export TOKENIZERS_PARALLELISM=false
export VLLM_CONFIG_ROOT="$ROOT/cache/config/vllm"  # 禁用 usage_stats 写 ~/.config/vllm
export FLASHINFER_WORKSPACE_BASE="$ROOT/cache"   # flashinfer JIT 缓存 -> cache/.cache/flashinfer（不写 ~/.cache）
# ---- CUDA JIT 工具链：用 venv 内 torch 自带的 nvidia/cu13（不动系统 CUDA） ----
NVROOT="$ROOT/.venv/lib/python3.12/site-packages/nvidia/cu13"
if [ -x "$NVROOT/bin/nvcc" ]; then
  export CUDA_HOME="$NVROOT"
  export CUDA_PATH="$NVROOT"
  export PATH="$NVROOT/bin:$ROOT/.venv/bin:$PATH"
  export LD_LIBRARY_PATH="$NVROOT/lib:$NVROOT/lib64:${LD_LIBRARY_PATH:-}"
  [ -e "$NVROOT/lib64" ] || ln -sfn lib "$NVROOT/lib64" 2>/dev/null || true
fi
mkdir -p "$ROOT/cache"/{triton,torch/inductor,torch/cuda,hf,vllm,tmp} "$ROOT/logs" "$ROOT/run"

# ---- 组装参数 ----
case "$MOE" in
  auto)    moe=() ;;
  default) moe=(--kernel-config.moe_backend default) ;;
  humming|marlin) moe=(--kernel-config.moe_backend "$MOE") ;;
  *) echo "MOE: auto、humming、marlin 或 default" >&2; exit 1 ;;
esac
if [ -n "$DRAFT" ]; then
  _df_kv=""
  _bs=()
  case "$KV" in
    fp8*) _df_kv=',"kv_cache_dtype":"bfloat16"'; _bs=(--block-size 2304) ;;
  esac
  spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"${DRAFT}\",\"num_speculative_tokens\":${DFLASH_TOK}${_df_kv}}")
  spec+=("${_bs[@]}")
else
  case "$MTP" in
    mtp)  spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPECTOK}}") ;;
    none) spec=() ;;
    *) echo "MTP: mtp 或 none" >&2; exit 1 ;;
  esac
fi
case "$VISION" in
  off)  text=(--language-model-only) ;;
  on)   text=() ;;
  *) echo "VISION: on 或 off" >&2; exit 1 ;;
esac
case "$CORS" in
  on)  cors=(--allowed-origins '["*"]') ;;
  off) cors=() ;;
  \[*) cors=(--allowed-origins "$CORS") ;;   # 自定义 JSON Origin 列表
  *) echo "CORS: on、off 或 JSON 列表" >&2; exit 1 ;;
esac
case "$PTD" in
  on)  ptd=(--enable-prompt-tokens-details) ;;
  off) ptd=() ;;
  *) echo "PTD: on 或 off" >&2; exit 1 ;;
esac

ARGS=(
  "$MODEL"
  --served-model-name "$NAME"
  --host "$HOST" --port "$PORT"
  --trust-remote-code
  --quantization fp8
  --max-model-len "$LEN"
  --gpu-memory-utilization "$UTIL"
  --max-num-seqs "$SEQS"
  --max-num-batched-tokens "$BATCH"
  --kv-cache-dtype "$KV"
  --enable-prefix-caching
  --engram-config "{\"cpu_offload\": ${ENG_CPU_OFFLOAD}, \"disk_offload\": ${ENG_DISK_OFFLOAD}}"
  --reasoning-parser qwen4
  --enable-auto-tool-choice --tool-call-parser qwen4
  "${text[@]}" "${spec[@]}" "${moe[@]}" "${cors[@]}" "${ptd[@]}" "$@"
)

echo ">>> model  : $MODEL"
echo ">>> listen : $HOST:$PORT   (len=$LEN util=$UTIL seqs=$SEQS batch=$BATCH kv=$KV mtp=$MTP/$SPECTOK moe=$MOE draft=${DRAFT:-none} engram=cpu:$ENG_CPU_OFFLOAD,disk:$ENG_DISK_OFFLOAD vision=$VISION cors=$CORS ptd=$PTD)"
echo ">>> log    : $SLOG   (sglang 格式)"
echo ">>> raw log: $LOG"

# ---- sglang 格式日志翻译器所需的环境（07-sglang-log.py） ----
export Q4_LOG_BIND_HOST="$HOST" Q4_LOG_HOST="$PROBE_HOST" Q4_LOG_PORT="$PORT" Q4_LOG_MODEL_PATH="$MODEL" Q4_LOG_NAME="$NAME"
export Q4_LOG_LEN="$LEN" Q4_LOG_CHUNK="$BATCH" Q4_LOG_MAXREQS="$SEQS" Q4_LOG_KV="$KV"
export Q4_LOG_UTIL="$UTIL" Q4_LOG_SPECTOK="$([ -n "$DRAFT" ] && echo "$DFLASH_TOK" || echo "$SPECTOK")" Q4_LOG_MTP="$([ -n "$DRAFT" ] && echo dflash || echo "$MTP")"
export Q4_LOG_ENG_CPU="$ENG_CPU_OFFLOAD" Q4_LOG_ENG_DISK="$ENG_DISK_OFFLOAD"
export Q4_LOG_FACTS="$ROOT/run/engine_facts.json"
export Q4_LOG_RAW="$LOG"   # 原始输出由翻译器落盘（避免 tee 块缓冲扭曲时序）
mkdir -p "$ROOT/run"

# 只保留本次运行的日志：启动前清空（多次重启不再叠加成多段）
for _lf in "$SLOG" "$LOG"; do [ -e "$_lf" ] && : > "$_lf"; done

# 生成启动脚本：vLLM 原始输出 → tee(raw log) → 翻译成 sglang 格式(launch log)
CMD="$ROOT/run/serve-cmd.sh"
{
  echo '#!/usr/bin/env bash'
  echo '# 由 scripts/04-serve.sh 自动生成：vLLM → sglang 格式日志管道'
  echo 'set -uo pipefail'
  printf 'exec %q serve' "$ROOT/.venv/bin/vllm"
  printf ' %q' "${ARGS[@]}"
  printf ' 2>&1 \\\n  | %q %q >> %q\n' \
    "$ROOT/.venv/bin/python" "$ROOT/scripts/07-sglang-log.py" "$SLOG"
} > "$CMD"
chmod +x "$CMD"

if [ "$FOREGROUND" = "1" ]; then
  exec bash "$CMD"
fi

# 已在运行则不重复启动
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo ">>> 已在运行 (pid $(cat "$PIDFILE"))；先 bash scripts/99-stop.sh" >&2; exit 1
fi

setsid nohup bash "$CMD" < /dev/null > /dev/null 2>&1 &
echo $! > "$PIDFILE"
echo ">>> pid $(cat "$PIDFILE")，等待就绪（最多 ${WAIT}s）..."

for i in $(seq 1 "$WAIT"); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo ">>> 进程已退出，尾部日志："; tail -40 "$LOG"; exit 1
  fi
  if curl -sf "http://$PROBE_HOST:$PORT/health" >/dev/null 2>&1; then
    echo ">>> 就绪 ✅  http://$PROBE_HOST:$PORT/v1  (${i}s，监听 $HOST:$PORT)"
    curl -s "http://$PROBE_HOST:$PORT/v1/models" | head -c 400; echo
    exit 0
  fi
  [ $((i % 30)) -eq 0 ] && echo "    ... ${i}s  $(tail -c 200 "$LOG" | tr '\n' ' ' | tail -c 120)"
  sleep 1
done
echo ">>> 超时未就绪，尾部日志：" >&2; tail -40 "$LOG"; exit 1
