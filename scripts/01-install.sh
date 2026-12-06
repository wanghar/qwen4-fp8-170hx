#!/usr/bin/env bash
# ===== i18n header (EN) =====
# Create an isolated venv and install vLLM (prebuilt cu132 wheel) + flashinfer deps.
# Usage: bash scripts/01-install.sh   (idempotent; ~15 GiB of disk in this directory)
# ----------------------------------------------------------------------
# ============================================================================
# 01-install.sh —— 建隔离 venv 并安装 vLLM（预编译 cu132 wheel，无需编译整套）
#
#   bash scripts/01-install.sh
#
# 原则：只用本项目目录内的 python/uv；不 sudo、不动系统 python/pip、不装 docker、
#      不改 ~/.bashrc。所有 cache 落在 $ROOT/cache 下。
# 幂等：重复执行只会补齐缺失步骤。
# 体积：venv ≈ 11 GB，cache ≈ 4 GB，合计约 15 GB（务必放在 ext4 上）
# ============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

# vLLM 版本：nightly 0.35.0rc1.dev292+ge7aed8301（2026-12-05）
#   选它的原因：这是第一个既注册了 Qwen4MoeForConditionalGeneration、又有
#   --engram-config（PLE/ngram 表主机内存 offload）、且提供预编译 cu132 wheel 的提交。
VLLM_COMMIT="${VLLM_COMMIT:-e7aed8301aa60b6027389325ff270b89b07b4592}"
VLLM_WHEEL="${VLLM_WHEEL:-https://wheels.vllm.ai/${VLLM_COMMIT}/vllm-0.35.0rc1.dev292%2Bge7aed8301-cp38-abi3-manylinux_2_28_x86_64.whl}"
PYPI="${PYPI:-https://mirrors.aliyun.com/pypi/simple/}"
PYPI_FALLBACK="${PYPI_FALLBACK:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"
FLASHINFER_CUBIN="${FLASHINFER_CUBIN:-flashinfer-cubin==0.6.13}"

mkdir -p "$ROOT"/{logs,run,dl,cache/{uv,tmp,pip,triton,torch,hf,vllm}}

echo ">>> [0/5] 环境自检"
PY312="${PY312:-}"
if [ -z "$PY312" ]; then
  for c in python3.12 /usr/bin/python3.12 /usr/local/bin/python3.12; do
    if command -v "$c" >/dev/null 2>&1; then PY312="$(command -v "$c")"; break; fi
  done
fi
[ -n "$PY312" ] || { echo "找不到 python3.12；请先安装（Ubuntu: apt install python3.12 python3.12-venv）" >&2; exit 1; }
echo "    python: $PY312 ($("$PY312" -V 2>&1))"
echo "    root  : $ROOT"

echo ">>> [1/5] bootstrap venv（只装 uv，不污染系统）"
if [ ! -x "$ROOT/.bootstrap/bin/python" ]; then
  "$PY312" -m venv "$ROOT/.bootstrap"
fi
if [ ! -x "$ROOT/.bootstrap/bin/uv" ]; then
  "$ROOT/.bootstrap/bin/pip" install -q --upgrade pip
  "$ROOT/.bootstrap/bin/pip" install -q -i "$PYPI" --extra-index-url "$PYPI_FALLBACK" uv \
    || "$ROOT/.bootstrap/bin/pip" install -q -i "$PYPI_FALLBACK" uv
fi
UV="$ROOT/.bootstrap/bin/uv"
"$UV" --version | sed 's/^/    /'

echo ">>> [2/5] 目标 venv (python 3.12)"
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  "$UV" venv --python "$PY312" "$ROOT/.venv"
fi
"$ROOT/.venv/bin/python" -V | sed 's/^/    /'

echo ">>> [3/5] 安装 vLLM wheel（含 CUDA 13.2 预编译 .so，不触发 nvcc 编译）"
echo "    wheel: $VLLM_WHEEL"
# 说明：--index-strategy unsafe-best-match 让 uv 在多个 index 间取最优；
#       dl/ 目录可放预先下好的 wheel（慢网环境下能显著加速，尤其 nvidia-nccl-cu13）。
"$UV" pip install --python "$ROOT/.venv/bin/python" \
  --torch-backend=cu132 \
  --extra-index-url "$TORCH_INDEX" \
  --extra-index-url "$PYPI_FALLBACK" \
  --find-links "$ROOT/dl" \
  --index-strategy unsafe-best-match \
  -i "$PYPI" \
  "$VLLM_WHEEL"

echo ">>> [3.5/5] flashinfer 运行依赖（JIT 编译需要 ninja + cubin 内核包）"
"$UV" pip install --python "$ROOT/.venv/bin/python" \
  --index-strategy unsafe-best-match -i "$PYPI" --extra-index-url "$PYPI_FALLBACK" \
  ninja "$FLASHINFER_CUBIN" || echo "    [WARN] flashinfer-cubin 安装失败：采样会退回 PyTorch 实现（略慢）"

echo ">>> [4/5] 补 CUDA 链接布局（venv 内只有 libcudart.so.13，flashinfer JIT 要 -lcudart）"
SITE="$("$ROOT/.venv/bin/python" -c 'import site;print(site.getsitepackages()[0])')"
NVROOT="$SITE/nvidia/cu13"
if [ -d "$NVROOT" ]; then
  [ -e "$NVROOT/lib/libcudart.so" ] || ln -sfn libcudart.so.13 "$NVROOT/lib/libcudart.so"
  [ -e "$NVROOT/lib64" ] || ln -sfn lib "$NVROOT/lib64"
  ls -l "$NVROOT/lib/libcudart.so" | awk '{print "    ",$9,"->",$11}'
else
  echo "    [WARN] 未找到 $NVROOT（torch 版本不同？），跳过软链"
fi

echo ">>> [5/5] 版本与能力核对"
"$ROOT/.venv/bin/python" - <<'PY'
import sys
import torch, transformers, vllm
print(f"    python       {sys.version.split()[0]}")
print(f"    vllm         {vllm.__version__}")
print(f"    torch        {torch.__version__}  cuda {torch.version.cuda}")
print(f"    transformers {transformers.__version__}")
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
for a in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP"):
    print(f"    arch {a}: {a in archs}")
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import is_fp8_marlin_supported
print(f"    fp8_marlin_supported: {is_fp8_marlin_supported()}   # sm_80 上 FP8 权重靠它")
from vllm.config.engram import EngramConfig
print(f"    EngramConfig: {EngramConfig()}   # cpu_offload=True 才把 ngram 表 pin 到主机内存")
PY

cat <<EOF

>>> 安装完成 ✅
    下一步：
      1) 复制配置模板并填写权重路径： cp config.env.example config.env && vi config.env
      2) 自检：                            bash scripts/02-preflight.sh
      3) 启动：                            bash scripts/04-serve.sh
EOF
