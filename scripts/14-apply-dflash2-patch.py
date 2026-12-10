#!/usr/bin/env python3
"""把 Qwen4Exp 的 DFlash2 taps 打到当前 venv 的 vLLM 上（可反复执行；--revert 回滚）。

改两个文件，都是"加能力"，不带 dflash 的配置行为完全不变：
  1) vllm/model_executor/models/config.py   —— Qwen4Exp 允许 method="dflash"
  2) vllm/models/qwen4_exp/nvidia/model.py  —— EagleModelMixin + aux hidden-state taps

用法：
    python run/c-dflash-backup/apply.py            # 应用
    python run/c-dflash-backup/apply.py --revert   # 回滚
    python run/c-dflash-backup/apply.py --check    # 只看是否已应用

来源：https://github.com/snailbrainx/qwen4-35b-sm80 的 patches/vllm/...（只取功能必需部分，
性能钩子如 sm80_marlin_v3 / low_latency_gemm 未移植）。
"""
import argparse
import os
import pathlib
import py_compile
import shutil
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
VLLM = pathlib.Path(os.environ.get("VLLM_ROOT", REPO / ".venv/lib/python3.12/site-packages/vllm"))
HERE = REPO / "run/c-dflash-backup"
CONFIG_PY = VLLM / "model_executor/models/config.py"
MODEL_PY = VLLM / "models/qwen4_exp/nvidia/model.py"
MARK = "qwen4-dflash-taps"


def _guard_patch(text):
    old = '''        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:'''
    new = '''        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
            "dflash",  # qwen4-dflash-taps
        }:'''
    return old, new


def _model_edits():
    """(old, new) 列表，按文件从前到后排列，且每处 old 都必须唯一出现。"""
    return [
        # 1) import os
        ('''from collections.abc import Iterable
from itertools import islice

import torch''',
         '''from collections.abc import Iterable
from itertools import islice

import os
import torch'''),
        # 2) 接口导入：EagleModelMixin / SupportsEagle3
        ('''from vllm.model_executor.models.interfaces import (
    HasInnerState,''',
         '''from vllm.model_executor.models.interfaces import (
    EagleModelMixin,  # qwen4-dflash-taps
    HasInnerState,'''),
        ('''    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)''',
         '''    SupportsEagle3,  # qwen4-dflash-taps
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)'''),
        # 3) tap 辅助函数：插在解码层类之前
        ('''class Qwen4ExpDecoderLayer(nn.Module):''',
         '''# qwen4-dflash-taps：DFlash/EAGLE3 读的 aux hidden state
_T2W_TAP_MODE = os.environ.get("QWEN4_DFLASH_TAP", "mix")


def _t2w_aux_tap(
    block_input: torch.Tensor, hyper_hidden: torch.Tensor, hc_count: int
) -> torch.Tensor:
    if _T2W_TAP_MODE == "streams_mean":
        return (
            hyper_hidden.unflatten(-1, (hc_count, -1))
            .float()
            .mean(dim=-2)
            .to(block_input.dtype)
        )
    # clone：block_input 可能位于后续会被复用的融合 kernel workspace 上
    return block_input.clone()


class Qwen4ExpDecoderLayer(nn.Module):'''),
        # 4) 解码层 forward 增加 aux_out 形参
        ('''        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:''',
         '''        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        aux_out: list[torch.Tensor] | None = None,  # qwen4-dflash-taps
    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:'''),
        # 5) 在注意力输入处抓取（必须正好插在注意分支之前）
        ('''            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":''',
         '''            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if aux_out is not None:  # qwen4-dflash-taps
            aux_out.append(
                _t2w_aux_tap(block_input, hidden_states, self.config.hc_count)
            )
        if self.layer_type == "linear_attention":'''),
        # 6) 模型类接入 EagleModelMixin
        ('''class Qwen4ExpModel(nn.Module):''',
         '''class Qwen4ExpModel(nn.Module, EagleModelMixin):  # qwen4-dflash-taps'''),
        # 7) 层循环前准备收集列表
        ('''        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer''',
         '''        aux_hidden_states: list[torch.Tensor] = []  # qwen4-dflash-taps
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer'''),
        # 8) 把 aux_out 传给命中的层
        ('''                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(''',
         '''                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                aux_out=(  # qwen4-dflash-taps
                    aux_hidden_states
                    if layer_idx in self.aux_hidden_state_layers
                    else None
                ),
            )
            if deepstack_input_embeds is not None and layer_idx < len('''),
        # 9) 有 aux 时返回二元组（EAGLE3/DFlash 约定的返回形状）
        ('''        return sample_hidden_states

    def load_weights''',
         '''        if aux_hidden_states:  # qwen4-dflash-taps
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights'''),
        # 10) supported interfaces 里声明 SupportsEagle3
        ('''    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
):''',
         '''    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
    SupportsEagle3,  # qwen4-dflash-taps
):'''),
    ]


def _apply_one(path, old, new):
    text = path.read_text()
    if new in text:
        return False
    if text.count(old) != 1:
        raise SystemExit(f"[patch] 锚点不唯一或缺失（{text.count(old)} 次）: {path.name}\n---\n{old[:160]}")
    path.write_text(text.replace(old, new, 1))
    return True


def _compile(path):
    with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tf:
        py_compile.compile(str(path), cfile=tf.name, doraise=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    if a.check:
        _, g_new = _guard_patch(None)
        applied_guard = g_new in CONFIG_PY.read_text()
        applied_model = MARK in MODEL_PY.read_text()
        print(f"config.py guard: {'已应用' if applied_guard else '未应用'}")
        print(f"model.py taps  : {'已应用' if applied_model else '未应用'}")
        return

    if a.revert:
        for py in (CONFIG_PY, MODEL_PY):
            orig = HERE / (py.name + ".orig")
            if not orig.exists():
                raise SystemExit(f"[revert] 缺备份: {orig}（用 git/pip 重装 vLLM 也能恢复）")
            shutil.copy2(orig, py)
            _compile(py)
            print(f"[revert] 已恢复 {py}")
        return

    old, new = _guard_patch(None)
    changed = _apply_one(CONFIG_PY, old, new)
    print(f"[patch] config.py {'已改' if changed else '本来就有'}")
    for old, new in _model_edits():
        changed = _apply_one(MODEL_PY, old, new)
        print(f"[patch] model.py 一处 {'已改' if changed else '已有'}")
    _compile(CONFIG_PY)
    _compile(MODEL_PY)
    print("[patch] 语法检查通过")
    print("[patch] 提示：vLLM 重新安装/升级后需重跑本脚本")


if __name__ == "__main__":
    sys.exit(main())
