#!/usr/bin/env python3
# ===== i18n header (EN) =====
# Honest prefill probe: unique UUID-salted content per run, so the prefix cache never hits.
# Usage: python scripts/06-prefill-probe.py
# ----------------------------------------------------------------------
"""干净的 prefill 探针：每次内容唯一（UUID salt），避免 prefix cache 命中，
用返回的 usage.prompt_tokens 计算真实 prefill 吞吐。

用法：.venv/bin/python scripts/06-prefill-probe.py 8192 32768 131072
"""
import json
import random
import sys
import time
import urllib.request
import uuid

import os

PORT = os.environ.get("PORT", "18000")
BASE = os.environ.get("BASE_URL", f"http://127.0.0.1:{PORT}/v1/chat/completions")
MODEL = os.environ.get("NAME", "qwen4-35b-fp8")
WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu kernel tensor sparse attention expert router cache shard "
    "quantize matmul bandwidth latency pipeline warp block grid vector stride"
).split()


def build_prompt(target_tokens: int, salt: str) -> str:
    rnd = random.Random(salt)
    # 平均 ~1.3 token/词，粗略生成后由服务端 usage 校正
    n_words = int(target_tokens / 1.3)
    parts = [f"[{salt}]"]
    parts += [rnd.choice(WORDS) for _ in range(n_words)]
    return " ".join(parts) + "\n\n用一句话总结上面的内容。"


def probe(target_tokens: int) -> dict:
    salt = uuid.uuid4().hex[:12]
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": build_prompt(target_tokens, salt)}],
        "max_tokens": 16,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    ttft = None
    prompt_tokens = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                j = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if j.get("usage"):
                prompt_tokens = j["usage"].get("prompt_tokens")
            choices = j.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                if ttft is None:
                    ttft = time.time() - t0
    return {"target": target_tokens, "prompt_tokens": prompt_tokens, "ttft": ttft}


def main() -> None:
    targets = [int(a) for a in sys.argv[1:]] or [8192, 32768, 131072]
    print(f"{'目标':>8} {'实际tokens':>11} {'TTFT(s)':>9} {'prefill tok/s':>14}")
    for t in targets:
        try:
            r = probe(t)
        except Exception as exc:  # 例如超出 max_model_len 的 400
            print(f"{t:>8} 失败：{type(exc).__name__} {str(exc)[:80]}")
            continue
        if not r["ttft"] or not r["prompt_tokens"]:
            print(f"{t:>8} 失败")
            continue
        print(
            f"{t:>8} {r['prompt_tokens']:>11} {r['ttft']:>9.2f} "
            f"{r['prompt_tokens'] / r['ttft']:>14,.0f}"
        )


if __name__ == "__main__":
    main()
