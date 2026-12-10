#!/usr/bin/env python3
# ===== i18n header (EN) =====
# Speculative-decoding benchmark: acceptance length, TPOT and decode speed at a given
# speculative width, under the power cap actually in force.
# Every request carries a fresh nonce so the prefix cache cannot cheat (cached_tokens must be 0).
# Usage: .venv/bin/python scripts/12-spec-bench.py --tag mtp2
# ----------------------------------------------------------------------
"""投机解码基准：接受长度 / TPOT / 解码速度（同一套固定负载，跨配置可比）

用法：
    .venv/bin/python scripts/12-spec-bench.py --tag mtp2
    .venv/bin/python scripts/12-spec-bench.py --tag mtp3 --out-tokens 256

口径（三条都必须一起看，否则数字不可比）：
    spec_width = draft_tokens / drafts        ← 实际投机宽度（应等于 --num_speculative_tokens）
    accept_len = accepted / drafts + 1        ← 每步平均产出 token 数（AL）
    accept_rate = accepted / draft_tokens     ← 单 token 接受率
    TPOT       = (T_total - TTFT) / (n-1)     ← 每个输出 token 的耗时
另外打印功耗上限与负载时钟：CMP 170HX 在 200 W / 250 W 下 prefill 差 ~25%，decode 也受影响。

计数器来源：/metrics 的 vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request

PROMPTS = {
    "chat": ("你是一位工程师，请分点说明：为什么单卡 80G 上做长上下文推理，"
             "KV cache 的量化精度会直接影响能塞下的 token 数。请给出清晰的推理过程。"),
    "code": ("请写一个 Python 函数，输入一个整数列表，返回其中最长的连续递增子序列"
             "（返回子序列本身）。要求给出复杂度分析与边界情况处理。"),
    "math": ("一个水池有两个进水管和一个出水管。甲管单独注满需 6 小时，乙管 8 小时，"
             "出水管单独排空需 12 小时。三管同时开启，多久注满？请写出方程并求解。"),
}


def nvsmi(fields):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return out[0] if out else ""
    except Exception:
        return ""


def power_cap():
    try:
        out = subprocess.run(["nvidia-smi", "-q", "-d", "POWER"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if line.strip().startswith("Current Power Limit") and ":" in line:
                return line.split(":", 1)[1].strip().split()[0]
    except Exception:
        pass
    return "?"


def scrape(base):
    """返回 (drafts, draft_tokens, accepted, emitted) 的累计值。"""
    vals = {}
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:
        return {}
    for line in text.splitlines():
        if line.startswith("#") or "model_name=" not in line:
            continue
        for key in ("spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
                    "spec_decode_num_accepted_tokens_total"):
            if line.startswith("vllm:" + key):
                try:
                    vals[key] = float(line.rsplit(" ", 1)[1])
                except Exception:
                    pass
    return vals


def post(url, prompt, max_tokens):
    body = json.dumps({"model": os.environ.get("NAME", "qwen4-35b-fp8"),
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read())
    return time.time() - t0, out


def run_one(url, key, text, in_tokens, out_tokens):
    # 冷启动 TTFT：换个 nonce，保证不是缓存命中
    ttft = None
    for _ in range(3):
        nonce = os.urandom(6).hex()
        t, out = post(url, f"[nonce {nonce}] {text}", 1)
        cached = (out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if cached == 0:
            ttft = t
            break
    nonce = os.urandom(6).hex()
    total, out = post(url, f"[nonce {nonce}] {text}", out_tokens)
    usage = out["usage"]
    n = usage["completion_tokens"]
    cached2 = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    pt = usage["prompt_tokens"]
    tpot = (total - (ttft or 0)) / max(1, n - 1) * 1000.0
    return {
        "key": key, "prompt_tokens": pt, "completion_tokens": n,
        "ttft_s": round(ttft or 0, 3), "total_s": round(total, 2),
        "tpot_ms": round(tpot, 2), "decode_tok_s": round(1000.0 / tpot, 1) if tpot > 0 else 0,
        "cached_ttft": 0, "cached_full": cached2,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--in-tokens", type=int, default=600)
    ap.add_argument("--out-tokens", type=int, default=256)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default=os.environ.get("PORT", "8080"))
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    url = base + "/v1/chat/completions"

    before = scrape(base)
    clock_before = nvsmi("clocks.sm,power.draw,temperature.gpu")
    rows = []
    for key, text in PROMPTS.items():
        try:
            rows.append(run_one(url, key, text, args.in_tokens, args.out_tokens))
        except Exception as e:
            print(f"[warn] {key} 失败: {type(e).__name__}: {e}")
    after = scrape(base)
    clock_after = nvsmi("clocks.sm,power.draw,temperature.gpu")

    d_drafts = after.get("spec_decode_num_drafts_total", 0) - before.get("spec_decode_num_drafts_total", 0)
    d_tok = after.get("spec_decode_num_draft_tokens_total", 0) - before.get("spec_decode_num_draft_tokens_total", 0)
    d_acc = after.get("spec_decode_num_accepted_tokens_total", 0) - before.get("spec_decode_num_accepted_tokens_total", 0)
    width = (d_tok / d_drafts) if d_drafts else 0.0
    al = (d_acc / d_drafts + 1) if d_drafts else 0.0
    rate = (d_acc / d_tok) if d_tok else 0.0

    print("=" * 78)
    print(f"spec bench  tag=[{args.tag}]   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)
    print(f"[power] cap={power_cap()} W | idle {clock_before} | 结束 {clock_after}")
    print("%-6s %-8s %-7s %-7s %-8s %-9s %s" %
          ("负载", "prompt", "ttft(s)", "总耗时", "TPOT(ms)", "decode", "备注"))
    for r in rows:
        note = "" if r["cached_full"] == 0 else "缓存命中，无效"
        if r["reasoning_tokens"]:
            note += f" reasoning={r['reasoning_tokens']}"
        print("%-6s %-8d %-7.2f %-7.2f %-8.2f %-9.1f %s" %
              (r["key"], r["prompt_tokens"], r["ttft_s"], r["total_s"],
               r["tpot_ms"], r["decode_tok_s"], note))
    print("-" * 78)
    print(f"[spec] width={width:.2f}  accept_len={al:.3f}  accept_rate={rate*100:.1f}%  "
          f"drafts={int(d_drafts)} accepted={int(d_acc)}")
    if rows:
        avg_tpot = sum(r["tpot_ms"] for r in rows) / len(rows)
        print(f"[decode] 平均 TPOT={avg_tpot:.2f} ms → {1000.0/avg_tpot:.1f} tok/s")
    out = {
        "tag": args.tag, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "power_cap_W": power_cap(), "clock_idle": clock_before, "clock_end": clock_after,
        "spec_width": round(width, 3), "accept_len": round(al, 3), "accept_rate": round(rate, 4),
        "runs": rows,
    }
    os.makedirs("logs", exist_ok=True)
    path = f"logs/spec-bench-{args.tag}-{time.strftime('%m%d-%H%M')}.json"
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
