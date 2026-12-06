#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ===== i18n header (EN) =====
# Field-by-field comparison of this project's log against a reference sglang launch log.
# Usage: python scripts/10-log-parity.py <reference-sglang.log> logs/launch_qwen4.log
# ----------------------------------------------------------------------
"""10-log-parity.py —— 逐字段校验本项目日志与 sglang 参考日志的格式一致性

    .venv/bin/python scripts/10-log-parity.py \
        /path/to/sglang-launch.log logs/launch_qwen4.log

输出：每一种行型在两边是否都存在、字段名（有序）是否完全一致、样例值对比。
"""
import re
import sys

TS_RE = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] ")

TEMPLATES = [
    ("server_args",              re.compile(r"^server_args=ServerArgs\((.*)\)$")),
    ("Init torch distributed begin", re.compile(r"^Init torch distributed begin\.$")),
    ("Init torch distributed ends",  re.compile(r"^Init torch distributed ends\. elapsed=[\d.]+ s, mem usage=[\d.]+ GB$")),
    ("Load weight begin",        re.compile(r"^Load weight begin\. avail mem=[\d.]+ GB$")),
    # 本项目新增行型（sglang 原版没有）：加载进度每 10% 一行
    ("Load weight progress",   re.compile(r"^Load weight progress\. pct=\d+%(?:, shards=\d+/\d+)?, elapsed=[\d.]+ s, avail mem=[\d.]+ GB\.$")),
    ("Load weight end",          re.compile(r"^Load weight end\. elapsed=[\d.]+ s, type=\S+, (?:quant=\S+, fmt=\S+, )?avail mem=[\d.]+ GB, mem usage=[\d.]+ GB\.$")),
    ("KV Cache is allocated",    re.compile(r"^KV Cache is allocated\. dtype: \S+, #tokens: [\d,]+, K size: [\d.]+ GB, V size: [\d.]+ GB$")),
    ("Memory pool end",          re.compile(r"^Memory pool end\. avail mem=[\d.]+ GB$")),
    ("Capture prefill begin",    re.compile(r"^Capture target prefill CUDA graph begin\. backend=\S+, num_tokens=\[.*\], avail mem=[\d.]+ GB$")),
    ("Capture prefill end",      re.compile(r"^Capture target prefill CUDA graph end\. elapsed=[\d.]+ s, mem usage=[\d.]+ GB, avail mem=[\d.]+ GB\.$")),
    ("Capture verify begin",     re.compile(r"^Capture target verify CUDA graph begin\. backend=\S+, num_tokens_per_req=\d+, bs=\[.*\], avail mem=[\d.]+ GB$")),
    ("Capture verify end",       re.compile(r"^Capture target verify CUDA graph end\. elapsed=[\d.]+ s, mem usage=[\d.]+ GB, avail mem=[\d.]+ GB\.$")),
    ("Capture draft begin",      re.compile(r"^Capture draft verify CUDA graph begin\. backend=\S+, num_tokens_per_req=\d+, bs=\[.*\], avail mem=[\d.]+ GB$")),
    ("Capture draft end",        re.compile(r"^Capture draft verify CUDA graph end\. elapsed=[\d.]+ s, mem usage=[\d.]+ GB, avail mem=[\d.]+ GB\.$")),
    ("max_total_num_tokens",     re.compile(r"^max_total_num_tokens=[\d,]+, chunked_prefill_size=\d+, max_prefill_tokens=\d+, max_running_requests=\d+, context_len=\d+, available_gpu_mem=[\d.]+ GB$")),
    ("Engine startup timings",   re.compile(r"^Engine startup timings \(s\): .*$")),
    ("server fired up",          re.compile(r"^The server is fired up and ready to roll!$")),
    ("Prefill batch",            re.compile(r"^Prefill batch, .*$")),
    ("Decode batch",             re.compile(r"^Decode batch, .*$")),
    ("uvicorn access",           re.compile(r'^INFO:\s+\S+ - "(?:GET|POST) \S+ HTTP/1\.1" \d+')), 
]

FIELD_RES = {
    "Load weight end": [r"elapsed", r"type", r"quant", r"fmt", r"avail mem", r"mem usage"],
    "KV Cache is allocated": [r"dtype", r"#tokens", r"K size", r"V size"],
    "Prefill batch": [r"#new-seq", r"#new-token", r"#cached-token", r"full token usage", r"mamba usage",
                      r"#running-req", r"#queue-req", r"#pending-token", r"cuda graph",
                      r"input throughput \(token/s\)"],
    "Decode batch": [r"#running-req", r"#full token", r"full token usage", r"mamba num", r"mamba usage",
                     r"accept len", r"accept rate", r"cuda graph", r"gen throughput \(token/s\)",
                     r"#queue-req"],
    "max_total_num_tokens": [r"max_total_num_tokens", r"chunked_prefill_size", r"max_prefill_tokens",
                             r"max_running_requests", r"context_len", r"available_gpu_mem"],
    "server_args": [r"model_path", r"tokenizer_path", r"trust_remote_code", r"quantization",
                    r"kv_cache_dtype", r"mem_fraction_static", r"max_running_requests",
                    r"chunked_prefill_size", r"context_length", r"host", r"port"],
}


def load(path):
    kinds = {}
    others = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = TS_RE.sub("", line.rstrip("\n"))
            if not line:
                continue
            for name, rx in TEMPLATES:
                if rx.match(line):
                    kinds.setdefault(name, []).append(line)
                    break
            else:
                others += 1
    return kinds, others


def field_order(line, fields):
    """按出现顺序返回实际命中的字段（用于校验顺序一致）。"""
    pos = []
    for f in fields:
        m = re.search(f, line)
        if m:
            pos.append((m.start(), f))
    return [f for _p, f in sorted(pos)]


def main():
    if len(sys.argv) < 3:
        print("用法: python scripts/10-log-parity.py <参考sglang日志> <本项目日志>\n"
              "例:   python scripts/10-log-parity.py ~/sglang-launch.log logs/launch_qwen4.log")
        sys.exit(2)
    ref_path = sys.argv[1]
    our_path = sys.argv[2]
    ref, ref_other = load(ref_path)
    ours, our_other = load(our_path)

    print(f"参考: {ref_path}\n本轮: {our_path}\n")
    print(f"{'行型':<28}{'参考':>6}{'本轮':>6}   字段/顺序")
    print("-" * 78)
    ok = True
    for name, _rx in TEMPLATES:
        rn, on = len(ref.get(name, [])), len(ours.get(name, []))
        note = ""
        if name in FIELD_RES:
            rf = field_order(ref[name][0], FIELD_RES[name]) if rn else []
            of = field_order(ours[name][0], FIELD_RES[name]) if on else []
            if rn and on:
                missing = [f for f in rf if f not in of]
                extra = [f for f in of if f not in rf]
                if missing or extra:
                    note = f"❌ 缺 {missing} 多 {extra}"
                    ok = False
                elif rf != of:
                    note = f"❌ 顺序不同 ref={rf} ours={of}"
                    ok = False
                else:
                    note = "✅ 字段名与顺序一致"
            elif rn and not on:
                note = "❌ 本轮缺失"
                ok = False
            elif on and not rn:
                note = "（参考无此行型）"
        print(f"{name:<28}{rn:>6}{on:>6}   {note}")
    print("-" * 78)
    print(f"未归类行数: 参考 {ref_other} / 本轮 {our_other}")

    for name in ("Prefill batch", "Decode batch", "KV Cache is allocated",
                 "max_total_num_tokens", "Load weight end"):
        if ref.get(name) and ours.get(name):
            print(f"\n[{name}]")
            print("  参考:", ref[name][0][:200])
            print("  本轮:", ours[name][0][:200])
    print("\n结论:", "✅ 字段与格式一致" if ok else "❌ 存在差异")


if __name__ == "__main__":
    main()
