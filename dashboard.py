#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model State Dashboard —— 仿 UI_AI.png 式样的本地大模型监控 UI
================================================================
本机 vLLM 服务 (Qwen4-35B-A3B-FP8 + MTP, 127.0.0.1:18000) 的实时监控面板。
UI 与 sglang 那套面板完全一致，只把后端与字段适配到 vLLM。

用法:
    python3 ~/qwen4-fp8-170hx/dashboard.py         # 默认 http://127.0.0.1:8093
    DASH_PORT=9000 python3 ~/qwen4-fp8-170hx/dashboard.py
    SGLANG_BASE=http://127.0.0.1:18000 python3 ~/qwen4-fp8-170hx/dashboard.py

纯 Python 标准库实现，无需额外依赖。
数据源:
  - SGLang/vLLM /metrics  (推理引擎唯一数据源：状态/吞吐/KV/权重显存/投机解码 accept len；
                          后台自适应采样：prefill 突发 0.2s / 常规 2s，见 sampler_loop)
  - nvidia-smi        (GPU 利用率/显存/温度/功耗/PCIe 链路)
  - nvidia-smi dmon   (PCIe 实时吞吐)
  - /proc/stat        (CPU)
  - /proc/diskstats   (磁盘读写)
prefill 计算（纯 /metrics，见 RATE 处详细注释）:
  sglang 的 realtime_tokens_total{mode="prefill_compute"} 在每个 prefill batch 完成时
  精确累加（不含前缀缓存命中），仪表盘对连续增量做突发归并、用批间隔求精确速率，并以
  Δprefill/Δtime_to_first_token 做每请求精确校准。
  不读 sglang log：tail/解析约束会影响 sglang 的 log 输出方式，且 log 的
  "input throughput" 在空闲后的第一批必然失真（分母含整段空闲）。
适配: SGLang 与 vLLM（自动识别 /metrics 前缀）。
"""
import glob
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("DASH_PORT", "8093"))
HOST = os.environ.get("DASH_HOST", "127.0.0.1")

SGLANG = {"base": os.environ.get("SGLANG_BASE", "http://127.0.0.1:18000"), "model": None}
# 引擎事实（权重/KV 显存、token 池、mamba 块大小）由日志翻译器启动时写入
FACTS_PATH = os.environ.get("Q4_FACTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run", "engine_facts.json"))
SGLANG_LOCK = threading.Lock()

STATE_LABEL = {
    "idle": "Idle",
    "reading": "Reading prompt",
    "generating": "Generating",
    "queued": "Queued",
    "error": "Error",
}

# ---------------------------------------------------------------- HTTP utils

def http_get(url, timeout=5):
    req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "dsh-dashboard/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_prometheus(text):
    """parse into dict[(metric_name, (label...))] = float"""
    d = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            name, val = line.rsplit(" ", 1)
            val = float(val)
        except ValueError:
            continue
        labels = ()
        if "{" in name:
            base, lab = name.split("{", 1)
            base = base.rstrip("}")
            kv = {}
            for part in lab.rstrip("}").split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    kv[k.strip()] = v.strip().strip('"')
            labels = tuple(sorted(kv.items()))
            name = base
        d[(name, labels)] = val
    return d


def sg_get(d, name, **labels):
    for (n, labs), v in d.items():
        if n != name:
            continue
        if all((k, val) in labs for k, val in labels.items()):
            return v
    return None


# ---------------------------------------------------------------- SGLang state

# prefill 测量（自算突发计测，两处原有算法都不可靠）：
#   1) sglang log 的 "input throughput (token/s)" = 本批 token 数 ÷ 距上一条 Prefill 行的间隔
#      —— 空闲后的第一批会把整段空闲算进分母，得到 0.03/7.77 这类荒谬低值（见 log 实证）；
#   2) /metrics 简单增量 Δcounter/Δ采样间隔 —— 采样间隔跨住空闲或整个短 prefill 时，
#      速率被严重低估/尖峰（实测 800 t/s 的 prefill 显示成 26 t/s）。
# 现方案（metrics 模式，数据源均为 sglang 每 prefill batch 精确更新的计数器）：
#   burst : 连续增量归并为一次突发；n>=2 批时 (tokens-first)/(t_last-t_first) 恰为
#           各 chunk 计算时间求得的精确速率（增量时刻=chunk 完成时刻）；
#   precise: Δrealtime_tokens{prefill_compute} / Δtime_to_first_token_sum —— 每个请求
#           吐出首 token 即得精确吞吐（分子不含前缀缓存命中，分母≈排队+prefill 耗时）；
#           用其滚动 EMA 给"单批突发"兜底，并回写最终精确值。
PRE_BURST_GAP = 2.5   # 超过该秒数无 prefill 增量视为突发结束
PRE_HOLD = 6.0        # 突发结束后"最近一次 prefill 速率"保留展示的秒数
DEC_HOLD = 4.0        # decode 计数器停更超过该秒数 → decode_tps 归零显示 "—"
                      # (工具调用间隔/请求结束/服务停止都不再滞留旧数字;须大于常规采样节奏 2s)

RATE = {
    "t": 0.0, "pre": None, "dec": None, "ttft": None,
    "burst": None,                     # {"start","first_t","last_t","first","tokens","n"}
    "win": deque(maxlen=512),          # (t, pre_added, ttft_added) 最近 5s 精确率窗口
    "pre_ema": None,                   # 精确速率的 EMA（单批突发兜底）
    "pre_rate": 0.0, "pre_rate_t": 0.0,  # 最近一次可信 prefill 速率 + 时刻（PRE_HOLD 内展示）
    "decode_last": 0.0,                   # 最近一次 decode 速率（仅在 dec_saw_t 新鲜期 DEC_HOLD 内展示，停更即 "—"）
    "state": "idle",
    "running": 0,
    "pre_saw_t": 0.0,                   # 最近一次采样观察到 prefill 增量的时刻（状态判定用）
    "dec_saw_t": 0.0,                   # 同上，decode
    "run_seen_t": 0.0,                  # running 由 0 变 >0 的时刻（请求刚到达时快采抓 prefill）
    "data": None, "data_t": 0.0,          # 最近一次 /metrics 解析结果缓存
}
RATE_LOCK = threading.Lock()
BOOST = {"until": 0.0}  # 仪表盘自己发过请求后短时间快采，保证本会话状态即时
WATCH = {"seen": 0.0}   # 浏览器最近一次访问 /api/metrics 的时刻（按需采样开关：没人看就几乎不打 sglang）
STATS = {"n": 0, "iv": deque(maxlen=60)}  # 采样诊断（/api/debug）: 累计次数 + 最近60次(时刻, 计划睡眠)


PRE_STATE_GAP = 3.5   # 判定“正在 prefill”的增量新鲜窗口（比合并窗口宽，防长 chunk 闪烁）
DEC_STATE_GAP = 3.0   # 判定“正在 decode”的增量新鲜窗口


def compute_state(running, queued, pre_saw_t, dec_saw_t, now, prev):
    """状态判定（纯 /metrics）。sglang 的 num_running_reqs/queue gauge 只在统计日志点
    更新，滞后 1~3.5s（实测 3.5s prefill 期间 gauge 恒 0）——只能作辅助；
    活跃相位以 realtime_tokens_total 两个 mode 的增量新鲜度判定（每 batch 精确累加）。"""
    if queued > 0:
        return "queued"
    pre_act = (now - pre_saw_t) < PRE_STATE_GAP
    dec_act = (now - dec_saw_t) < DEC_STATE_GAP
    if pre_act and (not dec_act or pre_saw_t >= dec_saw_t):
        return "reading"      # 最近的 token 增量来自 prefill batch
    if dec_act and (not pre_act or dec_saw_t > pre_saw_t):
        return "generating"   # 最近的 token 增量来自 decode batch
    if running > 0:
        return prev if prev in ("reading", "generating") else "generating"
    return "idle"


def _sum_metric(d, names):
    """对某个指标名（或其候选列表）所有 label 序列求和。"""
    for name in names:
        vals = [v for (n, _l), v in d.items() if n == name]
        if vals:
            return sum(vals)
    return None


def _max_metric(d, names):
    best = None
    for name in names:
        for (n, _l), v in d.items():
            if n == name:
                best = v if best is None else max(best, v)
    return best


def extract_engine(d):
    """从已解析的 /metrics 里按引擎提取通用字段。
    支持 sglang: 与 vllm: 前缀；都不存在则抛异常（后端不可用/未知引擎）。
    返回: engine, running, queued, used, maxtok, kv_gb, w_gb,
          pre(累计 prefill 计算 token), dec(累计 decode token), ttft(累计首token耗时和), pct(可空)
    """
    n_sg = sum(1 for (n, _l) in d.keys() if n.startswith("sglang:"))
    n_vl = sum(1 for (n, _l) in d.keys() if n.startswith("vllm:"))
    eng = None
    if n_sg >= n_vl and n_sg > 0:
        eng = "sglang"
    elif n_vl > 0:
        eng = "vllm"
    out = {"engine": eng, "running": 0, "queued": 0, "used": 0, "maxtok": 0,
           "kv_gb": None, "w_gb": None, "pre": None, "dec": None, "ttft": None,
           "pct": None, "spec": None}
    if eng == "sglang":
        out["running"] = int(sg_get(d, "sglang:num_running_reqs") or 0.0)
        out["queued"] = int(sg_get(d, "sglang:num_queue_reqs") or 0.0)
        out["used"] = int(sg_get(d, "sglang:num_used_tokens") or 0.0)
        out["maxtok"] = int(sg_get(d, "sglang:max_total_num_tokens") or 0.0)
        out["kv_gb"] = sg_get(d, "sglang:kv_cache_memory_usage_gb")
        out["w_gb"] = sg_get(d, "sglang:weight_memory_usage_gb")
        # prefill_compute 只统计实算 token（不含前缀缓存命中），每个 prefill batch 完成即累加
        out["pre"] = sg_get(d, "sglang:realtime_tokens_total", mode="prefill_compute")
        out["dec"] = sg_get(d, "sglang:realtime_tokens_total", mode="decode")
        out["ttft"] = _sum_metric(d, ["sglang:time_to_first_token_seconds_sum"])
    elif eng == "vllm":
        # 与 sglang 的 realtime_tokens_total{mode=prefill_compute} 对齐：
        # prefill 只算实算 token（扣掉前缀缓存命中），否则命中时速率虚高。
        out["running"] = int(_max_metric(d, ["vllm:num_requests_running"]) or 0.0)
        out["queued"] = int(_max_metric(d, ["vllm:num_requests_waiting"]) or 0.0)
        cu = _max_metric(d, ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_per_engine",
                             "vllm:gpu_cache_usage_perc"])
        if cu is not None:
            out["pct"] = cu * 100.0 if cu <= 1.01 else cu
        pre_all = _sum_metric(d, ["vllm:prompt_tokens_sum", "vllm:prompt_tokens_total"])
        pre_cached = _sum_metric(d, ["vllm:prompt_tokens_cached_sum", "vllm:prompt_tokens_cached_total"])
        if pre_all is not None:
            out["pre"] = max(0.0, pre_all - (pre_cached or 0.0))
        out["dec"] = _sum_metric(d, ["vllm:generation_tokens_sum", "vllm:generation_tokens_total"])
        out["ttft"] = _sum_metric(d, ["vllm:time_to_first_token_seconds_sum"])
        # token 池容量：vllm:cache_config_info{ kv_cache_size_tokens, ... } 的 label
        for (n, labs), _v in d.items():
            if n != "vllm:cache_config_info":
                continue
            kv = dict(labs)
            try:
                out["maxtok"] = int(float(kv.get("kv_cache_size_tokens", 0) or 0))
            except (TypeError, ValueError):
                pass
        if out["maxtok"] and out["pct"] is not None:
            out["used"] = int(round(out["maxtok"] * out["pct"] / 100.0))
        # 投机解码接受长度：Δaccepted/Δdrafts + 1（与 sglang:spec_accept_length 同义）
        acc = _sum_metric(d, ["vllm:spec_decode_num_accepted_tokens_total"])
        drafts = _sum_metric(d, ["vllm:spec_decode_num_drafts_total"])
        if acc is not None and drafts:
            out["spec"] = acc / drafts + 1.0
        facts = _load_facts()
        if facts:
            out["kv_gb"] = facts.get("kv_gb")
            out["w_gb"] = facts.get("weights_gb")
            if not out["maxtok"] and facts.get("max_tokens"):
                out["maxtok"] = int(facts["max_tokens"])
    if eng is None:
        raise RuntimeError("no sglang:/vllm: metrics found (unknown inference backend)")
    return out


def _sample_once():
    """抓取一次 /metrics 并更新速率/状态。后端不可达时抛出异常。"""
    d = parse_prometheus(http_get(SGLANG["base"].rstrip("/") + "/metrics", 3))
    ex = extract_engine(d)
    now = time.time()
    pre, dec, ttft = ex["pre"], ex["dec"], ex["ttft"]
    running, queued = ex["running"], ex["queued"]
    with RATE_LOCK:
        prev_t, prev_pre, prev_dec, prev_ttft = RATE["t"], RATE["pre"], RATE["dec"], RATE["ttft"]
        prev_state, prev_running = RATE["state"], RATE["running"]
        dt = (now - prev_t) if prev_t > 0 else 0.0
        pre_added = ttft_added = 0.0
        dec_rate = 0.0
        if dt >= 0.1:  # 防止重复采样造成除零/尖峰
            if pre is not None and prev_pre is not None:
                if pre >= prev_pre:
                    pre_added = pre - prev_pre
                else:  # 引擎重启/计数器回退：丢弃旧基线
                    RATE["burst"] = None
                    RATE["win"].clear()
                    RATE["pre_rate"] = 0.0
                    RATE["pre_saw_t"] = 0.0
            if dec is not None and prev_dec is not None:
                if dec >= prev_dec:
                    dec_rate = (dec - prev_dec) / dt
                else:  # 引擎重启/计数器回退：旧速率立即作废
                    RATE["decode_last"] = 0.0
                    RATE["dec_saw_t"] = 0.0
            if ttft is not None and prev_ttft is not None and ttft >= prev_ttft:
                ttft_added = ttft - prev_ttft
        if dec_rate > 0:
            RATE["decode_last"] = dec_rate
            RATE["dec_saw_t"] = now

        # --- prefill 突发归并：增量出现在哪个采样点，哪个采样点即“chunk 完成时刻”
        if pre_added > 0:
            RATE["pre_saw_t"] = now
            b = RATE["burst"]
            if b is None or (now - b["last_t"]) > PRE_BURST_GAP:
                RATE["burst"] = b = {"start": prev_t, "first_t": now, "last_t": now,
                                     "first": pre_added, "tokens": pre_added, "n": 1}
            else:
                b["tokens"] += pre_added
                b["n"] += 1
                b["last_t"] = now

        # --- 精确率窗口：Δprefill_compute / Δttft_sum
        # sglang 在请求吐出首 token 时观测 TTFT，分子则随每个 prefill batch 实时累加；
        # 突发进行中不做该估计（分子已进、分母未到，会虚高），突发结束后自动校准。
        win = RATE["win"]
        win.append((now, pre_added, ttft_added))
        win_s = 5.0 if ex["engine"] == "sglang" else 8.0
        while win and now - win[0][0] > win_s:
            win.popleft()
        burst_quiet = RATE["burst"] is None or (now - RATE["burst"]["last_t"]) >= PRE_BURST_GAP
        # 首 token 刚观测到且本轮无 prefill 增量 → 该请求分子已完整，可立即精确（免等 2.5s 静默）
        first_token_now = (ttft_added > 0.001) and (pre_added == 0)
        if (ex["engine"] != "sglang") or burst_quiet or first_token_now:
            w_pre = sum(x[1] for x in win)
            w_ttft = sum(x[2] for x in win)
            if w_pre >= 8 and w_ttft >= 0.05:  # 窗口内确有请求到达首 token
                acc = w_pre / w_ttft
                if 10.0 < acc < 500000.0:
                    RATE["pre_ema"] = acc if RATE["pre_ema"] is None else \
                        0.5 * RATE["pre_ema"] + 0.5 * acc
                    RATE["pre_rate"], RATE["pre_rate_t"] = acc, now

        if running > 0 and prev_running == 0:
            RATE["run_seen_t"] = now
        state = compute_state(running, queued, RATE["pre_saw_t"], RATE["dec_saw_t"],
                              now, prev_state)
        RATE.update(t=now, pre=pre, dec=dec, ttft=ttft, state=state,
                    running=running, data=d, data_t=now)
    return d


def _prefill_display(now):
    """当前应展示的 prefill 速率（须持有 RATE_LOCK）。
    突发进行中/刚结束（PRE_HOLD 内）：n>=2 批时用批间隔精确速率；单批突发用 EMA 兜底。
    同时与最近一次“精确值”比较，取更新鲜者；都过期则回 0。"""
    cands = []
    b = RATE["burst"]
    if b is not None and (now - b["last_t"]) < PRE_HOLD:
        r = None
        span = b["last_t"] - b["first_t"]
        if b["n"] >= 2 and span > 0.05:      # 批间隔=chunk 计算时间 → 精确
            r = max(0.0, b["tokens"] - b["first"]) / span
        elif RATE["pre_ema"]:                 # 单批突发：用最近精确率
            r = RATE["pre_ema"]
        else:
            span2 = b["last_t"] - b["start"]
            if span2 > 0.1:                   # 冷启动第一个突发：按观测窗口估算
                r = b["tokens"] / span2
        if r:
            cands.append((b["last_t"], r))
    if RATE["pre_rate"] and (now - RATE["pre_rate_t"]) < PRE_HOLD:
        cands.append((RATE["pre_rate_t"], RATE["pre_rate"]))
    if not cands:
        return 0.0
    return max(cands, key=lambda x: x[0])[1]


def sampler_loop():
    """后台自适应采样（与浏览器轮询解耦），尽量少打后端 access log：
    - 无浏览器在看（/api/metrics 8s 无访问且非自发起请求）：仅 60s 一次心跳，
      保持错误探测——sglang access log 不再被 "GET /metrics 200 OK" 刷屏；
      （launch_user.sh 还配了 --uvicorn-access-log-exclude-prefixes /metrics /health，
      双保险：重启 sglang 后即使高频采也不落 log）
    - prefill 突发进行中 / 请求刚到达 3s 内：0.2s —— 突发间隔计测与
      Δprefill/Δttft 精确校准都依赖密集采样点；
    - 仪表盘自己刚发过请求（/api/chat 后 30s 内）：0.3s，本会话状态即时；
    - 其余（decode 中 / 空闲但有人看）：2s —— decode 连续，2s 窗口足够准。
    """
    while True:
        now = time.time()
        if (now - WATCH["seen"]) > 8.0 and now >= BOOST["until"]:
            try:
                _sample_once()
            except Exception:
                pass
            STATS["n"] += 1
            STATS["iv"].append((round(now, 1), "heartbeat"))
            # 心跳期按 0.5s 粒度打盹:浏览器一出现(或自发起 chat 触发 BOOST)立刻恢复采样
            t_end = time.time() + 60.0
            while time.time() < t_end:
                time.sleep(0.5)
                if (time.time() - WATCH["seen"]) < 8.0 or time.time() < BOOST["until"]:
                    break
            continue
        sleep_s = 2.0
        why = "steady"
        try:
            _sample_once()
            now = time.time()
            with RATE_LOCK:
                running = RATE.get("running", 0)
                b = RATE["burst"]
                burst_open = b is not None and (now - b["last_t"]) < PRE_BURST_GAP
                just_arrived = RATE["run_seen_t"] > 0 and (now - RATE["run_seen_t"]) < 3.0
            if burst_open or (running > 0 and just_arrived):
                sleep_s = 0.2
                why = "burst"
            elif now < BOOST["until"]:
                sleep_s = 0.3
                why = "boost"
            else:
                sleep_s = 2.0
        except Exception:
            sleep_s = 3.0  # 后端暂时不可达，稍后重试
            why = "error"
        STATS["n"] += 1
        STATS["iv"].append((round(now, 1), why))
        time.sleep(sleep_s)


def sglang_metrics():
    now = time.time()
    with RATE_LOCK:
        have = RATE["data"] is not None
        stale = (now - RATE["data_t"]) > 30
    if (not have) or stale:
        _sample_once()  # 冷启动补一次；数据超 30s 说明采样线程可能在重试，探一次以暴露 Error
    with RATE_LOCK:
        d = RATE["data"]
        state = RATE["state"]
        prefill_tps = _prefill_display(now)
        # decode 新鲜度门控:计数器停更 DEC_HOLD 秒(请求结束/工具调用间隔/服务停止)→ 归零显示 "—"
        decode_last = RATE["decode_last"] if (now - RATE["dec_saw_t"]) < DEC_HOLD else 0.0
    ex = extract_engine(d)
    running, queued = ex["running"], ex["queued"]
    used, maxtok = ex["used"], ex["maxtok"]
    kv_gb, w_gb = ex["kv_gb"], ex["w_gb"]
    pct = ex["pct"]
    if pct is None:
        pct = round(100.0 * used / maxtok, 1) if maxtok else 0.0
    else:
        pct = round(pct, 1)
    acc = sg_get(d, "sglang:spec_accept_length") if ex["engine"] == "sglang" else ex.get("spec")

    return {
        "state": state,
        "state_label": STATE_LABEL[state],
        "running": running,
        "queued": queued,
        "decode_tps": round(decode_last, 1),
        "prefill_tps": round(prefill_tps, 1),
        "tokens_used": used,
        "tokens_max": maxtok,
        "pct": pct,
        "kv_gb": kv_gb,
        "weights_gb": w_gb,
        "engine": ex["engine"],
        "model": get_model_name(),
        "accept_len": (round(acc, 2) if acc and acc > 0 else None),
        "source": "metrics",
    }


FACTS_CACHE = {"t": 0.0, "data": None}


def _load_facts():
    """读取日志翻译器写的引擎事实（权重/KV 显存、token 池）；30s 缓存。"""
    now = time.time()
    if FACTS_CACHE["data"] is not None and (now - FACTS_CACHE["t"]) < 30:
        return FACTS_CACHE["data"]
    try:
        with open(FACTS_PATH, "r", encoding="utf-8") as f:
            FACTS_CACHE["data"] = json.load(f)
            FACTS_CACHE["t"] = now
    except Exception:
        pass
    return FACTS_CACHE["data"]


def get_model_name():
    with SGLANG_LOCK:
        if SGLANG.get("model"):
            return SGLANG["model"]
    name = "qwen4-35b-fp8"
    try:
        j = json.loads(http_get(SGLANG["base"].rstrip("/") + "/v1/models", 4))
        data = j.get("data") or []
        if data and data[0].get("id"):
            name = data[0]["id"]
    except Exception:
        pass
    with SGLANG_LOCK:
        SGLANG["model"] = name
    return name


# ---------------------------------------------------------------- GPU (nvidia-smi)

GPU_CMD_FULL = [
    "nvidia-smi",
    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current",
    "--format=csv,noheader,nounits",
]
GPU_CMD_MIN = [
    "nvidia-smi",
    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
    "--format=csv,noheader,nounits",
]
GPU_CACHE = {"t": 0.0, "data": None}
GPU_LOCK = threading.Lock()


def _f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _gpu_from_smi(p):
    return {
        "name": p[0] if len(p) > 0 and p[0] not in ("", "[N/A]") else None,
        "util": _f(p[1]) if len(p) > 1 else None,
        "mem_used": _f(p[2]) if len(p) > 2 else None,      # MiB
        "mem_total": _f(p[3]) if len(p) > 3 else None,    # MiB
        "temp": _f(p[4]) if len(p) > 4 else None,
        "power": _f(p[5]) if len(p) > 5 else None,        # W
        "power_limit": _f(p[6]) if len(p) > 6 else None,  # W
        "pcie_gen": p[7] if len(p) > 7 and p[7] not in ("", "[N/A]") else None,
        "pcie_width": p[8] if len(p) > 8 and p[8] not in ("", "[N/A]") else None,
    }


def _sysfs_pcie():
    """Fallback: read NVIDIA GPU PCIe link gen/width from sysfs."""
    try:
        import glob
        for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
            try:
                with open(dev + "/current_link_speed") as f:
                    speed_raw = f.read().strip()
                m = re.match(r"([0-9.]+)", speed_raw)
                if not m:
                    continue
                speed = float(m.group(1))
                width = int(open(dev + "/current_link_width").read().strip())
                gen = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}.get(speed)
                if gen:
                    return {"pcie_gen": str(gen), "pcie_width": str(width)}
            except Exception:
                continue
    except Exception:
        pass
    return {}


def get_gpu():
    with GPU_LOCK:
        if GPU_CACHE["data"] is not None and time.time() - GPU_CACHE["t"] < 0.8:
            return GPU_CACHE["data"]
    data = None
    for cmd in (GPU_CMD_FULL, GPU_CMD_MIN):  # 全字段失败时降级为最小字段
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
            if out.returncode == 0 and out.stdout.strip():
                p = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
                if p and p[0] not in ("", "[N/A]"):
                    data = _gpu_from_smi(p)
                    break
        except Exception:
            continue
    if data is None:  # nvidia-smi unavailable (NVML blocked) -> sysfs fallback
        data = {
            "name": "NVIDIA CMP 170HX", "util": None,
            "mem_used": None, "mem_total": None,
            "temp": None, "power": None, "power_limit": None,
            "pcie_gen": None, "pcie_width": None,
        }
        data.update(_sysfs_pcie())
    with GPU_LOCK:
        if data is not None:
            GPU_CACHE.update(t=time.time(), data=data)
        elif GPU_CACHE["data"] is not None:
            data = GPU_CACHE["data"]  # stale but useful
    return data


PCIE = {"tx": None, "rx": None}


def pcie_loop():
    """persistent `nvidia-smi dmon -s p` reader; updates PCIE tx/rx (MB/s)."""
    while True:
        try:
            p = subprocess.Popen(
                ["nvidia-smi", "dmon", "-s", "p", "-d", "1", "-c", "999999"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
            rx_i, tx_i = None, None
            for line in p.stdout:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    cols = [c.strip().lower() for c in line.strip("#").split("|")]
                    for i, c in enumerate(cols):
                        if "rx" in c:
                            rx_i = i
                        if "tx" in c:
                            tx_i = i
                    continue
                vals = [c.strip() for c in line.split("|")]
                if rx_i is None:  # no header seen: assume cols 1,2
                    rx_i, tx_i = 1, 2
                for i, key in ((rx_i, "rx"), (tx_i, "tx")):
                    if i is not None and i < len(vals):
                        v = _f(vals[i])
                        if v is not None:
                            PCIE[key] = v
            p.wait()
        except Exception:
            pass
        time.sleep(3)


threading.Thread(target=pcie_loop, daemon=True).start()


# ---------------------------------------------------------------- CPU / disk

CPU_LAST = {"t": None, "idle": None, "total": None}
CPU_INFO = None


def cpu_info():
    global CPU_INFO
    if CPU_INFO:
        return CPU_INFO
    cores = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("cpu cores"):
                    cores = int(line.split(":")[1].strip())
                    break
    except Exception:
        pass
    threads = os.cpu_count() or 1
    CPU_INFO = (cores, threads)
    return CPU_INFO


def cpu_sample():
    try:
        with open("/proc/stat") as f:
            parts = f.readline().split()
        vals = list(map(int, parts[1:]))
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
    except Exception:
        return None
    now = time.time()
    out = None
    if CPU_LAST["t"] is not None and total > CPU_LAST["total"]:
        dt = max(now - CPU_LAST["t"], 0.2)
        dtotal = total - CPU_LAST["total"]
        didle = idle - CPU_LAST["idle"]
        pct = 100.0 * (1.0 - didle / dtotal) if dtotal > 0 else 0.0
        out = {"pct": max(0.0, min(100.0, pct))}
    CPU_LAST.update(t=now, idle=idle, total=total)
    if out is None:
        out = {"pct": 0.0}
    cores, threads = cpu_info()
    out["cores"] = cores
    out["threads"] = threads
    return out


DISK_RE = re.compile(r"^(sd[a-z]+|xvd[a-z]+|nvme\d+n\d+|mmcblk\d+|dm-\d+)$")
DISK_LAST = {"t": None, "r": None, "w": None}


def disk_sample():
    r = w = 0
    try:
        with open("/proc/diskstats") as f:
            for line in f:
                p = line.split()
                if len(p) < 10:
                    continue
                if not DISK_RE.match(p[2]):
                    continue
                r += int(p[5])
                w += int(p[9])
    except Exception:
        return {"read": None, "write": None}
    now = time.time()
    out = {"read": None, "write": None}
    if DISK_LAST["t"] is not None:
        dt = max(now - DISK_LAST["t"], 0.2)
        if DISK_LAST["r"] is not None:
            out["read"] = max(0.0, (r - DISK_LAST["r"]) * 512 / 1048576.0 / dt)
            out["write"] = max(0.0, (w - DISK_LAST["w"]) * 512 / 1048576.0 / dt)
    DISK_LAST.update(t=now, r=r, w=w)
    return out


# ---------------------------------------------------------------- /api/metrics

def build_metrics():
    WATCH["seen"] = time.time()
    out = {"ok": True, "error": None}
    try:
        out.update(sglang_metrics())
    except Exception as e:
        out.update({
            "state": "error",
            "state_label": STATE_LABEL["error"],
            "error": str(e)[:300],
            "running": 0, "queued": 0,
            "decode_tps": 0.0, "prefill_tps": 0.0,
            "tokens_used": 0, "tokens_max": 0, "pct": 0.0,
            "kv_gb": None, "weights_gb": None, "model": None,
        })
    out["gpu"] = get_gpu()
    out["pcie"] = {"tx": PCIE["tx"], "rx": PCIE["rx"]}
    out["cpu"] = cpu_sample()
    out["disk"] = disk_sample()
    return out


# ---------------------------------------------------------------- HTTP server

class Handler(BaseHTTPRequestHandler):
    server_version = "dsh-dashboard/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _sse(self):
        """SSE 推送通道：0.4s 全量快照。方向为 dashboard→浏览器，不碰 sglang。
        循环内调 build_metrics() → 顺带刷新 WATCH（有流即视为有人在看）。"""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            while True:
                payload = json.dumps(build_metrics(), ensure_ascii=False).encode()
                self.wfile.write(b"data: " + payload + b"\n\n")
                self.wfile.flush()
                time.sleep(0.4)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass  # 浏览器关闭/切换标签页主动断开

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/metrics":
            self._send(200, build_metrics())
        elif self.path == "/api/stream":
            self._sse()
        elif self.path == "/api/health":
            self._send(200, {"ok": True})
        elif self.path == "/api/debug":
            now = time.time()
            with RATE_LOCK:
                snap = {"samples_total": STATS["n"],
                        "recent": list(STATS["iv"])[-30:],
                        "burst": RATE["burst"],
                        "pre_saw_dt": round(now - RATE["pre_saw_t"], 2),
                        "run_seen_dt": round(now - RATE["run_seen_t"], 2)}
            self._send(200, {"watch_age": round(now - WATCH["seen"], 2),
                             "boost_left": round(BOOST["until"] - now, 2), **snap})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        if self.path == "/api/config":
            base = (body.get("sglang_base") or "").strip()
            if base:
                base = base.rstrip("/")
                try:
                    http_get(base + "/health", 3)
                    with SGLANG_LOCK:
                        SGLANG["base"] = base
                        SGLANG["model"] = None
                    self._send(200, {"ok": True, "sglang_base": base})
                except Exception as e:
                    self._send(500, {"ok": False, "error": "cannot reach " + base + ": " + str(e)[:150]})
            else:
                self._send(400, {"ok": False, "error": "sglang_base required"})
        elif self.path == "/api/chat":
            self._chat(body)
        else:
            self._send(404, {"error": "not found"})

    def _chat(self, body):
        BOOST["until"] = time.time() + 30.0  # 本地发起的请求：短时间快采，状态即时可见
        prompt = body.get("prompt")
        if not prompt and isinstance(body.get("messages"), list) and body["messages"]:
            prompt = body["messages"][-1].get("content", "")
        if not prompt:
            self._send(400, {"error": "prompt required"})
            return
        payload = {
            "model": get_model_name(),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(body.get("max_tokens", 512)),
            "temperature": float(body.get("temperature", 0.7)),
            "stream": bool(body.get("stream", True)),
        }
        if payload["stream"]:
            payload["stream_options"] = {"include_usage": True}
        url = SGLANG["base"].rstrip("/") + "/v1/chat/completions"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=600)
        except Exception as e:
            self._send(502, {"error": "sglang request failed: " + str(e)[:300]})
            return
        if payload["stream"]:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for raw in resp:
                    self.wfile.write(raw)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send(200, resp.read())


# ---------------------------------------------------------------- UI (仿 UI_AI.png)

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model state · local LLM</title>
<style>
:root{
  --bg:#0d0f12; --panel:#171a1f; --border:#262a30;
  --fg:#f4f6f9; --dim:#8b929c; --dim2:#6b7280;
  --blue:#4f9cf9; --green:#3ddc84; --amber:#e8b93e; --red:#ef5470;
}
*{box-sizing:border-box;margin:0;padding:0}
[hidden]{display:none!important}
body{
  background:var(--bg);color:var(--fg);min-height:100vh;
  font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Noto Sans CJK SC",sans-serif;
  padding:28px clamp(16px,5.5vw,72px) 110px;
}
.wrap{max-width:1240px;margin:0 auto;display:flex;flex-direction:column;gap:16px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:18px 20px}

/* ---- banner ---- */
.banner .row1{display:flex;align-items:center;gap:18px;flex-wrap:wrap}
.banner h1{font-size:19px;font-weight:700;letter-spacing:.2px}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{display:inline-flex;align-items:center;gap:7px;padding:5px 13px;border-radius:999px;
  font-size:12.5px;font-weight:600;opacity:.42;transition:opacity .25s,box-shadow .25s}
.pill .dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.pill.idle{background:#23262c;color:#9aa0ad}
.pill.reading{background:rgba(79,156,249,.14);color:var(--blue)}
.pill.generating{background:rgba(61,220,132,.13);color:var(--green)}
.pill.queued{background:rgba(232,185,62,.13);color:var(--amber)}
.pill.error{background:rgba(239,84,112,.14);color:var(--red)}
.pill.active{opacity:1;box-shadow:inset 0 0 0 1px rgba(255,255,255,.28)}
.banner .row2{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-top:16px}
.banner .row2 .lbl{font-size:14px;color:#c9ced8}
.banner .row2 .meta{font-size:12.5px;color:var(--dim);font-variant-numeric:tabular-nums;white-space:nowrap}
.track{margin-top:10px;height:8px;border-radius:999px;background:#262b31;overflow:hidden}
.fill{height:100%;width:0%;border-radius:999px;background:var(--dim);transition:width .4s ease,background .3s}

/* ---- grid ---- */
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
@media(max-width:1080px){.grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:600px){.grid{grid-template-columns:1fr}}
.card-h{display:flex;align-items:center;gap:8px;color:var(--dim);font-size:12.5px;font-weight:600}
.card-h svg{width:17px;height:17px;flex:none}
.big{font-size:30px;font-weight:700;letter-spacing:-.5px;margin-top:10px;font-variant-numeric:tabular-nums;line-height:1.15}
.big.text{font-size:23px;letter-spacing:0}
.unit{font-size:13px;color:var(--dim);font-weight:500;margin-left:5px;letter-spacing:0}
.cap{color:var(--dim2);font-size:12px;margin-top:3px;min-height:17px}
canvas.spark{width:100%;height:42px;display:block;margin-top:10px}
.vals{display:flex;gap:26px;margin-top:10px}
.vals .big{font-size:24px;margin-top:0}

/* ---- floating buttons ---- */
.fabs{position:fixed;right:22px;top:50%;transform:translateY(-50%);display:flex;flex-direction:column;gap:12px;z-index:50}
.fab{width:48px;height:48px;border-radius:50%;border:none;cursor:pointer;display:grid;place-items:center;
  box-shadow:0 6px 18px rgba(0,0,0,.45);transition:transform .15s}
.fab:hover{transform:scale(1.08)}
.fab:active{transform:scale(.97)}
.fab svg{width:20px;height:20px;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.fab.magenta{background:#d6336c}
.fab.magenta svg{stroke:#fff}
.fab.yellow{background:#f5c518}
.fab.yellow svg{stroke:#1c1a10}

/* ---- modals ---- */
.overlay{position:fixed;inset:0;background:rgba(5,7,10,.66);backdrop-filter:blur(3px);
  display:flex;align-items:center;justify-content:center;z-index:100}
.modal{width:min(540px,92vw);max-height:86vh;overflow:auto;background:var(--panel);
  border:1px solid var(--border);border-radius:16px;padding:20px}
.modal-h{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.modal-h b{font-size:15px}
.x{background:none;border:none;color:var(--dim);font-size:22px;cursor:pointer;line-height:1}
.x:hover{color:var(--fg)}
.modal textarea,.modal input{width:100%;background:#0f1216;border:1px solid var(--border);border-radius:10px;
  color:var(--fg);padding:10px 12px;font:inherit;outline:none;resize:vertical}
.modal textarea:focus,.modal input:focus{border-color:var(--blue)}
.row{display:flex;gap:10px;align-items:center;margin-top:12px;flex-wrap:wrap}
.field{flex:1;min-width:170px}
.field label{display:block;font-size:12px;color:var(--dim);margin-bottom:5px}
.btn{background:var(--blue);color:#fff;border:none;border-radius:10px;padding:9px 16px;font:inherit;font-weight:600;cursor:pointer}
.btn:hover{filter:brightness(1.1)}
.btn:disabled{opacity:.5;cursor:wait}
.btn.ghost{background:#23262c;color:var(--fg)}
.dim{color:var(--dim);font-size:12px}
.out{margin-top:12px;background:#0f1216;border:1px solid var(--border);border-radius:10px;padding:12px;
  max-height:300px;overflow:auto;white-space:pre-wrap;word-break:break-word;
  font:12.5px/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;color:#c9ced8}
</style>
</head>
<body>
<div class="wrap">

  <!-- ======== Model state banner ======== -->
  <div class="card banner">
    <div class="row1">
      <h1>Model state</h1>
      <div class="pills">
        <span class="pill idle" data-state="idle"><span class="dot"></span>Idle</span>
        <span class="pill reading" data-state="reading"><span class="dot"></span>Reading</span>
        <span class="pill generating" data-state="generating"><span class="dot"></span>Generating</span>
        <span class="pill queued" data-state="queued"><span class="dot"></span>Queued</span>
        <span class="pill error" data-state="error"><span class="dot"></span>Error</span>
      </div>
    </div>
    <div class="row2">
      <span class="lbl" id="stateLabel">Idle</span>
      <span class="meta" id="progressText">—</span>
    </div>
    <div class="track"><div class="fill" id="bar"></div></div>
  </div>

  <!-- ======== metrics grid ======== -->
  <div class="grid">

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 15l3.5-3.5"/><path d="M20.5 15.5a8.5 8.5 0 1 0-17 0"/></svg>
        <span>Speed</span>
      </div>
      <div class="vals">
        <div class="val"><div class="big"><span id="v-dec">—</span><span class="unit">t/s</span></div><div class="cap">Decode now</div></div>
        <div class="val"><div class="big"><span id="v-pre">—</span><span class="unit">t/s</span></div><div class="cap">Prefill now</div></div>
      </div>
      <canvas id="sp-speed" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M9 3.5v2M12 3.5v2M15 3.5v2M9 18.5v2M12 18.5v2M15 18.5v2M3.5 9h2M3.5 12h2M3.5 15h2M18.5 9h2M18.5 12h2M18.5 15h2"/></svg>
        <span>GPU load</span>
      </div>
      <div class="big"><span id="v-gpu">—</span><span class="unit">%</span></div>
      <div class="cap" id="c-gpu">—</div>
      <canvas id="sp-gpu" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 12.5l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg>
        <span>VRAM</span>
      </div>
      <div class="big"><span id="v-vram">—</span><span class="unit">/ <span id="v-vramtot">—</span> GB</span></div>
      <div class="cap" id="c-vram">—</div>
      <canvas id="sp-vram" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M14 4a2 2 0 0 0-4 0v9.3a4 4 0 1 0 4 0V4z"/><circle cx="12" cy="17" r="1.4"/></svg>
        <span>GPU temp</span>
      </div>
      <div class="big"><span id="v-temp">—</span><span class="unit">°C</span></div>
      <div class="cap" id="c-temp">&nbsp;</div>
      <canvas id="sp-temp" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2L4.5 13.5H11L10 22l8.5-11.5H12L13 2z"/></svg>
        <span>Power</span>
      </div>
      <div class="big"><span id="v-power">—</span><span class="unit">W</span></div>
      <div class="cap" id="c-power">—</div>
      <canvas id="sp-power" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12h15"/><path d="M13 6l6 6-6 6"/></svg>
        <span>PCIe</span>
      </div>
      <div class="big text"><span id="v-pcie">—</span></div>
      <div class="cap" id="c-pcie">—</div>
      <canvas id="sp-pcie" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/></svg>
        <span>CPU</span>
      </div>
      <div class="big"><span id="v-cpu">—</span><span class="unit">%</span></div>
      <div class="cap" id="c-cpu">—</div>
      <canvas id="sp-cpu" class="spark"></canvas>
    </div>

    <div class="card">
      <div class="card-h">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5v13c0 1.7 3.6 3 8 3s8-1.3 8-3v-13"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg>
        <span>Disk read</span>
      </div>
      <div class="big"><span id="v-disk">—</span><span class="unit">MB/s</span></div>
      <div class="cap" id="c-disk">—</div>
      <canvas id="sp-disk" class="spark"></canvas>
    </div>

  </div>
</div>

<!-- ======== floating buttons ======== -->
<div class="fabs">
  <button class="fab magenta" id="fabChat" title="Send a test prompt" aria-label="Send a test prompt">
    <svg viewBox="0 0 24 24"><path d="M22 2L11 13"/><path d="M22 2l-7 20-4-9-9-4 20-7z"/></svg>
  </button>
  <button class="fab yellow" id="fabCfg" title="Settings" aria-label="Settings">
    <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
  </button>
</div>

<!-- ======== chat modal ======== -->
<div class="overlay" id="chatModal" hidden>
  <div class="modal">
    <div class="modal-h"><b>Quick test</b><button class="x" data-close="chatModal">×</button></div>
    <textarea id="chatPrompt" rows="3">你好，请用一句话介绍自己。</textarea>
    <div class="row">
      <button class="btn" id="chatSend">Send</button>
      <span class="dim" id="chatMeta"></span>
    </div>
    <pre class="out" id="chatOut" hidden></pre>
  </div>
</div>

<!-- ======== settings modal ======== -->
<div class="overlay" id="cfgModal" hidden>
  <div class="modal">
    <div class="modal-h"><b>Settings</b><button class="x" data-close="cfgModal">×</button></div>
    <div class="field" style="min-width:0">
      <label>SGLang endpoint</label>
      <input id="cfgBase" type="text" value="http://127.0.0.1:8080">
    </div>
    <div class="row">
      <div class="field">
        <label>Poll interval (s)</label>
        <input id="cfgPoll" type="number" min="0.5" max="30" step="0.5" value="1">
      </div>
    </div>
    <div class="row">
      <button class="btn" id="cfgApply">Apply</button>
      <button class="btn ghost" id="benchBtn">Run quick benchmark (300 tokens)</button>
    </div>
    <div class="row"><span class="dim" id="cfgStatus"></span><span class="dim" id="benchOut"></span></div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const MAXP = 90;
const COLORS = {
  speed:"#3ddc84", gpu:"#3ddc84", vram:"#3ddc84", temp:"#e8b93e",
  power:"#4f9cf9", pcie:"#4f9cf9", cpu:"#3ddc84", disk:"#4f9cf9"
};
const BARCOLOR = {idle:"#3a3f47", reading:"#4f9cf9", generating:"#3ddc84", queued:"#e8b93e", error:"#ef5470"};
const hist = {speed:[],gpu:[],vram:[],temp:[],power:[],pcie:[],cpu:[],disk:[]};
let pollMs = 1000, timer = null;

const fnum = (n,d=0) => (n==null||isNaN(n)) ? "—" :
  Number(n).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});

function push(k,v){
  if(v==null||isNaN(v)) return;
  hist[k].push(v);
  if(hist[k].length>MAXP) hist[k].shift();
}

function spark(id, vals, color){
  const c = $(id); if(!c) return;
  const ctx = c.getContext("2d");
  const dpr = window.devicePixelRatio||1;
  const w = c.clientWidth, h = c.clientHeight;
  if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)){c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);}
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  if(!vals.length) return;
  let max=-Infinity,min=Infinity;
  for(const v of vals){ if(v>max)max=v; if(v<min)min=v; }
  if(max-min<1e-6){max=min+1;}
  const step=w/(MAXP-1), x0=w-(vals.length-1)*step;
  const Y=v=>h-3-((v-min)/(max-min))*(h-8);
  ctx.beginPath();
  vals.forEach((v,i)=>{const x=x0+i*step,y=Y(v); i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
  ctx.strokeStyle=color; ctx.lineWidth=1.6; ctx.lineJoin="round"; ctx.lineCap="round"; ctx.stroke();
  ctx.lineTo(w,h); ctx.lineTo(x0,h); ctx.closePath();
  const g=ctx.createLinearGradient(0,0,0,h);
  g.addColorStop(0,color+"44"); g.addColorStop(1,color+"00");
  ctx.fillStyle=g; ctx.fill();
}

function render(m){
  const st = m.state || "idle";
  document.querySelectorAll(".pill").forEach(p=>p.classList.toggle("active", p.dataset.state===st));
  $("stateLabel").textContent = m.state_label || st;
  const bar = $("bar");
  bar.style.width = (st==="error"?0:(m.pct||0)) + "%";
  bar.style.background = BARCOLOR[st]||"#3a3f47";
  $("progressText").textContent = (st==="error" && m.error)
    ? m.error
    : (m.tokens_max>0 ? fnum(m.tokens_used)+" / "+fnum(m.tokens_max)+" tokens · " : "")+fnum(m.pct)+"%";

  $("v-dec").textContent  = m.decode_tps ? fnum(m.decode_tps,1) : "—";
  $("v-pre").textContent  = m.prefill_tps ? fnum(m.prefill_tps,1) : "—";

  const g = m.gpu||{};
  $("v-gpu").textContent  = g.util==null?"—":fnum(Math.round(g.util));
  $("c-gpu").textContent  = g.name||"—";
  if(g.mem_used!=null){
    $("v-vram").textContent  = fnum(g.mem_used/1024,1);
    $("v-vramtot").textContent = g.mem_total? fnum(Math.round(g.mem_total/1024)) : "—";
  } else { $("v-vram").textContent="—"; $("v-vramtot").textContent="—"; }
  const vbits=[];
  if(m.weights_gb!=null) vbits.push("weights "+fnum(m.weights_gb,1)+" GB");
  if(m.kv_gb!=null) vbits.push("KV "+fnum(m.kv_gb,1)+" GB");
  $("c-vram").textContent = vbits.join(" · ")||"—";

  $("v-temp").textContent  = g.temp==null?"—":fnum(Math.round(g.temp));
  $("v-power").textContent = g.power==null?"—":fnum(Math.round(g.power));
  $("c-power").textContent = g.power_limit? "of "+fnum(Math.round(g.power_limit))+" W limit" : "—";

  $("v-pcie").textContent  = (g.pcie_gen&&g.pcie_width)? ("Gen"+g.pcie_gen+" x"+g.pcie_width) : "—";
  $("c-pcie").textContent  = (m.pcie&&m.pcie.tx!=null)? ("to GPU "+fnum(m.pcie.tx)+" MB/s") : "—";

  const c = m.cpu||{};
  $("v-cpu").textContent = c.pct==null?"—":fnum(Math.round(c.pct));
  $("c-cpu").textContent = c.threads? (c.cores? (c.cores+" cores · "+c.threads+" threads") : (c.threads+" threads")) : "—";

  const dk = m.disk||{};
  $("v-disk").textContent = dk.read==null?"—":fnum(dk.read,1);
  $("c-disk").textContent = dk.write!=null? ("write "+fnum(dk.write,1)+" MB/s") : "—";

  push("speed", m.state==="error"?null:Math.max(m.decode_tps||0, m.prefill_tps||0));
  push("gpu", g.util);
  push("vram", g.mem_used!=null? g.mem_used/1024 : null);
  push("temp", g.temp);
  push("power", g.power);
  push("pcie", m.pcie? m.pcie.tx : null);
  push("cpu", c.pct);
  push("disk", dk.read);
  for(const k in COLORS) spark("sp-"+k, hist[k], COLORS[k]);
}

async function tick(){
  let m;
  try{ m = await (await fetch("/api/metrics",{cache:"no-store"})).json(); }
  catch(e){ m = {state:"error", state_label:"Error", error:"dashboard backend unreachable"}; }
  render(m);
}

/* ---- modals ---- */
document.querySelectorAll(".x").forEach(b=>b.onclick=()=>$ (b.dataset.close).hidden=true);
document.querySelectorAll(".overlay").forEach(o=>o.addEventListener("click",e=>{if(e.target===o)o.hidden=true;}));
$("fabChat").onclick=()=>$("chatModal").hidden=false;
$("fabCfg").onclick=()=>$("cfgModal").hidden=false;

$("chatSend").onclick = async ()=>{
  const out=$("chatOut"), btn=$("chatSend");
  out.hidden=false; out.textContent=""; btn.disabled=true; $("chatMeta").textContent="running…";
  const t0=performance.now(); let first=null, usage=null;
  try{
    const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({prompt:$("chatPrompt").value,max_tokens:512,temperature:0.7,stream:true})});
    if(!r.ok){ const j=await r.json().catch(()=>({})); throw new Error(j.error||("HTTP "+r.status)); }
    const rd=r.body.getReader(), dec=new TextDecoder(); let buf="";
    while(true){
      const {done,value}=await rd.read(); if(done)break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split("\n"); buf=lines.pop();
      for(const l of lines){
        const s=l.trim(); if(!s.startsWith("data:"))continue;
        const p=s.slice(5).trim(); if(p==="[DONE]")continue;
        try{
          const j=JSON.parse(p);
          const d=j.choices&&j.choices[0]&&j.choices[0].delta?j.choices[0].delta:{};
          const t=(d.content||"")+(d.reasoning_content||"");
          if(t){ if(first==null)first=performance.now(); out.textContent+=t; out.scrollTop=out.scrollHeight; }
          if(j.usage)usage=j.usage;
        }catch(e){}
      }
    }
    const t1=performance.now();
    const tok=usage&&usage.completion_tokens?usage.completion_tokens:0;
    const s=(t1-t0)/1000;
    $("chatMeta").textContent = first? (tok+" tokens · "+(tok/((t1-first)/1000)).toFixed(1)+" t/s · "+s.toFixed(1)+" s total")
                                      : (s.toFixed(1)+" s total");
  }catch(e){ out.textContent+="\n⚠ "+e.message; }
  btn.disabled=false;
};

$("cfgApply").onclick = async ()=>{
  const base=$("cfgBase").value.trim();
  try{
    const r=await fetch("/api/config",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({sglang_base:base})});
    const j=await r.json();
    $("cfgStatus").textContent = j.ok? ("endpoint → "+j.sglang_base) : ("⚠ "+(j.error||"failed"));
  }catch(e){ $("cfgStatus").textContent="⚠ "+e.message; }
  const p=parseFloat($("cfgPoll").value);
  if(p>=0.5&&p<=30){ pollMs=p*1000; armFallback(); }
};

$("benchBtn").onclick = async ()=>{
  const btn=$("benchBtn"); btn.disabled=true; $("benchOut").textContent="running…";
  const t0=performance.now();
  try{
    const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({prompt:"请写一篇不少于300字的短文，主题是：人工智能的发展与未来。请尽量多写。",
                           max_tokens:300,temperature:0.7,stream:false})});
    const j=await r.json(); const t1=performance.now();
    if(!r.ok){ throw new Error(j.error||("HTTP "+r.status)); }
    const tok=j.usage&&j.usage.completion_tokens?j.usage.completion_tokens:0;
    const s=(t1-t0)/1000;
    $("benchOut").textContent = s.toFixed(1)+" s · "+tok+" tokens · "+(tok/s).toFixed(1)+" t/s";
  }catch(e){ $("benchOut").textContent="⚠ "+e.message; }
  btn.disabled=false;
};

/* ---- SSE 实时推送为主(0.4s 一帧;浏览器不会像 setInterval 那样在后台节流 SSE)，轮询降级为兜底 ---- */
let es = null, lastSse = 0;
function startSse(){
  if(es){ try{es.close();}catch(e){} es=null; }
  try{ es = new EventSource("/api/stream"); }catch(e){ es=null; return; }
  es.onmessage = ev=>{ try{ lastSse = Date.now(); render(JSON.parse(ev.data)); }catch(e){} };
  es.onerror = ()=>{ /* EventSource 自动重连；断流>4s 由兜底轮询接管 */ };
}
function armFallback(){
  clearInterval(timer);
  timer = setInterval(()=>{ if(Date.now() - lastSse > 4000) tick(); }, Math.max(pollMs, 1500));
}
document.addEventListener("visibilitychange", ()=>{
  if(document.hidden){                 // 切到后台:关流,让服务端安心回心跳模式
    if(es){ try{es.close();}catch(e){} es=null; }
  }else{                               // 回到前台:立刻恢复,数值不留旧账
    startSse(); tick();
  }
});
startSse();
armFallback();
tick();
window.addEventListener("resize",()=>{ for(const k in COLORS) spark("sp-"+k,hist[k],COLORS[k]); });
</script>
</body>
</html>
"""


def main():
    threading.Thread(target=sampler_loop, daemon=True).start()
    try:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        if getattr(e, "errno", None) in (98, 48, 99) or "Address already in use" in str(e):
            print(f"[dashboard] ✗ 端口 {PORT} 已被占用。多半是已有一个 dashboard 在跑:")
            print(f"            查看/停止:  pgrep -af dashboard.py   →   pkill -f dashboard.py")
            print(f"            或换端口:   DASH_PORT={PORT + 1} python3 dashboard.py")
            raise SystemExit(f"[dashboard] {e}")
        raise
    print(f"[dashboard] Model state UI → http://localhost:{PORT}  (sglang: {SGLANG['base']})")
    print("[dashboard] Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
