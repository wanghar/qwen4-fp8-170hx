#!/usr/bin/env python3
# ===== i18n header (EN) =====
# Power/clock-aware performance profile: prints the power cap, the clocks actually reached
# under load, the throttle reason, then measures honest prefill (unique nonce per request, so
# prefix cache cannot cheat) plus a decode TPOT estimate.
# Numbers are only comparable when the power cap is recorded — CMP 170HX drops to ~1.0 GHz
# under a 200 W cap and boosts to ~1.3 GHz at 250 W, which moves prefill by ~25 %.
# Usage: .venv/bin/python scripts/11-power-profile.py [--quick]
# ----------------------------------------------------------------------
"""性能画像（含功耗墙/时钟）：prefill 真吞吐 + 解码 TPOT + 降频原因

用法：
    .venv/bin/python scripts/11-power-profile.py            # 8k / 32k / 136k + 解码
    .venv/bin/python scripts/11-power-profile.py --quick    # 只跑 32k + 解码

为什么需要它：
    CMP 170HX 是 300 W 封装的被动散热卡，默认功耗上限 250 W，可以用
    `sudo nvidia-smi -pl 200` 压到 200 W。功耗墙一变，SM 时钟从 ~1.3 GHz 掉到 ~1.0 GHz，
    prefill（算力型）跟着掉 ~25%，decode（带宽型）几乎不动。**不记录 cap 的 tok/s 没有可比性。**

注意：
    每次请求都带随机 nonce，`cached` 必须为 0，否则说明命中了前缀缓存，那个数就是假的。
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:18000/v1/chat/completions")
MODEL = os.environ.get("NAME", "qwen4-35b-fp8")


def nvsmi(fields):
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        return out[0] if out else ""
    except Exception:
        return ""


def power_cap():
    """返回 (current, default, min) 三档功耗上限，单位 W。"""
    vals = {}
    try:
        out = subprocess.run(["nvidia-smi", "-q", "-d", "POWER"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            line = line.strip()
            for key, tag in (("Current Power Limit", "cur"),
                             ("Default Power Limit", "def"),
                             ("Min Power Limit", "min")):
                if line.startswith(key) and ":" in line:
                    raw = line.split(":", 1)[1].strip().split()[0]
                    try:
                        vals.setdefault(tag, float(raw))
                    except ValueError:
                        pass
    except Exception:
        pass
    return vals.get("cur"), vals.get("def"), vals.get("min")


def throttle_name(hexmask):
    """把 clocks_throttle_reasons.active 的位掩码翻成人话。"""
    names = []
    try:
        mask = int(hexmask, 16)
    except Exception:
        return hexmask
    table = [(0x1, "GPU Idle"), (0x2, "App Clocks"), (0x4, "SW Power Cap"),
             (0x8, "HW Slowdown"), (0x10, "Sync Boost"), (0x20, "SW Thermal"),
             (0x40, "HW Thermal"), (0x80, "HW Power Brake")]
    for bit, name in table:
        if mask & bit:
            names.append(name)
    return "0x%x(%s)" % (mask, "/".join(names) if names else "none")


def make_prompt(ntok):
    """数字串提示词：每个三位数约 1 token；前缀带随机 nonce，杜绝前缀缓存命中。"""
    nonce = os.urandom(8).hex()
    head = "Numbers follow (%s). Reply OK only.\n" % nonce
    rnd = int(nonce[:8], 16)
    parts = []
    for _ in range(ntok):
        rnd = (rnd * 1103515245 + 12345) & 0x7FFFFFFF
        parts.append("%03d" % (rnd % 1000))
    return head + " ".join(parts)


class LoadSampler(threading.Thread):
    """请求执行期间每 100 ms 采一次时钟/功耗/温度/降频原因。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self._ev = threading.Event()

    def run(self):
        while not self._ev.is_set():
            row = nvsmi("clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active")
            if row:
                self.samples.append(row)
            time.sleep(0.1)

    def stop(self):
        self._ev.set()
        self.join(timeout=3)

    def during(self):
        """挑"降频生效"的样本；没有就用中位数那条。"""
        flagged = [s for s in self.samples if "0x0000000000000004" in s or "0x0000000000000006" in s]
        row = (flagged or self.samples or ["-"])[len(flagged or self.samples or ["-"]) // 2]
        return row


def post(payload, timeout=900):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(BASE, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def measure_prefill(ntok):
    prompt = make_prompt(ntok)
    sampler = LoadSampler()
    sampler.start()
    t0 = time.time()
    try:
        out = post({"model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1, "temperature": 0})
    finally:
        elapsed = time.time() - t0
        sampler.stop()
    usage = out["usage"]
    npt = usage["prompt_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return npt, elapsed, cached, sampler.during()


def measure_decode(nout=200):
    """两点法：max_tokens=1 近似 TTFT，再用 200 token 的总耗时反推 TPOT。"""
    msgs = [{"role": "user", "content": "Write one plain paragraph about the number 7."}]
    t1 = time.time()
    post({"model": MODEL, "messages": msgs, "max_tokens": 1, "temperature": 0})
    t1 = time.time() - t1
    sampler = LoadSampler()
    sampler.start()
    t0 = time.time()
    try:
        out = post({"model": MODEL, "messages": msgs, "max_tokens": nout, "temperature": 0})
    finally:
        t2 = time.time() - t0
        sampler.stop()
    n = out["usage"]["completion_tokens"]
    if n < 10:
        return None, n, sampler.during()
    return (t2 - t1) / max(1, n - 1) * 1000.0, n, sampler.during()


def main():
    quick = "--quick" in sys.argv
    cur, dflt, mn = power_cap()
    print("=" * 78)
    print("性能画像 / performance profile   %s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 78)
    print("[power] cap=%s W  default=%s W  min=%s W" % (cur, dflt, mn))
    print("[power] 注意：cap 必须一起记录，否则 tok/s 不可比 / cap must be recorded too")
    print("[idle ] %s" % nvsmi("clocks.sm,power.draw,temperature.gpu"))
    print("-" * 78)
    print("%-10s %-9s %-9s %-8s %-10s %s" %
          ("prompt_tok", "wall(s)", "prefill", "cached", "clock/power", "throttle"))
    sizes = [32000] if quick else [8000, 32000, 136000]
    worst = 0.0
    for want in sizes:
        try:
            npt, elapsed, cached, snap = measure_prefill(max(500, want // 4) + 20)  # 每个三位数≈4 token
        except urllib.error.HTTPError as e:
            print("%-10s HTTP %s %s" % (want, e.code, e.read()[:80].decode("utf-8", "replace")))
            continue
        tps = npt / elapsed
        worst = max(worst, tps)
        parts = [p.strip() for p in snap.split(",")] if snap != "-" else []
        clock = parts[0] if parts else "-"
        watt = parts[1] if len(parts) > 1 else "-"
        thr = throttle_name(parts[3]) if len(parts) > 3 else "-"
        flag = "" if cached == 0 else "  ← 命中前缀缓存，此数无效！"
        print("%-10d %-9.2f %-9.0f %-8d %-10s %s%s" %
              (npt, elapsed, tps, cached, "%s %s" % (clock, watt), thr, flag))
    tp, n, snap = measure_decode()
    if tp:
        parts = [p.strip() for p in snap.split(",")] if snap else []
        print("-" * 78)
        print("[decode] TPOT=%.2f ms → %.0f tok/s（%d token；clock=%s power=%s throttle=%s）" %
              (tp, 1000.0 / tp, n,
               parts[0] if parts else "-", parts[1] if len(parts) > 1 else "-",
               throttle_name(parts[3]) if len(parts) > 3 else "-"))
    print("-" * 78)
    print("[结论] cap=%s W 下 prefill 峰值 ≈ %.0f tok/s" % (cur, worst))
    print("[提示] 换 cap 后重跑本脚本对比：sudo nvidia-smi -pl 200 / -pl 250")


if __name__ == "__main__":
    main()
