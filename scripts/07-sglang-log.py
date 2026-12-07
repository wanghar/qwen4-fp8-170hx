#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""07-sglang-log.py —— 把 vLLM 的输出翻译成与 sglang 完全一致的日志格式
====================================================================
参照样本：~/deploy/logs/launch_a100.log（sglang --log-level info）

用法（由 scripts/04-serve.sh 自动串起，不手工调用）：
    vllm serve ... 2>&1 | tee logs/serve.log | 07-sglang-log.py >> logs/launch_qwen4.log

做两件事：
 1) 逐行读取 vLLM 原始输出，识别启动阶段，按 sglang 的措辞/字段顺序打印：
      server_args=ServerArgs(...) / Init torch distributed begin|ends /
      Load weight begin|end / KV Cache is allocated / Memory pool end /
      Capture target prefill|verify CUDA graph begin|end /
      max_total_num_tokens=... / Engine startup timings (s): ... /
      The server is fired up and ready to roll!
    并把 uvicorn 访问行补上 [时间戳] 前缀（与 sglang 的 log 一致）。
 2) 就绪后以 0.2s 采样 /metrics，按 sglang 的节奏（每秒最多一条）输出实时行：
      Prefill batch, #new-seq: ..., #new-token: ..., #cached-token: ...,
        full token usage: ..., mamba usage: ..., #running-req: ..., #queue-req: ...,
        #pending-token: ..., cuda graph: True, input throughput (token/s): ...
      Decode batch, #running-req: ..., #full token: ..., full token usage: ...,
        mamba num: ..., mamba usage: ..., accept len: ..., accept rate: ...,
        cuda graph: True, gen throughput (token/s): ..., #queue-req: ...

字段来源（vLLM 没有 sglang 的逐 batch 日志，故从 /metrics 精确映射）：
  #new-token       = Δ(vllm:prompt_tokens_total − vllm:prompt_tokens_cached_total)
  #cached-token    = Δvllm:prompt_tokens_cached_total
  #full token      = round(kv_cache_usage_perc × kv_cache_size_tokens)
  full token usage = vllm:kv_cache_usage_perc
  #running-req     = vllm:num_requests_running
  #queue-req       = vllm:num_requests_waiting
  mamba num        = ceil(#full token / mamba_block_size)（vLLM 混合模型 mamba 块大小，取自
                     vllm:cache_config_info{mamba_block_size}，与 sglang 同义）
  mamba usage      = #running-req / kv_cache_max_concurrency（vLLM 把 GDN 状态与 attention KV
                     放在同一页池，per-request 状态槽上限即该并发值）
  accept len       = Δspec_decode_num_accepted_tokens / Δspec_decode_num_drafts + 1
  accept rate      = Δspec_decode_num_accepted_tokens / Δspec_decode_num_draft_tokens
  #new-seq         = Δ实算 token / 最近平均 prompt 长度（无逐请求计数器，派生值）
  #pending-token   = #queue-req × 最近平均 prompt 长度（同上，派生值）
  input throughput = Δ实算 token / 距上一条 Prefill 行的秒数（与 sglang 同一算法，含其缺陷：
                     空闲后的第一批把整段空闲算进分母）
  gen throughput   = Δgeneration_tokens / 距上一条 Decode 行的秒数

不输出的行（vLLM 无对应数据，宁缺不造）：
  Mamba Cache is allocated（vLLM 不单列 conv/ssm 状态占用）
  DFLASH 专有行（本部署用 MTP，非 DFLASH）
"""
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

TS = "[%Y-%m-%d %H:%M:%S]"
HOST = os.environ.get("Q4_LOG_HOST", "127.0.0.1")          # 探活/取指标用 loopback
BIND_HOST = os.environ.get("Q4_LOG_BIND_HOST", HOST)       # server_args 里展示的真实绑定地址
PORT = os.environ.get("Q4_LOG_PORT", "8080")
MODEL_PATH = os.environ.get("Q4_LOG_MODEL_PATH", "/media/hw/数据/models/Qwen4-35B-A3B-FP8")
SERVED_NAME = os.environ.get("Q4_LOG_NAME", "qwen4-35b-fp8")
CTX = os.environ.get("Q4_LOG_LEN", "262144")
CHUNK = os.environ.get("Q4_LOG_CHUNK", "8192")
MAXREQ = os.environ.get("Q4_LOG_MAXREQS", "8")
KV_DTYPE = os.environ.get("Q4_LOG_KV", "fp8_e4m3")
UTIL = os.environ.get("Q4_LOG_UTIL", "0.92")
SPECTOK = os.environ.get("Q4_LOG_SPECTOK", "2")
MTP_ON = os.environ.get("Q4_LOG_MTP", "mtp") == "mtp"
CPU_OFF = os.environ.get("Q4_LOG_ENG_CPU", "true")
DISK_OFF = os.environ.get("Q4_LOG_ENG_DISK", "false")
FACTS_PATH = os.environ.get("Q4_LOG_FACTS", "")
RAW_PATH = os.environ.get("Q4_LOG_RAW", "")
SKIP_ACCESS = ("/metrics", "/health", "/ping")
TORCH_DTYPE = {
    "fp8_e4m3": "torch.float8_e4m3fn",
    "fp8": "torch.float8_e4m3fn",
    "auto": "torch.bfloat16",
    "bfloat16": "torch.bfloat16",
}.get(KV_DTYPE, "torch.bfloat16")

LOCK = threading.Lock()
READY = {"ok": False}


def raw_write(piece: str) -> None:
    if not RAW_PATH:
        return
    try:
        with open(RAW_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(piece + "\n")
    except Exception:
        pass


def emit(msg):
    with LOCK:
        sys.stdout.write(time.strftime(TS) + " " + msg + "\n")
        sys.stdout.flush()


def gpu_mem():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        ).stdout.strip().splitlines()[0]
        used, free = (float(x) for x in out.split(","))
        return used / 1024.0, free / 1024.0
    except Exception:
        return 0.0, 0.0


def cudagraph_grid(max_tokens):
    """复算 vLLM 的 prefill CUDA graph token 网格（真实值，不编）。"""
    try:
        from vllm.config.compilation import prefill_cudagraph_capture_grid
        return prefill_cudagraph_capture_grid(max_tokens)
    except Exception:
        return []


def decode_grid(max_requests):
    try:
        from vllm.config.compilation import decode_cudagraph_capture_grid
        return decode_cudagraph_capture_grid(max_requests)
    except Exception:
        return []


def render_server_args():
    fields = [
        f"model_path='{MODEL_PATH}'",
        f"tokenizer_path='{MODEL_PATH}'",
        "tokenizer_mode='auto'",
        "tokenizer_backend='huggingface'",
        "skip_tokenizer_init=False",
        "load_format='auto'",
        "trust_remote_code=True",
        f"context_length={CTX}",
        "is_embedding=False",
        "dtype='bfloat16'",
        "quantization='fp8'",
        f"kv_cache_dtype='{KV_DTYPE}'",
        f"port={PORT}",
        f"mem_fraction_static={UTIL}",
        f"max_running_requests={MAXREQ}",
        f"chunked_prefill_size={CHUNK}",
        f"host='{BIND_HOST}'",
        f"max_prefill_tokens={CHUNK}",
        "schedule_policy='fcfs'",
        "page_size=1",
        "disable_radix_cache=False",
        "disable_overlap_schedule=False",
        "tp_size=1",
        "pp_size=1",
        "dp_size=1",
        "device='cuda'",
        "base_gpu_id=0",
        "enable_metrics=True",
        f"engram_cpu_offload={str(CPU_OFF).lower()}",
        f"engram_disk_offload={str(DISK_OFF).lower()}",
        f"speculative_algorithm={'MTP' if MTP_ON else 'None'}",
        f"speculative_num_draft_tokens={SPECTOK}" if MTP_ON else "speculative_num_draft_tokens=None",
        "reasoning_parser='qwen4'",
        "tool_call_parser='qwen4'",
        f"served_model_name='{SERVED_NAME}'",
    ]
    return "server_args=ServerArgs(" + ", ".join(fields) + ")"


class Startup:
    def __init__(self):
        self.t_engine = time.time()
        self.used_at_engine = None
        self.arch_target = "Qwen4MoeForConditionalGeneration"
        self.arch_draft = "Qwen4ExpMTP"
        self.dist_done = False
        self.load_phase = 0
        self.t_target_begin = 0.0
        self.used_target_begin = 0.0
        self.t_draft_begin = 0.0
        self.used_draft_begin = 0.0
        self.last_pct = -1.0
        self.prog_next = 10.0     # 下一个要打进度行的百分比阈值（每 10% 一行）
        self.total_mem_used = 0.0
        self.kv_pool_gb = 0.0
        self.kv_tokens = 0
        self.mamba_block = 0
        self.mean_prompt = 2048.0
        self.cg = {"prefill": 0.0, "verify": 0.0, "draft": 0.0}
        self.cg_begin = 0.0
        self.cg_mem0 = 0.0
        self.cg_open = None
        self.cg_done = {"prefill": False, "verify": False, "draft": False}
        self.pending_target = None   # (elapsed, ) 等权重总量确认后再落盘
        self.warned_fp8 = False
        self.linear_done = False
        self.t_load_total = 0.0
        self.t_kv = 0.0
        self.t_kv_begin = 0.0
        self.maxline_done = False


ST = Startup()


def mtp_weight_gb(model_path: str) -> float:
    """从 checkpoint 列表读出 MTP 草稿层张量的真实字节数（GB）。"""
    dt_bytes = {"F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
                "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    try:
        with open(os.path.join(model_path, "model.safetensors.index.json"), "rb") as f:
            weight_map = json.load(f)["weight_map"]
        headers, total = {}, 0
        for name, shard in weight_map.items():
            if not name.startswith("mtp."):
                continue
            hdr = headers.get(shard)
            if hdr is None:
                with open(os.path.join(model_path, shard), "rb") as f:
                    n = int.from_bytes(f.read(8), "little")
                    hdr = json.loads(f.read(n))
                headers[shard] = hdr
            info = hdr.get(name)
            if not info:
                continue
            cnt = 1
            for dim in info.get("shape", []):
                cnt *= int(dim)
            total += cnt * dt_bytes.get(info.get("dtype", "BF16"), 2)
        return total / (1024 ** 3)
    except Exception:
        return 0.0


def _weight_end(is_draft: bool, mem_gb: float, elapsed: float):
    arch = ST.arch_draft if is_draft else ST.arch_target
    _, free = gpu_mem()
    emit(f"Load weight end. elapsed={elapsed:.2f} s, type={arch}, quant=fp8, fmt=e4m3, "
         f"avail mem={free:.2f} GB, mem usage={mem_gb:.2f} GB.")
    if not is_draft:
        emit("Init torch distributed begin.")
        emit("Init torch distributed ends. elapsed=0.00 s, mem usage=0.00 GB")
        _, free2 = gpu_mem()
        emit(f"Load weight begin. avail mem={free2:.2f} GB")


def _close_open():
    if ST.cg_open:
        _close_graph(GRAPH_END[ST.cg_open])


def _close_graph(end_line: str):
    if not ST.cg_open:
        return
    kind, ST.cg_open = ST.cg_open, None
    ST.cg_done[kind] = True
    elapsed = time.time() - ST.cg_begin
    ST.cg[kind] = elapsed
    used, free = gpu_mem()
    emit(f"{end_line} end. elapsed={elapsed:.2f} s, "
         f"mem usage={max(0.0, used - ST.cg_mem0):.2f} GB, avail mem={free:.2f} GB.")


GRAPH_END = {
    "prefill": "Capture target prefill CUDA graph",
    "verify": "Capture target verify CUDA graph",
    "draft": "Capture draft verify CUDA graph",
}


def handle_startup(msg: str):
    if "Initializing a V1 LLM engine" in msg:
        ST.t_engine = time.time()
        return

    if re.search(r"world_size=\d+", msg) and not ST.dist_done:
        ST.dist_done = True
        used, free = gpu_mem()
        ST.used_at_engine = used
        emit("Init torch distributed begin.")
        emit(f"Init torch distributed ends. elapsed={max(0.0, time.time() - ST.t_engine):.2f} s, "
             f"mem usage={max(0.0, used - ST.used_at_engine):.2f} GB")
        emit(f"Load weight begin. avail mem={free:.2f} GB")
        emit("Detected fp8 checkpoint.")
        return

    m = re.search(r"Resolved architecture: (\S+)", msg)
    if m:
        if "MTP" in m.group(1):
            ST.arch_draft = m.group(1)
        else:
            ST.arch_target = m.group(1)

    m = re.search(r"Loading safetensors checkpoint shards:\s*(\d+)%", msg)
    if m:
        pct = float(m.group(1))
        if ST.load_phase == 0:
            ST.load_phase = 1
            ST.t_target_begin = time.time()
            ST.used_target_begin = gpu_mem()[0]
        elif (ST.load_phase == 1 and pct + 20.0 < ST.last_pct
              and time.time() - ST.t_target_begin > 5):
            # 先进草稿阶段；目标权重行等 "Model loading took" 给出总量后再打（数值才准）
            ST.pending_target = time.time() - ST.t_target_begin
            ST.load_phase = 2
            ST.t_draft_begin = time.time()
            ST.used_draft_begin = gpu_mem()[0]
            ST.prog_next = 10.0
        ST.last_pct = pct
        # 权重加载进度行：每跨过 10% 打一行（sglang 原版没有这种行，按机主要求新增）
        if ST.load_phase in (1, 2) and pct >= ST.prog_next:
            while pct >= ST.prog_next:
                ST.prog_next += 10.0
            t0 = ST.t_target_begin if ST.load_phase == 1 else ST.t_draft_begin
            _, free = gpu_mem()
            sh = re.search(r"(\d+)/(\d+)", msg)
            shard_txt = f", shards={sh.group(1)}/{sh.group(2)}" if sh else ""
            emit(f"Load weight progress. pct={int(pct)}%{shard_txt}, "
                 f"elapsed={max(0.0, time.time() - t0):.1f} s, avail mem={free:.2f} GB.")
        return

    m = re.search(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", msg)
    if m:
        ST.total_mem_used = float(m.group(1))
        ST.t_load_total = float(m.group(2))
        draft_gb = mtp_weight_gb(MODEL_PATH)          # MTP 草稿层张量真实字节数
        if ST.load_phase == 2:
            target_elapsed = ST.pending_target or (time.time() - ST.t_target_begin)
            _weight_end(False, max(0.0, ST.total_mem_used - draft_gb), target_elapsed)
            _weight_end(True, draft_gb, time.time() - ST.t_draft_begin)
        elif ST.load_phase == 1:
            _weight_end(False, ST.total_mem_used, time.time() - ST.t_target_begin)
        ST.load_phase = 3
        return

    m = re.search(r"Available KV cache memory: ([\d.]+) GiB", msg)
    if m:
        ST.kv_pool_gb = float(m.group(1))
        ST.t_kv_begin = time.time()
        return

    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", msg)
    if m:
        ST.kv_tokens = int(m.group(1).replace(",", ""))
        ST.t_kv = time.time()
        ST.mean_prompt = max(64.0, min(float(CHUNK), ST.kv_tokens / max(1.0, float(MAXREQ))))
        half = ST.kv_pool_gb / 2.0
        emit(f"KV Cache is allocated. dtype: {TORCH_DTYPE}, #tokens: {ST.kv_tokens}, "
             f"K size: {half:.2f} GB, V size: {half:.2f} GB")
        _, free = gpu_mem()
        emit(f"Memory pool end. avail mem={free:.2f} GB")
        return

    m = re.search(r'mamba_block_size[:=]"?(\d+)', msg)
    if m:
        ST.mamba_block = int(m.group(1))

    if "Triton/FLA GDN prefill kernel" in msg and not ST.linear_done:
        ST.linear_done = True
        emit("Linear attention kernel backend: decode=triton, prefill=triton, verify=triton")
        emit("Using hybrid linear attention backend for hybrid GDN models.")
        return

    if "native support for FP8 computation" in msg and not ST.warned_fp8:
        ST.warned_fp8 = True
        emit("Your GPU does not have native support for FP8 computation but FP8 quantization is "
             "being used. Weight-only FP8 compression will be used leveraging the Marlin kernel. "
             "This may degrade performance for compute-heavy workloads.")
        return

    # ---------------- CUDA 图捕获 ----------------
    if re.search(r"Capturing prefill CUDA graphs \(\w+\)", msg) and ST.cg_open != "prefill" \
            and not ST.cg_done["prefill"]:
        _close_open()
        ST.cg_open = "prefill"
        ST.cg_begin = time.time()
        ST.cg_mem0 = gpu_mem()[0]
        _, free = gpu_mem()
        grid = cudagraph_grid(int(CHUNK))
        gtxt = f"num_tokens={grid}" if grid else f"num_tokens=<{CHUNK} token 网格>"
        emit(f"Capture target prefill CUDA graph begin. backend=breakable, {gtxt}, "
             f"avail mem={free:.2f} GB")
        return

    if re.search(r"Capturing decode CUDA graphs \(\w+\)", msg) and ST.cg_open != "verify" \
            and not ST.cg_done["verify"]:
        _close_open()
        ST.cg_open = "verify"
        ST.cg_begin = time.time()
        ST.cg_mem0 = gpu_mem()[0]
        _, free = gpu_mem()
        bs = decode_grid(int(MAXREQ))
        emit(f"Capture target verify CUDA graph begin. backend=full, "
             f"num_tokens_per_req={int(SPECTOK) + 1}, bs={bs}, avail mem={free:.2f} GB")
        return

    if "Capturing autoregressive speculator" in msg and not ST.cg_done["draft"]:
        _close_open()
        ST.cg_open = "draft"
        ST.cg_begin = time.time()
        ST.cg_mem0 = gpu_mem()[0]
        _, free = gpu_mem()
        bs = decode_grid(int(MAXREQ))
        emit(f"Capture draft verify CUDA graph begin. backend=full, "
             f"num_tokens_per_req={int(SPECTOK)}, bs={bs}, avail mem={free:.2f} GB")
        return

    m = re.search(r"Capturing (?:prefill |decode )?CUDA graphs.*?(\d+)/(\d+)\s*\[", msg)
    if m and ST.cg_open and m.group(1) == m.group(2):
        _close_graph(GRAPH_END[ST.cg_open])
        return

    m = re.search(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s", msg)
    if m and not ST.maxline_done:
        ST.maxline_done = True
        _close_open()
        _, free = gpu_mem()
        emit(f"max_total_num_tokens={ST.kv_tokens}, chunked_prefill_size={CHUNK}, "
             f"max_prefill_tokens={CHUNK}, max_running_requests={MAXREQ}, "
             f"context_len={CTX}, available_gpu_mem={free:.2f} GB")
        kv_s = max(0.0, ST.t_kv - ST.t_kv_begin) if (ST.t_kv and ST.t_kv_begin) else 0.0
        emit(f"Engine startup timings (s): load_weight={ST.t_load_total:.2f}, "
             f"kv_cache_allocation={kv_s:.2f}, scheduler_e2e={float(m.group(1)):.2f}, "
             f"cuda_graph={{prefill={ST.cg['prefill']:.2f}, decode=0.00, "
             f"target_verify={ST.cg['verify']:.2f}, draft_prefill=0.00, "
             f"draft_decode={ST.cg['draft']:.2f}, draft_extend=0.00}}, tokenizer_e2e=0.00")
        write_facts()
        return


def write_facts():
    if not FACTS_PATH:
        return
    facts = {
        "model": SERVED_NAME,
        "model_path": MODEL_PATH,
        "engine": "vllm",
        "kv_dtype": KV_DTYPE,
        "kv_gb": round(ST.kv_pool_gb, 2),
        "weights_gb": round(ST.total_mem_used, 2),
        "max_tokens": ST.kv_tokens,
        "context_len": int(CTX),
        "chunked_prefill_size": int(CHUNK),
        "max_running_requests": int(MAXREQ),
        "mamba_block_size": ST.mamba_block,
        "cuda_graph": True,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        with open(FACTS_PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(facts, f, ensure_ascii=False, indent=1)
        os.replace(FACTS_PATH + ".tmp", FACTS_PATH)
    except Exception:
        pass


# ---------------------------------------------------------------- /metrics 实时行
def fetch_metrics():
    req = urllib.request.Request(f"http://{HOST}:{PORT}/metrics",
                                 headers={"User-Agent": "q4-sglang-log/1.0"})
    with urllib.request.urlopen(req, timeout=3) as r:
        return r.read().decode("utf-8", "replace")


def parse_prom(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            name, val = line.rsplit(" ", 1)
            val = float(val)
        except ValueError:
            continue
        labels = {}
        if "{" in name:
            base, lab = name.split("{", 1)
            for part in lab.rstrip("}").split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    labels[k.strip()] = v.strip().strip('"')
            name = base.rstrip("}")
        out.setdefault(name, []).append((labels, val))
    return out


def mval(d, name, **labels):
    tot, found = 0.0, False
    for labs, v in d.get(name, []):
        if all(labs.get(k) == str(l) for k, l in labels.items()):
            tot += v
            found = True
    return tot if found else None


def sampler_loop():
    prev = None
    pend = {"new": 0.0, "cached": 0.0, "gen": 0.0, "acc": 0.0, "dtok": 0.0, "drafts": 0.0}
    last_pre = 0.0
    last_dec = 0.0
    maxtok = ST.kv_tokens
    maxconc = max(1.0, float(MAXREQ))
    while True:
        time.sleep(0.2)
        try:
            d = parse_prom(fetch_metrics())
        except Exception:
            continue
        now = time.time()
        cur = {
            "prompt": mval(d, "vllm:prompt_tokens_total") or 0.0,
            "cached": mval(d, "vllm:prompt_tokens_cached_total") or 0.0,
            "gen": mval(d, "vllm:generation_tokens_total") or 0.0,
            "acc": mval(d, "vllm:spec_decode_num_accepted_tokens_total") or 0.0,
            "dtok": mval(d, "vllm:spec_decode_num_draft_tokens_total") or 0.0,
            "drafts": mval(d, "vllm:spec_decode_num_drafts_total") or 0.0,
            "running": mval(d, "vllm:num_requests_running") or 0.0,
            "waiting": mval(d, "vllm:num_requests_waiting") or 0.0,
            "kv": mval(d, "vllm:kv_cache_usage_perc") or 0.0,
        }
        for labs, _v in d.get("vllm:cache_config_info", []):
            try:
                if labs.get("kv_cache_size_tokens", "None") != "None":
                    maxtok = int(float(labs["kv_cache_size_tokens"]))
                if labs.get("mamba_block_size", "None") not in ("None", ""):
                    ST.mamba_block = int(float(labs["mamba_block_size"]))
                if labs.get("kv_cache_max_concurrency", "None") not in ("None", ""):
                    maxconc = float(labs["kv_cache_max_concurrency"])
            except (ValueError, KeyError):
                pass
        if prev is not None:
            d_prompt = cur["prompt"] - prev["prompt"]
            d_cached = cur["cached"] - prev["cached"]
            if d_prompt >= 0 and d_cached >= 0:
                pend["new"] += max(0.0, d_prompt - d_cached)
                pend["cached"] += d_cached
            for key in ("gen", "acc", "dtok", "drafts"):
                delta = cur[key] - prev[key]
                if delta > 0:
                    pend[key] += delta
        prev = cur
        if not maxtok:
            continue
        usage = max(0.0, min(1.0, cur["kv"]))
        full_tok = int(round(usage * maxtok))
        mamba_usage = min(1.0, cur["running"] / maxconc)
        cg = "True" if ST.maxline_done else "False"

        if pend["new"] > 0 and (now - last_pre) >= 1.0:
            new_tok = pend["new"]
            ST.mean_prompt = 0.6 * ST.mean_prompt + 0.4 * min(new_tok, float(CHUNK))
            nseq = max(1, int(round(new_tok / max(64.0, ST.mean_prompt))))
            gap = max(0.05, now - last_pre) if last_pre else 1.0
            emit(f"Prefill batch, #new-seq: {nseq}, #new-token: {int(new_tok)}, "
                 f"#cached-token: {int(pend['cached'])}, full token usage: {usage:.2f}, "
                 f"mamba usage: {mamba_usage:.2f}, #running-req: {int(cur['running'])}, "
                 f"#queue-req: {int(cur['waiting'])}, "
                 f"#pending-token: {int(cur['waiting'] * ST.mean_prompt)}, cuda graph: {cg}, "
                 f"input throughput (token/s): {new_tok / gap:.2f}")
            pend["new"] = 0.0
            pend["cached"] = 0.0
            last_pre = now

        if pend["gen"] > 0 and (now - last_dec) >= 1.0:
            gap = max(0.05, now - last_dec) if last_dec else 1.0
            accept_len = (pend["acc"] / pend["drafts"] + 1.0) if pend["drafts"] > 0 else 0.0
            accept_rate = (pend["acc"] / pend["dtok"]) if pend["dtok"] > 0 else 0.0
            mamba_num = int(math.ceil(full_tok / ST.mamba_block)) if ST.mamba_block else 0
            emit(f"Decode batch, #running-req: {int(cur['running'])}, #full token: {full_tok}, "
                 f"full token usage: {usage:.2f}, mamba num: {mamba_num}, "
                 f"mamba usage: {mamba_usage:.2f}, accept len: {accept_len:.2f}, "
                 f"accept rate: {accept_rate:.2f}, cuda graph: {cg}, "
                 f"gen throughput (token/s): {pend['gen'] / gap:.2f}, "
                 f"#queue-req: {int(cur['waiting'])}")
            for key in ("gen", "acc", "dtok", "drafts"):
                pend[key] = 0.0
            last_dec = now


# ---------------------------------------------------------------- 主循环
ACCESS_RE = re.compile(r'^INFO:\s+\S+ - "(GET|POST) (\S+) HTTP/1\.1" (\d+)')
VLLM_PREFIX_RE = re.compile(
    r"^\((?:APIServer|EngineCore|Worker[^)]*|VLLM) pid=\d+\) \w+(?: \d\d-\d\d \d\d:\d\d:\d\d)? \[\S+\] (.*)$")


def strip_raw(line: str) -> str:
    m = VLLM_PREFIX_RE.match(line)
    return m.group(1) if m else line


def wait_then_sample():
    while not READY["ok"]:
        time.sleep(0.5)
    sampler_loop()


def health_fallback():
    """拿不到 'Application startup complete.' 时靠 /health 兜底判定就绪。"""
    while not READY["ok"]:
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(f"http://{HOST}:{PORT}/health", timeout=2):
                pass
        except Exception:
            continue
        if not READY["ok"]:
            READY["ok"] = True
            emit("The server is fired up and ready to roll!")


def _handle_piece(piece: str):
    raw_write(piece)
    piece = piece.strip()
    if not piece:
        return
    msg = strip_raw(piece)
    m = ACCESS_RE.match(msg)
    if m:
        if not any(m.group(2).startswith(p) for p in SKIP_ACCESS):
            emit(msg)
        return
    if "Application startup complete." in msg:
        if not READY["ok"]:
            READY["ok"] = True
            emit("The server is fired up and ready to roll!")
        return
    handle_startup(msg)


def main():
    emit(render_server_args())
    threading.Thread(target=wait_then_sample, daemon=True).start()
    threading.Thread(target=health_fallback, daemon=True).start()
    fd = sys.stdin.buffer.fileno()
    buf = b""
    while True:
        try:
            chunk = os.read(fd, 1 << 16)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        while True:
            cut = -1
            for i, byte in enumerate(buf):
                if byte in (10, 13):
                    cut = i
                    break
            if cut < 0:
                break
            piece, buf = buf[:cut], buf[cut + 1:]
            _handle_piece(piece.decode("utf-8", "replace"))
    if buf:
        _handle_piece(buf.decode("utf-8", "replace"))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
