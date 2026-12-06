**简体中文** | [English](TROUBLESHOOTING.md)

# 排错手册（本项目实际踩过的坑）

每一条都是部署过程中真实遇到并修复的，按症状查。

## 安装期

### 依赖安装卡住很久 / 停不动
症状：`uv pip install` 长时间停在 `nvidia-nccl-cu13` 或某个大 wheel。
根因：默认 PyPI 在国内慢，且 nccl wheel 有 ~300 MB。
修法：
```bash
# 1) 用镜像（脚本默认已带 aliyun + tuna 双 index）
# 2) 预先把 wheel 下到 dl/，uv 会用 --find-links 直接命中
pip download nvidia-nccl-cu13==<version> -d dl/ -i https://mirrors.aliyun.com/pypi/simple/
bash scripts/01-install.sh
```

### `kill` 自己把 shell 打死了
症状：执行 `pkill -f "uv pip install"` 后自己的终端/任务也死了。
根因：`pkill -f` 匹配到发起命令的那条 shell 命令行本身。
修法：用 pid 精确杀，或把模式拆开：
```bash
ps -eo pid,cmd | awk -v p="boo""tstrap/bin/uv" '$0 ~ p {print $1}' | xargs -r kill
```

## 启动期

### 启动卡在 `HuggingFace` 连接（SYN-SENT）
症状：进程起来后长时间无输出，`ss` 看到往 huggingface.co 的连接一直 SYN-SENT。
根因：用了已废弃的 `python -m vllm.entrypoints.openai.api_server`，它在联网解析 tokenizer。
修法：**必须用 `vllm serve`**（本项目脚本已如此），并加 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。

### `FlashInfer kernels are disabled` / 采样回退 PyTorch
症状：日志出现 `FlashInfer is not available ... flashinfer-cubin is not installed`。
根因：venv 里缺 `flashinfer-cubin`（JIT 需要它 + `ninja`）。
修法：
```bash
.venv/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ ninja flashinfer-cubin==0.6.13
```
装好后日志应出现 `Using FlashInfer for top-p & top-k sampling`。

### JIT 编译报 `cannot find -lcudart`
症状：flashinfer/triton 编译时报 `-lcudart` 找不到。
根因：torch 的 nvidia 包里只有 `libcudart.so.13`，缺无版本号软链。
修法（01-install.sh 已自动做）：
```bash
SITE=$(.venv/bin/python -c 'import site;print(site.getsitepackages()[0])')
ln -sfn libcudart.so.13 $SITE/nvidia/cu13/lib/libcudart.so
ln -sfn lib $SITE/nvidia/cu13/lib64
```

### 噪声：`~/.cache/flashinfer`、`~/.config/vllm` 被写了
症状：回滚后系统里还有残留。
根因：这两个工具无视 `XDG_CACHE_HOME`。
修法（脚本已处理）：
```bash
export FLASHINFER_WORKSPACE_BASE=$ROOT/cache   # 注意 FLASHINFER_CACHE_DIR 在 Linux 上被忽略
export VLLM_CONFIG_ROOT=$ROOT/cache/config/vllm
```

### 启动到 90% 时 OOM（主机内存）
症状：权重加载后半段 kswapd 飙高、进程被 OOM killer 干掉。
根因：ngram 表 19 GiB pin + 权重页缓存把 46 GiB 内存吃干。
修法：`ENG_DISK_OFFLOAD=true bash scripts/04-serve.sh`（不 pin 表，按步读文件），
或先 `sync; echo 3 > sudo tee /proc/sys/vm/drop_caches`（需 root）腾出页缓存。

### 显存没释放就重启，导致日志里"权重显存"数值离谱
症状：`Load weight end ... mem usage=3.26 GB`（应该是 36~37 GB）。
根因：上一实例显存还在回落时启动了新实例，采样基线被抬高。
修法：`scripts/99-stop.sh` 现在会**等显存回落到 <2 GiB 才返回**；手工重启前确认：
```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # 应 < 2000 MiB
```

## 运行期

### 测出来的 prefill 快得离谱（22k+ tok/s）
症状：`vllm bench serve --dataset-name random` 连测不同长度，吞吐越来越大。
根因：同种子随机 token 流里短提示词是长提示词的前缀，命中了 prefix cache。
修法：用 `scripts/06-prefill-probe.py`（唯一内容），详见 `MEASUREMENTS.md` §3。

### `vllm bench serve` 卡住不开始
症状：bench 进程起来后一直等。
根因：没给 `--tokenizer`，它去网上找 tokenizer。
修法：`--tokenizer "$MODEL" --trust-remote-code`（脚本已带），并设 `HF_HUB_OFFLINE=1`。

### 请求返回 `model not found`
症状：`{"error": "The model 'X' does not exist"}`。
根因：`--served-model-name` 和请求里的 `model` 不一致。
修法：请求里用 `config.env` 的 `NAME`（默认 `qwen4-35b-fp8`）。

### 短提示词输出乱码 / tokenizer 报错
症状：`tokenizer.json` 找不到，或 encoding 异常。
根因：这份权重没有普通 tokenizer，只有 `tiktoken.model` + `encoding_qwen4.py`。
修法：必须 `--trust-remote-code`（脚本已带）。加载成功后日志会打印 `Using tiktoken-based tokenizer`。

### 权重加载 341 秒，能否更快
根因：56 GiB 从 NTFS3 读，约 165 MB/s。
可选：把权重拷到 ext4/本地 NVMe（需 ≥60 GiB 空间），能省 1~2 分钟；或用 `--load-format`
之外的手段都不是本项目验证过的路径。

## 日志/面板

### 日志启动早期 30 秒没动静
根因：日志翻译器只在事件边界落行（与 sglang 一致：sglang 在权重加载期也静默 125 s），
而本机权重加载要 341 s，所以静默更长。想确认是否在动就看 `logs/serve.log` 的分片进度，
或看面板 8093。

### 面板端口被占
```bash
DASH_PORT=8094 bash scripts/09-dashboard.sh start
```

### 面板显示 `kv_gb` / `weights_gb` 为 0
根因：`run/engine_facts.json` 没生成（服务没起过，或旧版本没有这个文件）。
修法：服务启动成功一次后会自动写入；重启用 `bash serve.sh`。
