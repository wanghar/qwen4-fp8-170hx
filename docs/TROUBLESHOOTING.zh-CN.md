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

## 权重盘没挂上

启动时报 `HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name'`，通常不是模型路径写错，
而是权重盘掉了：路径变成不存在的目录，vLLM 就把它当成 Hugging Face 仓库 id 去解析。

`udisks` 挂出来的挂载是**临时的**：不属于任何 unit、开机不会自动恢复，任何一次 udisks 卸载或会话退出都会把它带走。
正确做法是交给 **fstab + systemd automount**：

```
# /etc/fstab
UUID=<卷的 UUID> /media/hw/数据 ntfs3 nofail,uid=1000,gid=1000,umask=0022,iocharset=utf8,acl,x-systemd.automount,x-systemd.device-timeout=10 0 0
```

`x-systemd.automount` 会生成 `.automount` 单元，由 `local-fs.target` 在开机时拉起，**第一次访问该目录时才真正 mount**；
`nofail` 保证盘慢或盘坏不会卡住开机。`systemctl daemon-reload` 之后，`sudo mount /media/hw/数据`（或者直接读那个目录）就够了。

如果被拒绝挂载，多半是 NTFS 卷脏了（Windows 快速启动 / 非正常关机）。清一下：

```bash
sudo ntfsfix -d /dev/disk/by-uuid/<卷的 UUID>
sudo mount /media/hw/数据
```

`scripts/00-mount-model.sh` 把这套兜底串起来了：systemd automount → `sudo mount`（rw，再 ro）→ `ntfsfix -d` →
`udisksctl mount` → 模型在别的卷上就建软链 → 都不行则打印命令并非零退出。

## 启动期

### 报 `HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/data/models/...'`
症状：进程 1 秒就退出，`04-serve.sh` 打印「进程已退出，尾部日志」。
根因：模型目录不存在——最常见是**权重盘没挂上**（外置 USB/NTFS 盘被重新插拔、重启后挂到 UUID 名字下、
或者挂载点消失）。vLLM 找不到目录就把路径当成 HuggingFace 仓库名去解析，于是抛这个错。
修法：`scripts/00-mount-model.sh` 现在会被 `04-serve.sh`、`02-preflight.sh` 自动调用：
按**卷标**用 `udisksctl` 挂载（先读写、失败再只读）；若发现在别处已挂载则建软链；都不行就打印
可直接复制的 `sudo mount` 命令并中止启动（不会静默继续）。手工操作：
```bash
lsblk -o NAME,SIZE,LABEL,MOUNTPOINTS     # 找到权重盘，记下 LABEL
udisksctl mount -b /dev/sdX2             # 读写挂载（不需要 sudo）
udisksctl mount -b /dev/sdX2 -o ro       # 或只读挂载
MODEL=/path/to/weights bash scripts/00-mount-model.sh   # 或者只做检查
```
只读挂载足够跑服务（权重只读），但想往该盘写文件需要重新以读写方式挂载。要永久解决就按 UUID
写进 `/etc/fstab`（需要 root）。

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

## 视觉 / 图像输入

### 报 `model does not support image input`，或图片被忽略
原因：服务是用 `--language-model-only`（`VISION=off`）起的，或者跑的是旧版本。
修法：用 `VISION=on`（本仓库默认）启动，也就是不要加 `--language-model-only`：
```bash
VISION=on bash scripts/04-serve.sh
```
开了视觉的启动日志里会有 `Warmed position embedding and vision rotary kernels on grids=[...]`
和 `Encoder cache will be initialized with a budget of 16384 tokens`。

### `Raising encoder_cache_size from 8192 to 16384 tokens so one image item fits`
这不是错误：vLLM 按"单张最大图"来决定多模态 encoder cache 的大小。16,384 token（0.06 GiB）是单张
图的上限，正好等于 4096×4096。更大的图会被图像处理器按模型的像素上限缩下来。

### 图片请求很慢（好几秒）、prompt token 巨多
原因：图片 token 数 = `(宽/32) × (高/32)`，一张 4096×4096 自己就占 16,384 token。
修法：发之前先缩放（多数场景 1024×1024 = 1,024 token 足够）。

### `Draft model Qwen4ExpMTP does not support external multimodal embeddings`
开视觉 + MTP 投机时必然出现：草稿层只接受文本输入，所以图像请求吃不到多少投机收益。不是错误；
想彻底关掉投机用 `MTP=none`。

### 开视觉后 KV 池变小了
正常：`2,433,139` 而不是 `2,497,752`（−2.6 %），差值就是 0.84 GiB 视觉权重 + 0.06 GiB encoder cache。
想要回原来的池子就用 `VISION=off`。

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
