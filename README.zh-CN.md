# Kitepond 鸢池

**[English](README.md)**

鸢池（Kitepond）是面向 vLLM 的分层 KV Cache 管理组件，按冷热管理 KV 在 GPU 显存、主存与 NVMe SSD 之间的驻留、复用和回收。在 SM120 上，受支持的 GLM 和 Qwen 模型可以同时开启 HiSparse 和 DCP。HiSparse 按需从主存召回历史 KV，减少显存常驻用量，DCP 将同一请求的 KV 分到多卡，两种扩容收益可以叠加。冷会话由 LMCache 在主存与 SSD 之间迁移。P/D 分离时，Mooncake 负责传输 KV，鸢池负责缓存交接和 GLM 会话状态恢复。

Kitepond (鸢池) is a tiered KV cache manager for vLLM across GPU memory, RAM, and NVMe SSDs. For supported GLM and Qwen models on SM120, HiSparse and DCP work together. HiSparse recalls historical KV from RAM on demand to reduce GPU residency, and DCP distributes a request's KV across multiple GPUs. LMCache moves cold KV between RAM and SSD. For disaggregated prefill and decode (P/D), Mooncake transfers KV and Kitepond handles cache handoff and GLM session state.

## 开启效果

### 整机 KV 容量

在 8 张 RTX 6000D 上，GLM-5.3-Flash-NVFP4 使用 DP8 + EP8，开启 Kitepond 后，整机 KV 容量从 **24.35 增至 129.21 Mi token（5.31 倍）**。Qwen3.8-Flash-Next-FP8 从 DCP1 切到 DCP4 并启用 Kitepond，容量从 **7.25 增至 97.40 Mi token（13.43 倍）**。

开关两侧均使用 90% GPU 显存利用率下相同的 KV 预算，并开启 MTP3。容量按实测 KV 用量估算，假设主存充足。DP8 将八个独立池相加，TP8 的同一条上下文只计一次。表中 1 M 为 1,048,576 token。

| 模型 | 构型 | 关闭 Kitepond（M） | 开启 Kitepond（M） | 容量倍数 |
| --- | --- | ---: | ---: | ---: |
| GLM-5.3-Flash-NVFP4 | DP8 + EP8 | 24.35 | 129.21 | **5.31×** |
| GLM-5.3-Flash-NVFP4 | TP8 + EP8 + Hisparse | 6.42 | 36.42 | **5.67×** |
| GLM-5.3-Flash-NVFP4 | TP8 + EP8 + DCP8 | 44.12 | 184.37 | **4.18×** |
| GLM-5.3-Flash-NVFP4 | TP4 + EP4 (P/D) + Hisparse | 10.89 | 51.09 | **4.69×** |
| GLM-5.3-Flash | DP8 + EP8 | 11.52 | 61.14 | **5.31×** |
| GLM-5.3-Flash | TP8 + EP8 + Hisparse | 4.34 | 24.58 | **5.67×** |
| GLM-5.3-Flash | TP8 + EP8 + DCP8 | 29.41 | 122.93 | **4.18×** |
| GLM-5.3-NVFP4 | TP8 + EP8 + Hisparse | 0.27 | 3.45 | **12.97×** |
| GLM-5.3-NVFP4 | TP8 + EP8 + DCP8 | 1.58 | 18.26 | **11.59×** |
| Qwen3.8-Flash-Next-FP8 | TP8 + EP8 + DCP1 → DCP4 | 7.25 | 97.40 | **13.43×** |
| Qwen3.8-Flash-Next-FP8 | TP8 + EP8 + DCP4 | 21.36 | 97.40 | **4.56×** |

## 支持范围

WHL 对应下方指定的官方 Linux x86-64 vLLM 0.34.0 镜像。实机测试使用 8 张 RTX 6000D（SM120）和 MTP3。

| 模型 | 单机构型 |
| --- | --- |
| GLM-5.3-Flash-NVFP4 | DP8 + EP8、TP8 + EP8、TP8 + EP8 + DCP8 |
| GLM-5.3-Flash | DP8 + EP8、TP8 + EP8、TP8 + EP8 + DCP8 |
| GLM-5.3-NVFP4 | TP8 + EP8、TP8 + EP8 + DCP8 |
| Qwen3.8-Flash-Next-FP8 | TP8 + EP8 + DCP4 |

DP8 的 `--max-num-seqs` 按 rank 生效。TP8/DCP1 使用默认 384 GiB 共享主存池时，Docker 需要至少设置 `--shm-size 416g`。请为模型加载、工作进程和操作系统预留额外主存。

下方命令用于单机服务。P/D 交接和 NVMe 分层需要单独部署。

## 使用方法

### 安装 WHL 并启动

从 [GitHub Releases](https://github.com/deepagent-ltd/Kitepond/releases) 获取 WHL 和校验文件，或[从源码构建](#从源码构建-whl)。每次合入 `main` 都会发布带源码提交标签的预发布包。启动示例默认开启 MTP3 和自动前缀缓存，三个 GLM 示例各使用 384 GiB 主存 KV 池。将 `KITEPOND_DIR` 指向同版本的源码目录或解压后的源码包，在 GPU 宿主机执行下面的命令。

```bash
VLLM_IMAGE=vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484
MODEL_DIR=/absolute/path/to/GLM-5.3-Flash-NVFP4
WHEEL_DIR=/absolute/path/to/wheel-directory
KITEPOND_DIR=/absolute/path/to/Kitepond

docker run --rm -it --gpus all --network host --shm-size 16g \
  --mount "type=bind,source=$MODEL_DIR,target=/models/GLM-5.3-Flash-NVFP4,readonly" \
  --mount "type=bind,source=$WHEEL_DIR,target=/artifacts,readonly" \
  --mount "type=bind,source=$KITEPOND_DIR/examples,target=/examples,readonly" \
  --entrypoint /bin/bash "$VLLM_IMAGE"
```

在容器内安装 WHL，启动 GLM-5.3-Flash-NVFP4 的 DP8 + EP8 服务。

```bash
uv pip install --system --offline --no-index --no-deps \
  /artifacts/kitepond-0.2.1-py3-none-any.whl

policy_dir=$(mktemp -d)
printf '%s\n' '{"rank_bytes":51539607552,"total_bytes":412316860416}' > "$policy_dir/policy.json"
bash /examples/serve_glm53_flash_nvfp4_dp8.sh \
  /models/GLM-5.3-Flash-NVFP4 "$policy_dir/policy.json"
```

在 GPU 宿主机的另一个终端检查服务。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash-NVFP4","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

### 给已有 vLLM 命令开启 Kitepond

已有受支持的启动配置时，把 `vllm serve` 换成 `kitepond serve`，再加 `--enable`，保留原 vLLM 参数。下面用 Bash 数组 `vllm_args` 代表这些参数。

```bash
kitepond serve "$MODEL" "${vllm_args[@]}" --enable
```

DP8 用 `-dp 8`，TP8 用 `-tp 8`。DCP8 另加 `--decode-context-parallel-size 8`，MTP3 用 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`。配置 `--max-num-seqs 32` 时，需要显式捕获 32 请求档的解码图。这条命令是在所需接口合入 vLLM 主线前的启用方式。 [vLLM 适配分支](https://github.com/deepagent-ltd/vllm/tree/kitepond/hisparse-integration)

### 使用 TP8 + EP8 和上下文并行启动

在同一容器内执行下方命令，启动 GLM-5.3-Flash-NVFP4。

```bash
policy_dir=$(mktemp -d)
printf '%s\n' '{"rank_bytes":51539607552,"total_bytes":412316860416}' > "$policy_dir/policy.json"
bash /examples/serve_glm53_flash_nvfp4_dcp8.sh \
  /models/GLM-5.3-Flash-NVFP4 "$policy_dir/policy.json"
```

启动 GLM-5.3-NVFP4 时，将其权重挂到 `/models/GLM-5.3-NVFP4`。

```bash
bash /examples/serve_glm53_full_nvfp4_dcp8.sh /models/GLM-5.3-NVFP4
```

启用前缀缓存时，这个 GLM 示例的上下文上限为 128 Ki token，最多 4 条序列。加 `--no-enable-prefix-caching` 可运行关闭前缀缓存的配置。

Qwen3.8-Flash-Next-FP8 使用 DCP4。在上面的 WHL 示例中，将权重挂到 `/models/qwen-3.8-flash`，并设置 `--shm-size 40g`。用 `nvidia-smi topo -m` 确认 CUDA 枚举顺序中每组连续四张卡共用一个 PCIe switch。在容器里运行 `bash /examples/serve_qwen38_flash_dcp4.sh /models/qwen-3.8-flash`。模型 ID 为 `qwen3.8-flash-next`，最多 32 条序列，每条上限 262,144 token。

### 从源码构建 WHL

在 Linux 上使用 Git 和 Python 3.12，从干净的 Kitepond 工作区构建。一个 WHL 同时包含 GLM 和 Qwen 运行包。构建时重放仓库内的 vLLM 兼容补丁，并校验固定的提交和官方镜像 ABI。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==80.9.0
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git ../vllm-v034
test "$(git -C ../vllm-v034 rev-parse HEAD)" = 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
native_manifest="$PWD/compat/vllm-v034/qwen-native-runtime.json"
overlay_commit=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["overlay_commit"])' "$native_manifest")
git -C ../vllm-v034 -c user.name=deepagent-ai -c user.email=deepagent-ai@deepagent.ltd \
  -c commit.gpgSign=false am --committer-date-is-author-date \
  "$PWD/compat/qwen-v034/upstream/vllm-qsa-dcp4.patch"
test "$(git -C ../vllm-v034 rev-parse HEAD)" = "$overlay_commit"
mkdir -p artifacts
PYTHONPATH=src python tools/seal_qwen_runtime.py \
  --vllm-root ../vllm-v034 \
  --stock-manifest compat/vllm-v034/stock-runtime.json \
  --overlay-commit "$overlay_commit" \
  --output "$PWD/artifacts/qwen-runtime.zip"
QWEN_BUNDLE="$PWD/artifacts/qwen-runtime.zip" \
QWEN_NATIVE_MANIFEST="$native_manifest" \
  bash tools/build_release.sh ../vllm-v034 dist
(cd dist && sha256sum --check SHA256SUMS)
```

[问题反馈](https://github.com/deepagent-ltd/Kitepond/issues) · [Apache License 2.0](LICENSE)
