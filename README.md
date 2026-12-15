# Kitepond 鸢池

**[中文](README.zh-CN.md)**

Kitepond (鸢池) manages a tiered KV cache for vLLM across GPU memory, host RAM, and NVMe SSDs. It uses access patterns to decide where KV blocks reside and when to reuse or evict them. On SM120 GPUs, supported models such as GLM and Qwen can combine the capacity gains of HiSparse and DCP. HiSparse reduces GPU memory usage by fetching historical KV blocks from host RAM on demand. DCP shards each request's KV cache across GPUs. LMCache moves cold sessions between host RAM and SSDs. With disaggregated prefill and decode (P/D), Mooncake transfers KV blocks while Kitepond coordinates the cache handoff and restores session state.

鸢池（Kitepond）是面向 vLLM 的分层 KV Cache 管理组件，按冷热管理 KV 在 GPU 显存、主存与 NVMe SSD 之间的驻留、复用和回收。在 SM120 上，受支持的模型（GLM、Qwen等）可以同时开启 HiSparse 和 DCP。HiSparse 按需从主存召回历史 KV，减少显存常驻用量，DCP 将同一请求的 KV 分到多卡，两种扩容收益可以叠加。冷会话由 LMCache 在主存与 SSD 之间迁移。P/D 分离时，Mooncake 负责传输 KV，鸢池负责缓存交接和会话状态恢复。

## Results

### System KV capacity

On eight RTX 6000D GPUs, GLM-5.3-Flash-NVFP4 with DP8 + EP8 goes from **24.35 to 129.21 Mi tokens (5.31×)** with Kitepond. Qwen3.8-Flash-Next-FP8 goes from **7.25 to 97.40 Mi tokens (13.43×)** when moving from DCP1 to DCP4 with Kitepond.

Each row compares equal GPU KV budgets at 90% GPU memory utilization with MTP3 and sufficient host RAM. DP8 adds eight independent pools. TP counts each context once. In the table, 1 M is 1,048,576 tokens.

| Model | Deployment | Baseline (M) | Kitepond on (M) | Capacity multiplier |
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
| Qwen4-35B-A3B-NVFP4 | TP1 + DCP1 | 6.24 | 44.11 | **7.07×** |
| Qwen4-35B-A3B-NVFP4 | TP4 + DCP4 | 33.51 | 244.89 | **7.31×** |

## Support

Kitepond targets Linux x86-64 and SM120 GPUs. GLM and Qwen3.8 use the vLLM 0.34.0 image pinned below. Qwen4 uses a separate image and a pinned vLLM 0.35 wheel.

| Model | Single-node configurations |
| --- | --- |
| GLM-5.3-Flash-NVFP4 | DP8 + EP8, TP8 + EP8, TP8 + EP8 + DCP8, P/D (TP4 + DCP4 on both engines) |
| GLM-5.3-Flash | DP8 + EP8, TP8 + EP8, TP8 + EP8 + DCP8 |
| GLM-5.3-NVFP4 | TP8 + EP8, TP8 + EP8 + DCP8 |
| Qwen3.8-Flash-Next-FP8 | TP8 + EP8 + DCP4 |
| Qwen4-35B-A3B-NVFP4 | TP1 + DCP1, TP4 + DCP4, P/D (TP4 + DCP4 on both engines) |

In DP8, `--max-num-seqs` applies per rank. For the default 384 GiB shared-memory pool in TP8/DCP1, set Docker's `--shm-size` to at least `416g`. Leave extra RAM for the model loader, workers, and operating system.

The commands below serve on a single node. P/D handoff and NVMe tiering need separate setup.

## Usage

### Start with a wheel

Get the wheel and checksum from [GitHub Releases](https://github.com/deepagent-ltd/Kitepond/releases) or [build from source](#build-the-wheel-from-source). Each merge to `main` publishes a prerelease tagged with its source commit. The launch examples enable MTP3 and automatic prefix caching. The three GLM examples use a 384 GiB host KV pool. Set `KITEPOND_DIR` to the matching Kitepond checkout or extracted source archive and run on the GPU host.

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

In the container, install the wheel and start GLM-5.3-Flash-NVFP4 on DP8 + EP8.

```bash
uv pip install --system --offline --no-index --no-deps \
  /artifacts/kitepond-0.2.2-py3-none-any.whl

policy_dir=$(mktemp -d)
printf '%s\n' '{"rank_bytes":51539607552,"total_bytes":412316860416}' > "$policy_dir/policy.json"
bash /examples/serve_glm53_flash_nvfp4_dp8.sh \
  /models/GLM-5.3-Flash-NVFP4 "$policy_dir/policy.json"
```

Check the service from another terminal on the GPU host.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash-NVFP4","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

### Enable Kitepond on an existing vLLM command

For a supported configuration, replace `vllm serve` with `kitepond serve` and add `--enable`. Keep your vLLM options. The example treats `vllm_args` as a Bash array of those options.

```bash
kitepond serve "$MODEL" "${vllm_args[@]}" --enable
```

Use `-dp 8` for DP8 or `-tp 8` for TP8. Add `--decode-context-parallel-size 8` for DCP8 and `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` for MTP3. For Flash models on DCP8, `--max-num-seqs 32` requires an explicit 32-request decode graph. Use this command to enable Kitepond until the required interfaces land in vLLM. [vLLM integration branch](https://github.com/deepagent-ltd/vllm/tree/kitepond/hisparse-integration)

### Start with TP8 + EP8 and context parallelism

Run the following in the same container for GLM-5.3-Flash-NVFP4.

```bash
policy_dir=$(mktemp -d)
printf '%s\n' '{"rank_bytes":51539607552,"total_bytes":412316860416}' > "$policy_dir/policy.json"
bash /examples/serve_glm53_flash_nvfp4_dcp8.sh \
  /models/GLM-5.3-Flash-NVFP4 "$policy_dir/policy.json"
```

For GLM-5.3-NVFP4, mount its checkpoint at `/models/GLM-5.3-NVFP4`.

```bash
bash /examples/serve_glm53_full_nvfp4_dcp8.sh /models/GLM-5.3-NVFP4
```

With prefix caching enabled, this GLM example supports up to 128 Ki context tokens and four sequences. Append `--no-enable-prefix-caching` to start with prefix caching disabled.

For Qwen3.8-Flash-Next-FP8, use DCP4. In the wheel example above, mount the checkpoint at `/models/qwen-3.8-flash` and set `--shm-size 40g`. Use `nvidia-smi topo -m` to check that each consecutive group of four CUDA devices shares a PCIe switch. Run `bash /examples/serve_qwen38_flash_dcp4.sh /models/qwen-3.8-flash` inside the container. The example serves `qwen3.8-flash-next` with up to 32 sequences and 262,144 tokens per request.

### Qwen4-35B-A3B-NVFP4

Use `vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`. Mount the checkpoint at `/models/Qwen4-35B-A3B-NVFP4`, the wheel directory at `/artifacts` and the matching Kitepond source tree at `/kitepond`. Run these commands from `/kitepond` in the container. The setup script downloads and verifies the official `0.35.0rc1.dev335+g4f086f584` wheel.

```bash
vllm_overlay=$(mktemp -d)
bash tools/qwen435b/install_vllm.sh "$vllm_overlay"
python3 -m pip install --no-index --no-deps /artifacts/kitepond-0.2.2-py3-none-any.whl
export PYTHONPATH="$vllm_overlay${PYTHONPATH:+:$PYTHONPATH}"
bash examples/serve_qwen4_35b_nvfp4.sh /models/Qwen4-35B-A3B-NVFP4 tp1
```

Use `tp1` for TP1 + DCP1 or `tp4` for TP4 + DCP4. For P4D4, run the same build with `prefill` and `decode` on separate groups of four GPUs. Both engines require Mooncake. The smaller pool limits end-to-end capacity.

### Build the wheel from source

Run from a clean Kitepond checkout on Linux with Git and Python 3.12. The wheel includes the GLM and Qwen runtimes. The build replays the bundled vLLM compatibility patch and verifies the exact commit and official image ABI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==80.9.0
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git ../vllm-v034
test "$(git -C ../vllm-v034 rev-parse HEAD)" = 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
native_manifest="$PWD/compat/vllm/v034/models/qwen38flash/native-runtime.json"
overlay_commit=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["overlay_commit"])' "$native_manifest")
git -C ../vllm-v034 -c user.name=deepagent-ai -c user.email=deepagent-ai@deepagent.ltd \
  -c commit.gpgSign=false am --committer-date-is-author-date \
  "$PWD/compat/vllm/v034/models/qwen38flash/upstream/vllm-qsa-dcp4.patch"
test "$(git -C ../vllm-v034 rev-parse HEAD)" = "$overlay_commit"
mkdir -p artifacts
PYTHONPATH=src python tools/seal_qwen_runtime.py \
  --vllm-root ../vllm-v034 \
  --stock-manifest compat/vllm/v034/stock-runtime.json \
  --overlay-commit "$overlay_commit" \
  --output "$PWD/artifacts/qwen-runtime.zip"
QWEN_BUNDLE="$PWD/artifacts/qwen-runtime.zip" \
QWEN_NATIVE_MANIFEST="$native_manifest" \
  bash tools/build_release.sh ../vllm-v034 dist
(cd dist && sha256sum --check SHA256SUMS)
```

[Issues](https://github.com/deepagent-ltd/Kitepond/issues) · [Apache License 2.0](LICENSE)
