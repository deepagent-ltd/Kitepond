# Qwen3.8-Flash-Next 数据、性能、容量与证据工具

本目录只操作已经由主线程启动的 OpenAI 兼容服务。工具不启动模型、不停止服务、不申请 GPU、不读取凭据，也不生成无实机的性能结果。除显式 `--execute` 外，命令只做计划或离线计算。

## 固定输入与回放

合成负载可以直接生成计划。`prompt-score --execute` 使用本地 Python 和 `httpx==0.28.1`，通过已运行的服务采集非流式评分。示例中的路径和模型 ID 可替换为自己的配置。

执行流式 bench、pressure、collect 或 agent 回放时，另需通过 `--replay-vendor` 提供兼容的 `deepswe_replay` 实现。该目录需包含 `deepswe_replay/` 和 `replay-vendor.sha256.json`。JSON 将 `acceptance.py` 中 `REPLAY_VENDOR_FILES` 的每个模块文件名映射到该文件的 64 位 SHA-256。工具验证这些文件和 `httpx==0.28.1`。

Agent 回放还需提供自己的数据集、cohort 和协议文件。只回放记录的消息与工具历史。统计请求和性能，原模型的参考 token 数与 Qwen 实测分开报告，工具执行和任务得分由其它系统负责。

```bash
ROOT=/path/to/Kitepond
PY=${PYTHON:-python3}

# 固定合成负载计划。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" bench \
  --shape prefill --output /tmp/qwen38-prefill-plan.json
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" bench \
  --shape decode --output /tmp/qwen38-decode-plan.json
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" bench \
  --shape apc --output /tmp/qwen38-apc-plan.json

# 对已运行的服务采集分数。计划模式可去掉 --execute。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" prompt-score \
  --shape page-boundary --execute --base-url http://127.0.0.1:18230 \
  --model qwen3.8-flash-next --output ./qwen38-page-score

# 本地记录的回放计划。
REPLAY_VENDOR=/path/to/replay-vendor
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" agent \
  --replay-vendor "$REPLAY_VENDOR" --dataset /path/to/dataset \
  --cohort /path/to/cohort.json --protocol /path/to/protocol.json \
  --output ./qwen38-agent-plan.json
```

合成请求使用 completions 的显式 token ID，`add_special_tokens=false`，固定 seed 和唯一 `cache_salt`，避免共享前缀污染冷请求。正式形状为：

- `prefill`：冷 8 Ki / 1，C32 N32；计划输入合计 262,144、输出 32 token。
- `decode`：冷 8 Ki / 1 Ki，C32 N32；计划输入合计 262,144、输出 32,768 token。
- `apc`：8 Ki 初始前缀、每轮 32 输出和 64 新 token，连续 4 轮后追加一个首 token 与 salt 均改变的零命中探针。
- `smoke`：128 / 8，C1 N1，只用于长任务前的实际路径检查。
- `accuracy`：冷 8 Ki / 64，C1 N8；请求 `logprobs=10`，保留原始 top-k 概率，独立于性能采样。
- `page-boundary`：63/64/65、4095/4096/4097、8191/8192 输入，各 64 输出，C1 N8，同样保留 top-k。

实际 I/O 必须来自服务 usage 与生成的 token ID 对账；计划数不能当实测数。精度比较用两次 DCP1 OFF 冷启确定基线波动，再与 DCP4 对比。`compare.py --reference D1_A/accuracy --baseline D1_B/accuracy --candidate D4/accuracy --output REPORT.json` 对账相同 prompt、输出 token 与首个分叉；`page-boundary` 同样比较。分叉必须结合 top-2 margin、LSE 和实际图形状复核，不能将近似总分当成通过。只有全部 token 精确一致时工具才返回 `PASS_EXACT_MATCH`，其他结果明确要求数值审查。

## 单次启动内执行全部 case

先复制并修改 `run-spec.example.json`：更换 run ID、arm、实际 argv、软件身份、scheduler block size 和容量报告。argv 文件是 `{"argv": ["vllm", "serve", ...]}` 或字符串数组，不接受环境 dump、API key、header 或 credential 字段。

```bash
RUN_ID=qwen38-dcp1-off-example
SPEC=./manifests/$RUN_ID.json
RUNS=./runs

"$PY" -B "$ROOT/tools/qwen38/run_manifest.py" init \
  --spec "$SPEC" --runs-root "$RUNS"

RUN_DIR=$RUNS/$RUN_ID
RUN_DIR="$RUN_DIR" \
QWEN_ACCEPT_PYTHON="$PY" \
QWEN_REPLAY_VENDOR="$REPLAY_VENDOR" \
CASES="accuracy page-boundary smoke prefill decode apc" \
  "$ROOT/examples/accept_qwen38_flash_arm.sh" "$RUN_DIR" \
  http://127.0.0.1:18230 qwen3.8-flash-next
```

`examples/accept_qwen38_flash_arm.sh` 不启动服务，顺序执行所选 case，已存在的 case 目录会拒绝覆盖或重跑。已有合格收据需要复用时，由主线程将其绑定进 run directory，并从 `CASES`/`planned_cases` 中去掉对应项；脚本不会仅凭一个 summary 文件自动跳过。

每个 case 保存：

- `plan.json`、逐请求原始 body（gzip）、`requests.jsonl`、原始 SSE（gzip）；
- `before.prom`、`after.prom`、周期 `metrics-samples.jsonl` 和原始 `metrics-raw.jsonl.gz`；
- `summary.json`，含请求 token 对账、MTP/APC/HiSparse 指标、实际并发和采样窗口。

使用 `CASES=agent` 时，把 `agent` 加入计划并设置 `QWEN_REPLAY_DATASET`、`QWEN_REPLAY_COHORT` 和 `QWEN_REPLAY_PROTOCOL`。Agent 目录还保留回放的 `replay/summary.json`、`replay/requests.jsonl`、事件和前后 metrics。

## 指标口径

- TTFT：请求发出到首个带内容或 token ID 的 SSE 输出；`visible_ttft` 单列，避免 reasoning/tool-only 首事件混淆。
- TPOT：`(last_output-first_output)/(completion_tokens-1)`，是整请求客户端 TPOT，不冒充稳定窗口值；少于两个输出事件时为 null。
- ITL：只有每个 SSE 都恰好一个 token 时才报 token ITL。合并事件只报 event-burst ITL。
- E2EL：请求发出到 HTTP 流结束；整段 input/output throughput 使用首请求开始到最后响应结束的 wall time，包含排队、prefill、decode 和排空。
- 实际并发：客户端请求区间的峰值和时间加权均值；另保留 engine running/waiting gauges，二者不混用。
- Prefill engine rate：`local_compute` token 增量 / `request_prefill_time_seconds_sum` 增量。它使用引擎报告的 prefill 执行时间，不是整段 wall throughput，也不声称是纯 kernel 时间。
- 稳态 decode：至少 5 秒内 scheduler running 等于目标并发、waiting=0、prompt/source 与 preemption 不变、generation 增长，采样间隔不超过 600 ms。另做窗口内 client token/native generation 对账；不能对账时只标 `observed_native_window`，不伪造 client TPOT/ITL。
- APC、MTP、H2D/D2H、graph 指标保留 per-series 前后值与增量。缺失、重启或 counter reset 保持 missing/incomplete，绝不补零。

可用 `summarize` 从原始文件重新计算，输出使用新文件名，不覆盖原 summary：

```bash
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" summarize \
  --run-dir "$RUN_DIR/decode" --concurrency 32 \
  --output "$RUN_DIR/decode/summary-rebuilt.json"
```

## 容量和首启主存预算

```bash
# TP8/DP1 静态估算：DCP1/DCP4。
"$PY" -B "$ROOT/tools/qwen38/capacity.py" \
  --tp 8 --dp 1 --dcp all --block-tokens 16 \
  --observed "$ROOT/tools/qwen38/observed.example.json" \
  --output /tmp/qwen38-tp8-dp1-capacity.json

# TP4/DP2 静态估算：DCP1/DCP2；不启动服务，也不表示 DP2 已可启动。
"$PY" -B "$ROOT/tools/qwen38/capacity.py" \
  --tp 4 --dp 2 --dcp all --block-tokens 16 \
  --observed "$ROOT/tools/qwen38/observed.example.json" \
  --output /tmp/qwen38-tp4-dp2-capacity.json
```

`16` 只是计算示例，必须替换为所选 vLLM 的实际 scheduler block size。默认目标工作集是两个 192 Ki 中期回放轮、两个 8 Ki 初始轮及输出/lookahead，另加 25% 余量并向上取 2 的幂。由此得到的首启候选是每 DP **8 GiB 逻辑 host pool**，不是 384 GiB；仍需通过实际 stride、MemAvailable、PLE、PSS 和 pinned 核查。工具只接受 TP8/DP1 的 DCP1/DCP4 和 TP4/DP2 的 DCP1/DCP2；其它 TP/DP/DCP 组合明确拒绝，`--dcp all` 只展开所选布局对应的两个 arm。

上游 GQA 公式先用 13 层、2 个 KV head、256 head dim、FP8 的全 KV head 逻辑块字节和实际 scheduler block 输入求 `host_num_blocks`，再按 rank-local 页宽 pinned。`host_pool_gib` 是每个 DP 独立逻辑池的预算，不是整机总预算；整机逻辑容量是各 DP 唯一逻辑容量之和，整机物理 pinned 则按 `tp * dp = 8` 个 worker rank 求和。

对 TP8/DP1：

- DCP1：每 rank 主 KV 为 6.5 GiB / 1 Mi 逻辑 token，整机物理 rank-sum 52 GiB；8 GiB 逻辑池对应约 4 GiB/rank、32 GiB/整机 pinned，整机物理/逻辑约 4 倍。
- DCP4：每 rank 主 KV 为 1.625 GiB / 1 Mi 逻辑 token，整机物理 rank-sum 13 GiB；8 GiB 逻辑池对应约 1 GiB/rank、8 GiB/整机 pinned，整机物理/逻辑约 1 倍。
- 若显式设 384 GiB，DCP1 会约为 192 GiB/rank、1.5 TiB/整机 pinned。工具保留该算术警示，但不把它作为建议。

对 TP4/DP2，以下都是估算而非实测：

- DCP1：每个 DP 的 1 Mi 唯一逻辑 token 对应 13 GiB 主 KV；每 rank 物理量 6.5 GiB，每 DP 四 rank 物理量 26 GiB，八 rank 整机物理量 52 GiB。设计表中的 26 GiB（每 DP 1 Mi 逻辑 token）是两个独立 DP 池合计的有效唯一逻辑主 KV，即合计 2 Mi token / 26 GiB，不能与 52 GiB 物理 rank-sum 混写。
- DCP2：每 rank 主 KV 为 3.25 GiB，每 DP 四 rank 物理量 13 GiB，八 rank 整机物理量 26 GiB；唯一逻辑量仍是每 DP 13 GiB / 1 Mi token、两 DP 合计 26 GiB / 2 Mi token。
- 每 DP 选 8 GiB 逻辑池时，DCP1 约为 4 GiB/rank、16 GiB/DP、32 GiB/整机 pinned；DCP2 按同一原生 planner 的全 head 逻辑块数和 DCP2 rank-local stride 计算，约为 2 GiB/rank、8 GiB/DP、16 GiB/整机 pinned。两者的整机唯一逻辑分配量均约为 16 GiB；TP4/DP2 不能把整机物理 pinned 减半成单 DP 数值。

报告中的 `per_rank_bytes`、`per_request_group_bytes`、`whole_machine_bytes` 是物理 rank/rank-sum；`logical_tokens_per_dp_replica` 和 `logical_allocated_bytes_per_dp_replica` 是单 DP 唯一逻辑量，`logical_tokens_whole_machine` 和 `logical_allocated_bytes_whole_machine` 是独立 DP 池合计。`main_kv_per_million_logical_tokens` 同样另列 `logical_*_per_dp_replica` 与 `logical_*_whole_machine`，避免把逻辑量读成物理量。请求预算与向下取整后的实际分配量分别记录。

报告另列复制 selector 下的 index（416 B/逻辑 token/rank）、MTP3 下 7 行 raw key ring payload、主 KV、host pinned、每请求组/每 DP/整机范围。GDN/APC checkpoints、MTP scratch、CG、PLE 实际共享/PSS、激活/NCCL、allocator、page cache 和其他 pinned 在 `observed.example.json` 中默认为 null，必须由实机规格或测量填入。原始 PLE tensor 和模型文件大小不等于实际 PSS 或不可回收 page cache。

`host_layout`、`gpu_hot` 和 `native_offload` 允许真实测量覆盖估算。完整 host layout 必须同时有 block count、逻辑 stride、rank-local stride 和实际分配字节；只有一位小数的 HMA 日志时仅 block count 是证据，不能反推精确 stride。实际分配与 `blocks × stride` 不一致会拒绝输入。`evaluate_capacity` 另外分别检查 GPU hot、native offload 实际分配、owned-process PSS、RAM/SHM 头房间、实际准入/性能和释放。任何一项缺失都不会得到 `PASS_CAPACITY_OBSERVED`。PSS 只报 rank-sum，不把共享内存的 rank-sum 当整机唯一字节；RSS 不代替 PSS，whole-machine unique 必须有独立证据。

`host_to_gpu_hot_logical_capacity_ratio` 只是池容量比，不是实测准入、扩容倍数或性能收益。首启后再以 startup block/stride、最紧 rank、实际 C32 准入、H2D 和释放回执更新账本。

## 压力池：实测计划、真实分阶段执行与独立采集

`pressure-plan` 和 `collect` 的旧入口保留，但它们本身不产生压力结果。可执行计划必须绑定同一次启动的实测容量收据；从 `pressure-capacity.example.json` 复制模板，将所有 null 换成实际值后，才能把 status 改为 `OBSERVED`。估算、缺字段、收据与计划不一致或收据 hash 改变都会被 `pressure-run` 拒绝。

```bash
CAPACITY=./manifests/startup-pressure-capacity.json
PLAN=./manifests/qwen38-dcp4-pressure-plan.json

# 下列块数和预算只是命令形式，必须换成收据中的实测值。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" pressure-plan \
  --gpu-hot-blocks-per-rank 100 --host-logical-blocks 1100 \
  --block-tokens 16 --dcp 4 --gdn-state-slots 64 --max-num-seqs 32 \
  --concurrency 4 --output-tokens 64 --revisit-output-tokens 4 \
  --capacity-evidence "$CAPACITY" --output "$PLAN"

# 默认仍是 plan-only，不调用 HTTP。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" pressure-run \
  --plan "$PLAN" --output /tmp/qwen38-pressure-execution-plan.json

# 只有 --execute 才向主线程已启动的本地 OpenAI 服务发固定请求。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" pressure-run \
  --plan "$PLAN" --execute --base-url http://127.0.0.1:18230 \
  --replay-vendor "$REPLAY_VENDOR" \
  --model qwen3.8-flash-next --output "$RUN_DIR/pressure"

# 也可通过统一 arm 入口；没有 QWEN_PRESSURE_PLAN 会拒绝执行。
RUN_DIR="$RUN_DIR" QWEN_ACCEPT_PYTHON="$PY" QWEN_REPLAY_VENDOR="$REPLAY_VENDOR" \
CASES=pressure QWEN_PRESSURE_PLAN="$PLAN" \
  "$ROOT/examples/accept_qwen38_flash_arm.sh" "$RUN_DIR" \
  http://127.0.0.1:18230 qwen3.8-flash-next

# 独立 collect 仍然只采集 metrics、不发模型请求，不能充当 pressure case。
"$PY" -B "$ROOT/tools/qwen38/acceptance.py" collect --execute \
  --base-url http://127.0.0.1:18230 --duration-seconds 300 \
  --replay-vendor "$REPLAY_VENDOR" \
  --output "$RUN_DIR/pressure-metrics"
```

计划将输出和 3-token MTP tail 计入工作集，要求每批 active working set 超过 GPU hot，cold+fill 的唯一工作集连同 revisit reserve 不超过 host，N 不超过 max_num_seqs 和 GDN 合法额度。计划数不是实测准入或性能结果。

真实 runner 每批并发 N，顺序执行：

1. `cold`：N 个唯一大 prompt/output 请求，记录首次 D2H/H2D、miss 和完整延迟。
2. `fill`：N 个不同首 token、不同 salt 的大请求，不复用 cold 前缀，用于填充和驱逐。
3. `revisit`：逐 ordinal 使用与 cold **完全相同的 prompt 和 cache_salt**，仅将输出缩短，测量驱逐后 revisit 的真实 H2D。
4. `probe`：改变首 token且使用新 salt，要求 API cached_tokens 和该阶段 APC hit delta 都为零。

总计 `3N+1` 请求。每阶段独立保存 before/after Prometheus、原始 request body、SSE、usage、return_token_ids、TTFT/TPOT/E2EL、吞吐、实际客户端并发、running/waiting/preemption、APC、MTP、graph 和 H2D/D2H/hit/miss。`plan_identity_sha256` 不包含运行时输出路径或采样参数，`input_sha256` 绑定全部 prompt hash、salt 和输出预算；另保留原始 plan 文件 hash 与 process identity。

`PASS_PRESSURE` 要求全部请求及 token/usage 对账、阶段间和最终 drain、同一 process、每阶段可归因 counter、revisit 正 H2D，以及零命中探针。前序 D2H 和 revisit miss 另列为支持证据。以下情况不得通过：

- revisit 没有正 H2D、必需 counter 缺失/reset、进程改变、engine/API token 不可归因或采集不完整：`INCOMPLETE`，退出非零。
- 请求/usage 错误、prompt/salt 不齐、未 drain、探针出现缓存命中或执行器错误：`FAIL`，退出非零。

压力结果使用 `result_table=pressure_only_not_normal_pool`，普通池结果不得并入证明压力成立。`run_manifest.py` 要求原始 pressure plan、capacity receipt、执行 plan、input manifest、summary、`3N+1` body/SSE、全局及每阶段 metrics；旧 `pressure-metrics/` collector 文件即使存在，也不能满足 pressure evidence contract。

## 八个 GPU arm 的历史静态清单

**本轮 0.2.1 只交付单机 TP8/DP1/EP8/DCP4。用户已明确取消其它 TP/DP/PP/DCP 构型的适配和验收；下面保留的八臂模板仅用于解释已有工具和历史数据，不是后续排期。** 不把配置 flag 当作 graph 或 HiSparse 已生效。

每个实际 arm 都必须由主线程另行完成启动与实际路径检查，然后复用同一服务执行对应清单。前四项是 TP8/DP1/EP8，后四项静态模板是 TP4/DP2/EP8；均固定 MTP3、APC、0.90 GPU 利用率、同一数据/seed 和正常池口径。

1. `dcp1-off`：初始化 manifest → smoke 并核 FP8/kernel/rank/graph/MTP → `prefill` → `decode` → `apc` → `agent` → 记录每 rank GPU/host 基线 → 排空与释放证据。
2. `dcp1-on`：先核原生 HiSparse stride、pool 和 pinned → 同一组 smoke/prefill/decode/APC/Agent → 正常池已有真实召回时保存 attributable H2D，但不能代替压力证据 → 用实测计划执行 cold/fill/revisit/probe，只有 revisit 正 H2D 才可通过 → 排空。
3. `dcp4-off`：先核同头分组、局部 owner、LSE、空 rank 和图 → 同一组正常池与 Agent → 记录 DCP4 容量和跨 switch 背景 → 排空。
4. `dcp4-on`：先核 DCP/HiSparse/MTP/APC 同启及实际 graph replay → 同一组正常池与 Agent → 用实测计划执行压力四阶段，取得正 H2D 的驱逐后 revisit、接受 token 与精度证据 → 功能齐全时安排一次 30 分钟稳定窗口 → 排空和完整封存。
5. `dcp1-dp2-off`：静态字段固定 TP4/DP2/EP8、DCP1、HiSparse OFF；不是已启动记录。
6. `dcp1-dp2-on`：静态字段固定 TP4/DP2/EP8、DCP1、HiSparse ON；不是 HiSparse 已生效记录。
7. `dcp2-dp2-off`：静态字段固定 TP4/DP2/EP8、DCP2、HiSparse OFF；不是 DCP2 路径已验证记录。
8. `dcp2-dp2-on`：静态字段固定 TP4/DP2/EP8、DCP2、HiSparse ON；不是组合路径已验证记录。

上述 DP2 capacity 估算、arm 白名单和 manifest 初始化仅保留为历史静态工具能力，不属于本轮适配范围或验收条件，也不表示相应构型已启动、已支持或值得推荐。

每个 arm 只有在同一制品、进程身份、输入哈希和证据合同均满足时才复用旧 case。正常池和 pressure 分表；DCP4 OFF→ON 是 Kitepond 单项对照，DCP1 OFF→DCP4 ON 是整套迁移对照，不能混写。

## 释放与证据封存

主线程停止并检查现场后，填写释放模板；工具只验证回执，不执行停服或恢复。

```bash
"$PY" -B "$ROOT/tools/qwen38/run_manifest.py" release-template \
  --output "$RUN_DIR/release-check.json"

"$PY" -B "$ROOT/tools/qwen38/run_manifest.py" seal \
  --run-dir "$RUN_DIR" --release "$RUN_DIR/release-check.json" --require-complete

"$PY" -B "$ROOT/tools/qwen38/run_manifest.py" verify \
  --run-dir "$RUN_DIR" --evidence "$RUN_DIR/evidence-manifest-r1.json"
```

释放检查要求 main 已授权停止、client 排空、Qwen GPU PID/显存清零、running/waiting/lease/pin/page 清零、 pinned 回到 idle、RAM 恢复到容差内、无 IPC orphan 和活动 JIT worker。`seal` 可产生递增 revision，不覆盖旧证据；`COMPLETE` 仅表示文件齐全和释放回执有效，不代表性能或精度通过。

主线程仍需决定：exact image/wheel/vLLM commit、实际 scheduler block size、max-num-seqs/batched tokens、capture 表、各 arm host pool 与 RAM reserves、Agent `chat_template_kwargs` 是否为空、输出 cap、压力池实测块数与是否必须独立启动，以及 30 分钟窗口所在 arm。真实 GPU 上仍须重新判定实际 D2H、revisit H2D、miss/hit、MTP 接受、graph、preemption、吞吐、TTFT/TPOT、实际 running/waiting、释放和最紧 rank 容量；代码、假服务 fixture 或计划生成都不能预证这些字段，也不表示 DCP4 已支持或压力已通过。
