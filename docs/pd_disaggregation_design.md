# PD 分离(Prefill/Decode Disaggregation)移植设计

> 本文是 PD 设计提案。下文 GenerateRequest 指旧版提交参数。实现提案时需从 GenerationInput 经 SessionResources::Submit 传入 Request，当前 API 尚无这些 PD 字段。现行接口见 [Engine](../include/inferx/engine/engine.h) 和[请求生命周期](request_lifecycle.md)。

调研对象:sglang **v0.5.1**(`python/sglang/srt/disaggregation/` + `managers/` 集成点)。目标:让 InferX 的两个进程实例分别承担 prefill 与 decode 角色,prefill 算完 prompt 后把 KV 直接搬进 decode 实例的显存池,消除 prefill 对 decode 的调度干扰。

---

## 1. sglang v0.5.1 PD 架构

### 1.1 拓扑与请求路由

```
client → mini_lb(或 sgl-router)
         ├─ POST prefill_server/generate    (请求体注入 bootstrap_host/port/room)
         └─ POST decode_server/generate     (同一请求体)
```

- LB 给请求注入三个字段:`bootstrap_host`(prefill 主机)、`bootstrap_port`(prefill 的 bootstrap 服务端口)、`bootstrap_room`(随机 63-bit 相关 id),然后把**同一请求发给两边**。两侧各自独立调度,用 room 把彼此的握手对上。
- 客户端可见响应 = **decode 实例的响应**;prefill 的响应只有 `input_token_logprobs` 被 LB 合并进 decode 响应(return_logprob 时)。
- 实例注册:`POST /register` 到 LB(`PDRegistryRequest{mode, registry_url, bootstrap_port}`),prefill 必须带 bootstrap_port。

### 1.2 握手与发现(bootstrap)

- prefill 实例跑 `CommonKVBootstrapServer`(HTTP,`--disaggregation-bootstrap-port`)。启动时每个 TP rank 的 `KVManager` `PUT /route` 注册 `{rank_ip, rank_port(zmq PULL), engine_rank, tp_size, dp_size}`;`/route?engine_rank=-1&target_dp_group=-1` 返回 `{prefill_tp_size, prefill_dp_size}`。
- decode 侧每请求创建 `KVReceiver`:`GET /route` 拿到目标 prefill rank 的 zmq 端点 → 向其 PUSH 两类消息:
  - **一次**:`KVArgsRegisterInfo`(agent_name、传输引擎元数据、**decode 侧 KV 池每层基址 dst_kv_ptrs**、aux 基址、gpu_id)——prefill 侧据此做远端内存注册;
  - **每 room**:`TransferInfo{room, endpoint, dst_port, agent_name, dst_kv_indices, dst_aux_index, required_dst_info_num}` —— decode 预分配的**目标块索引**交给 prefill。
- room 收齐 `required_dst_info_num` 份 TransferInfo → 该 room `WaitingForInput`。

### 1.3 Prefill 侧生命周期(`prefill.py`)

```
SubmitCommand → disagg_prefill_bootstrap_queue   (建 KVSender,max_new_tokens=1)
              → pop_bootstrapped → WaitingForInput → waiting_queue
              → 正常 prefill(可 chunked,逐 chunk send_kv_chunk,页对齐前缀)
              → 末 chunk:set_buf(first token+logprobs+hidden) → send(last_chunk)
              → disagg_prefill_inflight_queue (poll → Success → cache_finished_req
                + FINISH_LENGTH(0) + stream_output)
```

关键点:

- **`max_new_tokens=1`**:prefill 实例只产出第一个 token;
- **逐 chunk 发 KV**:chunked prefill 时每算完一段就 `send_kv_chunk`(末尾非整页部分推迟到下一段)——**传输与后续 chunk 计算重叠**,不是算完才传;
- **MetadataBuffers**:固定槽位池(`ReqToMetadataIdxAllocator` 分配 `metadata_buffer_index`),携带首 token、logprobs、hidden_states(投机解码用);
- transfer 期间 KV 保持占用(树上锁),`Success` 才 `cache_finished_req` 解锁——**未确认前不能释放**。

### 1.4 Decode 侧生命周期(`decode.py`)

```
SubmitCommand → disagg_decode_prealloc_queue   (建 KVReceiver,握手)
              → pop_preallocated:
                  内存核算(_allocatable_tokens,含 num_reserved_decode_tokens 余量
                  + 最坏单请求空间保证)
                  → _pre_alloc(req_pool_idx + len(prompt) 个 kv 块)
                  → kv_receiver.init(dst_page_indices, aux_index)   # 目标索引交给 prefill
              → disagg_decode_transfer_queue  (poll → 收齐所有 chunk notif + aux)
              → waiting_queue
              → get_new_prebuilt_batch:
                  prepare_for_prebuilt_extend  # 假 EXTEND:只填元数据,不跑 forward
                  process_prebuilt_extend      # output_ids=[首token],并入 running
              → 纯 decode
```

关键点:

- **decode 实例用 `ChunkCache`**(scheduler.py:584-590)——无 radix 前缀复用,每个请求的 KV 都是外部搬来的,天然不复用;
- `DecodeReqToTokenPool` = `size + pre_alloc_size`:prealloc/transfer 中的请求吃独立槽位,不挤占 running 上限;
- **内存核算有安全余量**:`num_reserved_decode_tokens * (running + transfer + waiting)` + "全部 retract 时单请求跑完 max_new_tokens 的空间";
- **decode 侧 retract 走 host offload**:`offload_kv_cache` 把 KV 拷到 CPU(`kv_cache_cpu`),`retracted_queue` 排队,`load_kv_cache` 搬回——**和 HiCache 是同一条 D2H/H2D 通路**;
- `max_new_tokens==1` 的请求 transfer 完成即终结(不再进 decode)。

### 1.5 传输机制(NIXL backend,`nixl/conn.py`)

- `KVArgs`:`kv_data_ptrs[]`(每层一个基址)、`kv_item_lens[]`(每 token 字节)、`page_size`、aux(MetadataBuffers)基址——**传输协议以"每层基址 + token 索引"描述**,块管理细节不外泄;
- `send_kvcache`:`group_concurrent_contiguous(src_idx, dst_idx)` 合并连续区段 → 每层 × 每区段一对 `(src_ptr+idx*item, dst_ptr+idx*item, len*item)` → 一次 `WRITE` xfer,notif `"room_kv_{chunk_id}_{is_last}"`;
- aux:`DRAM→DRAM` 一次 xfer,notif `"room_aux"`;
- decode 端 `TransferStatus`:`received_kvs` 集合 + `num_kvs_expected`(last chunk 标记)+ `received_aux`,齐则 done;
- **推模式**:prefill `WRITE` 主动写进 decode 显存(RDMA put),decode 只收 notif。

### 1.6 TP/PP 与故障

- TP:每 rank 一个 KVManager/engine_rank;`poll_and_all_reduce(MIN)` 用 gloo 对齐各 rank 的 poll 结果,保证对队列的一致增删;非 MLA 模型要求 **P/D 两侧 TP 相同**(decode rank N ↔ prefill rank N 直连)。
- PP(仅 prefill 侧支持):bootstrapped/transferred rid 沿 stage 逐级传播取交集,最后 stage 达成释放共识再回传 rank0。
- 故障:sender/receiver `poll()=Failed` → `prepare_abort` → 流式输出错误;decode 侧有 heartbeat 探活 prefill(`SGLANG_DISAGGREGATION_HEARTBEAT_*`);握手/传输都有超时 env。

### 1.7 事件循环分派

`scheduler.py:2580`:`DisaggregationMode` 选 `event_loop_{normal,overlap}_disagg_{prefill,decode}`,disagg 队列的 poll 逻辑完全挂在专用事件循环里——**PD 是 scheduler 层的分叉,模型/forward 层零改动**(decode 侧 fake extend 连 forward 都不跑)。

---

## 2. InferX 现状与差异

### 2.1 已有基础

| sglang 组件 | InferX 对应物 | 状态 |
|---|---|---|
| `KVBootstrapServer`(/route) | drogon HTTP server(serve_app) | 可加 `/pd/route` 路由 |
| zmq 控制通道 | 无;drogon 或直接 TCP | 用 drogon POST 即可,无需新依赖 |
| `KVArgs` 每层基址 | `KvBlockPool`:单分配 layer-major `[L][B+1][block_bytes]`,`LayerCache(l)` 拿层基址 | **几何完全对齐** |
| `MetadataBuffers` | 无;需要一个小 aux 槽位池 | 新建,内容只要 `{first_token_id, logprobs?}` |
| `kv_to_page_indices` | 天然 `BlockId` 列表(块=页) | 直接 |
| `group_concurrent_contiguous` | 无;`(src,dst)` 索引对合并连续区段,~30 行 | 新写 |
| 传输引擎(NIXL/Mooncake) | 无 | P0 用 CUDA IPC + `cudaMemcpyPeerAsync` 或 mock;P2 再上 NIXL(dlopen,对齐 NCCL 模式) |
| `poll_and_all_reduce`(TP) | InferX TP 单进程、调度器独一份 | **不需要** |
| `process_disagg_*` 队列 | `EngineLoop` 的 DrainCommands/Schedule/UpdateFromOutput 挂点 | 加三个 poll 点 |
| `prepare_for_prebuilt_extend` | 不需要 fake batch——把 `num_computed_tokens` 设好直接进 running | **更简单**(见 3.3) |
| `offload_kv_cache`(retract) | 无;可复用 HiCache 的 host 通路 | P2 协同 |
| mini_lb / sgl-router | 无 | 写 `inferx pdlb` 子命令(drogon 转发器) |

### 2.2 结构性差异

1. **InferX 的 scheduler 没有"假 extend batch"概念,也不需要**:sglang 的 prebuilt extend 是因为它的 ScheduleBatch 必须过一次 forward 建元数据。InferX 的请求状态机是"num_computed_tokens 即真相"——把 `num_computed=prompt_len`、`output=[t0]`、块表已填充的请求直接塞进 running,下一个 step 自然 decode,**runner 完全无感知**。
2. **prefix index**:sglang decode 侧用 ChunkCache(不复用)。InferX 可选两条路:(a) decode 实例关 prefix caching;(b) 照常 publish——块里是真 KV,hash 链对 prompt 重建,PublishComputed 语义成立。**建议 (b)**,几乎没有额外代码。
3. **辅助数据**:InferX 无投机解码,hidden_states 不传;logprobs P2 再说。aux 槽位只做 `{output_id:int32}`(+ 预留空间)。
4. **客户端响应**:InferX prefill 实例的 HTTP 会话正常完成(返回首个 token),只需把 finish 延迟到 transfer ack 之后。

### 2.3 不可复用的部分

- `poll_and_all_reduce` / gloo 组:InferX 无跨进程调度共识问题(TP 同进程);
- sglang 的 PP stage 传播协议:InferX 无 PP;
- mooncake 的 thread-pool slice 队列:与传输引擎绑定,P2 选型时再定;
- `DecodeReqToTokenPool` 的 size+pre_alloc 分离:InferX 没有 req_pool_idx 概念,块池本身就够,只加"reserved decode tokens"核算即可。

---

## 3. 移植设计

### 3.1 新增模块

```
include/inferx/pd/kv_transfer.h      src/pd/kv_transfer.cc     # KVManager/KVSender/KVReceiver/KVBootstrapServer 抽象 + shm/ipc/mock 实现
include/inferx/pd/metadata_buffers.h src/pd/metadata_buffers.cc# aux 槽位池(首 token/logprobs)
include/inferx/pd/queues.h           (也可直接放 engine_loop.h) # Bootstrap/Inflight/Prealloc/Transfer 四队列
src/server/serve_app.{h,cc}                                     # /pd/route + /register 端点 + disagg flags
tools/pdlb 或 src/server/pdlb.cc                                 # 转发 LB 子命令
```

**`KVManager`**(每实例一个,PREFILL 或 DECODE 模式):持有 kv_args(本池每层基址、块字节、aux 基址)、远端 peer 表、notif 接收线程。

**`KVSender`**(每请求):`init(num_blocks, aux_index)` / `send(block_ids)` / `poll()` → `KVPoll{Bootstrapping,WaitingForInput,Transferring,Success,Failed}`。

**`KVReceiver`**(每请求):`init(dst_block_ids, aux_index)`(把目标索引 POST 给 prefill)/ `poll()`。

**`KVBootstrapServer`**:prefill 实例上的 `/pd/route` PUT/GET 路由 + `/pd/transfer_init` POST(接收 TransferInfo)——全部走现有 drogon 栈,挂在独立端口。

### 3.2 传输后端选型(P0 → P2)

| 后端 | 机制 | 阶段 |
|---|---|---|
| `mock` | 立即 Success | P0,单测队列/状态机 |
| `ipc` | `cudaIpcGetMemHandle` 注册池,decode 握手时把 handle+ptr 传过来;prefill `cudaMemcpyPeerAsync`(或同卡 `cudaMemcpyAsync` D2D)在 transfer stream 上,event→control 消息 | **P0 主路径**,单机零依赖 |
| `nixl` | dlopen libnixl,协议照抄 sglang | P2,跨机 RDMA |

`ipc` 后端的推模式实现:prefill `send_kv_chunk` 时在 `transfer_stream_` 上按(层 × 连续区段)发 peer memcpy,末尾 `RecordEvent`;一个小线程 `cudaEventSynchronize` 后向 decode 的 `/pd/notify` POST `room_kv_chunkid_last`。decode 收 notif 计数,逻辑与 NIXL 版一致。

### 3.3 Prefill 侧改动(EngineLoop/Scheduler)

1. `SubmitCommand`/`GenerateRequest` 增 `bootstrap_host/port/room` 字段;`/v1/completions`、`/v1/chat/completions` 解析时透传(mode=null 时忽略)。
2. mode=prefill:
   - `SubmitToScheduler` 改投 `BootstrapQueue`:建 `KVSender`,`Request` 记 `bootstrap_room`;
   - DrainCommands 阶段 `PollBootstrap()`:sender.poll → `WaitingForInput` → `sender.init(num_blocks)` → `scheduler_->AddRequest`;
   - `UpdateFromOutput`:`sequence_complete` 且 `disagg_mode==prefill` → 正常发首 token delta;写 `MetadataBuffers[idx] = token`;`sender.send(prompt_block_ids)`;request 进 `inflight_` map(**不 release**);
   - `PollInflight()`:Success → `Cache().Release` + `SetFinished(kPrefilled)`;Failed → abort + stream error;
   - chunked prefill(P1):每 chunk 完成即 send 页对齐前缀,`end -= end % block_size`。
3. `Scheduler::Schedule` 零改动(请求照常排队)。

### 3.4 Decode 侧改动

1. mode=decode:`SubmitToScheduler` 改投 `PreallocQueue`:建 `KVReceiver`;DrainCommands 阶段:
   - `PollPrealloc()`:receiver.poll → `WaitingForInput` → 核算(`allocatable = NumFreeBlocks - reserved_tokens*(running+transfer)` + 单请求兜底)→ `Cache().Reserve(id, {0, prompt_len})` 拿到块表 → `receiver.init(block_ids, aux_idx)` → `TransferQueue`;
   - `PollTransfer()`:Success → 读 aux 首 token → `request.AppendOutput(t0)`、`SetNumComputedTokens(prompt_len)` → 进 `waiting_`;
2. `Scheduler::Schedule` 的 admission 循环要认"远程已算"的请求:加一个 `Request::remote_prefilled_` 标志——`clip_chunk` 起点用 `num_computed_tokens`(而非 adoption),即 `remaining = NumTokens() - num_computed_tokens`(对传输请求 = 1)。其余不变;`AdoptPrefix` 照常跑(命中是赚到)。
3. `UpdateFromOutput` 零改动:请求就是普通 decode 请求。
4. retract:沿用现有 preempt 路径(Release → 重 AdoptPrefix/重算)。**注意:decode 侧被抢后重算 prompt 也正确**(KV 从未本地算过但 tokens 已知);P2 再接 HiCache 的 host offload 走 sglang 同款的低成本 retract。

### 3.5 KV 布局对齐与校验

- 两侧必须同模型、同 `block_size`、同 per-layer `CacheComponent`(bytes_per_token)。握手时在 `TransferInfo`/`KVArgsRegisterInfo` 里带 `{num_layers, block_size, bytes_per_token_per_layer[], num_kv_heads, head_dim}`,双方 `assert` 一致,不等则 `KVPoll::Failed`。
- 推模式地址计算:`dst_ptr = dst_layer_base[l] + dst_block*block_bytes`(逐层逐区段),与 HiCache 的 host pool 拷贝同一个 gather 代码路径——**两个功能共享一个 `TransferKvGather` 工具**。
- Aux:`MetadataBuffers` 槽位池大小 = `max_num_seqs`;槽内 `int32 output_id` + 预留(logprobs/hidden P2)。

### 3.6 与 HiCache 的协同

两份调研(见 `docs/hicache_design.md`)的复用点:

- decode retract 的 CPU offload = HiCache 的 D2H/H2D 通路;
- host pool 还可以做 decode 侧的"预取暂存"(transfer 落地前先进 host 也行,但 sglang 没这么做,不建议);
- `HiCacheController` 的 write/load 线程模型可以直接容纳 `ipc` 传输线程(加一条 peer 方向即可)。

### 3.7 配置与 CLI

```
inferx serve --disaggregation-mode {null,prefill,decode}
             --disaggregation-transfer-backend {mock,ipc,nixl}
             --disaggregation-bootstrap-port <N>     # prefill 侧 /route 端口
             --disaggregation-num-reserved-decode-tokens <N>
             --pdlb-url <url>                        # 可选,启动时向 LB /register
```

LB:`inferx pdlb --prefill http://P:30000 --decode http://D:30001 --port 8000`(drogon 转发 + bootstrap 字段注入 + logprob 合并;照抄 mini_lb 语义)。

### 3.8 分阶段实施

| 阶段 | 内容 | 验证 |
|---|---|---|
| **P0** | `GenerateRequest` 增字段;四队列;`mock` 后端(立即 Success);prefill 强制首 token;decode 假 extend;单进程双实例手工注入 bootstrap 字段 | 单测:队列状态机;端到端:prefill+decode 两个 inferx serve 实例 + 手工 curl,decode 直接续生成 |
| **P1** | `ipc` 真实传输(cudaIpc + peer memcpy);逐 chunk 发 KV 与计算重叠;reserved-token 核算;`inferx pdlb` | 两实例 0.6B 端到端输出与单实例逐字一致;TTFT/TPOT 对比 |
| **P2** | `nixl`(dlopen);logprobs aux;decode retract 接 HiCache;心跳/超时 | 跨机(或同机两卡)RDMA 压测 |
| **P3** | TP>1 rank 映射(P/D 同 TP 约束);路由层 kv_events;spec-decode hidden states | 多 rank 一致性 |

### 3.9 风险与注意点

1. **未确认不释放**:prefill KV 在 inflight 期间被占用;若 decode 失联,prefill 需要超时+强制释放(照搬 `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`/`WAITING_TIMEOUT` 语义)。
2. **decode 内存核算不能只数 free**:sglang 的 `_allocatable_tokens` 预留 `num_reserved_decode_tokens * (running+transfer+waiting)` + 最坏单请求余量——InferX 照抄这套公式,不然高峰期 running 批被 prealloc 饿死。
3. **逐 chunk 传输的正确性**:末页不满不能发;InferX `clip_chunk` 已经裁到块边界,天然对齐(`scheduler.cc:39-44`)。
4. **同卡双实例的显存压力**:P0 单机验证时两个进程各占 `gpu-memory-utilization` 配额即可(现有 flag)。
5. **CUDA IPC 的池注册时机**:池在 `AttentionRuntime::Create` 一次 `cudaMalloc`——注册 ipc handle 要在 pool 建好且不再变之后做;`KvBlockPool` 永不扩容,安全。
6. **请求优先级**:transfer 队列里的请求不占 running 名额但占 KV;`HasSchedulableWork` 要把三类队列的 pending poll 算作"有工作",否则引擎空转睡眠延迟握手(§5.6 加过同类判定)。
7. **decode 实例不要开 HiCache 写穿**到 host 的重复路径(如果两个功能同时开):transfer 来的 KV 已经"外部持久化"过一次,无需再备份——加一个策略开关。
8. **meta 一致性**:两侧 `num_layers`/`block_size`/`component` 不一致直接失败,不要静默错传(错传会把 KV 写进错误偏移,后果是乱码输出而非 crash——最难排查的一类 bug,所以握手校验必须前置)。

---

## 4. 参考源码(sglang v0.5.1)

- `python/sglang/srt/disaggregation/prefill.py` — BootstrapQueue + 事件循环 + `send_kv_chunk`
- `python/sglang/srt/disaggregation/decode.py` — PreallocQueue/TransferQueue/DecodeReqToTokenPool + retract offload
- `python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py` — fake prebuilt extend
- `python/sglang/srt/disaggregation/base/conn.py` — `KVSender`/`KVReceiver`/`KVArgs`/`KVPoll` 抽象
- `python/sglang/srt/disaggregation/common/conn.py` — bootstrap server + receiver 握手
- `python/sglang/srt/disaggregation/nixl/conn.py` — NIXL 传输与 notif 协议
- `python/sglang/srt/disaggregation/mini_lb.py` — LB 请求扇出与响应合并
- `python/sglang/srt/managers/scheduler.py:499-769, 1258-1300, 2580-2600` — 调度器集成与事件循环分派
- `docs/advanced_features/pd_disaggregation.md` — 官方使用文档
