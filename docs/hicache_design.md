# HiCache 移植设计：GPU KV → 主机内存二级缓存

调研对象：sglang **v0.5.1**(`python/sglang/srt/mem_cache/` 与 `managers/cache_controller.py`)，目标是给 InferX 增加 KV 层级缓存：显存块被驱逐时不丢弃，备份到 pinned host 内存；前缀再次命中时加载回显存，避免重算 prefill。

---

## 1. sglang v0.5.1 HiCache 架构

### 1.1 三级存储

```
L1  GPU KV pool      (token_to_kv_pool，唯一计算级)
L2  pinned host pool (mem_pool_host，容量 = device_size * hicache_ratio 或 hicache_size)
L3  storage backend  (可选:file / mooncake / nixl / hf3fs)
```

KV 只能"向下备份、向上加载",L1↔L2 由 `HiCacheController` 的专用 CUDA stream 异步搬运，L2↔L3 由独立线程经后端 API 搬运。调度线程永远只触碰元数据（radix 树节点、索引、引用计数），拷贝本身全部异步。

### 1.2 HiRadixCache:radix 树作为唯一目录

`HiRadixCache(RadixCache)` 的 `TreeNode` 同时挂三个位置描述符：

```python
node.value        # 设备 token→kv 索引;None 表示该节点已"下到 host"
node.host_value   # host 索引;None 表示 host 上无副本
node.hash_value   # 每页一个链式 hash,作为 L3 storage key
node.evicted      # value is None
node.backuped     # host_value is not None
node.loading      # load-back 进行中
node.lock_ref     # 引用锁(防驱逐)
node.host_ref_counter
```

三级驱逐语义(`evict` / `evict_host`):

- **设备驱逐**(LRU 叶子）:已 backuped → `_evict_backuped`（只释放设备索引，节点保留 host_value 留在树里）；未 backuped 且 `write_policy=="write_back"` → 先 `write_backup` 再驱逐；否则 `_evict_regular`（删节点，KV 彻底丢失）。
- **host 驱逐**：只驱逐 host 侧 backuped 的节点（释放 host 槽位）。
- 命中 `match_prefix` 返回四元组：`(device_indices, last_device_node, last_host_node, host_hit_length)` —— 沿树向上走时，evicted 节点段的长度累计为 `host_hit_length`。

### 1.3 HiCacheController：异步 IO 引擎

两个常驻线程 + 两条专用 stream(`cache_controller.py`):

```
write_queue (PriorityQueue)
  → write_thread on write_stream
  → backup_from_device_all_layer()      # 一次拷全部层
  → ack_write_queue                     # node_id 回执
load_queue (PriorityQueue)
  → load_thread on load_stream          # 由 load_cache_event 门控
  → 合并队列中所有 op → 逐层 H2D
  → 每层拷完 layer_done_counter.increment()
  → ack_load_queue
```

`CacheOperation` 携带 `(host_indices, device_indices, node_ids, priority)`，支持 merge（同批多个 op 拼成一次传输）。IO backend 两种：

- `kernel`:sglang-kernel 的 gather/scatter kernel(`transfer_kv_per_layer` / `transfer_kv_all_layer`)，索引数组上传 GPU,kernel 内做指针查找——一次 launch 搬完一层所有散落块。
- `direct`:host 侧先排序索引，逐块 `cudaMemcpy`（仅支持 `layer_first` 布局）。

### 1.4 HostKVCache：主机池

`MHATokenToKVPoolHost` 一块 pinned 大张量，两种布局：

```python
layer_first: (2, layer_num, size, head_num, head_dim)   # 逐层连续 → 逐层 GPU IO
page_first:  (2, size, layer_num, head_num, head_dim)   # 整 token 连续 → 零拷贝 storage IO
```

每槽位状态机（`mem_state` 数组，IntEnum):`IDLE → RESERVED(alloc) → PROTECTED(protect_write/protect_load) → SYNCED(complete_io) → BACKUP(update_backup/update_prefetch)`。只有 `BACKUP` 态槽位允许被 host 驱逐，`is_synced` 是设备驱逐放行条件。

### 1.5 逐层加载与计算重叠（HiCache 的招牌机制）

`LayerDoneCounter`:3 对轮换的 producer/consumer 计数器（overlap 调度下最多 3 个 batch 在途）。

- 调度器为新 batch 调 `ready_to_load_host_cache()`：记下 `next_producer()` 索引挂到 batch(`hicache_consumer_index`)，置 `load_cache_event` 放行 load 线程。
- load 线程合并待加载 op 后逐层拷贝，每完成一层 `counter.increment()`。
- 计算侧：`memory_pool.get_key_buffer(layer_id)` 开头 `layer_transfer_counter.wait_until(layer_id)` —— attention backend 取第 i 层 KV 视图时阻塞到第 i 层 H2D 完成。
- 效果：prefill 计算第 i-1 层时，第 i 层的 KV 正在 H2D 流水线上——**加载与计算按层重叠**，长前缀命中的请求几乎不被 stall。

### 1.6 L3 storage(0.5.1 已带）

- **key**：每页一个链式 hash(`get_hash_str(page_tokens, prev_hash)`)，与设备/host 的 page 对齐方式无关。
- **prefetch**(`prefetch_from_storage`)：请求入队时按 fill_ids 逐页探测 `exists()`；命中长度 < `prefetch_threshold`(默认 256 token）则放弃；命中则预分配 host 槽位，`prefetch_thread` 批量 `batch_get` 写入 host。`prefetch_capacity_limit = 0.8*(host_size-device_size)` 限流。
- **调度门控**:`check_prefetch_progress(req.rid)` 未完成时跳过该请求的组批（不是阻塞）。
- **backup**:host 侧已 SYNCED 的节点经 `write_backup_storage` → `backup_thread` → `batch_set`;`ack_backup_queue` 回执。
- **TP 同步**:prefetch/backup 的完成度用 gloo `all_reduce(MIN)` 对齐，各 rank 对 radix 树做一致更新（`check_revoked_prefetch` / `check_backup_progress` / `writing_check` 都是这个模式）。

### 1.7 写策略

| 策略 | 触发点 | 说明 |
|---|---|---|
| `write_through` | `inc_hit_count` 且 `hit_count>=1` | 第一次被命中即备份（几乎等于全量备份） |
| `write_through_selective` | `hit_count>=3`（默认） | 只为被反复命中的前缀付 D2H 成本 |
| `write_back` | 设备驱逐时 | `evict()` 内 `writing_check(write_back=True)` **阻塞**等 ack，再 `_evict_backuped` |

加载阈值 `load_back_threshold=10` token：命中太短不值得搬。

### 1.8 调度器集成点（scheduler.py)

```
请求入队   _prefetch_kvcache()          # L3 prefetch
每轮调度   check_hicache_events()       # 收 write/load/backup/revoke 回执
组批前     check_prefetch_progress()    # 未完成 prefetch 的请求跳过
组批内     add_one_req → init_load_back()  # host 命中 → controller.load,等效并入 prefix_indices
批建立后   ready_to_load_host_cache() → batch.hicache_consumer_index
step 前   tp_worker.set_hicache_consumer() # 选定 LayerDoneCounter 的 consumer 槽位
每步结束   cache_finished_req / cache_unfinished_req → insert 进 radix 树
```

---

## 2. InferX 现状与结构差异

### 2.1 现有组件对应关系

| sglang v0.5.1 | InferX | 差异 |
|---|---|---|
| `RadixCache` 树节点 | `KvBlockPool::index_`(`BlockKey→BlockId` 平面哈希索引） | **核心差异**：树存前缀路径，InferX 存逐块哈希链 |
| `TreeNode.host_value` | 无 | 需新增 host 侧索引 |
| `MHATokenToKVPoolHost`(pinned,layer_first) | `KvBlockPool` 设备池恰好也是 **layer-major**(`[num_layers][num_blocks+1][block_size*bytes_per_token]`) | 布局天然对齐，逐层拷贝可行 |
| `HiCacheController` + write/load 线程 | 无；`DeviceRuntime` 已有 `AllocatePinnedHost`/`CopyAsync`/`RecordEvent`/`WaitEvent` | 原语齐全，缺控制器 |
| `LayerDoneCounter` host 条件变量 | 模型 forward 是 host 顺序 issue(`qwen3_model.cc:35` 逐层 `layers_[i].Forward`) | 可改用更轻的 per-layer `cudaEvent` + `WaitEvent`，不阻塞 host |
| `get_hash_str` 链式页 hash → storage key | `BlockHash`(SHA256，已含 salt+group 链） | **直接可当 L3 key 用** |
| `cache_finished/unfinished_req` → insert | `UpdateFromOutput` → `PublishComputed` | 挂点明确 |
| `evict()`(LRU 叶子） | `AllocateBlock` → `LruPopFront` → `Reclaim` | 挂点明确但语义不同（同步路径） |
| `match_prefix` 返回 host_hit | `AdoptPrefix` → `FindAgreedHit`（多 group 协商） | host 命中需嵌入协商逻辑 |
| `check_hicache_events` | `EngineLoop::DrainCommands` / `Scheduler::Schedule` 开头 | 加 drain 点即可 |
| TP all_reduce(MIN) 同步 | InferX TP 是单进程多 rank，调度器单实例 | **天然不需要跨进程同步**——比 sglang 简单 |

### 2.2 块哈希索引 vs radix 树的关键语义差

sglang 的 evicted 节点是"树路径上的一段";InferX 的缓存项是独立的 `(BlockKey → 位置)`。映射到 InferX:

- "节点下到 host" ⇔ `BlockKey` 的绑定从 device `BlockId` 改成 host 槽位 id(host 索引条目）;
- `match_prefix` 沿树找最长前缀 ⇔ `FindLongestCacheHit` 沿 hash 链逐块 `LookupCached` —— 链上第 k 块可以是"在 device"或"在 host"两种来源，协商逻辑不变，只是命中向量带位置来源；
- "host_hit 段整体 load_back" ⇔ 命中向量的 host 段一次性分配 device 块 + 排队 H2D。**InferX 更细**:hash 链允许 device/host 交错命中（sglang 树里 evicted 段必在末尾）——实际上 sglang 也只能加载连续 evicted 后缀；InferX 若逐块标记，交错时只需把 host 命中的块逐个搬回，语义反而更简单（每块独立）。

### 2.3 不可复用 sglang 的点

- radix 树的 host_hit 段是"连续 evicted 后缀"才成批；InferX 无此约束，按块处理；
- sglang 的 `lock_ref`/`host_ref_counter` 挂树节点；InferX 用 `KvBlockPool` 的 ref_cnt + host 槽位状态机；
- `LayerDoneCounter` 条件变量模型：InferX 的 forward issue 发生在 runner 线程，`cudaStreamWaitEvent` 逐层门控更便宜（host 不阻塞）。

---

## 3. 移植设计

### 3.1 新增组件

```
include/inferx/cache/host_kv_pool.h      src/cache/host_kv_pool.cc
include/inferx/cache/hicache_controller.h src/cache/hicache_controller.cc
src/ops/attention/ 或 src/engine/ 内接线
```

**`HostKvBlockPool`**（类比 `MHATokenToKVPoolHost`，只保留 layer_first 一种布局）:

- `Create(num_layers, num_blocks, block_size, CacheComponent)` → `AllocatePinnedHost` 一块 `[num_layers][num_blocks][block_bytes]`(null 块同样保留第 0 槽，索引体系对齐设备池）;
- `Alloc(n) → vector<HostBlockId>` / `Free` / `EvictLru(n)` —— 独立 LRU + free 栈（结构和 `KvBlockPool` 相同，可抽公共模板或直接复制精简版）;
- 每槽 `HostSlotState{Idle, Reserved, Protected, Synced, Backup}` 状态机，语义照抄 sglang;
- `BlockPtr(layer, host_block)` → `void*` 供拷贝。

**`HiCacheController`**（类比同名类，去掉 storage 部分起步）:

- 成员：`write_stream_`、`load_stream_`(cudaStreamNonBlocking)、两个 IO 线程、`ack` 队列、停止事件；
- `Write(device_block_ids) → host_block_ids`：分配 host 槽 → `protect_write` → 入队；write 线程在 write_stream_ 上执行**逐层 gather 拷贝**（见 3.3)→ `complete_io` → `ack_write_queue`;
- `Load(host_block_ids) → device_block_ids`：分配 device 块（经 `KvBlockPool::AllocateBlocks`)→ `protect_load` → 入队；load 线程**逐层**在 load_stream_ 上拷，每层末尾 `RecordEvent(layer_event[l])`;
- 回执语义：write ack = 槽位 SYNCED（可被驱逐放行）;load ack = host 槽位可降为 BACKUP、设备块可正式发布。

### 3.2 逐层拷贝的实现选择

每个（层， 块）对的负载是 `block_size * bytes_per_token` 连续字节，源/目的各自按块索引散布。两档：

1. **`io_backend="memcpy"`（对应 sglang `direct`)**:load 线程逐层循环 `CopyAsync(dst, src, block_bytes)`，每块一次调用。块小（16 token × ~4KB ≈ 64KB）时调用开销可接受，实现只需现有 `DeviceRuntime`。
2. **`io_backend="kernel"`（对应 sglang `kernel`)**：一个 gather kernel，参数 `(src_base, dst_base, src_ids[], dst_ids[], block_bytes, n)`，每个 block 一个 warp/CTA 拷一块。吞吐更好，是 P1/P2 优化。

建议先 memcpy 落地，profile 后决定要不要 kernel。

### 3.3 索引与生命周期改造（核心改动）

`KvBlockPool::index_` 的值类型需要能表达三个位置。方案：**不改 index 值类型**，而是在 `Record`/`CacheManager` 层引入 `HostBinding`,index 只绑设备块——host 命中信息放在新的 `HostIndex: BlockKey → {HostBlockId, state}`。理由：index 的值语义（"可 AcquireBlock 的设备块"）不被污染，`LookupCached` 仍只返回 device 块；host 命中走单独的 `LookupHost`。

由此数据流：

**写穿路径（默认策略 write_through_all,P0)**
1. `PublishComputed` 成功后，对新发布的 `(BlockKey, BlockId)` 调 `controller.Write({block})`；
2. write 线程逐层 D2H → ack;
3. drain 点（见 3.4）收 ack → `HostIndex[key] = {host_block, Backup}`；设备块保持原状（release 时照旧进 LRU);
4. `Reclaim` 驱逐设备块时：若 `HostIndex` 有该 key 的 Backup 条目 → 直接 `Reclaim`(index 项清除，host 项存活）；无 → 同现行为（KV 真丢）。

**host 命中路径（load-back)**
1. `FindAgreedHit` 外层新增 host 探测：`CacheManager::AdoptPrefix` 内部对每个 hash 先 `LookupCached`(device）后 `LookupHost`(host);host 命中的块记入 `adoption.host_blocks`（新字段，与 `group_block_ids` 平行）;
2. 分配 device 块装载这些 host 块：`controller.Load(host_block_ids) → device_block_ids`,device 块直接装填进 `group_block_ids` 对应槽位（对调度器透明——表上就是普通块）;
3. **P0 简化**：请求照常入 running，但 `SchedulerOutput` 携带 `pending_load: {events}`;`ModelRunner::RunStep` 在首个 kernel 前 `WaitEvent(compute_stream, load_done_event)` —— 请求等价于"等全部层搬完才计算",host 线程零阻塞；
4. **P1 升级（逐层重叠）**:`SchedulerOutput` 携带每层 `DeviceEvent` 数组，`AttentionRuntime::BeginStep`/`BeginAttentionStep` 把第 i 层的 wait 挂在 step context；模型 forward 在层 i 的 attention 前由 runtime 注入 `WaitEvent(stream_, layer_event[i])`。等价于 sglang LayerDoneCounter，但用 event 实现零 host 停顿。

**write_back 策略（P2)**
`Reclaim` 不能同步等 D2H。改为**延迟回收**：待驱逐的 cached 块先内部 pin(ledger 加一个 `pending_writeback` 位），控制器接管：写完成前块不进 free queue;ack 到达的 drain 点才 `FreePushBack`。`AllocateBlock` 发现 free 空但 pending 非空时照旧返回 ResourceExhausted → 上层走 preempt——语义与 sglang `writing_check(write_back=True)` 阻塞等价，只是 InferX 把等待转嫁成调度失败+抢占，引擎线程不 spin。

**host 池满**:`controller.Write` 分配失败 → `HostIndex` LRU 驱逐 Backup 态项 → 重试一次；仍失败则放弃该块备份（P0 可只记 metric)。

### 3.4 回执 drain 点

对应 `check_hicache_events`:`Scheduler::Schedule` 开头加 `cache_controller->DrainAcks()`（单线程、每步一次）:

- write ack → 完成 `HostIndex` 项（Synced→Backup)，解放 write 期占的 host pin;
- load ack → 降 host 槽位到 Backup（允许 host 驱逐）;
- write_back 延迟回收的块此时 `FreePushBack`。

### 3.5 配置项

`SchedulerConfig` / `AttentionConfig` / `inferx serve` CLI:

```
--host-kv-cache-bytes <N>        或 --hicache-ratio <f>(host = ratio * device pool bytes)
--hicache-write-policy {write_through, write_through_selective, write_back}
--hicache-io-backend {memcpy, kernel}
--hicache-load-threshold <tokens>   (默认 ~10,对齐 sglang load_back_threshold)
```

host 池为 0 时整个路径零开销（`HiCacheController` 不创建）。

### 3.6 与现有机制的交互

- **抢占（preempt)**：被抢请求 `Release` → 设备块回 LRU → 走正常写穿/驱逐路径。host 命中对恢复的请求同样生效（`AdoptPrefix` 用 `AllTokenIds` 重放含输出 token 的链，命中自动延长）。
- **CUDA graphs**:load-back 只发生在 prefill/录取路径，decode 图重放不受影响；`WaitEvent` 在 capture 中也是合法的跨流依赖，但 P0/P1 都不在 decode 路径上挂 wait。
- **多 group（hybrid)**：现有规则"计划含 recurrent group 时 adoption 恒 0"不变；HiCache 只作用于 token-wise group。
- **TP**：每个 rank 自己的 `KvBlockPool` + `HostKvBlockPool` + IO 线程，D2H/H2D 完全 rank 本地；调度决策（哪些 key 在 host）各 rank 一致因为 hash 链输入一致。**不需要 sglang 的 gloo all_reduce**——这是 InferX 架构的简化点。P0 可先限制 TP 关闭 hicache，后续放开。
- **窗口/块 roll-off**:host 命中段若整个落在窗口组的 sink 之外，`group_block_ids` 照样用 `kNullBlockId` 前导——load-back 只搬真实需要的段即可（已实现语义，照用）。

### 3.7 分阶段实施

| 阶段 | 内容 | 对应 sglang 组件 | 验证 |
|---|---|---|---|
| **P0** | `HostKvBlockPool` + `HiCacheController`(memcpy)+ `HostIndex` + write-through-all + **批量** load-back(WaitEvent 一次） | host pool + direct io + 目录 | 单测：publish→evict→adopt 命中 host→输出一致；端到端：A prompt 跑两遍，第二遍 TTFT 降 |
| **P1** | 逐层重叠 load(per-layer event)+ `load_threshold` + `write_through_selective`(hit_count) | LayerDoneCounter 等价 | 长前缀（≥4K token）命中时 TTFT 接近纯计算 |
| **P2** | `write_back`（延迟回收）+ host LRU 驱逐 + kernel io backend | write_back path | host 池压满压力测试 |
| **P3** | L3 文件后端（可选）:`BlockHash` 直接做 storage key，预取挂 `AdoptPrefix` 前的 admission 钩子；`prefetch_threshold` 门控 | hicache_storage.py + prefetch | 重启/长冷启动场景 |

### 3.8 风险与注意点

1. **`Reclaim` 同步语义**:P0 用 write-through 避开；选 write_back 必须做延迟回收，不能直接抄 sglang 的阻塞等待（InferX 调度线程内 spin 会饿死整个引擎）。
2. **host 命中可能藏在链中段**:sglang 只能加载连续 evicted 后缀，InferX 逐块自由。要决定策略：只对"前缀前段全是 host 命中"成批加载（对齐 sglang，实现最简单），交错命中（D,H,D,H）时 P0 可以只搬前导连续 host 段、其余按 miss 重算。
3. **load 与并发写同一块**:host 槽位 `Protected` 态禁止被驱逐/覆写——照搬状态机约束即可。
4. **pinned 内存成本**:host 池 = 每 token `2*kv_heads*head_dim*2B*num_layers`,Qwen3-0.6B 约 229KB/块（16 token)；host 10GB ≈ 4.4 万块 ≈ 70 万 token。对 0.25 显存配额的小池，host:device 比 4:1 已经能显著扩大有效前缀容量。
5. **一致性**:device 块在 LRU 里的 LRU 序与 HostIndex 项的 LRU 序独立维护——同一 key 两个位置的冷热度可能不同，这是允许的（sglang 树节点同样两处独立计龄）。
6. **`engine_loop` 的 `HasSchedulableWork`**:host-hit 请求如果在等待 load 期间占 running 槽位，P0 的 WaitEvent 方案不占 host 等待，无需改；若将来引入 prefetch 门控态，要把它纳入可调度判定（类比 `check_prefetch_progress` 跳过逻辑）。

---

## 4. 与 sglang 行为差异的显式取舍

| sglang 行为 | InferX 取舍 | 原因 |
|---|---|---|
| radix 树前缀目录 | 保留 block-hash 索引 + 平行 HostIndex | 不推倒现有 CacheManager；语义等价且更细粒度 |
| LayerDoneCounter host 条件变量 | per-layer `cudaEvent` + `cudaStreamWaitEvent` | forward issue 本就在 host；零 host 阻塞、capture-safe |
| `io_backend` direct/kernel | memcpy → kernel 渐进 | direct 等同逐块 memcpy；先求正确 |
| TP gloo 同步 | 不需要 | 单进程调度器，元数据唯一权威 |
| `write_back` 阻塞等 ack | 延迟回收 + preempt 兜底 | 调度线程不可阻塞 |
| L3 storage 后端族 | P3 只做 file 后端 | BlockHash 已是内容寻址 key,file 足够覆盖冷启动 |

## 参考源码（sglang v0.5.1)

- `python/sglang/srt/mem_cache/hiradix_cache.py` — 树 + 驱逐 + load_back + prefetch
- `python/sglang/srt/managers/cache_controller.py` — IO 线程、LayerDoneCounter、storage prefetch/backup
- `python/sglang/srt/mem_cache/memory_pool_host.py` — host 池布局与槽位状态机
- `python/sglang/srt/mem_cache/memory_pool.py:340-365` — `get_*_buffer` 的 `wait_until(layer)` 挂点
- `python/sglang/srt/managers/scheduler.py:587-655, 1269-1280, 1549, 1654` — 调度器集成
- `python/sglang/srt/managers/schedule_policy.py:495-525` — `add_one_req` 的 `init_load_back` 内联点
