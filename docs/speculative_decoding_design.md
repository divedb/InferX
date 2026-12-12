# 推测解码(Speculative Decoding / draft→verify)移植设计

调研对象:sglang **v0.5.1**(`python/sglang/srt/speculative/` + `sgl-kernel/csrc/speculative/`)。该版本只实现 **EAGLE / EAGLE3**(`NEXTN` 直接别名到 EAGLE),不含 ngram/Medusa。目标:给 InferX 加 draft→verify 的投机解码,一个 decode step 产出多个 token。

---

## 1. sglang v0.5.1 的 EAGLE 实现

### 1.1 核心循环(每个 decode step)

```
┌─ draft (draft 模型,1 层 Transformer + fc)────────────────────┐
│ 输入: batch.spec_info = {topk_p, topk_index, hidden_states}  │
│ for i in 0..spec_steps-1:                                    │
│   select_top_k_tokens → (b×topk) 输入                        │
│   draft_forward → softmax → topk_p/topk_index (步间累计分数)  │
│   (i==steps-1 不再 forward,直接收树节点)                      │
│ → score_list / token_list / parents_list                     │
└──────────────────────────────────────────────────────────────┘
                    ↓ build_tree_kernel_efficient
        全树节点按累计分数取 top(draft_token_num-1),构树:
        positions(树感知深度) / retrive_index /
        retrive_next_token / retrive_next_sibling(DFS链) /
        tree_mask(每个draft token只见祖先)
                    ↓
┌─ verify (target 模型一次 forward,ForwardMode.TARGET_VERIFY)──┐
│ input_ids = 拍平的 draft_tokens(bs×draft_token_num)          │
│ attention 用 custom_mask=tree_mask(非普通 causal)            │
│ → logits[bs×draft_token, V]                                  │
└──────────────────────────────────────────────────────────────┘
                    ↓ verify_tree_greedy / tree_speculative_sampling
        DFS 走子节点:draft token == target argmax/prob? 接受+深入
        :否 → 兄弟节点 → 都不行 → 停
        最后在 last_accepted 位置取 target 的 predict = "bonus token"
        → accept_index / accept_length / verified_id
                    ↓
   释放未接受 slot、seq_lens += accept+1、块表重写
                    ↓
┌─ forward_draft_extend_after_decode ──────────────────────────┐
│ draft 模型对"被接受的 token"跑一次 extend,                    │
│ 把它们的 KV 写进 draft 自己的 KV cache                        │
│ → 产出下一轮 draft 的 spec_info(topk_p/index/hidden)         │
└──────────────────────────────────────────────────────────────┘
```

prefill 路径:`forward_target_extend`(CaptureHiddenMode.FULL 拿全 hidden)→ `forward_draft_extend`(draft 过一遍 prompt 建 KV + 首轮 topk)→ 首轮 decode 即可用。

### 1.2 关键数据结构

```python
EagleDraftInput   # 挂在 batch.spec_info,跨 step 持久:
  topk_p, topk_index      # (b, topk) 当前叶子的分数/token
  hidden_states           # (b, H) 对应的 draft/target hidden
  verified_id             # 上轮接受的 token
  accept_length(+_cpu)    # 上轮各请求接受长度

EagleVerifyInput  # draft 阶段产物,verify 输入:
  draft_token  (bs*draft_token_num) 拍平的候选 token
  custom_mask  树掩码(FULL_MASK / QLEN_ONLY / BITPACKING)
  positions    每个 draft token 的 RoPE 位置(= seq_len + 树深)
  retrive_index/next_token/next_sibling  DFS 遍历结构
```

接受语义(`VerifyTreeGreedy` kernel,`eagle_utils.cu:271`):从根开始逐层,看首子节点的 `candidates[cur]` 是否等于 `target_predict[last_accepted]`;不等则试 `next_sibling`;全都不行就停。最后 `predicts[last_accepted] = target_predict[last_accepted]`——**额外白得一个 bonus token**,每请求每 step 产出 `accept_length+1 ∈ [1, spec_steps+1]` 个 token。采样版 `tree_speculative_sampling_target_only` 做拒绝采样,保持 target 分布不变,带 `threshold_single`/`threshold_acc` 两个门限。

### 1.3 draft 模型(`models/llama_eagle.py`)

- 结构:`fc(2H→H)` 融合 `cat(embed(token), hidden_state)` + **1 个** decoder layer(layer0 无 input_layernorm) + 共享 target 的 embed/lm_head(EAGLE3 用独立 head + `hot_token_id` 词表子集映射)。
- 输入除了 token 还要 **target 的 hidden_states**——这是跨模型的数据管道:target forward 必须暴露 pre-logits 隐状态(`CaptureHiddenMode`)。
- 自带独立 1 层 KV 池(与 target 共享 req_to_token 索引分配);每步 draft 的 topk×steps 槽位是**临时分配**(allocator `backup_state`→`restore_state` 回收)。

### 1.4 支撑机制清单

| 部件 | 位置 | 作用 |
|---|---|---|
| `build_tree_efficient` | sgl-kernel CUDA | top-score 节点→树掩码/DFS 链/positions |
| `VerifyTreeGreedy` | sgl-kernel CUDA | DFS 接受遍历 + bonus token |
| `tree_speculative_sampling_target_only` | sgl-kernel CUDA | 采样模式拒绝采样 |
| `assign_req_to_token_pool` | triton | 块表槽位写入/接受后重写 |
| `assign_draft_cache_locs` | triton | draft 临时槽位布局 |
| `select_top_k_tokens` | triton/torch | 每步 topk 展开与累计分数 |
| `FastTopK` | torch | 每步 topk_p/topk_index |
| Multi-step draft backend | `layers/attention/*MultiStepDraftBackend` | draft 步间注意力元数据(每步一个 backend 实例) |
| `EAGLEDraftCudaGraphRunner` / `...Extend...` | speculative/ | draft decode + draft extend 的专用 cuda graph |
| `CaptureHiddenMode` | forward_batch_info | target 输出 hidden_states 的开关 |

### 1.5 调度器集成与约束

- `TpModelWorker::forward_batch_speculative_generation(batch)`:`extend` 走 target+draft extend;`decode` 走 draft→verify→draft_extend_after_decode,返回 `num_accepted_tokens` 累计到 `avg_spec_accept_length`(可观测性指标)。
- 硬性约束:topk==1 时 `draft_tokens = steps+1`(链退化);默认 `(5,4,8)` = steps/topk/draft_tokens;`decode_mem_cache_buf_multiplier` 预留 draft KV 余量;开启 spec 时**禁用 overlap 调度和 mixed chunk**,`max_running_requests` 压到 48;混合 prefill/decode 的 DP attention 组不允许。

---

## 2. InferX 现状与差距

### 2.1 已有基础

| 需要 | InferX 现有 | 差距 |
|---|---|---|
| 每 step 多 token 产出 | `UpdateFromOutput` 只处理单 token `sample.token_ids` | 需要按 `accept_length+1` 循环 AppendOutput + check_finished(多块表/多个 token 进输出泵) |
| 树掩码 attention | `MaskSpec` 只有 `kSlidingWindow`/causal;`BeginStep` 元数据 Builder | 需要 `kTreeMask` 新掩码种类,flashinfer custom_mask 通道或自研 mask 应用 |
| 每 token 显式槽位 | 块表按逻辑位置组织 | verify 的"槽位≠位置"需要 `out_cache_loc` 显式写路径(`assign_req_to_token_pool` 等价物) |
| draft KV | `KvBlockPool`/`CacheManager` 分层 | draft 是 1 层模型,一个独立的浅 `KvBlockPool`(或干脆 scratch pool)即可 |
| hidden_states 输出 | model forward 只回 logits | 加 `CaptureHiddenMode` 等价:返回残差流张量 |
| draft 模型 | `models/` 只有 qwen3/llama/qwen3_moe | 新增 `Qwen3Eagle`(fc + 1 层 + 共享 embed/head);权重需要外部 EAGLE head(HF 上已有社区版,如 AngelSlim/Qwen3 系列) |
| multi-token 采样 | `Sampler::Sample` 返回 `SampledTokens`(单 token) | verify 批要带 `accept_index`→token 序列;需要新的 spec 结果通道或扩展 SampledTokens |
| draft/verify 图 | `ModelRunner::CaptureGraphs` decode-only | draft 的 steps-1 次前向可以各自 capture(形状固定),但要为 draft 单独建图集 |
| `reserve` 语义 | `Reserve` "never shrinks",按 token 数增长 | 拒绝路径不需物理回收(见 3.3),但请求级 `num_computed` 要能按 accept 回退 |
| 指标 | `Scheduler::stats` 有 prefix 命中等 | 加 `spec_accept_length/count` → `avg_spec_accept_length` |

### 2.2 结构性差异(可简化的点)

1. **InferX 没有 ScheduleBatch/forward_mode 概念**——verify 批就是一个"每请求带 N 个 token + 树掩码"的扩展批,天然落在现有 `ScheduledRequest{request_id, chunk}` 扩展语义上;不需要 sglang 的三套 forward_mode(EXTEND/TARGET_VERIFY/DRAFT_EXTEND),调度器把"verify chunk"当普通 chunk 发给 runner,由 runner/worker 层识别 spec 批。
2. **draft 临时槽位**在 InferX 中不需要 backup/restore 的 allocator 体操——验证用的槽位走"显式 slot 列表"挂在 batch 上即可,用完整体释放;draft 模型自己的 KV 池是独立浅池。
3. **单进程 TP**:sglang 的 DP-attention/draft TP group 复杂度都不存在;draft 与 target 共用同一 worker 线程顺序发射即可。
4. **重叠调度本来就没有**,sglang 为之禁用 overlap 的约束在 InferX 不存在。
5. **grammar/penalizer**:InferX 无 grammar——verify 阶段的 vocab_mask/grammar DFS 整段可以跳过。

### 2.3 关键语义对齐

- **bonus token**:即使全部草稿被拒,verify 仍从 last_accepted 位置采到 target 的正确 token——每步至少前进 1。这正是推测解码"永不更差"的保证,必须保留。
- **草稿 KV 槽位按"显式 slot"而非"逻辑位置"**:树里兄弟节点共享同一逻辑位置(同深度),不能按 position→block 映射;要像 sglang 那样给 verify 批每个 token 一个独立物理槽位,接受后按 DFS 接受序重排块表。InferX 的块表本身就是位置→槽位的可写映射,等价机制直接成立。
- **Chain drafting(topk=1)是合法退化**:sglang 自己也强制 `topk==1 → draft_tokens=steps+1`。此时"树"是一条链,**tree_mask 退化为普通 causal mask**——这是 P0 的最大捷径(见 §3.2)。

---

## 3. 移植设计

### 3.1 新增模块

```
include/inferx/speculative/spec_types.h       # DraftInput/VerifyInput/VerifyOutput 结构
src/speculative/draft_model.{h,cc}            # Qwen3Eagle(fc+1层+共享embed/head)
src/speculative/tree_builder.{h,cc}           # build_tree/select_top_k/accept walk(CPU或CUDA小kernel)
src/speculative/spec_worker.{h,cc}            # 编排 draft→verify→draft_extend,挂在 ModelRunner 旁
src/engine/model_runner.cc                    # +hidden_states 输出通道 + verify 批发射分支
include/inferx/engine/request.h               # spec_info per-request 持久态
```

权重:`--speculative-draft-model-path` 指向 HF EAGLE head checkpoint(config.json + safetensors:`fc`、`layers.0.*`、可选 `hot_token_id`/`lm_head`);`--speculative-num-steps/topk/num-draft-tokens` 三个参数,`--speculative-algorithm {none,eagle}`。

### 3.2 P0:链式投机(topk=1)——先拿 70% 收益

**核心洞察**:`topk=1` 时整棵树是一条链,tree_mask 就是普通 causal——**现有 attention/extend 路径原样可用**,不需要树掩码、不需要 DFS、不需要 sibling 遍历。这是 sglang 自己也显式支持的退化(`speculative_num_draft_tokens = steps+1`)。

流程:

1. **draft**:draft 模型跑 `steps` 次,每次 argmax 取 1 token → `draft_chain[steps]`;draft KV 在 1 层 scratch 池累积;
2. **verify**:把 `draft_chain` 当普通 extend chunk 发 target(`ScheduledRequest.chunk = steps`),走现有 attention——一次 forward 得 `steps` 个位置的 logits;
3. **accept**(CPU 或一个小 kernel):扫 `target_argmax[i] == draft_chain[i]` 第一个失配点 `k` → 接受 `k` 个草稿 + 第 `k` 位置的 target token(bonus);
4. **回写**:`num_computed += accept_len`;`AppendOutput` 循环 accept_len+1 次(逐 token check_finished/流式 delta);未接受位置的块**不回收**——逻辑上 `num_computed` 截断即可,物理槽位下次写同名位置自然覆盖(InferX 块表按位置索引,废 KV 不会误读);
5. **draft 状态修正**:draft 模型对 accept_len 个被接受 token 跑一次小 extend 更新其 KV(等价 `forward_draft_extend_after_decode`,链式下就是普通 extend)。

P0 的改动面:draft 模型文件 + hidden_states 通道 + `SpeculativeStep` 编排 + `UpdateFromOutput` 的循环接受 + 少量槽位管理。**不动**调度器核心、不动 attention kernel、不动图捕获。

### 3.3 P1:树形投机(topk>1)

1. `MaskSpec` 加 `kTree`;`StepContext`/`BatchDesc` 带 `tree_mask` 指针(位图打包或 bool 数组);flash-dense kernel 读掩码 OR flashinfer `custom_mask` 通道。
2. `build_tree_kernel_efficient` 移植(sgl-kernel 的 ~200 行 CUDA,逻辑直接 C++ 化);`VerifyTreeGreedy` 同理(~50 行);`tree_speculative_sampling` 采样版可以先用 greedy(采样模式退化为按 target 分布重采)。
3. verify 批槽位:`BatchDesc` 带显式 `out_cache_loc`(每个输入 token 的物理块槽),metadata builder 写 `kv_indices` 时用它而不再按 position 推导;接受后 `assign_req_to_token_pool` 按 DFS 序重写块表(这就是 sglang `verify` 尾部的 remap 逻辑)。
4. `_draft_preprocess` 的 topk×steps 槽位管理:给 draft 池配 scratch 区,步间复用。

### 3.4 P2:打磨

- draft decode + draft extend 的 cuda graph(形状固定,直接复用 `OwnedGraphExec` 机制);
- `hot_token_id` 词表映射(EAGLE 低资源模型的 lm_head 子集);
- 采样路径的拒绝采样 kernel;
- `avg_spec_accept_length` 指标上报;
- 与 `--cuda-graphs`、backpressure(突发多 token → `max_pending_tokens` 语义不变)、chunked prefill(spec 只影响 decode 步)共存验证;
- PD 场景下 spec 与 HiCache 的兼容(draft KV 是否随迁移——sglang 会迁 draft 池,InferX 可 P3 再说)。

### 3.5 分阶段实施

| 阶段 | 内容 | 验证 |
|---|---|---|
| **P0** | `Qwen3Eagle` draft 模型(共享 embed/head)+ `CaptureHiddenMode` + 链式 draft/verify/accept + `UpdateFromOutput` 多 token + draft-after-decode extend | 单测:accept walk 边界(全拒/全接/EOS 中截断);端到端:同 prompt 下 spec on/off 输出**逐字一致**,加速比上报 |
| **P1** | `kTree` 掩码 + 树构建 kernel + DFS 接受 + `out_cache_loc` 显式槽位 + topk>1 | 接受长度分布、`steps×topk` 参数扫描 |
| **P2** | draft cuda graphs + 采样拒绝采样 + hot_token_id + 指标 | spec on/off 一致性 + 吞吐对比 |
| **P3** | ngram/无头替代(若无 EAGLE 权重);与 HiCache/PD 联调 | — |

### 3.6 风险与注意点

1. **weights 依赖**:EAGLE 需要训练过的 head——Qwen3-0.6B 在 HF 上有社区 EAGLE(如 `AngelSlim/Qwen3-0.6B_eagle` 一类);没有官方权重时,**P0 也可以用 ngram/自投机代替**(prompt 内 suffix 匹配,零权重、实现更简单)——sglang 0.5.1 没有但 vLLM/后续 sglang 有,作为备选写入备选方案。
2. **正确性红线**:spec decode 的输出必须与纯 target 解码**完全一致**(greedy 下位级一致)——验证手段就是 on/off 逐 token diff,不能靠抽查。
3. **draft KV 与 target KV 的脱节**:draft 的 KV 池是自己的浅池,块表/槽位不能复用 target 的索引语义——单独维护,但分配策略沿用 `KvBlockPool`。
4. **`num_computed` 回退的会计**:接受长度决定 `num_computed` 增长,PublishComputed 只认"水位以下"的满块——草稿路径上不要让 publish 抢跑(只在 verify 落定后 publish,`UpdateFromOutput` 里天然有序)。
5. **draft 模型的捕获安全**:draft forward 次数多、形状小,是最值得 graph 化的部分;但 P0 先 eager 跑通,graph 是 P2 的纯优化。
6. **`hidden_states` 管道**:target forward 需要把最终隐状态(进 lm_head 之前)暴露给 runner——InferX 的 `Forward` 返回 logits,要加一个可选的 hidden_states 返回通道(不改变默认开销,只在 spec 开启时启用)。
7. **accept 后 draft 模型的增量修正**:每步 verify 后必须给 draft 喂"被接受的 token"以修正其 KV(`forward_draft_extend_after_decode`),漏了这步会让下一轮草稿质量暴跌。

## 4. 参考源码(sglang v0.5.1)

- `python/sglang/srt/speculative/eagle_worker.py` — `forward_batch_speculative_generation` 编排、draft/verify/draft-extend 三段
- `python/sglang/srt/speculative/eagle_utils.py` — `EagleDraftInput`/`EagleVerifyInput.verify`、槽位管理 triton kernels、grammar DFS
- `python/sglang/srt/speculative/build_eagle_tree.py` — 树构建入口(FULL_MASK/QLEN_ONLY 模式)
- `sgl-kernel/csrc/speculative/eagle_utils.cu` — `build_tree_efficient` + `VerifyTreeGreedy`
- `sgl-kernel/csrc/speculative/speculative_sampling.cu` — 拒绝采样 kernel
- `python/sglang/srt/models/llama_eagle.py` — EAGLE draft 模型定义(fc+1层+共享 embed/head)
- `python/sglang/srt/server_args.py:172-179, 610-680, 2468-2491` — 参数语义与 auto-choose 默认
- `python/sglang/srt/managers/scheduler.py:333-340, 1744-1770` — 调度器集成
