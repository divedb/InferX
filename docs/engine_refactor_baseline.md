# InferX 重构基线 · Step 0

2026-12-12 在 WSL 上完成[重构计划](engine_refactor_plan.md)的首次测量。后续步骤可复用以下命令。基线只记录当前行为，性能数字不作为固定通过阈值。

## 构建与测试

- 起点为 `1568ab03f60b35ec57aa6c14f1978584000accbb`。构建包含工作区已有的 parallel_config.h、scheduler_config.h、server_config.h、server_config.cc 和 completion_service.h 修改。这五个文件未纳入基线提交。测量时 `git diff HEAD -- include src | sha256sum` 为 `6123d285ed3534800bd4d71c1184689eae1f1724a1a53b766b8b34064bc91b45`。
- CMake 3.28.3，Ninja，Release，CUDA 12.8，sm_89，CUDA、tokenizers、tests 均启用。按计划文末配置环境，WSL 运行 CLI 时另加 `/usr/lib/wsl/lib`。
- 重新构建成功。CTest 注册 56 项，选取相关 10 项，10 项全部通过，耗时 29.93 秒。未运行其余 46 项。单独重复取消测试 20 次全部通过。
- HTTP 测试需要允许监听 127.0.0.1，端口 18091–18093、18095–18096。受限环境下曾出现 `Operation not permitted`，导致 http_server_test 超时和 serve_app_test 就绪失败。开放回环监听后通过。GPU 也需具备设备访问权限。

```sh
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/lib/wsl/lib"
ninja -C build -j6
ctest --test-dir build -N
ctest --test-dir build --timeout 90 --output-on-failure --no-tests=error \
  -R '^(command_queue|output_processor|engine_loop|stream_detokenizer|tokenizer_pool|encode_awaiter|engine_core|http_server|serve_app|completion_service)_test$'
build/tests/server/inferx_completion_service_test --gtest_filter='*Cancellation*' --gtest_repeat=20
```

| 基线用例 | 后续需保持或明确调整的行为 |
|---|---|
| 文本与聊天 JSON | 检查模型、对象类型、内容、角色、结束原因和用量。动态字段校验 ID 前缀与正时间戳 |
| 文本与聊天 SSE | 依次解析增量、结束、可选用量和唯一的 [DONE]。同一响应内 ID、时间戳保持一致 |
| 非法参数与限流 | 占满唯一名额后，非法 top_k 仍先返回 JSON 400，合法流式请求返回 JSON 503。释放名额后可再次请求 |
| 无引擎装配 | 三个推理路由返回 404，模型和分词路由可用 |
| 编码恢复前取消 | 暂停编码完成回调，先取消再恢复。当前仍提交并发出 Started，随后转发取消。Step 1 改为跳过提交时同步修改此断言 |
| 首批输出后取消 | 假后端独立控制首批和终态。取消传到后端，终态前仍占名额，收到 kAborted 后释放，输出计数为 2 |

测试入口见 [HTTP](../tests/server/http_server_test.cc) 和 基线的 `tests/server/completion_service_test.cc`（现已迁移到[生成测试](../tests/unit/engine/engine_generation_test.cc)）。假后端记录的是会话层对取消的转发，真实 EngineCore 的 hook 缺失仍留给 Step 1。

## GPU 与 HTTP 实测

GPU 为 NVIDIA GeForce RTX 4080 SUPER，设备 0。使用本地 Qwen3-0.6B，model.safetensors 的 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。单客户端串行请求，预热 1 次，测量 5 次。固定 prompt 为 `Explain how a compiler works in detail.`，temperature 为 0，忽略 EOS，每次生成 64 tokens。

| 次序 | 客户端首个非空文本增量（ms） | 到 [DONE]（ms） | 输出 tokens |
|---|---:|---:|---:|
| 1 | 352.30 | 352.63 | 64 |
| 2 | 350.33 | 350.64 | 64 |
| 3 | 354.78 | 355.19 | 64 |
| 4 | 335.92 | 336.22 | 64 |
| 5 | 330.91 | 331.32 | 64 |

- **首个文本增量延迟中位数为 350.33 ms**。从客户端开始发出请求计时。首个非空增量与结束帧非常接近，需独立排查分批和缓冲行为。该指标无法直接反映 GPU 首 token 计算耗时。
- **端到端吞吐为 185.40 输出 tokens/s**，按 320 除以五次请求用时之和计算。
- **整卡显存采样峰值为 10,817 MiB**。nvidia-smi 每 50 ms 采样，覆盖五次请求。设备有其他进程，结果包含其显存占用。比较时需控制背景负载。

### 断连观察

单独发起 256 tokens 请求，在第一个非空增量后关闭连接。按单调时钟采样，用独立服务日志里已 admitted 且未 finished 的 ID 数估算引擎活跃数，再查询 /metrics 的 server.inflight。两个读数顺序采集。WSL 墙钟出现过回跳，因此不使用日志时间戳推算耗时。

| 断连后（ms） | 引擎活跃请求 | HTTP 在途请求 |
|---:|---:|---:|
| 0 | 1 | 1 |
| 52 | 1 | 1 |
| 265 | 1 | 1 |
| 1004 | 0 | 0 |
| 3027 | 0 | 0 |

265 ms 时仍在执行，1004 ms 时已结束。现有日志没有结束原因，无法区分自然结束与取消，也不能据此断言 KV 已回收。

### 复现

从仓库根目录运行。每次使用新的日志和空闲端口，避免其他流量干扰 ID 计数。第一个终端启动服务，第二个终端按下方命令运行[探针](../benchmarks/engine_refactor_baseline.py)。结束后在服务终端按 Ctrl+C，确认排空退出。

```sh
INFERX_VLOG=1 build/apps/inferx serve --model models/Qwen3-0.6B \
  --host 127.0.0.1 --port 18947 --max-num-seqs 2 \
  --max-num-batched-tokens 512 --kv-cache-memory-bytes 268435456 \
  --ignore-eos >build/step0-server.log 2>&1
```

```sh
curl -fsS http://127.0.0.1:18947/health
python3 benchmarks/engine_refactor_baseline.py build/step0-server.log
```
