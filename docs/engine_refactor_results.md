# Engine 重构回归报告 · Step 10

## 构建和测试范围

在 `856f193` 上加入本步示例和测试，保留工作区原有的四处配置修改。
按[计划中的验证命令](engine_refactor_plan.md#验证命令)在空目录 `build/step10`
构建 Release，启用 CUDA 12.8、sm_89 和全部测试。复用本机 GoogleTest 源码
（`-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$PWD/build/_deps/googletest-src"`），
Cargo 使用离线缓存。使用 WSL 的 GPU 驱动和本机回环端口，按顺序运行测试。

```sh
ninja -C build/step10 -j12
ctest --test-dir build/step10 -V --no-tests=error
ctest --test-dir build/step10 -R '^engine_example_test$' --repeat until-fail:20
build/step10/examples/cpp/inferx_engine_example models/Qwen3-0.6B "Explain how a compiler works in detail."
```

[Step 0](engine_refactor_baseline.md) 注册 56 项，原先仅运行了 10 项，全部通过。
对比两版 `ctest -N`，55 个名字保留，移除 `completion_service_test`，新增
`engine_generation_test`、`engine_embedding_test`、`engine_test`、
`session_types_test`、`engine_example_test`，共 60 项。原先选跑的 9 个保留项
以及迁移后的生成测试均通过。

[独立示例](../examples/cpp/main.cc)直接使用 [Engine](../include/inferx/engine/engine.h)。
链接命令中没有 `inferx_server`。CPU 测试用相同的[流消费代码](../examples/cpp/generate.h)
检查文本输出、开始前的输入错误和执行器故障，连续通过 20 次。真实模型运行产生了
非空文本并正常退出。当前模型后端仍缺少 embedding 向量输出。

## 全量结果

首次运行 55/60 通过。最后一次运行 56/60 通过，耗时 58.64 秒。两次均执行全部注册项。
`comm_test` 中的 `CommCudaTest.NcclSingleRankUsesBfloat16AndCopiesGatherOutput`
因未安装 NCCL 跳过。下表中的段错误会提前结束对应测试进程。

为区分历史问题，在独立目录导出 `879f609`，使用同一工具链、第三方依赖和模型构建
旧版 CLI 及五个失败目标。这个对照使用已提交源码，Step 0 原始工作区另有未提交改动。
未修改测试阈值、过滤失败用例或更改模型实现。

| 测试 | 现象和对照 |
|---|---|
| `attention_selector_test` | 两版均段错误。flash_dense 声明支持 kUniformDecode，测试预期选择失败，断言失败后仍访问空的 rejected[0]。 |
| `device_config_test` | 两版均接受编号 128。测试沿用 127 上限，校验代码使用 Device::kMaxOrdinal，值为 256。 |
| `describe_params_test` | 两版均在构造 Hkv=2、TP=4 的 fixture 时被整除校验拒绝，未执行到 KV 复制断言。 |
| `fused_moe_parity_test` | 主机循环与参考值、设备路径与主机循环存在超出容差的差异。另做五轮交替测试，两版各失败 3 次，误差位置会变。 |
| `tensor_parallel_test` | 单卡双 rank 的 Loopback 测试出现 FlashInfer RMSNorm invalid argument。当前版首次失败，最终全量通过。另做五轮交替测试，当前版失败 1 次，旧版通过 5 次。旧版随后单独复跑时也出现相同 RMSNorm 错误。 |

## Qwen3-0.6B 性能和断连

RTX 4080 SUPER 上核对权重 SHA-256 与[基线](engine_refactor_baseline.md#复现)一致。
使用相同的[探针](../benchmarks/engine_refactor_baseline.py)、端口和启动参数。
每次新启服务并单独记录日志。单客户端串行，预热 1 次，测量 5 次，每次 64 tokens，
temperature 为 0，忽略 EOS。每轮依次运行当前版、旧版和临时关闭解码器复用的当前版。
表中每格按轮次排列。首增量取客户端收到第一个非空 SSE 文本的中位数，吞吐为
320 除以五次请求耗时之和。显存为每 50 ms 采样的整卡峰值。

| 版本 | 首增量 ms | 输出 tokens/s | 整卡 MiB |
|---|---|---|---|
| Step 0 原始记录 | 350.33 | 185.40 | 10,817 |
| 旧版重测 | 402.05 / 376.66 / 361.98 | 167.50 / 171.99 / 180.71 | 12,538 / 12,047 / 11,985 |
| 当前版 | 492.85 / 416.05 / 359.24 | 153.74 / 178.33 / 202.73 | 12,731 / 12,303 / 12,188 |
| 当前版关闭复用 | 431.82 / 383.70 / 377.36 | 147.93 / 171.42 / 170.04 | 12,143 / 12,188 / 12,050 |

**首增量与吞吐。** 当前版三轮中位数分别为 416.05 ms 和 178.33 tokens/s。
与旧版重测的范围有重叠。原始首增量仅一次记录，且受解码器加载影响，不能据此推断
GPU 首 token 时间或稳定的速度变化。旧版重测的整卡峰值也高于原始记录。
本次启动前整卡用量为 1,789–1,914 MiB，原始记录缺少同口径空闲值，无法将差值归因于引擎。

**解码器复用。** 四个 HTTP IO 线程只预热了一次。当前版每轮最后两个请求的首增量
为 4.4–6.9 ms，旧版为 330.5–366.1 ms。`8fd3f3a` 将每线程解码器从弱引用改为
由池持有。对照程序仅把 `TokenizerPool::DecodeTokenizerForCurrentThread()` 的函数体
替换为 `return decode_factory_();`，单独编译并重新链接临时 CLI。同一位置的延迟
回到 342.8–460.3 ms，表明复用消除了重复加载。生产代码保持原样。

**断连。** 每轮另发 256 tokens 请求，在首个非空增量后断开。旧版三轮在 250 ms 时
引擎活跃数和 HTTP 在途数仍为 1，到 1,000–1,003 ms 采样才均为 0。当前版三轮均记录
`engine aborted request 7` 和随后的 finished，50–51 ms 采样时两项均为 0。
关闭解码器复用后也保持这一结果。`232435c` 将流取消接通调度器，`e08c7f7`
让 HTTP 在收到终态后释放准入槽。采样给出观察上界，无法单独确定 KV 页释放的精确时间。
