# InferX Serving Stack Design — Drogon HTTP Frontend over the InferX Engine

Status: **Proposed design (implementation-ready). Not yet implemented.**

This document specifies the OpenAI-compatible HTTP inference server for InferX:
a Drogon-based transport and request-management frontend layered over the
existing single-threaded inference engine (`Scheduler` + `ModelRunner` +
`Worker`). It is grounded in the current tree (2026-10-25): every component
marked *existing* was verified against the sources cited; every component
marked *proposed* is new and specified here in enough detail to implement
without further architectural decisions.

Architectural references: **vLLM (V1)** for the frontend/engine-core split,
continuous-batching request lifecycle, and incremental detokenization;
**TensorRT-LLM** for the executor-style thread-safe submit/abort entry points
and event-based result delivery. Neither is copied blindly; §1.4 records what
is adopted and what is deliberately rejected.

---

## Table of contents

1. [Overview and scope](#1-overview-and-scope)
2. [Existing foundation](#2-existing-foundation)
3. [Overall architecture](#3-overall-architecture)
4. [Drogon integration design](#4-drogon-integration-design)
5. [Component design and C++ APIs](#5-component-design-and-c-apis)
6. [Complete execution flow](#6-complete-execution-flow)
7. [Concurrency and resource management](#7-concurrency-and-resource-management)
8. [Cancellation and graceful shutdown](#8-cancellation-and-graceful-shutdown)
9. [Error handling and status mapping](#9-error-handling-and-status-mapping)
10. [Design rationale and alternatives](#10-design-rationale-and-alternatives)
11. [Build system and file layout](#11-build-system-and-file-layout)
12. [Testing strategy](#12-testing-strategy)
13. [Appendix: diagram index](#13-appendix-diagram-index)

---

## 1. Overview and scope

### 1.1 What is being built

`inferx serve` (declared today as a CLI stub over an empty `RunServe`) becomes
a production HTTP server that:

- serves **OpenAI-compatible** `POST /v1/chat/completions`,
  `POST /v1/completions`, `GET /v1/models`, plus `GET /health` and
  `GET /metrics`;
- supports **non-streaming** and **SSE streaming** responses;
- drives the existing InferX engine (continuous batching, chunked prefill,
  prefix caching, preemption) through a dedicated **engine thread**;
- detokenizes incrementally on the frontend, detects stop strings, enforces
  per-request timeouts, propagates client disconnects as engine aborts, and
  shuts down gracefully;
- keeps all Drogon/trantor types inside `src/server/http/` so the rest of the
  server (and the entire engine) remains framework-free and unit-testable.

### 1.2 Goals

1. **Simplicity first.** Every component has one responsibility and a
   documented reason to exist. No speculative interfaces.
2. **Performance.** HTTP handling never blocks engine execution and vice
   versa; token-to-socket latency is bounded by a lock-free-ish handoff (one
   mutex per session, short critical sections).
3. **Asynchronous execution.** Drogon event loops stay non-blocking; engine
   work runs on its own thread; tokenization runs on a worker pool; C++20
   coroutines are used where they remove code, not where they hide blocking.
4. **Clear ownership.** §7.2 lists every object with its owning thread and
   lifetime; cancellation and shutdown have no use-after-free windows.

### 1.3 Non-goals (explicitly out of scope for this design)

- **Multi-process engine core** (vLLM V1's separate `EngineCore` process with
  ZeroMQ). Single process, single engine thread. Rationale in §10.2.
- **Data parallelism / multiple engine replicas** behind one HTTP frontend.
  `ServeConfig` carries one engine; TP>1 in-process is supported through
  `ModelRunner::CreateGroup`, external worker spawning (`RunWorker`) is not
  wired up.
- **Batch endpoints** (`/v1/files`, `/v1/batches`), **LoRA serving**, **speculative
  decoding** in the server path, **WebSocket** transport, **TLS termination**
  (Drogon supports `addListener(..., useSSL=true)`; exposure is deferred), and
  **Prometheus text format** for `/metrics` (JSON now; the counters it needs
  already exist in `SchedulerStats`).
- **A second HTTP stack.** Drogon is the only HTTP framework: routing,
  connection management, event loops, and chunked encoding are Drogon's; we
  implement no parser, router, or connection manager.

### 1.4 What is adopted from vLLM and TensorRT-LLM

| Pattern | Source | Adopted? | Where in this design |
|---|---|---|---|
| Frontend / engine-core split, engine owns a private thread, submits/aborts cross a thread-safe boundary | vLLM V1 (`ApiServerEngineCore` ↔ `EngineCore`), TRT-LLM executor | **Yes** (in-process, no IPC) | `EngineCore` (§5.2) |
| Continuous batching, chunked prefill, prefix caching, preemption | vLLM V0/V1 | Already in the engine | `Scheduler`, `RequestQueue` (existing) |
| Incremental detokenization + stop-string detection in the frontend | vLLM V1 detokenizer | **Yes** | `IncrementalDetokenizer` (§5.5) |
| Bounded queues at every stage; overload returns typed errors (429/503), never unbounded latency | vLLM | **Yes** | `TokenizerPool` bound, `max_inflight_requests`, engine `queue_capacity` (§4.7) |
| Client disconnect ⇒ request abort; abort is idempotent and races nothing | vLLM, TRT-LLM | **Yes** | §4.6, §8.1 |
| Per-request deadlines enforced by the orchestrator, not the engine | TRT-LLM executor | **Yes** | frontend timers (§4.7) |
| Separate process for the core; ZeroMQ/IPC transport | vLLM V1 MP mode | **No** — one process; C++ in-process handoff is cheaper and the crash-isolation argument is weaker for a single-GPU C++ binary | §10.2 |
| Engine-internal prefill/decode instance separation | TRT-LLM (two executors) | **No** — the InferX scheduler already unifies both under one token budget (`SchedulerOutput` has no phase split) | §10.3 |
| Python asyncio frontend, async detokenizer coroutine per request | vLLM | **No** — Drogon event loops + explicit marshalling instead | §4.2 |
| Plugin architecture / ORM / sessions / static files | (framework features) | **No** | §10.3 |

### 1.5 Conventions used in this document

- **[existing]** — code that exists today at the cited path. **[proposed]** —
  new code specified by this document. Nothing else is claimed to exist.
- C++ APIs follow the Google C++ Style Guide as practiced in this repo:
  `PascalCase` methods, `snake_case` files, trailing-underscore members,
  `absl::Status`/`StatusOr` (`inferx::Status`), `INFERX_RETURN_IF_ERROR` /
  `INFERX_ASSIGN_OR_RETURN`, doxygen `///` comments, C++23.
- Drogon APIs cited were verified in the vendored checkout
  `third_party/drogon` — **Drogon 1.9.14** (`third_party/drogon/CMakeLists.txt:35-38`).
  A verified-API index with file:line references is in §4.1.

---

## 2. Existing foundation

Everything in this section exists today and is reused as-is; the server adds
no responsibilities to these components.

### 2.1 The engine core: single-threaded by contract

The engine is a set of cooperating classes with an explicit threading
contract — *one thread drives everything*:

- **`Scheduler`** [existing] `include/inferx/engine/scheduler.h`,
  `src/engine/scheduler.cc` — owns request scheduling. `AddRequest(Request)`
  admits to a bounded waiting queue (`ResourceExhausted` when full);
  `Schedule()` produces the next step's `SchedulerOutput` (admission, chunked
  prefill, KV-block allocation, preemption); `UpdateFromOutput(plan, result)`
  applies sampled tokens, finishes requests, frees KV blocks;
  `PopFinished()` returns finished `Request`s; `AbortRequests(Span<const
  uint64_t>) -> std::vector<uint64_t>` aborts by id (unknown ids ignored);
  `Stats() -> SchedulerStats`; `HasRequests()`. Header contract: *“Single-threaded
  by design: the engine loop calls these two in sequence, never concurrently.”*
- **`Request`** [existing] `include/inferx/engine/request.h` — one generation
  request: id, prompt+output tokens in one vector, `SamplingParams`,
  arrival time, status machine (`kWaiting → kRunning → kPreempted → kFinished`),
  `FinishReason`/`StopReason`. *“Not thread-safe. It is owned and mutated by
  the engine/scheduler thread only.”*
- **`RequestQueue`** [existing] `include/inferx/engine/request_queue.h` —
  bounded FIFO; `Push` returns `ResourceExhausted` when full. Its header
  already anticipates the serving layer: *“the status the serving layer turns
  into 429/503”*. No mutex (single-threaded engine contract).
- **`SchedulerOutput` / `ModelRunnerOutput`** [existing]
  `include/inferx/engine/scheduler_output.h` — the step plan and the runner's
  answer (`samples[i]` answers `scheduled[i]`; `SampledTokens.token_ids` are
  newly sampled ids this step; `finish_reason` optional runner observation).
- **`ModelRunner`** [existing] `include/inferx/engine/model_runner.h`,
  `src/engine/model_runner.cc` — owns device, stream, model weights,
  attention runtime (which owns `CacheManager`), sampler, persistent
  `InputBatch`. `Create(...)` runs the full lifecycle (device init → weight
  load → memory profiling → KV-cache init → warm-up); `ExecuteModel(step) ->
  StatusOr<ModelRunnerOutput>` is **fully synchronous** (even TP ranks join
  before returning; `SynchronizeStream` ends each step). `Attention()` yields
  the runtime the `Scheduler` needs.
- **`Worker`** [existing] `include/inferx/engine/worker.h` — rank-local owner
  with phase gating, sticky `failure_` status, and `SetFailureHooks(abort,
  check_health)` used below (§5.2) to convert engine failure into session
  errors.
- **`SchedulerStats`** [existing] `include/inferx/engine/scheduler.h:20-37` —
  occupancy + counters (`num_running`, `num_waiting`, `kv_cache_usage`,
  `steps`, `num_finished`, `num_rejected`, `num_preempted`, prefix-cache
  accounting). This is exactly what `GET /metrics` reports.

### 2.2 The missing piece: the engine loop

**No engine loop exists in the library.** There is no background thread, no
condition variable, and no polling anywhere in `src/engine`, `src/server`, or
`apps`. Callers drive the loop themselves. The canonical pattern (from
`src/bench/workload.cc:60-103`, identical in `tests/integration/`):

```cpp
while (scheduler.HasRequests()) {
  auto plan   = Take(scheduler.Schedule());        // StatusOr<SchedulerOutput>
  auto result = Take(runner->ExecuteModel(plan));  // synchronous GPU step
  Check(scheduler.UpdateFromOutput(plan, *result));
  // result->samples[i].token_ids are the newly generated tokens
  while (scheduler.PopFinished()) { /* terminal requests */ }
}
```

`src/dist/worker_main.cc:70-148` (`RunWorker`) is the only loop with idle
handling: a poll-with-timeout pattern (5 ms while requests are in flight,
1000 ms idle) because its input channel (`MessageChannel::TryReceive`) has no
wakeup primitive. The server's `EngineCore` (§5.2) replaces polling with a
condition-variable wakeup and reuses exactly this loop shape.

Two engine facts shape the whole frontend design:

1. **Everything above is single-threaded.** The HTTP layer must never touch
   `Scheduler`, `ModelRunner`, `Request`, or `RequestQueue` directly; all
   interaction funnels through one engine thread.
2. **Completion is pull-based and streaming is per-step.** A request's
   terminal state is observed via `PopFinished()`; its tokens arrive as
   `ModelRunnerOutput::samples` per step. There are no callbacks in the
   engine. The frontend supplies the callback plumbing (§5.3).

### 2.3 Tokenizer

[existing] `include/inferx/tokenizer/`:

- `Tokenizer` (abstract): `Encode`, `EncodeBatch`, `Decode(span, skip_special_tokens)`,
  `ConvertIdsToTokens`, `ApplyChatTemplate(messages_json, ChatTemplateOptions)`
  (chat templates, tools, per-request template override — backed by vendored
  minja), special-token/vocab metadata (`EosTokenId()`, `VocabSize()`,
  `MaxTokenId()`, `IsSpecialTokenId()`, `ModelMaxLength()`).
- `HFTokenizer::Load(dir)` — the only implementation (vendored tokenizers-cpp).
  **A single instance must not be used concurrently** (the Rust handle keeps
  mutable per-call state). This constraint is why the server has a
  `TokenizerPool` with one instance per worker and one decode instance per
  Drogon IO loop (§5.4).
- `ResolveTokenizer(const ModelConfig&)` — constructs from
  `ModelConfig::ResolvedTokenizerDir()`.
- `TokenId = std::int32_t` (`tokenizer/id.h`).

There is **no incremental detokenizer** anywhere in the tree; §5.5 adds one,
built only on the public `Tokenizer` interface (engine and tokenizer remain
unmodified).

### 2.4 Configuration

[existing] `include/inferx/config/`:

- **`ServerConfig`** (`server_config.h`, `src/config/server_config.cc`) — the
  complete HTTP-tuning surface: `api{host,port,api_keys}`,
  `io_threads` (≤4), `tokenizer_workers` (2), `tokenizer_queue_limit` (64),
  `max_connections` (4096), `max_inflight_requests` (512),
  `header_limit` (16 KiB), `body_limit` (4 MiB), `max_pending_tokens` (1024),
  `max_output_bytes` (8 MiB), `max_write_batch_bytes` (64 KiB),
  `default_completion_max_tokens` (16), `sse_early_headers` (false),
  and the timeout family `header_read_timeout`, `body_read_timeout`,
  `keepalive_idle_timeout`, `queue_wait_timeout` (30 s), `request_timeout`
  (600 s), `stream_write_timeout` (15 s), `drain_timeout` (30 s),
  `cancel_grace` (5 s), `log_payloads`. Has `Validate()`, strict
  `FromJson`/`ToJson` round-trip, and `MergeEnvironmentOverrides`
  (`$INFERX_API_KEY`). §4.8 maps every field to its Drogon knob or in-layer
  enforcement point.
- **`SamplingParams`** (`sampling/sampling_params.h`) with `Validate()` —
  the per-request generation vocabulary; vocab-relative checks are deferred
  to the layer that knows the vocabulary, i.e. this server (§5.6).
- **`ModelConfig` / `CacheConfig` / `SchedulerConfig` / `ExecutionConfig` /
  `ParallelConfig`** — engine inputs, consumed by `EngineCore::Create`.
- **`LoadGenerationConfig` / `MergeGenerationConfig`** — checkpoint sampling
  defaults merged into `ServeConfig::default_sampling` by the CLI
  (`apps/cli/cmd/serve.cc:55-60`) *before* `RunServe` is called; the server
  only consumes the merged result.

### 2.5 The serving boundary today

- `include/inferx/server/serve.h` [existing] declares `ServeConfig`
  (`server` + the five engine configs + `default_sampling` + `Validate()`)
  and `Status RunServe(const ServeConfig&)`.
- `src/server/serve.cc` is **empty**; `RunServe` and `ServeConfig::Validate`
  are undefined. `apps/cli/cmd/serve.cc` already builds a complete
  `ServeConfig` and calls `RunServe`; `src/CMakeLists.txt` already does
  `add_subdirectory(server)`; `apps/CMakeLists.txt` already links
  `inferx::server`; `tests/CMakeLists.txt` already does
  `add_subdirectory(server)` against a not-yet-present `tests/server/`.
  In other words: the build is waiting for exactly the library this document
  specifies.
- A previous Beast-based server was removed (git status shows deleted
  `include/inferx/engine/engine_client.h` and old docs). Some code comments
  still mention paths from that design (`docs/attention.md`, `engine/engine_client.h`);
  they are stale references in comments only, and this document supersedes
  them. No existing file is modified by this design except filling in
  `serve.cc`'s two missing definitions.

### 2.6 Build system

[existing] CMake ≥3.24, C++23 required (`CMakeLists.txt`). `cmake/InferxHelpers.cmake`
provides `inferx_add_library(NAME ... HDRS/SRCS/DEPS ...)` producing
`inferx_<name>` + alias `inferx::<name>`, and `inferx_assert_not_linked(FROM
x FORBIDDEN y)` for dependency-direction guards. All third-party deps are
vendored/pinned under `third_party/` via `cmake/InferXDependencies.cmake`
(`add_subdirectory(... EXCLUDE_FROM_ALL)` with cache-variable presets).
`third_party/drogon` is a pinned checkout (git submodule entry in
`.gitmodules`) but is **not yet referenced by any CMake file** — §11.2
specifies the wiring.

### 2.7 Gap summary — what the server must add

| Gap | Filled by |
|---|---|
| Engine loop thread + thread-safe submit/abort entry | `EngineCore` §5.2 |
| Per-request event plumbing (tokens, finish, error) across threads | `RequestSession` §5.3 |
| Concurrent-safe tokenization / chat-template rendering | `TokenizerPool` §5.4 |
| Incremental detokenization + stop-string detection | `IncrementalDetokenizer` §5.5 |
| OpenAI protocol (de)serialization, validation, error bodies | `openai_protocol` §5.6 |
| HTTP transport, routing, SSE, auth, disconnect, shutdown | HTTP layer §5.7–§4 |
| Composition root + graceful shutdown sequencing | `RunServe` §5.8, §8 |

---

## 3. Overall architecture

### 3.1 Component view

```mermaid
flowchart TB
    subgraph CLIENT["HTTP clients"]
        C(["OpenAI SDK / curl / inferx chat"])
    end

    subgraph HTTP["HTTP layer  (src/server/http/ — the only Drogon-aware code)"]
        DR["Drogon app<br/>routing · event loops · chunked IO"]
        AUTH["BearerAuthFilter"]
        CTRL["ChatCompletionsController<br/>CompletionsController<br/>ModelsController · SystemController"]
        SSE["SseSink / BufferedSink<br/>ResponseStream adaptation"]
        AW["coroutine awaiters<br/>(tokenizer, finish)"]
    end

    subgraph CORE["Server core  (src/server/ — framework-free)"]
        CTX["ServerContext<br/>config · services · counters"]
        SESS["RequestSession<br/>per-request lifecycle · event buffer ·<br/>stop strings · backpressure"]
        DETOK["IncrementalDetokenizer"]
        POOL["TokenizerPool<br/>N prompt workers + per-loop decode instances"]
        OAI["openai_protocol<br/>request/response structs · JSON"]
        ECORE["EngineCore<br/>engine thread · mailbox · event fan-out"]
    end

    subgraph ENGINE["InferX engine  (existing, single-threaded)"]
        SCHED["Scheduler<br/>RequestQueue · Request"]
        RUNNER["ModelRunner / Worker<br/>attention runtime · sampler"]
    end

    C -->|HTTP / SSE| DR
    DR --> AUTH --> CTRL
    CTRL --> AW
    CTRL --> CTX
    AW --> POOL
    CTRL --> SESS
    SESS --> DETOK
    SESS -->|Submit / Abort| ECORE
    POOL -->|tokens| SESS
    ECORE -->|owns, engine thread only| SCHED
    ECORE -->|owns, engine thread only| RUNNER
    ECORE -->|token / finish events| SESS
    SESS --> SSE --> DR
```

*D1 — Component architecture.* Solid arrow directions show both calls and
ownership where labeled. `ServerContext` is created by `RunServe` and
outlives the Drogon app; everything else is owned by it or by a session.

### 3.2 Component responsibilities

| Component | Status | Single responsibility | Never does |
|---|---|---|---|
| Drogon (`drogon::HttpAppFramework`) | existing (vendored) | Sockets, event loops, HTTP parse/serialize, routing, chunked encoding | business logic |
| `BearerAuthFilter` | proposed | Bearer-token check on API routes | anything else |
| Controllers (`src/server/http/`) | proposed | HTTP⇄protocol translation, admission checks, session creation, coroutine flow | tokenization, engine calls, token formatting |
| `openai_protocol` (`src/server/openai_protocol.*`) | proposed | OpenAI JSON ⇄ typed structs, strict validation, error bodies, sampling-params assembly | I/O of any kind |
| `TokenizerPool` | proposed | Concurrent `Encode` + `ApplyChatTemplate` on private tokenizer instances; per-IO-loop decode instances | generation logic |
| `EngineCore` | proposed | Owns `ModelRunner`/`Scheduler` on one thread; mailbox for submit/abort; runs the engine loop; fans out events | HTTP, JSON, detokenization |
| `RequestSession` | proposed | Per-request state machine: event buffering, backpressure accounting, stop strings, timeout/cancel bookkeeping, response assembly via injected handlers | talking to Drogon |
| `IncrementalDetokenizer` | proposed | Token ids → stable text deltas (UTF-8 safe), used by `RequestSession` | stop-string decisions (session's job) |
| `RunServe` (`src/server/serve.cc`) | proposed | Composition root: build, validate, run, drain, destroy — in that order | per-request work |

### 3.3 Dependency rules (enforced by CMake, §11.3)

1. `inferx::server` depends on `inferx::engine`, `inferx::tokenizer`,
   `inferx::config`, `inferx::core` — never the reverse
   (`inferx_assert_not_linked(FROM inferx_engine FORBIDDEN inferx_server)`).
2. Only `src/server/http/**` includes `<drogon/...>` or `<trantor/...>`.
   Drogon is a `PRIVATE` link dependency of `inferx::server`; no public
   header under `include/inferx/server/` includes framework headers. This is
   the "keep Drogon isolated" requirement made structural: the server core
   (`EngineCore`, `RequestSession`, `TokenizerPool`, `detokenizer`,
   `openai_protocol`) compiles and unit-tests without Drogon.
3. The engine library is not modified. The server is a *user* of the engine.

### 3.4 Thread topology at a glance

| Thread | Count | Runs | Created by |
|---|---|---|---|
| Main thread | 1 | `RunServe`: build, then `app().run()` (Drogon main loop + signal handling) | process |
| Drogon IO loops | `server.io_threads` (1–4) | HTTP parsing, handler dispatch, **all session processing** (detok, SSE formatting, writes) | Drogon |
| Engine thread | 1 | `Schedule/ExecuteModel/UpdateFromOutput` loop | `EngineCore` |
| Tokenizer workers | `server.tokenizer_workers` (default 2) | `Encode` + chat-template rendering | `TokenizerPool` |

Full concurrency contract, ownership table, and race analysis: §7.

---

## 4. Drogon integration design

### 4.1 Verified Drogon API basis (v1.9.14, `third_party/drogon`)

Every Drogon/trantor API used by this design was verified in the checkout:

| API | Where | Notes |
|---|---|---|
| `HttpController<T>` + `METHOD_LIST_BEGIN` / `ADD_METHOD_TO(method, path, constraints...)` / `METHOD_LIST_END` | `lib/inc/drogon/HttpController.h:28-39` | Static auto-registration before `main()`; no `drogon_ctl` codegen needed |
| Coroutine handler forms: `drogon::Task<HttpResponsePtr> h(const HttpRequestPtr&, args...)`, `drogon::Task<> h(const HttpRequestPtr&, std::function<void(const HttpResponsePtr&)>&&, args...)`, `drogon::AsyncTask` | `lib/inc/drogon/HttpBinder.h:391-439` (`#ifdef __cpp_impl_coroutine`) | Form (3) for simple endpoints, form (2) for inference endpoints (§4.4) |
| `HttpResponse::newAsyncStreamResponse(const std::function<void(ResponseStreamPtr)>&, bool disableKickoffTimeout=false)` | `lib/inc/drogon/HttpResponse.h:533-549` | Chunked transfer; callback fires on the connection's IO loop when headers are flushed (`lib/src/HttpServer.cc:1000-1010`) |
| `ResponseStream::send(const std::string&) -> bool`, `close()` | `lib/inc/drogon/HttpResponse.h:74-114` | `send` writes one HTTP chunk; **thread-safe from any thread** (verified: `TcpConnectionImpl::sendAsyncStream` marshals via `loop_->queueInLoop` when called off-loop, `trantor/trantor/net/inner/TcpConnectionImpl.cc:1014-1060`); returns `false` once the connection is gone — this is the mid-stream cancellation signal |
| `HttpFilter<T, AutoCreation=false>` + `app().registerFilter(ptr)`; `doFilter(req, FilterCallback&&, FilterChainCallback&&)` | `lib/inc/drogon/HttpFilter.h:34-96`; `HttpAppFramework.h:692` | Stateful filters registered explicitly; applied to routes by class-name constraint |
| `app().setThreadNum/getThreadNum`, `getLoop()`, `getIOLoop(i)`, `getCurrentThreadIndex()`, `getConnectionCount()` | `lib/inc/drogon/HttpAppFramework.h` | Threading model, §4.2 |
| `trantor::EventLoop::getEventLoopOfCurrentThread()` (static), `queueInLoop(Func&&)`, `runAfter(delay, Func)`, `runEvery(...)` | `trantor/trantor/net/EventLoop.h:116,146,166+` | Cross-thread marshalling and timers |
| `app().setConnectionCallback(fn)` — connect/disconnect of every client connection, invoked on the connection's loop | `HttpAppFramework.h:1650` | Disconnect ⇒ cancel (§4.6) |
| `trantor::TcpConnection::getContext<T>()/setContext(...)`, `connected()`, `disconnected()` | `trantor/trantor/net/TcpConnection.h:128-203` | Per-connection session registry |
| `req->getBody() -> std::string_view`, `req->getHeader(...)` | `lib/inc/drogon/HttpRequest.h:218` | Body parsed by **jsoncpp** in `openai_protocol.cc` (`CharReaderBuilder`, `collectComments=false`) |
| `HttpResponse::newHttpResponse()`, `setBody`, `setContentTypeCode(CT_APPLICATION_JSON)`, `setStatusCode`, `addHeader` | `lib/inc/drogon/HttpResponse.h` | JSON responses are jsoncpp-serialized strings (`StreamWriterBuilder`, `emitUTF8` for raw-UTF-8 SSE frames) |
| `app().addListener(ip, port)`, `setClientMaxBodySize`, `setClientMaxMemoryBodySize`, `setMaxConnectionNum`, `setIdleConnectionTimeout`, `setKeepaliveRequestsNumber` | `HttpAppFramework.h:864,1282,1293,1037,1185,1238` | Programmatic config only; no JSON/YAML config file (§4.8) |
| `app().setTermSignalHandler(fn)`, `setIntSignalHandler(fn)`, `app().quit()`, `app().run()` | `HttpAppFramework.h:1324-1341`; `quit()` stops listeners, quits loops, joins them — **does not drain in-flight requests** | Graceful shutdown is ours to sequence (§8) |
| `drogon::Task<T>`, `drogon::AsyncTask`, `CallbackAwaiter<T>` | `lib/inc/drogon/utils/coroutine.h:200-500` | Lazy coroutines; awaiter infra we build on |

Explicitly **not** available in this checkout (do not design against them):
`HttpChunkedContent`, `newHttpChunkedResponse`, any SSE/eventsource helper,
`switch_thread_local`, `drogon::_task`, per-handler request timeouts, and
request draining on `quit()`. SSE is hand-rolled over
`newAsyncStreamResponse`; timeouts and drain are ours.

### 4.2 Drogon's threading model and how we use it

Facts (from `lib/src/HttpAppFrameworkImpl.cc:605-617` and
`lib/src/HttpServer.cc:276`):

- `app().run()` starts `io_threads` network event loops (`DrogonIoLoop`
  threads) plus a main loop on the calling thread. `app().getLoop()` is the
  main loop (timers only); `app().getIOLoop(i)` indexes the IO loops.
- Every client connection is owned by exactly one IO loop. Request parsing
  **and handler invocation happen synchronously on that connection's IO loop
  thread**. A blocking handler stalls every other connection on that loop.
- `app().setThreadNum(n)` sets the loop count before `run()`.

How the design uses this:

1. **Handlers stay non-blocking.** Inference handlers do only: cheap JSON
   parse + validation, atomic admission checks, pool submission (returns
   immediately), session registration — then suspend (coroutine) or return
   (streaming headers). Total per-request CPU on the IO loop is bounded by
   `body_limit` parsing; everything heavier is elsewhere.
2. **A session is pinned to its connection's IO loop.** The handler captures
   `trantor::EventLoop::getEventLoopOfCurrentThread()` at entry (handlers run
   on the connection's loop). All later processing for that request —
   detokenization, SSE formatting, writes, timers, disconnect handling — is
   marshalled onto that same loop with `loop->queueInLoop(...)`. One loop per
   session ⇒ per-request processing is single-threaded ⇒ **no locks on the
   frontend path beyond one mutex per session** (the engine-thread/frontend
   handoff, §7.3).
3. **The engine never touches Drogon.** `EngineCore` produces events into
   `RequestSession`s; the session's dispatcher (a `std::function` installed
   by the HTTP layer) forwards to the pinned loop. The server core has no
   trantor types (§3.3).
4. **Coroutines resume on the pinned loop.** Every awaiter we write captures
   the loop at suspension and resumes via `loop->queueInLoop(handle)` —
   coroutine continuations therefore run under the same single-threaded
   session contract as everything else. **`co_await` alone does not make
   anything asynchronous**; see §7.5 for the operations that must live on
   other threads by construction.

### 4.3 Routing and controllers

Routes (all registered via `HttpController<T>` macros; nothing else):

| Route | Method | Handler | Auth |
|---|---|---|---|
| `/v1/chat/completions` | POST | `ChatCompletionsController::Handle` | filter |
| `/v1/completions` | POST | `CompletionsController::Handle` | filter |
| `/v1/models` | GET | `ModelsController::Handle` | filter |
| `/health` | GET | `SystemController::Health` | none |
| `/metrics` | GET | `SystemController::Metrics` | none |

```cpp
// src/server/http/openai_handlers.h  [proposed]
class ChatCompletionsController
    : public drogon::HttpController<ChatCompletionsController, false> {
 public:
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(ChatCompletionsController::Handle,
                "/v1/chat/completions", drogon::Post, "BearerAuthFilter");
  METHOD_LIST_END

  // Form (2) coroutine (HttpBinder.h): callback delivers the response;
  // the coroutine then continues to own session completion.
  drogon::Task<> Handle(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& cb);
};
```

`HttpController<T, false>` (no static auto-creation): `HttpServer::Configure`
constructs and registers each controller explicitly with
`app().registerController(std::make_shared<ChatCompletionsController>())`
(the macro-generated *routing table* is still static; only object creation
is explicit, which is what lets controllers stay stateless translators that
fetch the `ServerContext` from a pointer installed by `RunServe` *before*
`app().run()` and read-only afterwards — §5.1). This is the one
framework-idiomatic global; the alternative (`app().registerHandler` with
capturing lambdas) trades a set-once pointer for duplicated routing
boilerplate and loses compile-time path/method/filter checking — rejected
in §10.3.

`BearerAuthFilter` [proposed] is a `drogon::HttpFilter<BearerAuthFilter, false>`
holding a copy of `ServerConfig::api::api_keys`. When the key list is empty
the filter passes everything through (auth disabled, matching `ServerConfig`
semantics). It checks `Authorization: Bearer <key>` in constant time
(`absl::strings` compare over the configured key set) and returns the OpenAI
error body with 401 otherwise. Registered explicitly via
`app().registerFilter(std::make_shared<BearerAuthFilter>(keys))` so the keys
are injected, not global. Route constraints reference it by class name
(`"BearerAuthFilter"`).

### 4.4 Coroutine usage — and where coroutines are *not* used

Used, because they collapse callback chains and Drogon natively awaits them
(`HttpBinder.h` forms verified above):

- **Inference handlers** (`/v1/chat/completions`, `/v1/completions`) use
  form (2): `drogon::Task<> Handle(req, cb)`. The handler suspends twice —
  at tokenization and at session completion — and delivers the initial
  response via `cb` exactly once (error response *or* stream response
  *before* the first token). The full sequence is in §6.2.
- **Awaiters** (`src/server/http/tokenize_awaiter.h`): `TokenizeAwaiter`
  (suspends; a `TokenizerPool` worker completes the job and resumes the
  coroutine on its pinned loop) and `RequestSession::FinishAwaiter`
  (suspends; session drain resumes it on the pinned loop). Both are ~40-line
  structs over `std::coroutine_handle<void>`, modeled on Drogon's
  `CallbackAwaiter<T>` (`utils/coroutine.h:428`).

Not used:

- **Token streaming is event-driven, not a coroutine loop.** A per-request
  coroutine that `co_await`s every token would keep one suspended coroutine
  per token with no benefit; the drain-on-loop design (§5.3) processes
  whatever tokens arrived in one wakeup. The coroutine only awaits the
  *terminal* event.
- **Filters, /health, /metrics, /v1/models** are plain synchronous handlers
  (or form (3) coroutines where convenient) — nothing to await.

### 4.5 Streaming responses (SSE)

SSE over Drogon 1.9.14 is `newAsyncStreamResponse` + chunked encoding; there
is no SSE helper, so we emit the framing ourselves:

1. The handler builds the stream response **after engine acceptance**
   (§6.2), sets `Content-Type: text/event-stream`, `Cache-Control: no-cache`,
   and `X-Accel-Buffering: no`, and delivers it via `cb(resp)` — HTTP 200
   headers flush immediately (this is vLLM's behavior: errors detected
   *before* acceptance are real HTTP status codes; errors after acceptance
   are SSE error events).
2. Drogon invokes the `newAsyncStreamResponse` callback on the connection's
   IO loop with the live `ResponseStreamPtr`. The HTTP layer moves the
   stream into the request's `SseSink` (§5.7), which is the only code that
   touches `ResponseStream`.
3. `SseSink::Write(std::string_view frame)` formats nothing — callers
   produce complete SSE frames (`data: {...}\n\n`); the sink calls
   `stream->send(frame)`. Because `send` is thread-safe (§4.1) the sink may
   be called from the session loop (it always is, by design) and returns
   `false` only when the client is gone.
4. `disableKickoffTimeout = true` is passed to `newAsyncStreamResponse`:
   generation can legitimately stall (queue wait, preemption) longer than
   trantor's idle timeout; our own `stream_write_timeout` (§4.7) replaces
   it with a *semantic* stall detector.
5. Frame batching: the session coalesces text deltas until
   `server.max_write_batch_bytes` (64 KiB) or drain-end, then emits one
   `data:` frame — the config exists exactly for this. UTF-8 safety is
   guaranteed upstream by the detokenizer (§5.5), which only emits whole
   characters.
6. Terminal sequence: final-choice chunk (`finish_reason` set) → optional
   usage chunk (`stream_options.include_usage`) → `data: [DONE]\n\n` →
   `stream->close()`.

Non-streaming responses never create a stream; the same session events feed
a `BufferedSink` that assembles the JSON response and completes the handler
coroutine (§5.7).

### 4.6 Client disconnect, request cancellation

Two independent detections, both converging on `RequestSession::Cancel`
(idempotent; §8.1):

1. **Global connection callback** (covers non-streaming and pre-accept):
   `app().setConnectionCallback` fires on connect/disconnect for every
   connection, on the connection's loop. The HTTP layer stores a
   per-connection context (`TcpConnection::setContext`) holding
   `std::vector<std::weak_ptr<RequestSession>>`; handlers register their
   session into the connection context (same loop thread ⇒ no race); on
   disconnect (`conn->disconnected()`) every live session of that
   connection is cancelled. This is the pattern of Drogon's own
   `examples/async_stream/main.cc:100-111`, adapted to contexts.
2. **Stream write failure** (covers streaming after headers): the first
   `ResponseStream::send` that returns `false` means the connection died;
   the `SseSink` reports it, the session cancels. (This usually fires
   before the connection callback; both are idempotent.)

`Cancel` never blocks: it flips an atomic-ish flag under the session mutex
and enqueues an abort into `EngineCore`'s mailbox. The engine thread applies
`Scheduler::AbortRequests({id})` on its next pass; unknown ids are already
finished and ignored (`scheduler.cc:298-329`). The cancel-vs-finish race is
resolved by serializing both through the session mutex: first terminal event
wins, the second is dropped (§8.1).

### 4.7 Timeouts, admission control, backpressure

`ServerConfig` carries the policy; the enforcement point is always the
cheapest layer that can see the fact:

| Control | Enforcement | Failure |
|---|---|---|
| `max_inflight_requests` (512) | `ServerContext` atomic counter, checked synchronously in the handler before tokenization | 503 + `Retry-After` |
| `tokenizer_queue_limit` (64) | `TokenizerPool::Submit` returns `ResourceExhausted` synchronously when its queue is full | 503 |
| `queue_capacity` (engine, 64) | `Scheduler::AddRequest` on the engine thread → `NotifyFinished(kError, ResourceExhausted)` | 429 (see §9 note on 429 vs 503) |
| `max_pending_tokens` (1024) | per-session counter incremented by the engine thread before posting token events, decremented by the frontend drain; over limit ⇒ engine-thread-side abort ("client too slow") | SSE error event, finish `kAborted` |
| `max_output_bytes` (8 MiB) | session counts emitted text bytes | finish `kLengthCapped` with `output_limit_exceeded`-style error body |
| `queue_wait_timeout` (30 s) | trantor `runAfter` timer armed at engine submission, disarmed on the **first** session event (first token or finish) | 503 `queue_timeout` (SSE error event if headers already sent) |
| `request_timeout` (600 s) | absolute `runAfter` deadline per session | 504 |
| `stream_write_timeout` (15 s) | watchdog: fires only while `pending_tokens > 0` has not decreased; reset on every drain | abort + SSE error event |
| `body_limit` (4 MiB) | `app().setClientMaxBodySize` (Drogon rejects pre-handler) + handler double-check | 413 |
| `header_limit` | approximate: auth/entry filter rejects requests whose serialized header size exceeds it; trantor's parser has its own internal bound. Documented as best-effort (no Drogon knob exists) | 431 |

Backpressure philosophy (vLLM's): memory is bounded at every queue, and the
producer who cannot enqueue fails loudly instead of buffering unboundedly.
The only unbounded buffer in the system is the socket itself, guarded by the
per-session pending-token bound above. One residual risk is documented:
`ResponseStream::send` queues into the connection's loop; a CPU-starved IO
loop could grow that queue. The pending-token bound (engine stops posting
before the drain) plus `stream_write_timeout` bound this in practice, and
`io_threads` defaults stay small (≤4) with per-connection HTTP work measured
in microseconds.

### 4.8 `ServerConfig` → Drogon/in-layer mapping

Programmatic configuration only — no `config.json`:

| `ServerConfig` field | Mapping |
|---|---|
| `api.host`, `api.port` | `app().addListener(host, port)` |
| `io_threads` | `app().setThreadNum` |
| `api.api_keys` | `BearerAuthFilter` (empty ⇒ pass-through) + `$INFERX_API_KEY` merged upstream by CLI |
| `max_connections` | `app().setMaxConnectionNum` |
| `keepalive_idle_timeout` | `app().setIdleConnectionTimeout` (seconds) |
| `body_limit` | `app().setClientMaxBodySize` + `setClientMaxMemoryBodySize(min(body_limit, 1 MiB))` — bodies arrive as one string; inference requests are small |
| `header_read_timeout`, `body_read_timeout`, `max_read_ahead_bytes` | No Drogon knobs. Transport-level reads are trantor's; these fields are **honored as documented no-ops** in v1 (logged at startup when non-default) rather than silently ignored — see §10.3 for the alternative (custom read timeouts) and why it was rejected |
| `tokenizer_workers`, `tokenizer_queue_limit` | `TokenizerPool` sizing |
| `max_inflight_requests`, `max_pending_tokens`, `max_output_bytes`, `max_write_batch_bytes` | in-layer (§4.7) |
| `default_completion_max_tokens` | fallback in the `max_tokens` resolution table (§5.6.4) |
| `sse_early_headers` | when true, `SseSink` flushes an SSE comment frame (`: keep-alive\n\n`) immediately after headers; when false the first frame carries the first content delta. Both preserve the "headers at acceptance" behavior of §4.5 |
| `queue_wait_timeout`, `request_timeout`, `stream_write_timeout`, `drain_timeout`, `cancel_grace` | in-layer timers / shutdown sequencing (§4.7, §8) |
| `log_payloads` | debug logging of request/response bodies at `INFERX_VLOG(1)` |

### 4.9 Keeping Drogon isolated

- Link: `Drogon::Drogon` is `PRIVATE` to `inferx::server` (§11.2).
- Includes: only `src/server/http/**.h/.cc` include Drogon/trantor headers.
- Types crossing the boundary are `std::`/`absl::`/project types: the
  session's dispatcher is `std::function<void()>`, the sink interface is
  `std::function<bool(std::string_view)>` + `std::function<void()>`, the
  awaiters are self-written. `RequestSession`, `EngineCore`,
  `TokenizerPool`, `openai_protocol` compile without Drogon and are unit-tested
  without it (§12).
- JSON: the serving stack uses **jsoncpp** — Drogon's own JSON library,
  taken from the system package (`apt install libjsoncpp-dev`). Requests:
  the handler passes `req->getBody()` to `openai::ParseChatCompletion`,
  which parses with `Json::CharReaderBuilder`. Responses:
  `HttpResponse::newHttpResponse()` + `setBody(payload)` +
  `setContentTypeCode(drogon::CT_APPLICATION_JSON)`, where the payload is
  a `Json::writeString` string. jsoncpp appears only in `src/server/*.cc`;
  the public headers under `include/inferx/server/` are std-only (parse
  takes `std::string_view`, serialization returns `std::string`). The
  engine, config, and tokenizer libraries keep their existing internal
  nlohmann use; the server layer simply does not depend on it.

---

## 5. Component design and C++ APIs

All proposed headers live under `include/inferx/server/` (public, Drogon-free)
or `src/server/http/` (private, Drogon-aware). File layout: §11.1.

### 5.1 `ServerContext` — shared services and admission state

`src/server/` needs one object the (statically registered) controllers can
reach. It is created by `RunServe` on the main thread, fully constructed
**before** `app().run()`, immutable afterwards except for its atomics.

```cpp
// include/inferx/server/server_context.h  [proposed]
namespace inferx::server {

/// \brief Shutdown lifecycle phase; transitions in §8.2 (diagram D6).
enum class ShutdownPhase : std::uint8_t {
  kRunning, kDraining, kCancelling, kEngineStop, kQuit,
};

/// \brief Shared, read-mostly services and admission counters for the
///        serving stack. Constructed and populated by RunServe before the
///        HTTP frontend starts; pointers remain valid until RunServe
///        returns. All members are either immutable after startup or
///        atomic.
class ServerContext {
 public:
  /// Set once by RunServe before app().run(); the only global the
  /// statically-registered Drogon controllers use. Null before startup.
  static ServerContext* Instance() noexcept { return instance_; }

  ServerConfig config;                          ///< Immutable copy.
  std::string served_model_name;                ///< ModelConfig::ServedName().
  std::int64_t model_max_len;                   ///< Effective context length.

  EngineCore* engine = nullptr;                 ///< Owned by RunServe.
  TokenizerPool* tokenizers = nullptr;          ///< Owned by RunServe.

  /// Admission counter for max_inflight_requests. Incremented by handlers
  /// after validation, decremented when a session reaches its terminal
  /// state (all paths: finish, cancel, error).
  std::atomic<std::size_t> inflight{0};

  /// Shutdown phase; see §8. When not kRunning, inference handlers
  /// reject with 503.
  std::atomic<ShutdownPhase> shutdown{ShutdownPhase::kRunning};

 private:
  friend class ServerContextBuilder;            ///< RunServe-internal setter.
  static ServerContext* instance_;              // set-once, cleared in ~ServerContext
};

}  // namespace inferx::server
```

**Thread-safety:** all accessors read immutable data or atomics; safe from
any thread. **Lifetime:** owned by `RunServe` (stack), strictly nesting
`app().run()`; `instance_` is set immediately after construction and cleared
in the destructor, so controllers can never observe a dangling pointer
(handlers only run between `run()` and `quit()`).

### 5.2 `EngineCore` — the engine loop thread

The vLLM-V1/TRT-LLM "core" adapted to one C++ process: a dedicated thread
that **exclusively** owns the `ModelRunner` (+`Worker`s) and `Scheduler`,
plus a thread-safe mailbox. Frontend threads never see engine types.

```cpp
// include/inferx/server/engine_core.h  [proposed]
namespace inferx::server {

/// \brief A request moving from a frontend thread to the engine thread.
struct EngineSubmission {
  Request request;                          ///< Fully tokenized; moved in.
  std::shared_ptr<RequestSession> session;  ///< Event sink; core drops its
                                            ///< reference at terminal state.
};

/// \brief Owns the inference engine on a private thread.
///
/// Responsibilities: build the engine (model load, profiling, KV cache,
/// warm-up) on the calling thread; then run Schedule()/ExecuteModel()/
/// UpdateFromOutput() forever on the engine thread, draining a mailbox of
/// submissions and aborts between steps, and fanning per-step samples and
/// terminal results out to the submitted sessions.
///
/// Threading: Submit/Abort/AbortAll/Stats/RequestStop/WaitStopped are safe
/// from any thread; every Scheduler/ModelRunner call happens on the engine
/// thread only. The engine is built synchronously in Create() (blocking;
/// called before any HTTP listener exists).
class EngineCore {
 public:
  /// \brief Builds workers and runner, runs the full engine lifecycle
  ///        (device init → weight load → profile → KV cache → warm-up),
  ///        then starts the engine thread.
  ///
  /// Mirrors ModelRunner::Create / CreateGroup: tensor_parallel_size == 1
  /// uses ModelRunner::Create; larger worlds build one Worker per rank via
  /// Worker::Create and ModelRunner::CreateGroup (in-process ranks).
  static StatusOr<std::unique_ptr<EngineCore>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler_cfg, const ExecutionConfig& execution,
      const ParallelConfig& parallel, std::vector<TokenId> eos_token_ids,
      ServerContext* context);

  ~EngineCore();  // RequestStop() + WaitStopped(); must not run while
                  // sessions still expect events (RunServe sequences this).

  /// \brief Engine-unique request id (also the HTTP-facing id).
  RequestId AllocateId();                    // atomic fetch_add; any thread.

  /// \brief Enqueues a submission. Never blocks. Rejection (queue full,
  ///        bad sampling params) is asynchronous: the engine thread calls
  ///        AddRequest and reports the status via the session.
  void Submit(EngineSubmission submission);  // any thread.

  /// \brief Requests abort of one id. Idempotent; unknown ids ignored
  ///        by the scheduler. Any thread.
  void Abort(RequestId id);

  /// \brief Aborts everything (shutdown path). Any thread.
  void AbortAll();

  /// \brief Snapshot of SchedulerStats + step counters. Any thread.
  SchedulerStats Stats();

  /// \brief Asks the thread to stop: drains the mailbox, aborts all
  ///        remaining requests (their sessions receive kAborted), exits
  ///        after the current step. Any thread; idempotent.
  void RequestStop();

  /// \brief Blocks until the engine thread exits. Any thread.
  void WaitStopped();

 private:
  // ---- guarded by mu_ ------------------------------------------------
  absl::Mutex mu_;
  std::vector<EngineSubmission> pending_submissions_;  // mailbox in
  std::vector<RequestId> pending_aborts_;              // mailbox in
  bool stop_requested_ = false;          // sticky
  bool abort_all_ = false;               // sticky
  SchedulerStats stats_;                 // published by engine thread
  // ---- engine-thread-only --------------------------------------------
  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<Scheduler> scheduler_;
  absl::flat_hash_map<RequestId, std::shared_ptr<RequestSession>> sessions_;
  std::vector<RequestId> local_aborts_;      // aborts detected in Notify*
  // ---- infrastructure -------------------------------------------------
  std::thread engine_thread_;
  ServerContext* context_;

  void RunLoop();                            // engine thread body (below).
};
```

#### Engine loop (the heart of the design)

```cpp
void EngineCore::RunLoop() {  // [proposed] src/server/engine_core.cc
  constexpr absl::Duration kIdleSpinGuard = absl::Milliseconds(1);
  for (;;) {
    Mailbox mail;
    {
      absl::MutexLock l(&mu_);
      // Sleep until there is work: pending mailbox items, or live sessions
      // (whose next step needs no signal), or stop/abort-all (sticky).
      mu_.Await(absl::Condition(+[](EngineCore* self) {
            return self->stop_requested_ || self->abort_all_ ||
                   !self->pending_submissions_.empty() ||
                   !self->pending_aborts_.empty() ||
                   !self->sessions_.empty();      // engine-thread-only state
          }, this));
      mail.submissions = std::move(pending_submissions_);
      mail.aborts = std::move(pending_aborts_);
      pending_submissions_.clear();
      pending_aborts_.clear();
      mail.stop_requested = stop_requested_;      // sticky: stays set in mu_
      mail.abort_all = abort_all_;                // until handled below
    }

    // 1. Admissions (engine thread ⇒ AddRequest is safe).
    for (auto& s : mail.submissions) {
      const RequestId id = s.request.GetRequestId();  // capture before move
      Status st = scheduler_->AddRequest(std::move(s.request));
      if (!st.ok()) {                        // queue full ⇒ typed rejection
        s.session->NotifyFinished(SessionResult::Rejected(st));
        continue;
      }
      sessions_[id] = std::move(s.session);
    }
    // 2. Aborts (from frontend threads + slow-client detections).
    auto ids = std::move(mail.aborts);
    if (mail.abort_all)
      for (const auto& [id, _] : sessions_) ids.push_back(id);
    ids.insert(ids.end(), local_aborts_.begin(), local_aborts_.end());
    local_aborts_.clear();
    if (!ids.empty()) scheduler_->AbortRequests(absl::MakeSpan(ids));

    if (!scheduler_->HasRequests() && sessions_.empty()) {
      if (mail.stop_requested) break;        // drained: exit.
      continue;                              // idle: back to waiting.
    }

    // 3. One engine step (exactly the workload.cc / worker_main.cc loop).
    auto plan = Take(scheduler_->Schedule());
    if (plan->scheduled.empty()) {           // waiting-only step (KV pressure):
      absl::SleepFor(kIdleSpinGuard);        // no condvar signal will come;
      continue;                             // bounded spin guard (worker_main
    }                                        // uses the same 1–5 ms pattern).
    auto result = Take(runner_->ExecuteModel(*plan));
    Take(scheduler_->UpdateFromOutput(*plan, *result));

    // 4. Fan out: token events, then terminal events.
    for (std::size_t i = 0; i < plan->scheduled.size(); ++i) {
      auto it = sessions_.find(plan->scheduled[i].request_id);
      if (it == sessions_.end()) continue;
      const auto& tokens = result->samples[i].token_ids;
      if (!tokens.empty() &&
          !it->second->NotifyTokens(absl::MakeConstSpan(tokens)))
        local_aborts_.push_back(plan->scheduled[i].request_id);  // slow client
    }
    while (auto req = scheduler_->PopFinished()) {
      auto it = sessions_.find(req->GetRequestId());
      if (it != sessions_.end()) {
        SessionResult r = SessionResult::FromRequest(*req);  // copies Output()
        r.num_prompt_tokens = req->NumPromptTokens();        // usage accounting
        it->second->NotifyFinished(std::move(r));
        sessions_.erase(it);                 // drop engine reference; the
      }                                      // frontend holds the last one.
    }

    // 5. Publish stats under mu_ for Stats().
    {
      absl::MutexLock l(&mu_);
      stats_ = scheduler_->Stats();
    }
  }
}
```

Semantics notes:

- **Wakeup is precise.** Submissions/aborts notify the condvar
  (`absl::Mutex::Await`); no idle polling while requests exist. The
  1 ms sleep guard exists only for the waiting-only corner (requests queued
  that cannot yet be admitted), where no one will signal us — the same
  situation `worker_main.cc` handles with its 5 ms poll.
- **Rejection is asynchronous** (`AddRequest` runs on the engine thread), so
  `Submit` never blocks and never needs the scheduler lock. The
  `queue_capacity` bound is the engine's own admission line.
- **Engine failure:** `Worker::SetFailureHooks(abort, check_health)` [existing,
  `worker.h:26`] is wired by `EngineCore::Create`: the abort hook sets a
  sticky failure status, marks every live session `NotifyFinished(
  SessionResult::Failed(status))`, and invokes `context_->shutdown =
  kEngineFailed` so `RunServe` begins teardown (§8.3). ExecuteModel never
  returns garbage after a failure (sticky `failure_` in `Worker`).
- **`AbortRequests` result unused:** a session whose id is unknown to the
  scheduler already finished; its terminal event was (or is being) delivered
  by `PopFinished`. No double-delivery is possible because delivery and
  session-registry erasure both happen on the engine thread.

### 5.3 `RequestSession` — per-request lifecycle and event channel

One session per inference request. It is the *only* object shared across the
engine thread and the frontend loop, and it is deliberately Drogon-free:
results leave through an injected `SessionSink`, wakeups through an injected
dispatcher.

```cpp
// include/inferx/server/request_session.h  [proposed]
namespace inferx::server {

enum class SessionKind : std::uint8_t { kChat, kCompletion };
enum class SessionCancelReason : std::uint8_t {
  kClientGone, kQueueTimeout, kRequestTimeout, kWriteStall, kShutdown,
};

/// \brief Terminal result of a request, engine- or self-produced.
struct SessionResult {
  FinishReason reason = FinishReason::kStopped;   ///< kStopped/kLengthCapped/
                                                  ///< kAborted/kError.
  StopReason stop_reason;                         ///< Which stop fired.
  std::vector<TokenId> output_tokens;             ///< Full generated output.
  int num_prompt_tokens = 0;                      ///< For usage accounting.
  Status status;                                  ///< Set when kError.

  static SessionResult Rejected(Status st);       ///< reason=kError.
  static SessionResult Failed(Status st);         ///< reason=kError.
  static SessionResult FromRequest(const Request& req);  // copies Output().
};

/// \brief Terminal payload handed to the sink after detokenization.
struct SessionTerminal {
  FinishReason reason;
  StopReason stop_reason;
  std::string text;                ///< Full output text (or truncated at a
                                   ///< stop string / byte cap).
  Status error;                    ///< Non-OK ⇒ HTTP error semantics (§9).
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
};

/// \brief How results leave the session. Implemented by the HTTP layer:
///        SseSink (streaming) and BufferedSink (non-streaming). Called only
///        on the pinned frontend loop, only from Session::Drain.
class SessionSink {
 public:
  virtual ~SessionSink() = default;
  /// \brief Newly stabilized text. Returns false once the write path is
  ///        dead (client gone) — the session cancels the engine request.
  virtual bool OnTextDelta(absl::string_view delta) = 0;
  /// \brief Exactly one call, last call. Reason/error map to §9.
  virtual void OnTerminal(const SessionTerminal& terminal) = 0;
};

/// \brief Per-request state machine bridging engine events to a frontend
///        loop.
///
/// Producer side (engine thread only): NotifyTokens / NotifyFinished.
/// Consumer side (pinned frontend loop only): Drain, sink calls, awaiter
/// resume. Cancel and the dispatcher are safe from any thread. All shared
/// state is guarded by a single mutex with copy-in/copy-out critical
/// sections; no engine call is ever made while holding it.
class RequestSession : public std::enable_shared_from_this<RequestSession> {
 public:
  static std::shared_ptr<RequestSession> Create(
      SessionKind kind, bool streaming, RequestId id,
      std::vector<std::string> stop_strings,
      bool skip_special_tokens, std::size_t pending_token_bound,
      std::size_t output_byte_bound,
      std::shared_ptr<Tokenizer> decode_tokenizer);  // prompt tokens are not
      // needed here: only output tokens flow through the session, and
      // usage accounting comes back in SessionResult::num_prompt_tokens.

  RequestId id() const noexcept;

  // ---- wiring (owner thread, before registration with the engine) ------
  void SetDispatcher(std::function<void()> dispatch);   // marshals to loop
  void SetAbortHook(std::function<void(RequestId)>);    // → EngineCore::Abort
  void SetSink(std::shared_ptr<SessionSink> sink);

  /// \brief Awaiter resumed (on the pinned loop) after OnTerminal ran.
  /// Used by handler coroutines that must outlive streaming (§6.2).
  class FinishAwaiter {
   public:
    bool await_ready() const noexcept;
    void await_suspend(std::coroutine_handle<> h);
    SessionTerminal await_resume();        // terminal payload, by value.
  };
  FinishAwaiter AwaitFinish();

  // ---- engine-thread side ----------------------------------------------
  /// \brief New tokens for a streaming session. Returns false when the
  ///        session wants the request aborted (cancelled client or
  ///        pending-token bound exceeded); EngineCore then aborts.
  bool NotifyTokens(absl::Span<const TokenId> tokens);
  /// \brief Terminal event (finish, rejection, or failure). Last contact;
  /// the engine drops its session reference right after.
  void NotifyFinished(SessionResult result);

  // ---- any thread --------------------------------------------------------
  /// \brief Idempotent cancellation. Marks cancelled, requests an engine
  /// abort. The terminal event (with `error` from the reason) is delivered
  /// to the sink on the next drain.
  void Cancel(SessionCancelReason reason);

  bool finished() const noexcept;          // after OnTerminal

 private:
  void Drain();                            // pinned loop: events → detok →
                                           // stop-string check → sink →
                                           // timers/awaiter resume
  // State guarded by mu_: event deque, pending_tokens_, cancelled_,
  // finished_, drain_posted_. Detokenizer + sink + counters are
  // frontend-loop-only. dispatcher_/abort_hook_ are set-once, read-only.
};
```

#### Drain — the frontend event pump

`Drain` runs on the pinned loop (invoked via the dispatcher whenever the
engine posted events):

1. Pop **all** queued events under the mutex in one batch (minimizes
   wakeups; coalescing is safe because token events are additive).
2. Streaming: push each token batch through `IncrementalDetokenizer::Push`
   → accumulate deltas → batched `sink->OnTextDelta` (batch up to
   `max_write_batch_bytes`). Check `stop_strings` against
   `detok.text()`: a hit truncates the text at the match and synthesizes a
   terminal `kStopped` (stop string), then requests an engine abort — the
   engine-side request usually finishes on its own; the abort only hurries
   it along and is race-free because `AbortRequests` ignores finished ids.
3. Check the `output_byte_bound` (`max_output_bytes`): exceed ⇒ synthesized
   terminal `kLengthCapped`.
4. Non-streaming: token events are never posted (the engine skips
   `NotifyTokens` for non-streaming sessions — the session told the core at
   submission time via the streaming flag); only the finish event carries
   `output_tokens`, decoded once with `Flush`.
5. Terminal (engine event or synthesized): build `SessionTerminal` (map
   `SessionCancelReason`→`Status` for the error field, §9), call
   `sink->OnTerminal` exactly once, resume the `FinishAwaiter` coroutine —
   its teardown (an RAII guard in the handler, §5.7) decrements
   `ServerContext::inflight`, which is why the session itself never touches
   that counter. From here the session is inert; destruction happens when
   the last `shared_ptr` (handler coroutine, connection context, posted
   functor) drops.

**Why one mutex and copy-out:** the engine thread's critical sections are
`deque::push_back` + counter arithmetic (sub-microsecond); the frontend's is
`swap(deque)`. Neither side ever calls into the other under the lock
(`abort_hook_` is invoked after unlock; `Cancel` enqueues, the engine
drains), which is what makes the design deadlock-free (§7.4).

### 5.4 `TokenizerPool` — concurrent prompt-side tokenization

`HFTokenizer` is single-thread per instance [existing contract,
`hf_tokenizer.h`]. The pool owns one instance per worker thread (prompt
side) and one per Drogon IO loop (decode side, used by session drains).
Instances are loaded once from `ModelConfig::ResolvedTokenizerDir()`.

```cpp
// include/inferx/server/tokenizer_pool.h  [proposed]
namespace inferx::server {

/// \brief What to tokenize. Exactly one payload is populated.
struct TokenizeJob {
  std::string text;                 // completions: raw prompt
  std::string messages_json;        // chat: messages array, serialized
  ChatTemplateOptions chat_options; // chat: template flags/tools/override
  EncodeOptions encode_options;

  /// Called exactly once, ON A POOL WORKER THREAD, with the prompt token
  /// ids (chat template rendered first when applicable). Callers must
  /// marshal back to their own execution context.
  std::function<void(StatusOr<std::vector<TokenId>>)> on_done;
};

/// \brief Bounded prompt-tokenization pool + per-IO-loop decode instances.
///
/// Submit is non-blocking; the queue bound is ServerConfig::
/// tokenizer_queue_limit. Workers each own a private HFTokenizer, so no
/// instance is ever used concurrently.
class TokenizerPool {
 public:
  static StatusOr<std::unique_ptr<TokenizerPool>> Create(
      const ModelConfig& model,
      std::size_t prompt_workers,     // ServerConfig::tokenizer_workers
      std::size_t queue_limit,        // ServerConfig::tokenizer_queue_limit
      std::size_t decode_instances);  // == ServerConfig::io_threads

  ~TokenizerPool();                   // stops workers (drains queue)

  /// \brief Enqueues a job. ResourceExhausted when the queue is full
  ///        (mapped to 503 by the handler).
  Status Submit(TokenizeJob job);     // any thread.

  /// \brief Decode-side tokenizer for IO-loop `index`. Each index gets a
  /// distinct instance; sessions pinned to that loop use only it.
  std::shared_ptr<Tokenizer> DecodeTokenizer(std::size_t index) const;
};

}  // namespace inferx::server
```

Implementation: `absl::Mutex` + condvar over a `std::deque<TokenizeJob>` of
capacity `queue_limit`; N worker threads; `Submit` returns
`ResourceExhausted` when full. `on_done` on the worker thread marshals via
the HTTP-layer awaiter (§4.4), which resumes the coroutine on its pinned
loop — so pool internals never learn about loops.

### 5.5 `IncrementalDetokenizer` — token ids to stable text

Built **only** on the existing `Tokenizer` interface (`Decode`,
`ConvertIdsToTokens`) — the engine and tokenizer are not modified. It
buffers a small suffix window and emits only text that is *stable* across
future tokens, which is what makes SSE deltas correct at UTF-8 boundaries
(a multibyte character split across token boundaries spans at most 4
byte-tokens; byte-level BPE piece merges likewise resolve within a few
tokens — window 16 covers both with margin, and the terminal `Flush` makes
the output exact regardless of window size).

```cpp
// include/inferx/server/detokenizer.h  [proposed]
namespace inferx::server {

inline constexpr std::size_t kDecodeWindow = 16;

/// \brief Incremental detokenizer over the public Tokenizer interface.
///
/// Emits only text stable against future tokens: after each Push, the
/// newly emitted delta is the longest prefix of Decode(tokens) that extends
/// the previously emitted text and is beyond the retained suffix window.
/// Flush emits everything (exact final text). NOT thread-safe: owned by a
/// RequestSession and used only on its pinned loop.
class IncrementalDetokenizer {
 public:
  explicit IncrementalDetokenizer(bool skip_special_tokens = true);

  /// \brief Appends tokens; emits stabilized text into `delta` (possibly
  ///        empty). Uses only the supplied decode tokenizer.
  void Push(absl::Span<const TokenId> tokens, const Tokenizer& tokenizer,
            std::string* delta);

  /// \brief Finalizes: returns all remaining text (held-back window).
  std::string Flush(const Tokenizer& tokenizer);

  /// \brief Full text emitted so far (stable prefix only).
  const std::string& text() const noexcept { return emitted_; }
  /// \brief All tokens accepted so far.
  absl::Span<const TokenId> tokens() const noexcept;

 private:
  std::vector<TokenId> tokens_;
  std::string emitted_;         ///< Stable text (stop-string search domain).
  std::size_t window_ = kDecodeWindow;
  bool skip_special_tokens_;
};

}  // namespace inferx::server
```

Implementation sketch (suffix-window prefix diff): on `Push`, decode
`tokens_[0 .. n - window)` and `tokens_[0 .. n)`; extend `emitted_` by the
common prefix that both decodes agree on past the previous emission point;
hold the rest. Cost per step is two `Decode` calls over ≤ window+1 tokens
(O(window) amortized, not O(n)). Correctness contract (unit-tested, §12):
for any token stream, `emitted_ + Flush(...)` equals
`tokenizer->Decode(all_tokens, skip_special_tokens)` exactly.

### 5.6 `openai_protocol` — protocol layer (framework-free, testable)

Namespace `inferx::server::openai`. All parsing is strict (unknown keys and
unsupported keys are 400s — same philosophy as `ServerConfig::FromJson`),
all errors carry OpenAI error bodies.

```cpp
// include/inferx/server/openai_protocol.h  [proposed]
namespace inferx::server::openai {

// ---- requests ------------------------------------------------------
struct ChatMessage {
  std::string role;                 // system | user | assistant | tool
  std::string content;              // string, or concatenated text parts
};

struct StreamOptions { bool include_usage = false; };

struct ChatCompletionRequest {
  std::string model;                // echoed back; validated against the
                                    // served name when non-empty mismatch.
  std::vector<ChatMessage> messages;
  std::optional<float> temperature, top_p, min_p, repetition_penalty,
      presence_penalty, frequency_penalty;
  std::optional<std::uint32_t> max_tokens, min_tokens;   // max_completion_
                                                        // tokens accepted too
  std::optional<std::int64_t> top_k;
  std::optional<std::uint64_t> seed;
  std::optional<bool> ignore_eos;
  std::optional<std::vector<std::string>> stop;          // strings, ints, or
  std::optional<std::vector<std::int32_t>> stop_token_ids;  // mixed list
  std::optional<std::map<std::int32_t, float>> logit_bias;
  bool stream = false;
  std::optional<StreamOptions> stream_options;
  std::string tools_json;                       // serialized tools array
  std::optional<std::string> tool_choice;
  std::optional<std::string> user;              // accepted, logged, ignored
};

struct CompletionRequest {           // /v1/completions — same sampling set
  std::string model;
  std::string prompt;                // single string only
  /* ... identical sampling/stream fields as ChatCompletionRequest ... */
};

// ---- responses -----------------------------------------------------
struct Usage { std::uint32_t prompt_tokens, completion_tokens, total_tokens; }
struct ChatCompletionResponse { /* id, object="chat.completion", created,
    model, choices[{index, message{role,content}, finish_reason}], usage */ };
struct ChatCompletionChunk    { /* streaming delta form, id="chatcmpl-…" */ };
struct CompletionResponse     { /* text_completion forms */ };
struct ApiError { std::string message, type, param, code; std::int32_t http_status; };

// ---- functions -----------------------------------------------------
/// Parses + validates. Errors are InvalidArgument with ApiError metadata
/// (message names the offending field; 400 at the edge).
// Parse from the raw request body (jsoncpp lives in the .cc only).
StatusOr<ChatCompletionRequest> ParseChatCompletion(std::string_view body);
StatusOr<CompletionRequest>     ParseCompletion(std::string_view body);

// Complete JSON bodies / SSE frame payloads (strings keep the header
// JSON-library-free).
std::string ToJson(const ChatCompletionResponse&);
std::string ToJson(const ChatCompletionChunk&);  // one SSE data payload
std::string ToJson(const CompletionResponse&);
/// {"error": {...}} body for a Status + HTTP code (§9 table).
std::string ErrorBody(std::string_view message, std::string_view type,
                      std::string_view code, std::string_view param = "");

/// Assembles engine SamplingParams: request fields override
/// ServeConfig::default_sampling (already generation-config-merged);
/// validates vocabulary-relative ids (stop/logit-bias) against the
/// tokenizer; resolves max_tokens per the table below.
Status BuildSamplingParams(const ChatCompletionRequest& req,
                           const sampling::SamplingParams& defaults,
                           const Tokenizer& tokenizer,
                           sampling::SamplingParams* out);
// (same overload for CompletionRequest)

/// Unsupported-in-v1 OpenAI fields, rejected with a clear 400 (the engine
/// cannot honor them): logprobs, top_logprobs, n, echo, suffix, best_of,
/// function_call, content parts other than {"type":"text"}.
inline constexpr std::string_view kUnsupportedFields =
    "logprobs, top_logprobs, n, echo, suffix, best_of, function_call";

}  // namespace inferx::server::openai
```

#### 5.6.4 `max_tokens` resolution

| Precedence | Source | Value |
|---|---|---|
| 1 | request `max_tokens` / `max_completion_tokens` | as sent |
| 2 | `ServeConfig::default_sampling.max_tokens` | CLI + `generation_config.json` merge, done upstream by `apps/cli/cmd/serve.cc` |
| 3 | fallback when neither set (defaults were overridden) | `ServerConfig::default_completion_max_tokens` |

After prompt encoding the handler checks
`prompt_tokens + max_tokens <= model_max_len` (`Tokenizer::ModelMaxLength()`
or the engine's effective length) — over-limit requests are rejected 400
before touching the engine, matching `InputBatch::Add`'s own check
(`InvalidArgument` when prompt > `max_model_len`) but with a better error.

### 5.7 HTTP layer (`src/server/http/`) — the Drogon adapter

Private headers (not installed): controllers, filter, sinks, awaiters,
frontend. Everything below is the complete Drogon-touching surface.

```cpp
// src/server/http/http_server.h  [proposed]
namespace inferx::server::http {

/// \brief Configures and runs the Drogon application. Owns nothing;
/// borrows ServerContext for the process lifetime (set before run()).
class HttpServer {
 public:
  /// Applies ServerConfig to drogon::app() (§4.8 table), registers the
  /// filter, controllers, and the connection callback. Idempotent.
  static Status Configure(ServerContext& ctx);

  /// Blocks in drogon::app().run() until quit(). Signals are handled by
  /// the shutdown sequence (§8), which calls quit() last.
  static void Run();

  /// Thread-safe entry from the signal handler (§8.2).
  static void BeginShutdown(ServerContext& ctx);
};

}  // namespace inferx::server::http
```

```cpp
// src/server/http/sse_sink.h  [proposed]
namespace inferx::server::http {

/// \brief Streaming sink: owns the ResponseStream after headers flush.
/// Constructed empty; Attach() is called from the newAsyncStreamResponse
/// callback (on the pinned loop). Write batches SSE `data:` frames.
/// Frames written before Attach() (a tiny prompt can finish before Drogon
/// flushes headers) are buffered and flushed on attach — Attach and Drain
/// both run on the pinned loop, so the handoff is race-free.
class SseSink : public SessionSink {
 public:
  SseSink(/* frame-builder callback supplied by openai layer */);
  void Attach(drogon::ResponseStreamPtr stream);   // loop thread
  bool OnTextDelta(absl::string_view delta) override;
  void OnTerminal(const SessionTerminal& terminal) override;  // final
      // chunk + [DONE] + close(); or error event + close().
 private:
  drogon::ResponseStreamPtr stream_;   // loop-thread-only after Attach
};

/// \brief Non-streaming sink: buffers the terminal, completes a promise
/// the handler coroutine awaits via FinishAwaiter.
class BufferedSink : public SessionSink { /* ... */ };

}  // namespace inferx::server::http
```

```cpp
// src/server/http/tokenize_awaiter.h  [proposed] — the two awaiters (§4.4)
// TokenizeAwaiter: co_await pool round-trip with pinned-loop resume.
// FinishAwaiter: declared on RequestSession (§5.3), resumed by Drain.

// src/server/http/connection_registry.h  [proposed]
// Per-connection context (TcpConnection::setContext) holding
// std::vector<std::weak_ptr<RequestSession>>; populated by handlers,
// drained (Cancel) on disconnect by the global connection callback.
```

#### Representative handler (the most important code in the layer)

```cpp
// src/server/http/openai_handlers.cc  [proposed] — chat completions
drogon::Task<> ChatCompletionsController::Handle(
    const drogon::HttpRequestPtr& req,
    std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
  auto* ctx = ServerContext::Instance();
  auto* loop = trantor::EventLoop::getEventLoopOfCurrentThread();  // pinned
  // Read-only vocab checks use this loop's private decode instance (§5.4);
  // same thread as every later use ⇒ concurrency-safe.
  const Tokenizer& tok =
      *ctx->tokenizers->DecodeTokenizer(drogon::app().getCurrentThreadIndex());

  // (1) Parse + validate — synchronous, cheap, on the IO loop.
  //     (ErrorBody plumbing helpers elided: Respond(cb, status, code)
  //     emits the §9 JSON error and co_returns.)
  auto rpc = openai::ParseChatCompletion(req->getBody());  // jsoncpp.
  if (body.is_discarded()) { Respond(cb, InvalidArgumentError("bad json"), 400); co_return; }
  auto rpc = openai::ParseChatCompletion(body);
  if (!rpc.ok()) { Respond(cb, rpc.status(), 400); co_return; }
  sampling::SamplingParams params;
  if (auto st = openai::BuildSamplingParams(*rpc, ctx->config.default_sampling,
                                            tok, &params); !st.ok()) {
    Respond(cb, st, 400); co_return;
  }
  if (ctx->shutdown != ShutdownPhase::kRunning) { RespondShutdown(cb); co_return; }
  if (ctx->inflight.fetch_add(1) >= ctx->config.server.max_inflight_requests) {
    ctx->inflight.fetch_sub(1);
    RespondRetryAfter(cb, 503); co_return;
  }
  auto inflight_guard = absl::MakeCleanup(
      [&ctx] { ctx->inflight.fetch_sub(1); });   // single decrement point,
                                                 // runs at co_return (§5.3,
                                                 // Drain step 5)

  // (2) Create the session and register with the connection (disconnect
  //     detection). Sink decided by `rpc->stream` (SseSink or BufferedSink).
  auto session = RequestSession::Create(SessionKind::kChat, rpc->stream,
                                        ctx->engine->AllocateId(),
                                        rpc->stop, /*skip_special=*/true,
                                        ctx->config.server.max_pending_tokens,
                                        ctx->config.server.max_output_bytes,
                                        ctx->tokenizers->DecodeTokenizer(
                                            drogon::app().getCurrentThreadIndex()));
  session->SetSink(MakeSink(*rpc, session));
  RegisterWithConnection(req, session);            // same-loop ⇒ race-free

  // (3) Tokenization — coroutine suspends; worker resumes us on `loop`.
  std::vector<TokenId> prompt;
  {
    auto outcome = co_await TokenizeAwaiter(ctx->tokenizers, loop,
                                            MakeTokenizeJob(*rpc));  // ⏸
    if (!outcome.ok()) { Respond(cb, outcome.status(), PoolErrorHttp(outcome.status())); co_return; }
    prompt = std::move(outcome).value();
  }
  if (session->finished()) co_return;              // client left mid-encode

  // (4) Engine submission.
  session->SetAbortHook([ctx](RequestId id) { ctx->engine->Abort(id); });
  ctx->engine->Submit({Request(session->id(), std::move(prompt),
                               std::move(params), NowMonotonicSeconds()),
                       session});
  ArmTimeouts(loop, session, ctx->config.server);  // §4.7 timers

  // (5) Deliver the initial response.
  if (rpc->stream) {
    cb(MakeStreamResponse());      // headers flush; Drogon then invokes the
                                   // newAsyncStreamResponse callback, which
                                   // Attach()es the SseSink — both events on
                                   // this loop, so ordering with (6) is safe.
  }
  // Non-streaming: no initial response; the answer is one JSON body below.

  // (6) Await terminal state; Drain has already delivered every SSE frame
  //     (or filled the BufferedSink) before resuming us.
  SessionTerminal terminal = co_await session->AwaitFinish();        // ⏸
  if (!rpc->stream) cb(MakeJsonResponse(*rpc, terminal));
  co_return;   // inflight_guard decrements here (coroutine frame teardown)
}
```

(The listing elides ~30 lines of error-body plumbing; the control flow, the
two suspension points, and the thread boundaries are exactly as shown. The
completions controller is the same shape with `CompletionRequest` and
text-completion chunk frames.)

`/v1/models`, `/health`, `/metrics` are plain synchronous handlers:
`/v1/models` returns the served name from `ServerContext`; `/health` returns
`{"status":"ok"}` 200 while `shutdown == kRunning` and 503 during drain;
`/metrics` returns `SchedulerStats` (from `ctx->engine->Stats()`) plus
server counters (inflight, uptime) as JSON.

### 5.8 `RunServe` — composition root and `ServeConfig::Validate`

```cpp
// src/server/serve.cc  [proposed — the file exists, empty, today]

Status ServeConfig::Validate() const {
  INFERX_RETURN_IF_ERROR(server.Validate());
  INFERX_RETURN_IF_ERROR(model.device.Validate());   // the model-level check
  INFERX_RETURN_IF_ERROR(cache.Validate());
  INFERX_RETURN_IF_ERROR(parallel.Validate());
  INFERX_RETURN_IF_ERROR(default_sampling.Validate());
  return OkStatus();
}

Status RunServe(const ServeConfig& config) {
  INFERX_RETURN_IF_ERROR(config.Validate());
  INFERX_LOG(INFO) << "inferx serve: model=" << config.model.model_dir;

  // Construction order (each step fails fast; teardown is exact reverse).
  // 1. Tokenizers (prompt pool + per-IO-loop decode instances).
  // 2. EngineCore::Create — synchronous model load/profile/warm-up.
  // 3. ServerContext assembly (config copy, served name, max len).
  // 4. HttpServer::Configure — Drogon app setup, routes, filter.
  // 5. HttpServer::Run — blocks in app().run(); returns after quit().

  // Teardown after Run returns (§8.4): engine->RequestStop() + AbortAll()
  // + WaitStopped(); tokenizers destroyed; ServerContext destroyed.
  return OkStatus();
}
```

Initialization sequence with timing and failure semantics: §6.1.

---

## 6. Complete execution flow

The ten stages required by the brief, each with classes, methods, files, and
explicit sync/async/thread-boundary annotations. Call stacks use this
notation: `[main]` main thread (Drogon main loop), `[io-N]` Drogon IO loop
thread N, `[eng]` engine thread, `[tok-J]` tokenizer worker J.
**⏸** marks a coroutine suspension point; **⚡** an async boundary
(queue/post); **⏳** a blocking call.

### 6.1 Stages 1–4: initialization

```mermaid
sequenceDiagram
    participant M as [main] RunServe
    participant T as TokenizerPool
    participant E as EngineCore/Worker
    participant D as drogon::app()

    M->>M: ServeConfig::Validate() (serve.h/serve.cc)
    M->>T: TokenizerPool::Create(model, workers, limit, io_threads)
    T-->>M: N prompt workers + io_threads decode instances
    M->>E: EngineCore::Create(model, cache, sched, exec, parallel, eos)
    E->>E: Worker::Create → InitDevice → LoadModel  ⏳ (weight load)
    E->>E: DetermineAvailableMemory → InitializeFromConfig → WarmUp  ⏳
    E->>E: Scheduler(cfg, eos, runner->Attention())
    E-->>M: engine thread started (RunLoop, idle on condvar)
    M->>M: ServerContext built; instance_ = &ctx
    M->>D: HttpServer::Configure — setThreadNum/addListener/limits
    M->>D: registerFilter + setConnectionCallback + setTermSignalHandler
    M->>D: app().run()  ⏳ blocks; IO loops start; routes live
    Note over M,D: steady state — §6.2 onward
```

*D2 — Server initialization and model loading.*

Stage-by-stage:

1. **Server initialization and Drogon configuration** — `RunServe`
   (`src/server/serve.cc` [proposed]) validates, builds pools, then
   `HttpServer::Configure` applies `ServerConfig` to `drogon::app()`
   purely programmatically (§4.8): `setThreadNum(server.io_threads)`,
   `addListener(host, port)`, `setClientMaxBodySize(body_limit)`,
   `setMaxConnectionNum(max_connections)`,
   `setIdleConnectionTimeout(keepalive_idle_timeout)`, filter registration,
   global connection callback, signal handlers. No config file, no plugins,
   no ORM, no static file serving.
2. **Model loading and engine initialization** — `EngineCore::Create`
   (`src/server/engine_core.cc` [proposed]) on `[main]`, **blocking**:
   `Worker::Create` / `ModelRunner::CreateGroup` run device init, weight
   load, memory profiling, KV-cache allocation, warm-up (all existing
   engine lifecycle code, `src/engine/model_runner.cc:546-576`). Blocking
   here is correct: nothing is listening yet.
3. **Scheduler and worker initialization** — same step: `Scheduler` is
   constructed with `SchedulerConfig`, EOS ids (from the tokenizer's
   `EosTokenId()`), and `runner->Attention()`; failure hooks installed
   (`Worker::SetFailureHooks`). The engine thread starts and parks on the
   mailbox condvar (`[eng]`, no busy wait).
4. **HTTP listener startup and route registration** — controllers
   self-register statically (Drogon's `HttpController` mechanism runs
   before `main`); `app().run()` starts IO loops and the acceptor. From
   here to `quit()`, handlers may fire on `[io-N]`.

Failure semantics: any step before `run()` fails ⇒ destroy what was built,
return the `Status` (CLI prints it, exit non-zero). Nothing half-listens.

### 6.2 Stages 5–6: request intake

For `POST /v1/chat/completions` (streaming shown; non-streaming identical
through step 5):

```
[io-3]  Drogon parses request, routes:  (lib/src/HttpServer.cc:276)
[io-3]  BearerAuthFilter::doFilter                 sync
[io-3]  ChatCompletionsController::Handle          coroutine starts (form 2)
[io-3]    openai::ParseChatCompletion(json)        sync, CPU-µs
[io-3]    openai::BuildSamplingParams(...)         sync
[io-3]    ServerContext admission checks           sync atomics
[io-3]    RequestSession::Create(kind, streaming, …, decode_tokenizer[3])
[io-3]    RegisterWithConnection(req, session)     sync (same-loop ⇒ safe)
[io-3]    TokenizerPool::Submit(job)               ⚡ enqueue, returns now
[io-3]    ⏸ co_await TokenizeAwaiter               coroutine suspends
[tok-1]  Encode / ApplyChatTemplate                sync on worker
[tok-1]  job.on_done(tokens)                       ⚡
[tok-1]    loop->queueInLoop(resume)               ⚡ marshal to [io-3]
[io-3]  coroutine resumes                          (suspension point 1 end)
[io-3]    prompt length + max_tokens checks        sync
[io-3]    session->SetAbortHook(engine->Abort)     sync
[io-3]    EngineCore::Submit({Request(id, prompt, params), session})  ⚡
[eng]      mailbox push + condvar notify           ⚡ wakes engine thread
[io-3]    ArmTimeouts(loop, session)               runAfter timers ⚡
[io-3]    cb(MakeStreamResponse())                 sync — headers flush
[io-3]    ⏸ co_await session->AwaitFinish()        coroutine suspends
```

Stages 5 (parsing/validation) and 6 (creation/submission) per the brief map
to the `[io-3]` block: parsing and validation are synchronous and cheap;
creation is synchronous; submission to the scheduler is **asynchronous via
the mailbox** — the actual `Scheduler::AddRequest` happens on `[eng]`
(§5.2 loop step 1), which is also where queue-full rejection is detected
and fed back as `NotifyFinished(Rejected)`.

The `Request` object is *constructed* on `[io-3]` (plain value object) and
*moved* through the mailbox into the engine — after submission the frontend
holds no reference to it; the session's `id()` is the only handle.

### 6.3 Stages 7–8: scheduling, execution, result collection, response

```mermaid
sequenceDiagram
    participant IO as [io-3] pinned loop
    participant E as [eng] engine thread
    participant S as Scheduler
    participant R as ModelRunner
    participant SS as RequestSession

    Note over E: woken by Submit's condvar notify
    E->>S: AddRequest(Request)  (admission; may reject → NotifyFinished)
    loop while HasRequests
        E->>S: Schedule() → SchedulerOutput
        E->>R: ExecuteModel(plan)  ⏳ GPU step (synchronous, even TP)
        E->>S: UpdateFromOutput(plan, result)
        E->>SS: NotifyTokens(samples[i].token_ids)  (streaming only)
        SS-->>E: ok / abort-request (slow client)
        E->>SS: NotifyFinished(SessionResult)  for PopFinished()
        SS--)IO: dispatcher → loop->queueInLoop(Drain)  ⚡
        IO->>IO: Drain: detok.Push → deltas → SseSink.OnTextDelta
        IO->>IO: stop-string check; byte cap check
        IO->>IO: ResponseStream::send(frame)  (thread-safe write)
    end
    IO->>IO: OnTerminal → final chunk + [DONE] + close()
    IO->>IO: resume FinishAwaiter coroutine (it co_returns)
```

*D3 — HTTP request processing and inference execution (streaming).*

Thread-boundary ledger for one streaming request:

| Operation | Thread | Blocking? |
|---|---|---|
| JSON parse, validation, session create, timers | io-3 | sync, µs |
| Encode + chat template | tok-1 | sync on worker; invisible to io/eng |
| `Scheduler::AddRequest/Schedule/UpdateFromOutput` | eng | sync, CPU-µs |
| `ExecuteModel` (GPU step, TP joins) | eng | **sync/long** — this is the only long operation in the system, and it lives on its own thread by design |
| `NotifyTokens`/`NotifyFinished` | eng | sync, mutex-guarded push |
| `queueInLoop` marshal | eng→io-3 | ⚡ async post |
| Detokenize deltas, SSE frame build, `stream->send` | io-3 | sync, µs (bounded by `max_write_batch_bytes`) |
| Timers (queue wait, deadline, write stall) | io-3 | fire on loop |
| `app().run()` accept/parse for other connections | any io-N | never blocked by any of the above |

### 6.4 Asynchronous request/response flow (event-centric view)

```mermaid
flowchart LR
    subgraph ENG["engine thread"]
        B["mailbox drain<br/>(absl::Mutex + condvar)"]
        X["ExecuteModel step"]
        F["PopFinished"]
    end
    subgraph SESSM["RequestSession (one mutex)"]
        Q["event deque<br/>pending_tokens_"]
        ST["cancelled_ / finished_"]
    end
    subgraph LOOP["pinned IO loop"]
        DSP["dispatcher<br/>queueInLoop"]
        DR["Drain<br/>detok → stop-strings → cap"]
        SINK["SseSink / BufferedSink"]
        AW["FinishAwaiter<br/>coroutine resume"]
        TIM["runAfter timers"]
    end

    B --> X --> F
    X -->|"NotifyTokens (push)"| Q
    F -->|"NotifyFinished (push)"| Q
    Q -->|"dispatch (post)"| DSP --> DR --> SINK
    DR --> AW
    TIM -->|"Cancel(reason)"| ST
    SINK -->|"send()==false"| ST
    ST -->|"abort hook → EngineCore::Abort"| B
```

*D4 — Asynchronous request and response flow.* Every arrow crossing a
subgraph boundary is an async handoff (mutex push or loop post); nothing
inside a subgraph blocks waiting for another.

Non-streaming differs in exactly two ways: the engine skips `NotifyTokens`
(session registered as non-streaming), and `Drain` runs once on
`NotifyFinished` — decoding the whole output with `Flush` and completing
the `BufferedSink`, whose terminal the handler coroutine turns into the
single JSON response (suspension point 2).

### 6.5 Stage 9: request completion, cancellation, cleanup

- **Normal completion:** `[eng]` `PopFinished` → `NotifyFinished(result)` →
  registry erase (engine drops its `shared_ptr`) → `[io-3]` `Drain` →
  `OnTerminal` (final SSE chunk, `[DONE]`, `close()`) → `inflight--` →
  coroutine resumes and returns (frame freed; last `shared_ptr` may drop
  here or when the posted functor drains) → timers cancelled.
- **Cancellation:** any detection path (`send()==false`, disconnect
  callback, timeout timers, shutdown) → `Cancel(reason)` → abort hook →
  mailbox → `[eng]` `AbortRequests` → next `PopFinished` carries
  `kAborted` → same drain path with an error terminal (for timeouts) or a
  silent close (client gone). The cancel-vs-finish race and why it is safe:
  §8.1.
- **Engine rejection/failure:** `NotifyFinished(Rejected/Failed)` — same
  drain; the handler translates the `Status` per §9 (if headers were
  already flushed, the error travels as an SSE error event).
- **Resource cleanup everywhere:** the session is the resource owner;
  engine-side KV blocks were already freed by the scheduler's own finish
  path (`UpdateFromOutput` frees finished requests' blocks — existing
  behavior); timers hold `weak_ptr` and expire harmlessly after finish.

### 6.6 Stage 10: graceful shutdown — summary (full treatment §8)

Signal → drain inference (reject new, finish old, abort stragglers) → stop
engine thread → stop pools → `app().quit()` → reverse-order destruction →
`RunServe` returns.

---

## 7. Concurrency and resource management

### 7.1 Thread inventory and the concurrency model

```mermaid
flowchart TB
    subgraph PROC["inferx serve process"]
        subgraph MAIN["main thread — RunServe → drogon::app().run()"]
            ML["main loop: timers, signal handling"]
        end
        subgraph IOG["Drogon IO loops (io_threads ≤ 4)"]
            IO1["io-0: HTTP parse · handlers · Drain · SSE send · timers"]
            IO2["io-1: …"]
            IO3["io-k: … (connection k pinned)"]
        end
        subgraph ENG["engine thread (1)"]
            EL["mailbox drain → Schedule → ExecuteModel → UpdateFromOutput<br/>→ Notify* fan-out"]
        end
        subgraph TOK["tokenizer workers (tokenizer_workers, default 2)"]
            TW1["tok-0: Encode / chat template (private HFTokenizer)"]
            TW2["tok-1: …"]
        end
    end

    IO1 -- "Submit/Abort (mutex+condvar)" --> EL
    IO2 -- "Submit/Abort" --> EL
    IO3 -- "Submit/Abort" --> EL
    EL -- "queueInLoop(dispatch) ⚡" --> IO1
    EL -- "queueInLoop ⚡" --> IO3
    IO1 -- "pool.Submit (mutex)" --> TW1
    IO2 -- "pool.Submit" --> TW2
    TW1 -- "on_done → queueInLoop(resume) ⚡" --> IO1
    ML -- "BeginShutdown" --> IO1
```

*D5 — Threading and concurrency model.* Every inter-thread arrow is either a
mutex-guarded queue handoff or a `queueInLoop` post; there is no shared
mutable state outside the labeled components.

The model in one paragraph: **each thread owns its data; communication is
queue-shaped.** Drogon IO loops own connections, handler coroutines,
sessions' frontend halves, timers, and sinks. The engine thread owns every
engine object and the session registry. Tokenizer workers own their
tokenizer instance and one job at a time. The two crossing points —
`EngineCore`'s mailbox and `RequestSession`'s event deque — are the only
mutexes in the system (plus the pool's job queue).

### 7.2 Ownership and lifetime table

| Object | Owner | Lifetime | Touchable by |
|---|---|---|---|
| `ServerConfig` copy, served name | `ServerContext` (stack of `RunServe`) | whole serve run, nests `app().run()` | any (immutable / atomics) |
| `ModelRunner`, `Worker`s, `Scheduler`, KV cache | `EngineCore` (unique_ptr) | `EngineCore` lifetime; engine thread only | `[eng]` exclusively |
| Engine session registry (`id → shared_ptr<RequestSession>`) | `EngineCore` | entries added at admission, erased at terminal event | `[eng]` exclusively |
| `RequestSession` | `shared_ptr`: engine registry + handler coroutine frame + connection context + posted functors | last reference drops after terminal delivery | engine side `[eng]`; frontend side `[io-N]`; mutex between |
| `IncrementalDetokenizer` | inside `RequestSession` | session frontend half | pinned loop only |
| `ResponseStreamPtr` | `SseSink` | from `newAsyncStreamResponse` callback until `close()`/destruction | pinned loop only (send itself any-thread-safe) |
| Prompt `HFTokenizer` instances | `TokenizerPool` workers | pool lifetime | owning worker only |
| Decode `HFTokenizer` instances (`io_threads` of them) | `TokenizerPool` | pool lifetime | sessions pinned to the matching loop (index = `app().getCurrentThreadIndex()` captured at session creation) |
| Handler coroutine frame | Drogon binder (form 2: awaited by binder) | until `co_return` after terminal | its IO loop |
| Timers (`runAfter`) | trantor loop, holding `weak_ptr<RequestSession>` | cancelled at terminal or fire once | pinned loop |
| `ServerContext::instance_` | set by `RunServe`, cleared by `~ServerContext` | strictly nests handlers | any |

Destruction thread note: a `RequestSession`'s last reference may drop on
`[eng]` (registry erase) — harmless, because the class holds no
loop-affine resources; `SseSink` (which does) is always owned on the
frontend side (coroutine frame / connection context) and is destroyed on
the pinned loop.

### 7.3 Synchronization inventory

| Primitive | Protects | Holders |
|---|---|---|
| `EngineCore::mu_` (`absl::Mutex` + `Await` condvar) | mailbox vectors, stats snapshot | `[any]` producers (push, notify); `[eng]` consumer (swap-out) |
| `RequestSession::mu_` | event deque, `pending_tokens_`, `cancelled_`, `finished_`, `drain_posted_`, awaiter handle | `[eng]` `Notify*` (push, sub-µs); `[io]` `Drain`/`Cancel` (swap/check) |
| `TokenizerPool` mutex + condvar | job deque, stop flag | `[any]` `Submit`; `[tok-J]` workers |
| `std::atomic<size_t> ServerContext::inflight` | admission counting | handlers (inc), Drain (dec) |
| `std::atomic<ShutdownPhase>` | drain signaling | any |

That is the complete list. Notably: **no lock guards any engine call** and
**no lock is held across a thread post** — the two rules that keep the
system deadlock-free.

### 7.4 Race, deadlock, and use-after-free prevention

- **Data races on engine state:** impossible by construction; the engine
  thread is the only thread with pointers to `Scheduler`/`ModelRunner`
  (`EngineCore` members never leak).
- **Sessions:** every field is either mutex-guarded (shared) or
  frontend-loop-only (detok, sink, counters). The mutex discipline is
  copy-in/copy-out; neither side calls the other while holding it
  (`Cancel` invokes the abort hook *after* unlocking; `NotifyTokens`
  returns a bool instead of calling back).
- **Deadlocks:** the lock graph has two nodes with no cycles — `EngineCore::mu_`
  and `RequestSession::mu_` are never held together (verify by inspection:
  `EngineCore::RunLoop` takes `mu_` only around mailbox swap/stats publish;
  `Notify*` is called outside that scope). The pool mutex is leaf-only.
- **Use-after-free:** sessions are `shared_ptr` with the registry drop
  ordered *after* the terminal event is queued, and posted functors own
  references. Timers use `weak_ptr`. `ServerContext::instance_` nesting is
  strict (set before `run()`, cleared after `quit()` returned, and handlers
  cannot run outside that window). The `ResponseStream` is owned by the
  sink on the loop; `send()` is internally thread-safe and returns `false`
  after connection death.
- **Lost wakeups:** every producer pushes *then* notifies (condvar), or
  pushes *then* `queueInLoop`s (session dispatch); `Drain` re-checks the
  deque emptiness under the mutex before parking state, and a
  `drain_posted_` flag prevents both missed and duplicate posts.
- **Coroutines:** resume happens only via the pinned loop
  (`queueInLoop(handle)`), so a coroutine's frame is touched by exactly one
  thread — its suspension thread — at a time. No coroutine ever runs on
  `[eng]` or `[tok-J]`.

### 7.5 What coroutines do **not** make asynchronous (blocking inventory)

Stated plainly, because coroutine code that blocks is the classic failure:

| Operation | Where it lives | Why it's off the hot paths |
|---|---|---|
| Model load / profile / warm-up | `[main]` before `run()` | nothing is listening yet |
| `ExecuteModel` (GPU step) | `[eng]` | the engine thread's entire job |
| `Encode` / `ApplyChatTemplate` (Rust tokenizer, CPU) | `[tok-J]` | pool; `co_await`ing it from a handler would otherwise **block the IO loop** despite being inside a coroutine |
| Blocking JSON parse of a 4 MiB body | `[io-N]`, accepted | bounded by `body_limit`; measured in low ms worst-case, µs typical; identical to any framework |
| Detokenize + SSE frame build | pinned loop | µs-scale, bounded by `max_write_batch_bytes` |
| Mutex waits (`Notify*`, mailbox) | `[eng]`/`[io-N]` | sub-µs critical sections by design |

The one place a naive coroutine design would silently block an event loop —
"just `co_await` the tokenizer / engine in the handler" — is exactly why
`TokenizerPool` and `EngineCore` exist as threads. A `co_await` on a
`Task<>` that wraps blocking code still blocks the awaiting thread.

---

## 8. Cancellation and graceful shutdown

### 8.1 Cancellation semantics (one mechanism, many triggers)

Triggers: client disconnect (connection callback), mid-stream write failure
(`send()==false`), `queue_wait_timeout`, `request_timeout`,
`stream_write_timeout`, slow-client pending bound, stop-string hit (requests
an abort but reports a *successful* stop), server drain, engine failure.

All funnel into `RequestSession::Cancel(reason)` / engine-side abort
request, both idempotent. **The cancel-vs-finish race** (frontend cancels
while `[eng]` is delivering the terminal event, or vice versa) is resolved
by the session mutex: terminal delivery is exactly-once — first terminal
event (engine finish, synthesized stop-string/byte-cap terminal, or
cancel-derived error terminal) wins; later ones are dropped. Engine-side,
`Scheduler::AbortRequests` ignoring unknown ids means a late abort for a
finished request is a no-op. There is no interleaving that produces a
double response or a missing one.

`cancel_grace` (5 s) bounds how long a cancelled-but-running GPU step may
keep resources: it is the deadline after which `AbortAll`-style forced
cleanup happens during shutdown (a step in flight when cancel arrives
completes first — preemption of a single in-flight step is not supported by
the engine and not attempted).

### 8.2 Shutdown state machine

```mermaid
stateDiagram-v2
    [*] --> kRunning
    kRunning --> kDraining : SIGTERM/SIGINT → handler posts BeginShutdown<br/>on main loop
    kDraining --> kDraining : handlers reject new inference (503);<br/>in-flight sessions keep streaming;<br/>runAfter(drain_timeout) watchdog
    kDraining --> kCancelling : inflight==0 OR drain_timeout fired
    kCancelling --> kCancelling : Cancel(kShutdown) every live session;<br/>EngineCore::AbortAll; wait ≤ cancel_grace
    kCancelling --> kEngineStop : all sessions terminal
    kEngineStop --> kQuit : RequestStop → engine drains mailbox,<br/>aborts remainder, thread exits (WaitStopped)
    kQuit --> [*] : TokenizerPool destroyed; ServerContext destroyed;<br/>app().quit() was called → run() returns;<br/>RunServe returns OK
    kRunning --> kEngineStop : engine failure hook<br/>(bypasses drain: nothing left to serve)
```

*D6 — Cancellation and graceful shutdown.*

Sequence details:

1. **Signal capture.** `app().setTermSignalHandler` / `setIntSignalHandler`
   are installed by `HttpServer::Configure`. The handler body is minimal
   and signal-safe: set nothing but `app().getLoop()->queueInLoop(
   [&]{ HttpServer::BeginShutdown(ctx); })`. Drogon invokes the handler
   outside our control's thread; posting to the main loop serializes it.
2. **Drain (`kDraining`).** `shutdown = kDraining`; `/health` and inference
   handlers begin returning 503 for new work; in-flight sessions continue
   to completion. Watchdog `runAfter(drain_timeout)`.
3. **Cancel (`kCancelling`).** Every live session gets
   `Cancel(kShutdown)`; `EngineCore::AbortAll()`; wait (bounded by
   `cancel_grace`) for all sessions to reach terminal — streams emit an SSE
   error event (`server shutting down`) and close; non-streaming get 503
   JSON if their response had not started.
4. **Engine stop.** `RequestStop()` → engine thread finishes the current
   step, drains the mailbox (delivering terminal events), exits;
   `WaitStopped()` joins.
5. **Frontend quit.** `app().quit()` — listeners stop, loops quit and join.
   Because all sessions are terminal, no stream can be mid-write; Drogon's
   lack of in-flight draining (§4.1) is therefore not a gap for us.
6. **Destruction (reverse of §6.1).** Tokenizer pool → engine core →
   context. `RunServe` returns `OkStatus` (or the engine-failure `Status`
   on the failure path; per `serve.h`'s contract, a shutdown error means
   the supervisor terminates the process rather than destroying the
   engine).

---

## 9. Error handling and status mapping

`inferx::Status` (absl) is the engine vocabulary; the edge maps it once:

| Condition (origin) | Status / signal | HTTP | OpenAI `code` |
|---|---|---|---|
| Malformed JSON, unknown/unsupported field, bad sampling values, prompt too long (`openai_protocol`) | `InvalidArgument` | 400 | `invalid_request_error` |
| Missing/invalid bearer token | — (filter) | 401 | `invalid_request_error` |
| Engine queue full (`Scheduler::AddRequest` → `NotifyFinished(Rejected)`) | `ResourceExhausted` | 429 | `rate_limit_exceeded` |
| `max_inflight_requests` exceeded (handler atomic) | — | 503 + `Retry-After` | `server_error` |
| `tokenizer_queue_limit` exceeded (`TokenizerPool::Submit`) | `ResourceExhausted` | 503 | `server_error` |
| `queue_wait_timeout` (timer) | `ResourceExhausted("queue_timeout")` | 503 (or SSE event) | `timeout` |
| `request_timeout` (timer) | `DeadlineExceeded` | 504 (or SSE event) | `timeout` |
| Body over `body_limit` (Drogon pre-handler) | — | 413 | — |
| Header over `header_limit` (approximate, §4.8) | — | 431 | — |
| Engine execution failure (failure hook) | sticky `Status` | 500 (or SSE `server_error` event) | `server_error` |
| Client disconnected / aborted | `kAborted` | (response already impossible) | — |
| Normal EOS / stop token / stop string | `kStopped` | 200 | `stop` |
| `max_tokens` / byte cap / model length | `kLengthCapped` | 200 | `length` |

Error bodies are OpenAI-shaped: `{"error": {"message", "type", "param",
"code"}}` via `openai::ErrorBody`. 429-vs-503 follows the split already
documented in `ServerConfig` (engine admission = 429; frontend overload =
503 + `Retry-After`).

Propagation rules: engine errors surface through the session as
`SessionTerminal::error`; handler-side parse errors go straight to `cb`;
**no handler ever throws** (exceptions at the Drogon boundary invoke its
generic 500 handler; we keep the layer exception-free, matching the
engine's `Status` discipline).

---

## 10. Design rationale and alternatives

### 10.1 Why Drogon, and why it fits this server

- **The requirement profile is exactly Drogon's core:** many long-lived,
  mostly-idle SSE connections plus small JSON POSTs, on a handful of epoll
  loops; no ORM, no templating, no file serving. Drogon's cost is its
  routing+connection core, which is what we want; the rest is compile-time
  excluded (§11.2).
- **Async streams match LLM streaming** (`newAsyncStreamResponse`): a
  chunked writer that is thread-safe to feed from the engine side and
  detects client death on `send()` — the two properties an SSE token
  stream needs, with no custom connection manager.
- **C++20 coroutine handler forms** (verified in `HttpBinder.h`) give the
  request lifecycle a linear, readable shape (§5.7 handler) without a
  userland event loop.
- **Programmatic configuration** keeps `ServerConfig` the single source of
  truth; no second config file format to validate, pin, or document.
- It is already vendored and pinned (`third_party/drogon`, submodule),
  builds with the project's toolchain (C++23), and is header-compatible
  with the abseil/fmt ecosystem the project uses.

### 10.2 Why an in-process engine thread (not vLLM's separate core process)

vLLM V1 isolates the engine in a separate process because its frontend is
Python: the GIL, GC pauses, and crash isolation justify IPC. InferX's
frontend is C++ on Drogon loops with microsecond-scale work; a mutex and a
condvar handoff is ~an order of magnitude cheaper than serialization, keeps
`SchedulerStats` a function call away for `/metrics`, and keeps the failure
domain argument symmetric (a C++ frontend crash kills the process anyway).
When (and only when) multi-replica data parallelism arrives does a
process-split become worth revisiting.

### 10.3 Rejected alternatives (and why)

| Alternative | Rejected because |
|---|---|
| Keep/extend the previous Beast-based server | Removed upstream; reimplementing connection management, routing, and chunked encoding duplicates a maintained framework (the brief explicitly forbids this) |
| `app().registerHandler` lambdas instead of controllers | Equivalent function, but loses macro-checked method/path/filter constraints and scatters routing; a set-once context pointer is a smaller cost than routing-by-lambdas |
| Per-token coroutine loops (`co_await` each token) | One coroutine wakeup per token with no added expressiveness; the drain design batches naturally and keeps coroutine count at one per request |
| Detokenize on the engine thread | Adds per-token CPU (Rust tokenizer calls) inside the step loop — directly inflates inter-token latency for all batch-mates (vLLM made the same move out of the core) |
| Stop-string detection in the engine/scheduler | The engine sees tokens, not text; moving detection there means importing a tokenizer into the engine library — an inverted dependency. Frontend detection + abort achieves the semantics with zero engine changes |
| Busy-poll engine loop (à la `worker_main`'s 5 ms) | Condvar wakeup exists in-process; polling burns a core or adds up-to-5 ms latency to every admission |
| Request-drain timeout support in the transport (custom `header_read`/`body_read` handlers) | Trantor owns socket reads; wrapping them means patching the framework. Config fields stay honored as documented no-ops rather than dragging in framework forks |
| io_uring / custom event loop | Explicitly out of scope per the brief; trantor's epoll loops are the floor |
| `/metrics` in Prometheus text format | No scraper exists in-tree today; JSON via `HttpResponse::newHttpJsonResponse` is trivial with jsoncpp; the counters come from `SchedulerStats` either way |

### 10.4 Complexity budget

The design adds **five framework-free classes and one Drogon adapter file
set** to a codebase that already contains the hard parts (scheduler,
runner, cache, tokenizer). Every queue in the system is bounded and has a
typed overflow behavior; every thread has a single sentence describing what
it owns; every cross-thread edge appears in exactly one diagram (D4/D5).
The intended reading of this document is that there is no place left where
an implementer must invent a mechanism — only fill in straightforward
bodies.

---

## 11. Build system and file layout

### 11.1 File layout

```
include/inferx/server/
  serve.h                        # Public surface: ServeConfig + RunServe
src/server/                      # Internal headers beside implementations
  serve.cc                       # Construction, startup, teardown
  server_context.{h,cc}          # Service references and server state
  engine_core.{h,cc}             # Engine thread, submission/abort mailbox
  request_session.{h,cc}         # Per-request lifecycle, result delivery
  tokenizer_pool.{h,cc}          # Prompt workers, decode instances
  detokenizer.{h,cc}             # Incremental text decoding
  openai_protocol.{h,cc}         # API types, validation, JSON, params
  CMakeLists.txt
  http/                          # The only Drogon-aware code
    http_server.{h,cc}           # Drogon configuration, route registration
    openai_handlers.{h,cc}       # Chat/completions/models, shared flow
    system_handlers.{h,cc}       # Health and metrics
    auth_filter.{h,cc}           # Authentication, HTTP rejection
    connection_registry.{h,cc}   # Connection-to-request cancellation
    sse_sink.{h,cc}              # SSE buffering, writes, closure
    tokenize_awaiter.h           # Tokenizer completion → IO loop resume
tests/server/
  fake_tokenizer.h
  openai_protocol_test.cc  detokenizer_test.cc  request_session_test.cc
  tokenizer_pool_test.cc   engine_core_test.cc
  http/sse_sink_test.cc    [handler/shutdown tests to follow]
```

Only `serve.h` is public. The remaining headers are consumed by the
server implementation and by tests through a private source include path
(`${PROJECT_SOURCE_DIR}/src`), so `RequestSession`, `ServerContext`, and
pool internals stay free to change.

`src/server/CMakeLists.txt` (as built):

```cmake
inferx_add_library(
  NAME server
  SRCS serve.cc server_context.cc detokenizer.cc tokenizer_pool.cc
       request_session.cc engine_core.cc openai_protocol.cc
       http/http_server.cc http/openai_handlers.cc http/system_handlers.cc
       http/auth_filter.cc http/sse_sink.cc http/connection_registry.cc
  PRIVATE_INCLUDE_DIRS ${PROJECT_SOURCE_DIR}/src
                       ${PROJECT_SOURCE_DIR}/src/server
  DEPS inferx::engine inferx::tokenizer inferx::config inferx::core
       absl::status absl::statusor absl::strings absl::synchronization
       absl::time absl::flat_hash_map
  PRIVATE_DEPS Drogon::Drogon)
```

### 11.2 Wiring Drogon into `cmake/InferXDependencies.cmake`

```cmake
# Drogon 1.9.14 — pinned checkout at third_party/drogon.
#
# Drogon depends on jsoncpp throughout its API (Json::Value). Preferred
# source: the system package (`sudo apt install libjsoncpp-dev`); until
# that is installed, InferXDependencies.cmake falls back to a user-local
# extraction of the same apt package at ~/.local/opt/jsoncpp-dev/usr.
find_package(jsoncpp QUIET CONFIG)
# ... fallback prefix append (see cmake/InferXDependencies.cmake) ...
set(BUILD_CTL OFF CACHE BOOL "" FORCE)          # no drogon_ctl
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_ORM OFF CACHE BOOL "" FORCE)          # no postgres/mysql/sqlite/redis
set(BUILD_BROTLI OFF CACHE BOOL "" FORCE)       # responses are SSE/JSON
set(BUILD_YAML_CONFIG OFF CACHE BOOL "" FORCE)  # programmatic config only
set(USE_SUBMODULE ON CACHE BOOL "" FORCE)       # trantor from the checkout
set(TRANTOR_USE_TLS "none" CACHE STRING "" FORCE)  # no TLS termination in v1
set(BUILD_C-ARES OFF CACHE BOOL "" FORCE)       # no outbound client usage
add_subdirectory(third_party/drogon EXCLUDE_FROM_ALL)
# Consumed as the exported alias target: Drogon::Drogon
```

Two build shims live in `cmake/` (both prefer a real system package when
one is installed):

- **jsoncpp** — no vendored copy; the system package is preferred, with
  the user-local apt extraction as the non-root fallback (above).
- **uuid** — drogon requires libuuid on Linux
  (`find_package(UUID REQUIRED)`); with no `uuid-dev` installed,
  `cmake/FindUUID.cmake` falls back to a small header-only RFC-4122-v4
  shim at `cmake/uuid_shim/`.

(Option names verified against `third_party/drogon/CMakeLists.txt:7-15` and
`trantor/CMakeLists.txt:5`; alias `Drogon::Drogon` at drogon's
`CMakeLists.txt:146`. The checkout is already pinned as a submodule in
`.gitmodules`, so the dependency-pinning story needs no new mechanism.)

### 11.3 Dependency-direction guards

```cmake
inferx_assert_not_linked(FROM inferx_engine FORBIDDEN inferx_server)
inferx_assert_not_linked(FROM inferx_tokenizer FORBIDDEN inferx_server)
```

plus a source-level convention enforced by review (and easily scripted):
`grep -rl "drogon/\|trantor/" include/ src/ --exclude-dir=http` returns
nothing outside `src/server/http/`.

---

## 12. Testing strategy

| Suite (in `tests/server/`) | What it pins down |
|---|---|
| `openai_protocol_test` | strict parse (unknown/unsupported keys → 400 metadata), sampling-params assembly incl. the `max_tokens` table, error bodies, chunk/response JSON shapes (golden files) — pure functions, no Drogon |
| `detokenizer_test` | delta correctness vs. whole-`Decode` oracle over real Qwen3 token artifacts (UTF-8 splits, special tokens, `skip_special_tokens`), stop-window stability, `Flush` exactness |
| `request_session_test` | event ordering, pending bound → abort signal, cancel-vs-finish exactly-once (simulated engine thread), byte cap, stop strings |
| `tokenizer_pool_test` | queue bound → `ResourceExhausted`, per-worker instance isolation, decode-instance indexing |
| `engine_core_test` | with the real engine (GPU-gated like existing `tests/integration/models/`): submit → token events → finish; abort idempotence; queue-full rejection; idle wakeup latency (submit during idle wakes engine < 1 ms) |
| `http_integration_test` | end-to-end against a live `RunServe` on localhost: chat/completions streaming and not, disconnect mid-stream cancels (engine `num_finished` incl. abort), timeouts, auth, `/health` during drain, SIGTERM drain |

GPU-independent suites (all but `engine_core_test`, `http_integration_test`)
run in the default unit-test tier; GPU suites join the existing
integration tier gated by `INFERX_ENGINE_ENABLED`.

---

## 13. Appendix: diagram index

| Diagram | Section | Content |
|---|---|---|
| D1 | §3.1 | Component architecture |
| D2 | §6.1 | Initialization and model loading |
| D3 | §6.3 | Request processing and inference execution |
| D4 | §6.4 | Asynchronous request/response event flow |
| D5 | §7.1 | Threading and concurrency model |
| D6 | §8.2 | Cancellation and graceful shutdown |

All diagrams reference the APIs of §5 and the flows of §6; terminology is
used consistently across the three (`session`, `drain`, `mailbox`,
`pinned loop`, `terminal event`).

*End of design document.*
