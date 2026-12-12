# Serving Stack Design

## 1. Architecture Overview

HTTP handlers validate OpenAI requests, acquire an admission slot and
render the response. The handler owns the slot until it finishes consuming
the session and writing the response. Generation runs in
`Engine::Generate`. Embedding runs in `Engine::Embed`.
Both coroutines keep the request stream, counters and shared resources
alive while suspended. `Engine` owns the tokenizer pool and the backend.
`EngineCore` executes generation through the scheduler and model runner.

```
   HTTP handler              Engine::Generate                    EngineCore
   ────────────              ────────────────────────────────      ──────
   parse JSON, build
   GenerationInput
   admit (ServerState slot)
   stream = engine->
     Generate(request,
                  poster) ──►  start session
                             tokens = co_await
                                 EncodeAsync(job, poster) ──► tokenizer
                                 ◄── poster.post(resume)      pool workers
                             context-length check
                             engine_stream = engine->Submit(...)
                             push kStarted (handler commits SSE headers)
                             while (engine event) ──────────►  scheduler,
                                 detokenize batch                  decode
                                 push kTextDelta  ◄── event ──── batches
                             push kTerminal (reason, usage)
   while (event = co_await
       stream.Next())
       frame SSE / accumulate
   final frame / JSON
```

**Core principles**

- Handlers own HTTP admission and translate between OpenAI JSON and
  protocol-neutral events. Sessions (encoding, submission, the token pump)
  run as serving-core coroutines. EngineCore sees only token IDs.
- Async boundaries are `co_await` on small awaiters (`EncodeAwaitable`,
  `EventStream::Next`) that resume the caller on its own event loop via
  `TaskPoster`. Workers stay plain callback-driven threads — encode
  jobs never suspend, so a worker-side coroutine runtime would add
  machinery without adding value.
- `TaskPoster` in `inferx/core/task_poster.h` is the only event-loop
  abstraction crossing layers. HTTP handlers and session implementations
  use async_simple privately.

---

## 2. Data types

- [VocabInfo](../include/inferx/tokenizer/vocab_info.h) carries the maximum
  token ID, optional EOS ID and context length from the primary tokenizer.
- [Session types](../include/inferx/engine/session_types.h) define
  `GenerationInput`, `EmbeddingInput`, their events and streams, and
  `SessionFailurePhase`. A completion ends at `Kind::kTerminal`. An
  embedding produces a single terminal event.
- [Serving types](../src/server/serving_types.h) hold HTTP response
  metadata and the results used by OpenAI formatting.

```cpp
struct CompletionResult {
  FinishReason reason;                   // kStopped/kLengthCapped/kAborted/kError
  std::string text;
  Status error;                          // non-OK only when kError
  uint32_t prompt_tokens, completion_tokens;
};

struct TokenizeResult  { std::vector<TokenId> tokens; uint32_t count; };
struct DetokenizeResult{ std::string text; };
struct EmbeddingResult { std::vector<float> embedding; uint32_t prompt_tokens; };

struct RequestMeta { std::string id, model; int64_t created; };
```

(`TaskPoster`, the event-loop abstraction both the engine services and
the tokenizer pool use to resume consumers, lives in
`inferx/core/task_poster.h` — shared by every layer, owned by none.)

Encode jobs (`tokenizer_pool.h`) and engine stream events
(`request_stream.h`):

```cpp
struct EncodeJob {
  std::string text;                      // raw prompt (exactly one of
  std::string messages_json;             //  the two is populated)
  ChatTemplateOptions chat_options;
  EncodeOptions encode_options;
  std::function<void(StatusOr<std::vector<TokenId>>)> on_done;  // worker thread
};

struct StreamEvent {
  bool terminal;                         // exactly once, always last
  std::vector<TokenId> tokens;           // incremental batch (non-terminal)
  FinishReason reason;                   // terminal fields below
  std::vector<float> embedding;
  int num_prompt_tokens;
  Status error;                          // non-OK only when kError
};
```

---

## 3. TokenizerPool

The [pool](../include/inferx/tokenizer/tokenizer_pool.h) and
[incremental decoder](../include/inferx/tokenizer/stream_detokenizer.h)
belong to `inferx::tokenizer`. Implementations live in `src/tokenizer/`.
The pool, awaiter and UTF-8 tests link directly to this target.

Bounded prompt-encoding pool plus lazy per-thread decode instances.

```cpp
class TokenizerPool {
 public:
  static StatusOr<std::unique_ptr<TokenizerPool>> Create(
      const ModelConfig& model, size_t workers, size_t queue_limit);
  static StatusOr<std::unique_ptr<TokenizerPool>> CreateForTest(
      std::vector<std::shared_ptr<Tokenizer>> instances,
      size_t queue_limit);

  Status Submit(EncodeJob job);                    // callback core
  EncodeAwaitable EncodeAsync(EncodeJob job, TaskPoster poster);

  StatusOr<std::shared_ptr<Tokenizer>> DecodeTokenizerForCurrentThread();
  VocabInfo vocab_info() const;
};
```

- **Encode**: `HFTokenizer` is single-thread per instance, so each worker
  owns a private instance loaded from `ModelConfig::ResolvedTokenizerDir()`.
  Chat jobs render the chat template then encode WITHOUT special tokens
  (the template carries them); raw prompts encode with them. The queue is
  bounded by `tokenizer_queue_limit`; a full queue returns
  `ResourceExhausted` synchronously (→ HTTP 503).
- **`EncodeAwaitable`** — the only coroutine bridge in the encode path.
  `await_suspend` submits the job with a callback that stores the result
  and re-pins the caller to the `TaskPoster`'s loop before resuming. A
  synchronous Submit failure (queue full) never suspends the caller.
  The awaitable lives in the caller's coroutine frame, which stays alive
  while suspended (coro_http keeps handler coroutines alive until the
  handler completes), so the worker-thread callback may safely capture
  `this`.
- **Decode**: synchronous on the calling thread —
  `DecodeTokenizerForCurrentThread()` lazily creates and caches one
  instance per calling thread. The pool holds its decoders until destruction
  for reuse across sessions. Decoder loading occurs outside the queue lock.
  Each session owns its own UTF-8 tail buffer in `StreamDetokenizer`.

---

## 4. Engine and the token stream

The public entry point in `include/inferx/engine/engine.h` accepts model,
cache, scheduling, execution and parallel settings plus the tokenizer
worker count and queue limit. It exposes `vocab_info()`, `EncodeAsync`
and `Decode`. The caller supplies a TaskPoster for encoding and keeps
its event loop alive until posted continuations finish. `WaitStopped`
joins the pool and backend workers. It cannot drive the caller's loop.

The generation and embedding coroutines copy `SessionResources`
into their coroutine frames to retain the pool and backend while suspended.
`request_stream.h` defines `StreamEvent` and
aliases the generic delivery machinery — `EventStream`/
`EventStreamProducer` in `inferx/core/event_stream.h` — into
`RequestStream`. `SessionResources::Submit` constructs a move-only `Request` after encoding
and transfers ownership to `InferenceService::Submit`.

```cpp
class InferenceService {              // the engine's client API
 public:
  virtual RequestId AllocateId() = 0;
  virtual StatusOr<RequestStream> Submit(Request request,
                                         TaskPoster poster) = 0;
  virtual void Cancel(RequestId id) = 0;
};

class RequestStream {
 public:
  RequestStream::NextAwaiter Next();   // co_await → optional<StreamEvent>
  bool finished() const;
  void Cancel();                       // any thread; aborts the request
};
```

`EngineCore` (`include/inferx/engine/engine_core.h`,
`src/engine/engine_core.cc`) is the in-process implementation: a
background engine thread running the scheduler loop plus the
submit/cancel surface above, plus owner-side lifecycle
(`Create/SetFailureHook/RequestStop/WaitStopped`). The session assigns the ID with
`AllocateId()` and moves the prompt and sampling parameters into `Request`.
The constructor records the steady-clock time unless given a nonzero
timestamp. The caller relinquishes all views on submission. The queue
moves the same request into the scheduler on the engine thread.

- The scheduler rejects non-initial state and reserves each accepted ID
  through `PopFinished()`. Only successful admissions register a producer.
  A rejection sends an error terminal to that submission alone.
- A stream-originated cancel checks the registered consumer's cancellation
  flag, so a rejected duplicate cannot abort an existing request.
  Explicit cancellation by ID still targets the active request.
- `Submit` pins the caller's event loop (the `TaskPoster`): every event
  delivery and `Next()` resumption happens there. The engine thread
  pushes events into a mutex-guarded queue and resumes the suspended
  consumer through the poster.
- `Next()` returns `nullopt` after the terminal event has been consumed.
  Events pushed after the terminal are dropped (the engine may emit
  trailing batches after aborting).
- `Cancel()` enqueues one `CancelCommand` through a weak queue reference.
  If the scheduler aborts the request, the stream delivers `kAborted`.
  A previously queued terminal wins, even before the consumer reads it.
- **This is the process-boundary candidate**: the Submit/RequestStream
  API is complete enough that the engine could move behind an IPC/RPC
  implementation without touching the HTTP layer. In-process threads are
  the current choice — C++ gains nothing from process isolation here and
  would pay per-batch serialization.
Production `EngineCore` runs the scheduler and model runner.
`EngineCore::CreateForTest()` provides the immediate error stub.

---

## 5. HTTP Layer (`src/server/http/`)

The frontend uses coro_http from yalantinglibs. Only HTTP code includes
cinatra and coro_io. The session implementation files use async_simple
through the server target's private dependency.

### 5.1 HttpServer

```cpp
HttpServer server(std::move(server_config), std::move(router), state);
server.Run();       // blocks until shutdown drains and quits
server.Shutdown();  // external drain trigger
```

- The constructor wires transport configuration and mounts the
  Router's route table (bearer auth on entries that ask for it). The
  four business parameters the pre-refactor constructor took
  (tokenizers, engine, served name, sampling defaults) moved to
  endpoint-handler construction inside `BuildRoutes` (§5.4, §10).
- `Run()` installs an Asio signal set for SIGTERM and SIGINT and starts
  the accept loop with `async_start()`. The calling thread waits for a
  signal, a transport error or an external shutdown request. It owns the
  drain sequence and returns any listen or accept error.
- Pimpl: the public header — and anything including it — sees no
  coro_http/asio types. `coro_http_server` is not a process-wide
  singleton; tests run a second instance on another port.
- Timeout ownership: keepalive maps to coro_http's idle timeout (floored
  at `request_timeout`, 1 s check period); queue-wait / request /
  stream-write timeouts belong to the engine request lifecycle (armed
  via `TaskPoster`, pending); header/body read timeouts have no
  coro_http setter; connection growth is bounded by
  `max_inflight_requests` instead.

### 5.2 Endpoint handlers (`*_handler.{h,cc}`)

One `HttpHandler` subclass per endpoint over the base interface
(`http_handler.h`); the Router owns the instances and routes.cc
registers them (§5.4). Completion and embedding handlers acquire a
`ServerState::Guard` after protocol validation and before starting the
session. A single lock orders admission against `BeginDrain()`, including
for ungated tokenization requests.

```
parse (400 on bad JSON)
BuildSamplingParams(rpc, defaults, VocabInfo)   → 400
ServerState::Guard (overload or draining)      → 503 + Retry-After
GenerationInput → engine->Generate(request, poster)
stream = ... (the session coroutine does the rest; see §5.5)
first event terminal? → RespondSessionFailure (clean HTTP status)
kStarted? → (streaming: SSE headers + begin_chunked; meta)
kTextDelta? → write_chunked(SseFrame(delta)) / accumulate
kTerminal → finish frames + [DONE] (streaming) / JSON (buffered)
```

- `ChatCompletionsHttpHandler` / `TextCompletionsHttpHandler` — one
  class template (`CompletionHttpHandler<Rpc>`) plus a
  `CompletionSettings` value (served name, sampling defaults, vocab).
- `EmbeddingHttpHandler` — calls `Engine::Embed` and renders its single
  terminal event as a vector or an error.
- `TokenizeHttpHandler` — the encode path without a session (ungated
  inflight slot: tracked for draining, not admission-limited).
- `DetokenizeHttpHandler` — synchronous, per-thread decode instance.
- `ModelsHttpHandler` / `HealthHttpHandler` / `MetricsHttpHandler`
  (`system_handler.{h,cc}`) — coroutine bodies over synchronous logic.
  `/metrics` sits behind auth like the rest of `/v1`; `/health` stays
  open for probes and answers 503 while draining.
- Shared response helpers (`respond.{h,cc}`: JSON/error bodies,
  status-code mapping, `RespondSessionFailure`) and the `TaskPoster`
  factory (`task_poster.h`) are protocol-layer utilities.
- Streaming writes go straight through the connection's chunked writer
  (`conn->write_chunked`), every write awaited — a slow client suspends
  the handler, a dead one fails the write and cancels the session
  (dropping the stream also cancels: `EventStream`'s destructor
  triggers the abort hook).
- Cancellation covers failed writes, dropped streams and the shutdown
  deadline (§9). Per-request and per-write deadlines remain separate work.

### 5.3 Auth

`BearerAuthAspect` (in `http_server.cc` since Step 1 — a mount-time
transport policy, not endpoint logic), attached per route as a
coro_http aspect: empty key list disables auth; an approximated
header-size cap answers 431; wrong/missing bearer keys answer 401 with
`WWW-Authenticate`. `/health` stays open.

### 5.4 Router and route registration (`router.h`, `routes.{h,cc}`)

`Router` owns the endpoint handlers (`unique_ptr<HttpHandler>`) and
exposes the route entries — method, path, require_auth, and a uniform
invoke function wrapping `Handle` — which HttpServer registers on
its coro_http server (§5.1). Registration is explicit: `BuildRoutes(const HandlerDeps&)`
constructs each handler with its narrow dependencies (routes.cc is the
one place that knows the endpoint set) and returns the assembled
table. The composition root never sees individual handler classes.

### 5.5 Generation and embedding sessions

`Engine::Generate` in `src/engine/generation.cc` returns a
`CompletionStream` and starts one coroutine per request. Direct callers
provide a `TaskPoster` that schedules continuations on their event loop.
HTTP handlers supply the connection's poster. The public interface has
no HTTP or coroutine library dependency.

1. Validate the input choice, sampling parameters and token ID bounds.
   Render the chat template or encode plain text on the tokenizer pool.
2. Check the prompt length plus output budget against the context limit.
3. Allocate an ID from the same backend used by `Engine::Embed`.
   Move the prompt tokens and sampling parameters into a single `Request`
   and submit it to the backend.
4. Connect stream cancellation to the backend stream. Resolve the decoder
   on the caller's thread. If initialization fails, cancel the request and
   return a single error terminal before the HTTP handler commits headers.
5. Emit `kStarted`, then `kTextDelta` for each decoded batch. Flush any
   remaining bytes before `kTerminal`, which carries the finish reason,
   error and token counts.

Cancellation during encoding skips submission. If cancellation races
with submission, installing the abort hook cancels the returned stream.
The handler maps error phases to HTTP responses via `RespondSessionFailure`.
`engine_generation_test` exercises this flow without the server or a GPU.
`Engine::Embed` in `src/engine/embedding.cc` returns an `EmbeddingStream`.
It encodes a plain prompt and uses the same submission and cancellation
path as generation. The current model backend still runs a generation
request with `max_tokens = 1`. The session ignores token batches and
emits one terminal event. It checks cancellation and backend errors
before checking for an empty vector. Only a nonempty vector counts as
success. HTTP usage includes prompt tokens only.

| Outcome | Direct caller | HTTP |
|---|---|---|
| Nonempty vector | OK with vector and prompt count | 200 |
| Missing vector on successful backend terminal | Unimplemented | 500 |
| Backend unavailable | Unavailable | 503 |
| Aborted request | Cancelled | 503 |
| Full tokenizer queue | ResourceExhausted during encoding | 503 |
| Tokenizer-only engine | FailedPrecondition | 404, route omitted |

`engine_embedding_test` checks terminal delivery, cancellation and ID
allocation alongside generation. `EmbeddingHttpTest` compares responses
from direct and HTTP calls against the same injected backend.

---

## 6. Request Lifecycle (streaming chat, happy path)

```
  IO thread (session + handler coroutines)   Pool worker    Engine thread
  ─────────────────────────────────────────   ───────────   ─────────────
  1. request arrives, authed, parsed
  2. handler: validate sampling and acquire Guard
  3. handler → engine->Generate
  4. session: co_await EncodeAsync ─────────► 5. render chat template,
                                                encode, callback(result)
  6. poster.post resumes the session
  7. session: context check, Submit ─────────────────────────► 8. schedule,
                                                                 prefill,
                                                                 decode ──┐
  9. session: push kStarted (handler: SSE headers)                        │
10. session: co_await engine Next ◄── event queue + resume ───────────────┘
11. session: push kTextDelta (detokenized)
     handler: write_chunked (SSE frame); dead conn → session cancel
12. session: push kTerminal (usage) → handler: finish frames
     ([DONE], end_chunked), then the handler releases its slot
```

A failed streaming write cancels the session and stops further writes.
The handler keeps its admission slot and drains the stream through the terminal.
Detecting disconnects before the first write and enforcing per-request
timeouts remain pending (§14).

---

## 7. Threading Model

| Thread(s)              | Count | Runs                                            |
|------------------------|-------|--------------------------------------------------|
| coro_http IO threads   | N     | handler + session coroutines, SSE writes, decode |
| TokenizerPool workers  | M     | chat template + prompt encode                    |
| Engine thread          | 1     | scheduler loop, GPU execution (pending)          |

**Thread-safety contracts**

- `EncodeAwaitable` / `RequestStream::NextAwaiter`: result stored by the
  producing thread, resume posted to the consumer's loop — the poster's
  queue provides the happens-before edge.
- `RequestStream::State`: one mutex guards the event queue and waiter.
- `HFTokenizer`: NOT thread-safe — one instance per worker and one per
  IO thread (lazy), never shared on the `Create()` path.
- Endpoint handlers run on the connection's IO loop. `ServerState` uses
  one mutex for admission and drain accounting. Cancellation callbacks
  run outside that mutex and schedule socket work on the IO loop.
- `HttpServer::Shutdown`, `InferenceService` methods:
  thread-safe.

---

## 8. Coroutine Design Notes

Where coroutines are used — and where they are not:

- **Session coroutines** (in the serving core) carry a request's
  lifecycle linearly; **handler coroutines** (in http/) carry only the
  protocol rendering. Suspension points: encode (`EncodeAwaitable`)
  and stream output (`EventStream::Next`). Everything else is
  straight-line code on the IO loop.
- **Streaming is pull-driven, not per-token coroutines**: loop bodies
  run once per event batch. There is no responder callback interface
  and no per-token suspension — frames hold the state, `Next()` paces
  the flow (the handler paces network writes, the session paces
  generation).
- **Workers are not coroutines.** An encode job never suspends; a
  "tokenizer coroutine" would be indistinguishable from a pool thread
  calling a callback. The coroutine value sits entirely on the waiting
  side, which `co_await EncodeAsync(...)` already provides (that is the
  channel semantics: bounded queue + suspend/resume).
- **No self-built coroutine runtime** (no general `Task<T>`, channels,
  or scheduler): coro_http supplies the handler scheduling; the two
  awaiters are ~60 lines each and unit-testable with a fake
  `TaskPoster` (`encode_awaiter_test.cc`).

---

## 9. Graceful Shutdown

`HttpServer::Shutdown` closes admission and wakes the thread running
`HttpServer::Run`. Concurrent callers can request shutdown safely, including
before the listener starts. On fatal execution errors, `EngineLoop` closes
the command queue and publishes error terminals for queued and active
requests before invoking the failure hook. The hook only requests shutdown.

1. New generation, embedding, tokenize and detokenize requests receive
   HTTP 503 after validation. Health checks report draining.
2. The Run thread waits on the in-flight count for up to `drain_timeout`.
   At expiry it requests cancellation through a shared stop token. Each
   live session cancels its stream. Streaming handlers also close the
   socket on the connection executor to interrupt blocked SSE writes.
3. Guards stay active until pending encodes have resumed and sessions have
   consumed their final events. A synchronous tokenizer call must return
   before the worker can post its callback. The grace period bounds the
   time before cancellation, so total shutdown time can exceed it.
4. Once the last guard is released, the frontend stops the listener and
   joins the IO pool. `ServeApp` stops and joins the engine workers and
   clears the failure hook before releasing the frontend. Destruction
   releases the backend and tokenizer pool in that order.

---

## 10. Composition Root (`ServeApp`, `RunServe`)

`RunServe` is a thin wrapper; the assembly lives in
`serve_app.{h,cc}`:

```cpp
Status RunServe(const ServeConfig& config) {
  INFERX_ASSIGN_OR_RETURN(auto app, server::ServeApp::Create(config));
  return app->Run();
}
```

`ServeApp::Create` validates the config and calls `Engine::Create` before
building the routes and HTTP frontend. HTTP settings stay in the server.
`BuildRoutes` checks `Engine::HasInference()` before registering text,
chat and embedding endpoints. Tests can inject a pool with a null backend
to exercise tokenization and system endpoints without a GPU.

The engine failure hook requests a frontend drain from the engine thread.

```cpp
engine_->SetFailureHook([this](Status status) {
  INFERX_LOG(ERROR) << "engine failure; draining the frontend: " << status;
  RequestShutdown();
});
```

`Run()` blocks in the frontend through the drain, then stops the engine
(`RequestStop` → `WaitStopped`) before the components unwind. The
public header is pimpl-clean. `CreateForTest(config, engine)` validates the frontend
settings and accepts an assembled engine. Tests exercise bind failures,
concurrent shutdown, restart and the failure hook through this entry point.

## 11. Directory Structure / Dependency Direction

```
include/inferx/tokenizer/
  tokenizer_pool.h              // EncodeJob, EncodeAwaitable, TokenizerPool
  stream_detokenizer.h          // incremental text decoding
  vocab_info.h                  // vocabulary metadata
include/inferx/engine/
  engine.h                      // creation, tokenization and lifecycle
  session_types.h               // generation and embedding input and output
  request_stream.h              // engine token events
  inference_service.h           // submission boundary
  engine_core.h                 // in-process engine
src/engine/
  generation.cc                 // Engine::Generate
  embedding.cc                  // Engine::Embed
  session_resources.h           // shared submission and cancellation
src/server/
  serve.cc                      // RunServe
  serving_types.h               // HTTP formatting results and metadata
  server_state.h / .cc          // admission and drain
  serve_app.h / .cc             // assembly and lifecycle
  http/
    http_server.h / .cc          // pimpl frontend: transport + route
                                  //   registration (+ BearerAuthAspect)
                                  //   (+ BearerAuthAspect, mount-time).
    http_handler.h               // endpoint base interface.
    router.h                     // route table + handler ownership.
    routes.h / .cc               // BuildRoutes: HandlerDeps → the table.
    completion_handler.h         // CompletionHttpHandler<Rpc> (chat/text):
                                  //   protocol adapters over the service.
    tokenize_handler.h / .cc     // /v1/tokenize.
    detokenize_handler.h / .cc   // /v1/detokenize.
    embedding_handler.h / .cc    // /v1/embeddings.
    system_handler.h / .cc       // /v1/models, /health, /metrics.
    respond.h / .cc              // shared response/error helpers.
    task_poster.h                // TaskPoster factory over coro_io.
    openai_format.h / .cc        // OpenAI JSON parse/format (pure).
include/inferx/server/serve.h    // ServeConfig + RunServe declaration.
```

```
http/ ──► Engine ──► TokenizerPool ──► Tokenizer
             └────► EngineCore ──► Scheduler
```

- `inferx::tokenizer` has no link dependency on the engine or server.
  Engine and tokenizer public headers do not include HTTP frameworks.
- The engine never links the serving stack
  (`inferx_assert_not_linked` in `src/server/CMakeLists.txt`).
- The `TokenizePipeline`/`CompletionPipeline`/`ResponseSink` classes of
  the pre-rewrite design no longer exist: the handler coroutine replaced
  the session, awaited chunked writes replaced the sink, and the
  pool/engine calls replaced the pipelines.

---

## 12. Refactor: Target Architecture (agreed 2026-12-11)

This section records the agreed refactor direction. Items marked TARGET
do not exist yet; each completed step in §13 moves the tree towards them
and updates the affected sections above. Steps 1–4 (plus the Step 4.5
boundary relocation) have landed: every interface below is current
except where noted (remaining TARGET: the engine integration, Step 5).
Everything
in §1–§11 that the refactor keeps (RequestStream/TaskPoster protocol,
coroutine-as-session, tokenizer pool, openai_format,
dependency-direction rules) is final.

### 12.1 Decisions

| # | Decision |
|---|---|
| A | `HttpServer` takes `(ServerConfig, Router, ServerState&)` by constructor injection — single-phase init, no separate Mount step. |
| B | Endpoint handlers are `HttpHandler` subclasses (`XxxHttpHandler`) keeping coro_http native types; no HttpContext abstraction (framework confinement via directory layout + pimpl instead). |
| C/E | The serving core constructs `inferx::Request` and moves it into `InferenceService::Submit`. Only the engine thread mutates it after submission. |
| D | The composition root is `ServeApp` (`src/server/serve_app.{h,cc}`): `Create(ServeConfig) → StatusOr<unique_ptr<ServeApp>>`, `Run()`, `RequestShutdown()`. |
| F | With no engine configured, completion/embedding routes are not registered (404). The interim 503 disappears in Step 3. |

### 12.2 Responsibilities

| Component | Owns | Never sees |
|---|---|---|
| `ServeApp` | component creation (StatusOr factories), wiring, engine-failure → frontend-drain hook, reverse-order teardown | endpoint logic |
| `HttpServer` | transport: listen, IO threads, limits, keepalive, signals, `Run`/`Shutdown`, route registration, drain orchestration via `ServerState` | route content, business logic |
| `Router` | route table + handler registry (owns `unique_ptr<HttpHandler>`); per-route auth flag | handler construction arguments |
| `XxxHttpHandler` | one endpoint: validate, admit, start session, render events and handle failed writes | session internals, engine types |
| `ServerState` | inflight count, `BeginDrain()`, RAII `Guard` | — |
| `Engine::Generate` / `Engine::Embed` | encoding, submission, token delivery, detokenization and usage | HTTP/protocol types |
| `InferenceService` | the engine's client API (`include/inferx/engine`): `Submit`/`Cancel`/id minting; stats join with the engine integration | HTTP types |
| `EngineCore` (implements `InferenceService`) | engine thread + Scheduler/ModelRunner loop; `RequestId → RequestStream` routing; Abort forwarding; backpressure; failure hook | HTTP/protocol formatting |
| `TokenizerPool` | unchanged (§3) | — |
| `openai_format` | unchanged (pure parse/format) | — |

### 12.3 Core interfaces (current unless noted; sketch-level)

```cpp
// src/server/server_state.h
class ServerState {
 public:
  explicit ServerState(std::size_t max_inflight_requests);
  void BeginDrain();                  // kRunning → kDraining
  bool draining() const;
  std::size_t inflight() const;
  class Guard;                        // RAII slot: gated (inference
                                      // endpoints) or ungated (tracked)
};

// include/inferx/engine/inference_service.h — framework-free
// (landed Step 3; relocated to the engine layer in Step 4.5)
class InferenceService {
 public:
  virtual ~InferenceService() = default;
  virtual RequestId AllocateId() = 0;
  virtual StatusOr<RequestStream> Submit(Request request,
                                         TaskPoster poster) = 0;
  virtual void Cancel(RequestId id) = 0;    // idempotent
  // Engine stats/health surface lands with the engine integration
  // (Step 5), when real scheduler counters exist to report.
};

// src/server/http/http_handler.h
class HttpHandler {
 public:
  virtual ~HttpHandler() = default;
  virtual async_simple::coro::Lazy<void> Handle(coro_http_request& request,
                                                coro_http_response& response) = 0;
};

// src/server/http/router.h
class Router {
 public:
  void Add(cin::http_method method, std::string path, bool require_auth,
           std::unique_ptr<HttpHandler> handler);
};

// src/server/http/http_server.h
class HttpServer {
 public:
  HttpServer(ServerConfig config, Router router, ServerState& state);
  [[nodiscard]] Status Run();          // signals + accept + drain
  void Shutdown();                     // engine failure hook lands here
};

// include/inferx/engine/session_types.h
struct GenerationInput { prompt / messages_json / chat_options / sampling; };
struct CompletionEvent {   // kStarted | kTextDelta | kTerminal
  Kind kind; std::string text_delta;
  RequestId request_id; std::int64_t created;   // metadata
  FinishReason reason; SessionFailurePhase failure;
  std::uint32_t prompt_tokens, completion_tokens; Status error;
};
// include/inferx/engine/engine.h
class Engine {
 public:
  CompletionStream Generate(GenerationInput, TaskPoster);
  EmbeddingStream Embed(EmbeddingInput, TaskPoster);
};

// src/server/serve_app.h (landed, Step 4; also CreateForTest over
// injected components for the assembly tests)
class ServeApp {
 public:
  static StatusOr<std::unique_ptr<ServeApp>> Create(const ServeConfig&);
  Status Run();                        // build → wire → serve → teardown
  void RequestShutdown();
};
```

`RequestStream`, `StreamEvent`, and `TaskPoster` are kept exactly as
today (the stream moves to its own header when the interface split
lands). The Router owns its handlers (`unique_ptr<HttpHandler>`) and
wraps each into a uniform invoke entry; HttpServer's mounting code is
the plain entry loop either way.

### 12.4 Engine integration path (Step 5 track)

```
EngineCore::Submit:  hand to the engine thread (queue + wake) and
                     register id → RequestStream::State (with poster)
Engine thread (per step; loop body from src/dist/worker_main.cc):
    Schedule() → ExecuteModel() → UpdateFromOutput()
    ├─ per sampled request: State[id].Push({tokens})
    ├─ PopFinished():        State[id].Push({terminal, reason})
    └─ AbortRequests():      State[id].Push({kAborted}) per aborted id
Each Push: enqueue under the stream mutex, then poster.post(resume)
Backpressure (max_pending_tokens) and the queue-wait/request/stream-write
timeouts (poster.post_after) live here, behind the same API.
```

The `id → stream` routing table is EngineCore-internal; Scheduler and
ModelRunner stay oblivious to the serving stack.

### 12.5 Request lifecycle responsibility matrix

| Stage | Owner |
|---|---|
| Create | handler assembles `GenerationInput`/`EmbeddingInput` (protocol → domain) |
| Session | `Engine::Generate` — encode, context check, id, submit, and the token pump as one coroutine |
| Submit | `InferenceService::Submit` — engine-side admission (shutting down → `FailedPrecondition`; queue full → `ResourceExhausted`), registers the stream |
| Execute | engine thread (Scheduler + ModelRunner); invisible to the server |
| Cancel | handler (failed write) → session cancellation → `RequestStream::Cancel` → `CancelCommand` → `Scheduler::AbortRequests` |
| Complete | Scheduler decides → engine thread `PopFinished` → terminal event → handler writes final frames |
| Reclaim | KV blocks: Scheduler (`Release`); session state: coroutine frame; stream state: `shared_ptr<State>` released by both sides; request object: engine drops it at `PopFinished` |

### 12.6 Boundary rules

- No framework types in public headers outside `src/server/http/`
  (`TaskPoster`, in `inferx/core`, remains the only event-loop
  abstraction crossing layers).
- The composition root's .cc files may include `http/` headers — they
  consume the frontend but never re-export framework types
  (`ServeApp`'s own header stays pimpl-clean).
- The serving stack consumes the public engine API and session types.
  CMake checks that the engine and tokenizer do not link the server.
- Per-request state lives in handler coroutine frames; the only
  cross-request mutable serving state is `ServerState`.

---

## 13. Step Plan

Each step is one reviewable change: the test suite stays green, behavior
is unchanged unless stated, and this document is updated with it.

- [x] **Step 0** — this revision: fix drift against the coro_http tree
  (Drogon/SseWriter/auth_filter/connection_tracker references, stale
  timings) and record the §12 target architecture, decisions, and this
  plan.
- [x] **Step 1** — extract `ServerState` (the inflight/drain atomics
  from `Handlers`); introduce `Router` (v1: function table) and
  `http/routes.{h,cc}::BuildRoutes`; slim `HttpServer` to
  `(ServerConfig, Router, ServerState&)`; `Handlers` ownership moves to
  the composition root. Zero behavior change; the interim 503 stays.
  Also fixed in passing: the constructor-time tokenizer dereference
  (the pre-refactor null check ran after `Handlers` had already
  dereferenced the pointer), `BearerAuthAspect` relocated from the
  handlers header into `http_server.cc`, dead `ShutdownPhase::kQuit`
  removed, and a pre-existing test bug in `http_server_test.cc`
  (coro_http's `resp_data::resp_body` is a view into the client's
  buffer, but the helpers destroyed the client before returning —
  `TokenizeEndToEnd` read freed memory; the helpers now return an
  owned `HttpResult`).
- [x] **Step 2** — split `Handlers` into per-endpoint `XxxHttpHandler`
  classes over the `HttpHandler` base; Router v2 owns handlers; GET
  endpoints became coroutines; Chat/Text share the completion-flow
  template (`completion_handler.h`); shared response helpers and the
  TaskPoster factory extracted (`respond.{h,cc}`, `task_poster.h`);
  `handlers.{h,cc}` deleted; the composition root builds the table via
  `BuildRoutes(HandlerDeps)` and no longer sees individual handler
  classes.
- [x] **Step 3** — `InferenceService` + `GenerateRequest` landed
  (`inference_service.h`); `RequestStream`/`StreamEvent` extracted to
  `request_stream.h` with a producer-side `RequestStreamProducer` (test
  fakes can drive streams). The subsequent [engine refactor](engine_refactor_plan.md)
  replaced the original submission type with move-only `Request`.
  Completion/embedding routes register only when a
  service exists (503 → 404); `FakeInferenceService`-backed e2e tests
  cover buffered/streaming completions and chat without a GPU. Also
  fixed a latent streaming bug the new tests exposed: the SSE response
  head lacked `format_type::chunked`, so coro_http wrote the default
  "200 OK" body with a Content-Length and clients discarded the chunked
  frames (streaming never worked end-to-end before).
- [x] **Step 4** — `ServeApp` landed (`serve_app.{h,cc}`):
  `Create(ServeConfig)` (validate → build → wire) with a
  `CreateForTest` seam over injected components; the engine failure
  hook (`SetFailureHook` → `RequestShutdown`) is wired for real;
  `Run()` drains the frontend then stops the engine
  (`RequestStop`/`WaitStopped`); members are declared in construction
  order for reverse teardown; `RunServe` is a two-line wrapper.
  `engine_core.h` gained a `FireFailureHookForTest` seam; the new
  `serve_app_test` covers the no-engine 404s, the stub engine's 500
  path, and the failure hook draining the frontend (Run returns OK).
- [x] **Step 4.5 — boundary relocation** — the engine-facing boundary
  moved from `src/server/` to the engine layer: `request_stream.h`,
  `inference_service.h`, and `engine_core.h` are now public engine
  headers (`include/inferx/engine/`), `engine_core.cc` lives in
  `src/engine/`, and `TaskPoster` moved to
  `include/inferx/core/task_poster.h` (shared by the engine services
  and the tokenizer pool, owned by neither layer). Namespaces changed
  `inferx::server::` → `inferx::` for the moved types; `src/server/` is
  now purely serving (http, tokenizer pool, state, app, serving
  types). The engine library gained `absl::synchronization`; the
  not-linked assertion still holds. Zero behavior change.

- [x] **Step 6 — the serving core** — the missing output-processor
  layer landed: `CompletionService`/`EmbeddingService` run each
  request's session (admission, encode, context check, id, submit, and
  the token→text pump) as a coroutine, publishing protocol-neutral
  events (`kStarted`/`kTextDelta`/`kTerminal` with usage and a
  `SessionFailurePhase`) through `EventStream<T>`, extracted to
  `inferx/core` (RequestStream became `EventStream<StreamEvent>`;
  dropping a live stream now auto-cancels the producer — fixing the
  begin_chunked/early-drop cancel gap from the review). Handlers are
  pure protocol adapters; `completion_service_test` covers sessions
  over fake tokenizers/engines without HTTP or GPU. Behavior changes,
  all narrow: an invalid-sampling request during draining now answers
  400 (sampling validates before admission) instead of 503; a dropped
  stream cancels generation (previously it ran on). The §1 principle
  is rewritten: the session is a serving-core coroutine, the handler
  is a protocol adapter.

- [ ] **Step 5** — engine integration (a separate track from the
  refactor proper): `EngineCore::Create`'s real engine thread, event
  delivery into `RequestStream`, `Abort` → `Scheduler::AbortRequests`,
  backpressure (`max_pending_tokens`), the three request timeouts
  (`poster.post_after`), disconnect-driven cancellation, and
  `StreamDetokenizer` (§14).

---

## 14. Pending Work

- `EngineCore::Create`: the real engine thread (model load, KV pool,
  warm-up) running the scheduler loop; event delivery into
  `RequestStream`; `Abort` → scheduler `AbortRequests`; failure hook;
  `max_pending_tokens` backpressure; queue-wait/request/stream-write
  timeouts armed via the poster; disconnect-driven cancellation
  (§12.4, §13 Step 5).
- `StreamDetokenizer`: incremental tokens→text (emit only text stable
  against future tokens; hold back a small suffix window; never split
  UTF-8). Home identified: the completion-service pump (per-batch
  decode today; a multi-byte character can straddle two SSE frames).
  Stop-string checking (also pending, and text-dependent) lands in the
  same place.
- Embedding mode plumbing through the engine (pooling head detection
  narrows the route registration gate from "a service exists" to "the
  model supports it").
- Engine metrics export: `/metrics` reports HTTP inflight only today;
  `SchedulerStats` has no path to the endpoint (the stats/health
  surface joins `InferenceService` with the engine integration).
- Legacy test files exist on disk but are not registered in
  `tests/server/CMakeLists.txt` (`openai_protocol_test`,
  `detokenizer_test`, `request_session_test`, `http/sse_sink_test`);
  they target deleted pre-rewrite classes and will be rewritten with
  their replacements.
