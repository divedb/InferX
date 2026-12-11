# Serving Stack Design

## 1. Architecture Overview

Three layers, each with one job: the **HTTP handlers** adapt the OpenAI
protocol; the **serving core** (`CompletionService` /
`EmbeddingService`) runs a request's session — admission, prompt
preparation, engine submission, and the token→text pump; the **engine**
(`InferenceService`/`EngineCore`) executes generation. **The session is
a serving-core coroutine**: per-request state (the admission slot, the
engine stream, token counters) lives in its frame, which suspends at
each async boundary and resumes on the caller's event loop. The handler
coroutine only parses, starts a session, and renders events.

```
   HTTP handler              serving core (session coroutine)      engine
   ────────────              ────────────────────────────────      ──────
   parse JSON, build
   CompletionRequest
   stream = service->
     StartSession(request,
                  poster) ──►  admit (ServerState slot)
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

- Handlers are protocol adapters: OpenAI JSON ↔ protocol-neutral
  events. Sessions (admission, encoding, submission, the token pump)
  are serving-core coroutines; the engine sees only token IDs.
- Async boundaries are `co_await` on small awaiters (`EncodeAwaitable`,
  `EventStream::Next`) that resume the caller on its own event loop via
  `TaskPoster`. Workers stay plain callback-driven threads — encode
  jobs never suspend, so a worker-side coroutine runtime would add
  machinery without adding value.
- Everything below `src/server/http/` is framework-free: the only
  event-loop abstraction crossing layer boundaries is `TaskPoster`
  (`inferx/core/task_poster.h`). §12.6 states the full boundary rules.

**Current state**: the coro_http frontend, the tokenizer pool, the
serving core, and the `EngineCore`/`RequestStream` protocol are
implemented; `EngineCore` is an API-shaped stub whose `Submit` fails
every request through the normal terminal path (§4). The staged
refactor's remaining step is the engine integration (§13, Step 5).

---

## 2. Data Types (`src/server/serving_types.h`, `inferx/core/task_poster.h`)

Result types shared with OpenAI formatting:

```cpp
struct VocabInfo {                       // read once at startup
  TokenId max_token_id;
  std::optional<TokenId> eos_token_id;
  int64_t model_max_len;
};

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

## 3. TokenizerPool (`src/server/tokenizer_pool.{h,cc}`)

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
  instance per (thread, pool). Decode is fast and needs no queueing.

---

## 4. InferenceService / EngineCore / RequestStream

The engine owns its client API (public headers in
`include/inferx/engine/`, the adapter in `src/engine/`): the serving
stack sees only these. `request_stream.h` defines `StreamEvent` and
aliases the generic delivery machinery — `EventStream`/
`EventStreamProducer` in `inferx/core/event_stream.h` — into
`RequestStream`; `inference_service.h` holds the interface plus the
immutable `GenerateRequest` submission spec:

```cpp
struct GenerateRequest {              // immutable submission spec
  RequestId id;
  std::vector<TokenId> prompt_tokens;
  sampling::SamplingParams sampling;
  double arrival_time;                // 0.0 = unset today
};

class InferenceService {              // the engine's client API
 public:
  virtual RequestId AllocateId() = 0;
  virtual StatusOr<RequestStream> Submit(GenerateRequest request,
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
(`Create/SetFailureHook/RequestStop/WaitStopped`). It is the single
translation point between `GenerateRequest` and the engine's internal
mutable Request — no engine type escapes it. `src/server/` contains no
engine adapter: its only engine-facing includes are the three public
headers above.

- `Submit` pins the caller's event loop (the `TaskPoster`): every event
  delivery and `Next()` resumption happens there. The engine thread
  pushes events into a mutex-guarded queue and resumes the suspended
  consumer through the poster.
- `Next()` returns `nullopt` after the terminal event has been consumed.
  Events pushed after the terminal are dropped (the engine may emit
  trailing batches after aborting).
- `Cancel()` forwards to the engine's abort path; the stream then
  delivers a `kAborted` terminal. Idempotent, safe for unknown states.
- **This is the process-boundary candidate**: the Submit/RequestStream
  API is complete enough that the engine could move behind an IPC/RPC
  implementation without touching the HTTP layer. In-process threads are
  the current choice — C++ gains nothing from process isolation here and
  would pay per-batch serialization.
**Current state**: API shape only. `Submit` fails every request through
the normal terminal path (`kError` / `UnimplementedError`) so the HTTP
completion/embedding handlers exercise their full flow; the real engine
thread loop lands with the engine integration (§13, Step 5).

---

## 5. HTTP Layer (`src/server/http/`)

The frontend is coro_http / yalantinglibs (cinatra + coro_io +
async_simple), a PRIVATE dependency; only this directory includes its
headers.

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
- `Run()` installs SIGTERM/SIGINT handlers (asio signal_set on a
  dedicated thread; both trigger a graceful drain) and blocks in
  coro_http's accept loop (`sync_start`). Construction/validation
  errors are reported as its return value.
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
registers them (§5.4). The completion handlers are **pure protocol
adapters** over the serving core (§5.5): parse the RPC, assemble the
domain request, start a session, render events.

```
parse (400 on bad JSON)
BuildSamplingParams(rpc, defaults, VocabInfo)   → 400
CompletionRequest → service->StartSession(request, poster)
stream = ... (the session coroutine does the rest; see §5.5)
first event terminal? → RespondSessionFailure (clean HTTP status)
kStarted? → (streaming: SSE headers + begin_chunked; meta)
kTextDelta? → write_chunked(SseFrame(delta)) / accumulate
kTerminal → finish frames + [DONE] (streaming) / JSON (buffered)
```

- `ChatCompletionsHttpHandler` / `TextCompletionsHttpHandler` — one
  class template (`CompletionHttpHandler<Rpc>`) plus a
  `CompletionSettings` value (served name, sampling defaults, vocab).
- `EmbeddingHttpHandler` — the same shape over `EmbeddingService`: one
  terminal event carrying the vector.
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
- Cancellation today covers dead connections and stream drops.
  Disconnect hooks, queue-wait/request/stream-write timeouts, and
  drain-deadline cancellation are pending (§14).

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

### 5.5 Serving core: CompletionService / EmbeddingService

`completion_service.{h,cc}` and `embedding_service.{h,cc}` are the
framework-free serving core between the handlers and the engine —
vLLM's output-processor layer. `StartSession(request, poster)` spawns
one session coroutine and returns the consumer-side stream:

```
admit (ServerState::Guard — the slot lives in this frame for the
       whole generation; rejection → first event kAdmission)
co_await EncodeAsync         (failure → kEncode)
context-length check         (failure → kContextLength)
id = engine->AllocateId(); Submit(GenerateRequest)
                             (failure → kEngine)
push kStarted (request_id, created — handlers commit SSE headers)
while (engine event = co_await RequestStream::Next())
    terminal? → push kTerminal (reason, error, usage)
    else      → push kTextDelta (per-batch decode today;
                StreamDetokenizer lands here — §14)
```

Both coroutines (session, handler) run on the caller's event loop via
the poster — no extra threads. `CompletionEvent` /
`EmbeddingEvent`/`SessionFailurePhase` are protocol-neutral: the
service reports what failed and when; the handler owns the
status-code/error-body mapping (`RespondSessionFailure`). Consumer
cancellation bridges to the engine (the abort hook is upgraded once
the engine stream exists; a drop during the prologue is caught up
after submit). `completion_service_test` drives sessions over fake
tokenizers and engines with no HTTP and no GPU.

---

## 6. Request Lifecycle (streaming chat, happy path)

```
  IO thread (session + handler coroutines)   Pool worker    Engine thread
  ─────────────────────────────────────────   ───────────   ─────────────
  1. request arrives, authed, parsed
  2. handler → service->StartSession
  3. session: admit (slot in frame)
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
     ([DONE], end_chunked); the session frame unwinds and the
     admission slot releases
```

Cancellation paths: today only the dead-streaming-connection case
(write failure → `Cancel()` → `kAborted` terminal → finish frames).
Client disconnect before the first write, the three per-request
timeouts, and the drain deadline are pending (§14). All of them
converge on `InferenceService::Cancel` → `kAborted` terminal → normal
stream completion.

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
- Endpoint handlers: each request coroutine runs on its IO loop;
  `ServerState`'s
  atomics (in-flight count, drain flag) are the only cross-request
  mutable serving state.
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

Triggered by SIGTERM/SIGINT (installed by `Run()`), the engine failure
hook (`SetFailureHook` → `ServerStack::RequestShutdown()`, wired since
Step 4 — the engine thread fires it once the integration lands), or an
admin endpoint.

```
Phase 1: Reject   — ServerState::BeginDrain(): admission fails (503),
                    /health answers 503 "draining".
Phase 2: Drain    — in-flight coroutines run to completion; the server
                    polls inflight every 20 ms (drain_timeout cap).
Phase 3: Quit     — server_.stop() closes remaining connections and
                    joins the IO pool; Run() returns.
Phase 4: Engine   — ServerStack::Run, after the frontend drain:
                    engine->RequestStop(); WaitStopped();
                    components unwind in reverse construction order.
```

---

## 10. Composition Root (`ServerStack`, `RunServe`)

`RunServe` is a thin wrapper; the assembly lives in
`server_stack.{h,cc}` (Step 4):

```cpp
Status RunServe(const ServeConfig& config) {
  INFERX_ASSIGN_OR_RETURN(auto stack, server::ServerStack::Create(config));
  return stack->Run();
}
```

`ServerStack::Create` validates the config, builds the tokenizer pool,
the engine (until the integration lands: none — completion routes stay
unregistered), and hands everything to `BuildRoutes` + `HttpServer`.
`Impl` members are declared in construction order so destruction runs
in reverse (frontend → state → engine → tokenizer pool), and the engine
failure hook is wired:

```cpp
if (engine_) {
  engine_->SetFailureHook([this](Status status) {
    INFERX_LOG(ERROR) << "engine failure; draining the frontend: " << status;
    RequestShutdown();
  });
}
```

`Run()` blocks in the frontend through the drain, then stops the engine
(`RequestStop` → `WaitStopped`) before the components unwind. The
public header is pimpl-clean. `CreateForTest(config, tokenizers,
engine)` assembles a stack over injected components — the
`server_stack_test` assembly tests drive the failure hook and teardown
that way.

## 11. Directory Structure / Dependency Direction

```
src/server/
  serve.cc                       // RunServe: thin wrapper over ServerStack.
  serving_types.h                // result types, TaskPoster, VocabInfo.
  server_state.h / .cc           // inflight/drain serving state (+ Guard).
  server_stack.h / .cc           // assembly root: build, wire, run, teardown.
  tokenizer_pool.h / .cc         // encode pool + EncodeAwaitable + decode.
  request_stream.h               // StreamEvent + RequestStream +
                                  //   RequestStreamProducer.
  inference_service.h            // boundary interface + GenerateRequest.
  engine_core.h / .cc            // InferenceService over the real engine.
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
http/ ──► TokenizerPool ──► Tokenizer (inferx::tokenizer)
   └───► InferenceService/EngineCore (inferx::engine client API)
              └───► Request/Scheduler (engine internals, never escape)
```

- `http/` is the only coro_http/yalantinglibs touchpoint (a PRIVATE
  dependency of `inferx::server`); no public header includes framework
  types.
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
| C/E | The serving boundary gets an `InferenceService` interface plus an immutable `GenerateRequest` value type; `inferx::Request` stays engine-internal (scheduler state machine, never seen by the server). |
| D | The composition root is `ServerStack` (`src/server/server_stack.{h,cc}`): `Create(ServeConfig) → StatusOr<unique_ptr<ServerStack>>`, `Run()`, `RequestShutdown()`. |
| F | With no engine configured, completion/embedding routes are not registered (404). The interim 503 disappears in Step 3. |

### 12.2 Responsibilities

| Component | Owns | Never sees |
|---|---|---|
| `ServerStack` | component creation (StatusOr factories), wiring, engine-failure → frontend-drain hook, reverse-order teardown | endpoint logic |
| `HttpServer` | transport: listen, IO threads, limits, keepalive, signals, `Run`/`Shutdown`, route registration, drain orchestration via `ServerState` | route content, business logic |
| `Router` | route table + handler registry (owns `unique_ptr<HttpHandler>`); per-route auth flag | handler construction arguments |
| `XxxHttpHandler` | one endpoint: protocol adapter (parse, start session, render events); SSE write-back | sessions, admission, engine types |
| `ServerState` | inflight count, drain phase, `Admit()`/`BeginDrain()`, RAII `Guard` | — |
| `CompletionService`/`EmbeddingService` | serving core: sessions (admission, encode, submit, token pump, detokenization, usage); the output-processor layer | HTTP/protocol types |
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
  bool Admit();                       // drain-aware slot acquisition
  void BeginDrain();                  // kRunning → kDraining
  bool draining() const;
  std::size_t inflight() const;
  class Guard;                        // RAII slot: gated (inference
                                      // endpoints) or ungated (tracked)
};

// include/inferx/engine/inference_service.h — framework-free
// (landed Step 3; relocated to the engine layer in Step 4.5)
struct GenerateRequest {              // immutable submission spec
  RequestId id;
  std::vector<TokenId> prompt_tokens;
  sampling::SamplingParams sampling;
  double arrival_time = 0.0;
};

class InferenceService {
 public:
  virtual ~InferenceService() = default;
  virtual RequestId AllocateId() = 0;
  virtual StatusOr<RequestStream> Submit(GenerateRequest request,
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

// src/server/completion_service.h (landed, Step 6) — the serving core
struct CompletionRequest { prompt / messages_json / chat_options / sampling; };
struct CompletionEvent {   // kStarted | kTextDelta | kTerminal
  Kind kind; std::string text_delta;
  RequestId request_id; std::int64_t created;   // metadata
  FinishReason reason; SessionFailurePhase failure;
  std::uint32_t prompt_tokens, completion_tokens; Status error;
};
class CompletionService {
  CompletionStream StartSession(CompletionRequest, TaskPoster);
};
// EmbeddingService: the same shape for one-shot embedding sessions.

// src/server/server_stack.h (landed, Step 4; also CreateForTest over
// injected components for the assembly tests)
class ServerStack {
 public:
  static StatusOr<std::unique_ptr<ServerStack>> Create(const ServeConfig&);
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
| Create | handler assembles `CompletionRequest`/`EmbeddingRequest` (protocol → domain) |
| Session | `CompletionService::StartSession` — admission, encode, context check, id, submit, and the token pump as one coroutine |
| Submit | `InferenceService::Submit` — engine-side admission (shutting down → `FailedPrecondition`; queue full → `ResourceExhausted`), registers the stream |
| Execute | engine thread (Scheduler + ModelRunner); invisible to the server |
| Cancel | handler (write failure / disconnect / timeout) → `RequestStream::Cancel` → `EngineCore::Abort` → `Scheduler::AbortRequests` |
| Complete | Scheduler decides → engine thread `PopFinished` → terminal event → handler writes final frames |
| Reclaim | KV blocks: Scheduler (`Release`); session state: coroutine frame; stream state: `shared_ptr<State>` released by both sides; request object: engine drops it at `PopFinished` |

### 12.6 Boundary rules

- No framework types in public headers outside `src/server/http/`
  (`TaskPoster`, in `inferx/core`, remains the only event-loop
  abstraction crossing layers).
- The composition root's .cc files may include `http/` headers — they
  consume the frontend but never re-export framework types
  (`ServerStack`'s own header stays pimpl-clean).
- The engine never links the serving stack (`inferx_assert_not_linked`);
  the engine instead owns its client API (`include/inferx/engine`:
  InferenceService, RequestStream, EngineCore), which the serving stack
  consumes. `src/server/` includes no engine headers beyond those three.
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
  fakes can drive streams); `EngineCore` implements the interface
  (`engine_core.h` no longer includes any engine header beyond the
  request vocabulary; the GenerateRequest→Request translation lives in
  `engine_core.cc`); completion/embedding routes register only when a
  service exists (503 → 404); `FakeInferenceService`-backed e2e tests
  cover buffered/streaming completions and chat without a GPU. Also
  fixed a latent streaming bug the new tests exposed: the SSE response
  head lacked `format_type::chunked`, so coro_http wrote the default
  "200 OK" body with a Content-Length and clients discarded the chunked
  frames (streaming never worked end-to-end before).
- [x] **Step 4** — `ServerStack` landed (`server_stack.{h,cc}`):
  `Create(ServeConfig)` (validate → build → wire) with a
  `CreateForTest` seam over injected components; the engine failure
  hook (`SetFailureHook` → `RequestShutdown`) is wired for real;
  `Run()` drains the frontend then stops the engine
  (`RequestStop`/`WaitStopped`); members are declared in construction
  order for reverse teardown; `RunServe` is a two-line wrapper.
  `engine_core.h` gained a `FireFailureHookForTest` seam; the new
  `server_stack_test` covers the no-engine 404s, the stub engine's 500
  path, and the failure hook draining the frontend (Run returns OK).
- [x] **Step 4.5 — boundary relocation** — the engine-facing boundary
  moved from `src/server/` to the engine layer: `request_stream.h`,
  `inference_service.h`, and `engine_core.h` are now public engine
  headers (`include/inferx/engine/`), `engine_core.cc` lives in
  `src/engine/`, and `TaskPoster` moved to
  `include/inferx/core/task_poster.h` (shared by the engine services
  and the tokenizer pool, owned by neither layer). Namespaces changed
  `inferx::server::` → `inferx::` for the moved types; `src/server/` is
  now purely serving (http, tokenizer pool, state, stack, serving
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
- Stale framework names in code comments (e.g. `tokenizer_pool.h` still
  says "Drogon keeps handler coroutines alive"); cleaned up as the
  refactor steps touch each file.
