# Serving Stack Design

## 1. Architecture Overview

Both the HTTP handlers and [standalone C++ example](../examples/cpp/main.cc)
call the same [Engine API](../include/inferx/engine/engine.h). The caller
provides the event loop. Each HTTP handler holds its admission slot through
the last write and session cleanup.

```mermaid
flowchart LR
    H[HTTP handler] -->|GenerationInput or EmbeddingInput| E[Engine]
    C[C++ caller] --> E
    E -->|EncodeAsync| T[TokenizerService]
    H -->|tokenize or detokenize| T
    T -->|prompt tokens via TaskPoster| E
    E -->|SessionResources submits Request| B[EngineCore]
    B --> L[EngineLoop]
    L --> S[Scheduler]
    L --> M[ModelRunner]
    L --> O[OutputProcessor]
    O -->|RequestStream| E
    E -->|session events| H
    E -->|session events| C
```

**Core principles**

- Handlers own HTTP admission and translate between OpenAI JSON and
  protocol-neutral events. Sessions (encoding, submission, the token pump)
  run as engine coroutines. EngineCore receives token IDs and sampling settings.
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

[`TaskPoster`](../include/inferx/core/task_poster.h) lets workers enqueue
continuations on the caller's event loop. Supply a thread-safe `post`
that queues work even when called from the event loop itself.

Prompt inputs and engine stream events:

```cpp
using Prompt = std::variant<TextPrompt, ChatPrompt>;  // tokenizer/prompt.h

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

## 3. TokenizerService

[TokenizerService](../include/inferx/tokenizer/tokenizer_service.h) belongs to
`inferx::tokenizer`. The HTTP tokenization handlers and engine sessions share
one service. Its [private pool](../src/tokenizer/tokenizer_pool.h) owns the
bounded queue, callback jobs and per-thread decoders.

```cpp
class TokenizerService {
 public:
  static StatusOr<std::shared_ptr<TokenizerService>> Create(
      const ModelConfig& model, size_t workers, size_t queue_limit);
  EncodeAwaitable EncodeAsync(Prompt prompt, TaskPoster poster);
  StatusOr<std::string> Decode(std::span<const TokenId> ids,
                               bool skip_special_tokens = true);
  StatusOr<StreamDetokenizer> CreateStreamDetokenizer();
  VocabInfo vocab_info() const;
  void RequestStop();
  void WaitStopped();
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

### 4.1 Calling Engine from C++

The [example](../examples/cpp/generate.h) uses one async_simple executor
thread to run the caller coroutine and posted tasks. The main thread
waits for the terminal event, calls `RequestStop()` and joins workers
with `WaitStopped()`. The executable links to `inferx::engine` and
`inferx::async_simple`. Run it from the repository root with a local checkpoint.

```sh
cmake --build build --target inferx_engine_example
build/examples/cpp/inferx_engine_example models/Qwen3-0.6B "Explain how a compiler works."
```

Selected declarations from [engine.h](../include/inferx/engine/engine.h) follow.

```cpp
static StatusOr<std::unique_ptr<Engine>> Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel, std::shared_ptr<TokenizerService> tokenizers);
CompletionStream Generate(GenerationInput input, TaskPoster poster);
EmbeddingStream Embed(EmbeddingInput input, TaskPoster poster);
void Cancel(RequestId id);
```

Generation, embedding and asynchronous encoding share the same `Prompt`.
Use `TextPrompt{"hello"}` for raw text or `ChatPrompt{messages_json}` for
serialized chat messages. Text uses its own encoding options. Chat applies
the template before truncation and never adds extra special tokens.
The HTTP embeddings endpoint continues to accept text only.

Supply validated sampling settings for generation. Read events with `co_await stream.Next()`. Check the terminal even
if no start was received. Use `stream.Cancel()` at any time, or
`engine.Cancel(id)` after receiving the ID. Keep the loop running through
terminal delivery, including after cancellation. Joining the workers cannot
run the caller's pending continuations. Stopping the engine leaves the shared tokenizer service available.
Its owner drains outstanding clients before stopping the service.

### 4.2 Internal token delivery

Generation and embedding coroutines retain the same `SessionResources`
object to keep the service and backend alive while suspended.
`request_stream.h` defines `StreamEvent` and
aliases the generic delivery machinery — `EventStream`/
`EventStreamProducer` in `inferx/core/event_stream.h` — into
`RequestStream`. `SessionResources::Submit` constructs a move-only `Request` after encoding
and transfers ownership to `EngineCore::Submit`.

```cpp
class EngineCore {
 public:
  StatusOr<RequestStream> Submit(Request request, TaskPoster poster);
  void Cancel(RequestId id);
};

using RequestStream = EventStream<StreamEvent>;
```

Each `Engine` owns one atomic ID counter shared by generation and embedding.
The first ID is 1. The session obtains an ID after encoding and validation,
then moves the prompt and sampling parameters into `Request`.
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

`EngineCore` owns the worker thread, `EngineLoop` and the production
`ModelRunner`. Tests pass a concrete core to `Engine::CreateForTest`.
`test::MakeCore` uses CPU attention and a deterministic step executor with
the production scheduler, cancellation queue and output processor. For
precise timing or payloads the runner cannot produce, tests drive the
same command queue manually or with a scripted consumer.

---

## 5. HTTP Layer (`src/server/http/`)

The frontend uses coro_http from yalantinglibs. Only HTTP code includes
cinatra and coro_io. The session implementation files use async_simple
through the engine target's private dependency.

### 5.1 HttpServer

```cpp
HttpServer server(std::move(server_config), std::move(router), state);
// Another thread can call server.Shutdown() to trigger the drain.
server.Run();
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
- The idle timeout accounts for keepalive and `request_timeout`.
  The admission limit bounds in-flight inference requests. Queue, request
  and individual SSE write deadlines remain open work.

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
3. Allocate a nonzero ID from the same counter used by `Engine::Embed`.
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
| No inference engine | Route omitted | 404, route omitted |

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
timeouts remain open work.

---

## 7. Threading Model

| Thread(s)              | Count | Runs                                            |
|------------------------|-------|--------------------------------------------------|
| coro_http IO threads   | N     | handler + session coroutines, SSE writes, decode |
| TokenizerPool workers  | M     | chat template + prompt encode                    |
| Engine thread          | 1     | scheduler, model execution and output delivery          |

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
- `HttpServer::Shutdown`, `Engine::Cancel` and `EngineCore::Submit`:
  thread-safe.

---

## 8. Coroutine Design Notes

The handler consumes text deltas while the generation session consumes
token batches. These are separate queues. The engine's `max_pending_tokens`
threshold covers the token queue only. When the session drains it, a
`ResumeCommand` wakes the scheduler. A slow socket can still hold up the
handler while decoded text accumulates. The shutdown deadline interrupts
blocked writes (§9).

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
   joins the IO pool. `ServeApp` stops and joins the tokenizer and engine workers and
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

`ServeApp::Create` validates the config and creates a tokenizer service.
It passes the same service to `Engine::Create` and the HTTP route builder.
`BuildRoutes` registers text, chat and embedding endpoints only when an
engine is present. Tokenization and system endpoints work independently.

The engine failure hook requests a frontend drain from the engine thread.

```cpp
engine_->SetFailureHook([this](Status status) {
  INFERX_LOG(ERROR) << "engine failure; draining the frontend: " << status;
  Shutdown();
});
```

`Run()` blocks in the frontend through the drain, then stops the engine and tokenizer service
(`RequestStop` → `WaitStopped`) before the components unwind. The
public header is pimpl-clean. `CreateForTest(config, tokenizer, backend)` validates the frontend
settings and accepts an optional inference backend. Tests exercise bind failures,
concurrent shutdown, restart and the failure hook through this entry point.

## 11. Directory Structure / Dependency Direction

```
include/inferx/tokenizer/
  prompt.h                      // Prompt, TextPrompt, ChatPrompt
  tokenizer_service.h           // TokenizerService, EncodeAwaitable
  stream_detokenizer.h          // incremental text decoding
  vocab_info.h                  // vocabulary metadata
include/inferx/engine/
  engine.h                      // creation, inference and lifecycle
  session_types.h               // generation and embedding input and output
  request_stream.h              // engine token events
  engine_core.h                 // submission and worker lifecycle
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
    http_handler.h               // endpoint base interface.
    router.h                     // route table + handler ownership.
    routes.h / .cc               // BuildRoutes: HandlerDeps → the table.
    completion_handler.h         // CompletionHttpHandler<Rpc> (chat/text):
                                  //   protocol adapters over Engine.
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
http/ ──► Engine ──► EngineCore ──► Scheduler
  │         │
  └─────────┴──────► TokenizerService ──► TokenizerPool ──► Tokenizer
```

- `inferx::tokenizer` has no link dependency on the engine or server.
  Engine and tokenizer public headers do not include HTTP frameworks.
- The engine never links the serving stack
  (`inferx_assert_not_linked` in `src/server/CMakeLists.txt`).

## 12. Component boundaries

### 12.1 Ownership

`ServeApp` owns the engine and frontend. Handlers borrow the engine.
Sessions share its resources. Only [SessionResources::Submit](../src/engine/session_resources.h)
constructs the scheduler request in production. The command queue transfers
it to the engine thread.

### 12.2 Responsibilities

| Component | Owns | Never sees |
|---|---|---|
| `ServeApp` | component creation (StatusOr factories), wiring, engine-failure → frontend-drain hook, reverse-order teardown | endpoint logic |
| `HttpServer` | transport: listen, IO threads, limits, keepalive, signals, `Run`/`Shutdown`, route registration, drain orchestration via `ServerState` | route content, business logic |
| `Router` | route table + handler registry (owns `unique_ptr<HttpHandler>`); per-route auth flag | handler construction arguments |
| `XxxHttpHandler` | one endpoint: validate, admit, start session, render events and handle failed writes | scheduler state, KV pages |
| `ServerState` | inflight count, `BeginDrain()`, RAII `Guard` | — |
| `Engine::Generate` / `Engine::Embed` | encoding, submission, token delivery, detokenization and usage | HTTP/protocol types |
| `EngineCore` | engine thread + Scheduler/ModelRunner loop; `RequestId → RequestStream` routing; Abort forwarding; backpressure; failure hook | HTTP/protocol formatting |
| `TokenizerPool` | bounded encoding and per-thread decoders (§3) | — |
| `openai_format` | JSON parsing and formatting | — |

The [migration plan](engine_refactor_plan.md) records the retired interfaces.
See the [regression report](engine_refactor_results.md) for the final comparison.
