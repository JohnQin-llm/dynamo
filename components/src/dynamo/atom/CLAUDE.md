# Atom Component

Dynamo's Atom backend wraps AMD's ATOM-amd LLMEngine behind Dynamo's distributed
runtime. Atom uses a multi-process architecture: EngineCore subprocesses own GPU
execution; the driver process (EngineCoreManager) communicates with them via ZMQ IPC.

## Entry Point

`__main__.py` → `main.py:main()` → `main.py:worker()`

`worker()` parses args, installs graceful shutdown, then dispatches:
```
  --disagg-mode prefill  → init_llm.init_prefill()
  (default)              → init_llm.init_decode()   (aggregated or disagg decode)
```

## Config / Args

`args.py:parse_args()` returns `Config(engine_args, dynamo_args)`.

- `engine_args`: `atom.model_engine.arg_utils.EngineArgs` — Atom-native flags (--model,
  -tp, --kv_cache_dtype, --block-size, --disagg-mode, etc.)
- `dynamo_args`: `DynamoConfig` — Dynamo runtime + Atom wrapper config
- `config.serving_mode`: `DisaggregationMode.{AGGREGATED,PREFILL,DECODE}` from
  `engine_args.disagg_mode` ("null"/"prefill"/"decode")

Atom owns its argparse (`EngineArgs.add_cli_args`). Dynamo uses `parse_known_args`
to split: Dynamo flags first, remaining passed to the Atom parser. Flag names are
preserved to stay compatible with existing atom benchmark scripts.

## Handler Hierarchy

```
BaseGenerativeHandler (handler_base.py)
  Abstract base. Has config, publisher, tracing.

  BaseWorkerHandler (handler_base.py)
    Adds atom.LLMEngine, InputParamManager, cancellation monitor,
    bootstrap helpers (disagg), profiling routes.

    DecodeWorkerHandler (llm/decode_handler.py)
      Aggregated + disaggregated decode.
      Thread-to-asyncio bridge: stream_callback → asyncio.Queue.

    PrefillWorkerHandler (llm/prefill_handler.py)
      Disaggregated prefill-only.
      Yields bootstrap_info first, then calls add_prefill_only_request().
```

## Thread/Async Bridge

Atom's engine delivers tokens via `stream_callback` fired from a daemon thread inside
the driver process. The decode handler bridges this into an AsyncGenerator:

```python
token_queue = asyncio.Queue()
def stream_callback(output): loop.call_soon_threadsafe(token_queue.put_nowait, chunk)
seq = await loop.run_in_executor(None, do_preprocess_and_add)  # blocks OK in executor
async for chunk in token_queue: yield transformed chunk
```

`core_mgr.add_request()` **must** run inside `run_in_executor` — it blocks the calling
thread while dispatching to the EngineCore subprocess via ZMQ IPC.

## Atom Engine APIs

Key driver-side APIs (EngineCoreManager / LLMEngine):

| API | When | Notes |
|-----|------|-------|
| `engine_args.create_engine()` | init | Full engine init: config, tokenizer, CoreManager spawn, GPU warmup |
| `engine.get_kv_cache_info()` | after init | Static dict: `{num_blocks, block_size, ...}`. Set at READY signal. |
| `engine.get_kv_transfer_bootstrap()` | disagg only | `{host, port}` for KV RDMA bootstrap server |
| `engine.add_prefill_only_request()` | prefill handler | Enqueues prefill; `stream_callback` fires when KV sent |
| `engine.add_decode_only_request()` | decode handler | Enqueues decode; receives KV from prefill worker |
| `engine.io_processor.preprocess()` | aggregated decode | Returns `Sequence` object |
| `engine.core_mgr.add_request([seq])` | aggregated decode | ZMQ dispatch to EngineCore subprocess |
| `engine.io_processor.requests` | cleanup | Dict of in-flight sequences; pop `seq_id` when done |
| `engine.start_profile()` / `stop_profile()` | profiling | Torch profiler control |

**Not accessible from driver**: `block_manager.free_block_ids_set` lives in the
EngineCore subprocess. No GET_STATS request type exists yet. WorkerMetricsPublisher
publishes `num_free_blocks=0` until ATOM-amd adds a live stats channel.

## Disaggregated Serving

Atom uses MoRI IOEngine RDMA (not NIXL) for KV transfer.

```
PrefillWorkerHandler.generate():
  1. Yield {disaggregated_params: {bootstrap_host, bootstrap_port, bootstrap_room}}
  2. engine.add_prefill_only_request(prompt, params,
         bootstrap_info={decode_host, decode_port, bootstrap_room},
         stream_callback=on_prefill_done)
  3. Await done_event — fires when prefill completes + KV sent via RDMA

DecodeWorkerHandler.generate():
  bootstrap_info = request["bootstrap_info"]  # from PrefillRouter
  engine.add_decode_only_request(prompt, params,
      bootstrap_info=bootstrap_info, stream_callback=stream_callback)
  async for chunk in token_queue: yield
```

**Status: validated end-to-end** on MI355X + Pensando AINIC (ATOM branch
`feat/disagg-kv-transfer` at `9ce2eff` or later). The ZMQ bootstrap uses
PUSH/PULL keyed by `bootstrap_room` (see `ATOM-amd/atom/model_engine/kv_bootstrap.py`);
the Dynamo PrefillRouter activator uses a persistent `watch::Sender` so
decode-worker restarts re-link cleanly (Dynamo `amd-dynamo` commit `0c0a87bc4`
or later). See `dynamo/docs/atom-quickstart.md` for a working two-node
launch example.

## Metrics

`publisher.py:DynamoAtomPublisher`:
- **total_blocks**: Read from `engine.get_kv_cache_info()["num_blocks"]` at init (static)
- **gpu_cache_usage**: Always 0.0 — requires live free_blocks from EngineCore subprocess
- **num_free_blocks** (WorkerMetricsPublisher): Always 0 — same blocker
- **kv_publisher**: None — atom has no ZMQ KV event emitter yet

The `run()` loop is a placeholder; real metrics would need ATOM-amd to emit a ZMQ
stats channel or add a GET_STATS IPC request type.

## Graceful Shutdown

`shutdown.py:install_graceful_shutdown()` owns SIGTERM/SIGINT via `signal.signal()`
(not `loop.add_signal_handler`). Monkey-patches `loop.add_signal_handler` to capture
atom's internal signal registrations as deferred handlers, run after `serve_endpoint`
exits. Same pattern as sglang's shutdown.py.

## Registration

`register.py:register_model_with_readiness_gate()` builds `ModelRuntimeConfig` from:
- `engine.get_kv_cache_info()` → `total_kv_blocks`
- `engine.get_kv_transfer_bootstrap()` → `set_disaggregated_endpoint()` (prefill only)
- `engine_args.method == "mtp"` → `enable_eagle = True`
- `engine_args.data_parallel_size` → `data_parallel_size`

Calls Rust `register_model()` which downloads `config.json` + tokenizer.

## Compat Shim

`_compat.py` — all atom imports likely to move between atom releases go here.
Currently shims: `LLMEngine`, `SamplingParams`, `Sequence`, `RequestOutput`.

## File Index

```
atom/
  _compat.py               # Atom API compat shim
  __main__.py              # Entry point
  main.py                  # Worker dispatch (prefill vs decode)
  args.py                  # Config parsing (EngineArgs + DynamoConfig)
  backend_args.py          # Dynamo-specific Atom CLI flags
  init_llm.py              # init_decode(), init_prefill()
  register.py              # Model registration
  publisher.py             # Prometheus metrics (Atom-only, no ZMQ yet)
  protocol.py              # Pydantic request/response models
  shutdown.py              # Graceful shutdown with deferred signal handling
  request_handlers/
    handler_base.py        # BaseGenerativeHandler, BaseWorkerHandler
    llm/
      decode_handler.py    # DecodeWorkerHandler (agg + disagg)
      prefill_handler.py   # PrefillWorkerHandler (disagg prefill)
  tests/
    conftest.py            # Skip atom tests if atom not installed
    test_atom_unit.py      # Unit tests: finish reason, sampling params, serving mode
```

## See Also

- **End-user quickstart (single-node agg + two-node disagg):**
  `dynamo/docs/atom-quickstart.md`
- **ATOM engine disagg design (ZMQ protocol, scheduler fast path, AINIC tuning):**
  `ATOM-amd/docs/disaggregated_serving_guide.md`
- **Container:** `dynamo/container/Dockerfile.rocm-atom-disagg`

## Common Pitfalls

- **core_mgr.add_request() blocks**: Must run in `run_in_executor`. Direct call from
  async context blocks the event loop for the ZMQ IPC round trip.
- **seq_id must be captured before generator starts**: `io_processor.requests.pop(seq.id)`
  in the `finally` block needs `seq_id = seq.id` captured before the async loop, because
  `seq` may be GC'd or reassigned by the time cleanup runs.
- **get_kv_cache_info() is static**: Returns the same dict every call. Set once when
  EngineCore sends the READY signal. Don't call it in a polling loop.
- **disagg_mode values**: "null" (aggregated), "prefill", "decode" — nothing else.
- **bootstrap_room source**: PrefillHandler generates a random room ID and yields it
  first. PrefillRouter passes it back in `bootstrap_info` so both sides share the same
  room. The handler must accept the router-provided room via `req_bootstrap.get("bootstrap_room", bootstrap_room)`.
