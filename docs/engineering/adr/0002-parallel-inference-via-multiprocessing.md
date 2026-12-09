# ADR-0002: Parallel Inference via Multiprocessing Worker Pools

## Status

Accepted

## Context

CPython's Global Interpreter Lock (GIL) serialises execution of Python
bytecode within an interpreter. This can limit throughput for workloads
that spend much of their time running Python code. Native runtimes can
release the GIL and use multiple CPU threads.

Options considered:

1. **Threading** — the GIL limits parallelism for CPU-bound Python bytecode
   within one interpreter.
2. **`concurrent.futures.ProcessPoolExecutor`** — simple but lacks model
   lifecycle management (load/unload per worker).
3. **Custom multiprocessing workers with message queues** — full control over
   worker lifecycle, model loading, and environment isolation.
4. **External process orchestration (e.g., Ray)** — powerful but introduces a
   heavy dependency.

## Decision

Implement parallel inference using custom `multiprocessing.Process` workers
coordinated by a `Dispatcher` and `InferencePool`:

- Each `Worker` runs its own asyncio event loop and `MultiModelRegistry`.
- The main process sends `ModelRequestMessage` (inference) and
  `ModelUpdateMessage` (load/unload) via per-worker `multiprocessing.Queue`s.
- Workers return `ModelResponseMessage` on a shared response queue.
- The `Dispatcher` maps response messages back to `asyncio.Future`s in the
  main process.
- MLServer detects crashed workers via SIGCHLD. The owning pool starts a
  replacement and reloads the models assigned to that pool.

The `InferencePoolRegistry` also isolates custom Python environments. For
models declaring an `environment_tarball` or `environment_path`, the
environment identity and optional group ID determine which pool they share.
Each pool runs its workers in the selected Python environment.

## Consequences

**Benefits:**
- True CPU parallelism for inference, bypassing the GIL.
- Models are isolated per-worker — a crash in one model's predict does not
  affect the main process.
- Environment isolation allows different models to use different Python
  dependencies without conflicts.
- Transparent to the model author — the `MLModel` API is unchanged.

**Trade-offs:**
- Each worker loads its own copy of the models assigned to its pool. Increasing
  `parallel_workers` increases the number of loaded copies per pool.
- IPC overhead for serialising requests/responses through `Queue`s.
- Workers ignore SIGINT/SIGTERM (the main process coordinates shutdown),
  which can complicate debugging.
- The `select()` loop on queue file descriptors relies on CPython
  implementation details of `multiprocessing.Queue`.
