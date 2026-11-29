# ADR-0006: Multi-Frontend Shared-Pool Serving and Frontend Batching

## Status

Accepted

## Context

Two scaling limits share one root cause: the MLServer frontend (REST and
gRPC parsing, validation, response serialisation) and the adaptive
batcher both run in the main process.

1. **Frontend saturation.** A single Python process cannot use more than
   one core for request parsing and response serialisation. At high
   request rates the frontend, not the model, becomes the bottleneck.
2. **Batch placement.** The adaptive batcher wrapped the `ParallelModel`
   in the main process, so batching scaled with the frontend — but the
   frontend itself did not scale. Concentrating batching in a single
   worker instead would serialise batch assembly with inference on that
   worker while the rest of the pool idles.

Options considered:

1. **N independent MLServer replicas behind a load balancer.** Rejected
   as the in-process solution: every replica loads its own copy of
   every model (N x memory, critical for GPU), and the model repository
   API gains no single-facade semantics.
2. **A central broker process between frontends and workers.** Rejected:
   every inference payload would transit one extra process (one extra
   serialisation hop and one extra event loop in the hot path),
   recreating the single-process bottleneck the design removes.
3. **N frontends sharing one inference pool**, with the supervisor
   process owning the pool and coordinating model lifecycle over
   control pipes. Keeps one copy of every model, keeps the data plane
   peer-to-peer (ZeroMQ), and batches in the frontend processes.

## Decision

1. Add a `frontend_workers` setting (default `0`). At `N >= 1` a
   `FrontendSupervisor` process spawns `N` frontend processes serving
   gRPC on the shared port via `SO_REUSEPORT` and REST through a
   single listening socket the supervisor binds once and shares by
   file descriptor with every frontend (one accept queue; each
   frontend publishes its open-connection count into a shared array
   and accepts cooperatively, least-loaded first), owns the single
   inference pool, and coordinates model loads/unloads: operations
   arriving at any frontend are applied on the pool and broadcast so
   every frontend serves the model; the origin's call returns only
   after every live frontend has acknowledged.
2. Require `parallel_inference_transport = "zmq"` and
   `parallel_workers >= 1` at `N >= 1` (startup validation): the queue
   transport is parent-child, and without a pool each frontend would
   load its own model copies.
3. Run the adaptive batcher in the **frontend processes** (the main
   process at `frontend_workers = 0`). Each frontend's batcher merges
   the requests it receives, then dispatches the formed batch to the
   least-in-flight worker, so batch execution spreads across the whole
   pool. With multiple frontends each batcher sees its own frontend's
   traffic: the smaller per-frontend batches are dominated by the
   execution spread (measured: supervised single-model batching
   throughput at `frontend_workers = 2..4` exceeds the direct server's
   placement by 13-15%, at identical CPU per request).
   `rest_worker_json` / `rest_worker_binary` compose with adaptive
   batching: the raw worker path's routing condition only applies to
   models without batching, so batched requests always parse in the
   frontend and reach its batcher.
4. Cancellation is frontend-local: a client disconnect during a
   pending dispatch cancels the frontend task, and the batcher's
   response-future cancellation evicts the queued request before it
   enters a batch (the collection loop skips requests whose future is
   done). Eviction is best-effort — a lost eviction merely wastes one
   execution. Because the batcher and the dispatcher share a process,
   cancellation needs no cross-process protocol at all: workers are
   pure executors with no request-eviction state.
5. Children arm `PR_SET_PDEATHSIG` (Linux) so a killed supervisor
   leaves no orphans; shutdown drains frontends first, then stops
   workers through their control queues. Crashed frontends restart with
   exponential backoff (1s doubling, capped at 16s) up to
   `frontend_max_restarts` (default 5) per frontend.

### REST listener design (shared socket, least-loaded accepting)

REST deliberately does not use `SO_REUSEPORT`: the supervisor binds ONE
listening socket and shares it by file descriptor with every frontend,
and each frontend accepts cooperatively — publishing its
open-connection count into a shared array and deferring (up to 5 ms)
whenever a less loaded peer can take the connection.

- **Motivation**: the kernel's `SO_REUSEPORT` hash distributes
  connections blindly; under real client patterns (few source
  tuples, keep-alive reuse) a small subset of frontends receives
  nearly all connections while others stay idle. The shared queue
  makes the initial assignment least-loaded by construction.
- **Additional properties**: the port is bound once (conflicts fail
  fast instead of crash-looping through the restart budget) and is
  held by the supervisor across frontend restarts (pending
  connections queue instead of being refused).
- **Rejected**: keeping `SO_REUSEPORT` for REST (the measured skew);
  a supervisor-side accept proxy (an extra hop on every request).
- **Scope**: gRPC and the metrics endpoint keep `SO_REUSEPORT`
  deliberately — gRPC connections are long-lived and multiplexed
  (HTTP/2), so initial-assignment skew matters far less than for
  REST's per-connection model, and the grpcio Python API exposes no
  shared-socket mechanism (verified against the official wheels).

## Consequences

- Frontend-bound throughput scales with `frontend_workers` (measured
  ~1.9x at N=2 with a single worker owning the remaining bottleneck).
- Batched supervised throughput exceeds the direct-server placement
  by 13-15% at `frontend_workers = 2..4` at identical CPU per request;
  the least-in-flight dispatch keeps tails stable across the pool.
- Model operations gain cross-process acknowledgement semantics;
  frontend crashes auto-ack their pending slots so operations resolve
  immediately.
- The supervisor's control plane uses inherited multiprocessing pipes
  (small, reliable messages); the ZeroMQ data plane stays peer-to-peer
  with per-frontend reply routing.
- Metrics rely on the existing Prometheus multiprocess mode: every
  frontend's `/metrics` reports server-wide totals.
