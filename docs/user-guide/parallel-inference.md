# Parallel Inference

Out of the box, MLServer includes support to offload inference workloads to a
pool of workers running in separate processes.
This allows MLServer to scale out beyond the limitations of the Python
interpreter.
To learn more about why this can be beneficial, you can check the [concurrency
section](#concurrency-in-python) below.

![The default single-process topology: one server process owning the
REST/gRPC endpoints and a pool of inference workers. The
multi-frontend extension of this topology is described in the
Multi-Frontend section below.](../assets/parallel-inference.svg)

By default, MLServer will spin up a pool with only one worker process to run
inference.
All models will be loaded uniformly across the inference pool workers.
To read more about advanced settings, please see the [usage section
below](#usage).

## Concurrency in Python

The [Global Interpreter Lock
(GIL)](https://wiki.python.org/moin/GlobalInterpreterLock) is a mutex lock that
exists in most Python interpreters (e.g. CPython).
Its main purpose is to lock Python’s execution so that it only runs on a single
processor at the same time.
This simplifies certain things to the interpreter.
However, it also adds the limitation that a **single Python process will never
be able to leverage multiple cores**.

When we think about MLServer's support for [multi-model serving via the Model
Repository](../examples/model-repository/README.md), this could lead to scenarios where a
**heavily-used model starves the other models** running within the same
MLServer instance.
Similarly, even if we don't take multi-model serving into account, the **GIL also makes it harder
to scale inference for a single model**.

To work around this limitation, MLServer offloads the model inference to a pool
of workers, where each worker is a separate Python process (and thus has its
own separate GIL).
This means that we can get full access to the underlying hardware.

### Overhead

Managing the Inter-Process Communication (IPC) between the main MLServer
process and the inference pool workers brings in some overhead.
MLServer manages worker processes through `multiprocessing` and uses
`multiprocessing.Queue` for inference messages by default. The optional ZeroMQ
transport changes inference IPC while retaining queues for model control.
Both transports serialize requests and responses. See
[Inference Performance Options](./performance.md) for configuration and the
related REST and gRPC conversion options.

IPC overhead can be **particularly noticeable for lightweight inference
methods**, where it can take a large percentage of the overall time.
In these cases (which can only be assessed on a model-by-model basis), the user
has the option to [disable the parallel inference feature](#usage).

For regular models where inference can take a bit more time, this overhead is
usually offset by the benefit of having multiple cores to compute inference on.

## Usage

By default, MLServer will always create an inference pool with one single
worker.
The number of workers (i.e. the size of the inference pool) can be adjusted
globally through the server-level `parallel_workers` setting.

### `parallel_workers`

The `parallel_workers` field of the `settings.json` file (or alternatively, the
`MLSERVER_PARALLEL_WORKERS` global environment variable) controls the size of
MLServer's inference pool.
The expected values are:

- `N`, where `N > 0`, will create a pool of `N` workers.
- `0`, will disable the parallel inference feature.
  In other words, inference will happen within the main MLServer process.

## Multi-Frontend Serving

The REST and gRPC frontends of a single MLServer process can become the
bottleneck at high request rates, since request parsing and response
serialisation share one Python process (and its GIL) with the inference
dispatch loop.
The `frontend_workers` setting scales that layer across multiple
processes while keeping a single copy of every model in memory.

```json
{
  "frontend_workers": 4,
  "parallel_workers": 2,
  "parallel_inference_transport": "zmq"
}
```

### How it works

At `frontend_workers = 0` (the default) nothing changes: MLServer runs
as a single process exactly as before.
At `N >= 2`, a supervisor process:

- spawns `N` frontend processes, all serving gRPC on the same port
  (`SO_REUSEPORT`) and REST through a single listening socket shared
  across them (one accept queue; each frontend accepts
  cooperatively, least-loaded first),
- owns the single shared inference pool, so every model exists once in
  memory regardless of the frontend count, and
- coordinates model loads and unloads across the frontends: a model
  loaded through any frontend becomes servable on all of them, and the
  load call returns only after every frontend has applied it.

```mermaid
flowchart TB
    CLIENT["Clients"] -->|"REST (shared socket) / gRPC (SO_REUSEPORT)"| FE0 & FE1 & FEN

    subgraph "Supervisor Process"
        SUP["FrontendSupervisor"]
        POOL["Shared Inference Pool"]
        SUP --- POOL
    end

    subgraph "Frontend 0"
        FE0["REST + gRPC + Dispatcher"]
    end
    subgraph "Frontend 1"
        FE1["REST + gRPC + Dispatcher"]
    end
    subgraph "Frontend N"
        FEN["REST + gRPC + Dispatcher"]
    end

    FE0 & FE1 & FEN -->|"Inference requests (ZeroMQ)"| POOL
    POOL -->|"Replies, routed per frontend"| FE0 & FE1 & FEN
```

### Requirements and behaviour

- `frontend_workers` must be `0` (the default, direct server) or
  `>= 2` (parallel frontends); `1` is rejected at startup — the
  supervised topology runs a supervisor process and control plane, and
  a single frontend provides no parallelism for them.
- Requires `parallel_workers >= 1` and
  `parallel_inference_transport = "zmq"` (validated at startup; the
  queue transport is parent-child and cannot be shared).
- Adaptive batching runs in the frontend processes: each frontend's
  batcher merges the requests it receives, then dispatches the formed
  batch to the least-loaded worker. `rest_worker_json` /
  `rest_worker_binary` compose with adaptive batching: the raw worker
  path only applies to models without batching, so batched requests
  always parse in the frontend and reach its batcher.
- Each frontend exposes the same `/metrics` endpoint backed by
  [Prometheus multiprocess mode](./metrics.md); scraping any frontend
  reports server-wide totals.
- Every REST response carries an `x-mlserver-frontend-id` header
  identifying the frontend process that served it — useful to verify
  connection distribution from the client side.
- A crashed frontend is restarted automatically (with capped
  exponential backoff) and receives the full model registry again.
- On shutdown the frontends drain in-flight requests first; the
  inference workers stop afterwards.
- On Linux, all child processes terminate automatically if the
  supervisor is killed.
- Model operations return within `model_operation_timeout` (default 60
  seconds): the pool load/unload plus every frontend's apply and
  acknowledgement. The same timeout also bounds control-pipe delivery
  (including restart replay sends): tuning it down aggressively can
  burn restart budgets during slow replays. Crashed frontends restart with exponential backoff
  (1s doubling, capped at 16s), giving up after `frontend_max_restarts`
  (default 5) attempts per frontend.
- Inference requests wait for their reply without a deadline by
  default (matching unbounded model execution times). Setting
  `inference_timeout` bounds the wait per request: a reply dropped in
  flight (for example, a frontend that stopped receiving) fails the
  request with a timeout instead of leaving its connection hung
  forever. Set it comfortably above your slowest model plus batch
  window.

  When the deadline expires, the request fails with HTTP `504 Gateway
  Timeout` (REST) or gRPC `DEADLINE_EXCEEDED` and the message
  "Inference request timed out" — so clients and retries can tell a
  timing failure from a server fault apart. Timeouts from any other
  source inside request handling (a custom handler's or model's own
  internal deadline) keep the generic `500` / `INTERNAL` they have
  always had: only the inference deadline maps to `504`.

### `frontend_workers`

The `frontend_workers` field of the `settings.json` file (or the
`MLSERVER_FRONTEND_WORKERS` environment variable) controls the number of
frontend processes.
The expected values are:

- `N`, where `N >= 2`, enables the multi-process topology described
  above (`N` is capped at `64`); any such value requires the `zmq`
  transport and `parallel_workers >= 1`.
- `0` (the default) keeps the original single-process behaviour: a
  direct server with no supervisor, the only topology where models can
  opt out of the inference pool and run in-process.

Two operational consequences of the shared-port topology are worth
knowing: REST connections are assigned by least-loaded accepting (the
frontends cooperate over one accept queue), but a readiness probe
that samples a single gRPC connection still lands on one frontend at
a time (gRPC keeps kernel-level port balancing) — a degraded frontend
is only visible
to a fraction of probes, so probe repeatedly or through a load
balancer that spreads connections.

## Choosing a configuration

Start from one question: **where does your deployment's time go?**
The guidance below is drawn from measured behaviour across payload
sizes, protocols and topologies; your own workload should be benchmarked
before and after any change.

### Tier 1 — the main process alone (`frontend_workers=0`, default)

The direct server is the zero-risk default: on default settings it
performs the same as the previous release. Choose it when:

- **Requests are small.** The multi-process hop costs more than it
  saves on tiny payloads — the per-request process overhead exceeds
  the parallelism win.
- **The node is CPU-constrained.** Each frontend is a full server
  stack and adds per-request CPU overhead that a tight CPU budget
  cannot afford.
- **A single request's latency matters most.** The direct server has
  the lowest per-request overhead; every process boundary adds work.
- **The accelerator is already saturated** (e.g. `cuda_graph`
  enabled). On execution-bound workloads, frontends cannot help —
  spend on workers and model configuration instead.

### Tier 2 — main process + parallel workers (`frontend_workers=0`, `parallel_workers >= 1`)

Workers separate model execution from the serving process — the right
shape when **execution is the bottleneck but serving CPU is not**.
The data-path options deliver their gains in this tier alone:

- **REST JSON in workers** (`rest_worker_json=true`) distributes parse
  and serialization CPU across the worker pool — the largest gains
  come on large payloads.
- **Binary tensor data** (`rest_binary_tensor=true`) removes JSON
  overhead on numeric payloads entirely.
- **GPU models**: the worker count is GPU-memory-bound, not
  core-bound — one or two workers per GPU replica is typical. CPU
  models scale with cores and model size.

### Tier 3 — multi-frontend + parallel workers (`frontend_workers >= 2`)

The supervised topology parallelises the serving path itself. Enable it
when **request handling (parsing, validation, serialization) saturates
before the models do** — typically large payloads at high request
rates:

- **Large payloads at high concurrency**: tail latency improves
  substantially once the frontend stops being the serialization
  bottleneck.
- **Batched models at high concurrency**: each frontend's batcher
  merges its share of traffic and dispatches formed batches
  least-in-flight across the whole pool — the biggest wins over the
  single-process topology come at scale. Keep per-frontend concurrency
  at or above `max_batch_size`, or batches form under-filled.
- **Concurrent multi-model traffic**: load spreads evenly across the
  worker pool regardless of model, improving both throughput and tail
  latency under mixed traffic.
- **Multi-model repositories scale by memory, not count**: resident
  model count is not a tuning axis — the registry and dispatch
  overhead stays flat from a handful of models to dozens on one
  worker. The practical limit is worker memory (each worker holds
  every model in its pool). Model load, unload and reload under live
  traffic are safe: lifecycle operations do not drop in-flight
  requests.
- **Zero-downtime resilience**: a killed frontend is restarted by the
  supervisor with state replay while the surviving frontends absorb
  its traffic with no request loss. This property exists only in this
  tier.

Requirements and costs of this tier: the ZeroMQ transport (the default
queue transport is parent-child), `parallel_workers >= 1`, the CPU
premium and small-payload penalty from Tier 1's list, and enough client
connections to spread across frontends (see the gRPC note below).

### Quick reference

| Workload | Recommended | Why |
|---|---|---|
| Single model, latency-first | `frontend_workers=0` (default) | Lowest per-request overhead; default behaviour unchanged |
| Single model, throughput-first | `frontend_workers=2`, `parallel_workers=4-8`, `parallel_inference_transport="zmq"` | Frontends parallelise request handling while workers parallelise execution |
| Batched models (`max_batch_size > 1`) | `frontend_workers >= 2` with `parallel_workers >= 2` | Formed batches dispatch least-in-flight across the pool; best at high concurrency |
| Multi-model serving | `frontend_workers >= 2` with a shared pool | Even distribution across workers regardless of model |
| Small payloads | `frontend_workers=0` | Process overhead exceeds the parallelism win |
| CPU-constrained | `frontend_workers=0` | Each frontend is a full server stack with per-request CPU overhead |

Boundaries worth knowing:

- **Frontends beyond workers** (`frontend_workers >
  parallel_workers`) add serving CPU without execution capacity and
  split adaptive-batching traffic into smaller batches — a startup
  warning calls this out.
- **High frontend counts at low concurrency** form smaller batches:
  batches form best when concurrency per frontend stays at or above
  `max_batch_size`.
- **Few long-lived gRPC connections** can concentrate on one
  frontend (the kernel balances per connection): keep client
  connection counts at or above the frontend count, or front the
  server with a load balancer that spreads connections.
