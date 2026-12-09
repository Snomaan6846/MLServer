# Parallel Inference

Out of the box, MLServer includes support to offload inference workloads to a
pool of workers running in separate processes.
This allows MLServer to scale out beyond the limitations of the Python
interpreter.
To learn more about why this can be beneficial, you can check the [concurrency
section](#concurrency-in-python) below.

![](../assets/parallel-inference.svg)

By default, MLServer will spin up a pool with only one worker process to run
inference.
Every worker in a pool loads each model assigned to that pool.
To read more about advanced settings, please see the [usage section
below](#usage).

## Concurrency in Python

The [Global Interpreter Lock
(GIL)](https://wiki.python.org/moin/GlobalInterpreterLock) in CPython allows
only one thread to execute Python bytecode at a time within an interpreter.
Native inference runtimes can release the GIL and use multiple CPU threads
within one worker.

When we think about MLServer's support for [multi-model serving via the Model
Repository](../examples/model-repository/README.md), this could lead to scenarios where a
**heavily-used model starves the other models** running within the same
MLServer instance.
Similarly, even if we don't take multi-model serving into account, the **GIL also makes it harder
to scale inference for a single model**.

To work around this limitation, MLServer offloads the model inference to a pool
of workers, where each worker is a separate Python process (and thus has its
own separate GIL).
Workers can execute Python code in parallel within the CPU resources available
to the server.

### Overhead

Managing the Inter-Process Communication (IPC) between the main MLServer
process and the inference pool workers brings in some overhead.
MLServer manages worker processes through `multiprocessing` and uses
`multiprocessing.Queue` for inference messages by default. The ZeroMQ
transport changes inference IPC while retaining queues for model control.
Both transports serialize requests and responses. See
[Inference Performance Options](./performance.md) for configuration and the
related REST and gRPC conversion options.

IPC overhead can be **particularly noticeable for lightweight inference
methods**, where it can take a large percentage of the overall time.
In these cases (which can only be assessed on a model-by-model basis), the user
has the option to [disable the parallel inference feature](#usage).

The trade-off depends on the workload. Measure throughput and latency at the
same offered load before increasing the worker count.

## Usage

MLServer defaults to one worker per inference pool.

### `parallel_workers`

The `parallel_workers` field of the `settings.json` file (or alternatively, the
`MLSERVER_PARALLEL_WORKERS` environment variable) sets the worker count per
pool.

- A positive integer sets the number of workers in each pool.
- `0` disables parallel inference for the server. Inference runs in the main
  process.
- Negative server values fail settings validation.

### Model groups and worker sizing

The server starts a default pool when `parallel_workers` is positive, even
when the pool has no models. Parallel models using the server's Python
environment use the default pool if their group ID is absent or empty. To
place them in a named pool, set `parameters.inference_pool_gid` to the same
nonempty string in their `model-settings.json` files. For custom environments,
the environment identity and group ID together determine the pool. Within
the same custom environment, an empty string and no group ID select separate
pools.

If a group ID for the server's environment matches the key of a custom
environment pool, MLServer rejects the conflicting load and keeps the
existing pool serving. Choose a different group ID to resolve the conflict.

For two ONNX models A and B, the following counts exclude the main server and
multiprocessing helper processes.

| Settings | Inference workers | ONNX sessions |
| --- | ---: | ---: |
| A and B in the default pool, `parallel_workers: 1` | 1 | 2 |
| A and B in the default pool, `parallel_workers: 2` | 2 | 4 |
| Different nonempty group IDs for A and B, `parallel_workers: 1` | 3, including the idle default worker | 2 |

A pool takes its own copy of the server settings when created and uses it
for initial and replacement workers. A replacement worker reloads the
committed models in its own pool. CUDA workers in multiple pools can use
the same visible device. Account for all their sessions within that device's
memory budget and configure device assignment separately from grouping.

The deprecated model-level `parallel_workers` setting still allows a model to
opt out with `0` or a negative value.
Positive and omitted model values use the server setting. Use separate
deployments if groups need different worker counts.

Use the mixed-model benchmark in `benchmarking/README.md` to compare worker
counts at the same offered load and resource limits. Measure
per-model throughput and latency, CPU contention, and host and device memory
before increasing the count. Include native runtime threads and idle pools when
estimating the cost of a configuration.
