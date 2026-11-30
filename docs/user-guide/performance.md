# Inference Performance Options

MLServer provides optional paths for reducing request conversion, frontend JSON
processing and inference IPC overhead. Each option can be enabled independently.
Choose settings using your model, request sizes and concurrency; compare
throughput, tail latency, CPU use and memory before adopting a configuration.

## Startup Heap Freeze

At startup — after settings load and before any model is created — MLServer
calls `gc.freeze()`, moving the interpreter's import heap into the garbage
collector's permanent generation. Request-driven collections then skip
rescanning those objects, reducing GC pauses under load (the same pattern
documented by Instagram's `gc.freeze` deployment and subsequent
tail-latency write-ups). The freeze deliberately runs *before* model creation:
frozen objects are excluded from cyclic collection, so a model frozen at
startup could never be reclaimed after unload. The regression test
`tests/test_model_reclamation.py` pins both the freeze and that boundary.

## Server Settings

These settings apply to the whole server and belong in `settings.json` at the
root of the model repository. They can also be set with environment variables.

| Setting | Default | Environment variable |
| --- | --- | --- |
| `grpc_raw_input_buffers` | `false` | `MLSERVER_GRPC_RAW_INPUT_BUFFERS` |
| `rest_worker_json` | `false` | `MLSERVER_REST_WORKER_JSON` |
| `rest_json_compact_floats` | `false` | `MLSERVER_REST_JSON_COMPACT_FLOATS` |
| `rest_binary_tensor` | `false` | `MLSERVER_REST_BINARY_TENSOR` |
| `rest_worker_binary` | `false` | `MLSERVER_REST_WORKER_BINARY` |
| `parallel_inference_transport` | `"queue"` | `MLSERVER_PARALLEL_INFERENCE_TRANSPORT` |
| `frontend_workers` | `0` | `MLSERVER_FRONTEND_WORKERS` |
| `frontend_max_restarts` | `5` | `MLSERVER_FRONTEND_MAX_RESTARTS` |
| `inference_timeout` | `null` (unbounded) | `MLSERVER_INFERENCE_TIMEOUT` |

For example, the following enables all four options with two worker processes:

```json
{
  "parallel_workers": 2,
  "grpc_raw_input_buffers": true,
  "rest_worker_json": true,
  "rest_binary_tensor": true,
  "parallel_inference_transport": "zmq"
}
```

The ZeroMQ transport ships with MLServer (`pyzmq` is a direct dependency), so
no extra install step is needed. Start the server normally:

```bash
poetry run mlserver start .
```

Restart MLServer after changing server settings. Choose the worker count for
your CPU and model-memory budget; see [Parallel Inference](./parallel-inference.md).

### Raw FP32 gRPC Inputs

`grpc_raw_input_buffers=true` preserves unary gRPC input from
`raw_input_contents` as NumPy buffers through dispatch. It avoids constructing a
large list of Python floats in the frontend. The worker's codec still prepares
the final model input, and IPC still serializes and copies data.

Enable this only when the input codecs of models receiving raw FP32 requests
accept NumPy-backed tensor data, such as the ONNX runtime's default NumPy codec.
Custom runtimes that require lists should leave it disabled. Because the flag
is server-wide, check compatibility across all models served by the instance.

All inputs must have complete, correctly sized raw FP32 contents to use this
path. Other representations and streaming use standard conversion. Models
with batching settings recover list-based inputs before the batcher merges
them (in the frontend process, where the batcher runs).

### REST JSON in Workers

`rest_worker_json=true` forwards the original JSON body to the selected model's
worker. Parsing, validation and response JSON encoding run there, distributing
that CPU work across worker processes.

This applies to unary `/infer` routes, including versioned routes, for models
using parallel inference. Both `max_batch_size` and `max_batch_time` must be `0`
in the model settings for worker JSON processing. Batched models, models without
parallel workers and other media types retain frontend preparation. Generate
and streaming routes retain their existing behavior.

Built-in inference success/failure counters and duration summaries remain owned
by the frontend, so worker replacement does not discard completed requests.
Labels use the model name and version supplied in the request URL; an
unversioned request retains `version="None"`. Valid requests rejected during
model lookup or readiness checking count as inference failures. Body/schema
validation errors do not enter inference accounting.

Duration includes model lookup, worker dispatch/wait and inference. As on the
standard path, it excludes JSON parsing/validation and response JSON encoding.
Workers report those conversion durations on success and error replies, and
the frontend excludes them from its elapsed-time observation. HTTP body receipt
and decompression also remain outside this metric.

Success means inference completed, rather than HTTP response delivery succeeded.
An error formatting that completed prediction retains the inference success,
as on the standard path.

### REST Binary Tensor Data

`rest_binary_tensor=true` enables the KServe v2 Binary Tensor Data
extension for REST inference: numeric tensors travel as raw bytes framed
with a compact JSON header instead of JSON element lists, in both request
and response directions. See the
[Binary Tensor Data](./binary-tensors.md) page for the wire format,
response negotiation, and examples.

`rest_worker_binary=true` (requires `rest_binary_tensor`) additionally
forwards the raw binary frame to the model's worker unparsed and encodes
the negotiated response there — the frontend neither parses the request
frame nor serializes the response. As with worker JSON processing, this
applies to unary `/infer` routes on non-batched models using parallel
inference; batch formation needs the parsed request where the batcher
runs (in the frontend process).

### Compact FP32 JSON Responses

`rest_json_compact_floats=true` renders FP32 tensor data on REST JSON
responses with the shortest float32 round-trip text instead of the
default widened float64 form — roughly 40–45% smaller response text on
representative FP32 tensors, and slightly faster to serialize.

This is a **wire-visible change**: the JSON text differs from the default
rendering, while the parsed float32 values are identical. Enable it only
when consumers compare parsed values rather than raw response text. The
setting applies to both the frontend and the worker serializer paths;
JSON-mode parameter dumps (datetimes, decimals, durations) are unaffected.


## ONNX CUDA Settings

The ONNX runtime also provides `cuda_graph` and `cuda_blocking_sync`, both
defaulting to `false`, under each model's `parameters.extra`. These settings
apply regardless of whether requests arrive over REST or gRPC.

See the [ONNX CUDA tuning guide](../runtimes/onnx.md#cuda-graph-replay-and-blocking-waits)
for a complete model configuration, environment variables, fixed-shape FP32
requirements and the scope of CUDA blocking waits within a process. CUDA Graphs
retain additional device buffers for each model session, so account for every
worker's GPU memory when choosing a worker count.
