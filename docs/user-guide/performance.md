# Inference Performance Options

MLServer provides optional paths for reducing request conversion, frontend JSON
processing and inference IPC overhead. Each option can be enabled independently.
Choose settings using your model, request sizes and concurrency; compare
throughput, tail latency, CPU use and memory before adopting a configuration.

## Server Settings

These settings apply to the whole server and belong in `settings.json` at the
root of the model repository. They can also be set with environment variables.

| Setting | Default | Environment variable |
| --- | --- | --- |
| `grpc_raw_input_buffers` | `false` | `MLSERVER_GRPC_RAW_INPUT_BUFFERS` |
| `rest_worker_json` | `false` | `MLSERVER_REST_WORKER_JSON` |
| `rest_binary_tensor` | `false` | `MLSERVER_REST_BINARY_TENSOR` |
| `rest_worker_binary` | `false` | `MLSERVER_REST_WORKER_BINARY` |
| `rest_json_compact_floats` | `false` | `MLSERVER_REST_JSON_COMPACT_FLOATS` |
| `parallel_inference_transport` | `"queue"` | `MLSERVER_PARALLEL_INFERENCE_TRANSPORT` |

For example, the following sets two inference workers per pool, enables raw FP32
gRPC inputs and REST binary tensors, processes REST JSON in workers, and selects
ZeroMQ for inference transport.

```json
{
  "parallel_workers": 2,
  "grpc_raw_input_buffers": true,
  "rest_worker_json": true,
  "rest_binary_tensor": true,
  "parallel_inference_transport": "zmq"
}
```

PyZMQ ships as a direct dependency of MLServer, so selecting that transport
needs no extra installation step. Start the repository normally:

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
with batching settings recover list-based inputs before frontend batching.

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
Extension on unary REST inference routes. Requests send a JSON inference
header followed by raw tensor bytes, and responses follow the client's
per-output binary/JSON negotiation, avoiding the construction of large
Python float lists in the frontend in both directions.

A binary request carries the length of its JSON header in the
`Inference-Header-Content-Length` header, the `InferenceRequest` object
in the first bytes of the body, and raw tensor data in the remainder.
Numeric tensors arrive as flat NumPy views of the body; BYTES tensors use
the KServe length-prefixed element framing. An output is encoded as raw
bytes when the request-wide `binary_data_output` parameter, or that
output's own `binary_data` parameter, selects binary; the raw data is
appended after a JSON footer carrying a `binary_data_size` parameter per
binary output. Outputs that negotiate JSON keep inline data, so a request
can mix both. Malformed binary frames return `400` responses.

An output whose values cannot be represented under its declared
datatype returns a structured `500` instead of silently packing
corrupted bytes: integers outside the declared range, integers not
exactly representable under a float declaration, finite float
values beyond a narrower float declaration's range (an `FP64`
`1e300` under `FP32` would overflow to an infinity the model never
produced), and BOOL values other than 0/1 — but only from
sources WIDER than BOOL's one-byte storage (an `int8` array
containing `2` packs byte `2`, matching the converting cast of
previous releases). Float sources under integer declarations follow
the `astype` contract of previous releases (an FP64 `1.5` under
INT32 packs as `1`). Previous releases silently truncated,
wrapped or coerced the refused classes. An output that negotiates inline JSON
is unaffected — it receives the lossless values, exactly as before.
Note the transport difference: the gRPC raw path canonicalises
non-zero BOOL bytes to 1, where the binary REST path refuses them.

The exactness check is scoped to ndarray outputs whose source dtype
is wider than the declared datatype. Three cases keep the previous
releases' converting cast and pack silently: same-width cross-kind
conversions (a `float32` value under an `INT32` declaration packs as
its truncated integer), list-backed (non-ndarray) roots, and the
rounding of an in-range float under a narrower float declaration
(an `FP64` value under `FP32` packs as its `FP32` rounding — the
declared datatype's representation is the contract).

Masked-array entries follow their own rule: a masked entry never
packs a byte that misrepresents it as valid data. Floating
destinations pack NaN (the same missing-signal a JSON `null` input
and the gRPC raw path produce). Integer and BOOL destinations have
no faithful byte — the output falls back to inline JSON, where the
masked entry renders as `null` (exactly what the plain-JSON response
serves). Previous releases wrote the array's internal fill value on
the wire (`1e20` for floats and `999999` for integers —
plausible-looking valid data — and a non-0/1 byte for BOOL).

Enable this only when the input codecs of models receiving binary requests
accept NumPy-backed tensor data, such as the ONNX runtime's default NumPy
codec — the same compatibility consideration as raw FP32 gRPC inputs.
Because the setting is server-wide, check compatibility across all models
served by the instance. Requests without
`Inference-Header-Content-Length` keep the standard JSON path.

Unlike worker JSON processing, binary requests remain compatible with
models that use adaptive batching: array-backed inputs are restored to
the public list representation before frontend batching, and mixed BYTES
batches are normalized to per-contract elements before merging. When
`rest_worker_json` is also enabled, JSON bodies keep the worker JSON path
unless the request may negotiate binary outputs; binary frames always
take the binary endpoint. The server advertises `binary_tensor_data` in
the `extensions` list of `GET /v2` while this setting is enabled.

### REST Binary Tensor Data in Workers

`rest_worker_binary=true` (requires `rest_binary_tensor=true`) forwards
binary tensor frames to the selected model's worker as raw bytes. The
worker parses the JSON header, runs inference and encodes the negotiated
response, distributing that CPU work across worker processes — the
binary counterpart of worker JSON processing. Both inference IPC
crossings carry raw bytes instead of Python float lists.

This applies to unary `/infer` routes for models using parallel
inference with `max_batch_size` and `max_batch_time` both `0`. Batched
models, models without parallel workers and JSON requests keep frontend
preparation; JSON bodies follow `rest_worker_json` regardless of this
setting. Inference accounting stays owned by the frontend, including the
worker's conversion durations, and a malformed frame returns `400` even
when model lookup fails — matching the JSON path's error priority.

### ZeroMQ Inference Transport

`parallel_inference_transport="zmq"` uses local ZeroMQ IPC sockets for inference
requests and replies when parallel inference is enabled. PyZMQ ships as a direct
dependency of MLServer. Model load/unload messages continue
to use multiprocessing queues. Pickle serialization and round-robin worker
selection remain in use; this transport does not provide shared-memory or
zero-copy dispatch.

The JSON and gRPC conversion options work with either transport. Compare
`"queue"` and `"zmq"` at representative loads, including low concurrency. To
return to the default transport, set `parallel_inference_transport` to
`"queue"` and restart.

### Compact FP32 JSON Responses

`rest_json_compact_floats=true` renders FP32 tensor data on REST JSON
responses with the shortest float32 round-trip text instead of the
default widened float64 form — roughly 45–50% smaller response text on
representative FP32 tensors, and slightly faster to serialize.

This is a **wire-visible change**: the JSON text differs from the default
rendering, while the parsed float32 values are identical. Enable it only
when consumers convert parsed values to float32 before comparison (or
accept the precision difference): ordinary float64 parses of the two
forms differ — `0.1` and `0.10000000149011612` are unequal as float64
even though both round to the same float32. The compact form applies to
NumPy-backed FP32 tensor data — the form codec-encoded outputs carry;
FP32 data supplied as plain Python lists keeps the widened text. A
masked FP32 array serializes to a list (masked entries render as
`null` on the wire), so it falls under the list-backed scope: it keeps
the widened text. The
setting applies to both the endpoint and the worker serializer paths;
JSON-mode parameter dumps (datetimes, decimals, durations) are unaffected.

When adaptive batching is enabled, mixed compact/non-compact requests in
the same batch each receive their expected rendering — the coordinator
preserves the FP32 buffer when any co-batched request needs it.

## ONNX CUDA Settings

The ONNX runtime also provides `cuda_graph` and `cuda_blocking_sync`, both
defaulting to `false`, under each model's `parameters.extra`. These settings
apply regardless of whether requests arrive over REST or gRPC.

See the [ONNX CUDA tuning guide](../runtimes/onnx.md#cuda-graph-replay-and-blocking-waits)
for a complete model configuration, environment variables, fixed-shape FP32
requirements and the scope of CUDA blocking waits within a process. CUDA Graphs
retain additional device buffers for each model session, so account for every
worker's GPU memory when choosing a worker count.
