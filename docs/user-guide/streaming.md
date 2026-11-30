# Streaming

Out of the box, MLServer includes support for streaming data to your models. Streaming support is available for both the REST and gRPC servers.


## REST Server

Streaming support for the REST server is limited only to server streaming. This means that the client sends a single request to the server, and the server responds with a stream of data.

The streaming endpoints are available for both the `infer` and `generate` methods through the following endpoints:

- `/v2/models/{model_name}/versions/{model_version}/infer_stream`
- `/v2/models/{model_name}/infer_stream`
- `/v2/models/{model_name}/versions/{model_version}/generate_stream`
- `/v2/models/{model_name}/generate_stream`

Note that for REST, the `generate` and `generate_stream` endpoints are aliases for the `infer` and `infer_stream` endpoints, respectively. Those names are used to better reflect the nature of the operation for Large Language Models (LLMs).


## gRPC Server

Streaming support for the gRPC server is available for both client and server streaming. This means that the client sends a stream of data to the server, and the server responds with a stream of data. 

The two streams operate independently, so the client and the server can read and write data however they want (e.g., the server could either wait to receive all the client messages before sending a response or it can send a response after each message). Note that bi-directional streaming covers all the possible combinations of client and server streaming: unary-stream, stream-unary, and stream-stream. The unary-unary case can be covered as well by the bi-directional streaming, but `mlserver` already has the `predict` method dedicated to this use case. The logic for how the requests are received, and processed, and the responses are sent back should be built into the runtime logic.

The stub method for streaming to be used by the client is `ModelStreamInfer`.


## Limitation

Current limitations of the streaming support in MLServer:

- for REST, the `gzip_enabled` setting should be set to `false` to disable GZIP compression, as streaming is not compatible with GZIP compression (see issue [here]( https://github.com/encode/starlette/issues/20#issuecomment-704106436))

## Streaming and the parallel inference pool

How streaming behaves with `parallel_workers >= 1` depends on how the model
implements it:

- **Single-shot streams** (a model whose `predict_stream` is the base-class
  fallback, producing exactly one response per request) work through the pool
  at any worker or frontend count. The server treats them as a plain
  inference — they never wait in an adaptive-batching window, and errors
  surface as clean HTTP errors before any streaming headers are sent.
- **Multi-shot streams** (a runtime that overrides `predict_stream` to yield
  multiple responses, e.g. token-by-token generation) run fully in-process.
  Through the pool they fall back to single-shot: a model implementing
  *only* `predict_stream` is rejected up front with an actionable `400`
  (the pool's request/response dispatch cannot carry a response stream back
  from a worker), while a model that also implements `predict` serves one
  response per stream through the pool. Serve such models in-process
  (model-level `parallel_workers = 0` on the direct server) or in a separate
  instance for full multi-shot behaviour.

Mid-stream errors are never silently truncated: an error after the first
event propagates to the client as an abnormal response end, and an error
before the first event surfaces as a clean HTTP error.
