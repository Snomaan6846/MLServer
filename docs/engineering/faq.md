# Frequently Asked Questions

Common questions about MLServer development, configuration, and troubleshooting.

---

## General

### What inference protocol does MLServer implement?

MLServer implements the [V2 Inference Protocol](https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol) (also known as the Open Inference Protocol), originally developed by NVIDIA and KServe.
It is exposed over both REST (HTTP/1.1 + JSON) and gRPC (HTTP/2 + Protobuf) transports.

### What is the relationship between MLServer and KServe?

MLServer is a **serving runtime** that can run standalone or as a KServe `ServingRuntime`.
KServe provides the Kubernetes orchestration layer (autoscaling, canary rollouts, InferenceService CRD), while MLServer handles the actual model loading and inference execution.

### Which ML frameworks are supported?

MLServer has runtime plugins for several ML frameworks. Four runtimes are
**shipped in the ODH midstream production images**:

| Runtime | Framework | Import Path |
|---------|-----------|-------------|
| sklearn | scikit-learn | `mlserver_sklearn.SKLearnModel` |
| xgboost | XGBoost | `mlserver_xgboost.XGBoostModel` |
| lightgbm | LightGBM | `mlserver_lightgbm.LightGBMModel` |
| onnx | ONNX Runtime | `mlserver_onnx.OnnxModel` |

You can also write custom runtimes by subclassing `mlserver.MLModel`.

---

## Configuration

### How do I configure MLServer?

MLServer reads configuration from three sources (in priority order):

1. **Environment variables** — `MLSERVER_` prefix for server settings, `MLSERVER_MODEL_` for model settings
2. **`settings.json`** — Server-wide configuration file in the model repository root
3. **`model-settings.json`** — Per-model configuration file in each model directory

### How do I serve multiple models?

Place each model in its own subdirectory under the model repository root, each with a `model-settings.json`:

```
models/
├── iris-sklearn/
│   ├── model-settings.json
│   └── model.joblib
├── mushroom-xgboost/
│   ├── model-settings.json
│   └── model.bst
```

MLServer discovers and loads all models at startup when `load_models_at_startup: true` (default).

Models loaded at startup need no extra readiness configuration: the server is ready once they have all loaded. By default the server is not ready while a new model or model version is loading, including models loaded later through the model repository API. If you load models dynamically, consider setting `strict_readiness: false` (`MLSERVER_STRICT_READINESS=false`) and checking models individually via `/v2/models/{name}/ready`. See [Readiness Behavior](deployment.md#readiness-behavior).

### How do I serve multiple versions of the same model?

Set the `parameters.version` field in each model's `model-settings.json`.
When a version is not specified in inference requests, MLServer routes to the default (latest) version (determined by lexicographic or numeric comparison). This includes a new default version that is still loading, so requests without a version fail with `ModelNotReady` until it is ready. To keep using an older version in the meantime, request it explicitly.

### Can I load and unload models at runtime?

Yes. Use the Model Repository API:

```bash
# Load a model
curl -X POST http://localhost:8080/v2/repository/models/my-model/load

# Unload a model
curl -X POST http://localhost:8080/v2/repository/models/my-model/unload
```

Reloading an already-loaded version closes new inference admissions for that
instance and drains accepted requests before preparing its replacement. The
current instance remains selected until publication. A drain timeout or failed
preparation leaves it in place, and serving resumes where its state is confirmed
safe. A worker-backed replacement accepts new inference after its pool confirms
the switch on the workers. If every worker in its pool loses serving eligibility
during recovery, the model can temporarily report unavailable even though its
lifecycle flag still says loaded. See the
[inference draining policy](api.md#draining-inference-during-model-changes-and-shutdown).

---

## Performance

### How does parallel inference work?

A positive server-level `parallel_workers` value sets the number of worker
processes per pool. Each worker loads a copy of every model assigned to its
pool. The main process dispatches requests to those workers. Set the server
value to `0` to run inference in the main process.

### What is adaptive batching?

Adaptive batching groups multiple incoming requests into a single batch for more efficient inference.
It is controlled by two settings in `model-settings.json`:

- **`max_batch_size`** — Maximum requests per batch
- **`max_batch_time`** — Maximum seconds to wait for a full batch

A batch is dispatched when either threshold is reached (whichever comes first).

---

## Troubleshooting

### The server reports "not ready" — what's happening?

Check these in order:

1. **Startup not complete** — During initial model loading, the server always reports not ready. Wait for all models to finish loading.
2. **Model load failure** — For an explicit load, check its API response and the server logs. If the server stays running and the failed version remains in the repository, its index row gives a bounded failure reason. A failed initial load has no published serving instance; a failed replacement preparation leaves the previous instance selected.
3. **A model is loading** — With `strict_readiness: true` (default), the server reports not ready while a new model or model version is loading, including models loaded through the model repository API. With `strict_readiness: false`, loading does not affect readiness; check models individually via `/v2/models/{name}/ready`.
4. **`empty_registry_readiness: false`** — If no models are loaded and this setting is false, the server reports not ready, in both strict and lenient mode.

### I get "Model not found" errors

- Verify the model name matches exactly (case-sensitive) what's in `model-settings.json`
- Check that the model directory is under `model_repository_root`
- If using versioned endpoints, verify the version string matches `parameters.version`
- Check logs for model load failures during startup

### gRPC requests fail with RESOURCE_EXHAUSTED

Check the error details to identify which limit the request hit:

- `Inference work capacity exhausted` means the model's pool has reached its
  outstanding request limit.
- `Inference input capacity exhausted` means the server has no room for
  another input reservation.
- `Inference input exceeds … bytes` means the call exceeded the configured
  inference input limit. For a stream, MLServer counts the serialized bytes
  across all messages it consumes.

See the [inference admission settings](../reference/settings.md#inference-admission-limits)
for these limits. If the details identify a gRPC transport message-size limit,
configure `grpc_max_message_length` in `settings.json`:

```json
{
  "grpc_max_message_length": 104857600
}
```

This sets the transport limit to 100 MiB per message.

### How do I debug inference errors?

1. Enable debug mode: `MLSERVER_DEBUG=true`
2. Check the inference error response body — it contains the exception message
3. Review logs for the full stack trace
4. Use the model-scoped Swagger UI at `/v2/models/{model_name}/docs` to test requests interactively

### Models load slowly in parallel mode

MLServer dispatches model loads concurrently to the workers in the model's
pool. Each worker loads its own copy. Load time depends on the model and on
competition for CPU, storage bandwidth, and device resources.
For large models, consider:

- Reducing `parallel_workers` and using adaptive batching instead
- Using memory-mapped model formats (e.g. ONNX, mmap'd pickle)
- Pre-warming the model cache before routing traffic

### How do I handle custom data types?

Implement a custom codec by subclassing `InputCodec` or `RequestCodec`:

```python
from mlserver.codecs import InputCodec, register_input_codec

@register_input_codec
class MyCodec(InputCodec):
    ContentType = "my-type"
    
    @classmethod
    def can_encode(cls, payload) -> bool:
        return isinstance(payload, MyType)
    
    @classmethod
    def encode_output(cls, name, payload, **kwargs):
        # Convert MyType → ResponseOutput
        ...
    
    @classmethod
    def decode_input(cls, request_input, **kwargs):
        # Convert RequestInput → MyType
        ...
```

Then set `content_type: "my-type"` in your request parameters.

---

## Development

### How do I add a new runtime plugin?

See [CONTRIBUTING.md](../../CONTRIBUTING.md#adding-a-new-runtime) for the full guide.
In summary:

1. Create `runtimes/<name>/mlserver_<name>/` with a `runtime.py` subclassing `MLModel`
2. Implement `load()` and `predict()` at minimum
3. Add `pyproject.toml` with the `mlserver` dependency
4. Add an `__init__.py` that exports your runtime class
5. Register the import path in `mlserver/settings.py`

### How do I run tests?

```bash
# Core unit tests
poetry run pytest mlserver/tests/

# Runtime-specific tests
poetry run pytest runtimes/sklearn/tests/

# All tests with coverage
poetry run pytest --cov=mlserver
```

### How do I regenerate the gRPC stubs?

The protobuf stubs are generated from `proto/dataplane.proto`:

```bash
python -m grpc_tools.protoc \
  -I proto \
  --python_out=mlserver/grpc \
  --grpc_python_out=mlserver/grpc \
  proto/dataplane.proto
```

Do not manually edit `dataplane_pb2.py` or `dataplane_pb2_grpc.py` — they are auto-generated.
