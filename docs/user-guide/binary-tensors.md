# REST Binary Tensor Data

MLServer supports the KServe v2 **Binary Tensor Data** extension for REST
inference: numeric tensor payloads travel as raw bytes instead of JSON
element lists, framed together with a compact JSON header in a single
request or response body. For large numeric tensors this removes the JSON
parse/serialize cost and the textual size overhead on both directions.

The extension is opt-in via the `rest_binary_tensor` setting (default
`false`). When enabled, the server advertises `binary_tensor_data` in the
`GET /v2` extensions list.

## Wire format

A binary request is a single HTTP body made of two concatenated parts:

```
+-------------------------------+-------------------------------+
|  JSON InferenceRequest header |  raw tensor bytes (payload)   |
+-------------------------------+-------------------------------+
|<--- Inference-Header-Content-Length header value --->|
```

- The HTTP headers must carry `Content-Type: application/octet-stream` and
  `Inference-Header-Content-Length: <n>`, where `<n>` is the byte length
  of the JSON header.
- An input whose `parameters.binary_data` is `true` carries **no `data`
  field** in the JSON header; instead its raw bytes (little-endian, row
  major, `shape` × `datatype` sized) are appended to the body in the order
  the inputs appear. The header entry carries
  `parameters.binary_data_size` instead, so the server can slice the
  payload.
- Inputs with `binary_data` absent or `false` keep their normal JSON
  `data` — binary and JSON inputs can be mixed in one request.

### Example

```bash
# 1. Build the JSON header + payload (FP32, shape [1,2])
python3 - <<'EOF'
import json, struct
header = {
  "inputs": [{
    "name": "input-0",
    "datatype": "FP32",
    "shape": [1, 2],
    "parameters": {"binary_data_size": 8},
  }],
  "outputs": [{"name": "output-0", "parameters": {"binary_data": True}}],
}
header_bytes = json.dumps(header).encode()
payload = struct.pack("<2f", 1.0, 2.0)
open("request.bin", "wb").write(header_bytes + payload)
print(len(header_bytes))  # use this as Inference-Header-Content-Length
EOF

# 2. Send it
curl http://localhost:8080/v2/models/my-model/infer \
  -H "Content-Type: application/octet-stream" \
  -H "Inference-Header-Content-Length: <header length from step 1>" \
  --data-binary @request.bin
```

## Response negotiation

The response format is negotiated per output, following the KServe
semantics:

- The request-wide default is `parameters.binary_data_output: true` on
  the top-level request object.
- Each entry in the request's `outputs` list can override its own format
  with `parameters.binary_data: true|false`.

A binary response uses the same framing as the request: JSON
`InferenceResponse` header, raw output bytes appended in the requested
outputs' order, `Content-Type: application/octet-stream`, and the
`Inference-Header-Content-Length` response header carrying the header
length. Outputs negotiated as JSON (or an all-JSON request) receive a
plain JSON response.

Only numeric datatypes (BOOL through FP64) participate in the binary
buffer; BYTES data stays in the JSON header.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `rest_binary_tensor` | `false` | Enables the extension (advertised as `binary_tensor_data`). Composes with adaptive batching. |
| `rest_worker_binary` | `false` | Forwards the raw binary frame to the model's worker unparsed and encodes the negotiated response there (requires `rest_binary_tensor`). Non-batched models only — batch formation needs the parsed request where the batcher runs. |

With `rest_worker_binary=true` the frontend neither parses the request
frame nor serializes the response: the JSON header is validated (metadata,
shapes, framing) but tensor conversion and response encoding happen next
to the model. Standard JSON requests on the same server follow
`rest_worker_json` as usual.

## Error handling

A malformed frame (header length beyond the body, payload shorter than the
declared `binary_data_size` values, trailing garbage) is rejected with
`400` and a structured error body — the server never partially consumes a
bad frame. Model-level errors use the standard error responses whether the
request was binary or JSON.
