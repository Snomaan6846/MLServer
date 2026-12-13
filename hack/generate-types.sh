#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_FOLDER="$(dirname "${0}")/.."

TARGET="$1"

_generatePB() {
  local apiName=$1

  python -m grpc_tools.protoc \
    -I"${ROOT_FOLDER}/proto" \
    --python_out="${ROOT_FOLDER}/mlserver/grpc" \
    --grpc_python_out="${ROOT_FOLDER}/mlserver/grpc" \
    --mypy_out="${ROOT_FOLDER}/mlserver/grpc" \
    "${ROOT_FOLDER}/proto/$apiName.proto"

  # Change to relative import
  # https://github.com/protocolbuffers/protobuf/issues/1491
  sed -i "s/import $apiName/from . import $apiName/" \
    "${ROOT_FOLDER}/mlserver/grpc/${apiName}_pb2_grpc.py"
}

_generatePydantic() {
  local apiName=$1
  local extraImports=""

  # Only the dataplane target has the TensorData RootModel (type hint
  # contains "Any") that uses field_validator and model_serializer.
  # The model_repository target doesn't need them — adding them would
  # produce unused imports there and leave a lint-generate diff.
  if [[ "$apiName" == "dataplane" ]]; then
    extraImports="--additional-imports pydantic.field_validator,pydantic.model_serializer"
  fi

  datamodel-codegen \
    --input "${ROOT_FOLDER}/openapi/$apiName.yaml" \
    --input-file-type openapi \
    --output "${ROOT_FOLDER}/mlserver/types/$apiName.py" \
    --output-model-type pydantic_v2.BaseModel \
    --custom-template-dir "${ROOT_FOLDER}/hack/templates" \
    --base-class ".base.BaseModel" \
    --disable-timestamp \
    --target-python-version 3.11 \
    --use-standard-collections \
    --use-union-operator \
    --disable-future-imports \
    $extraImports
}

# The repository RPCs are defined in dataplane.proto. The model_repository
# target generates the REST models only.
if [[ "$TARGET" != "model_repository" ]]; then
  _generatePB "$TARGET"
fi
_generatePydantic "$TARGET"
