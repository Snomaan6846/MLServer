from collections import defaultdict, OrderedDict
from collections.abc import Iterable
from typing import Any

import numpy as np

from ..codecs.lists import is_list_of
from ..codecs.string import decode_str
from ..codecs.numpy import (
    LOGICAL_BYTES_ELEMENTS,
    LOGICAL_BYTES_SENTINEL,
    _has_logical_elements,
    to_dtype,
)
from ..types import (
    InferenceRequest,
    InferenceResponse,
    Parameters,
    RequestInput,
    RequestOutput,
    ResponseOutput,
)
from .shape import Shape

# Adaptive batching merges BYTES inputs from potentially different
# transports.  Entries flagged as logical elements (the binary tensor
# transport) must not be reinterpreted as legacy packed buffers, so
# mixed representations are normalized to logical elements before the
# data merge.
_BYTES_DATATYPE = "BYTES"


def _find_codec(content_type: str):
    """The registered input codec for a content type, if any
    (deferred import: codecs.utils imports this package's types)."""
    from ..codecs.utils import find_input_codec

    return find_input_codec(content_type)


def _bytes_mode(data: Any, request_input: RequestInput) -> str:
    """Classify a BYTES input's data representation."""
    params = request_input.parameters
    content_type = getattr(params, "content_type", None) if params is not None else None
    if content_type == "str":
        # StringCodec contract: an EXPLICIT str selector classifies
        # BEFORE the opaque sentinel mode — a marked entry in a
        # str-selected batch keeps the string contract (the codec
        # decodes sentinel-flagged roots element-wise), not NumPy's.
        return "string-codec"
    if (
        content_type is not None
        and content_type != "np"
        and _find_codec(content_type) is not None
    ):
        # A REGISTERED codec's explicit selector: WHOLE elements,
        # never NumPy's packed-byte interpretation (Base64's
        # [b"YQ=="] is ONE encoded element). A homogeneous codec
        # batch merges raw elements and decodes as standalone.
        return "codec"
    if _has_logical_elements(request_input):
        return "logical"
    if is_list_of(data, str):
        return "string"
    if isinstance(data, bytes) or is_list_of(data, bytes):
        return "legacy"
    return "other"


def _standalone_elements(  # noqa: C901
    data: Any, request_input: RequestInput, mode: str
) -> list | None:
    """The input's elements exactly as its own codec decodes them standalone.

    Mixed BYTES batches merge these per-contract element lists, so every
    entry keeps the values (and types) it would have decoded to on its
    own: logical elements stay exact bytes, StringCodec elements become
    strings, legacy packed buffers split by the codec's itemsize with
    numpy's trailing-NUL stripping.
    """
    if data is None:
        # A null root ("data": null) is ONE null element — the standalone
        # codec path wraps it the same way (StringCodec returns [None]).
        return [None]
    if mode == "codec":
        # A REGISTERED codec's whole-element contract: the codec
        # decodes complete elements (Base64's [b"YQ=="] is ONE
        # element), never NumPy's width-based splits.
        if isinstance(data, (bytes, str)):
            return [data]
        if isinstance(data, (list, tuple)):
            return list(data)
        if isinstance(data, np.ndarray):
            return data.reshape(-1).tolist()
        return [data]
    if mode == "logical":
        return list(data)
    if mode == "string-codec":
        # A SCALAR (a bare str or bytes) is ONE complete element —
        # iterating it would split a string into characters.
        if isinstance(data, (bytes, str)):
            data = [data]
        return [decode_str(elem) for elem in data]
    if mode == "string":
        return list(data)
    if mode == "legacy":
        if isinstance(data, bytes):
            data = [data]
        buffer = b"".join(data)
        itemsize = (
            request_input.shape[-1]
            if request_input.shape and request_input.shape[-1] > 0
            else 1
        )
        if len(buffer) % itemsize != 0:
            # Cannot split coherently — keep as-is and let the codec
            # surface the inconsistency
            return list(data)
        # numpy's fixed-width 'S' decode IS the semantics we want
        # (trailing-NUL stripping + itemsize slicing) — call it directly
        # instead of reimplementing (5.6x faster on large buffers)
        return np.frombuffer(buffer, dtype=f"S{itemsize}").tolist()
    if mode == "other" and isinstance(data, str):
        # A bare string decodes standalone through the declared
        # shape's fixed-width 'S' dtype (to_dtype sizes it: "hello"
        # under [1, 1] is b"h"): the merged batch must deliver the
        # same element. The ASCII cast raises exactly as standalone.
        return [np.asarray(data, dtype=to_dtype(request_input)).item()]
    if mode == "other" and isinstance(data, np.ndarray):
        # An ndarray in "other" mode decodes standalone through
        # to_dtype's fixed-width 'S' conversion (U1 -> S1: "a" becomes
        # b"a"): deliver those elements, not the ndarray's own
        # tolist() (which yields str for Unicode arrays).
        return np.asarray(data, dtype=to_dtype(request_input)).reshape(-1).tolist()
    return None


def _entry_element_count(request_input: RequestInput) -> int:
    """The element count the entry's declared shape promises."""
    count = 1
    for dim in request_input.shape:
        count *= dim
    return count


def _validate_entry_count(elements: list, request_input: RequestInput) -> None:
    """A normalized entry must deliver EXACTLY the element count its
    declared shape promises: an entry whose per-contract
    normalization produces a different count ([b"hi"] under a [1, 1]
    shape splits to two width-1 elements) would merge into a batch
    whose declared shape no longer matches its data — the failure
    then lands at PREDICTION time and fails EVERY request in the
    batch, past the singleton-recovery point. Refuse the merge at
    construction: the adaptive batcher retries each request
    individually, and only the malformed request fails."""
    expected = _entry_element_count(request_input)
    if len(elements) != expected:
        raise ValueError(
            f"Cannot batch input '{request_input.name}': its data "
            f"normalizes to {len(elements)} elements but its declared "
            f"shape {request_input.shape} promises {expected}"
        )


def _validate_entry_count_for_mode(
    elements: list, request_input: RequestInput, mode: str
) -> None:
    """The count validation applies to NUMPY-contract modes only: the
    legacy/other representations decode through the shape-derived
    fixed-width 'S' dtype at prediction time, so a shape/data count
    mismatch fails EVERY request in the batch past the
    singleton-recovery point. WHOLE-ELEMENT codec contracts
    (string-codec, registered codecs) define their own element
    boundaries — the codec decodes complete elements and never reads
    the declared shape — so the NumPy shape-product count cannot
    describe their data: imposing it would refuse inputs the codec
    itself accepts (a str-selected scalar "abc" under shape [1, 3]
    is ONE element to StringCodec, exactly as it decodes
    standalone)."""
    if mode in ("string-codec", "codec"):
        return
    _validate_entry_count(elements, request_input)


def _normalize_bytes_entries(
    entries: list[tuple[Any, RequestInput]],
    metadata_content_type: str | None = None,
) -> tuple[list[Any], bool, bool]:
    """Normalize mixed BYTES representations to per-contract elements.

    Returns the (possibly unchanged) data list, whether normalization
    to logical elements occurred, and whether the entries share the
    string codec's selector (a homogeneous StringCodec batch keeps it,
    so the model decodes the merged batch through the same codec an
    unbatched request uses). Each entry contributes the elements its
    own codec contract decodes standalone, so merged values (and their
    types) match the unbatched behaviour exactly.

    ``metadata_content_type`` is the MODEL's input metadata selector
    for this input (the same selector ``decode_request_input`` honors
    at decode time): a metadata ``"str"`` selector makes StringCodec
    the effective codec for EVERY entry of the input, so entries are
    classified by the string codec's whole-element boundaries — the
    shape-derived itemsize splits are the NUMPy codec's contract and
    would corrupt the string codec's elements (``b"hi"`` under a
    ``[1, 1]`` shape splitting to ``h`` and ``i`` — three elements
    delivered for two requests, with the merge SUCCEEDING so no
    singleton retry runs).
    """
    # The MODEL's input metadata selects the codec for entries WITHOUT
    # their own explicit selector — the same precedence
    # decode_request_input applies. FAST PATH — plain list entries
    # with no selection state (no selector, no sentinel, no metadata):
    # the merge is the pre-change list concatenation, one invocation.
    # The classification below exists for mixed REPRESENTATIONS and
    # codec selection — none applies to plain lists: the O(N) element
    # scans and the refusal paths would only slow the common batch.
    explicit_selectors = set()
    for _, request_input in entries:
        explicit_ct = (
            request_input.parameters.content_type
            if request_input.parameters and request_input.parameters.content_type
            else None
        )
        if explicit_ct is not None:
            explicit_selectors.add(explicit_ct)

    # Two-tier fast join (master's raw-join semantics, no
    # normalization marker — the model-facing decode type is
    # preserved at every batch size):
    # Tier 1 — NO sentinel anywhere, all plain lists: the pre-change
    # sum-concatenation, no element scans.
    # Tier 2 — already-logical entries (the parser's sentinel) mixed
    # with plain STRING lists: the pre-change batcher raw-joined
    # exactly this (a binary + a JSON request, ONE invocation). BYTES
    # lists (width semantics) and ndarrays (representation semantics)
    # take the classification below. Non-batch dims must MATCH.
    if metadata_content_type is None and not explicit_selectors:
        if not any(_has_logical_elements(ri) for _, ri in entries) and all(
            isinstance(data, list) for data, _ in entries
        ):
            return [data for data, _ in entries], False, False

        def _fast_joinable(data, ri):
            if _has_logical_elements(ri):
                return isinstance(data, list) or (
                    isinstance(data, np.ndarray) and data.dtype == object
                )
            # A non-sentinel entry is joinable only as a STRING list:
            # string elements are unaffected by the sentinel parameter
            # the joined parameters carry. A BYTES list's standalone
            # decode uses the 'S' width interpretation (NULs stripped)
            # while the merged sentinel switches to logical-element
            # semantics (NULs preserved) — those mixes refuse below.
            return isinstance(data, list) and is_list_of(data, str)

        if (
            all(_fast_joinable(data, ri) for data, ri in entries)
            and len({tuple(ri.shape[1:]) for _, ri in entries}) == 1
        ):
            return (
                [
                    data if isinstance(data, list) else data.tolist()
                    for data, _ in entries
                ],
                False,
                False,
            )

    modes = []
    for data, request_input in entries:
        explicit_ct = (
            request_input.parameters.content_type
            if request_input.parameters and request_input.parameters.content_type
            else None
        )
        if explicit_ct is None and metadata_content_type == "str":
            modes.append("string-codec")
        elif (
            explicit_ct is None
            and metadata_content_type is not None
            and metadata_content_type != "np"
            and _find_codec(metadata_content_type) is not None
        ):
            # The metadata selects a REGISTERED codec: its
            # whole-element contract applies to UNTAGGED entries — a
            # bytes list must never take NumPy's packed-byte
            # interpretation (a width-1 unpack strips NULs and hands
            # the codec a DIFFERENT element than standalone). "np"
            # and unregistered selectors keep the classification.
            modes.append("codec")
        else:
            modes.append(_bytes_mode(data, request_input))

    # A batch can decode through only ONE codec: each entry's
    # EFFECTIVE codec is its explicit selector when set, else the
    # metadata selector. A batch mixing effective codecs would decode
    # through one and mis-decode the others (metadata str + explicit
    # np -> a UnicodeDecodeError 500, with the merge SUCCEEDING so no
    # retry runs). Refuse the MIXED batch — the singleton-recovery
    # contract (the adaptive batcher retries each request
    # individually, and each singleton decodes faithfully).
    # CONFLICTING EXPLICIT selectors refuse regardless of metadata:
    # pre-change, np + base64 merged and the NumPy fallback passed
    # the base64 element through undecoded.
    if len(explicit_selectors) > 1:
        raise ValueError(
            f"Cannot batch BYTES inputs with conflicting codec "
            f"selectors: entries explicitly select "
            f"{sorted(explicit_selectors)} — the merged batch would "
            f"decode through one codec and mis-decode the other "
            f"entries' elements"
        )
    if metadata_content_type is not None:
        effective_codecs = {
            (
                request_input.parameters.content_type
                if request_input.parameters and request_input.parameters.content_type
                else metadata_content_type
            )
            for _, request_input in entries
        }
        if len(effective_codecs) > 1:
            raise ValueError(
                f"Cannot batch BYTES inputs with conflicting codec "
                f"selectors: the input's metadata selects "
                f"'{metadata_content_type}' but entries explicitly "
                f"select "
                f"{sorted(c for c in effective_codecs if c != metadata_content_type)} "
                f"— the merged batch would decode through one codec "
                f"and mis-decode the other entries' elements"
            )
    # A HOMOGENEOUS string-codec batch keeps that selector: the model
    # decodes a plain list of strings, exactly what each entry
    # delivers unbatched; the whole-element normalization also
    # protects fixed-width data from 'S' truncation (b"hello" under
    # [1, 1] -> b"h"). Runs BEFORE the sentinel shortcut: a MARKED
    # entry under str selection also lands here, and the shortcut's
    # raw join would cast through the sampled 'S' width.
    if modes and all(mode == "string-codec" for mode in modes):
        normalized = []
        for (data, request_input), mode in zip(entries, modes):
            elements = _standalone_elements(data, request_input, mode)
            if elements is None:
                elements = list(data) if isinstance(data, list) else [data]
            _validate_entry_count_for_mode(elements, request_input, mode)
            normalized.append(elements)
        return normalized, True, True

    # ALREADY-LOGICAL entries (the parser's sentinel) mixed with
    # non-sentinel BYTES entries have CONFLICTING decode semantics:
    # the raw join leaks the sentinel into the merged parameters
    # (switching the non-sentinel entry's decode), and the
    # normalization's marker changes the model-facing decode type —
    # neither preserves BOTH standalone behaviors. Refuse
    # (singleton-recovery contract).
    has_sentinel_mix = any(_has_logical_elements(ri) for _, ri in entries) and any(
        not _has_logical_elements(ri) for _, ri in entries
    )
    if has_sentinel_mix:
        non_sentinel_bytes = any(
            isinstance(data, list) and not is_list_of(data, str)
            for data, ri in entries
            if not _has_logical_elements(ri)
        )
        if non_sentinel_bytes:
            raise ValueError(
                f"Cannot batch input '{entries[0][1].name}': the "
                "entries mix already-logical elements (exact byte "
                "preservation) with width-interpreted BYTES "
                "elements — no merge preserves both standalone "
                "decode behaviors; retry the requests separately"
            )

    # Mixed BYTES representations MUST share one representation before
    # the data merge — a fixed-width 'S' dtype sampled from one entry
    # truncates longer elements from another (b"hello" -> b"h" under
    # S1) even with no sentinel. The sentinel pre-check is an O(1)
    # shortcut; the representation check catches the mixed case.
    if any(_has_logical_elements(request_input) for _, request_input in entries):
        if len(set(modes)) == 1:
            return [data for data, _ in entries], False, False

        normalized = []
        for (data, request_input), mode in zip(entries, modes):
            elements = _standalone_elements(data, request_input, mode)
            if elements is None:
                elements = list(data) if isinstance(data, list) else data
            _validate_entry_count_for_mode(elements, request_input, mode)
            normalized.append(elements)
        return normalized, True, False

    # No sentinel: still normalize when BYTES entries would truncate —
    # mixed ndarray + non-ndarray (the concatenate path samples a
    # fixed-width dtype), or all-ndarray with DIFFERENT dtypes (the
    # first entry's dtype truncates later entries, order-dependent).
    # Both normalize to standalone logical elements (object dtype).
    all_ndarrays = all(isinstance(data, np.ndarray) for data, _ in entries)
    if all_ndarrays:
        dtypes = {data.dtype for data, _ in entries}
        content_types = {
            (
                ri.parameters.content_type
                if ri.parameters and ri.parameters.content_type
                else None
            )
            for _, ri in entries
        }
        if len(dtypes) > 1 or len(content_types) > 1:
            # Different ndarray dtypes OR conflicting content_type
            # parameters: normalize through each entry's OWN codec
            # mode (the same per-entry resolution as the mixed
            # branch) so the delivery type does not depend on batch
            # composition — an unbatched request and a mixed batch
            # both deliver strings.
            normalized = []
            for (data, request_input), mode in zip(entries, modes):
                elements = _standalone_elements(data, request_input, mode)
                if elements is None:
                    elements = list(data) if isinstance(data, list) else data
                _validate_entry_count_for_mode(elements, request_input, mode)
                normalized.append(elements)
            return normalized, True, False
        return [data for data, _ in entries], False, False

    has_ndarray = any(isinstance(data, np.ndarray) for data, _ in entries)
    has_non_ndarray = any(not isinstance(data, np.ndarray) for data, _ in entries)
    # A bare STR scalar cannot merge raw with lists (the join paths
    # raise or crash); differing codec modes among non-ndarray entries
    # would merge through the SAMPLED dtype, silently changing element
    # types. Same-mode bare BYTES scalars keep the pre-change raw join
    # (decode-equivalent). A LONE str scalar keeps the original string
    # (the pre-change passthrough): the model may select StringCodec
    # through metadata the batcher cannot see, and each codec applies
    # its OWN contract at decode time.
    has_scalar = any(not isinstance(data, (list, np.ndarray)) for data, _ in entries)
    has_list = any(isinstance(data, list) for data, _ in entries)
    has_str_scalar = any(isinstance(data, str) for data, _ in entries)
    distinct_modes = set(modes)
    if (
        (has_ndarray and has_non_ndarray)
        or (has_str_scalar and len(entries) > 1)
        or len(distinct_modes) > 1
        or (has_scalar and has_list)
    ):
        # With NO codec owner established (no sentinel, no explicit
        # or metadata selector), normalizing would split a raw buffer
        # at the shape-derived width BEFORE a request codec
        # (StringRequestCodec, say) runs — delivering split elements
        # the codec never asked for. Refuse (singleton-recovery
        # contract): each singleton keeps its RAW representation, and
        # whatever codec decodes it sees the original data.
        codec_owner = (
            any(_has_logical_elements(ri) for _, ri in entries)
            or explicit_selectors
            or metadata_content_type is not None
        )
        if not codec_owner:
            raise ValueError(
                f"Cannot batch input '{entries[0][1].name}': the "
                "entries mix BYTES representations but no codec "
                "selector, metadata, or logical-elements marker "
                "establishes which codec owns the decode — the merge "
                "would apply the NumPy packed-byte contract that a "
                "request-level codec may not expect; retry the "
                "requests separately"
            )
        # Normalize every entry to its standalone logical elements
        # using its OWN codec mode (a StringCodec entry decodes to
        # strings, a NumPy codec entry to per-element values) —
        # object dtype preserves exact values and lengths.
        normalized = []
        for (data, request_input), mode in zip(entries, modes):
            elements = _standalone_elements(data, request_input, mode)
            if elements is None:
                elements = list(data) if isinstance(data, list) else data
            _validate_entry_count_for_mode(elements, request_input, mode)
            normalized.append(elements)
        return normalized, True, False

    return [data for data, _ in entries], False, False


def _get_data(payload: RequestInput | ResponseOutput):
    return getattr(payload.data, "root", payload.data)


def _get_parameters(payload: ResponseOutput) -> defaultdict[Any, Any]:
    parameters = defaultdict(list)
    if payload.parameters is not None:
        payload_parameters = payload.parameters.model_dump()
    for param_name, param_values in payload_parameters.items():
        if param_name in ["content_type", "headers"]:
            continue
        values = (
            [param_values]
            if isinstance(param_values, (str, bytes))
            or not isinstance(param_values, Iterable)
            else param_values
        )
        for param_value in values:
            parameters[param_name].append(param_value)
    if "content_type" in payload_parameters.keys():
        parameters["content_type"] = payload_parameters["content_type"]
    if "headers" in payload_parameters.keys():
        parameters["headers"] = payload_parameters["headers"]
    return parameters


def _merge_parameters(
    all_params: dict,
    parametrised_obj: (
        InferenceRequest | InferenceResponse | RequestInput | RequestOutput
    ),
) -> dict:
    if not parametrised_obj.parameters:
        return all_params

    obj_params = parametrised_obj.parameters.model_dump()
    return {**all_params, **obj_params}


def _merge_input_parameters(
    all_params: dict,
    parametrised_obj: (
        InferenceRequest | InferenceResponse | RequestInput | RequestOutput
    ),
) -> dict:
    if not parametrised_obj.parameters:
        return all_params
    obj_params = parametrised_obj.parameters.model_dump()
    if all_params == {}:
        return obj_params
    else:
        common_keys = set(all_params).intersection(set(obj_params)) - {
            "content_type",
            "headers",
        }
        uncommon_keys = set(all_params).union(set(obj_params)) - common_keys
        new_all_params = {}
        for key in common_keys:
            if isinstance(all_params[key], list):
                new_value = all_params[key] + [obj_params[key]]
                new_all_params[key] = new_value
            else:
                new_value = [all_params[key]]
                new_value.append(obj_params[key])
                new_all_params[key] = new_value
        for key in uncommon_keys:
            if key in all_params.keys():
                new_all_params[key] = all_params[key]
            if key in obj_params.keys():
                new_all_params[key] = obj_params[key]
    return new_all_params


def _merge_data(
    all_data: list | list[str] | list[bytes], dtype: "np.dtype | None" = None
) -> Any:
    sampled_datum = all_data[0]

    if isinstance(sampled_datum, str):
        return "".join(all_data)  # type: ignore

    if isinstance(sampled_datum, bytes):
        return b"".join(all_data)  # type: ignore

    # Check the WHOLE batch: a list-backed entry followed by an
    # ndarray-backed one must concatenate, not sum — sum() would
    # broadcast the list against the ndarray ([1,2] + array([3,4]) ==
    # [4,6]), silently producing the wrong element count.
    if any(isinstance(datum, np.ndarray) for datum in all_data):
        # Ndarray-backed inputs (from the ndarray-native codecs)
        # concatenate their elements, matching the list path's sum()
        # flattening — unmerged arrays of unequal length cannot be
        # converted by the decoder. Every entry converts to the
        # DECLARED dtype first: numpy's promotion would combine
        # uint64 with int64 into float64, rounding large integers.
        # Each entry flattens before concatenating: JSON requests may
        # carry nested data (shape [1,2] -> [[1,2]]) while
        # ndarray-native ones are flat.
        if dtype is None:
            dtype = next(d.dtype for d in all_data if isinstance(d, np.ndarray))
        return np.concatenate(
            [np.asarray(datum, dtype=dtype).reshape(-1) for datum in all_data]
        )

    if isinstance(sampled_datum, list):
        return sum(all_data, [])

    # TODO: Should we raise an error if we couldn't merge the data?
    return all_data


class BatchedRequests:
    def __init__(
        self,
        inference_requests: dict[str, InferenceRequest] = {},
        metadata_inputs: dict[str, Any] | None = None,
    ):
        self.inference_requests = inference_requests
        # The MODEL's input metadata index (name -> MetadataTensor),
        # the same map MLModel.decode uses for codec selection: the
        # merge normalizes by the boundaries the effective codec
        # actually decodes with. None (direct construction) keeps the
        # per-entry representation classification.
        self._metadata_inputs = metadata_inputs or {}

        # External IDs represent the incoming prediction IDs that need to match
        # 1:1 between request and response.
        # Since we can't ensure the uniqueness (or even presence) of the
        # external IDs, we'll also maintain our own list of internal IDs.
        self._ids_mapping: dict[str, str | None] = OrderedDict()

        # Minibatch here refers to the individual batch size of the input head
        # of each input request (i.e. the number of datapoints on each input
        # request)
        self._minibatch_sizes: dict[str, int] = OrderedDict()

        self.merged_request = self._merge_requests()

    def _merge_requests(self) -> InferenceRequest:
        inputs_index: dict[str, dict[str, RequestInput]] = defaultdict(OrderedDict)
        outputs_index: dict[str, dict[str, RequestOutput]] = defaultdict(OrderedDict)
        all_params: dict = {}
        has_outputs = False  # if no outputs are defined, then outputs=None

        for internal_id, inference_request in self.inference_requests.items():
            self._ids_mapping[internal_id] = inference_request.id
            all_params = _merge_parameters(all_params, inference_request)
            for request_input in inference_request.inputs:
                inputs_index[request_input.name][internal_id] = request_input

            if inference_request.outputs is not None:
                has_outputs = True
                for request_output in inference_request.outputs:
                    outputs_index[request_output.name][internal_id] = request_output

        inputs = [
            self._merge_request_inputs(request_inputs)
            for request_inputs in inputs_index.values()
        ]

        outputs = (
            [
                self._merge_request_outputs(request_outputs)
                for request_outputs in outputs_index.values()
            ]
            if has_outputs
            else None
        )

        # TODO: Should we add a 'fake' request ID?
        params = Parameters(**all_params) if all_params else None
        return InferenceRequest(inputs=inputs, outputs=outputs, parameters=params)

    def _merge_request_inputs(
        self, request_inputs: dict[str, RequestInput]
    ) -> RequestInput:
        # Note that minibatch sizes could be different on each input head,
        # however, to simplify the implementation, here we assume that it will
        # be the same across all of them
        batch_size = 0
        entries: list[tuple[Any, RequestInput]] = []
        all_params: dict = {}
        for internal_id, request_input in request_inputs.items():
            all_params = _merge_input_parameters(all_params, request_input)
            entries.append((_get_data(request_input), request_input))
            minibatch_shape = Shape(request_input.shape)
            self._minibatch_sizes[internal_id] = minibatch_shape.batch_size
            batch_size += minibatch_shape.batch_size

        sampled = next(iter(request_inputs.values()))

        # Mixed datatypes silently corrupt values: the merge casts
        # every entry to the SAMPLED dtype, so an INT64 request
        # batched with a beyond-range UINT64 wraps negative. Fail the
        # merge (the never-corrupt rule: refuse, never silently
        # change a value the client sent).
        declared = {str(ri.datatype) for ri in request_inputs.values()}
        if len(declared) > 1:
            raise ValueError(
                f"Cannot batch inputs with different datatypes: "
                f"{', '.join(sorted(declared))} for input "
                f"'{sampled.name}' — the merge would silently change "
                f"values that do not fit the sampled datatype"
            )
        # Incompatible non-batch dimensions silently corrupt REQUEST
        # ISOLATION: flattening [1, 2] + [1, 1] + [1, 3] under a
        # sampled [N, 2] mixes elements from two requests in one row
        # (CWE-130). The batch dimension may differ; every other must
        # match. BYTES is exempt ONLY for legacy packed buffers (the
        # last dimension is the element WIDTH); ALL-LOGICAL tensors
        # use it as a COUNT, and a mismatch fails at PREDICTION time,
        # past the singleton-recovery point. Fail the merge
        # (singleton-recovery contract).
        all_logical = all(_has_logical_elements(ri) for ri in request_inputs.values())
        if str(sampled.datatype) != _BYTES_DATATYPE or all_logical:
            non_batch_shapes = {tuple(ri.shape[1:]) for ri in request_inputs.values()}
            if len(non_batch_shapes) > 1:
                raise ValueError(
                    f"Cannot batch inputs with incompatible shapes: "
                    f"{', '.join(str(list(s)) for s in sorted(non_batch_shapes))} "
                    f"for input '{sampled.name}' — the merged tensor "
                    f"would mix elements from different requests"
                )

        normalized = False
        if str(sampled.datatype) == _BYTES_DATATYPE:
            # Mixed BYTES representations must share one codec mode
            # before the merge. The MODEL METADATA selector (the
            # effective codec) takes precedence over the per-entry
            # classification, exactly as at decode time.
            metadata_tensor = self._metadata_inputs.get(sampled.name)
            metadata_content_type = (
                getattr(metadata_tensor.parameters, "content_type", None)
                if metadata_tensor is not None
                and metadata_tensor.parameters is not None
                else None
            )
            all_data, normalized, keep_str = _normalize_bytes_entries(
                entries, metadata_content_type
            )
            if normalized and not keep_str:
                # Entries normalized to per-contract LOGICAL elements
                # decode through NumPy's reshape against the merged
                # shape: the concatenated TOTAL must equal the merged
                # shape's product, or the failure lands at PREDICTION
                # time, past the singleton-recovery point. The width
                # exemption survives only for RAW legacy joins;
                # string-codec groups decode through their codec,
                # which never reads the shape. Only the TOTAL must be
                # consistent (textual shape differences still merge).
                total_elements = sum(
                    len(d) if isinstance(d, (list, tuple)) else 1 for d in all_data
                )
                non_batch_product = 1
                for dim in sampled.shape[1:]:
                    non_batch_product *= dim
                if total_elements != batch_size * non_batch_product:
                    raise ValueError(
                        f"Cannot batch inputs with incompatible shapes: "
                        f"the entries normalize to {total_elements} elements "
                        f"but the merged shape "
                        f"{[batch_size, *sampled.shape[1:]]} for input "
                        f"'{sampled.name}' declares "
                        f"{batch_size * non_batch_product}"
                    )
        else:
            all_data = [data for data, _ in entries]
            keep_str = False

        # The dtype-specific merge needs a valid datatype, but requests
        # assembled without pydantic validation (the gRPC converters
        # use InferenceRequest.construct) can carry an invalid one this
        # far — on failure, re-run the public validation so the error
        # matches the non-batched path. The dtype is only CONSUMED by
        # the ndarray branches: plain-list merges (the fast path, every
        # same-mode list join) skip the O(N) scan to_dtype pays to size
        # a 'S' width nobody uses.
        all_lists = all(isinstance(d, list) for d in all_data)
        try:
            dtype = None if all_lists else to_dtype(sampled)
        except (KeyError, ValueError):
            RequestInput.model_validate(
                {
                    "name": sampled.name,
                    "shape": sampled.shape,
                    "datatype": sampled.datatype,
                    "data": _get_data(sampled),
                }
            )
            raise

        if normalized:
            # Normalized logical byte elements must never pass through
            # a fixed-width 'S' dtype (it truncates longer elements):
            # object dtype keeps every element's exact value and
            # length.
            dtype = np.dtype(object)

        data = _merge_data(all_data, dtype=dtype)
        if normalized:
            if keep_str:
                # A homogeneous StringCodec batch KEEPS its shared
                # selector: the merged elements are plain strings, and
                # the model decodes them through the same codec an
                # unbatched request uses (a list, not an ndarray).
                all_params["content_type"] = "str"
            else:
                all_params[LOGICAL_BYTES_ELEMENTS] = LOGICAL_BYTES_SENTINEL
                # A per-request content_type (e.g. "str") would select
                # that codec for the WHOLE merged batch and mis-decode
                # the other requests' elements (a cross-request
                # failure). Clear it — selection falls back to the
                # model's metadata, and the sentinel selects the NumPy
                # codec when nothing is configured. EXCEPTION: every
                # entry EXPLICITLY selecting the SAME codec is safe by
                # definition; a shared explicit "np" is RETAINED so
                # metadata cannot override the requests' choice
                # (pre-change retention).
                explicit_selectors = {
                    (
                        ri.parameters.content_type
                        if ri.parameters and ri.parameters.content_type
                        else None
                    )
                    for _, ri in entries
                }
                if explicit_selectors != {"np"}:
                    all_params.pop("content_type", None)
        # The batch-normalized marker gates the implicit NumPy
        # fallback in decode_request_input — set ONLY on merged BYTES
        # inputs the batcher actually CONVERTED to logical elements.
        # Raw joins of already-logical entries (the parser's sentinel,
        # same representation) do NOT set it: the model-facing decode
        # type must stay the RAW TensorData those requests receive
        # standalone and pre-change — a codec-free model reading
        # .root is served identically at every batch size.
        from ..codecs.utils import _BATCH_NORMALIZED

        if (
            len(request_inputs) > 1
            and str(sampled.datatype) == _BYTES_DATATYPE
            and normalized
        ):
            all_params[_BATCH_NORMALIZED] = True

        parameters = Parameters(**all_params) if all_params else None

        # TODO: What should we do if list is empty?
        shape = Shape(sampled.shape)
        shape.batch_size = batch_size

        return RequestInput(
            name=sampled.name,
            datatype=sampled.datatype,
            shape=shape.to_list(),
            data=data,
            parameters=parameters,
        )

    def _merge_request_outputs(
        self, request_outputs: dict[str, RequestOutput]
    ) -> RequestOutput:
        all_params: dict = {}
        for internal_id, request_output in request_outputs.items():
            all_params = _merge_parameters(all_params, request_output)

        parameters = Parameters(**all_params) if all_params else None

        # TODO: What should we do if list is empty?
        sampled = next(iter(request_outputs.values()))

        return RequestOutput(name=sampled.name, parameters=parameters)

    def split_response(
        self, batched_response: InferenceResponse
    ) -> dict[str, InferenceResponse]:
        responses: dict[str, InferenceResponse] = {}

        for response_output in batched_response.outputs:
            response_outputs = self._split_response_output(response_output)

            for internal_id, response_output in response_outputs.items():
                if internal_id not in responses:
                    responses[internal_id] = InferenceResponse(
                        id=self._ids_mapping[internal_id],
                        model_name=batched_response.model_name,
                        model_version=batched_response.model_version,
                        outputs=[],
                        parameters=batched_response.parameters,
                    )

                responses[internal_id].outputs.append(response_output)

        return responses

    def _split_response_output(
        self, response_output: ResponseOutput
    ) -> dict[str, ResponseOutput]:
        all_data = self._split_data(response_output)
        if response_output.parameters is not None:
            all_parameters = self._split_parameters(response_output)
        else:
            all_parameters = None
        response_outputs = {}
        for internal_id, data in all_data.items():
            shape = Shape(response_output.shape)
            shape.batch_size = self._minibatch_sizes[internal_id]
            response_outputs[internal_id] = ResponseOutput(
                name=response_output.name,
                shape=shape.to_list(),
                data=data,
                datatype=response_output.datatype,
                parameters=(
                    all_parameters
                    if all_parameters is None
                    else all_parameters[internal_id]
                ),
            )

        return response_outputs

    def _split_data(
        self, response_output: RequestInput | ResponseOutput
    ) -> dict[str, Any]:
        merged_shape = Shape(response_output.shape)
        element_size = merged_shape.elem_size
        merged_data = _get_data(response_output)
        if isinstance(merged_data, np.ndarray) and merged_data.ndim > 1:
            # The splitter works on flat element offsets; a multidimensional
            # root must become genuinely 1-D before slicing.
            if isinstance(merged_data, np.ma.MaskedArray):
                # MaskedArray's own ravel gives 1-D AND preserves the mask
                # (masked entries render as None on the wire); asarray would
                # strip the mask and expose the fill values.
                merged_data = merged_data.ravel()
            else:
                # np.matrix subclasses preserve rank 2 through ravel()
                # (shape (1, N)) — asarray + reshape(-1) always yields a
                # flat 1-D view/copy of the base storage.
                merged_data = np.asarray(merged_data).reshape(-1)
        idx = 0

        all_data = {}
        # TODO: Don't rely on array to have been flattened
        for internal_id, minibatch_size in self._minibatch_sizes.items():
            data = merged_data[idx : idx + minibatch_size * element_size]
            if isinstance(data, np.ndarray):
                # An ndarray slice is a VIEW into the merged buffer:
                # make it read-only so an in-place mutation fails
                # loudly instead of silently corrupting the sibling
                # minibatches. List roots slice to fresh lists.
                data.flags.writeable = False
            idx += minibatch_size * element_size
            all_data[internal_id] = data

        # NOTE: with an ndarray merged root these splits are read-only
        # views into the merged buffer (see the loop above): an
        # in-place mutation by a hook raises at the mutation site
        # instead of corrupting the sibling minibatches.
        return all_data

    def _split_parameters(
        self, response_output: ResponseOutput
    ) -> dict[str, Parameters]:
        parameters = response_output.parameters
        if parameters is None:
            return {}
        if len(self._minibatch_sizes) == 1:
            # A single request's parameters were never batched, so preserve
            # their original values and types without flattening them.
            return {
                internal_id: parameters.model_copy(deep=True)
                for internal_id in self._minibatch_sizes
            }
        merged_parameters = _get_parameters(response_output)
        raw_parameters = parameters.model_dump()

        all_parameters = {}
        # Parameter lists have one entry per request, regardless of how many
        # data rows each request contains.
        for idx, internal_id in enumerate(self._minibatch_sizes):
            parameter_args = {}
            for parameter_name, parameter_values in merged_parameters.items():
                if parameter_name in ["content_type", "headers"]:
                    continue
                try:
                    raw_value = raw_parameters[parameter_name]
                    is_scalar = isinstance(raw_value, (str, bytes)) or not isinstance(
                        raw_value, Iterable
                    )
                    if is_scalar:
                        parameter_value = parameter_values[0]
                    else:
                        parameter_value = parameter_values[idx]
                    if parameter_value != []:
                        parameter_args[parameter_name] = (
                            parameter_value if is_scalar else str(parameter_value)
                        )
                except IndexError:
                    pass
            if "content_type" in merged_parameters.keys():
                parameter_args["content_type"] = merged_parameters["content_type"]
            if "headers" in merged_parameters.keys():
                parameter_args["headers"] = merged_parameters["headers"]
            parameter_obj = Parameters(**parameter_args)
            all_parameters[internal_id] = parameter_obj

        return all_parameters
