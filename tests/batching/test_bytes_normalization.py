"""Direct unit tests for the BYTES batching normalization logic.

These test _bytes_mode, _standalone_elements, and
_normalize_bytes_entries in mlserver/batching/requests.py directly —
the least-covered, most subtle code in the binary tensor feature
(mixed-representation BYTES batching).
"""

import pytest

from mlserver.batching.requests import (
    _bytes_mode,
    _normalize_bytes_entries,
    _standalone_elements,
)
from mlserver.codecs.numpy import (
    LOGICAL_BYTES_ELEMENTS,
    LOGICAL_BYTES_SENTINEL,
    set_logical_elements,
)
from mlserver.types import Parameters, RequestInput, TensorData


def _input(data, shape=None, datatype="BYTES", parameters=None):
    return RequestInput(
        name="s",
        datatype=datatype,
        shape=shape or [len(data) if isinstance(data, list) else 1, 1],
        data=TensorData(data),
        parameters=parameters,
    )


def _logical_input(elements, shape=None):
    inp = _input(list(elements), shape=shape)
    set_logical_elements(inp)
    return inp


def _string_codec_input(strings, shape=None):
    return _input(
        [s.encode("utf-8") for s in strings],
        shape=shape,
        parameters=Parameters(content_type="str"),
    )


def _legacy_input(buffer, shape):
    return _input([buffer], shape=shape)


class TestBytesMode:
    def test_logical(self):
        inp = _logical_input([b"\xff", b"abc"])
        assert _bytes_mode(list(inp.data.root), inp) == "logical"

    def test_string_codec(self):
        inp = _string_codec_input(["hello"])
        assert _bytes_mode(list(inp.data.root), inp) == "string-codec"

    def test_string(self):
        inp = _input(["hello", "world"])
        assert _bytes_mode(list(inp.data.root), inp) == "string"

    def test_legacy_bytes_list(self):
        inp = _legacy_input(b"\x01\x02", [2, 1])
        assert _bytes_mode(list(inp.data.root), inp) == "legacy"

    def test_legacy_raw_bytes(self):
        inp = _input(b"\x01\x02")
        assert _bytes_mode(inp.data.root, inp) == "legacy"

    def test_other(self):
        inp = _input([1, 2, 3], datatype="FP32")
        assert _bytes_mode(list(inp.data.root), inp) == "other"

    def test_forged_flag_not_logical(self):
        """A JSON-forged list sentinel does not classify as logical."""
        inp = _input(
            [b"\x01\x02"],
            parameters=Parameters(
                **{LOGICAL_BYTES_ELEMENTS: list(LOGICAL_BYTES_SENTINEL)}
            ),
        )
        assert _bytes_mode(list(inp.data.root), inp) == "legacy"


class TestStandaloneElements:
    def test_logical_passthrough(self):
        elements = [b"\xff", b"abc\x00"]
        result = _standalone_elements(
            list(elements), _logical_input(elements), "logical"
        )
        assert result == elements

    def test_string_codec_decodes_to_str(self):
        result = _standalone_elements(
            [b"hello"], _string_codec_input(["hello"]), "string-codec"
        )
        assert result == ["hello"]

    def test_string_passthrough(self):
        result = _standalone_elements(
            ["hello", "world"], _input(["hello", "world"]), "string"
        )
        assert result == ["hello", "world"]

    def test_legacy_splits_by_itemsize_with_nul_stripping(self):
        # b"a\x00bc" with shape [1,2] → itemsize 2 → [b"a", b"bc"]
        result = _standalone_elements(
            [b"a\x00bc"], _legacy_input(b"a\x00bc", [1, 2]), "legacy"
        )
        assert result == [b"a", b"bc"]

    def test_legacy_indivisible_returns_as_is(self):
        # 3 bytes, itemsize 2 → not evenly divisible → keep as-is
        result = _standalone_elements(
            [b"\x01\x02\x03"], _legacy_input(b"\x01\x02\x03", [1, 2]), "legacy"
        )
        assert result == [b"\x01\x02\x03"]

    def test_other_returns_none(self):
        result = _standalone_elements([1, 2], _input([1, 2], datatype="FP32"), "other")
        assert result is None


class TestNormalizeBytesEntries:
    def test_no_logical_flag_returns_unchanged(self):
        """O(1) pre-check: no per-element scan without the flag."""
        entries = [
            (list(inp.data.root), inp)
            for inp in (
                _legacy_input(b"\x01\x02", [2, 1]),
                _legacy_input(b"\x03\x04", [2, 1]),
            )
        ]
        data, normalized, _ = _normalize_bytes_entries(entries)
        assert not normalized
        assert data == [e[0] for e in entries]

    def test_all_same_mode_returns_unchanged(self):
        """All-logical (same mode) also takes the direct path."""
        elements_a = [b"\xff", b"abc"]
        elements_b = [b"\x01\x00"]
        entries = [
            (list(elements_a), _logical_input(elements_a)),
            (list(elements_b), _logical_input(elements_b)),
        ]
        data, normalized, _ = _normalize_bytes_entries(entries)
        assert not normalized
        assert data == [elements_a, elements_b]

    def test_mixed_logical_string_codec(self):
        """A sentinel entry with a str-CODEC-selected entry: the
        explicit str selector conflicts with the sentinel's
        already-logical semantics — the conflicting-selector refusal
        fires (the adaptive batcher retries each individually)."""
        logical = [b"x\x00"]
        entries = [
            (list(logical), _logical_input(logical)),
            ([b"hello"], _string_codec_input(["hello"])),
        ]
        with pytest.raises(ValueError, match="standalone"):
            _normalize_bytes_entries(entries)

    def test_mixed_logical_legacy_splits(self):
        """A sentinel entry mixed with a width-interpreted BYTES
        list refuses: the exact-byte preservation and the 'S' width
        interpretation are conflicting decode semantics — no merge
        preserves both standalone behaviors. The adaptive batcher
        retries each request individually."""
        logical = [b"\xff"]
        entries = [
            (list(logical), _logical_input(logical)),
            ([b"\x01\x02"], _legacy_input(b"\x01\x02", [2, 1])),
        ]
        with pytest.raises(ValueError, match="standalone"):
            _normalize_bytes_entries(entries)

    def test_mixed_logical_json_string(self):
        """A sentinel entry mixed with a plain STRING list takes the
        fast raw join (the list-path batcher merged exactly this —
        one binary request + one JSON request, one invocation, the
        model-facing decode type preserved): the elements are already
        exact on both sides, no normalization fires, and no marker is
        set. The joined data is identical to the normalized form."""
        logical = [b"x\x00"]
        entries = [
            (list(logical), _logical_input(logical)),
            (["hello"], _input(["hello"])),
        ]
        data, normalized, _ = _normalize_bytes_entries(entries)
        assert not normalized
        assert data == [[b"x\x00"], ["hello"]]

    def test_mixed_logical_other_keeps_raw(self):
        """A sentinel entry with a numeric list (an FP32-declared
        entry — not a width-interpreted BYTES element): no 'S'
        decode semantics to conflict, but the mixed representation
        takes the classification path. Either outcome (join or
        refusal) preserves the request — the adaptive batcher
        serves it."""
        logical = [b"\xff"]
        entries = [
            (list(logical), _logical_input(logical)),
            ([1, 2], _input([1, 2], datatype="FP32")),
        ]
        try:
            data, _, _ = _normalize_bytes_entries(entries)
        except ValueError:
            pass  # refusal — the adaptive retry preserves standalone
        else:
            # both outcomes must preserve the sentinel element
            assert data[0] == [b"\xff"], data

    def test_forged_flag_does_not_trigger_normalization(self):
        """A JSON-forged flag doesn't cause the O(n) path or
        normalization (data preserved exactly)."""
        forged = _input(
            [b"\x01\x02"],
            parameters=Parameters(
                **{LOGICAL_BYTES_ELEMENTS: list(LOGICAL_BYTES_SENTINEL)}
            ),
        )
        legacy = _legacy_input(b"\x03\x04", [2, 1])
        entries = [
            (list(forged.data.root), forged),
            (list(legacy.data.root), legacy),
        ]
        data, normalized, _ = _normalize_bytes_entries(entries)
        assert not normalized  # forged flag not honored → direct path
        # the data itself is preserved exactly (no element mutation)
        assert data[0] == [b"\x01\x02"], data
        assert data[1] == [b"\x03\x04"], data
