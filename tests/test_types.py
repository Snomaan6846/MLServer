import pytest
import json
import numpy as np
from mlserver.types import InferenceRequest
from pydantic import ValidationError

from mlserver import types


@pytest.mark.parametrize(
    "data",
    [
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        [[1.0, 2.0, 3.0]],
        [34.5, 8.4],
        [True, False, True],
        ["one", "two", "three"],
    ],
)
def test_tensor_data(data):
    raw = json.dumps(data)
    tensor_data = types.TensorData.parse_raw(raw)

    assert tensor_data == types.TensorData(root=data)
    for tensor_elem, elem in zip(tensor_data, data):
        assert isinstance(tensor_elem, type(elem))


def test_tensor_data_keeps_ndarray_root_in_memory():
    arr = np.arange(3, dtype=np.float32)

    tensor_data = types.TensorData(root=arr)

    assert tensor_data.root is arr


def test_tensor_data_serialises_ndarray_root_as_flat_list():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    tensor_data = types.TensorData(root=arr)

    # Python mode: the flat element list (float32 widened to
    # float64 — the byte-preserving bridge), matching the
    # pre-change list dump. JSON clients can serialize it.
    dumped = tensor_data.model_dump()
    assert isinstance(dumped, list)
    assert dumped == [1.0, 2.0, 3.0, 4.0]
    # JSON mode: today's list form, unchanged.
    assert tensor_data.model_dump(mode="json") == [1.0, 2.0, 3.0, 4.0]
    assert tensor_data.model_dump_json() == "[1.0,2.0,3.0,4.0]"


def test_tensor_data_serialises_ndarray_nan_as_null():
    arr = np.array([1.5, np.nan], dtype=np.float32)

    tensor_data = types.TensorData(root=arr)

    # Python mode: the list carries None for NaN (the list path's
    # NaN conversion); the JSON encoder renders it as null —
    # byte-identical to the list form (pinned by wire-identity).
    dumped = tensor_data.model_dump()
    assert isinstance(dumped, list)
    assert dumped[0] == 1.5
    assert dumped[1] is None
    # JSON mode: the explicit None conversion, unchanged.
    assert tensor_data.model_dump(mode="json") == [1.5, None]
    assert tensor_data.model_dump_json() == "[1.5,null]"


def test_tensor_data_serialises_complex_nan_as_null():
    # numpy's isnan flags complex NaN (nan+0j, 0+nanj), but math.isnan
    # raises TypeError on complex values — the serializer must check
    # the real and imaginary parts separately or the dump crashes.
    arr = np.array([1.5 + 2j, np.nan + 0j, complex(0, np.nan)], dtype=np.complex64)

    tensor_data = types.TensorData(root=arr)

    assert tensor_data.model_dump() == [1.5 + 2j, None, None]


def test_tensor_data_preserves_masked_entries_with_unmasked_nan():
    # Masked entries are already None from tolist(); an unmasked NaN
    # enables the conversion loop, which must keep them instead of
    # feeding None to math.isnan (TypeError). Masked arrays take the
    # list path in BOTH modes: the native buffer path would render
    # fill values instead of the None wire semantics.
    arr = np.ma.array([1.0, np.nan], dtype=np.float32, mask=[True, False])

    tensor_data = types.TensorData(root=arr)

    assert tensor_data.model_dump() == [None, None]
    assert tensor_data.model_dump(mode="json") == [None, None]
    assert tensor_data.model_dump_json() == "[null,null]"


def test_tensor_data_applies_serialisation_filters_to_ndarray_root():
    # Both modes honour include/exclude like the list-backed path: a
    # filtered dump takes the list path and routes through the
    # handler; only unfiltered python-mode dumps keep the buffer.
    arr = np.array([10.0, 20.0], dtype=np.float32)

    tensor_data = types.TensorData(root=arr)

    assert tensor_data.model_dump(mode="json", exclude={0}) == [20.0]
    assert tensor_data.model_dump_json(exclude={0}) == "[20.0]"
    assert tensor_data.model_dump_json(include={1}) == "[20.0]"
    # Python-mode element-index filters take the list path too — the
    # type assertion catches a future change that removes the
    # include/exclude guard and returns the (value-equal) buffer.
    filtered = tensor_data.model_dump(exclude={0})
    assert filtered == [20.0]
    assert not isinstance(filtered, np.ndarray), (
        f"a filtered python-mode dump must take the list path, got "
        f"{type(filtered).__name__}"
    )
    included = tensor_data.model_dump(include={1})
    assert included == [20.0]
    assert not isinstance(included, np.ndarray), (
        f"an include-filtered python-mode dump must take the list "
        f"path, got {type(included).__name__}"
    )
    # Unfiltered serialisation: python mode the (widened) element
    # list, json mode today's list.
    dumped = tensor_data.model_dump()
    assert isinstance(dumped, list)
    assert dumped == [10.0, 20.0]
    assert tensor_data.model_dump_json() == "[10.0,20.0]"


def test_tensor_data_serialises_all_nan_complex_as_json_nulls():
    arr = np.array([np.nan + 0j, complex(0, np.nan)], dtype=np.complex64)

    tensor_data = types.TensorData(root=arr)

    # All values collapse to null, so the JSON path is serialisable
    # (non-NaN complex values are not JSON-serialisable by pydantic).
    assert tensor_data.model_dump() == [None, None]
    assert tensor_data.model_dump_json() == "[null,null]"


def test_tensor_data_serialises_complex_without_nan_unchanged():
    arr = np.array([1.5 + 2j, 3.0 - 1j], dtype=np.complex64)

    tensor_data = types.TensorData(root=arr)

    assert tensor_data.model_dump() == [1.5 + 2j, 3.0 - 1j]


@pytest.mark.parametrize(
    "root",
    [
        [b"foo", b"bar"],
        [[1, 2], [3, 4]],
        ["one", "two"],
        [1.5, None],
    ],
)
def test_tensor_data_non_ndarray_roots_serialise_unchanged(root):
    tensor_data = types.TensorData(root=root)

    assert tensor_data.model_dump() == root


def test_tensor_data_serialises_within_response():
    arr = np.array([1.0, 2.0], dtype=np.float32)
    response = types.InferenceResponse(
        model_name="model",
        outputs=[
            types.ResponseOutput(
                name="output-0", datatype="FP32", shape=[2], data=types.TensorData(arr)
            )
        ],
    )

    as_dict = response.model_dump(mode="json")
    assert as_dict["outputs"][0]["data"] == [1.0, 2.0]


async def test_request_invalid_datatype(
    inference_request_invalid_datatype, datatype_error_message
):
    with pytest.raises(ValidationError) as excinfo:
        InferenceRequest.model_validate(inference_request_invalid_datatype)

    assert excinfo.value.errors()[0]["msg"] == datatype_error_message


def test_tensor_data_equality_with_ndarray_roots():
    """Downstream assertions like ``output.data == [1, 2]`` must keep
    working now that the response pipeline carries ndarray roots: the
    default field comparison raises (an element-wise array's truth
    value is ambiguous) or silently mis-compares for length-1 roots."""
    from mlserver.types import TensorData

    assert TensorData(root=np.array([1.0, 2.0])) == TensorData(root=[1.0, 2.0])
    assert TensorData(root=np.array([1, 2])) == [1, 2]
    assert [1, 2] == TensorData(root=np.array([1, 2]))
    assert not (TensorData(root=np.array([1.0, 2.0])) == [1.0, 3.0])
    # A list peer is a parsed wire form, and the V2 data array is
    # FLAT: [[5.0]] dumps as [5.0], so the round trip compares equal.
    assert TensorData(root=np.array([[5.0]])) == TensorData(root=[5.0])
    assert TensorData(root=np.array([5])) == TensorData(root=[5])

    # Non-array roots keep standard equality.
    assert TensorData(root=[1, 2]) == TensorData(root=[1, 2])
    assert TensorData(root="abc") == "abc"
    assert TensorData(root=b"x") == b"x"
    assert not (TensorData(root=[1, 2]) == TensorData(root=[1, 3]))


def test_tensor_data_equality_nan_reflexive():
    """A float response containing NaN must equal itself and its copy:
    the pre-change public NaN semantics are reflexive (the encoded
    form maps NaN to null, and null == null). array_equal defaults to
    equal_nan=False, which made t == t False — a public-API break for
    any float response with NaN."""
    from mlserver.types import TensorData

    t = TensorData(root=np.array([1.5, np.nan], dtype=np.float32))
    assert t == t
    assert t == t.model_copy()
    assert not (t != t)

    # Distinct objects with the same NaN payload compare like the
    # encoded analog ([1.5, None] == [1.5, None] on the pre-change).
    a = TensorData(root=np.array([np.nan], dtype=np.float64))
    b = TensorData(root=np.array([np.nan], dtype=np.float64))
    assert a == b

    # NaN still distinguishes from real values.
    assert not (a == TensorData(root=np.array([1.0], dtype=np.float64)))

    # The encoded form stays reflexive.
    encoded = TensorData(root=[1.5, None])
    assert encoded == encoded.model_copy()

    # LIST roots with raw NaN keep the pre-change list semantics
    # (nan != nan element-wise) — only the ndarray value comparison
    # widens to the encoded analog's reflexivity.
    assert not (
        TensorData(root=[1.5, float("nan")]) == TensorData(root=[1.5, float("nan")])
    )

    # Non-float ndarray roots compare WITHOUT the NaN machinery
    # (isnan rejects string and object dtypes — the equal_nan guard
    # is dtype-checked, not unconditional).
    assert TensorData(root=np.array(["x", "y"])) == TensorData(
        root=np.array(["x", "y"])
    )
    assert not (
        TensorData(root=np.array(["x", "y"])) == TensorData(root=np.array(["x"]))
    )


def test_tensor_data_equality_integer_operands_exact():
    """Distinct integers beyond float64's exact range (2**53) must
    not compare equal: numpy's array_equal promotes mixed int/float
    operands to float64, where 2**53 + 1 rounds to 2**53. Python
    scalar comparison is exact."""
    import numpy as np
    from mlserver.types import TensorData

    # Plain branch: float64 root vs int list
    assert not (
        TensorData(root=np.array([2**53], dtype=np.float64))
        == TensorData(root=[2**53 + 1])
    )
    # Plain branch: int64 array vs float64 list
    assert not (
        TensorData(root=np.array([2**53 + 1], dtype=np.int64))
        == TensorData(root=[float(2**53)])
    )
    # Masked branch: same masks, values beyond the float64 exact range
    masked_a = np.ma.masked_array([2**53], mask=[False], dtype=np.float64)
    assert not (TensorData(root=masked_a) == TensorData(root=[2**53 + 1]))
    # Sanity: equal values still compare equal on every branch
    assert TensorData(root=np.array([2**53], dtype=np.float64)) == TensorData(
        root=[2**53]
    )
    assert TensorData(root=np.array([3], dtype=np.int64)) == TensorData(root=[3.0])


def test_tensor_data_equality_mixed_lists_preserve_elements():
    """A plain-list operand keeps its original element TYPES and
    VALUES: asanyarray coerces a mixed [2**53 + 1, 0.0] list to
    float64 (rounding the integer) and an int 1 to the string "1"
    under a Unicode peer — the comparison must see the original
    elements, not the coerced array."""
    import numpy as np
    from mlserver.types import TensorData

    # Mixed int/float list: the integer survives exactly
    assert not (
        TensorData(root=np.array([2**53, 0.0], dtype=np.float64))
        == TensorData(root=[2**53 + 1, 0.0])
    )
    # The symmetric operand order
    assert not (
        TensorData(root=[2**53 + 1, 0.0])
        == TensorData(root=np.array([2**53, 0.0], dtype=np.float64))
    )
    # Type confusion: an int 1 in a list must not match "1" in a
    # Unicode array
    assert not (TensorData(root=np.array(["1", "x"])) == TensorData(root=[1, "x"]))
    # Equal numeric array/list pairs keep working (both orders)
    assert TensorData(root=np.array([1, "x"])) == TensorData(root=["1", "x"])
    assert TensorData(root=np.array([5], dtype=np.float32)) == TensorData(root=[5.0])


def test_tensor_data_equality_empty_axes_need_matching_shape():
    """Empty leading axes tolist() to [] regardless of the inner
    dimension: the shape must agree before any element comparison, so
    (0, 2) does not equal (0, 3) — and a bare [] does not equal an
    empty two-dimensional array."""
    import numpy as np
    from mlserver.types import TensorData

    assert not (
        TensorData(root=np.empty((0, 2), dtype=np.int64))
        == TensorData(root=np.empty((0, 3), dtype=np.int64))
    )
    # The parsed dump of an empty array is the flat [] — the round
    # trip compares equal. The (0, 2) vs (0, 3) ARRAY pair above
    # keeps its shape distinction.
    assert TensorData(root=np.empty((0, 2), dtype=np.int64)) == TensorData(root=[])
    # Matching shapes still compare equal
    assert TensorData(root=np.empty((0, 2), dtype=np.int64)) == TensorData(
        root=np.empty((0, 2), dtype=np.int64)
    )


def test_tensor_data_equality_masked_ignores_masked_positions():
    """After matching masks, only the VISIBLE values count: the
    dtype-dependent filler filled(0) puts at masked positions ("0"
    for Unicode arrays, 0 for object arrays) must not make arrays
    with identical masks and visible values compare unequal."""
    import numpy as np
    from mlserver.types import TensorData

    a = np.ma.masked_array(["x", "y"], mask=[False, True])
    b = np.ma.masked_array(["x", "y"], mask=[False, True], dtype=object)
    assert TensorData(root=a) == TensorData(root=b)
    # Distinct masks still compare unequal
    c = np.ma.masked_array(["x", "y"], mask=[True, False])
    assert not (TensorData(root=a) == TensorData(root=c))


def test_repository_index_rejects_ndarray_root():
    """An ndarray root must be rejected: RepositoryIndexResponse's
    declared type is a list of validated RepositoryIndexResponseItem
    records, not a raw array. The ndarray shortcut belongs to
    TensorData (whose union type legitimately accepts arrays), not
    here."""
    import numpy as np
    import pytest
    from pydantic import ValidationError

    from mlserver.types import RepositoryIndexResponse

    with pytest.raises(ValidationError):
        RepositoryIndexResponse(root=np.array([1]))


def test_repository_index_validates_dict_items_in_arrays():
    """An object-dtype ndarray of valid dicts must not bypass item
    validation: callers receive RepositoryIndexResponseItem objects,
    not the raw dictionaries. Both records must be present as
    instances — an all() over an empty result would pass vacuously."""
    import numpy as np
    from mlserver.types import (
        RepositoryIndexResponse,
        RepositoryIndexResponseItem,
    )

    dicts = [
        {"name": "model-a", "state": "READY", "reason": ""},
        {"name": "model-b", "state": "LOADING", "reason": "loading"},
    ]
    arr = np.array(dicts, dtype=object)
    response = RepositoryIndexResponse(root=arr)
    # Both records survive as validated instances (catches both a
    # dropped record and an unvalidated dict passthrough).
    names = {getattr(item, "name", None): item for item in response}
    assert "model-a" in names and "model-b" in names, (
        f"records missing: {names.keys()} — the array items were not "
        "all validated into the response"
    )
    assert all(
        isinstance(item, RepositoryIndexResponseItem) for item in names.values()
    ), f"items are {list(map(type, names.values()))} — raw dicts retained"


def test_repository_index_rejects_invalid_items_in_arrays():
    """An ndarray of INVALID dicts must raise ValidationError: the
    normal handler validates each item's fields, not just the root
    type. A dict missing required fields (name, state) fails."""
    import numpy as np
    import pytest
    from pydantic import ValidationError

    from mlserver.types import RepositoryIndexResponse

    invalid = [{"invalid_field": "not a valid RepositoryIndexResponseItem"}]
    arr = np.array(invalid, dtype=object)
    with pytest.raises(ValidationError):
        RepositoryIndexResponse(root=arr)


def test_tensor_data_still_accepts_ndarray_root():
    """Control: TensorData (whose root type includes Any) still
    accepts and preserves ndarray roots — the template fix only
    removed the shortcut from strictly-typed RootModels."""
    import numpy as np

    from mlserver.types import TensorData

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    td = TensorData(root=arr)
    assert isinstance(td.root, np.ndarray)
    assert td.root is arr or np.array_equal(td.root, arr)


def test_json_mode_dump_converts_matrix_nan_in_nested_rows():
    """A JSON-mode dump of an ndarray-subclass root with nested rows
    (np.matrix keeps (1, N) through reshape) must convert NaN to None
    at the scalar leaves — math.isnan on a row would raise a
    serialization error, where the pre-change codec rendered
    [[1.0, null]]."""
    import numpy as np
    from mlserver.types import TensorData

    matrix = np.matrix([[1.0, np.nan]], dtype=np.float32)
    dumped = TensorData(root=matrix).model_dump(mode="json", exclude_unset=True)
    assert dumped == [[1.0, None]], dumped


def test_tensor_data_equality_masked_branch_preserves_sequence_elements():
    """The masked branch must compare the ORIGINAL sequence elements:
    ma.asanyarray coerces a plain list before compressed() sees it —
    a mixed [2**53 + 1, 0.0] list becomes float64 (rounding the
    integer) and [1, "x"] becomes strings under a Unicode peer."""
    import numpy as np
    from mlserver.types import TensorData

    # mixed int/float list vs masked float64 (all-visible mask)
    a = TensorData(
        root=np.ma.array([2**53, 0.0], dtype=np.float64, mask=[False, False])
    )
    b = TensorData(root=[2**53 + 1, 0.0])
    assert not (a == b), "the masked branch rounded the list's integer"
    assert not (b == a), "operand order must not matter"

    # type confusion: int 1 in a list vs "1" in a masked Unicode array
    c = TensorData(root=np.ma.array(["1", "x"], mask=[False, False]))
    d = TensorData(root=[1, "x"])
    assert not (c == d), "the masked branch coerced the list to strings"
    assert not (d == c), "operand order must not matter"

    # equal values still compare equal through the same path
    e = TensorData(
        root=np.ma.array([2**53, 0.0], dtype=np.float64, mask=[False, False])
    )
    f = TensorData(root=[2**53, 0.0])
    assert e == f


def test_tensor_data_equality_ragged_list_returns_false():
    """A ragged sequence cannot match any ndarray shape: NumPy rejects
    it during coercion — the comparison must return False, not raise."""
    import numpy as np
    from mlserver.types import TensorData

    assert not (TensorData(root=[[1], [2, 3]]) == TensorData(root=np.array([[1], [2]])))
    assert not (TensorData(root=np.array([[1], [2]])) == TensorData(root=[[1], [2, 3]]))


def test_public_dump_does_not_mutate_the_response():
    """A PUBLIC python-mode dump is a copy, not a view of the
    response's own buffer: application code assigning to the dump
    must not change a later render of the same response."""
    import numpy as np

    from mlserver.codecs.numpy import NumpyCodec
    from mlserver.types import InferenceResponse

    arr = np.resize(np.array([7, 9], dtype=np.int32), 100)
    assert arr.nbytes > 256  # above the threshold: the ndarray root leg
    response = InferenceResponse(
        model_name="m", outputs=[NumpyCodec.encode_output("o", arr)]
    )
    root = response.outputs[0].data.root
    dump = response.outputs[0].data.model_dump(exclude_unset=True)
    assert not np.shares_memory(dump, root)
    dump[0] = 99
    assert root.tolist() == [7, 9] * 50, "the dump mutated the response's buffer"


def test_public_dump_accepts_non_mapping_context():
    """Pydantic allows arbitrary context objects: a non-mapping
    context must take the public copy path, not raise."""
    import numpy as np

    from mlserver.batching.requests import BatchedRequests
    from mlserver.types import (
        InferenceRequest,
        RequestInput,
        TensorData,
    )

    requests = {
        "r1": InferenceRequest(
            inputs=[
                RequestInput(
                    name="i",
                    shape=[2],
                    datatype="INT32",
                    data=TensorData(root=np.array([1, 2], dtype=np.int32)),
                )
            ]
        ),
        "r2": InferenceRequest(
            inputs=[
                RequestInput(
                    name="i",
                    shape=[2],
                    datatype="INT32",
                    data=TensorData(root=[3, 4]),
                )
            ]
        ),
    }
    batched = BatchedRequests(requests)
    split = batched._split_data(batched.merged_request.inputs[0])["r1"]
    dump = TensorData(root=split).model_dump(exclude_unset=True, context=object())
    dump[0] = 99  # writable copy, no raise
    assert dump[0] == 99


def test_tensor_data_equality_nan_roundtrip_with_parsed_form():
    """An ndarray root containing NaN equals its PARSED-BACK JSON
    form (where the NaN rendered as null): the pre-change codec
    stored the list with None, so the round-trip comparison held.
    Finite values stay distinct from None, and list-to-list
    comparison keeps standard semantics."""
    from mlserver.types import TensorData

    t = TensorData(root=np.array([1.5, np.nan], dtype=np.float32))
    # round-trip: what a JSON client parses back from the response
    assert t == TensorData(root=[1.5, None])
    assert t == [1.5, None]

    # finite values never equal None
    assert not (t == TensorData(root=[1.5, 2.5]))
    assert not (TensorData(root=np.array([1.5])) == TensorData(root=[1.5, None]))

    # list-to-list unchanged (raw NaN in lists keeps list semantics)
    assert not (TensorData(root=[1.5, float("nan")]) == TensorData(root=[1.5, None]))
    assert not (
        TensorData(root=[1.5, float("nan")]) == TensorData(root=[1.5, float("nan")])
    )

    # nested (2D) arrays map through the nesting
    t2 = TensorData(root=np.array([[1.5, np.nan]], dtype=np.float32))
    assert t2 == TensorData(root=[[1.5, None]])

    # complex NaN round-trips the same way
    tc = TensorData(root=np.array([complex(1.5, 2.5), complex(np.nan, 1)]))
    assert tc == TensorData(root=[complex(1.5, 2.5), None])


def test_tensor_data_equality_masked_roundtrip_with_parsed_form():
    """A masked array containing NaN-visible and masked entries equals
    its PARSED-BACK JSON form (where masked entries rendered as null):
    the mask comparison treats the list's None positions as the
    mask, then the full tolist (masked → None) matches the list."""
    from mlserver.types import TensorData

    m = TensorData(root=np.ma.masked_array([1.5, 2.5], mask=[False, True]))
    assert m == TensorData(root=[1.5, None])
    assert m == [1.5, None]

    # wrong visible value
    assert not (m == TensorData(root=[2.5, None]))
    # wrong mask position
    assert not (m == TensorData(root=[1.5, 2.5]))

    # both masked
    m2 = TensorData(root=np.ma.masked_array([1.5, 2.5], mask=[True, True]))
    assert m2 == TensorData(root=[None, None])


def test_tensor_data_equality_masked_visible_nan_roundtrip():
    """A masked array with a VISIBLE NaN and a masked entry emits
    [null, null] on the wire (both render as null), so its parsed-back
    form is [None, None] — and the parsed form cannot tell the two
    apart. Equality compares the list against the EMITTED form rather
    than the mask, so the round trip holds."""
    from mlserver.types import TensorData

    m = TensorData(root=np.ma.masked_array([np.nan, 1.5], mask=[False, True]))
    # the emitted wire form of [nan, masked] is [null, null]
    emitted = m.root.tolist()
    assert np.isnan(emitted[0]) and emitted[1] is None
    assert m == TensorData(root=[None, None])
    assert m == [None, None]

    # a visible NaN with NO masked entry still round-trips: the wire
    # form is [null, 1.5]
    m_nan_only = TensorData(root=np.ma.masked_array([np.nan, 1.5]))
    assert m_nan_only == TensorData(root=[None, 1.5])

    # the emitted form stays distinct from wrong values and positions
    assert not (m == TensorData(root=[1.5, None]))
    assert not (m == TensorData(root=[2.5, None]))
    assert not (m == TensorData(root=[None, 1.5]))

    # array peers keep the exact mask semantics (the mask is real
    # information between arrays, only the parsed form cannot see it)
    assert not (
        m == TensorData(root=np.ma.masked_array([np.nan, 1.5], mask=[True, False]))
    )


def test_tensor_data_equality_round_trips_its_own_flat_dump():
    """A multi-dimensional root dumps as a FLAT list (the V2 data
    array is flat; the shape field carries the dimensions), so the
    tensor must equal its own parsed dump — and the nested tolist
    form, which flattens to the same elements."""
    from mlserver.types import TensorData

    t = TensorData(root=np.array([[1.5, np.nan]], dtype=np.float32))
    dumped = t.model_dump()
    assert dumped == [1.5, None], dumped
    assert t == [1.5, None]  # the parsed dump
    assert t == [[1.5, None]]  # the nested tolist form
    # wrong values and positions stay distinct
    assert not (t == [1.5, 2.5])
    assert not (t == [None, 1.5])


def test_tensor_data_equality_masked_same_json_transitive():
    """Two masked roots that serialize identically compare equal —
    the comparison is transitive with the parsed form: [NaN, 1.5]
    with mask [False, True] and [1.5, NaN] with mask [True, False]
    both emit [null, null], both equal the parsed [None, None], and
    therefore equal each other. The mask alone never distinguishes
    what the wire cannot."""
    from mlserver.types import TensorData

    a = TensorData(root=np.ma.masked_array([np.nan, 1.5], mask=[False, True]))
    b = TensorData(root=np.ma.masked_array([1.5, np.nan], mask=[True, False]))
    parsed = TensorData(root=[None, None])
    assert a == parsed
    assert b == parsed
    assert a == b  # transitivity

    # DIFFERENT emitted forms still compare unequal
    c = TensorData(root=np.ma.masked_array([np.nan, 1.5], mask=[True, False]))
    # c emits [null, 1.5] — not [null, null]
    assert not (a == c)

    # a masked root against an unmasked array with the same emitted
    # form compares equal too (the unmasked NaN renders as null)
    d = TensorData(root=np.ma.masked_array([np.nan, 1.5], mask=[False, True]))
    plain = TensorData(root=np.array([np.nan, np.nan]))
    # d emits [null, null]; plain emits [null, null]
    assert d == plain


def test_tensor_data_equality_object_array_numpy_scalars_distinct():
    """A NumPy scalar stored in an object-dtype array converts to its
    Python value for the exact comparison: np.float64(2**53) must not
    compare equal to the distinct integer 2**53 + 1 (NumPy's ==
    promotion rounds the integer through float64 and masks the
    difference)."""
    from mlserver.types import TensorData

    a = TensorData(root=np.array([np.float64(2**53)], dtype=object))
    assert not (a == [2**53 + 1])
    assert a == [2**53]
    # the same guard applies between two object arrays
    b = TensorData(root=np.array([2**53 + 1], dtype=object))
    assert not (a == b)


def test_tensor_data_equality_rank_zero_and_masked_shapes():
    """Rank-zero object arrays compare as one-element tensors (a bare
    tolist scalar wraps), and masked ARRAY peers compare their SHAPE
    before the emitted form — (1, 2) and (2, 1) roots emit the same
    flat values but are different tensors. List peers (the parsed
    wire form, which carries no shape) stay shape-free."""
    from mlserver.types import TensorData

    # rank-zero object arrays
    assert TensorData(root=np.array(7, dtype=object)) == TensorData(
        root=np.array(7, dtype=object)
    )
    assert not (
        TensorData(root=np.array(7, dtype=object))
        == TensorData(root=np.array(8, dtype=object))
    )

    # masked shape strictness for array peers
    a = TensorData(root=np.ma.masked_array([[1.5, 2.5]], mask=[[False, True]]))
    b = TensorData(root=np.ma.masked_array([[1.5], [2.5]], mask=[[False], [True]]))
    assert not (a == b), "(1,2) and (2,1) must not compare equal"
    assert a == TensorData(root=np.ma.masked_array([[1.5, 2.5]], mask=[[False, True]]))
    # list peers stay shape-free (the parsed wire form)
    assert a == [1.5, None]


def test_tensor_data_equality_masked_object_numpy_scalars_distinct():
    """A NumPy scalar stored in an OBJECT-dtype masked array converts
    to its Python value on the emitted-form comparison: np.float64(2**53)
    must not compare equal to the distinct integer 2**53 + 1 (NumPy's
    == promotion rounds the integer through float64 and masks the
    difference). The unmasked object-dtype peer gets the same guard."""
    from mlserver.types import TensorData

    # The masked path
    obj_arr = np.array([np.float64(2**53)], dtype=object)
    masked = TensorData(root=np.ma.masked_array(obj_arr, mask=[False]))
    assert not (masked == TensorData(root=np.array([2**53 + 1], dtype=np.int64)))
    assert masked == [2**53]  # the exact value still matches

    # The unmasked object-dtype peer on the emitted path
    assert not (
        TensorData(root=obj_arr)
        == TensorData(root=np.array([2**53 + 1], dtype=np.int64))
    )
