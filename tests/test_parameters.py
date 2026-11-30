"""Test beam parameters."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyant

NUM = 100


@dataclass
class MockParam(pyant.types.Parameters):
    a: pyant.types.NDArray_N | float
    a_shape: ClassVar[None] = None
    b: pyant.types.NDArray_3xN | pyant.types.NDArray_3
    b_shape: ClassVar[tuple[int, ...]] = (3,)


def make_params(a_size=None, b_size=None):
    a = 0.5 if a_size is None else np.linspace(0, 1, a_size)
    b_shape = (3,) if b_size is None else (3, b_size)
    return MockParam(a=a, b=np.ones(b_shape))


def test_parameter_keys():
    assert make_params().keys == ["a", "b"]


@pytest.mark.parametrize("size", [None, NUM], ids=["scalar", "vector"])
def test_parameter_size(size):
    assert make_params(size, size).size() == size


@pytest.mark.parametrize(
    ("a_size", "b_size"),
    [(None, NUM), (NUM, None), (NUM + 1, NUM), (NUM, NUM + 1)],
    ids=["scalar-a", "scalar-b", "longer-a", "longer-b"],
)
def test_parameter_sample_axes_must_match(a_size, b_size):
    with pytest.raises(pyant.types.SizeError, match="all parameter shapes must line up"):
        make_params(a_size, b_size)


def test_replace_and_broadcast_then_persist(tmp_path):
    params = MockParam(a=0.5, b=np.array([1.0, 2.0, 3.0]))
    new_a = np.array([2.0, 4.0])
    batch = MockParam.replace_and_broadcast(params, {"a": new_a})
    expected = np.column_stack([params.b] * new_a.size)
    assert_allclose(batch.b, expected)

    updated_a = np.array([3.0, 5.0])
    batch = MockParam.replace_and_broadcast(batch, {"a": updated_a})
    path = tmp_path / "params.npz"
    batch.to_npz(path)
    loaded = MockParam.from_npz(path)
    assert loaded.size() == updated_a.size
    assert_allclose(loaded.a, updated_a)
    assert_allclose(loaded.b, expected)

    params.to_npz(path)
    loaded = MockParam.from_npz(path)
    assert loaded.size() is None
    assert_allclose(loaded.a, params.a)
    assert_allclose(loaded.b, params.b)


def test_replace_and_broadcast_requires_a_batch_axis():
    params = MockParam(a=0.5, b=np.array([1.0, 2.0, 3.0]))
    with pytest.raises(pyant.types.SizeError):
        MockParam.replace_and_broadcast(params, {"b": np.ones(3)})


def test_parameters_reject_nonarray_vector_fields():
    with pytest.raises(pyant.types.ParamError, match="b must be an array"):
        MockParam(a=0.5, b=1.0)
