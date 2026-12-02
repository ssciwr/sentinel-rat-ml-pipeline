"""Behavioural tests of the torchvision v2 pipelines (`ml_pipeline.core.transforms`)."""

import re

import numpy as np
import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st
from PIL import Image
from torchvision.transforms import v2

from ml_pipeline.core.transforms import build_pipeline, resolve_transform
from tests.support.property_settings import PROPERTY_SETTINGS

DETERMINISTIC_TRANSFORMS = [
    (
        "resize",
        {"size": [16, 16], "interpolation": "bilinear", "antialias": True},
        v2.Resize,
    ),
    ("center_crop", {"size": [10, 10]}, v2.CenterCrop),
    ("grayscale", {"num_output_channels": 3}, v2.Grayscale),
    ("random_horizontal_flip", {"p": 1.0}, v2.RandomHorizontalFlip),
    ("pad", {"padding": 2}, v2.Pad),
]


def _random_image(seed: int) -> Image.Image:
    """A reproducible random 24x20 RGB image."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(20, 24, 3), dtype=np.uint8))


def _public_transform_names() -> list[str]:
    """Names of the public, concrete `v2.Transform` subclasses of torchvision."""
    return sorted(
        name
        for name, obj in vars(v2).items()
        if not name.startswith("_")
        and isinstance(obj, type)
        and issubclass(obj, v2.Transform)
        and obj is not v2.Transform
    )


@st.composite
def respelled_transform_names(draw) -> tuple[str, str]:
    """A transform name and a respelling of it: any letter case, underscores after any
    character (a leading underscore would make the name private)."""
    name = draw(st.sampled_from(_public_transform_names()))
    spelling = "".join(
        draw(st.sampled_from([character.lower(), character.upper()]))
        + draw(st.sampled_from(["", "", "_", "__"]))
        for character in name
    )
    return name, spelling


@settings(deadline=None, max_examples=200)
@given(case=respelled_transform_names())
def test_any_respelling_resolves_to_the_transform(case):
    """Names are matched ignoring case and underscores."""
    name, spelling = case
    assert resolve_transform(spelling) is getattr(v2, name)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "no_such_transform",
        "collections.Counter",
        "functional",
        "query_size",
        "InterpolationMode",
        "_Resize",
        "_resize",
        "__init__",
        "Transform",
        "transform",
        "trans_form",
    ],
)
def test_names_of_no_usable_transform_raise(name):
    """Unknown and private names and the abstract base are refused by name."""
    message = re.escape(f"unknown torchvision v2 transform {name!r}")
    with pytest.raises(ValueError, match=message):
        resolve_transform(name)


@PROPERTY_SETTINGS
@example(order=DETERMINISTIC_TRANSFORMS, count=0, seed=0)
@given(
    order=st.permutations(DETERMINISTIC_TRANSFORMS),
    count=st.integers(min_value=0, max_value=len(DETERMINISTIC_TRANSFORMS)),
    seed=st.integers(min_value=0, max_value=2**16),
)
def test_steps_apply_in_order_and_no_steps_are_the_identity(order, count, seed):
    """The pipeline equals applying the v2 transforms by hand, one step after the other;
    without steps it is `v2.Identity()`."""
    chosen = order[:count]
    image = _random_image(seed)

    pipeline = build_pipeline((name, (), kwargs) for name, kwargs, _ in chosen)

    expected = image
    for _, kwargs, transform_class in chosen:
        expected = transform_class(**kwargs)(expected)
    assert np.array_equal(np.asarray(pipeline(image)), np.asarray(expected))
    if not chosen:
        assert isinstance(pipeline, v2.Identity)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (("Pad", (2,), {"fill": 7}), v2.Pad(2, fill=7)),
        (
            ("ToDtype", ("float32",), {"scale": True}),
            v2.ToDtype(torch.float32, scale=True),
        ),
        (
            ("to_dtype", (), {"dtype": "float64", "scale": True}),
            v2.ToDtype(torch.float64, scale=True),
        ),
        (
            ("Resize", ([5, 7], "NEAREST"), {"antialias": False}),
            v2.Resize(
                [5, 7], interpolation=v2.InterpolationMode.NEAREST, antialias=False
            ),
        ),
        (
            ("resize", (), {"size": [5, 7], "interpolation": "Bicubic"}),
            v2.Resize([5, 7], interpolation=v2.InterpolationMode.BICUBIC),
        ),
    ],
    ids=[
        "positional_and_keyword",
        "positional_dtype",
        "keyword_dtype",
        "positional_interpolation",
        "keyword_interpolation",
    ],
)
def test_arguments_are_passed_on_and_strings_decoded(step, expected):
    """Positional and keyword arguments reach the transform; `dtype` and `interpolation`
    strings stand for the torch dtype and the interpolation mode."""
    image = v2.PILToTensor()(_random_image(0))

    result = build_pipeline([step])(image)

    reference = expected(image)
    assert result.dtype == reference.dtype
    assert torch.equal(result, reference)


@pytest.mark.parametrize(
    "step",
    [
        ("Resize", (), {}),
        ("Resize", ([2, 2],), {"no_such_argument": 1}),
        ("Pad", (1, 0, "constant", "surplus"), {}),
        ("RandomHorizontalFlip", (), {"p": 2.0}),
        ("ToDtype", ("float33",), {}),
        ("ToDtype", (), {"dtype": "nn"}),
        ("Resize", ([2, 2], "cubicish"), {}),
        ("resize", (), {"size": [2, 2], "interpolation": "cubicish"}),
    ],
    ids=[
        "missing_argument",
        "unknown_argument",
        "surplus_argument",
        "invalid_value",
        "unknown_dtype",
        "no_dtype",
        "unknown_positional_interpolation",
        "unknown_keyword_interpolation",
    ],
)
def test_bad_arguments_raise_a_value_error_naming_the_transform(step):
    """Whatever is wrong with a step's arguments, the error is a ValueError naming it."""
    name = step[0]
    with pytest.raises(ValueError, match=f"(?i){name}"):
        build_pipeline([step])
