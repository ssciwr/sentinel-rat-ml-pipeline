"""torchvision v2 pipelines from data-only config values: the YOLO `preprocessing` node and the
ONNX manifest's preprocessing list share the name matching and the argument decoding."""

import inspect
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torchvision.transforms import v2


def resolve_transform(name: str) -> type[v2.Transform]:
    """Find a torchvision v2 transform by name.

    Names are matched case- and underscore-insensitively against the public, concrete
    `v2.Transform` subclasses, so `random_horizontal_flip` resolves to `RandomHorizontalFlip`
    and `pil_to_tensor` to `PILToTensor`.

    Args:
        name: The transform name as written in the config.

    Returns:
        The transform class.

    Raises:
        ValueError: The name starts with `_` or matches no such class.
    """
    # a leading underscore marks a private name; the normalisation below would hide it
    if not name.startswith("_"):
        transform_class = _available_transforms().get(_normalise_name(name))
        if transform_class is not None:
            return transform_class
    raise ValueError(f"unknown torchvision v2 transform {name!r}")


def build_pipeline(
    steps: Iterable[tuple[str, Sequence[Any], Mapping[str, Any]]],
) -> v2.Transform:
    """Compose a torchvision v2 pipeline from named steps.

    Arguments are data only: a `dtype` string names a torch dtype and an `interpolation` string
    an interpolation mode, whether given positionally or by name.

    Args:
        steps: `(name, args, kwargs)` per transform, in application order; see
            `resolve_transform` for the names.

    Returns:
        The composed transform, or `v2.Identity()` without steps.

    Raises:
        ValueError: A name is unknown, or a transform rejects its arguments.
    """
    transforms = [_build_step(name, args, kwargs) for name, args, kwargs in steps]
    if not transforms:
        # v2.Compose([]) raises, so no steps need their own explicit identity
        return v2.Identity()
    else:
        return v2.Compose(transforms)


def _build_step(
    name: str, args: Sequence[Any], kwargs: Mapping[str, Any]
) -> v2.Transform:
    """Construct one transform, decoding its string arguments."""
    transform_class = resolve_transform(name)
    try:
        # binding names the positional arguments, so they are decoded like keyword arguments
        arguments = inspect.signature(transform_class).bind(*args, **kwargs)
        for parameter, value in arguments.arguments.items():
            arguments.arguments[parameter] = _decode_argument(parameter, value)
        return transform_class(*arguments.args, **arguments.kwargs)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(
            f"invalid torchvision v2 transform {name!r}: {error}"
        ) from error


def _decode_argument(name: str, value: Any) -> Any:
    """Decode torch dtypes and interpolation enum members from YAML strings."""
    if name == "dtype" and isinstance(value, str):
        dtype = vars(torch).get(value)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"unknown torch dtype {value!r}")
        return dtype
    elif name == "interpolation" and isinstance(value, str):
        return v2.InterpolationMode(value.lower())
    else:
        return value


def _available_transforms() -> dict[str, type[v2.Transform]]:
    """Map normalised names to the public, concrete `v2.Transform` subclasses of torchvision."""
    return {
        _normalise_name(name): obj
        for name, obj in vars(v2).items()
        if not name.startswith("_")
        and inspect.isclass(obj)
        and issubclass(obj, v2.Transform)
        # the base class itself is not a usable transform
        and obj is not v2.Transform
        and not inspect.isabstract(obj)
    }


def _normalise_name(name: str) -> str:
    """Lower-case a transform name and drop underscores, for name matching."""
    return name.replace("_", "").lower()
