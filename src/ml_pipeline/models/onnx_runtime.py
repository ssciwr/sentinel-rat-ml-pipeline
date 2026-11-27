"""Compile an ONNX bundle's transforms and run its validated graph on CPU."""

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import onnx
import onnxruntime as ort
import torch
from google.protobuf.message import DecodeError, Message
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from torchvision.transforms import v2

from ml_pipeline.models.onnx_bundle import _Manifest, _TensorSpec, _TransformSpec


def _build_transform(spec: _TransformSpec) -> v2.Transform:
    """Resolve and construct a public torchvision v2 transform with data-only arguments."""
    candidate = vars(v2).get(spec.name) if spec.name.isidentifier() and not spec.name.startswith("_") else None
    if (
        not inspect.isclass(candidate)
        or not issubclass(candidate, v2.Transform)
        or candidate is v2.Transform
        or inspect.isabstract(candidate)
    ):
        raise ValueError(f"unknown torchvision v2 transform {spec.name!r}")

    try:
        arguments = inspect.signature(candidate).bind(*spec.args, **spec.kwargs)
        for name, value in arguments.arguments.items():
            arguments.arguments[name] = _decode_transform_arg(name, value)
        return candidate(*arguments.args, **arguments.kwargs)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"invalid torchvision v2 transform {spec.name!r}: {error}") from error


def _decode_transform_arg(name: str, value: Any) -> Any:
    """Decode torch dtypes and interpolation enum members from YAML strings."""
    if name == "dtype" and isinstance(value, str):
        dtype = vars(torch).get(value)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"unknown torch dtype {value!r}")
        return dtype
    if name == "interpolation" and isinstance(value, str):
        return v2.InterpolationMode(value.lower())
    return value


def _check_graph_contents(root: Message) -> None:
    """Check graph and every nested attribute for external tensors or custom operators."""
    pending = [root]
    while pending:
        message = pending.pop()
        if isinstance(message, onnx.TensorProto) and (
            message.data_location == onnx.TensorProto.EXTERNAL or message.external_data
        ):
            raise ValueError("external tensor data is not supported in ONNX bundles")
        if isinstance(message, onnx.NodeProto) and (message.domain not in ("", "ai.onnx") or message.overload):
            raise ValueError(f"custom ONNX operator {message.domain}:{message.op_type} is not supported")
        # TensorProto can also occur in sparse initializers, graph attributes, and subgraphs.
        for field, value in message.ListFields():
            if field.message_type is None:
                continue
            if field.is_repeated:
                pending.extend(value)
            else:
                pending.append(value)


def _check_graph(graph_bytes: bytes, opsets: dict[str, int]) -> None:
    """Parse without external files, and check the graph before passing it to the runtime."""
    try:
        model = onnx.load_model_from_string(graph_bytes)
    except DecodeError as error:
        raise ValueError(f"invalid ONNX graph: {error}") from error

    imported = {entry.domain or "ai.onnx": entry.version for entry in model.opset_import}
    if imported != opsets or len(imported) != len(model.opset_import):
        raise ValueError(f"ONNX graph opsets {imported} do not match manifest opsets {opsets}")
    if model.functions:
        raise ValueError("model-local ONNX functions are not supported in ONNX bundles")
    _check_graph_contents(model)

    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        raise ValueError(f"invalid ONNX graph: {error}") from error


def _matches_declared_shape(actual: Sequence[int | None], declared: Sequence[int | None]) -> bool:
    """Match a tensor's rank and fixed dimensions, allowing declared dynamic axes."""
    return len(actual) == len(declared) and all(
        expected is None or size == expected for size, expected in zip(actual, declared)
    )


def _check_tensor_metadata(kind: str, nodes: list[ort.NodeArg], spec: _TensorSpec) -> None:
    """Require a single graph tensor matching the declared name, dtype, and shape."""
    if len(nodes) != 1 or nodes[0].name != spec.name:
        raise ValueError(f"ONNX graph must have one {kind} tensor named {spec.name!r}")
    (node,) = nodes
    if node.type != "tensor(float)":
        raise ValueError(f"ONNX {kind} dtype {node.type!r} does not match manifest dtype {spec.dtype!r}")
    shape = [size if isinstance(size, int) else None for size in node.shape] if node.shape is not None else None
    # ORT may infer a narrower output shape than the graph declares for a dynamic axis.
    if kind == "output" and shape is not None:
        matches = _matches_declared_shape(shape, spec.shape)
    else:
        matches = shape == spec.shape
    if not matches:
        raise ValueError(f"ONNX {kind} shape {shape} does not match manifest shape {spec.shape}")


def _check_tensor_shape(kind: str, actual: tuple[int, ...], declared: list[int | None]) -> None:
    """Allow dynamic dimensions, while still requiring inference to use a single image."""
    if not _matches_declared_shape(actual, declared) or actual[0] != 1:
        raise ValueError(f"ONNX {kind} shape {actual} does not match manifest shape {declared} for a batch of one")


class OnnxRunner:
    """Prepare preprocessing and one CPU session for a model bundle.

    Args:
        graph_path: Local path to the graph from the bundle.
        manifest: The validated serving manifest.

    Raises:
        ValueError: The transform recipe, graph, or graph metadata is invalid.
    """

    def __init__(self, graph_path: Path, manifest: _Manifest):
        self.transform = v2.Compose([_build_transform(spec) for spec in manifest.preprocessing])
        graph_bytes = graph_path.read_bytes()
        _check_graph(graph_bytes, manifest.opsets)
        try:
            # Pass the validated bytes, so the runtime cannot open a different file or resolve sidecars.
            self._session = ort.InferenceSession(graph_bytes, providers=["CPUExecutionProvider"])
        except (
            ort_errors.Fail,
            ort_errors.InvalidArgument,
            ort_errors.InvalidGraph,
            ort_errors.InvalidProtobuf,
            ort_errors.NotImplemented,
            ort_errors.RuntimeException,
        ) as error:
            raise ValueError(f"ONNX Runtime cannot load {graph_path}: {error}") from error

        _check_tensor_metadata("input", self._session.get_inputs(), manifest.input)
        _check_tensor_metadata("output", self._session.get_outputs(), manifest.output)
        self._input = manifest.input
        self._output = manifest.output

    def run(self, image_tensor: Any) -> torch.Tensor:
        """Run one preprocessed image through the named graph tensors.

        Args:
            image_tensor: Preprocessing result, a float32 CPU tensor in CHW order.

        Returns:
            The graph output as a batched float32 CPU tensor.

        Raises:
            ValueError: A tensor has the wrong shape or dtype, or inference failed.
        """
        if not isinstance(image_tensor, torch.Tensor):
            raise ValueError("ONNX preprocessing must return a CHW tensor")
        if image_tensor.dtype != torch.float32 or image_tensor.device.type != "cpu":
            raise ValueError("ONNX preprocessing must return a float32 CPU tensor")
        batch = image_tensor.as_subclass(torch.Tensor).detach().unsqueeze(0).contiguous()
        _check_tensor_shape("input", tuple(batch.shape), self._input.shape)
        try:
            (result,) = self._session.run([self._output.name], {self._input.name: batch.numpy()})
        except (ort_errors.Fail, ort_errors.InvalidArgument, ort_errors.RuntimeException) as error:
            raise ValueError(f"ONNX inference failed: {error}") from error

        output = torch.from_numpy(result)
        _check_tensor_shape("output", tuple(output.shape), self._output.shape)
        return output
