"""Writers and editors of small ONNX bundles."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper


class OnnxBundles:
    """Writers and editors of small ONNX bundles generated locally."""

    @staticmethod
    def write_bundle(
        directory: Path,
        *,
        role: str,
        info: dict[str, str],
        classes: list[str] | list[dict[str, str]],
        nodes: list[onnx.NodeProto],
        initializers: list[onnx.TensorProto],
        output_shape: list[int | None],
        preprocessing: list[dict[str, Any]] | None = None,
        model_file: str = "model.onnx",
        input_shape: list[int | None] | None = None,
        box_coordinates: str = "relative",
    ) -> Path:
        """Create a test bundle with one real RGB input and one float32 output.

        Args:
            directory: Location for the graph, manifest, and model card.
            role: Detector or classifier.
            info: Public model metadata.
            classes: Index-ordered labels for detectors or taxonomy for classifiers.
            nodes: Nodes producing the graph's output from the `images` input.
            initializers: Graph constants referenced by the nodes.
            output_shape: Output tensor shape, with a null entry for each dynamic dimension.
            preprocessing: Optional replacement for the default RGB-to-tensor recipe.
            model_file: File name of the graph, as named by the manifest.
            input_shape: Optional replacement for the input shape [1, 3, 2, 2], with a null
                entry for each dynamic dimension. Needs a matching `preprocessing`.
            box_coordinates: Units of a detector's box corners; classifier manifests do not
                declare them.

        Returns:
            Directory containing the generated bundle.
        """
        directory.mkdir()
        if input_shape is None:
            input_shape = [1, 3, 2, 2]
        graph_input_shape = [
            f"input_dynamic_{axis}" if size is None else size
            for axis, size in enumerate(input_shape)
        ]
        graph_shape = [
            f"dynamic_{axis}" if size is None else size
            for axis, size in enumerate(output_shape)
        ]
        graph = helper.make_graph(
            nodes,
            role,
            [
                helper.make_tensor_value_info(
                    "images", TensorProto.FLOAT, graph_input_shape
                )
            ],
            [helper.make_tensor_value_info("output0", TensorProto.FLOAT, graph_shape)],
            initializers,
        )
        model = helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 18)]
        )
        onnx.checker.check_model(model)
        onnx.save_model(model, directory / model_file)

        if preprocessing is None:
            preprocessing = [
                {"name": "PILToTensor"},
                {"name": "ToDtype", "args": ["float32"], "kwargs": {"scale": True}},
                {
                    "name": "Resize",
                    "args": [[2, 2]],
                    "kwargs": {"interpolation": "nearest", "antialias": False},
                },
            ]
        output = {
            "name": "output0",
            "dtype": "float32",
            "shape": output_shape,
            "score_semantics": "probabilities",
        }
        if role == "detector":
            output["box_coordinates"] = box_coordinates
        manifest = {
            "schema_version": 1,
            "role": role,
            "info": info,
            "model_file": model_file,
            "opsets": {"ai.onnx": 18},
            "input": {"name": "images", "dtype": "float32", "shape": input_shape},
            "output": output,
            "classes": classes,
            "preprocessing": preprocessing,
        }
        (directory / "config.yaml").write_text(
            yaml.safe_dump(manifest), encoding="utf-8"
        )
        (directory / "README.md").write_text(
            "# Fixture model\n\nIntended for tests only.\n", encoding="utf-8"
        )
        return directory

    def write_constant_bundle(
        self, directory: Path, *, output: Any, **kwargs: Any
    ) -> Path:
        """Write a bundle whose graph returns the same output for every image.

        Args:
            directory: Target directory.
            output: Nested values including the leading batch axis.
            **kwargs: Model metadata and recipe passed to `write_bundle`.

        Returns:
            Directory containing the generated bundle.
        """
        value = np.asarray(output, dtype=np.float32)
        return self.write_bundle(
            directory,
            nodes=[helper.make_node("Identity", ["fixed_output"], ["output0"])],
            initializers=[numpy_helper.from_array(value, name="fixed_output")],
            output_shape=list(value.shape),
            **kwargs,
        )

    def write_colour_classifier(
        self, directory: Path, *, info: dict[str, str], classes: list[dict[str, str]]
    ) -> Path:
        """Create a classifier whose highest probability corresponds to the dominant RGB channel.

        Args:
            directory: Target directory.
            info: Public model metadata.
            classes: Three taxa assigned to red, green, and blue.

        Returns:
            Directory containing the generated bundle.
        """
        nodes = [
            helper.make_node(
                "ReduceMean", ["images", "spatial_axes"], ["mean_rgb"], keepdims=0
            ),
            helper.make_node("Mul", ["mean_rgb", "sharpness"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["output0"], axis=1),
        ]
        return self.write_bundle(
            directory,
            role="classifier",
            info=info,
            classes=classes,
            nodes=nodes,
            initializers=[
                helper.make_tensor("spatial_axes", TensorProto.INT64, [2], [2, 3]),
                helper.make_tensor("sharpness", TensorProto.FLOAT, [], [20.0]),
            ],
            output_shape=[1, 3],
        )

    @staticmethod
    def deployment(bundle: Path, role: str, conf_limit: float = 0.5) -> dict:
        """Select the ONNX backend and a local bundle directory.

        Args:
            bundle: Bundle directory.
            role: Detector or classifier.
            conf_limit: Confidence limit of the deployment.

        Returns:
            The deployment config mapping.
        """
        return {
            "type": f"Onnx{role.capitalize()}",
            "bundle_path": str(bundle),
            "conf_limit": conf_limit,
        }

    @staticmethod
    def edit_graph(bundle: Path, edit: Callable[[onnx.ModelProto], object]) -> None:
        """Change a fixture's graph in place, also into one the ONNX checker would reject.

        Args:
            bundle: Bundle directory.
            edit: Changes the loaded model.
        """
        manifest = yaml.safe_load((bundle / "config.yaml").read_text(encoding="utf-8"))
        path = bundle / manifest["model_file"]
        model = onnx.load(path)
        edit(model)
        # saving does not check the model
        onnx.save_model(model, path)

    @staticmethod
    def edit_manifest(bundle: Path, **updates) -> None:
        """Replace fields in a fixture's serving manifest.

        Args:
            bundle: Bundle directory.
            **updates: Manifest fields and their new values.
        """
        path = bundle / "config.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        path.write_text(yaml.safe_dump(data | updates), encoding="utf-8")
