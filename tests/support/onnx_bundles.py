"""Writers and editors of small ONNX bundles."""

from pathlib import Path
from typing import Any

import onnx
import yaml
from onnx import TensorProto, helper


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

        Returns:
            Directory containing the generated bundle.
        """
        directory.mkdir()
        input_shape = [1, 3, 2, 2]
        graph_shape = [
            f"dynamic_{axis}" if size is None else size
            for axis, size in enumerate(output_shape)
        ]
        graph = helper.make_graph(
            nodes,
            role,
            [helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)],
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
        manifest = {
            "schema_version": 1,
            "role": role,
            "info": info,
            "model_file": model_file,
            "opsets": {"ai.onnx": 18},
            "input": {"name": "images", "dtype": "float32", "shape": input_shape},
            "output": {
                "name": "output0",
                "dtype": "float32",
                "shape": output_shape,
                "score_semantics": "probabilities",
            },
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
