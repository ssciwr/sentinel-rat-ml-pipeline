"""Tests of the model registry (`ml_pipeline.registry`), of what its backends import and of the
config validation they share.

Which libraries get imported is checked in a fresh interpreter, where nothing else has imported
them: the SDKs are heavy, so a deployment must load only the libraries of the backends it runs.
"""

import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from ml_pipeline.core.classifier import Classifier
from ml_pipeline.core.config import ClassifierConfig, DetectorConfig
from ml_pipeline.core.detector import Detector
from ml_pipeline.registry import ModelRegistry

BACKEND_LIBRARIES = ("speciesnet",)
INFO = {"name": "tiny-model"}
DESCRIBED = {"info": INFO, "conf_limit": 0.25}

# type name, role, and the other keys of a minimal valid config
MODEL_TYPES = [
    ("SpeciesnetDetector", Detector, DESCRIBED),
    ("SpeciesnetClassifier", Classifier, DESCRIBED),
]
TYPE_NAMES = [name for name, _, _ in MODEL_TYPES]


def _minimal_config(model_type: str) -> dict:
    """A new valid config of a type, with only the keys of its `MODEL_TYPES` entry."""
    values = {name: values for name, _, values in MODEL_TYPES}[model_type]
    return {"type": model_type} | values


@pytest.mark.parametrize(("name", "role", "values"), MODEL_TYPES, ids=TYPE_NAMES)
def test_every_type_looks_up_its_role_and_class(name, role, values):
    """A type names its role and a class of that role, whose `Config` is that type's."""
    config = {"type": name} | values

    model_type = ModelRegistry.lookup(config)
    model_class = model_type.load()

    assert model_type.role is role
    assert issubclass(model_class, role)
    assert model_class.__name__ == name
    assert get_args(model_class.Config.model_fields["type"].annotation) == (name,)
    assert model_class.Config.model_validate(config).type == name


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"type": None},
        {"type": "ResNet"},
        {"type": "speciesnetclassifier"},
        {"type": "ModelBase"},
        {"type": 3},
    ],
)
def test_missing_or_unknown_type_raises_listing_the_known_types(config):
    """Type must name one of the models exactly; the error lists them and the given value."""
    with pytest.raises(ValueError) as raised:
        ModelRegistry.lookup(config)
    message = str(raised.value)
    for name in TYPE_NAMES:
        assert name in message
    assert repr(config.get("type")) in message


@pytest.mark.parametrize(
    "config", [["type", "SpeciesnetClassifier"], "SpeciesnetClassifier", None]
)
def test_looking_up_a_non_mapping_raises(config):
    """A config must be a mapping."""
    with pytest.raises(TypeError):
        ModelRegistry.lookup(config)


def _assert_runs_without_importing(
    script: str, libraries: tuple[str, ...], cwd: Path, *args: object
) -> None:
    """Run a script in a fresh interpreter and require it to succeed without having imported
    any of the libraries.

    Args:
        script: Python source; `sys` is already imported.
        libraries: Top-level module names that must not be imported.
        cwd: Working directory of the interpreter.
        *args: Command line arguments of the script.
    """
    source = (
        "import sys\n"
        f"{script}"
        f"loaded = sorted(set({list(libraries)!r}) & set(sys.modules))\n"
        "assert not loaded, f'imported {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source, *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_looking_up_types_imports_no_backend_library(tmp_path):
    """Looking a type up does not load its backend."""
    script = (
        "from ml_pipeline.registry import ModelRegistry\n"
        f"for name in {TYPE_NAMES!r}:\n"
        '    ModelRegistry.lookup({"type": name})\n'
    )
    _assert_runs_without_importing(script, BACKEND_LIBRARIES, tmp_path)


def test_swapped_configs_are_rejected_without_importing_any_backend_library(tmp_path):
    """The role is known from the type alone, so a swapped session fails before any backend
    is loaded."""
    paths = [tmp_path / "classifier.yaml", tmp_path / "detector.yaml"]
    for path, name in zip(paths, ["SpeciesnetClassifier", "SpeciesnetDetector"]):
        path.write_text(f"type: {name}\n", encoding="utf-8")
    script = (
        "from ml_pipeline.registry import ModelRegistry\n"
        "from ml_pipeline.session.session import ConfigSource, Session\n"
        "try:\n"
        "    Session.build(\n"
        "        ConfigSource.from_file(sys.argv[1]),\n"
        "        ConfigSource.from_file(sys.argv[2]),\n"
        "        ModelRegistry.lookup,\n"
        "    )\n"
        "except TypeError as error:\n"
        '    assert "SpeciesnetClassifier" in str(error), error\n'
        "else:\n"
        '    raise AssertionError("swapped configs were accepted")\n'
    )
    _assert_runs_without_importing(script, BACKEND_LIBRARIES, tmp_path, *paths)


# ---------------------------------------------------- config validation (all backends)


@pytest.mark.parametrize(
    ("model_type", "base"),
    [
        ("SpeciesnetDetector", DetectorConfig),
        ("SpeciesnetClassifier", ClassifierConfig),
    ],
)
def test_config_validation_returns_a_config_of_the_models_role(
    model_type, base, model_kit
):
    """The parsed config keeps its `type` and tells whether it describes a detector or a
    classifier, without loading anything."""
    config = model_kit.parse(_minimal_config(model_type))
    assert isinstance(config, base)
    assert config.type == model_type


@pytest.mark.parametrize(
    ("model_type", "key"),
    [
        ("SpeciesnetDetector", "info"),
        ("SpeciesnetDetector", "conf_limit"),
        ("SpeciesnetClassifier", "info"),
        ("SpeciesnetClassifier", "conf_limit"),
    ],
)
def test_config_validation_missing_required_key_raises(
    model_type, key, model_kit, error_fields
):
    """Every backend names a required key that is missing."""
    config = _minimal_config(model_type)
    del config[key]
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert key in error_fields(raised.value)


@pytest.mark.parametrize(
    ("model_type", "key"),
    [
        ("SpeciesnetDetector", "classes"),
        ("SpeciesnetClassifier", "label_map"),
    ],
)
def test_config_validation_unknown_key_raises(model_type, key, model_kit, error_fields):
    """Unknown and other roles' settings are errors that name the key."""
    config = _minimal_config(model_type) | {key: 1}
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert key in error_fields(raised.value)


@pytest.mark.parametrize(
    "extra", [{}, {"label_map": None}], ids=["missing", "bare_yaml_key"]
)
@pytest.mark.parametrize("model_type", ["SpeciesnetDetector"])
def test_config_validation_detector_without_label_map_renames_nothing(
    model_type, extra, model_kit
):
    """A missing and a bare `label_map:` key mean an empty map for every detector backend."""
    config = _minimal_config(model_type)
    config.pop("label_map", None)
    assert model_kit.parse(config | extra).label_map == {}


@pytest.mark.parametrize("model_type", TYPE_NAMES)
def test_config_validation_unknown_info_key_raises(model_type, model_kit, error_fields):
    """A misspelled key inside `info` is an error that names the key."""
    config = _minimal_config(model_type) | {"info": INFO | {"verison": "1"}}
    with pytest.raises(ValidationError) as raised:
        model_kit.parse(config)
    assert "verison" in error_fields(raised.value)
