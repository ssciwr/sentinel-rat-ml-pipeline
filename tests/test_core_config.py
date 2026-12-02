"""Tests for the model config bases and config files (`ml_pipeline.core.config`)."""

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    InfoConfig,
    ModelConfig,
    read_config,
)

CONFIG_BASES = [ModelConfig, DetectorConfig, ClassifierConfig]
NON_EMPTY = st.text(min_size=1, max_size=8)


@pytest.fixture(scope="session")
def assert_rejected(error_fields):
    """An assertion that a config is rejected; session scoped, so `@given` tests may use it."""

    def assert_rejected(config_class: type, field: str, **values) -> None:
        """Building the config from the values fails with an error pointing at `field`."""
        with pytest.raises(ValidationError) as raised:
            config_class(**values)
        assert field in error_fields(raised.value)

    return assert_rejected


# ------------------------------------------------------------------- ModelConfig


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@given(conf_limit=st.floats() | st.integers(-3, 3))
def test_conf_limit_accepts_exactly_the_numbers_in_the_unit_interval(
    config_class, conf_limit, assert_rejected
):
    """Any float or int in [0, 1] is kept; everything else, including NaN, is rejected."""
    values = {"type": "Model", "conf_limit": conf_limit}
    if 0 <= conf_limit <= 1:
        assert config_class(**values).conf_limit == conf_limit
    else:
        assert_rejected(config_class, "conf_limit", **values)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@pytest.mark.parametrize("conf_limit", ["0.5", "1", True, False, None, [0.5]])
def test_conf_limit_rejects_non_numbers(config_class, conf_limit, assert_rejected):
    """Strings and bools are not coerced to numbers."""
    assert_rejected(config_class, "conf_limit", type="Model", conf_limit=conf_limit)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@pytest.mark.parametrize("key", ["type", "conf_limit"])
def test_model_config_requires_type_and_conf_limit(config_class, key, assert_rejected):
    """Neither has a default."""
    values = {"type": "Model", "conf_limit": 0.5}
    del values[key]
    assert_rejected(config_class, key, **values)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
def test_model_config_rejects_unknown_keys(config_class, assert_rejected):
    """A misspelled setting is an error, not silently ignored."""
    assert_rejected(
        config_class, "conf_limt", type="Model", conf_limit=0.5, conf_limt=0.5
    )


# -------------------------------------------------------------------- InfoConfig


def test_info_config_needs_only_a_name():
    """Version and description are optional."""
    info = InfoConfig(name="tiny")
    assert (info.name, info.version, info.description) == ("tiny", None, None)


def test_info_config_requires_a_name(assert_rejected):
    """A model without a name is rejected."""
    assert_rejected(InfoConfig, "name", version="1")


def test_info_config_rejects_unknown_keys(assert_rejected):
    """A misspelled info key is an error, not silently dropped."""
    assert_rejected(InfoConfig, "verison", name="tiny", verison="1")


# --------------------------------------------------------------------- label_map


def _detector_values(**extra) -> dict:
    """The keys of a valid detector config, plus the given ones."""
    return {"type": "Model", "conf_limit": 0.5} | extra


@given(label_map=st.dictionaries(NON_EMPTY, NON_EMPTY, max_size=5))
def test_label_map_keeps_non_empty_strings(label_map):
    """Any mapping of non-empty strings to non-empty strings is kept as given."""
    assert (
        DetectorConfig(**_detector_values(label_map=label_map)).label_map == label_map
    )


@pytest.mark.parametrize(
    "extra", [{}, {"label_map": None}], ids=["missing", "bare_yaml_key"]
)
def test_label_map_defaults_to_no_renaming(extra):
    """A missing key and a bare YAML key both mean an empty map."""
    assert DetectorConfig(**_detector_values(**extra)).label_map == {}


@pytest.mark.parametrize(
    "label_map",
    [
        ["animal"],
        "animal",
        3,
        {"animal": 1},
        {1: "animal"},
        {"animal": None},
        {"animal": ""},
        {"": "animal"},
    ],
)
def test_label_map_rejects_other_shapes(label_map, assert_rejected):
    """Only non-empty strings can be renamed, and only to non-empty strings."""
    assert_rejected(
        DetectorConfig, "label_map", **_detector_values(label_map=label_map)
    )


def test_classifier_config_has_no_label_map(assert_rejected):
    """Only detectors rename labels."""
    assert_rejected(ClassifierConfig, "label_map", **_detector_values(label_map={}))


# ------------------------------------------------------------------------ config files


def test_read_config_returns_the_mapping(tmp_path, model_kit, onnx_bundles):
    """Read a YAML selector as its original mapping including type."""
    config = onnx_bundles.deployment(Path("bundle"), "classifier", 0.0)
    assert read_config(model_kit.write_config(tmp_path / "cls.yaml", config)) == config


@pytest.mark.parametrize("content", [["a", "b"], "just a string", 42])
def test_read_config_non_mapping_top_level_raises(tmp_path, content, model_kit):
    """A config file must contain a mapping at the top level."""
    with pytest.raises(TypeError):
        read_config(model_kit.write_config(tmp_path / "cls.yaml", content))
