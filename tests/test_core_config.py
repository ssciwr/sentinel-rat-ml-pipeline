"""Tests for the model config bases (`ml_pipeline.core.config`)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.core.config import (
    ClassifierConfig,
    DetectorConfig,
    InfoConfig,
    ModelConfig,
)

CONFIG_BASES = [ModelConfig, DetectorConfig, ClassifierConfig]
NON_EMPTY = st.text(min_size=1, max_size=8)


def _error_fields(error: ValidationError) -> set:
    """The field names (and nested keys) a validation error points at."""
    return {part for detail in error.errors() for part in detail["loc"]}


def _assert_rejected(config_class: type, field: str, **values) -> None:
    """Building the config from the values fails with an error pointing at `field`."""
    with pytest.raises(ValidationError) as raised:
        config_class(**values)
    assert field in _error_fields(raised.value)


# ------------------------------------------------------------------- ModelConfig


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@given(conf_limit=st.floats() | st.integers(-3, 3))
def test_conf_limit_accepts_exactly_the_numbers_in_the_unit_interval(
    config_class, conf_limit
):
    """Any float or int in [0, 1] is kept; everything else, including NaN, is rejected."""
    values = {"type": "Model", "conf_limit": conf_limit}
    if 0 <= conf_limit <= 1:
        assert config_class(**values).conf_limit == conf_limit
    else:
        _assert_rejected(config_class, "conf_limit", **values)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@pytest.mark.parametrize("conf_limit", ["0.5", "1", True, False, None, [0.5]])
def test_conf_limit_rejects_non_numbers(config_class, conf_limit):
    """Strings and bools are not coerced to numbers."""
    _assert_rejected(config_class, "conf_limit", type="Model", conf_limit=conf_limit)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
@pytest.mark.parametrize("key", ["type", "conf_limit"])
def test_model_config_requires_type_and_conf_limit(config_class, key):
    """Neither has a default."""
    values = {"type": "Model", "conf_limit": 0.5}
    del values[key]
    _assert_rejected(config_class, key, **values)


@pytest.mark.parametrize("config_class", CONFIG_BASES)
def test_model_config_rejects_unknown_keys(config_class):
    """A misspelled setting is an error, not silently ignored."""
    _assert_rejected(
        config_class, "conf_limt", type="Model", conf_limit=0.5, conf_limt=0.5
    )


# -------------------------------------------------------------------- InfoConfig


def test_info_config_needs_only_a_name():
    """Version and description are optional."""
    info = InfoConfig(name="tiny")
    assert (info.name, info.version, info.description) == ("tiny", None, None)


def test_info_config_requires_a_name():
    """A model without a name is rejected."""
    _assert_rejected(InfoConfig, "name", version="1")


def test_info_config_rejects_unknown_keys():
    """A misspelled info key is an error, not silently dropped."""
    _assert_rejected(InfoConfig, "verison", name="tiny", verison="1")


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
def test_label_map_rejects_other_shapes(label_map):
    """Only non-empty strings can be renamed, and only to non-empty strings."""
    _assert_rejected(
        DetectorConfig, "label_map", **_detector_values(label_map=label_map)
    )


def test_classifier_config_has_no_label_map():
    """Only detectors rename labels."""
    _assert_rejected(ClassifierConfig, "label_map", **_detector_values(label_map={}))
