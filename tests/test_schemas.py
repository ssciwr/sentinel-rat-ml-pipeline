"""Tests for the taxonomy schemas (`ml_pipeline.core.types`)."""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.core.types import Classification, Taxon, Taxonomy

BROWN_RAT = {
    "kingdom": "Animalia",
    "phylum": "Chordata",
    "class_name": "Mammalia",
    "order": "Rodentia",
    "family": "Muridae",
    "genus": "Rattus",
    "species": "norvegicus",
    "common_name": "brown rat",
}


def test_taxon_genus_is_optional():
    """Family/order-level classes (and labels without taxonomy) have no genus."""
    assert Taxon(family="Sciuridae", common_name="sciuridae family").genus is None
    assert Taxon(common_name="blank").model_dump(
        exclude={"common_name"}
    ) == dict.fromkeys(
        ["kingdom", "phylum", "class_name", "order", "family", "genus", "species"]
    )


def test_taxon_rejects_unknown_keys():
    """A misspelled taxonomy key in a config is an error, not silently dropped."""
    with pytest.raises(ValidationError):
        Taxon(genus="Rattus", specis="norvegicus")


def test_taxonomy_reads_config_entries():
    """A taxonomy is built from the list of mappings a config holds, in class order."""
    entries = [BROWN_RAT, {"common_name": "blank"}]
    assert Taxonomy.model_validate(entries).root == [Taxon(**e) for e in entries]


@pytest.mark.parametrize(
    "entries",
    [
        [],
        "Rattus",
        {"genus": "Rattus"},
        3,
        [{"genus": ["Rattus"]}],
        [{"genus": "Rattus", "specis": "norvegicus"}],
    ],
    ids=["empty", "string", "mapping", "scalar", "non_string_name", "misspelled_key"],
)
def test_taxonomy_rejects_empty_and_malformed_lists(entries):
    """A taxonomy is a non-empty list of valid taxa."""
    with pytest.raises(ValidationError):
        Taxonomy.model_validate(entries)


TAXON_FIELDS = list(BROWN_RAT)
# names containing text; leading or trailing whitespace around text is not part of the rules
NAMES = st.text(alphabet=st.characters(categories=["L"]), min_size=1, max_size=8)
# no text at all: empty or whitespace only
BLANKS = st.text(alphabet=" \t\n\r\f\v", max_size=6)
# any subset of the fields, each a name or None (the others are missing)
TAXON_VALUES = st.fixed_dictionaries(
    {}, optional=dict.fromkeys(TAXON_FIELDS, NAMES | st.none())
)
TAXON_TYPES = [
    pytest.param(Taxon, id="taxon"),
    pytest.param(
        lambda **fields: Classification(confidence=0.5, **fields), id="classification"
    ),
]


@pytest.mark.parametrize("build", TAXON_TYPES)
@settings(deadline=None)
@given(values=TAXON_VALUES, field=st.sampled_from(TAXON_FIELDS), blank=BLANKS)
def test_blank_string_in_any_taxon_field_is_rejected(build, values, field, blank):
    """An empty or whitespace-only string is an error naming its field, whatever the other fields hold;
    ValidationError is a ValueError."""
    with pytest.raises(ValueError) as raised:
        build(**values | {field: blank})

    assert isinstance(raised.value, ValidationError)
    assert (field,) in [error["loc"] for error in raised.value.errors()]


@pytest.mark.parametrize("build", TAXON_TYPES)
@settings(deadline=None)
@given(values=TAXON_VALUES)
def test_none_or_missing_taxon_fields_are_accepted(build, values):
    """Unknown ranks are None or absent; names are kept as given."""
    taxon = build(**values)

    assert {field: getattr(taxon, field) for field in TAXON_FIELDS} == dict.fromkeys(
        TAXON_FIELDS
    ) | values


def test_classification_json_is_unchanged_by_taxon_base():
    """Classification = Taxon + confidence; its serialised JSON keeps the README's keys,
    order and content."""
    classification = Classification(**Taxon(**BROWN_RAT).model_dump(), confidence=0.7)
    serialised = json.loads(classification.model_dump_json())
    assert list(serialised) == [*BROWN_RAT, "confidence"]
    assert serialised == BROWN_RAT | {"confidence": 0.7}


def test_classification_without_genus_serialises_null():
    """A family-level classification keeps every key; genus is null."""
    serialised = json.loads(
        Classification(family="Sciuridae", confidence=0.4).model_dump_json()
    )
    assert list(serialised) == [*BROWN_RAT, "confidence"]
    assert serialised["genus"] is None
