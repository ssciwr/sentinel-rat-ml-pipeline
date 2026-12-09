"""Tests for the taxonomy schemas (`ml_pipeline.core.types`)."""

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.core.types import Classification, Taxon, Taxonomy
from tests.support.taxonomy import TaxonomyKit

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


@st.composite
def gapped_taxonomies(draw) -> tuple[list[Taxon], Taxon, int, list[str]]:
    """Gap-free taxonomy entries, one entry with a gap, the index to insert it at, and the
    ranks it lacks between its highest and deepest known rank, from the top down."""
    entries = draw(st.lists(TaxonomyKit.gap_free_taxa(), min_size=1, max_size=4))
    top = draw(st.integers(0, len(TaxonomyKit.RANKS) - 3))
    bottom = draw(st.integers(top + 2, len(TaxonomyKit.RANKS) - 1))
    missing = draw(
        st.sets(st.sampled_from(TaxonomyKit.RANKS[top + 1 : bottom]), min_size=1)
    )
    gapped = Taxon(
        **{
            rank: f"gapped {rank}"
            for rank in TaxonomyKit.RANKS[top : bottom + 1]
            if rank not in missing
        }
    )
    index = draw(st.integers(0, len(entries)))
    return entries, gapped, index, sorted(missing, key=TaxonomyKit.RANKS.index)


@settings(deadline=None, max_examples=100)
@given(case=gapped_taxonomies())
def test_only_taxonomies_with_a_gap_are_rejected(case):
    """Gap-free entries (including rankless ones and ones lacking top or bottom ranks) are
    accepted; adding an entry with a gap is rejected, naming its class index and the missing
    ranks."""
    entries, gapped, index, missing = case
    assert Taxonomy(entries).root == entries

    message = f"class index {index} has a gap: {', '.join(missing)} unknown"
    with pytest.raises(ValidationError, match=message):
        Taxonomy(entries[:index] + [gapped] + entries[index:])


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
