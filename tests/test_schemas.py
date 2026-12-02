"""Tests for the request/response schemas (`ml_pipeline.session.schemas`)."""

import json
from datetime import UTC, datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ml_pipeline.api.schemas import SessionRequest
from ml_pipeline.core.types import Classification, Taxon, Taxonomy
from ml_pipeline.session.schemas import ClassifierCard, DetectorCard, SessionInfo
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


CARD_FIELDS = {
    "type": "SpeciesnetDetector",
    "info": {"name": "speciesnet-detector", "version": "v4.0.3b", "description": None},
    "source": "/etc/ml/detector.yaml",
    "conf_limit": 0.1,
    "weights": "kaggle:google/speciesnet/pyTorch/v4.0.3b/1",
    "card": "# speciesnet-detector\n",
}
DETECTOR_CARD = CARD_FIELDS | {
    "role": "detector",
    "labels": ["animal", "human", "vehicle"],
}
CLASSIFIER_CARD = CARD_FIELDS | {
    "type": "SpeciesnetClassifier",
    "role": "classifier",
    "num_classes": 2498,
}


def test_session_info_json_shape():
    """A session is described by its creation time and one card per model: the detector card
    carries the labels, the classifier card the number of classes, and neither the other's field."""
    info = SessionInfo(
        created_at=datetime(2026, 11, 18, 12, 0, tzinfo=UTC),
        models=[DetectorCard(**DETECTOR_CARD), ClassifierCard(**CLASSIFIER_CARD)],
    )

    serialised = json.loads(info.model_dump_json())

    assert list(serialised) == ["created_at", "models"]
    assert serialised["created_at"].startswith("2026-11-18T12:00:00")
    assert serialised["models"] == [DETECTOR_CARD, CLASSIFIER_CARD]


def test_session_info_parses_each_card_by_its_role():
    """Read back from JSON, each card becomes the card type its role names."""
    info = SessionInfo.model_validate(
        {
            "created_at": "2026-11-18T12:00:00Z",
            "models": [DETECTOR_CARD, CLASSIFIER_CARD],
        }
    )
    assert [type(card) for card in info.models] == [DetectorCard, ClassifierCard]


@pytest.mark.parametrize(
    "card",
    [
        CARD_FIELDS | {"role": "segmenter", "labels": ["animal"]},  # no such role
        CARD_FIELDS | {"role": "detector"},  # a detector card needs its labels
        CARD_FIELDS
        | {"role": "classifier"},  # a classifier card needs its number of classes
        DETECTOR_CARD | {"num_classes": 3},  # a detector card has no number of classes
        CLASSIFIER_CARD | {"labels": ["animal"]},  # a classifier card has no labels
        CLASSIFIER_CARD | {"role": "detector"},  # role and fields must match
    ],
    ids=[
        "unknown_role",
        "detector_without_labels",
        "classifier_without_count",
        "detector_with_count",
        "classifier_with_labels",
        "detector_role_with_classifier_fields",
    ],
)
def test_invalid_model_cards_are_rejected(card):
    """A card's role is one of the two pipeline roles, and it carries exactly that role's fields."""
    with pytest.raises(ValidationError):
        SessionInfo.model_validate(
            {"created_at": "2026-11-18T12:00:00Z", "models": [card]}
        )


@pytest.mark.parametrize(
    ("card_type", "card"),
    [
        (DetectorCard, DETECTOR_CARD | {"role": "classifier"}),
        (ClassifierCard, CLASSIFIER_CARD | {"role": "detector"}),
    ],
)
def test_model_card_role_is_fixed_by_its_type(card_type, card):
    """A detector card cannot claim the classifier role, nor the reverse."""
    with pytest.raises(ValidationError):
        card_type(**card)


def test_session_request_configs_are_optional_mappings():
    """Either role's config may be omitted; a given one must be a mapping."""
    assert SessionRequest().detector is None
    assert SessionRequest(classifier={"type": "OnnxClassifier"}).classifier == {
        "type": "OnnxClassifier"
    }
    with pytest.raises(ValidationError):
        SessionRequest(detector=["type", "OnnxDetector"])


@pytest.mark.parametrize("key", ["detectr", "Detector", "classifiers"])
def test_session_request_rejects_unknown_roles(key):
    """A misspelled role is an error, not silently ignored (which would rebuild it from env)."""
    with pytest.raises(ValidationError):
        SessionRequest(**{key: {"type": "OnnxDetector"}})
