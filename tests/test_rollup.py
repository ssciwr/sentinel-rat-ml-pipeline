"""Tests for the taxonomic rollup (`ml_pipeline.models.rollup`).

The classifier calls the rollup only when no single class passes `conf_limit`, so the tests
apply it only to such probability vectors.
"""

import re
from collections import Counter

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from ml_pipeline.models.rollup import TaxonomyRollup
from ml_pipeline.schemas.analysis import Taxon
from tests.taxonomy_support import (
    RANKS,
    deepest_rank,
    gap_free_taxa,
    probability_vector,
    weighted_taxa,
)

PROPERTY_SETTINGS = settings(deadline=None, max_examples=100)
GENUS = RANKS.index("genus")

BIRDS = {"kingdom": "Animalia", "phylum": "Chordata", "class_name": "Aves"}
PHASIANIDAE = BIRDS | {"order": "Galliformes", "family": "Phasianidae"}
ACCIPITRIDAE = BIRDS | {"order": "Accipitriformes", "family": "Accipitridae"}
PAVO = PHASIANIDAE | {"genus": "Pavo"}
BUTEO = ACCIPITRIDAE | {"genus": "Buteo"}
MILVUS = ACCIPITRIDAE | {"genus": "Milvus"}

MAMMALS = {"kingdom": "Animalia", "phylum": "Chordata", "class_name": "Mammalia"}
RODENTS = MAMMALS | {"order": "Rodentia"}
MURIDAE = RODENTS | {"family": "Muridae"}
SCIURIDAE = RODENTS | {"family": "Sciuridae"}
RATTUS = MURIDAE | {"genus": "Rattus"}


def _species(genus: dict, name: str) -> dict:
    """A species of a genus, with a common name."""
    return genus | {"species": name, "common_name": f"common {name}"}


def _roll_up(
    taxa: list[dict], probabilities: list[float], conf_limit: float
) -> list[tuple[Taxon, float]]:
    """Apply the rollup of a taxonomy to one probability vector."""
    return TaxonomyRollup([Taxon(**taxon) for taxon in taxa]).apply(
        torch.tensor(probabilities), conf_limit
    )


def _assert_rolled_up(
    result: list[tuple[Taxon, float]], expected: list[tuple[dict, float]]
) -> None:
    """The result holds exactly the expected taxa (all other fields None), in order, with their sums."""
    assert [taxon for taxon, _ in result] == [Taxon(**ranks) for ranks, _ in expected]
    assert [confidence for _, confidence in result] == pytest.approx(
        [confidence for _, confidence in expected]
    )


def test_species_of_one_genus_roll_up_to_the_genus():
    """The genus is reported with the ranks down to it, no species or common name, and the sum."""
    taxa = [
        _species(PAVO, "cristatus"),
        _species(PAVO, "muticus"),
        _species(BUTEO, "buteo"),
    ]

    result = _roll_up(taxa, [0.35, 0.3, 0.35], conf_limit=0.5)

    _assert_rolled_up(result, [(PAVO, 0.65)])


def test_all_passing_nodes_are_reported_by_descending_sum():
    """Every genus that passes is reported, largest sum first; equal sums keep class-index order."""
    taxa = [
        _species(genus, name)
        for genus in (PAVO, BUTEO, MILVUS)
        for name in ("first", "second")
    ]

    result = _roll_up(taxa, [0.15, 0.15, 0.2, 0.2, 0.15, 0.15], conf_limit=0.25)

    _assert_rolled_up(result, [(BUTEO, 0.4), (PAVO, 0.3), (MILVUS, 0.3)])


def test_rollup_goes_up_until_a_level_passes_and_stops_there():
    """No genus passes but a family does: only the family is reported, not the passing order above."""
    taxa = [
        _species(RATTUS, "norvegicus"),
        _species(RATTUS, "rattus"),
        _species(MURIDAE | {"genus": "Mus"}, "musculus"),
        _species(SCIURIDAE | {"genus": "Sciurus"}, "vulgaris"),
    ]

    result = _roll_up(taxa, [0.2, 0.2, 0.2, 0.4], conf_limit=0.5)

    _assert_rolled_up(result, [(MURIDAE, 0.6)])


@pytest.mark.parametrize(
    "taxa",
    [
        [
            {"kingdom": kingdom, "phylum": phylum}
            for kingdom in ("Animalia", "Plantae")
            for phylum in ("a", "b")
        ],
        # without kingdom and phylum (SpeciesNet) there is no node above class_name to report
        [
            {"class_name": class_name, "order": order}
            for class_name in ("mammalia", "aves")
            for order in ("a", "b")
        ],
    ],
    ids=["two_kingdoms", "unknown_top_ranks"],
)
def test_nothing_passing_at_any_level_gives_an_empty_result(taxa):
    """If no node with a known rank passes, nothing is reported."""
    assert _roll_up(taxa, [0.25] * 4, conf_limit=0.6) == []


@pytest.mark.parametrize(
    ("conf_limit", "expected"),
    [(0.35, [(RATTUS, 0.4)]), (0.5, [])],
    ids=["passing", "failing"],
)
def test_rankless_classes_are_not_summed_into_any_node(conf_limit, expected):
    """Classes without any rank add to no node, neither a ranked one nor one of their own."""
    taxa = [
        {"common_name": "blank"},
        {"common_name": "blank"},
        _species(RATTUS, "norvegicus"),
        _species(RATTUS, "rattus"),
    ]

    result = _roll_up(taxa, [0.3, 0.3, 0.2, 0.2], conf_limit=conf_limit)

    _assert_rolled_up(result, expected)


@pytest.mark.parametrize(
    ("taxa", "probabilities", "conf_limit", "expected"),
    [
        (
            [
                MURIDAE,
                _species(RATTUS, "norvegicus"),
                _species(RATTUS, "rattus"),
                SCIURIDAE,
            ],
            [0.25, 0.2, 0.15, 0.4],
            0.5,
            [(MURIDAE, 0.6)],
        ),
        # two family-level classes of one family (as SpeciesNet has) are not summed at genus level
        (
            [
                SCIURIDAE,
                SCIURIDAE,
                _species(PAVO, "cristatus"),
                _species(PAVO, "muticus"),
            ],
            [0.22, 0.22, 0.28, 0.28],
            0.4,
            [(PAVO, 0.56)],
        ),
    ],
    ids=["summed_at_family_level", "not_summed_below_family_level"],
)
def test_family_level_class_is_summed_from_the_family_level_upward(
    taxa, probabilities, conf_limit, expected
):
    """A class that ends above a level keeps a node of its own there and joins its relatives
    from its own level on."""
    _assert_rolled_up(_roll_up(taxa, probabilities, conf_limit), expected)


def test_same_genus_name_in_different_families_does_not_merge():
    """Nodes are identified by their whole rank path, so the homonyms only meet at the order."""
    taxa = [
        _species(MURIDAE | {"genus": "Homonymus"}, "first"),
        _species(SCIURIDAE | {"genus": "Homonymus"}, "second"),
        _species(PAVO, "cristatus"),
        _species(BUTEO, "buteo"),
    ]

    result = _roll_up(taxa, [0.3, 0.3, 0.2, 0.2], conf_limit=0.5)

    _assert_rolled_up(result, [(RODENTS, 0.6)])


@st.composite
def passing_level_cases(draw) -> tuple[int, int, list[Taxon], list[int]]:
    """Taxonomies in which every node of one drawn level (genus or higher) passes the weight
    19.5, and nothing deeper does.

    Each node of that level has 2 to 4 classes of weight 10-19 that differ from the next rank
    down, so single classes (and every deeper node) stay below the limit while each node
    reaches at least 20. Rankless classes are mixed in, in any class order.

    Returns:
        The level, its number of nodes, the taxa and their weights.
    """
    level = draw(st.integers(0, GENUS))
    nodes = draw(
        st.lists(
            st.lists(st.integers(10, 19), min_size=2, max_size=4),
            min_size=1,
            max_size=4,
        )
    )
    classes = [
        (
            Taxon(
                **{
                    rank: f"n{node}" if i <= level else f"n{node}c{child}"
                    for i, rank in enumerate(RANKS)
                }
            ),
            weight,
        )
        for node, weights in enumerate(nodes)
        for child, weight in enumerate(weights)
    ]
    classes += [
        (Taxon(common_name="blank"), weight)
        for weight in draw(st.lists(st.integers(1, 19), max_size=2))
    ]
    taxa, weights = zip(*draw(st.permutations(classes)))
    return level, len(nodes), list(taxa), list(weights)


@PROPERTY_SETTINGS
@given(case=passing_level_cases())
def test_node_sums_of_a_level_add_up_to_the_ranked_probability(case):
    """At any level, the sums of its nodes add up to the total probability of the ranked classes."""
    level, node_count, taxa, weights = case
    total = sum(weights)
    ranked = sum(
        weight for taxon, weight in zip(taxa, weights) if taxon.common_name != "blank"
    )

    result = TaxonomyRollup(taxa).apply(probability_vector(weights), 19.5 / total)

    assert len(result) == node_count
    assert {deepest_rank(taxon) for taxon, _ in result} == {level}
    assert sum(confidence for _, confidence in result) == pytest.approx(ranked / total)


def _node_weights(taxa: list[Taxon], weights: list[int], level: int) -> Counter:
    """Reference sums of the nodes of one level that can pass when no single class does, keyed
    by the field values of the node's taxon.

    These are the nodes of the (gap-free) classes whose rank at the level is known; the other
    classes end above the level (alone in their node) or have no rank down to it.
    """
    sums = Counter()
    for taxon, weight in zip(taxa, weights):
        path = [getattr(taxon, rank) for rank in RANKS[: level + 1]]
        if path[level] is not None:
            sums[tuple(path) + (None,) * (len(Taxon.model_fields) - len(path))] += (
                weight
            )
    return sums


@PROPERTY_SETTINGS
@given(case=weighted_taxa(), data=st.data())
def test_the_deepest_level_with_a_passing_node_is_reported(case, data):
    """The result is exactly the passing nodes of the deepest level, from genus upward, that
    has any; it is empty if no level has one."""
    taxa, weights = case
    total = sum(weights)
    # at least the largest weight, so no single class passes
    limit = data.draw(st.integers(max(weights), total - 1), label="limit weight")

    result = TaxonomyRollup(taxa).apply(
        probability_vector(weights), (limit + 0.5) / total
    )

    expected = {}
    for level in range(GENUS, -1, -1):
        sums = _node_weights(taxa, weights, level)
        expected = {
            node: weight / total for node, weight in sums.items() if weight > limit
        }
        if expected:
            break
    assert len(result) == len(expected)
    assert {
        tuple(taxon.model_dump().values()): confidence for taxon, confidence in result
    } == pytest.approx(expected)
    confidences = [confidence for _, confidence in result]
    assert confidences == sorted(confidences, reverse=True)


@st.composite
def gapped_taxonomies(draw) -> tuple[list[Taxon], Taxon, int, set[str]]:
    """Gap-free taxonomy entries, one entry with a gap, the index to insert it at, and the
    ranks it lacks between its highest and deepest known rank."""
    entries = draw(st.lists(gap_free_taxa(), min_size=1, max_size=4))
    top = draw(st.integers(0, len(RANKS) - 3))
    bottom = draw(st.integers(top + 2, len(RANKS) - 1))
    missing = draw(st.sets(st.sampled_from(RANKS[top + 1 : bottom]), min_size=1))
    gapped = Taxon(
        **{
            rank: f"gapped {rank}"
            for rank in RANKS[top : bottom + 1]
            if rank not in missing
        }
    )
    return entries, gapped, draw(st.integers(0, len(entries))), missing


@PROPERTY_SETTINGS
@given(case=gapped_taxonomies())
def test_only_taxonomies_with_a_gap_are_rejected(case):
    """Gap-free entries (including rankless ones and ones lacking top or bottom ranks) are
    accepted; adding an entry with a gap is a ValueError naming its class index and a missing rank."""
    entries, gapped, index, missing = case
    TaxonomyRollup(entries)

    with pytest.raises(ValueError) as raised:
        TaxonomyRollup(entries[:index] + [gapped] + entries[index:])

    message = str(raised.value)
    assert re.search(rf"\b{index}\b", message)
    assert any(re.search(rf"\b{rank}\b", message) for rank in missing)


def _node_beside_rankless_class(
    weights: list[int], rankless_weight: int
) -> tuple[list[dict], torch.Tensor, float]:
    """Species of one genus plus one rankless class, with float32 probabilities proportional to
    the weights. The genus is the only node at any level, so its sum is that of its species.

    Returns:
        The taxa, the probabilities and the genus' sum on paper, which is also the limit.
    """
    taxa = [_species(PAVO, f"species {index}") for index in range(len(weights))] + [
        {"common_name": "blank"}
    ]
    probabilities = probability_vector([*weights, rankless_weight])
    return taxa, probabilities, sum(weights) / (sum(weights) + rankless_weight)


@st.composite
def exact_sum_cases(draw) -> tuple[list[int], int]:
    """Species weights of one genus (2 to thousands of classes) and a smaller rankless weight, so
    that no single class reaches the genus' sum."""
    # a short pattern repeated, to reach thousands of classes without thousands of draws
    pattern = draw(st.lists(st.integers(1, 20), min_size=2, max_size=40))
    weights = pattern * draw(st.integers(1, 100))
    return weights, draw(st.integers(1, sum(weights) - 1))


@PROPERTY_SETTINGS
@given(case=exact_sum_cases())
def test_node_summing_to_the_limit_on_paper_is_reported(case):
    """Float32 rounding must not push a sum that equals `conf_limit` exactly below it, whatever
    the number of summed classes."""
    weights, rankless_weight = case
    taxa, probabilities, limit = _node_beside_rankless_class(weights, rankless_weight)
    assert probabilities.max() < limit

    result = TaxonomyRollup([Taxon(**taxon) for taxon in taxa]).apply(
        probabilities, limit
    )

    _assert_rolled_up(result, [(PAVO, limit)])


@pytest.mark.parametrize("class_count", [2, 1000])
def test_node_clearly_below_the_limit_is_not_reported(class_count):
    """A sum below the limit by 1e-5 (relative) is too far off to be rounding."""
    taxa, probabilities, node_sum = _node_beside_rankless_class(
        [1] * class_count, rankless_weight=1
    )

    result = TaxonomyRollup([Taxon(**taxon) for taxon in taxa]).apply(
        probabilities, node_sum * (1 + 1e-5)
    )

    assert result == []
