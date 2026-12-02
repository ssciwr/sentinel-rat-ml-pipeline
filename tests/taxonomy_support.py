"""Hypothesis strategies for taxonomies, shared by the rollup and classifier property tests.

Probabilities are drawn as integer class weights and limits are set half a weight step between
two integers, so no comparison with `conf_limit` depends on float32 rounding.
"""

import torch
from hypothesis import strategies as st

from ml_pipeline.schemas.analysis import Taxon

# from the top level down
RANKS = ("kingdom", "phylum", "class_name", "order", "family", "genus", "species")


@st.composite
def gap_free_taxa(draw) -> Taxon:
    """A taxon whose known ranks are contiguous (possibly none). All lineages follow one trunk and
    leave it at any rank for one of two side branches, so classes drawn together often share
    nodes, with any level as the first one they share."""
    fork = draw(st.integers(0, len(RANKS)))
    branch = draw(st.sampled_from("ab"))
    names = [
        rank if index < fork else f"{rank} {branch}" for index, rank in enumerate(RANKS)
    ]
    top = draw(st.just(0) | st.integers(0, len(RANKS)))
    bottom = draw(st.just(len(RANKS)) | st.integers(top, len(RANKS)))
    common_name = draw(st.none() | st.just("common"))
    return Taxon(
        **dict(zip(RANKS[top:bottom], names[top:bottom])), common_name=common_name
    )


@st.composite
def weighted_taxa(draw) -> tuple[list[Taxon], list[int]]:
    """Gap-free taxa of a classifier (at least two classes) and a positive integer weight each."""
    classes = draw(
        st.lists(st.tuples(gap_free_taxa(), st.integers(1, 20)), min_size=2, max_size=8)
    )
    return [taxon for taxon, _ in classes], [weight for _, weight in classes]


def probability_vector(weights: list[int]) -> torch.Tensor:
    """The float32 probabilities proportional to the weights."""
    return torch.tensor(weights, dtype=torch.float32) / sum(weights)


def deepest_rank(taxon: Taxon) -> int:
    """Index in `RANKS` of a taxon's deepest known rank; raises ValueError for a rankless taxon."""
    return max(
        index for index, rank in enumerate(RANKS) if getattr(taxon, rank) is not None
    )
