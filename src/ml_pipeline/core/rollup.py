"""Taxonomic rollup: when no single class is confident enough, sum probabilities per higher taxon.

A model that is unsure between similar species can leave each of them below the confidence limit
although it is confident about their genus (or family, ...). The probabilities of a classifier
sum to 1, so the sums per taxon of any level are compared with the same limit.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from ml_pipeline.core.types import Taxon


class _Level(NamedTuple):
    """The nodes of one taxonomy level and the classes that are summed into them."""

    members: torch.Tensor  # indices of the classes with a node at this level
    node_of_member: torch.Tensor  # the node index of each member
    taxa: list[
        Taxon
    ]  # the taxon of each node; nodes are ordered by their lowest class index

    def passing_nodes(
        self, probabilities: torch.Tensor, threshold: float
    ) -> list[tuple[Taxon, float]]:
        """The nodes whose summed probability (float64) is >= threshold, with that sum, descending.

        The threshold is `conf_limit` already lowered by the rollup's float tolerance, so a
        reported sum can lie slightly below `conf_limit`.
        """
        sums = probabilities.new_zeros(len(self.taxa), dtype=torch.float64)
        sums.index_add_(
            0, self.node_of_member, probabilities[self.members].to(torch.float64)
        )
        kept = torch.nonzero(sums >= threshold).flatten()
        # stable sort: equal sums keep the node order, i.e. that of the nodes' lowest class indices
        kept = kept[torch.argsort(sums[kept], descending=True, stable=True)]
        return [
            (self.taxa[node], total)
            for node, total in zip(kept.tolist(), sums[kept].tolist())
        ]


class TaxonomyRollup:
    """Sums class probabilities per taxon, level by level from genus up to kingdom.

    A node of a level is identified by its whole rank path down to that level, so equal names
    under different parents stay apart.

    Args:
        taxa: One taxonomy entry per class, in class order. The known ranks of an entry must be
            contiguous; ranks above the highest and below the deepest known one may be unknown.

    Raises:
        ValueError: An entry has a gap: an unknown rank between two known ranks.
    """

    # from the top level down; `common_name` is a label of a class, not a rank
    _RANKS = ("kingdom", "phylum", "class_name", "order", "family", "genus", "species")
    # Relative float tolerance of the limit check. The rounding error of a node sum grows with the
    # number of summed classes, so a sum that equals the limit on paper must still pass.
    _CONF_LIMIT_TOLERANCE = 1e-6

    def __init__(self, taxa: Sequence[Taxon]):
        self._check_gap_free(taxa)
        # Deepest first. There is no species level: the rollup is only needed when no single
        # class passes. The grouping is done once here, so applying it per image is cheap.
        self._levels = [
            self._build_level(taxa, depth)
            for depth in range(self._RANKS.index("genus"), -1, -1)
        ]

    def apply(
        self, probabilities: torch.Tensor, conf_limit: float
    ) -> list[tuple[Taxon, float]]:
        """Roll one probability vector up to the deepest level with a confident enough taxon.

        Meant for vectors in which no single class reaches `conf_limit`.

        Args:
            probabilities: `[C]` CPU tensor with the probability of each class.
            conf_limit: Minimum summed probability of a reported taxon.

        Returns:
            `(taxon, summed probability)` of every node of that level with a sum >=
            `conf_limit * (1 - 1e-6)` (a float tolerance, so a sum equal to the limit on paper
            passes; the reported float64 sum can lie up to that relative amount below
            `conf_limit`), largest sum first; equal sums are ordered by the nodes' lowest class index. A taxon
            has the ranks down to its level; all other fields are `None`. Empty if no level has
            such a node.
        """
        threshold = conf_limit * (1 - self._CONF_LIMIT_TOLERANCE)
        for level in self._levels:
            nodes = level.passing_nodes(probabilities, threshold)
            if nodes:
                return nodes
        return []

    def _check_gap_free(self, taxa: Sequence[Taxon]) -> None:
        """Raise ValueError for an entry with an unknown rank between two known ones: the node of
        such a class at the missing level would be undefined."""
        for index, taxon in enumerate(taxa):
            names = [getattr(taxon, rank) for rank in self._RANKS]
            known = [depth for depth, name in enumerate(names) if name is not None]
            # empty for a rankless entry, which is valid
            span = range(min(known, default=0), max(known, default=0))
            missing = [self._RANKS[depth] for depth in span if names[depth] is None]
            if missing:
                raise ValueError(
                    f"the taxonomy of class index {index} has a gap: {', '.join(missing)} unknown between known ranks"
                )

    def _build_level(self, taxa: Sequence[Taxon], depth: int) -> _Level:
        """Group the classes by their rank path down to `self._RANKS[depth]`."""
        ranks = self._RANKS[: depth + 1]
        nodes: dict[
            tuple[str | None, ...], int
        ] = {}  # rank path -> node index, in class order
        members, node_of_member = [], []
        for index, taxon in enumerate(taxa):
            path = tuple(getattr(taxon, rank) for rank in ranks)
            # Without gaps, an unknown rank at this level means that the class either ends above
            # it (it is alone in its node, and a single class never passes when the rollup is
            # needed) or has no known rank down to it (such a node is never reported).
            if path[-1] is not None:
                members.append(index)
                node_of_member.append(nodes.setdefault(path, len(nodes)))
        return _Level(
            members=torch.tensor(members, dtype=torch.long),
            node_of_member=torch.tensor(node_of_member, dtype=torch.long),
            taxa=[Taxon(**dict(zip(ranks, path))) for path in nodes],
        )
