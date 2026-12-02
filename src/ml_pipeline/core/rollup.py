"""Taxonomic rollup: when no single class is confident enough, sum probabilities per higher taxon.

A model that is unsure between similar species can leave each of them below the confidence limit
although it is confident about their genus (or family, ...). The probabilities of a classifier
sum to 1, so the sums per taxon of any level are compared with the same limit.
"""

from typing import NamedTuple

import torch

from ml_pipeline.core.types import Taxon, Taxonomy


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
        taxonomy: One taxonomy entry per class, in class order.
    """

    # Relative float tolerance of the limit check. The rounding error of a sum grows with the
    # number of summed probabilities, so a sum that equals the limit on paper must still pass.
    _CONF_LIMIT_TOLERANCE = 1e-6

    def __init__(self, taxonomy: Taxonomy):
        # Deepest first. There is no species level: the rollup is only needed when no single
        # class passes. The grouping is done once here, so applying it per image is cheap.
        self._levels = [
            self._build_level(taxonomy.root, depth)
            for depth in range(Taxonomy.RANKS.index("genus"), -1, -1)
        ]

    @classmethod
    def limit_threshold(cls, conf_limit: float) -> float:
        """The smallest probability sum that counts as reaching a confidence limit.

        Args:
            conf_limit: Minimum confidence of a reported taxon.

        Returns:
            `conf_limit * (1 - 1e-6)`: a float tolerance, so a sum equal to the limit on paper
            passes.
        """
        return conf_limit * (1 - cls._CONF_LIMIT_TOLERANCE)

    def apply(
        self, probabilities: torch.Tensor, conf_limit: float
    ) -> list[tuple[Taxon, float]]:
        """Roll one probability vector up to the deepest level with a confident enough taxon.

        Meant for vectors in which no single class reaches `limit_threshold(conf_limit)`.

        Args:
            probabilities: `[C]` CPU tensor with the probability of each class.
            conf_limit: Minimum summed probability of a reported taxon.

        Returns:
            `(taxon, summed probability)` of every node of that level with a sum >=
            `limit_threshold(conf_limit)` (so the reported float64 sum can lie slightly below
            `conf_limit`), largest sum first; equal sums are ordered by the nodes' lowest class
            index. A taxon has the ranks down to its level; all other fields are `None`. Empty if
            no level has such a node.
        """
        threshold = self.limit_threshold(conf_limit)
        for level in self._levels:
            nodes = level.passing_nodes(probabilities, threshold)
            if nodes:
                return nodes
        return []

    def _build_level(self, taxa: list[Taxon], depth: int) -> _Level:
        """Group the classes by their rank path down to `Taxonomy.RANKS[depth]`."""
        ranks = Taxonomy.RANKS[: depth + 1]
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
