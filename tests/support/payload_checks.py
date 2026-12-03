"""Assertions on what the models' `predict` returns."""

import pytest

from ml_pipeline.core.types import Classification, Taxon


class PayloadChecks:
    """Assertions on what the models' `predict` returns."""

    @staticmethod
    def reaching(
        classifications: list[Classification], conf_limit: float
    ) -> list[Classification]:
        """The classifications that reach conf_limit: probabilities are float sums, so they may
        lie up to one millionth (relative) below it."""
        return [c for c in classifications if c.confidence >= conf_limit * (1 - 1e-6)]

    def all_reach(
        self, classifications: list[Classification], conf_limit: float
    ) -> None:
        """Every classification reaches conf_limit (see `reaching`)."""
        assert self.reaching(classifications, conf_limit) == classifications

    @staticmethod
    def each_taxon_once(
        everything: list[Classification], taxa: list[Taxon], probabilities: list[float]
    ) -> None:
        """`everything` (a result at conf_limit 0) lists every distinct taxon of the outputs
        (`taxa` and `probabilities`, per output) exactly once, with the sum of its outputs'
        probabilities, descending; equal ones are in the order of their first outputs."""

        def identity(taxon: Taxon) -> tuple:
            return tuple(taxon.model_dump(exclude={"confidence"}).values())

        sums = {}  # in the order of the first outputs
        for taxon, probability in zip(taxa, probabilities, strict=True):
            sums[identity(taxon)] = sums.get(identity(taxon), 0.0) + probability
        reported = {identity(c): c.confidence for c in everything}
        assert len(everything) == len(sums)
        assert reported == pytest.approx(sums)
        # ordered by the reported values: sums that are equal on paper may differ by rounding.
        # sorted() is stable, so ties keep the order of the first outputs
        assert [identity(c) for c in everything] == sorted(
            sums, key=lambda taxon: -reported[taxon]
        )
