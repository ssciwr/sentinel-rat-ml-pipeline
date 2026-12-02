"""Assertions on what the models' `predict` returns."""

import pytest

from ml_pipeline.core.types import BoundingBox, Classification, Detection, Taxon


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

    def classifier_payload(
        self,
        classifications: list[Classification],
        everything: list[Classification],
        taxa: list[dict],
        conf_limit: float,
        sum_atol: float,
    ) -> None:
        """Shared classifier invariants for one image. `everything` is the result of the same
        model at conf_limit 0: every class once with its own taxonomy, probabilities summing
        to 1, sorted descending. If any of them passes conf_limit, `classifications` are exactly
        those; otherwise they can only be rolled-up entries above species level.
        (Species names are unique within every taxonomy used here.)"""
        by_species = {taxon["species"]: Taxon(**taxon) for taxon in taxa}
        assert len(everything) == len(taxa)
        assert {c.species for c in everything} == set(by_species)
        for entry in everything:
            assert (
                entry.model_dump(exclude={"confidence"})
                == by_species[entry.species].model_dump()
            )
        total = sum(c.confidence for c in everything)
        assert total == pytest.approx(1.0, abs=sum_atol)
        for result in (everything, classifications):
            confidences = [c.confidence for c in result]
            assert confidences == sorted(confidences, reverse=True)
            assert all(isinstance(c, Classification) for c in result)
        passing = self.reaching(everything, conf_limit)
        if passing:
            assert classifications == passing
        else:
            self.all_reach(classifications, conf_limit)
            assert all(
                c.species is None and c.common_name is None for c in classifications
            )

    @staticmethod
    def detector_payload(detections: list[Detection], conf_limit: float) -> None:
        """Shared detector invariants for one image: unclassified Detections, sorted by
        descending confidence, all >= conf_limit, boxes relative with min <= max."""
        confidences = [d.confidence for d in detections]
        assert confidences == sorted(confidences, reverse=True)
        for detection in detections:
            assert isinstance(detection, Detection)
            assert detection.confidence >= conf_limit
            assert detection.classifications == []
            assert isinstance(detection.bbox, BoundingBox)
            assert 0.0 <= detection.bbox.x_min <= detection.bbox.x_max <= 1.0
            assert 0.0 <= detection.bbox.y_min <= detection.bbox.y_max <= 1.0
