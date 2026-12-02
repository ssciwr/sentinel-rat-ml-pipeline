"""Assertions on what the models' `predict` returns."""

import pytest

from ml_pipeline.core.types import BoundingBox, Classification, Detection, Taxon


class PayloadChecks:
    """Assertions on what the models' `predict` returns."""

    @staticmethod
    def rolled_up_passes(
        classifications: list[Classification], conf_limit: float
    ) -> None:
        """Rolled-up sums are float64 and may lie up to one millionth (relative) below conf_limit."""
        assert all(c.confidence >= conf_limit * (1 - 1e-6) for c in classifications)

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
        passing = [c for c in everything if c.confidence >= conf_limit]
        if passing:
            assert classifications == passing
        else:
            self.rolled_up_passes(classifications, conf_limit)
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
