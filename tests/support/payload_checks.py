"""Assertions on what the models' `predict` returns."""

import pytest
import torch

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
        probs: torch.Tensor,
        classifications: list[Classification],
        taxa: list[dict],
        conf_limit: float,
        sum_atol: float,
    ) -> None:
        """Shared classifier invariants for one image: a CPU probability vector over all classes
        summing to 1, and classifications sorted descending. If any class passes conf_limit, they
        are complete w.r.t. it, each carrying the taxonomy and probability of its output index;
        otherwise they can only be rolled-up entries above species level.
        (Species names are unique within every taxonomy used here.)"""
        assert probs.shape == (len(taxa),)
        assert probs.device.type == "cpu"
        assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=sum_atol)
        confidences = [c.confidence for c in classifications]
        assert confidences == sorted(confidences, reverse=True)
        assert all(isinstance(c, Classification) for c in classifications)
        passing = int((probs >= conf_limit).sum())
        if passing == 0:
            self.rolled_up_passes(classifications, conf_limit)
            assert all(
                c.species is None and c.common_name is None for c in classifications
            )
        else:
            assert all(c >= conf_limit for c in confidences)
            assert len(classifications) == passing
            species = [taxon["species"] for taxon in taxa]
            for classification in classifications:
                index = species.index(classification.species)
                assert classification.confidence == pytest.approx(float(probs[index]))
                assert (
                    classification.model_dump(exclude={"confidence"})
                    == Taxon(**taxa[index]).model_dump()
                )

    @staticmethod
    def detector_payload(
        scores: torch.Tensor, detections: list[Detection], conf_limit: float
    ) -> None:
        """Shared detector invariants for one image: CPU scores aligned with unclassified
        Detections, sorted descending, all >= conf_limit, boxes relative with min <= max."""
        assert scores.device.type == "cpu"
        assert scores.ndim == 1
        assert len(scores) == len(detections)
        assert scores.tolist() == sorted(scores.tolist(), reverse=True)
        for score, detection in zip(scores.tolist(), detections):
            assert isinstance(detection, Detection)
            assert detection.confidence == pytest.approx(score)
            assert detection.confidence >= conf_limit
            assert detection.classifications == []
            assert isinstance(detection.bbox, BoundingBox)
            assert 0.0 <= detection.bbox.x_min <= detection.bbox.x_max <= 1.0
            assert 0.0 <= detection.bbox.y_min <= detection.bbox.y_max <= 1.0

    @staticmethod
    def ordinary_tensor(tensor: torch.Tensor) -> None:
        """A returned tensor is a normal CPU tensor that callers may modify in place."""
        assert tensor.device.type == "cpu"
        assert not tensor.is_inference()
        tensor.mul_(1.0)  # raises for inference tensors
