"""The classifier abstraction: taxonomy-carrying classifications above a confidence limit."""

from abc import ABC, abstractmethod

import torch
from PIL import Image

from ml_pipeline.core.image_check import require_rgb_image
from ml_pipeline.core.rollup import TaxonomyRollup
from ml_pipeline.core.types import Classification, ModelMeta, Taxonomy


class Classifier(ABC):
    """A model that assigns one image to taxa.

    Subclasses implement `_probabilities`: preprocessing and inference into one probability
    vector. If no single class reaches `meta.conf_limit`, `predict` returns the higher taxa whose
    summed probability does (see `TaxonomyRollup`); the probability vector is not changed by this.

    Args:
        meta: Name, confidence limit, weights and card of the model.
        classes: One taxon per model output index, in order.

    Attributes:
        meta: The model's metadata.
        classes: The taxon of each model output index (a list).
    """

    def __init__(self, *, meta: ModelMeta, classes: Taxonomy):
        self.meta = meta
        self.classes = classes.root
        self._rollup = TaxonomyRollup(classes)

    def predict(self, image: Image.Image) -> tuple[torch.Tensor, list[Classification]]:
        """Classify one image.

        Args:
            image: An RGB PIL image.

        Returns:
            The full probability vector (CPU tensor) and the classifications, descending: the
            classes with probability >= `meta.conf_limit` or, if there are none, the rolled-up
            higher taxa that reach it.

        Raises:
            TypeError: `image` is not a PIL image, or the backend cannot take the preprocessed
                input.
            ValueError: `image` is not RGB, or the backend's output breaks its contract.
        """
        require_rgb_image(image)
        probabilities = self._probabilities(image)
        kept = torch.nonzero(probabilities >= self.meta.conf_limit).flatten()
        if len(kept) == 0:
            return probabilities, [
                Classification(**taxon.model_dump(), confidence=confidence)
                for taxon, confidence in self._rollup.apply(
                    probabilities, self.meta.conf_limit
                )
            ]
        else:
            # stable sort: equal probabilities keep class-index order, so results are deterministic
            kept = kept[
                torch.argsort(probabilities[kept], descending=True, stable=True)
            ]
            return probabilities, [
                Classification(
                    **self.classes[index].model_dump(), confidence=confidence
                )
                for index, confidence in zip(
                    kept.tolist(), probabilities[kept].tolist()
                )
            ]

    @abstractmethod
    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Run the model on one checked RGB image; return its `[C]` CPU probability vector."""
