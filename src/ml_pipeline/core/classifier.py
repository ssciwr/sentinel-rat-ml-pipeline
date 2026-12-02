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
    vector. Outputs naming the same taxon (all `Taxon` fields equal) count as one, with their
    summed probability. If no single taxon reaches `meta.conf_limit`, `predict` returns the
    higher taxa whose summed probability does (see `TaxonomyRollup`). Both checks allow the
    float tolerance of `TaxonomyRollup.limit_threshold`.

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
        # Several outputs may name the same taxon (SpeciesNet has label lines that differ only in
        # their uuid). A caller cannot tell them apart, so their probabilities are merged: apart,
        # each could miss the limit although the taxon reaches it.
        taxon_indices: dict[tuple, int] = {}  # field values (a Taxon is unhashable)
        taxon_of_output = [
            taxon_indices.setdefault(
                tuple(taxon.model_dump().values()), len(taxon_indices)
            )
            for taxon in self.classes
        ]
        # distinct taxa in the order of their first outputs
        self._taxa = list(dict(zip(taxon_of_output, self.classes)).values())
        self._taxon_of_output = torch.tensor(taxon_of_output)
        self._rollup = TaxonomyRollup(Taxonomy(self._taxa))

    def predict(self, image: Image.Image) -> list[Classification]:
        """Classify one image.

        Args:
            image: An RGB PIL image.

        Returns:
            The classifications, descending, with one probability per distinct taxon (summed
            over the outputs naming it): the taxa that reach `meta.conf_limit` or, if there are
            none, the rolled-up higher taxa that do. Reaching it means being at least
            `TaxonomyRollup.limit_threshold(meta.conf_limit)`, so a reported confidence can lie
            slightly below `meta.conf_limit`.

        Raises:
            TypeError: `image` is not a PIL image, or the backend cannot take the preprocessed
                input.
            ValueError: `image` is not RGB, or the backend's output breaks its contract.
        """
        require_rgb_image(image)
        outputs = self._probabilities(image)
        # summed in float64, as in the rollup: the error of a float32 sum grows with the number of
        # outputs of a taxon and would outgrow the tolerance (and float32 would round the threshold)
        probabilities = outputs.new_zeros(
            len(self._taxa), dtype=torch.float64
        ).index_add_(0, self._taxon_of_output, outputs.to(torch.float64))
        # a merged probability is a float sum, hence the same tolerance as in the rollup
        threshold = TaxonomyRollup.limit_threshold(self.meta.conf_limit)
        kept = torch.nonzero(probabilities >= threshold).flatten()
        if len(kept) == 0:
            return [
                Classification(**taxon.model_dump(), confidence=confidence)
                for taxon, confidence in self._rollup.apply(
                    probabilities, self.meta.conf_limit
                )
            ]
        else:
            # stable sort: equal probabilities keep the order of the taxa's first class indices, so
            # results are deterministic
            kept = kept[
                torch.argsort(probabilities[kept], descending=True, stable=True)
            ]
            return [
                Classification(**self._taxa[index].model_dump(), confidence=confidence)
                for index, confidence in zip(
                    kept.tolist(), probabilities[kept].tolist()
                )
            ]

    @abstractmethod
    def _probabilities(self, image: Image.Image) -> torch.Tensor:
        """Run the model on one checked RGB image; return its `[C]` CPU probability vector."""
