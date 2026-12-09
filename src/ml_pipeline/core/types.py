"""Domain types shared by the models, the features and the API."""

from dataclasses import dataclass
from typing import Annotated, ClassVar, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationInfo,
    field_validator,
    model_validator,
)

# only detections with this label are passed to species classification; a session's
# detector must be able to output it
CLASSIFIED_LABEL = "animal"

DEVICE = "cpu"  # all inference runs on CPU: the inference server has no GPU


class ModelInfo(BaseModel):
    name: str
    version: str | None = None
    description: str | None = None


class BoundingBox(BaseModel):
    """Bounding box in coordinates relative to the image size (0-1)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Taxon(BaseModel):
    """Taxonomy of one species class, as configured for a classifier's output index, or of a
    higher taxon that a classifier rolled several classes up to."""

    # Taxonomy comes from config files: a misspelled key must be an error, not silently dropped.
    model_config = ConfigDict(extra="forbid")

    kingdom: str | None = None
    phylum: str | None = None
    class_name: str | None = None
    order: str | None = None
    family: str | None = None
    genus: str | None = (
        None  # None for family/order-level classes and labels without taxonomy
    )
    species: str | None = None
    common_name: str | None = None

    @field_validator(
        "kingdom",
        "phylum",
        "class_name",
        "order",
        "family",
        "genus",
        "species",
        "common_name",
    )  # not "*": subclasses add non-name fields such as Classification.confidence
    @classmethod
    def _reject_blank_names(cls, name: str | None, info: ValidationInfo) -> str | None:
        """Reject empty or whitespace-only names; unknown is None. A blank name would be an
        unnamed taxon and silently break the rollup's gap rule."""
        if name is not None and not name.strip():
            raise ValueError(
                f"{info.field_name} must not be blank; use null for an unknown name"
            )
        return name


class Taxonomy(RootModel[Annotated[list[Taxon], Field(min_length=1)]]):
    """The taxonomy of a classifier: one `Taxon` per model output index, in order.

    It is validated where the taxonomy enters the service (a config, a bundle manifest, a label
    file), so whoever receives a `Taxonomy` can rely on it: it is not empty, and the known ranks
    of every entry are contiguous. Ranks above the highest and below the deepest known one may
    be unknown.

    Attributes:
        root: The taxon of each class index.

    Raises:
        pydantic.ValidationError: The list is empty, an entry is invalid or has a gap (an unknown
            rank between two known ranks).
    """

    # from the top level down; `common_name` is a label of a class, not a rank
    RANKS: ClassVar[tuple[str, ...]] = (
        "kingdom",
        "phylum",
        "class_name",
        "order",
        "family",
        "genus",
        "species",
    )

    @model_validator(mode="after")
    def _reject_gaps(self) -> Self:
        """Reject an entry with an unknown rank between two known ones: the rollup node of such
        a class at the missing level would be undefined."""
        for index, taxon in enumerate(self.root):
            names = [getattr(taxon, rank) for rank in self.RANKS]
            known = [depth for depth, name in enumerate(names) if name is not None]
            # empty for a rankless entry, which is valid
            span = range(min(known, default=0), max(known, default=0))
            missing = [self.RANKS[depth] for depth in span if names[depth] is None]
            if missing:
                raise ValueError(
                    f"the taxonomy of class index {index} has a gap: {', '.join(missing)} unknown between known ranks"
                )
        return self


class Classification(Taxon):
    """A taxon with the classifier's confidence for it."""

    confidence: float


class Detection(BaseModel):
    detected_class: str
    confidence: float
    bbox: BoundingBox
    classifications: list[Classification] = []


@dataclass(frozen=True)
class ModelMeta:
    """What a running model reports about itself, independent of how it was loaded.

    Attributes:
        info: Name, version and description of the model.
        conf_limit: Minimum confidence of returned detections / classifications, in [0, 1].
            Classifications may lie up to a relative 1e-6 below it (float tolerance).
        weights: Where the model's weights come from (a path, an id or a Hub reference).
        card: The model card text.
    """

    info: ModelInfo
    conf_limit: float
    weights: str
    card: str
