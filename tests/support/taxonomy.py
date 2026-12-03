"""Helpers for taxonomies."""


class TaxonomyKit:
    """Helpers for taxonomies."""

    @staticmethod
    def placeholder_taxa(count: int) -> list[dict]:
        """Minimal taxonomy entries (genus + species), one per class index."""
        return [{"genus": f"Genus{i}", "species": f"species{i}"} for i in range(count)]
