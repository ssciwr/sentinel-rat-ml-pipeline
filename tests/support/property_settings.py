"""Hypothesis settings shared by the tests of the model backends and their pipelines."""

from hypothesis import settings

PROPERTY_SETTINGS = settings(deadline=None, max_examples=25)
