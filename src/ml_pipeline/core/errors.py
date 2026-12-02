"""Errors shared across the pipeline."""


class WeightsDownloadError(Exception):
    """Model artifacts could not be downloaded from the Hugging Face Hub."""
