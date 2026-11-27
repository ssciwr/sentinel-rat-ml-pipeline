"""Errors shared by model artifact loaders."""


class WeightsDownloadError(Exception):
    """Model artifacts could not be downloaded from the Hugging Face Hub."""
