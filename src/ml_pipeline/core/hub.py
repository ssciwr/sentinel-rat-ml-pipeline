"""Downloads from the Hugging Face Hub."""

from pathlib import Path

# httpx2 is huggingface_hub's HTTP client (a dependency of it); its network errors are no OSErrors
import httpx2
from huggingface_hub import hf_hub_download

from ml_pipeline.core.errors import WeightsDownloadError


def download(repo: str, filename: str, revision: str | None) -> Path:
    """Download one file of a Hub repository, or take it from the local Hub cache.

    Args:
        repo: Hugging Face Hub repository id.
        filename: File inside `repo`.
        revision: Optional branch, tag or commit of `repo`.

    Returns:
        The local path of the file.

    Raises:
        WeightsDownloadError: The file could not be downloaded.
    """
    try:
        # The returned path may be a symlink into the immutable Hub cache blobs.
        return Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision))
    except (OSError, httpx2.HTTPError) as error:
        # huggingface_hub reports HTTP and cache failures as OSError subclasses (like a missing
        # local file) and lets httpx2's network errors through; a separate type lets callers
        # tell download failures from config errors
        message = f"cannot download {filename!r} from Hugging Face Hub repo {repo!r}"
        if revision is not None:
            message += f" at revision {revision}"
        raise WeightsDownloadError(f"{message}: {error}") from error
