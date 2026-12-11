"""Find the files of a model in the local Hugging Face cache."""

from pathlib import Path

from huggingface_hub import snapshot_download


def model_dir(repo_id: str) -> Path:
    """Return the folder that holds the downloaded files of a model.

    The model must be in the cache already. This function never downloads.
    """
    return Path(snapshot_download(repo_id, local_files_only=True))
