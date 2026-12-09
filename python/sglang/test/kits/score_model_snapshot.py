"""Resolve pinned scoring checkpoints without racing the CI model prefetcher."""

import os

from filelock import FileLock
from huggingface_hub import constants, snapshot_download

from sglang.srt.model_loader.ci_weight_validation import _get_lock_file_path


def download_score_model(repo_id: str, revision: str) -> str:
    cache_dir = constants.HF_HUB_CACHE
    os.makedirs(cache_dir, exist_ok=True)
    # Revisions share blobs, so use the CI loader's repository-wide lock.
    with FileLock(_get_lock_file_path(repo_id, cache_dir), mode=0o666):
        return snapshot_download(
            repo_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=constants.HF_HUB_OFFLINE,
            max_workers=1,
        )
