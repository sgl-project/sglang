# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/model_loader/runai_utils.py

import hashlib
import json
import logging
import os
import struct
from pathlib import Path

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

SUPPORTED_SCHEMES = ["s3://", "gs://", "az://"]
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

# Design Pattern: Single Metadata Download Before Process Launch

#   1. Engine entrypoint (engine.py) or server arguments post init  (server_args.py):
#     - Downloads config/tokenizer metadata ONCE before launching subprocesses
#     - This happens in the main process, avoiding multi-process coordination
#
#   2. ModelConfig/HF Utils (model_config.py, hf_transformers/):
#     - Use ObjectStorageModel.get_path() to retrieve the cached local path
#     - NO re-download - just path resolution
#
#   3. RunaiModelStreamerLoader (loader.py):
#     - Calls list_safetensors() which operates directly on the object storage URI
#     - Streams weights lazily during model loading

#   This avoids file locks, race conditions, and duplicate downloads


def list_safetensors(path: str = "") -> list[str]:
    """
    List full file names from object path and filter by allow pattern.

    Args:
        path: The object storage path to list from.

    Returns:
        list[str]: List of full object storage paths allowed by the pattern
    """
    from runai_model_streamer import list_safetensors as runai_list_safetensors

    return runai_list_safetensors(path)


def is_runai_obj_uri(model_or_path: str | Path) -> bool:
    # Cast to str to handle pathlib.Path inputs which lack string methods (like .lower)
    return str(model_or_path).lower().startswith(tuple(SUPPORTED_SCHEMES))


def read_safetensors_header(path: str) -> dict:
    """Read and parse only the JSON header of a safetensors file via RunAI FileStreamer."""
    from runai_model_streamer import FileChunks, FileStreamer

    def _make_chunk(offset: int, size: int):
        if hasattr(FileChunks, "contiguous"):
            return FileChunks.contiguous(0, path, offset, [size])
        return FileChunks(0, path, offset, [size])

    credentials = None
    if (
        path.lower().startswith("s3://")
        and os.getenv("RUNAI_STREAMER_S3_ENDPOINT") is None
        and os.getenv("AWS_ENDPOINT_URL") is not None
    ):
        try:
            from runai_model_streamer.s3_utils.s3_utils import S3Credentials

            credentials = S3Credentials(endpoint=os.getenv("AWS_ENDPOINT_URL"))
        except ImportError:
            pass

    stream_kwargs: dict = {"device": "cpu"}
    if credentials is not None:
        stream_kwargs["credentials"] = credentials

    with FileStreamer() as fs:
        fs.stream_files([_make_chunk(0, 8)], **stream_kwargs)
        raw_len = b""
        for _, _, buf in fs.get_chunks():
            raw_len = buf.numpy().tobytes()
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header size {header_len} in {path}")

        fs.stream_files([_make_chunk(8, header_len)], **stream_kwargs)
        raw_header = b""
        for _, _, buf in fs.get_chunks():
            raw_header = buf.numpy().tobytes()
        if len(raw_header) < header_len:
            raise ValueError(
                f"Truncated safetensors header in {path}: "
                f"expected {header_len} bytes, got {len(raw_header)}"
            )
        return json.loads(raw_header)


class ObjectStorageModel:
    """
    Model loader that uses Runai Model Streamer to load a model.

      Supports object storage (S3, GCS) with lazy weight streaming.

      Configuration (via load_config.model_loader_extra_config):
          - distributed (bool): Enable distributed streaming
          - concurrency (int): Number of concurrent downloads
          - memory_limit (int): Memory limit for streaming buffer

      Note: Metadata files must be pre-downloaded via
      ObjectStorageModel.download_and_get_path() before instantiation.

    Attributes:
        dir: The temporary created directory.
    """

    def __init__(self, url: str) -> None:
        self.dir = ObjectStorageModel.get_path(url)

        from runai_model_streamer import ObjectStorageModel as RunaiObjectStorageModel

        self._runai_obj = RunaiObjectStorageModel(model_path=url, dst=self.dir)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._runai_obj.__exit__(exc_type, exc_val, exc_tb)

    def pull_files(
        self,
        allow_pattern: list[str] | None = None,
        ignore_pattern: list[str] | None = None,
    ) -> None:
        """Pull files from object storage into the local cache directory.

        Args:
            allow_pattern: File patterns to include (e.g. ["*.json"]).
            ignore_pattern: File patterns to exclude.
        """
        self._runai_obj.pull_files(allow_pattern, ignore_pattern)

    @classmethod
    def download_and_get_path(cls, model_path: str) -> str:
        """
        Downloads the model metadata (excluding heavy weights) and returns
        the local directory path. Safe for concurrent usage by multiple processes
        """
        with cls(url=model_path) as downloader:
            downloader.pull_files(
                ignore_pattern=[
                    "*.pt",
                    "*.safetensors",
                    "*.bin",
                    "*.tensors",
                    "*.pth",
                ],
            )
            cache_dir = downloader.dir
            logger.info(f"Runai Model : {cache_dir}, metadata ready.")
        return cache_dir

    @classmethod
    def get_path(cls, model_path: str) -> str:
        """
        Returns the local directory path.
        """
        model_hash = hashlib.sha256(str(model_path).encode()).hexdigest()[:16]
        base_dir = envs.SGLANG_CACHE_DIR.get()

        # Ensure base cache dir exists
        os.makedirs(os.path.join(base_dir, "model_streamer"), exist_ok=True)

        return os.path.join(
            base_dir,
            "model_streamer",
            model_hash,
        )
