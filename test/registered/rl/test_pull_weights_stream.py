import json
import os
import shutil

import numpy as np
import pytest
import safetensors.numpy
import zstandard

from sglang.srt.weight_sync import local_checkpoint
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CHECKSUM = "adler32"
_SHARD = "model-00000-of-00001.safetensors"


def _weights(value: float) -> np.ndarray:
    return np.full(8, value, dtype=np.float32)


def _publish_xor_delta(source_dir, version: int, old: np.ndarray, new: np.ndarray):
    version_dir = os.path.join(source_dir, f"weight_v{version:06d}")
    os.makedirs(version_dir)
    diff = (new.view(np.uint8) ^ old.view(np.uint8)).tobytes()
    compressed = np.frombuffer(
        zstandard.ZstdCompressor().compress(diff), dtype=np.uint8
    )
    blob = safetensors.numpy.save(
        {"w": compressed},
        metadata={"w": local_checkpoint._checksum(_CHECKSUM, new.tobytes())},
    )
    with open(os.path.join(version_dir, _SHARD), "wb") as f:
        f.write(blob)
    index = {
        "metadata": {
            "version": f"{version:06d}",
            "base_version": f"{version - 1:06d}",
            "delta_encoding": "xor",
            "compression_format": "zstd",
            "checksum_format": _CHECKSUM,
        },
        "weight_map": {"w": _SHARD},
    }
    with open(os.path.join(version_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)


class _Host:
    """One rollout host: an HF base, the shared publication dir and its local checkpoint."""

    def __init__(self, root):
        self.base_dir, self.source_dir, self.local_dir = (
            str(root / name) for name in ("base", "source", "local")
        )
        os.makedirs(self.base_dir)
        os.makedirs(self.source_dir)
        safetensors.numpy.save_file(
            {"w": _weights(0)}, os.path.join(self.base_dir, "model.safetensors")
        )

    def publish_and_pull(self, stream_id, values):
        """A new publisher: clean dir, baseline pull, then one delta per value."""
        shutil.rmtree(self.source_dir)
        os.makedirs(self.source_dir)
        self.pull(0, stream_id)
        previous = _weights(0)
        for version, value in enumerate(values, start=1):
            _publish_xor_delta(self.source_dir, version, previous, _weights(value))
            self.pull(version, stream_id)
            previous = _weights(value)

    def pull(self, target_version, stream_id):
        local_checkpoint.pull(
            local_checkpoint_dir=self.local_dir,
            base_dir=self.base_dir,
            source_dir=self.source_dir,
            target_version=target_version,
            stream_id=stream_id,
        )

    def local_weights(self):
        path = os.path.join(self.local_dir, "model.safetensors")
        return safetensors.numpy.load_file(path)["w"]


def test_a_restarted_stream_replaces_a_local_checkpoint_that_is_further_along(tmp_path):
    """A new publisher restarts at v1 against the base; the old stream's higher version must not mask it."""
    host = _Host(tmp_path)
    host.publish_and_pull("stream-a", [1, 2, 3])
    assert host.local_weights()[0] == 3

    host.publish_and_pull("stream-b", [101])

    assert host.local_weights()[0] == 101
    assert local_checkpoint._read_applied_version(host.local_dir) == 1


def test_a_repeated_pull_within_one_stream_keeps_the_applied_deltas(tmp_path):
    host = _Host(tmp_path)
    host.publish_and_pull("stream-a", [1, 2])

    host.pull(0, "stream-a")
    host.pull(2, "stream-a")

    assert host.local_weights()[0] == 2
    assert local_checkpoint._read_applied_version(host.local_dir) == 2


def test_a_delta_of_another_stream_never_patches_the_old_bytes(tmp_path):
    """Without the reset, v4 of the new stream would be XORed onto the old stream's v3 bytes."""
    host = _Host(tmp_path)
    host.publish_and_pull("stream-a", [1, 2, 3])

    host.publish_and_pull("stream-b", [101, 102, 103, 104])

    assert host.local_weights()[0] == 104


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
