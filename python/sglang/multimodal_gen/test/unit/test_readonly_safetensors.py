import gc
import os
import sys
import weakref

import pytest
import torch
from safetensors.torch import load_file, save_file

from sglang.multimodal_gen.runtime.loader import readonly_safetensors
from sglang.multimodal_gen.runtime.loader.readonly_safetensors import (
    iter_safetensors_readonly,
    load_safetensors_readonly,
)


def _write(tmp_path):
    tensors = {
        "a.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "b.bias": torch.arange(17, dtype=torch.float32),
        "c.empty": torch.empty(0, 4, dtype=torch.float16),
        "d.flag": torch.tensor([True, False]),
        "e.int": torch.arange(6, dtype=torch.int64).view(2, 3),
    }
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    return path, tensors


def test_readonly_load_matches_safetensors(tmp_path):
    path, tensors = _write(tmp_path)
    ours = load_safetensors_readonly(str(path))
    theirs = load_file(str(path))
    assert set(ours) == set(theirs) == set(tensors)
    for name in tensors:
        assert ours[name].dtype == theirs[name].dtype
        assert ours[name].shape == theirs[name].shape
        assert torch.equal(ours[name], theirs[name])


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/maps")
def test_readonly_mapping_has_no_write_permission(tmp_path):
    path, _ = _write(tmp_path)
    tensor = dict(iter_safetensors_readonly(str(path)))["a.weight"]
    ptr = tensor.data_ptr()
    perms = None
    for line in open("/proc/self/maps"):
        fields = line.split()
        low, high = (int(x, 16) for x in fields[0].split("-"))
        if low <= ptr < high:
            perms = fields[1]
            break
    assert perms is not None and perms.startswith("r--"), perms


def test_mmap_reader_maps_read_only_where_host_copies_are_redundant(
    tmp_path, monkeypatch
):
    from sglang.multimodal_gen.runtime.loader.weight_readers import safetensors_mmap

    path, tensors = _write(tmp_path)
    monkeypatch.setattr(safetensors_mmap, "host_copies_are_redundant", lambda: True)
    reader = safetensors_mmap.SafetensorsMmapReader()
    got = dict(
        reader.iter_weights(
            [str(path)],
            device="cpu",
            to_cpu=True,
            key_filter=lambda name: name != "b.bias",
            show_progress=False,
        )
    )
    assert set(got) == set(tensors) - {"b.bias"}
    assert torch.equal(got["a.weight"], tensors["a.weight"])
    if sys.platform == "linux":
        ptr = got["a.weight"].data_ptr()
        perms = next(
            line.split()[1]
            for line in open("/proc/self/maps")
            if int(line.split()[0].split("-")[0], 16)
            <= ptr
            < int(line.split()[0].split("-")[1], 16)
        )
        assert perms.startswith("r--"), perms


def test_readonly_load_sees_overwritten_file_at_same_path(tmp_path):
    path, _ = _write(tmp_path)
    first = load_safetensors_readonly(str(path))
    assert "a.weight" in first

    replacement = {
        "new.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
    }
    save_file(replacement, str(path))
    second = load_safetensors_readonly(str(path))

    assert set(second) == {"new.weight"}
    assert torch.equal(second["new.weight"], replacement["new.weight"])


def test_readonly_load_drops_superseded_mappings_while_keeping_live_views(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(readonly_safetensors, "_MAPPINGS", {})
    path = tmp_path / "model.safetensors"
    real = os.path.realpath(path)

    def _atomic_write(tensor: torch.Tensor, name: str) -> None:
        staging = tmp_path / f"{name}.tmp"
        save_file({"w": tensor}, str(staging))
        os.replace(staging, path)

    expected_v1 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    expected_v2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    expected_v3 = torch.arange(30, dtype=torch.float32).reshape(5, 6)

    _atomic_write(expected_v1, "v1")
    v1 = load_safetensors_readonly(str(path))
    retained = v1["w"]
    del v1
    assert len(readonly_safetensors._MAPPINGS) == 1
    v1_ref = weakref.ref(readonly_safetensors._MAPPINGS[real][1])

    _atomic_write(expected_v2, "v2")
    v2 = load_safetensors_readonly(str(path))
    assert len(readonly_safetensors._MAPPINGS) == 1
    v2_ref = weakref.ref(readonly_safetensors._MAPPINGS[real][1])
    assert v2_ref() is not v1_ref()
    del v2

    _atomic_write(expected_v3, "v3")
    v3 = load_safetensors_readonly(str(path))
    gc.collect()

    assert len(readonly_safetensors._MAPPINGS) == 1
    assert v2_ref() is None
    assert v1_ref() is not None
    assert torch.equal(retained, expected_v1)
    assert torch.equal(v3["w"], expected_v3)

    del retained
    gc.collect()
    assert v1_ref() is None
