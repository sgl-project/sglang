"""Bound-check ``out_loc`` for ``fused_k_norm_rope_flashmla``.

Covers #64160: the wrapper passed ``out_loc`` to the JIT kernel unchecked.
The kernel skips negative ids by design (uncommitted verify tokens) but
indexes non-negative ids unchecked, so an out-of-range id wrote past the
KV-cache pool into adjacent memory. The wrapper now rejects ids beyond the
pool's slot capacity (``pages * page_size``) while keeping negative
skip-ids passing through.

The tests install stub modules for the wrapper's package imports, load
``norm_rope.py`` from source, and stub the JIT module factory so no CUDA
build is required.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_NORM_ROPE_SRC = (
    _REPO_ROOT
    / "python"
    / "sglang"
    / "kernels"
    / "ops"
    / "attention"
    / "dsv4"
    / "norm_rope.py"
)

_LOADED_NAME = "sglang.kernels.ops.attention.dsv4.norm_rope"


class _FakeKVLayout:
    V4 = "V4"
    V41 = "V41"
    UNIFORM_FP8 = "UNIFORM_FP8"

    @staticmethod
    def parse(value):
        return value


def _install_import_stubs():
    def _pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        return mod

    _pkg("sglang")
    _pkg("sglang.kernels")
    _pkg("sglang.kernels.jit")
    jit_utils = _pkg("sglang.kernels.jit.utils")
    jit_utils.cache_once = lambda f: f
    jit_utils.is_arch_support_pdl = lambda: False
    jit_utils.load_jit = lambda *a, **k: SimpleNamespace(forward=lambda *a: None)
    jit_utils.make_cpp_args = lambda *a: a
    _pkg("sglang.srt")
    srt_utils = _pkg("sglang.srt.utils")
    srt_utils.is_cpu = lambda: False
    srt_utils.is_hip = lambda: False
    srt_utils.is_xpu = lambda: False
    _pkg("sglang.kernels.ops")
    _pkg("sglang.kernels.ops.attention")
    dsv4 = _pkg("sglang.kernels.ops.attention.dsv4")
    kv_layout_mod = types.ModuleType(
        "sglang.kernels.ops.attention.dsv4.kv_layout"
    )
    kv_layout_mod.KVLayout = _FakeKVLayout
    sys.modules[kv_layout_mod.__name__] = kv_layout_mod
    dsv4.kv_layout = kv_layout_mod
    utils_mod = types.ModuleType("sglang.kernels.ops.attention.dsv4.utils")
    utils_mod.make_name = lambda *a: "stub"
    sys.modules[utils_mod.__name__] = utils_mod
    dsv4.utils = utils_mod


_install_import_stubs()


def _load_wrapper():
    spec = importlib.util.spec_from_file_location(_LOADED_NAME, _NORM_ROPE_SRC)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_LOADED_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wrapper(monkeypatch):
    module = _load_wrapper()
    recorder = Mock(return_value=None)
    monkeypatch.setattr(
        module,
        "_jit_main_k_norm_rope_flashmla_module",
        lambda *a, **k: SimpleNamespace(forward=recorder),
    )
    return module, recorder


def _kwargs(out_loc, pages=8, page_size=1):
    kv = torch.randn(1, 512, dtype=torch.bfloat16)
    kv_weight = torch.randn(512, dtype=torch.float32)
    freqs = torch.randn(pages, 32, dtype=torch.float32).to(torch.complex64)
    positions = torch.tensor([0], dtype=torch.int32)
    kvcache = torch.zeros(pages, page_size, 512, dtype=torch.bfloat16)
    return dict(
        kv=kv,
        kv_weight=kv_weight,
        eps=1e-6,
        freqs_cis=freqs,
        positions=positions,
        out_loc=out_loc,
        kvcache=kvcache,
        page_size=page_size,
    )


def test_slot_one_past_pool_raises(wrapper):
    module, recorder = wrapper

    out_loc = torch.tensor([8], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"within \[0, 8\)"):
        module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_not_called()


def test_large_overflow_raises(wrapper):
    module, recorder = wrapper

    out_loc = torch.tensor([1000], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"within \[0, 8\)"):
        module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_not_called()


def test_negative_skip_id_passes_through(wrapper):
    module, recorder = wrapper

    # Negative ids mark slots with no KV write target and are skipped by the
    # kernel by design; they must keep passing validation.
    out_loc = torch.tensor([-1], dtype=torch.int32)
    module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_called_once()


def test_mixed_skip_and_valid_passes(wrapper):
    module, recorder = wrapper

    out_loc = torch.tensor([-1, 2], dtype=torch.int32)
    module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_called_once()


def test_valid_slot_launches(wrapper):
    module, recorder = wrapper

    out_loc = torch.tensor([3], dtype=torch.int32)
    module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_called_once()


def test_multi_slot_page_bound(wrapper):
    module, recorder = wrapper

    # 8 pages x 2 slots -> capacity 16; slot 16 is the first invalid one.
    out_loc = torch.tensor([16], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"within \[0, 16\)"):
        module.fused_k_norm_rope_flashmla(**_kwargs(out_loc, page_size=2))

    recorder.assert_not_called()

    out_loc = torch.tensor([15], dtype=torch.int32)
    module.fused_k_norm_rope_flashmla(**_kwargs(out_loc, page_size=2))

    recorder.assert_called_once()


def test_empty_out_loc_launches(wrapper):
    module, recorder = wrapper

    out_loc = torch.tensor([], dtype=torch.int32)
    module.fused_k_norm_rope_flashmla(**_kwargs(out_loc))

    recorder.assert_called_once()
