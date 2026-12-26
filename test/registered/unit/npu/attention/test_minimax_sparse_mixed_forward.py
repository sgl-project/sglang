"""CPU routing tests for MiniMax sparse mixed-chunk forwarding (no torch needed).

Loads the real base_attn_backend / minimax_sparse base / hybrid_backend source
files with minimal import stubs so mixed-mode dispatch and kwarg forwarding are
checked in a torch-less environment.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is None:
    CustomTestCase = unittest.TestCase
else:
    from sglang.test.test_utils import CustomTestCase

ROOT = Path(__file__).resolve().parents[5]
BASE_ATTN_PATH = ROOT / "python/sglang/srt/layers/attention/base_attn_backend.py"
SPARSE_BASE_PATH = (
    ROOT / "python/sglang/srt/layers/attention/minimax_sparse/base.py"
)
HYBRID_PATH = (
    ROOT / "python/sglang/srt/layers/attention/minimax_sparse/hybrid_backend.py"
)


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_sources():
    torch_stub = types.ModuleType("torch")
    torch_stub.Tensor = object
    envs_stub = SimpleNamespace()
    forward_mode_stub = _module("sglang.srt.model_executor.forward_mode")
    forward_mode_stub.ForwardMode = type("ForwardMode", (), {})
    stubs = {
        "torch": torch_stub,
        "sglang": types.ModuleType("sglang"),
        "sglang.kernels": types.ModuleType("sglang.kernels"),
        "sglang.kernels.kernel_api_logging": _module(
            "sglang.kernels.kernel_api_logging",
            debug_kernel_api=lambda func: func,
        ),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.environ": _module("sglang.srt.environ", envs=envs_stub),
        "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
        "sglang.srt.mem_cache.kv": types.ModuleType("sglang.srt.mem_cache.kv"),
        "sglang.srt.mem_cache.kv.alloc": types.ModuleType(
            "sglang.srt.mem_cache.kv.alloc"
        ),
        "sglang.srt.mem_cache.kv.alloc.id_space": _module(
            "sglang.srt.mem_cache.kv.alloc.id_space",
            IdSpace=type("IdSpace", (), {}),
            IdSpaceKind=type("IdSpaceKind", (), {"SLIDING_WINDOW": "swa"}),
        ),
        "sglang.srt.mem_cache.memory_pool": _module(
            "sglang.srt.mem_cache.memory_pool",
            MiniMaxSparseKVPool=type("MiniMaxSparseKVPool", (), {}),
        ),
        "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
        "sglang.srt.model_executor.forward_mode": forward_mode_stub,
        "sglang.srt.model_executor.forward_batch_info": _module(
            "sglang.srt.model_executor.forward_batch_info",
            ForwardBatch=object,
        ),
        "sglang.srt.utils": types.ModuleType("sglang.srt.utils"),
        "sglang.srt.utils.device": _module(
            "sglang.srt.utils.device", is_npu=lambda: True
        ),
        "sglang.srt.arg_groups": types.ModuleType("sglang.srt.arg_groups"),
        "sglang.srt.arg_groups.model_override_base": _module(
            "sglang.srt.arg_groups.model_override_base",
            resolving_view=lambda view: view,
        ),
        "sglang.srt.configs": types.ModuleType("sglang.srt.configs"),
        "sglang.srt.configs.model_config": _module(
            "sglang.srt.configs.model_config",
            get_minimax_sparse_attention_config=lambda cfg: {},
            get_minimax_sparse_disable_value_layer_ids=lambda cfg: [],
            get_minimax_sparse_layer_ids=lambda cfg: ([], []),
            get_minimax_sparse_score_type=lambda cfg: "max",
            uses_minimax_m3_nvfp4_native_stack=lambda q: False,
        ),
        "sglang.srt.runtime_context": _module(
            "sglang.srt.runtime_context",
            get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=None),
        ),
        "sglang.srt.server_args": _module(
            "sglang.srt.server_args",
            m3_fp8_attn_gemm_enabled=lambda *args, **kwargs: False,
        ),
    }
    stubs["sglang.srt.layers"] = types.ModuleType("sglang.srt.layers")
    stubs["sglang.srt.layers.attention"] = types.ModuleType(
        "sglang.srt.layers.attention"
    )
    stubs["sglang.srt.layers.attention.minimax_sparse"] = types.ModuleType(
        "sglang.srt.layers.attention.minimax_sparse"
    )
    stubs["sglang.srt.layers.attention.minimax_sparse.base"] = types.ModuleType(
        "sglang.srt.layers.attention.minimax_sparse.base"
    )
    stubs["sglang.srt.layers.attention.base_attn_backend"] = types.ModuleType(
        "sglang.srt.layers.attention.base_attn_backend"
    )
    stubs["sglang.srt.utils"] = _module(
        "sglang.srt.utils", is_hip=lambda: False, is_npu=lambda: True
    )

    with patch.dict(sys.modules, stubs):
        base_attn = _load_module(
            "sglang.srt.layers.attention.base_attn_backend", BASE_ATTN_PATH
        )
        stubs["sglang.srt.layers.attention.base_attn_backend"] = base_attn
        sparse_base = _load_module(
            "sglang.srt.layers.attention.minimax_sparse.base", SPARSE_BASE_PATH
        )
        stubs["sglang.srt.layers.attention.minimax_sparse.base"] = sparse_base
        hybrid = _load_module(
            "sglang.srt.layers.attention.minimax_sparse.hybrid_backend",
            HYBRID_PATH,
        )
    return base_attn, sparse_base, hybrid


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BASE_ATTN, SPARSE_BASE, HYBRID = _load_sources()


class _Mode:
    def __init__(self, *, idle=False, decode=False, mixed=False):
        self._idle = idle
        self._decode = decode
        self._mixed = mixed

    def is_idle(self):
        return self._idle

    def is_decode(self):
        return self._decode

    def is_mixed(self):
        return self._mixed


class _Tensor:
    def __init__(self, shape):
        self.shape = tuple(shape)


class _DummySparseBackend(SPARSE_BASE.MiniMaxSparseBaseBackend):
    def __init__(self):
        pass


class TestMiniMaxSparseMixedForward(CustomTestCase):
    def setUp(self):
        patcher = patch.object(BASE_ATTN, "is_npu", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _backend(self):
        return _DummySparseBackend()

    def test_forward_mixed_preserves_idx_kwargs_and_output_shape(self):
        backend = self._backend()
        q = _Tensor((7, 8, 128))  # 5 prefill tokens + 2 one-token decode rows
        k = _Tensor((7, 1, 128))
        v = _Tensor((7, 1, 128))
        idx_q = _Tensor((7, 1, 128))
        idx_k = _Tensor((7, 1, 128))
        idx_v = _Tensor((7, 1, 128))
        layer = SimpleNamespace(layer_id=3)
        forward_batch = SimpleNamespace(
            forward_mode=_Mode(mixed=True),
            extend_seq_lens=_Tensor((5, 1, 1)),
            extend_prefix_lens=_Tensor((0, 9, 4)),
            seq_lens=_Tensor((5, 10, 5)),
        )
        seen = {}

        def fake_extend(q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            seen.update(
                q=q,
                k=k,
                v=v,
                layer=layer,
                forward_batch=forward_batch,
                save_kv_cache=save_kv_cache,
                kwargs=kwargs,
            )
            idx_out = _Tensor((7, 128))
            out = _Tensor((7, 6144))
            return idx_out, out

        backend.forward_extend = fake_extend
        idx_o, o = backend.forward_mixed(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=False,
            idx_q=idx_q,
            idx_k=idx_k,
            idx_v=idx_v,
            out_quant="",
        )
        self.assertIs(seen["q"], q)
        self.assertIs(seen["k"], k)
        self.assertIs(seen["v"], v)
        self.assertIs(seen["layer"], layer)
        self.assertIs(seen["forward_batch"], forward_batch)
        self.assertFalse(seen["save_kv_cache"])
        self.assertIs(seen["kwargs"]["idx_q"], idx_q)
        self.assertIs(seen["kwargs"]["idx_k"], idx_k)
        self.assertIs(seen["kwargs"]["idx_v"], idx_v)
        self.assertEqual(seen["kwargs"]["out_quant"], "")
        self.assertEqual(idx_o.shape, (7, 128))
        self.assertEqual(o.shape, (7, 6144))

    def test_base_forward_mixed_dispatch_routes_to_extend(self):
        backend = self._backend()
        calls = []

        def fake_extend(q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            calls.append(("extend", save_kv_cache, kwargs))
            return "idx", "out"

        def fake_decode(*args, **kwargs):
            calls.append(("decode", args, kwargs))
            return "wrong"

        backend.forward_extend = fake_extend
        backend.forward_decode = fake_decode
        layer = SimpleNamespace(layer_id=3)
        fb = SimpleNamespace(forward_mode=_Mode(mixed=True))
        q, k, v = object(), object(), object()
        idx_q, idx_k, idx_v = object(), object(), object()
        result = backend.forward(
            q,
            k,
            v,
            layer,
            fb,
            save_kv_cache=True,
            idx_q=idx_q,
            idx_k=idx_k,
            idx_v=idx_v,
            out_quant="",
        )
        self.assertEqual(result, ("idx", "out"))
        self.assertEqual(len(calls), 1)
        kind, save_kv, kwargs = calls[0]
        self.assertEqual(kind, "extend")
        self.assertTrue(save_kv)
        self.assertIs(kwargs["idx_q"], idx_q)
        self.assertIs(kwargs["idx_k"], idx_k)
        self.assertIs(kwargs["idx_v"], idx_v)

    def test_base_forward_decode_dispatch_is_unchanged(self):
        backend = self._backend()
        calls = []

        def fake_extend(*args, **kwargs):
            calls.append("extend")
            return "wrong"

        def fake_decode(q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            calls.append(("decode", kwargs))
            return "decode-out"

        backend.forward_extend = fake_extend
        backend.forward_decode = fake_decode
        layer = SimpleNamespace(layer_id=3)
        fb = SimpleNamespace(forward_mode=_Mode(decode=True))
        result = backend.forward(
            object(),
            object(),
            object(),
            layer,
            fb,
            True,
            idx_q=object(),
            idx_k=object(),
            idx_v=None,
            out_quant="",
        )
        self.assertEqual(result, "decode-out")
        self.assertEqual(calls[0][0], "decode")
        self.assertEqual(calls[0][1]["out_quant"], "")

    def test_hybrid_forward_mixed_routes_layer_id(self):
        sparse_calls = []
        dense_calls = []

        def sparse_mixed(q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            sparse_calls.append((layer.layer_id, save_kv_cache, kwargs))
            return "sparse-out"

        def dense_mixed(q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            dense_calls.append((layer.layer_id, save_kv_cache, kwargs))
            return "dense-out"

        dense = SimpleNamespace(runner_ids=(), forward_mixed=dense_mixed)
        sparse = SimpleNamespace(
            forward_mixed=sparse_mixed,
            skips_unused_dense_metadata=lambda: False,
        )
        hybrid = HYBRID.MiniMaxHybridAttnBackend(dense, sparse, [3])
        q, k, v, fb = object(), object(), object(), object()
        sq = object()
        result_sparse = hybrid.forward_mixed(
            q,
            k,
            v,
            SimpleNamespace(layer_id=3),
            fb,
            False,
            idx_q=sq,
            idx_k=sq,
            idx_v=None,
        )
        result_dense = hybrid.forward_mixed(
            q, k, v, SimpleNamespace(layer_id=1), fb, True
        )
        self.assertEqual(result_sparse, "sparse-out")
        self.assertEqual(result_dense, "dense-out")
        self.assertEqual(sparse_calls[0][0], 3)
        self.assertFalse(sparse_calls[0][1])
        self.assertIs(sparse_calls[0][2]["idx_q"], sq)
        self.assertEqual(dense_calls[0][0], 1)
        self.assertTrue(dense_calls[0][1])

    def test_base_forward_mixed_accepts_extra_kwargs(self):
        # The base hook must accept sparse kwargs and fail as unimplemented,
        # not raise TypeError for idx_q.
        with self.assertRaises(NotImplementedError):
            BASE_ATTN.AttentionBackend.forward_mixed(
                object(),
                object(),
                object(),
                object(),
                object(),
                object(),
                idx_q=object(),
                idx_k=object(),
                idx_v=None,
                out_quant="",
            )


if __name__ == "__main__":
    unittest.main()
