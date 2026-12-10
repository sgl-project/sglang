"""ERNIE 5.5 FlashIndexer glue: the indexer's gate, head selection, the ERNIE hook, loading and padding."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.models import ernie55
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _indexer(n_heads=64, hidden_size=128, cls=Indexer):
    indexer = object.__new__(cls)
    torch.nn.Module.__init__(indexer)
    indexer.n_heads, indexer.hidden_size = n_heads, hidden_size
    indexer.linear_gate = indexer.flashindexer_bias = None
    return indexer


class TestEnableFlashIndexer(CustomTestCase):
    def test_builds_the_checkpoint_params(self):
        indexer = _indexer()
        # The prefill top-k kernel is chosen again for the selected head count.
        with mock.patch.object(
            Indexer, "_choose_sampled_prefill_topk", return_value="rechosen"
        ):
            indexer.enable_flashindexer()
        self.assertEqual(indexer.sampled_prefill_topk, "rechosen")
        # The checkpoint names these tensors.
        params = dict(indexer.named_parameters())
        gate, bias = params["linear_gate.weight"], params["flashindexer_bias"]
        self.assertEqual((gate.shape, gate.dtype), ((64, 128), torch.bfloat16))
        self.assertEqual((bias.shape, bias.dtype), ((64,), torch.float32))
        self.assertFalse(bias.requires_grad)

    def test_rejects_shapes_the_kernel_cannot_tile(self):
        for n_heads, hidden_size in ((4, 128), (48, 128), (64, 100)):
            with self.subTest(n_heads=n_heads, hidden_size=hidden_size):
                with self.assertRaises(ValueError):
                    _indexer(n_heads, hidden_size).enable_flashindexer()


class TestSelectFlashIndexerHeads(CustomTestCase):
    def test_slices_weights_and_hidden_to_the_q_tokens(self):
        indexer = _indexer()
        indexer.linear_gate = torch.nn.Linear(128, 64, bias=False)
        indexer.flashindexer_bias = torch.zeros(64)
        q = torch.zeros(3, 64, 128)
        # Graph prefill hands over q sliced to the real tokens, the rest padded.
        weights, hidden = torch.zeros(5, 64), torch.zeros(5, 128)
        with mock.patch.object(
            dsa_indexer, "flashindexer_select_heads_fused", return_value=("q", "w")
        ) as fused:
            self.assertEqual(
                indexer._select_flashindexer_heads(q, weights, hidden), ("q", "w")
            )
        args = fused.call_args.args
        self.assertIs(args[0], q)
        self.assertEqual((args[1].shape[0], args[4].shape[0]), (3, 3))
        self.assertIs(args[2], indexer.linear_gate.weight)
        self.assertIs(args[3], indexer.flashindexer_bias)
        self.assertEqual(args[5], dsa_indexer.FLASHINDEXER_TOPK_HEADS)


class _Mla:
    def __init__(self):
        self.indexer = mock.Mock()


class TestErnieEnablesFlashIndexer(CustomTestCase):
    """--enable-flashindexer gives a gate to every in-stage MLA indexer, only."""

    def _enabled(self, enable_flashindexer):
        layers = [
            SimpleNamespace(self_attn=_Mla()),  # out of this PP stage
            SimpleNamespace(self_attn=_Mla()),
            SimpleNamespace(self_attn=object()),  # HCA layer: no DSA indexer
            SimpleNamespace(self_attn=_Mla()),
        ]
        pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
        patches = {
            "get_parallel": lambda: SimpleNamespace(pp_group=pp_group),
            "make_pp_layers": lambda *args, **kwargs: (layers, 1, 4),
            "Ernie5_5MlaAttention": _Mla,
        }
        for name, value in patches.items():
            self.enterContext(mock.patch.object(ernie55, name, value))
        # The side streams need a GPU.
        self.enterContext(envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False))
        config = SimpleNamespace(num_hidden_layers=4)
        with get_context().override_server_args(
            enable_flashindexer=enable_flashindexer
        ):
            ernie55.Ernie5_5Model(config, None, "model")
        return [
            layer.self_attn.indexer.enable_flashindexer.called
            for layer in layers
            if isinstance(layer.self_attn, _Mla)
        ]

    def test_on_enables_in_stage_mla_indexers(self):
        self.assertEqual(self._enabled(True), [False, True, True])

    def test_off_by_default(self):
        self.assertEqual(self._enabled(False), [False, False, False])


def _indexer_loader(params):
    loader = object.__new__(ernie55.Ernie5_5WeightLoader)
    loader.params = params
    loader.loaded = set()
    loader.quant_config = None
    loader.pending_indexer_wk = {}
    loader.fused_indexer_halves = {}
    return loader


class TestLoaderFlashIndexerTensors(CustomTestCase):
    PREFIX = "model.layers.0."
    INDEXER = "self_attn.core_attention.indexer."

    def _load(self, loader, field, tensor):
        loader._load_layer_tensor(self.PREFIX, 0, f"{self.INDEXER}{field}", tensor)

    def test_flashindexer_tensors_load_into_the_indexer_params(self):
        gate = torch.nn.Parameter(torch.zeros(4, 8), requires_grad=False)
        bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        indexer = f"{self.PREFIX}self_attn.indexer."
        loader = _indexer_loader(
            {
                f"{indexer}linear_gate.weight": gate,
                f"{indexer}flashindexer_bias": bias,
            }
        )
        self._load(loader, "linear_gate.weight", torch.ones(4, 8))
        self._load(loader, "flashindexer_bias", torch.full((4,), 2.0))
        self.assertEqual(len(loader.loaded), 2)
        torch.testing.assert_close(gate, torch.ones(4, 8))
        torch.testing.assert_close(bias, torch.full((4,), 2.0))

    def test_a_stray_non_flashindexer_tensor_still_fails(self):
        with self.assertRaises(KeyError):
            self._load(_indexer_loader({}), "k_norm.weight", torch.ones(4))


class TestRaggedLogitsHeads(CustomTestCase):
    """_mqa_logits keeps FlashIndexer's 8 heads and still pads full heads below 32 to 32."""

    TOKENS, N_HEADS = 3, 16

    def _args(self, num_heads):
        return (
            torch.zeros(self.TOKENS, num_heads, 128),
            torch.zeros(5, 128),
            torch.ones(self.TOKENS, num_heads),
            torch.zeros(self.TOKENS, dtype=torch.int32),
            torch.zeros(self.TOKENS, dtype=torch.int32),
        )

    def _fp8_heads_seen(self, num_heads):
        seen = {}

        def fp8_mqa_logits(q, kv, weights, ks, ke, clean_logits):
            seen["heads"] = q.shape[1], weights.shape[1]

        indexer = _indexer(self.N_HEADS)
        if num_heads != self.N_HEADS:
            indexer.linear_gate = torch.nn.Linear(128, self.N_HEADS, bias=False)
        with mock.patch.object(
            dsa_indexer, "resolve_fp8_mqa_logits_fn", lambda: fp8_mqa_logits
        ):
            indexer._mqa_logits(*self._args(num_heads))
        return seen["heads"]

    def _fp4_heads_seen(self, num_heads):
        seen = {}

        def fp8_fp4_mqa_logits(q, kv, weights, ks, ke, clean_logits):
            seen["heads"] = q[0].shape[1], q[1].shape[1], weights.shape[1]

        indexer = _indexer(self.N_HEADS, cls=Fp4Indexer)
        if num_heads != self.N_HEADS:
            indexer.linear_gate = torch.nn.Linear(128, self.N_HEADS, bias=False)
        indexer._quantize_fp4 = lambda q: (
            torch.zeros(self.TOKENS, num_heads, 64, dtype=torch.uint8),
            torch.zeros(self.TOKENS, num_heads, dtype=torch.int32),
        )
        kv = (torch.zeros(5, 64, dtype=torch.uint8), torch.zeros(5, dtype=torch.int32))
        deep_gemm = types.SimpleNamespace(fp8_fp4_mqa_logits=fp8_fp4_mqa_logits)
        args = list(self._args(num_heads))
        args[1] = kv
        with mock.patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            indexer._mqa_logits(*args)
        return seen["heads"]

    def test_full_heads_still_pad_to_32(self):
        self.assertEqual(self._fp8_heads_seen(self.N_HEADS), (32, 32))
        self.assertEqual(self._fp4_heads_seen(self.N_HEADS), (32, 32, 32))

    def test_flashindexer_selected_heads_are_not_padded(self):
        self.assertEqual(self._fp8_heads_seen(8), (8, 8))
        self.assertEqual(self._fp4_heads_seen(8), (8, 8, 8))


if __name__ == "__main__":
    unittest.main()
