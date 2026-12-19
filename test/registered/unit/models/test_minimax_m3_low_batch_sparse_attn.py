"""Host-side decisions of ``SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN``: which
decode steps the low-batch kernels take, that the step's pages are listed in
every forward, and that every step they do not take runs the MSA-v1 path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse import msa_v1_backend
from sglang.srt.layers.attention.minimax_sparse.metadata import (
    MiniMaxSparseForwardMetadata,
)
from sglang.srt.models.minimax_common.nvidia.low_batch_sparse_attn import (
    layer,
    shapes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SWITCH = envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN
Backend = msa_v1_backend.MiniMaxMSAV1AttnBackend


class _Attention:
    """Stands in for ``LowBatchSparseAttention``: records its launches."""

    def __init__(self, result=("data", "scale")):
        self.listed = []
        self.ran = []
        self.result = result

    def new_step(self, num_reqs, query_len):
        return ("step", num_reqs, query_len)

    def prepare(self, step, page_table, seq_lens):
        self.listed.append((step, page_table, seq_lens))

    def run(self, step, q, idx_q, kv, index, weights):
        self.ran.append((step, weights))
        return self.result


def _backend(attention=None):
    pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(kv=lambda: ("k", "v"))
        ),
        get_main_k_scale_buffer=lambda layer_id: "ks",
        get_main_v_scale_buffer=lambda layer_id: "vs",
        get_index_k_buffer=lambda layer_id: "ik",
        get_index_k_scale_buffer=lambda layer_id: "iks",
        main_pool=SimpleNamespace(global_scale=torch.ones(1)),
    )
    backend = SimpleNamespace(
        kv_pool=pool,
        idx_head_dim=128,
        sparse_layer_ids=[3, 4, 5],
        forward_metadata=MiniMaxSparseForwardMetadata(),
        _msa_v1_num_q_heads=16,
        _msa_v1_num_kv_heads=1,
        _msa_v1_num_index_heads=1,
        _low_batch_sparse=attention,
        _low_batch_sparse_steps={},
        _low_batch_sparse_unlisted=None,
    )
    for name in (
        "_low_batch_sparse_attention",
        "_prepare_low_batch_sparse_step",
        "_run_low_batch_sparse",
    ):
        setattr(backend, name, getattr(Backend, name).__get__(backend))
    return backend


def _plans(batch_size=2, query_length=8, max_pages=64, output_mxfp8=True):
    plan = SimpleNamespace(
        batch_size=batch_size,
        query_length=query_length,
        max_pages=max_pages,
        device=torch.device("cpu"),
        page_table="page_table",
        final_seq_lens="seq_lens",
    )
    return plan, SimpleNamespace(output_mxfp8=output_mxfp8)


class TestStepSelection(CustomTestCase):
    def test_switches_are_off_by_default(self):
        self.assertFalse(SWITCH.get())
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN_CLUSTER.get())
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN_COMPARE.get())
        self.assertFalse(layer.enabled())

    def test_accepted_shapes(self):
        self.assertTrue(layer.accepts(1, 1, 1))
        self.assertTrue(layer.accepts(4, 8, shapes.MAX_PAGES))
        self.assertTrue(layer.accepts(32, 1, 64))
        self.assertFalse(layer.accepts(5, 8, 64))  # 40 rows
        self.assertFalse(layer.accepts(1, 16, 64))  # queries a request
        self.assertFalse(layer.accepts(33, 1, 64))
        self.assertFalse(layer.accepts(1, 8, shapes.MAX_PAGES + 1))
        self.assertFalse(layer.accepts(0, 8, 64))

    def test_rank_geometry(self):
        cpu = torch.device("cpu")
        self.assertEqual(
            layer.unsupported_reason(
                num_q_heads=16, num_kv_heads=1, num_index_heads=1, device=cpu
            ),
            "not a CUDA device",
        )
        cuda = SimpleNamespace(type="cuda")
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            for heads in shapes.QUERY_HEADS:
                self.assertIsNone(
                    layer.unsupported_reason(
                        num_q_heads=heads,
                        num_kv_heads=1,
                        num_index_heads=1,
                        device=cuda,
                    )
                )
            for geometry in ((64, 4, 4), (32, 2, 2), (4, 1, 1)):
                self.assertIsInstance(
                    layer.unsupported_reason(
                        num_q_heads=geometry[0],
                        num_kv_heads=geometry[1],
                        num_index_heads=geometry[2],
                        device=cuda,
                    ),
                    str,
                )
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
            self.assertEqual(
                layer.unsupported_reason(
                    num_q_heads=16, num_kv_heads=1, num_index_heads=1, device=cuda
                ),
                "not an SM100 GPU",
            )

    def test_off_builds_nothing(self):
        backend = _backend()
        backend._prepare_low_batch_sparse_step("key", *_plans())
        self.assertIs(backend._low_batch_sparse, False)
        self.assertIsNone(backend.forward_metadata.low_batch_sparse_step)

    def test_step_needs_an_mxfp8_writing_attention_plan(self):
        attention = _Attention()
        backend = _backend(attention)
        backend._prepare_low_batch_sparse_step("key", *_plans(output_mxfp8=False))
        self.assertIsNone(backend.forward_metadata.low_batch_sparse_step)
        backend._prepare_low_batch_sparse_step("key", *_plans(batch_size=5))
        self.assertIsNone(backend.forward_metadata.low_batch_sparse_step)

    def test_step_is_kept_per_graph_bucket(self):
        attention = _Attention()
        backend = _backend(attention)
        backend._prepare_low_batch_sparse_step("a", *_plans())
        first = backend.forward_metadata.low_batch_sparse_step
        self.assertEqual(first, ("step", 2, 8))
        self.assertEqual(
            backend._low_batch_sparse_unlisted, (first, "page_table", "seq_lens")
        )
        backend.forward_metadata = MiniMaxSparseForwardMetadata()
        backend._prepare_low_batch_sparse_step("a", *_plans())
        self.assertIs(backend.forward_metadata.low_batch_sparse_step, first)
        backend._prepare_low_batch_sparse_step("b", *_plans(batch_size=1))
        self.assertEqual(len(backend._low_batch_sparse_steps), 2)

    def test_rank_that_does_not_fit_warns_once_and_stays_off(self):
        backend = _backend()
        backend._msa_v1_num_q_heads = 64
        with SWITCH.override(True), self.assertLogs(msa_v1_backend.logger, "WARNING"):
            backend._prepare_low_batch_sparse_step("key", *_plans())
        self.assertIs(backend._low_batch_sparse, False)
        with SWITCH.override(True), patch.object(layer, "unsupported_reason") as again:
            backend._prepare_low_batch_sparse_step("key", *_plans())
        again.assert_not_called()
        self.assertIsNone(backend.forward_metadata.low_batch_sparse_step)


class TestForward(CustomTestCase):
    def _forward_layers(self, backend, layer_ids):
        q = torch.zeros(16, 16, 128).to(torch.float8_e4m3fn)
        idx_q = torch.zeros(16, 1, 128).to(torch.float8_e4m3fn)
        for layer_id in layer_ids:
            radix = SimpleNamespace(layer_id=layer_id, low_batch_o_proj_weights="w")
            backend._run_low_batch_sparse(q, idx_q, radix)

    def test_pages_are_listed_at_the_first_sparse_layer_of_every_forward(self):
        # A captured graph replays one forward's launches: a listing left out of
        # any forward would be missing from the graph captured from it.
        attention = _Attention()
        backend = _backend(attention)
        for _ in range(3):  # warm-up forwards, then the captured one
            backend.forward_metadata = MiniMaxSparseForwardMetadata()
            backend._prepare_low_batch_sparse_step("key", *_plans())
            self._forward_layers(backend, backend.sparse_layer_ids)
        self.assertEqual(len(attention.listed), 3)
        self.assertEqual(len(attention.ran), 9)
        step = backend.forward_metadata.low_batch_sparse_step
        self.assertEqual(attention.listed[-1], (step, "page_table", "seq_lens"))
        self.assertEqual(attention.ran[-1], (step, "w"))

    def _backend_forward(self, attention, compares=False):
        data = torch.zeros(16, 8).to(torch.float8_e4m3fn)
        calls = []
        backend = _backend(attention)
        backend.forward_metadata = MiniMaxSparseForwardMetadata(
            msa_v1_decode_plan=SimpleNamespace(batch_size=2, query_length=8),
            low_batch_sparse_step="step" if attention is not None else None,
        )
        backend._low_batch_sparse_unlisted = ("step", "page_table", "seq_lens")
        backend._run_msa_v1_decode_indexer = lambda idx_q, layer: calls.append("index")
        backend._run_msa_v1_decode_attention = lambda q, topk, layer: (
            calls.append("attend") or (data, "msa_scale")
        )
        backend._low_batch_sparse_compares = lambda: compares
        q = torch.zeros(16, 16, 128)
        radix = SimpleNamespace(layer_id=3)
        _, out = Backend._forward(
            backend, q, None, None, radix, None, False, idx_q=q[:, :1], idx_k=None
        )
        return calls, out

    def test_low_batch_kernels_replace_the_msa_launches(self):
        data = torch.zeros(16, 8).to(torch.float8_e4m3fn)
        attention = _Attention(result=(data, "scale"))
        calls, out = self._backend_forward(attention)
        self.assertEqual(calls, [])
        self.assertIs(out[0], data)
        self.assertEqual(out[1], "scale")

    def test_foreign_cache_layout_falls_back_to_the_msa_path(self):
        attention = _Attention(result=None)
        calls, out = self._backend_forward(attention)
        self.assertEqual(calls, ["index", "attend"])
        self.assertEqual(out[1], "msa_scale")

    def test_no_step_runs_the_msa_path(self):
        calls, out = self._backend_forward(None)
        self.assertEqual(calls, ["index", "attend"])

    def test_compare_also_runs_the_msa_path(self):
        data = torch.zeros(16, 8).to(torch.float8_e4m3fn)
        attention = _Attention(result=(data, "scale"))
        with patch.object(layer, "log_compare") as log:
            calls, out = self._backend_forward(attention, compares=True)
        self.assertEqual(calls, ["index", "attend"])
        log.assert_called_once()
        self.assertEqual(out[1], "scale")


if __name__ == "__main__":
    unittest.main()
