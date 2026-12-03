"""Unit tests for the Ascend DSv4 C4 indexer backend mixin."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as dsv4,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    C4IndexerAscendBackendMixin,
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _backend(**attrs):
    backend = DeepseekV4AscendAttnBackend.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_index_topk = 2
    backend.page_size = 16
    backend.forward_metadata = dsv4.ForwardMetadata()
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _fb(**attrs) -> Any:
    """A namespace-shaped forward-batch stand-in."""
    return SimpleNamespace(**attrs)


def _metadata(backend: DeepseekV4AscendAttnBackend) -> Any:
    """The backend's metadata, typed loosely as the template keeps it."""
    return backend.forward_metadata


class TestInitForwardMetadataIndexer(CustomTestCase):
    def test_returns_none(self):
        self.assertIsNone(
            C4IndexerAscendBackendMixin.init_forward_metadata_indexer(
                _backend(), MagicMock()
            )
        )


class TestCpLocalPositions(CustomTestCase):
    def test_uses_cp_local_when_present(self):
        backend = _backend()
        local = torch.tensor([1, 2])
        fb = _fb(dsv4_cp_local_positions=local, positions=torch.tensor([9]))
        self.assertIs(backend._cp_local_positions(fb), local)

    def test_falls_back_to_positions(self):
        backend = _backend()
        pos = torch.tensor([9])
        fb = _fb(positions=pos)
        self.assertIs(backend._cp_local_positions(fb), pos)


class TestCanUseIndexerMultiStream(CustomTestCase):
    def test_reads_env(self):
        backend = _backend()
        with patch.object(
            dsv4.envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=True
        ):
            self.assertTrue(backend._can_use_indexer_multi_stream())
        with patch.object(
            dsv4.envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=False
        ):
            self.assertFalse(backend._can_use_indexer_multi_stream())


class TestGetNpuIndexerQStream(CustomTestCase):
    def test_caches_stream(self):
        backend = _backend()
        sentinel = object()
        with patch.object(
            torch,
            "npu",
            SimpleNamespace(Stream=MagicMock(return_value=sentinel)),
            create=True,
        ):
            first = backend._get_npu_indexer_q_stream()
            second = backend._get_npu_indexer_q_stream()
        self.assertIs(first, sentinel)
        self.assertIs(second, sentinel)


class TestEnsureNpuC4Indexer(CustomTestCase):
    def test_arch35_sets_float8_and_registers_hadamard(self):
        backend = _backend()
        indexer = SimpleNamespace(
            compressor=SimpleNamespace(li_kv_dtype=None),
            hadamard_matrix=None,
            head_dim=4,
        )
        indexer.register_buffer = lambda name, tensor, persistent=False: setattr(
            indexer, name, tensor
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=True):
            backend._ensure_npu_c4_indexer(indexer, torch.device("cpu"))
        self.assertEqual(indexer.compressor.li_kv_dtype, "float8")
        self.assertEqual(indexer.hadamard_matrix.shape, (4, 4))

    def test_pre_arch35_sets_int8(self):
        backend = _backend()
        existing = torch.eye(4)
        indexer = SimpleNamespace(
            compressor=SimpleNamespace(li_kv_dtype=None),
            hadamard_matrix=existing,
            head_dim=4,
        )
        with patch.object(dsv4, "is_npu_arch35", return_value=False):
            backend._ensure_npu_c4_indexer(indexer, torch.device("cpu"))
        self.assertEqual(indexer.compressor.li_kv_dtype, "int8")
        self.assertIs(indexer.hadamard_matrix, existing)


class TestForwardPrepare(CustomTestCase):
    def test_calls_compute_q_and_compressor(self):
        backend = _backend()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        q, weights = backend._forward_prepare(
            indexer, torch.zeros(2, 4), torch.zeros(2, 4), _fb()
        )
        self.assertEqual(q.shape, (2, 1, 4))
        self.assertTrue(torch.equal(weights, torch.ones(2, 1) * 0.5 * 2**-0.5))
        indexer.compressor.assert_called_once()

    def test_skip_compressor(self):
        backend = _backend()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        backend._forward_prepare(
            indexer,
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            _fb(),
            skip_compressor=True,
        )
        indexer.compressor.assert_not_called()


class _FakeStream:
    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass

    def record_stream(self, stream):
        pass


class TestForwardPrepareMultiStream(CustomTestCase):
    def test_runs_on_streams(self):
        backend = _backend()
        backend._npu_indexer_q_stream_obj = _FakeStream()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        ctx = MagicMock()
        npu_ns = SimpleNamespace(
            current_stream=MagicMock(return_value=_FakeStream()),
            stream=MagicMock(return_value=ctx),
        )
        with (
            patch.object(torch, "npu", npu_ns, create=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_indexer_weight_stream",
                return_value=_FakeStream(),
            ),
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        ):
            q, weights = backend._forward_prepare_multi_stream(
                indexer,
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                _fb(),
                q_lora_ready=None,
            )
        self.assertEqual(q.shape, (2, 1, 4))
        indexer.compressor.assert_called_once()

    def test_waits_for_q_lora_event(self):
        backend = _backend()
        backend._npu_indexer_q_stream_obj = _FakeStream()
        backend._compute_q_npu = MagicMock(return_value=torch.zeros(2, 1, 4))
        indexer = SimpleNamespace(
            weights_proj=MagicMock(return_value=(torch.ones(2, 1), None)),
            softmax_scale=0.5,
            n_heads=2,
            compressor=MagicMock(),
        )
        ctx = MagicMock()
        npu_ns = SimpleNamespace(
            current_stream=MagicMock(return_value=_FakeStream()),
            stream=MagicMock(return_value=ctx),
        )
        event = object()
        with (
            patch.object(torch, "npu", npu_ns, create=True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.get_indexer_weight_stream",
                return_value=_FakeStream(),
            ),
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        ):
            backend._forward_prepare_multi_stream(
                indexer,
                torch.zeros(2, 4),
                torch.zeros(2, 4),
                _fb(),
                q_lora_ready=event,
                skip_compressor=True,
            )
        indexer.compressor.assert_not_called()


class TestComputeQNpu(CustomTestCase):
    def test_projects_rotates_and_hashes(self):
        backend = _backend()
        backend._cp_local_positions = MagicMock(return_value=torch.zeros(2))
        indexer = SimpleNamespace(
            wq_b=MagicMock(return_value=(torch.ones(2, 8), None)),
            n_local_heads=2,
            head_dim=4,
            rope_head_dim=2,
            freqs_cis=torch.zeros(2),
            rotary_emb=None,
            hadamard_matrix=torch.eye(4),
        )
        with (
            patch.object(
                dsv4, "rope_cos_sin", return_value=(torch.ones(2, 1), torch.ones(2, 1))
            ),
            patch.object(dsv4.Dsv4NpuRoPE, "apply_rotary_mul_inplace") as rotate,
        ):
            q = backend._compute_q_npu(indexer, torch.zeros(2, 8), _fb())
        self.assertEqual(q.shape, (2, 2, 4))
        rotate.assert_called_once()

    def test_projects_with_rotary_emb_attr(self):
        backend = _backend()
        backend._cp_local_positions = MagicMock(return_value=torch.zeros(2))
        indexer = SimpleNamespace(
            wq_b=MagicMock(return_value=(torch.ones(2, 8), None)),
            n_local_heads=2,
            head_dim=4,
            rope_head_dim=2,
            freqs_cis=torch.zeros(2),
            rotary_emb=object(),
            hadamard_matrix=torch.eye(4),
        )
        with (
            patch.object(
                dsv4, "rope_cos_sin", return_value=(torch.ones(2, 1), torch.ones(2, 1))
            ) as rope,
            patch.object(dsv4.Dsv4NpuRoPE, "apply_rotary_mul_inplace"),
        ):
            backend._compute_q_npu(indexer, torch.zeros(2, 8), _fb())
        # rotary_emb passed through
        self.assertIsNotNone(rope.call_args.args[1])


class TestForwardIndexer(CustomTestCase):
    def _indexer(self, li_kv_dtype):
        return SimpleNamespace(
            layer_id=0,
            compressor=SimpleNamespace(ratio=4, li_kv_dtype=li_kv_dtype),
        )

    def test_quant_empty_batch_returns_neg_ones(self):
        backend = _backend()
        x = torch.zeros(0, 4)
        out = backend._forward_indexer(
            self._indexer("int8"),
            x,
            torch.zeros(0, 1, 4),
            torch.zeros(0, 1),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        self.assertEqual(out.shape, (0, 2))
        self.assertEqual(out.dtype, torch.int32)

    def test_quant_idle_returns_neg_ones(self):
        backend = _backend()
        out = backend._forward_indexer(
            self._indexer("float8"),
            torch.zeros(2, 4),
            torch.zeros(2, 1, 4),
            torch.zeros(2, 1),
            _fb(forward_mode=ForwardMode.IDLE),
        )
        self.assertTrue(torch.all(out == -1))

    def test_quant_uses_fused(self):
        backend = _backend()
        backend._forward_npu_fused = MagicMock(return_value="topk")
        backend.token_to_kv_pool = MagicMock()
        out = backend._forward_indexer(
            self._indexer("int8"),
            torch.zeros(2, 4),
            torch.zeros(2, 1, 4),
            torch.zeros(2, 1),
            _fb(forward_mode=ForwardMode.EXTEND),
        )
        self.assertEqual(out, "topk")
        backend._forward_npu_fused.assert_called_once()

    def _bf16_setup(self, mode):
        backend = _backend()
        _metadata(backend).c4_page_table = torch.zeros(1, 4, dtype=torch.int32)
        backend.token_to_kv_pool = MagicMock()
        # kv_indices selects two compressed rows per request.
        backend.token_to_kv_pool.get_compress_buffer.return_value = torch.zeros(2, 1, 4)
        return backend

    def test_bf16_prefill_topk(self):
        backend = self._bf16_setup(ForwardMode.EXTEND)
        q = torch.randn(8, 2, 4)
        weights = torch.randn(8, 2)
        fb = _fb(
            seq_lens_cpu=[8],
            seq_lens=torch.tensor([8], dtype=torch.int32),
            forward_mode=ForwardMode.EXTEND,
        )
        with patch.object(
            dsv4, "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
        ):
            out = backend._forward_indexer(self._indexer("bf16"), q, q, weights, fb)
        self.assertEqual(out.shape, (8, 2))
        self.assertEqual(out.dtype, torch.int32)

    def test_bf16_decode_topk(self):
        backend = self._bf16_setup(ForwardMode.DECODE)
        q = torch.randn(1, 2, 4)
        weights = torch.randn(1, 2)
        fb = _fb(
            seq_lens_cpu=[8],
            seq_lens=torch.tensor([8], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
        )
        with patch.object(
            dsv4, "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
        ):
            out = backend._forward_indexer(self._indexer("bf16"), q, q, weights, fb)
        self.assertEqual(out.shape, (1, 2))


class TestForwardNpuFused(CustomTestCase):
    def _backend(self):
        backend = _backend()
        metadata = _metadata(backend)
        metadata.kernel_metadata = {"li_quant_metadata": object()}
        metadata.actual_seq_lengths_kv = torch.tensor([8], dtype=torch.int32)
        metadata.actual_seq_lengths_q_pa = torch.tensor([0, 8], dtype=torch.int32)
        metadata.c4_page_table = torch.zeros(1, 4, dtype=torch.int32)
        return backend

    def test_fp8_k_uses_block_quant(self):
        backend = self._backend()
        indexer = SimpleNamespace(
            n_heads=2, head_dim=4, compressor=SimpleNamespace(ratio=4)
        )
        q = torch.randn(8, 2, 4)
        k = torch.zeros(4, 1, 4, dtype=torch.float8_e4m3fn)
        k_scale = torch.ones(1, 1)
        with (
            patch.object(
                dsv4.npu_quant_ops,
                "dynamic_block_quant",
                return_value=(
                    torch.zeros(32, 4, dtype=torch.float8_e4m3fn),
                    torch.ones(16, 2),
                ),
            ) as block_quant,
            patch.object(
                dsv4.npu_indexer_ops,
                "quant_lightning_indexer",
                return_value=(torch.zeros(8, 2, dtype=torch.int32), None),
            ) as kernel,
        ):
            out = backend._forward_npu_fused(
                indexer, q, k, k_scale, torch.zeros(8, 2), _fb()
            )
        block_quant.assert_called_once()
        kernel.assert_called_once()
        self.assertEqual(out.shape, (8, 2))

    def test_int8_k_uses_dynamic_quant(self):
        backend = self._backend()
        indexer = SimpleNamespace(
            n_heads=2, head_dim=4, compressor=SimpleNamespace(ratio=4)
        )
        q = torch.randn(8, 2, 4)
        k = torch.zeros(4, 1, 4, dtype=torch.int8)
        k_scale = torch.ones(1, 1)
        with (
            patch.object(
                dsv4.npu_quant_ops,
                "dynamic_quant",
                return_value=(torch.zeros(8, 2, 4, dtype=torch.int8), torch.ones(8, 2)),
            ) as quant,
            patch.object(
                dsv4.npu_indexer_ops,
                "quant_lightning_indexer",
                return_value=(torch.zeros(8, 2, dtype=torch.int32), None),
            ),
        ):
            backend._forward_npu_fused(indexer, q, k, k_scale, torch.zeros(8, 2), _fb())
        quant.assert_called_once()


class TestForwardC4Indexer(CustomTestCase):
    def _backend(self):
        backend = _backend()
        backend._ensure_npu_c4_indexer = MagicMock()
        backend._forward_prepare = MagicMock(
            return_value=(torch.zeros(2, 1, 4), torch.zeros(2, 1))
        )
        backend._forward_indexer = MagicMock(return_value="topk")
        return backend

    def test_idle_returns(self):
        backend = self._backend()
        backend.forward_c4_indexer(
            x=torch.zeros(2, 4),
            q_lora=torch.zeros(2, 4),
            forward_batch=_fb(forward_mode=ForwardMode.IDLE),
        )
        backend._forward_prepare.assert_not_called()

    def test_normal_path_captures_topk(self):
        backend = self._backend()
        backend.token_to_kv_pool = MagicMock()
        backend.token_to_kv_pool.layer_mapping = {
            0: SimpleNamespace(compress_layer_id=5)
        }
        with patch.object(dsv4, "maybe_capture_indexer_topk") as capture:
            backend.forward_c4_indexer(
                x=torch.zeros(2, 4),
                q_lora=torch.zeros(2, 4),
                forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
                c4_indexer=SimpleNamespace(layer_id=0),
            )
        capture.assert_called_once_with(5, "topk")
        self.assertEqual(_metadata(backend).c4_topk_indices, "topk")

    def test_multi_stream_path(self):
        backend = self._backend()
        backend._can_use_indexer_multi_stream = MagicMock(return_value=True)
        backend._forward_prepare_multi_stream = MagicMock(
            return_value=(torch.zeros(2, 1, 4), torch.zeros(2, 1))
        )
        backend.token_to_kv_pool = MagicMock()
        backend.token_to_kv_pool.layer_mapping = {
            0: SimpleNamespace(compress_layer_id=5)
        }
        with patch.object(dsv4, "maybe_capture_indexer_topk"):
            backend.forward_c4_indexer(
                x=torch.zeros(2, 4),
                q_lora=torch.zeros(2, 4),
                forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
                c4_indexer=SimpleNamespace(layer_id=0),
                enable_multi_stream=True,
            )
        backend._forward_prepare_multi_stream.assert_called_once()

    def test_graph_state_stages_topk(self):
        backend = self._backend()
        stage = MagicMock(return_value="staged")
        _metadata(backend).dsv4_prefill_graph_state = SimpleNamespace(stage_topk=stage)
        backend.forward_c4_indexer(
            x=torch.zeros(2, 4),
            q_lora=torch.zeros(2, 4),
            forward_batch=_fb(forward_mode=ForwardMode.EXTEND),
            c4_indexer=SimpleNamespace(layer_id=0),
        )
        stage.assert_called_once_with(0, "topk")
        self.assertEqual(_metadata(backend).c4_topk_indices, "staged")


if __name__ == "__main__":
    unittest.main()
