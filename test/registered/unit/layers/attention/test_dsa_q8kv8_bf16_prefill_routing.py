from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.configs.model_config import is_q8_raw_fp8_nope_layout
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _validate_flashmla_sparse_q8_backend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

RAGGED = TopkTransformMethod.RAGGED
PAGED = TopkTransformMethod.PAGED


def test_q8_validator_rejects_hisparse():
    """Used to surface only once a batch of the wrong shape was formed, as an
    UnboundLocalError hours into serving; the launch flag is visible at
    construction."""
    kwargs = dict(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="tilelang",
        kv_cache_dtype=torch.bfloat16,
        kv_cache_store_fp8=False,
        qk_rope_head_dim=0,
        device_sm_major=9,
        kv_lora_rank=512,
        hisparse_enabled=True,
    )
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(**kwargs)


def test_q8_validator_rejects_an_unpacked_fp8_pool_with_rope():
    """An fp8 dtype whose pool is not stored packed stays in the raw 576-dim
    layout that the bf16 prefix gather cannot read; it previously surfaced as a
    message-less assert on the first prefix extend."""
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="tilelang",
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
            qk_rope_head_dim=64,
            device_sm_major=9,
            kv_lora_rank=512,
        )


@pytest.mark.parametrize(
    "rank,rope,decode,expected",
    [
        (512, 0, "tilelang", True),
        (256, 0, "tilelang", False),
        (512, 64, "tilelang", False),
        (512, 0, "trtllm", False),
        (512, 0, "flashmla_kv", False),
    ],
)
def test_q8_raw_fp8_layout_and_validator_agree(rank, rope, decode, expected):
    assert (
        is_q8_raw_fp8_nope_layout(
            prefill_backend="flashmla_sparse_q8",
            decode_backend=decode,
            kv_lora_rank=rank,
            qk_rope_head_dim=rope,
        )
        is expected
    )
    kwargs = dict(
        prefill_impl="flashmla_sparse_q8",
        decode_impl=decode,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_store_fp8=False,
        kv_lora_rank=rank,
        qk_rope_head_dim=rope,
        device_sm_major=9,
    )
    if expected:
        _validate_flashmla_sparse_q8_backend(**kwargs)
    else:
        with pytest.raises(ValueError, match="unsupported unpacked pool"):
            _validate_flashmla_sparse_q8_backend(**kwargs)


@pytest.mark.parametrize(
    "rank,rope,expected_dim", [(512, 0, 512), (512, 64, 656), (256, 0, 264)]
)
def test_q8_raw_fp8_pool_allocation_matches_layout_guard(rank, rope, expected_dim):
    from sglang.srt.mem_cache.kv_cache_configurator import (
        sizing_helpers as configurator,
    )

    model = SimpleNamespace(
        hf_config=SimpleNamespace(), kv_lora_rank=rank, qk_rope_head_dim=rope
    )
    execution = SimpleNamespace(
        kernel=SimpleNamespace(
            dsa_prefill_backend="flashmla_sparse_q8", dsa_decode_backend="tilelang"
        )
    )
    with (
        patch.object(configurator, "is_deepseek_dsa", return_value=True),
        patch.object(configurator, "_is_hip", False),
        patch.object(configurator, "get_exec", return_value=execution),
        patch.object(
            configurator,
            "get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="null"),
        ),
    ):
        assert (
            configurator.calculate_mla_kv_cache_dim(
                model_config=model, kv_cache_dtype=torch.float8_e4m3fn
            )
            == expected_dim
        )


def _make_padder():
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend._q8kv8_topk_pad_buf = None
    backend._q8kv8_topk_pad_width = None
    return backend


def test_pad_topk_width_pads_kpool_width_with_minus_one():
    indices = torch.arange(2 * 2051, dtype=torch.int32).view(2, 2051)
    padded = _make_padder()._pad_topk_width_buffered(indices, multiple=128)
    assert padded.shape == (2, 2176) and padded.is_contiguous()
    assert torch.equal(padded[:, :2051], indices)
    assert (padded[:, 2051:] == -1).all()


def test_pad_topk_width_reuses_the_buffer_without_leaking_stale_ids():
    """The pad columns are -1-filled once at allocation and never rewritten, so a
    later call with fewer rows must still read -1 there rather than ids left by
    an earlier, larger call."""
    padder = _make_padder()
    first = padder._pad_topk_width_buffered(
        torch.full((4, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert (first[:, 2051:] == -1).all()
    buf = padder._q8kv8_topk_pad_buf
    second = padder._pad_topk_width_buffered(
        torch.full((2, 2051), 9, dtype=torch.int32), multiple=128
    )
    assert padder._q8kv8_topk_pad_buf is buf, "fewer rows must not reallocate"
    assert (second[:, :2051] == 9).all()
    assert (second[:, 2051:] == -1).all()


def test_pad_topk_width_does_not_share_a_buffer_across_different_real_widths():
    """Two different real widths can pad to the same total: 2051 and 2100 both
    round to 2176 at multiple=128. Reusing the buffer across them would leave the
    wider call's real ids in columns the narrower call must read as padding, and
    the SM90 kernel's -1 clamp would consume them as genuine top-k indices."""
    padder = _make_padder()
    wide = padder._pad_topk_width_buffered(
        torch.arange(1, 2100 + 1, dtype=torch.int32).unsqueeze(0), multiple=128
    )
    assert wide.shape == (1, 2176)
    narrow = padder._pad_topk_width_buffered(
        torch.full((1, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert narrow.shape == (1, 2176)
    assert (narrow[:, :2051] == 7).all()
    assert (narrow[:, 2051:] == -1).all(), (
        "stale ids from the wider call leaked into the pad band"
    )


def test_kpool_tail_guard_still_rejects_q8_over_a_packed_fp8_pool():
    """Gathering packed fp8 rows through kpool tail columns is untested, so the
    guard must stay in force there even though q8 prefill is admitted on bf16."""
    backend = SimpleNamespace(
        dsa_index_kpool=4, device_sm_major=9, dsa_kv_cache_store_fp8=True
    )
    indices = torch.full((2, 2051), -1, dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
            backend, indices, "flashmla_sparse_q8", "prefill"
        )


class TestSailSparseQ8Routing(CustomTestCase):
    def setUp(self):
        from sglang.srt.hardware_backend.sail.attention import flash_mla

        self.flash = flash_mla
        wheel = SimpleNamespace(
            QuantizedAttentionConfig=lambda **kwargs: kwargs,
            flash_mla_sparse_quantized_fwd=lambda **kwargs: None,
            flash_mla_sparse_quantized_decode_fwd=lambda **kwargs: None,
        )
        for name, value in (("_flashmla", wheel), ("_import_error", None)):
            stub = patch.object(flash_mla, name, value)
            stub.start()
            self.addCleanup(stub.stop)

    def _config(self, **extra):
        config = dict(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_sparse_q8",
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            device_capability=(8, 9),
        )
        config.update(extra)
        return config

    def test_raw_decode_and_bf16_prefill_have_distinct_layout_contracts(self):
        self.flash.validate_sail_flashmla_sparse_q8(**self._config())
        self.flash.validate_sail_flashmla_sparse_q8(
            **self._config(
                decode_impl="flashmla_kv",
                kv_cache_dtype=torch.bfloat16,
            )
        )
        for extra in (
            {"kv_cache_store_fp8": True},
            {"kv_cache_dtype": torch.bfloat16},
            {"device_capability": (9, 0)},
            {"replicated_dcp": True},
            {"hisparse_enabled": True},
            {"dsa_index_topk": 2050},
            {"dsa_index_kpool": 4},
            {"mixed_chunk_enabled": True},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.flash.validate_sail_flashmla_sparse_q8(**self._config(**extra))

    def test_missing_decode_export_fails_at_validation(self):
        self.flash._flashmla.flash_mla_sparse_quantized_decode_fwd = None
        with self.assertRaisesRegex(RuntimeError, "quantized_decode_fwd"):
            self.flash.validate_sail_flashmla_sparse_q8(**self._config())

    def test_raw_fp8_prefill_keeps_paged_indices_and_sharded_prefill_stays_ragged(self):
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        # The SAIL method delegates sharded and BF16 cases to the base implementation.
        for dtype, sharded, expected in (
            (torch.float8_e4m3fn, False, PAGED),
            (torch.float8_e4m3fn, True, RAGGED),
            (torch.bfloat16, False, RAGGED),
        ):
            inputs = Mock(
                spec=SailDeepseekSparseAttnBackend,
                dsa_prefill_impl="flashmla_sparse_q8",
                dsa_kv_cache_store_fp8=False,
                kv_cache_dtype=dtype,
                dsa_shards_index_k=sharded,
            )
            for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                with self.subTest(dtype=dtype, sharded=sharded, mode=mode):
                    self.assertEqual(
                        SailDeepseekSparseAttnBackend.get_topk_transform_method(
                            inputs, mode
                        ),
                        expected,
                    )

    def test_decode_refreshes_stable_fp8_q_buffer(self):
        def decode(q, kv, indices, sm_scale, **kwargs):
            return q.to(torch.bfloat16)[..., :512], kwargs["topk_length"]

        self.flash._flashmla.flash_mla_sparse_quantized_decode_fwd = decode
        q_buf = torch.empty((4, 2, 576), dtype=torch.float8_e4m3fn)
        address = q_buf.data_ptr()
        lengths = torch.tensor([2, 1], dtype=torch.int32)
        for value in (1.0, 2.0):
            q = torch.full((2, 2, 576), value, dtype=torch.bfloat16)
            out, lse = self.flash.forward_sail_flashmla_sparse_q8_decode(
                q,
                torch.zeros((3, 576), dtype=torch.float8_e4m3fn),
                torch.zeros((2, 64), dtype=torch.int32),
                kv_dim=576,
                sm_scale=0.1,
                v_head_dim=512,
                topk_length=lengths,
                q_graph_buf=q_buf,
                dcp_partial=True,
            )
            self.assertEqual(q_buf.data_ptr(), address)
            torch.testing.assert_close(q_buf[:2].float(), q.float(), rtol=0, atol=0)
            torch.testing.assert_close(out, q[..., :512], rtol=0, atol=0)
            self.assertIs(lse, lengths)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
