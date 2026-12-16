import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec, patch

import torch

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.model_config import (
    get_num_indexer_layers,
    kimi_indexer_layer_ids,
)
from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _broadcast_indexer_topk_from_rank0,
    _skips_eager_idle,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
    forward_dsa_indexer_for_mha,
)
from sglang.srt.state_capturer.base import BaseDeviceCache
from sglang.srt.state_capturer.indexer_topk import (
    _check_attention_layout,
    _create_indexer_capturer_raw,
    maybe_capture_shared_indexer_topk,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"
_CAPTURER = "sglang.srt.state_capturer.indexer_topk"
_MHA = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha"
_TOPK_BACKEND = "sglang.srt.layers.attention.dsa.dsa_topk_backend"

# Positions [0, 1] of a request whose KV rows start at slot 64.
_POSITIONS = torch.tensor([[0, 1, -1]], dtype=torch.int32)
_ATTENTION_INDICES = torch.tensor([[64, 65, -1]], dtype=torch.int32)


class _FakeCapturer:
    def __init__(self, num_rows: int, num_layers: int, topk: int):
        self.device_cache = BaseDeviceCache(
            max_batch_size=num_rows,
            num_layers=num_layers,
            topk_size=topk,
            device="cpu",
            name="test",
        )

    def stream_of(self, layer_id: int) -> int:
        return layer_id

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        self.device_cache.capture(layer_id, topk_indices)


class TestDSAIndexerIdle(unittest.TestCase):
    def test_capture_and_active_modes_keep_the_normal_path(self):
        for is_cuda, is_hip in ((True, False), (False, True), (False, False)):
            for mode in (ForwardMode.IDLE, ForwardMode.DECODE, ForwardMode.EXTEND):
                for capture in (False, True):
                    with (
                        self.subTest(
                            cuda=is_cuda, hip=is_hip, mode=mode, capture=capture
                        ),
                        patch(f"{_INDEXER}._is_cuda", is_cuda),
                        patch(f"{_INDEXER}._is_hip", is_hip),
                        patch(f"{_INDEXER}.get_is_capture_mode", return_value=capture),
                    ):
                        self.assertEqual(
                            _skips_eager_idle(SimpleNamespace(forward_mode=mode)),
                            (is_cuda or is_hip)
                            and mode == ForwardMode.IDLE
                            and not capture,
                        )

    def test_eager_idle_short_circuits_before_paged_mqa(self):
        for is_cuda, is_hip in ((True, False), (False, True)):
            with self.subTest(is_cuda=is_cuda, is_hip=is_hip):
                self._check_eager_idle_short_circuits(is_cuda, is_hip)

    def _check_eager_idle_short_circuits(self, is_cuda, is_hip):
        # On ROCm the idle rank of a DP2 x DCP2 server faulted in the paged
        # top-k v2 kernel when the indexer ran on its padding rows.
        indexer = SimpleNamespace(index_topk=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)

        with (
            patch(f"{_INDEXER}._is_cuda", is_cuda),
            patch(f"{_INDEXER}._is_hip", is_hip),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda result: result,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _layer_id, result: result,
            ),
        ):
            result = Indexer.forward_cuda(
                indexer,
                x=torch.empty((8, 16)),
                q_lora=torch.empty((8, 16)),
                positions=torch.empty((8,), dtype=torch.int64),
                forward_batch=batch,
                layer_id=3,
            )

        self.assertEqual(result.shape, (8, 4))
        self.assertTrue(torch.all(result == -1))


class TestDSAIndexerTopkCapture(unittest.TestCase):
    """A replay consumer reads the captured top-k as positions in the request's own
    sequence; the capturer used to receive the KV-cache indices attention reads."""

    def test_k_only_forward_captures_positions(self):
        metadata = create_autospec(DSAIndexerMetadata, instance=True)
        metadata.get_seqlens_expanded.return_value = torch.tensor([2])
        metadata.topk_transform_with_positions.return_value = (
            _ATTENTION_INDICES,
            _POSITIONS,
        )
        indexer = MagicMock(spec=Indexer)
        indexer.index_topk = 3
        indexer.dsa_enable_prefill_cp = False
        indexer._captures_topk_positions = partial(
            Indexer._captures_topk_positions, indexer
        )
        indexer._topk_transform = partial(Indexer._topk_transform, indexer)
        capturer = _FakeCapturer(num_rows=1, num_layers=2, topk=3)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, out_cache_loc=torch.zeros(1)
        )

        with (
            patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=capturer),
            patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer),
        ):
            result = Indexer._forward_cuda_k_only(
                indexer,
                torch.zeros(1, 4),
                torch.zeros(1, dtype=torch.int64),
                batch,
                1,
                None,
                metadata,
            )

        self.assertTrue(torch.equal(result, _ATTENTION_INDICES))
        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 1], _POSITIONS))

    def test_shared_layer_captures_the_previous_layers_positions(self):
        capturer = _FakeCapturer(num_rows=1, num_layers=3, topk=3)
        capturer.capture(layer_id=1, topk_indices=_POSITIONS)

        with patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer):
            result = maybe_capture_shared_indexer_topk(2, _ATTENTION_INDICES)

        self.assertIs(result, _ATTENTION_INDICES)
        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 2], _POSITIONS))

    def test_mha_forward_asks_for_indices_while_capturing(self):
        # Without indices an MHA prefill captures nothing, and its tokens return
        # the rows an earlier batch left in the capture buffer.
        run_indexer = MagicMock(return_value=_ATTENTION_INDICES)
        batch = SimpleNamespace(spec_info=None)

        with patch(f"{_MHA}.get_global_indexer_capturer", return_value=object()):
            forward_dsa_indexer_for_mha(
                run_indexer,
                hidden_states=torch.zeros(1, 4),
                q_lora=torch.zeros(1, 4),
                positions=torch.zeros(1, dtype=torch.int64),
                forward_batch=batch,
            )

        self.assertTrue(run_indexer.call_args.kwargs["return_indices"])


class TestDSATopkPositions(unittest.TestCase):
    """The captured positions and the indices attention reads come from one top-k
    selection, so a tie at the k-th score cannot split them."""

    def _transform(self, **kwargs):
        return DSATopKBackend.SGL_KERNEL.topk_transform_with_positions(
            logits=torch.zeros(1, 128), lengths=torch.tensor([66]), topk=3, **kwargs
        )

    def test_ragged_positions_are_the_output_minus_its_offset(self):
        with patch(
            f"{_TOPK_BACKEND}._topk_transform_v2_ragged",
            return_value=_ATTENTION_INDICES.clone(),
        ) as select:
            result, positions = self._transform(
                topk_transform_method=TopkTransformMethod.RAGGED,
                attn_metadata=None,
                topk_indices_offset=torch.tensor([64], dtype=torch.int32),
            )

        select.assert_called_once()
        self.assertTrue(torch.equal(result, _ATTENTION_INDICES))
        self.assertTrue(torch.equal(positions, _POSITIONS))

    def test_packed_pages_are_mapped_from_the_selected_positions(self):
        # Request 1 owns pages 7 and 9 of 64 slots; position 65 is slot 1 of page 9.
        selected = torch.tensor([[0, 65, -1]], dtype=torch.int32)
        attn_metadata = SimpleNamespace(
            real_page_table=torch.tensor([[3, 4], [7, 9]], dtype=torch.int32),
            page_size=64,
            prefill_cp_sharded=False,
            token_to_batch_idx=torch.tensor([1], dtype=torch.int32),
        )
        with patch(
            f"{_TOPK_BACKEND}._topk_transform_v2_ragged", return_value=selected
        ) as select:
            result, positions = self._transform(
                topk_transform_method=TopkTransformMethod.PAGED,
                attn_metadata=attn_metadata,
                row_starts=torch.tensor([0], dtype=torch.int32),
            )

        select.assert_called_once()
        self.assertEqual(result.tolist(), [[7 * 64, 9 * 64 + 1, -1]])
        self.assertIs(positions, selected)


class TestDSAIndexerTopkCaptureUnderAttentionTp(unittest.TestCase):
    """Under plain attention TP the client gets rank 0's capture, so every rank
    attends rank 0's whole-batch top-k and only the output rank stores rows."""

    def test_capture_broadcasts_rank0_topk_only_under_attention_tp(self):
        for attn_tp_size, broadcasts in ((1, False), (2, True)):
            with (
                self.subTest(attn_tp_size=attn_tp_size),
                patch(
                    f"{_INDEXER}.get_parallel",
                    return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
                ),
                patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=object()),
                patch(f"{_INDEXER}.is_in_tc_piecewise_cuda_graph", return_value=False),
                patch(f"{_INDEXER}._broadcast_indexer_topk_from_rank0_impl") as impl,
            ):
                _broadcast_indexer_topk_from_rank0(_ATTENTION_INDICES)

            self.assertEqual(impl.called, broadcasts)

    def test_capture_keeps_the_indexer_rows_whole_on_every_rank(self):
        # Rows split across ranks leave the output rank with its own rows only.
        indexer = MagicMock(spec=Indexer)
        indexer.dsa_enable_prefill_cp = False
        batch = SimpleNamespace(attn_cp_metadata=None)
        group = SimpleNamespace(rank_in_group=0)
        split_rows = partial(
            Indexer._indexer_tp_split, indexer, batch, 8, shard_q_bounds=[0, 4, 8]
        )

        with patch(
            f"{_INDEXER}.get_parallel",
            return_value=SimpleNamespace(attn_tp_group=group),
        ):
            with patch(f"{_INDEXER}.get_global_indexer_capturer", return_value=None):
                self.assertIsNotNone(split_rows())
            with patch(
                f"{_INDEXER}.get_global_indexer_capturer", return_value=object()
            ):
                self.assertIsNone(split_rows())

    def test_shared_layer_stores_nothing_off_the_output_rank(self):
        capturer = SimpleNamespace(device_cache=None)

        with patch(f"{_CAPTURER}.get_global_indexer_capturer", return_value=capturer):
            result = maybe_capture_shared_indexer_topk(2, _ATTENTION_INDICES)

        self.assertIs(result, _ATTENTION_INDICES)

    def test_attention_tp_layouts_without_a_rank0_broadcast_are_rejected(self):
        def parallel(**overrides):
            layout = dict(attn_tp_size=2, attn_dp_enabled=False, attn_dcp_size=1)
            layout.update(overrides)
            return SimpleNamespace(**layout)

        rejected = (
            ("non-DSA model", parallel(), False, False),
            ("ROCm", parallel(), True, True),
            ("TP inside DP attention", parallel(attn_dp_enabled=True), True, False),
            ("DCP", parallel(attn_dcp_size=2), True, False),
        )
        for name, layout, is_dsa, on_hip in rejected:
            with (
                self.subTest(name),
                patch(f"{_CAPTURER}.get_parallel", return_value=layout),
                patch(f"{_CAPTURER}.is_deepseek_dsa", return_value=is_dsa),
                patch(f"{_CAPTURER}.is_hip", return_value=on_hip),
                self.assertRaisesRegex(ValueError, "attention TP"),
            ):
                _check_attention_layout(None, "cuda")

        with (
            patch(f"{_CAPTURER}.get_parallel", return_value=parallel()),
            patch(f"{_CAPTURER}.is_deepseek_dsa", return_value=True),
            patch(f"{_CAPTURER}.is_hip", return_value=False),
        ):
            _check_attention_layout(None, "cuda")


class TestKimiIndexerTopkStreams(unittest.TestCase):
    """Kimi-K3.1 runs an indexer on its DSA layers only, so the returned top-k
    has one stream per DSA layer, in layer order, and none for the KDA layers."""

    def test_capture_streams_count_only_the_dsa_layers(self):
        # Config layer numbers are 1-based: layers 1 and 3 (0-based) are DSA.
        config = KimiLinearConfig(
            num_hidden_layers=4,
            linear_attn_config={"kda_layers": [1, 3], "full_attn_layers": [2, 4]},
            dsa_config={
                "dsa_layers": [2, 4],
                "index_topk": 3,
                "index_num_heads": 2,
                "index_head_dim": 4,
            },
        )
        self.assertEqual(get_num_indexer_layers(config), 2)

        with (
            patch(
                f"{_CAPTURER}.get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=1, launches_before_result=False
                ),
            ),
            patch(f"{_CAPTURER}.is_scheduler_io_rank", return_value=True),
            patch("sglang.srt.state_capturer.base.BaseHostCache"),
        ):
            capturer = _create_indexer_capturer_raw(
                enable=True,
                num_indexer_layers=get_num_indexer_layers(config),
                index_topk=3,
                num_tokens=1,
                max_running_requests=1,
                device="cpu",
                layer_ids=kimi_indexer_layer_ids(config),
            )
        capturer.capture(layer_id=3, topk_indices=_POSITIONS)

        self.assertEqual(capturer.device_cache.buffer.shape[1], 2)
        self.assertTrue(torch.equal(capturer.device_cache.buffer[:, 1], _POSITIONS))


if __name__ == "__main__":
    unittest.main()
