"""RoutedExpertsCapturer: DeepEP-family backend recognition, capture width,
the output-rank host cache, and rows relayed between pipeline stages."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.srt.state_capturer import base as base_mod
from sglang.srt.state_capturer import routed_experts as re_mod
from sglang.srt.state_capturer.base import BaseDeviceCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _scatter_follows_the_patched_a2a_backend(test_case):
    """Make is_moe_input_scattered_across_dp_ranks depend only on the patched A2A backend."""
    patches = (
        mock.patch.object(
            moe_utils,
            "get_moe_a2a_backend",
            side_effect=lambda: re_mod.get_moe_a2a_backend(),
        ),
        mock.patch.object(
            moe_utils,
            "should_use_flashinfer_cutlass_moe_fp4_allgather",
            return_value=False,
        ),
        mock.patch.object(
            moe_utils, "get_parallel", return_value=SimpleNamespace(dwdp_size=1)
        ),
    )
    for patcher in patches:
        patcher.start()
        test_case.addCleanup(patcher.stop)


class TestGetLocalSliceBackendBranch(CustomTestCase):
    T, L, K = 16, 3, 4

    def setUp(self):
        super().setUp()
        _scatter_follows_the_patched_a2a_backend(self)

    def _capturer(self):
        cap = object.__new__(re_mod.RoutedExpertsCapturer)
        buf = torch.arange(self.T * self.L * self.K, dtype=torch.int32).reshape(
            self.T, self.L, self.K
        )
        cap.device_cache = SimpleNamespace(buffer=buf)
        cap.topk_size = self.K
        cap.stage_start_layer, cap.stage_end_layer = 0, self.L
        return cap, buf

    def _slice(self, cap, n_local):
        fb = SimpleNamespace(out_cache_loc=torch.empty(n_local))
        return cap._get_local_slice(fb, can_run_graph=False, cuda_graph_batch=None)

    def test_deepep_v2_reads_buffer_head(self):
        cap, buf = self._capturer()
        with (
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("deepep_v2")
            ),
        ):
            out = self._slice(cap, n_local=5)
        self.assertTrue(torch.equal(out, buf[0:5, :, : self.K]))

    def test_tp_moe_reads_global_offset(self):
        cap, buf = self._capturer()
        with (
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("none")
            ),
            mock.patch.object(re_mod, "get_dp_local_slice_cpu", return_value=(6, 4)),
        ):
            out = self._slice(cap, n_local=999)
        self.assertTrue(torch.equal(out, buf[6:10, :, : self.K]))

    def test_dp_local_a2a_preserves_routes_on_nonzero_dp_rank(self):
        """DP-local routing must not read the zero-filled global-offset region."""
        for backend in ("flashinfer_nvlink_one_sided", "flashinfer_megamoe", "megamoe"):
            for can_run_graph in (False, True):
                with self.subTest(backend=backend, cuda_graph=can_run_graph):
                    cap, buf = self._capturer()
                    expected = buf[:3].clone()
                    buf[3:].zero_()
                    with (
                        mock.patch.object(
                            re_mod, "is_dp_attention_enabled", return_value=True
                        ),
                        mock.patch.object(
                            re_mod,
                            "get_moe_a2a_backend",
                            return_value=MoeA2ABackend(backend),
                        ),
                        mock.patch.object(
                            re_mod, "get_dp_local_slice_cpu", return_value=(8, 3)
                        ),
                    ):
                        out = cap._get_local_slice(
                            SimpleNamespace(out_cache_loc=torch.empty(3)),
                            can_run_graph=can_run_graph,
                            cuda_graph_batch=4 if can_run_graph else None,
                        )
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)


class TestCaptureRoutedIdsOnly(CustomTestCase):
    TOPK_SIZE = 3

    def setUp(self):
        super().setUp()
        _scatter_follows_the_patched_a2a_backend(self)

    def _capturer(self):
        cap = object.__new__(re_mod.RoutedExpertsCapturer)
        cap.num_shared_columns = 1
        cap.device_cache = BaseDeviceCache(
            max_batch_size=8,
            num_layers=2,
            topk_size=self.TOPK_SIZE + 1,
            device="cpu",
            name="routed_experts",
        )
        cap.device_topk_size = self.TOPK_SIZE + 1
        cap.gather_buffer = torch.empty((8, self.TOPK_SIZE + 1), dtype=torch.int32)
        cap.stage_start_layer, cap.stage_end_layer = 0, 2
        return cap

    def _capture(self, cap, ids, backend):
        with (
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend(backend)
            ),
            mock.patch.object(
                re_mod,
                "attn_tp_all_gather_into_tensor",
                side_effect=lambda out, inp: out.copy_(inp),
            ),
            mock.patch.object(
                re_mod, "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
            ),
        ):
            cap.capture(layer_id=1, topk_indices=ids)

    def test_routed_only_ids_fill_the_routed_columns(self):
        """Routed-only capture must fill the routed columns, including scattered a2a."""
        ids = torch.arange(4 * self.TOPK_SIZE, dtype=torch.int32).view(4, -1)
        for backend in ("none", "deepep"):
            with self.subTest(backend=backend):
                cap = self._capturer()
                self._capture(cap, ids, backend)
                self.assertTrue(
                    torch.equal(cap.device_cache.buffer[:4, 1, : self.TOPK_SIZE], ids)
                )

    def test_tbo_children_write_their_parent_rows(self):
        """Children must not overwrite each other, even when padded to a common length."""
        cap = self._capturer()
        for token_range, value in (((0, 1), 1), ((1, 4), 2)):
            ids = torch.full((3, self.TOPK_SIZE), value, dtype=torch.int32)
            with forward_context(
                ForwardContext(attn_backend=None, tbo_parent_token_range=token_range)
            ):
                self._capture(cap, ids, "deepep")
        self.assertEqual(cap.device_cache.buffer[:4, 1, 0].tolist(), [1, 2, 2, 2])

    def _read_non_ep_dp_tbo(self, rank, parent_sizes, split):
        """Capture both gathered children on ``rank`` and read back its parent rows."""
        cap = self._capturer()
        cap.device_cache.buffer.fill_(-7)
        cap.topk_size = self.TOPK_SIZE
        ranges = [
            [(0, split[r]), (split[r], size)] for r, size in enumerate(parent_sizes)
        ]
        padded = [max(e - s for s, e in rank_ranges) for rank_ranges in ranges]
        offset = sum(parent_sizes[:rank])
        with (
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("none")
            ),
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(re_mod, "get_dp_global_num_tokens", return_value=padded),
            mock.patch.object(re_mod, "dp_slot_in", return_value=rank),
            mock.patch("sglang.srt.layers.dp_attention.dp_slot_in", return_value=rank),
        ):
            for child in range(2):
                gathered = []
                for r, rank_ranges in enumerate(ranges):
                    s, e = rank_ranges[child]
                    gathered += [100 * (r + 1) + i for i in range(s, e)]
                    gathered += [-1] * (padded[r] - (e - s))
                ids = torch.tensor(gathered, dtype=torch.int32)
                ids = ids.unsqueeze(1).expand(-1, self.TOPK_SIZE + 1)
                with forward_context(
                    ForwardContext(
                        attn_backend=None,
                        tbo_parent_token_range=ranges[rank][child],
                        tbo_parent_dp_offset=offset,
                    )
                ):
                    cap.capture(layer_id=1, topk_indices=ids)
            batch = SimpleNamespace(
                global_num_tokens_cpu=parent_sizes,
                original_global_num_tokens_cpu=None,
                out_cache_loc=torch.empty(parent_sizes[rank]),
            )
            return cap._get_local_slice(batch, False, None)[:, 1, 0].tolist()

    def test_non_ep_dp_tbo_reads_each_ranks_rows(self):
        """Gathered children must land where each DP rank's readback looks."""
        for parent_sizes, split in (
            ([4, 4], [2, 2]),
            ([2, 6], [1, 3]),
            ([6, 2], [4, 1]),
            ([0, 4], [0, 2]),
            ([3, 1], [3, 0]),
        ):
            for rank, size in enumerate(parent_sizes):
                with self.subTest(parent_sizes=parent_sizes, rank=rank):
                    self.assertEqual(
                        self._read_non_ep_dp_tbo(rank, parent_sizes, split),
                        [100 * (rank + 1) + i for i in range(size)],
                    )


class TestOutputRankHostCache(CustomTestCase):
    NUM_LAYERS = 3
    K = 2
    NUM_TOKENS = 16
    OUT_CACHE_LOC = torch.tensor([3, 7, 1, 12, 5])

    def _capturer(
        self,
        attn_tp_rank,
        backend="none",
        pp_rank=0,
        pp_size=1,
        stage_start_layer=0,
        stage_end_layer=None,
        num_shared_columns=0,
        layout=None,
        forcing=False,
    ):
        if stage_end_layer is None:
            stage_end_layer = self.NUM_LAYERS
        hf_text_config = SimpleNamespace(
            num_hidden_layers=self.NUM_LAYERS, num_experts_per_tok=self.K
        )
        model_config = SimpleNamespace(hf_text_config=hf_text_config)
        with (
            get_context().override_server_args(
                model_path="dummy",
                device="cpu",
                tp_size=2,
                enable_return_routed_experts=True,
            ),
            get_model().override(shared_experts=layout or SharedExpertsConfig()),
            get_parallel().override(
                num_dp_ranks=1,
                pp_rank=pp_rank,
                pp_size=pp_size,
                attn_tp_rank=attn_tp_rank,
                attn_tp_size=2,
                attn_cp_rank=0,
            ),
            mock.patch.object(
                re_mod,
                "get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=8, launches_before_result=False
                ),
            ),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend(backend)
            ),
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(
                        routed_experts_encoding="base64_int32",
                        enable_routed_experts_forcing=forcing,
                        enable_return_routed_experts=True,
                    )
                ),
            ),
            mock.patch.dict(
                base_mod.ALLOC_MEMORY_FUNCS,
                {"cpu": lambda dims, dtype, **_: torch.empty(dims, dtype=dtype)},
            ),
        ):
            kwargs = dict(
                model_config=model_config,
                num_tokens=self.NUM_TOKENS,
                max_running_requests=4,
                stage_start_layer=stage_start_layer,
                stage_end_layer=stage_end_layer,
                device="cpu",
            )
            if layout is not None:
                return re_mod.RoutedExpertsCapturer.create(**kwargs)
            return re_mod.RoutedExpertsCapturer(
                num_shared_columns=num_shared_columns, **kwargs
            )

    def _run_forward(self, cap, topk, layer_ids=None):
        with (
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=False),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("none")
            ),
        ):
            for layer_id in layer_ids or range(self.NUM_LAYERS):
                cap.capture(layer_id=layer_id, topk_indices=topk[:, layer_id])
            return cap.on_forward_end(
                SimpleNamespace(
                    out_cache_loc=self.OUT_CACHE_LOC, out_cache_loc_virtual=None
                ),
                can_run_graph=False,
                cuda_graph_batch=None,
            )

    def _read(self, cap):
        pool = SimpleNamespace(req_to_token=self.OUT_CACHE_LOC.unsqueeze(0))
        return cap.get_topk(
            req_pool_idx=0, seqlen=5, req_to_token_pool=pool, start_len=1
        )

    def test_only_output_rank_keeps_rows(self):
        """Only the rank that sends outputs to the detokenizer keeps routed
        experts; every other rank kept a device buffer and pinned a host copy
        that no one read."""
        topk = torch.randint(
            0,
            64,
            (len(self.OUT_CACHE_LOC), self.NUM_LAYERS, self.K),
            dtype=torch.int32,
        )

        output_rank = self._capturer(attn_tp_rank=0)
        self.assertTrue(output_rank.has_host_cache)
        self.assertIsNone(self._run_forward(output_rank, topk))
        self.assertTrue(torch.equal(self._read(output_rank), topk[1:4]))

        other_rank = self._capturer(attn_tp_rank=1)
        self.assertFalse(other_rank.has_host_cache)
        self.assertIsNone(other_rank.device_cache)
        self.assertIsNone(self._run_forward(other_rank, topk))
        with self.assertRaises(RuntimeError):
            self._read(other_rank)

    def test_forcing_keeps_rows_on_every_rank(self):
        """Routed-experts forcing admits, snapshots and commits session rows on
        every TP rank, so a rank that sends no outputs keeps them too."""
        topk = torch.randint(
            0,
            64,
            (len(self.OUT_CACHE_LOC), self.NUM_LAYERS, self.K),
            dtype=torch.int32,
        )
        other_rank = self._capturer(attn_tp_rank=1, forcing=True)
        self.assertTrue(other_rank.has_host_cache)
        self.assertIsNone(self._run_forward(other_rank, topk))
        self.assertTrue(torch.equal(self._read(other_rank), topk[1:4]))

    def test_shared_column_appended_after_routing_is_not_captured(self):
        """A Qwen-style layout fuses one shared expert that the MoE block
        appends after routing. The router captures routed ids only, so the
        capturer keeps routed-only rows: no shared column, nothing padded."""
        layout = SharedExpertsConfig(num_fused_shared_experts=1, appended_by_layer=True)
        topk = torch.randint(
            0,
            64,
            (len(self.OUT_CACHE_LOC), self.NUM_LAYERS, self.K),
            dtype=torch.int32,
        )
        cap = self._capturer(attn_tp_rank=0, layout=layout)
        self.assertIsNotNone(cap)
        self.assertEqual(cap.device_topk_size, self.K)
        self.assertEqual(cap.device_cache.buffer.shape[-1], self.K)
        with mock.patch.object(
            re_mod.F, "pad", side_effect=AssertionError("captured row was padded")
        ):
            self.assertIsNone(self._run_forward(cap, topk))
        self.assertTrue(torch.equal(self._read(cap), topk[1:4]))

    def test_create_sizes_the_rows_from_the_served_models_layout(self):
        for layout, shared_columns in (
            (SharedExpertsConfig(), 0),
            (SharedExpertsConfig(num_fused_shared_experts=1), 1),
            (SharedExpertsConfig(num_fused_shared_experts=1, use_waterfill=True), 1),
            (
                SharedExpertsConfig(num_fused_shared_experts=1, appended_by_layer=True),
                0,
            ),
        ):
            with self.subTest(layout=layout):
                cap = self._capturer(attn_tp_rank=0, layout=layout)
                self.assertIsNotNone(cap)
                self.assertEqual(cap.device_topk_size, self.K + shared_columns)
                self.assertEqual(
                    cap.device_cache.buffer.shape[-1], self.K + shared_columns
                )

    def test_scattered_other_rank_only_joins_the_all_gather(self):
        """Under DeepEP every rank must join each layer's all-gather, or the
        output rank hangs; the other ranks still keep no rows."""
        other_rank = self._capturer(attn_tp_rank=1, backend="deepep")
        self.assertIsNone(other_rank.device_cache)
        gathered_shapes = []
        with (
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("deepep")
            ),
            mock.patch.object(
                re_mod, "get_parallel", return_value=SimpleNamespace(attn_tp_size=2)
            ),
            mock.patch.object(
                re_mod,
                "attn_tp_all_gather_into_tensor",
                side_effect=lambda out, inp: gathered_shapes.append(tuple(out.shape)),
            ),
        ):
            for layer_id in range(self.NUM_LAYERS):
                other_rank.capture(
                    layer_id=layer_id,
                    topk_indices=torch.zeros((3, self.K), dtype=torch.int32),
                )
        self.assertEqual(gathered_shapes, [(6, self.K)] * self.NUM_LAYERS)

    def test_pipeline_stages_relay_rows_instead_of_writing_the_host_cache(self):
        """Under pipeline parallelism a stage holds only its own layers, so the
        output rank must not store its partial rows, and every stage rank,
        including ranks without a host cache, must hand its layers' rows to
        the relay, which rebuilds the full rows stage by stage."""
        topk = torch.randint(
            1,
            64,
            (len(self.OUT_CACHE_LOC), self.NUM_LAYERS, self.K),
            dtype=torch.int32,
        )
        first_stage = self._capturer(
            attn_tp_rank=0, pp_rank=0, pp_size=2, stage_end_layer=1
        )
        later_stage = self._capturer(
            attn_tp_rank=0, pp_rank=1, pp_size=2, stage_start_layer=1
        )
        relayed = None
        for cap, layer_ids in ((first_stage, [0]), (later_stage, [1, 2])):
            with self.subTest(stage_start_layer=layer_ids[0]):
                out = self._run_forward(cap, topk, layer_ids=layer_ids)
                self.assertTrue(torch.equal(out.topk, topk[:, layer_ids]))
                self.assertTrue(torch.equal(out.out_cache_loc, self.OUT_CACHE_LOC))
                relayed = re_mod.merge_pipeline_stage_rows(
                    relayed=relayed, local=out.topk, stage_start_layer=layer_ids[0]
                )
        self.assertTrue(torch.equal(relayed, topk))
        self.assertFalse(later_stage.has_host_cache)
        self.assertEqual(int(first_stage.host_cache.buffer.count_nonzero()), 0)


class TestGetDpLocalSliceCpu(CustomTestCase):
    def test_speculative_verify_scales_original_request_counts(self):
        from sglang.srt.layers import dp_attention as dp_mod

        fb = SimpleNamespace(
            global_num_tokens_cpu=[8, 12],
            original_global_num_tokens_cpu=[2, 3],
            spec_info=SimpleNamespace(num_tokens_per_req=4),
            dp_spec_prefill_coordination_applied=False,
        )
        with mock.patch.object(dp_mod, "dp_slot_in", return_value=1):
            self.assertEqual(
                dp_mod.get_dp_local_slice_cpu(
                    fb, can_run_graph=True, cuda_graph_batch=16
                ),
                (16, 12),
            )
            # Eager MAX_LEN padding overwrites global_num_tokens_cpu while
            # original_global_num_tokens_cpu keeps the unpadded request counts.
            fb.global_num_tokens_cpu = [12, 12]
            self.assertEqual(
                dp_mod.get_dp_local_slice_cpu(
                    fb, can_run_graph=False, cuda_graph_batch=None
                ),
                (12, 12),
            )

    def test_coordinated_spec_prefill_keeps_token_counts_unscaled(self):
        from sglang.srt.layers import dp_attention as dp_mod

        fb = SimpleNamespace(
            global_num_tokens_cpu=[320, 320],
            original_global_num_tokens_cpu=[300, 8],
            spec_info=SimpleNamespace(num_tokens_per_req=4),
            dp_spec_prefill_coordination_applied=True,
        )
        with mock.patch.object(dp_mod, "dp_slot_in", return_value=1):
            self.assertEqual(
                dp_mod.get_dp_local_slice_cpu(
                    fb, can_run_graph=False, cuda_graph_batch=None
                ),
                (320, 8),
            )

    def test_device_cache_sizes_for_speculative_verify_tokens(self):
        hf_text_config = SimpleNamespace(num_hidden_layers=2, num_experts_per_tok=4)
        with (
            get_parallel().override(
                num_dp_ranks=2,
                pp_rank=0,
                pp_size=1,
                attn_tp_rank=0,
                attn_tp_size=1,
                attn_cp_rank=0,
            ),
            mock.patch.object(
                re_mod,
                "get_schedule",
                return_value=SimpleNamespace(
                    chunked_prefill_size=8, launches_before_result=False
                ),
            ),
            mock.patch.object(
                re_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend("none")
            ),
            mock.patch.object(re_mod, "is_dp_attention_enabled", return_value=True),
            mock.patch.object(
                re_mod,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(
                        routed_experts_encoding="base64_int32",
                        enable_routed_experts_forcing=False,
                    )
                ),
            ),
            mock.patch.dict(
                base_mod.ALLOC_MEMORY_FUNCS,
                {"cpu": lambda dims, dtype, **_: torch.empty(dims, dtype=dtype)},
            ),
        ):
            cap = re_mod.RoutedExpertsCapturer(
                SimpleNamespace(hf_text_config=hf_text_config),
                num_tokens=16,
                max_running_requests=4,
                num_shared_columns=0,
                stage_start_layer=0,
                stage_end_layer=2,
                device="cpu",
                max_decode_tokens=4 * 4,
            )
        # 4 reqs * 4 verify tokens * 2 DP ranks = 32 > chunked_prefill_size (8) * 2
        self.assertEqual(cap.device_cache.buffer.shape[0], 32)


if __name__ == "__main__":
    unittest.main()
