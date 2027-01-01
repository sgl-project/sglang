"""Exercise multi-layer EAGLE padding and graph replay.

Draft models simulate logits and hidden states. Worker preparation, SWA
replanning, token rotation and the GPU canary use the serving code.
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_TOKEN,
    UNKNOWN_TOKEN,
)
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.kernels.ops.speculative.multi_layer_eagle import (
    fill_draft_extend_prepare_buffers_native,
)
from sglang.srt.kv_canary.api import _attach_to_model_runner
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative import eagle_worker_common as common_mod
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as mle_mod
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleWorkerV2,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    bind_iteration,
    make_band,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import make_config, make_perturb_config
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for real multi-layer EAGLE canary checks"
)
class TestMultiLayerEagleEagerAndGraphCanary(CustomTestCase):
    def _configure_draft(self, num_steps: int):
        override = get_context().override_server_args(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=num_steps,
            speculative_num_draft_tokens=num_steps + 1,
            disable_radix_cache=True,
        )
        override.install()
        self.addCleanup(override.restore)
        get_context().override(
            "test_mle_canary",
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(bs=[]),
                decode=SimpleNamespace(bs=[]),
            ),
        )

    def _run_eager_draft_extend(
        self,
        *,
        num_steps: int,
        rank_bs_list: list[int],
        rank_idx: int = 0,
        attn_tp_size: int = 1,
        accept_lens_list: list[int] | None = None,
        corrupt_step_one: bool = False,
        fail_on_step: int | None = None,
        run_mlp_sync: bool = True,
        canary_enabled: bool = True,
    ):
        num_draft_tokens = num_steps + 1

        self._configure_draft(num_steps)
        device = torch.device("cuda")
        live_bs = rank_bs_list[rank_idx]
        dp_size = len(rank_bs_list)
        prefix_len = 6
        max_bs_any = max(max(rank_bs_list), 2)
        max_padded_tokens = (
            (max_bs_any * num_draft_tokens + attn_tp_size - 1) // attn_tp_size
        ) * attn_tp_size
        max_reqs = max(max_padded_tokens // num_draft_tokens, max_bs_any, 2) + 4
        max_seq_len = prefix_len + num_draft_tokens + 4
        num_slots = (max_reqs + 2) * max_seq_len + 200

        pool = make_req_to_token_pool(
            device, max_reqs=max_reqs, max_seq_len=max_seq_len
        )
        swa_pool = SWAKVPool(
            size=num_slots,
            size_swa=num_slots,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=16,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            device=str(device),
        )
        lut = torch.zeros(num_slots, dtype=torch.int64, device=device)
        swa_offset = 120
        usable = num_slots - swa_offset - 2
        lut[1 : 1 + usable] = torch.arange(
            1 + swa_offset, 1 + swa_offset + usable, dtype=torch.int64, device=device
        )
        swa_pool.register_mapping(lut)

        runner_ids = RunnerIds(
            req_to_token=pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=swa_pool,
            page_size=1,
            device=device,
        )

        if accept_lens_list is None:
            accept_lens_list = [min(2, num_draft_tokens)] * live_bs
        self.assertEqual(len(accept_lens_list), live_bs)

        live_tokens = live_bs * num_draft_tokens
        full_write_slots_list: list[int] = []
        all_ids_flat: list[int] = []
        all_ids_lens: list[int] = []
        orig_input_ids_list: list[int] = []
        positions_list: list[int] = []
        req_toks_per_req: list[list[int]] = []
        for r in range(live_bs):
            row_id = r + 1
            base_slot = 1 + r * (prefix_len + num_draft_tokens)
            req_slots = list(
                range(base_slot, base_slot + prefix_len + num_draft_tokens)
            )
            pool.req_to_token[row_id, : len(req_slots)] = torch.tensor(
                req_slots, dtype=torch.int32, device=device
            )
            full_write_slots_list.extend(req_slots[prefix_len:])
            base_tok = 100 + r * 30
            req_toks = [
                base_tok + i
                for i in range(prefix_len + num_draft_tokens + num_steps + 1)
            ]
            req_toks_per_req.append(req_toks)
            all_ids_flat.extend(req_toks)
            all_ids_lens.append(len(req_toks))
            for p in range(prefix_len, prefix_len + num_draft_tokens):
                orig_input_ids_list.append(req_toks[p + 1])
                positions_list.append(p)

        full_write_slots = torch.tensor(
            full_write_slots_list, dtype=torch.int64, device=device
        )
        orig_input_ids = torch.tensor(
            orig_input_ids_list, dtype=torch.int64, device=device
        )
        positions = torch.tensor(positions_list, dtype=torch.int64, device=device)

        class EagerDraft:
            _draft_canary_ctx = MultiLayerEagleWorkerV2._draft_canary_ctx
            _make_eager_step_forward_batch = (
                MultiLayerEagleWorkerV2._make_eager_step_forward_batch
            )
            _draft_step_capture_mode = MultiLayerEagleWorkerV2._draft_step_capture_mode
            _finish_staged_reads = MultiLayerEagleWorkerV2._finish_staged_reads

        worker = EagerDraft()
        worker.speculative_num_steps = num_steps
        worker.speculative_num_draft_tokens = num_draft_tokens
        worker.draft_extend_num_front_tokens = 0
        worker.topk = 1
        worker.device = device
        worker.use_rejection_sampling = False
        worker.use_fused_draft_sample = False
        worker.chain_mtp_hidden_states = True
        worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        worker.model_runner = SimpleNamespace(
            attn_backend=None,
            is_hybrid=False,
            token_to_kv_pool=swa_pool,
            req_to_token_pool=pool,
        )
        worker.draft_extend_attn_backend_list = []

        seen_steps: list[dict] = []
        step_bands: list[tuple] = []

        class _SwaDraftBackend(AttentionBackend):
            use_sliding_window_kv_pool = True

            def __init__(self):
                self.swa_stores: torch.Tensor | None = None
                self.full_table: torch.Tensor | None = None
                self.swa_table: torch.Tensor | None = None

            def get_cuda_graph_seq_len_fill_value(self) -> int:
                return 1

            def get_cpu_graph_seq_len_fill_value(self) -> int:
                return 1

            def init_forward_metadata(self, fb: ForwardBatch) -> None:
                self.swa_stores = runner_ids.write_ids(fb, IdSpaceKind.SLIDING_WINDOW)
                self.full_table = pool.req_to_token.index_select(
                    0, fb.req_pool_indices.long()
                )
                self.swa_table = lut[self.full_table.long()].to(torch.int32)

            def physical_rows(self, fb: ForwardBatch, *, sub_pool: str = "full"):
                if sub_pool == IdSpaceKind.FULL:
                    return PhysicalRows.table(self.full_table, 1)
                if sub_pool == IdSpaceKind.SLIDING_WINDOW:
                    return PhysicalRows.table(self.swa_table, 1, stores=self.swa_stores)
                return None

        class _SimulatedDraftStepModel:
            """Simulated draft step model emitting deterministic logits/hiddens."""

            def __init__(self, step_id: int):
                self.step_id = step_id

            def forward(self, input_ids, positions, forward_batch):
                vocab = 1024
                total_toks = int(input_ids.shape[0])
                logits = torch.full((total_toks, vocab), -10.0, device=device)
                if total_toks > 0:
                    logits[:, 50 + self.step_id] = 10.0
                next_hidden = torch.full(
                    (total_toks, 4), float(self.step_id + 1), device=device
                )
                return SimpleNamespace(
                    next_token_logits=logits,
                    hidden_states=next_hidden,
                    last_hidden_states=None,
                    auxiliary_device_output=None,
                )

        class _StepRunner:
            def __init__(self, step_id: int):
                self.step_id = step_id
                self.is_draft_worker = True
                self.draft_model_idx = step_id
                _hf_cfg = SimpleNamespace(architectures=None)
                _hf_cfg.get_text_config = lambda _c=_hf_cfg: _c
                self.model_config = SimpleNamespace(
                    model_is_mrope=False,
                    vocab_size=1024,
                    hf_config=_hf_cfg,
                    linear_attn_registry_result=None,
                )
                self.req_to_token_pool = pool
                self.token_to_kv_pool = swa_pool
                self.attn_backend = _SwaDraftBackend()
                if step_id == 1:
                    # Only the second step hides its SWA capability behind a wrapper.
                    self.kv_cache_dtype = torch.float16
                    self.runner_ids = runner_ids
                    self.attn_backend = HybridAttnBackend(
                        self, self.attn_backend, self.attn_backend
                    )
                self.spec_algorithm = SpeculativeAlgorithm.EAGLE
                self.shared_read_done_event = None
                self.kv_offload_fenced_on_forward_stream = False
                self.capture_head_hooks = []
                self.prefill_cuda_graph_runner = None
                self.model = _SimulatedDraftStepModel(step_id)
                if not canary_enabled:
                    self.canary_manager = None
                    return

                full_band = make_band(
                    device=device,
                    num_slots=num_slots,
                    kv_token_id_vs_position_offset=1 + step_id,
                    kind=PoolKind.FULL,
                )
                swa_band = make_band(
                    device=device,
                    num_slots=num_slots,
                    kv_token_id_vs_position_offset=1 + step_id,
                    kind=PoolKind.SWA,
                )
                step_bands.append((full_band, swa_band))
                self.canary_manager = CanaryManager(
                    backend_provider=lambda _b=self.attn_backend: _b,
                    config=make_config(
                        mode=CanaryMode.LOG,
                        enable_verify_token_assert=True,
                        enable_write_input_assert=True,
                    ),
                    perturb_config=make_perturb_config(),
                    bands=(full_band, swa_band),
                    device=device,
                    req_to_token_pool=pool,
                    launch_capacities=CanaryLaunchCapacities(
                        per_forward_verify_capacity=max(256, max_reqs * max_seq_len),
                        per_forward_write_req_capacity=max(16, max_reqs),
                        per_forward_write_entry_capacity=max(
                            128, max_padded_tokens + 16
                        ),
                    ),
                    swa_window_size=max_seq_len,
                    speculative_num_steps=num_steps,
                    is_eagle_draft_decode=True,
                    runner_label=f"draft_s{num_steps}_step{step_id}",
                )
                self.canary_manager.mark_init_finished()
                _attach_to_model_runner(model_runner=self, manager=self.canary_manager)

            def attn_tp_sequence_sharded(self, _num_tokens: int) -> bool:
                return False

            def seed_prefixes(self) -> None:
                for r in range(live_bs):
                    row_id = r + 1
                    base_slot = 1 + r * (prefix_len + num_draft_tokens)
                    p_slots = torch.arange(
                        base_slot,
                        base_slot + prefix_len,
                        dtype=torch.int64,
                        device=device,
                    )
                    req_toks = req_toks_per_req[r]
                    p_inp = torch.tensor(
                        [req_toks[p + 1 + self.step_id] for p in range(prefix_len)],
                        dtype=torch.int64,
                        device=device,
                    )
                    fb_seed = ForwardBatch(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=1,
                        input_ids=p_inp,
                        req_pool_indices=torch.tensor(
                            [row_id], dtype=torch.int64, device=device
                        ),
                        seq_lens=torch.tensor(
                            [prefix_len], dtype=torch.int64, device=device
                        ),
                        out_cache_loc=p_slots,
                        seq_lens_sum=prefix_len,
                        positions=torch.arange(
                            prefix_len, dtype=torch.int64, device=device
                        ),
                        extend_prefix_lens=torch.zeros(
                            1, dtype=torch.int64, device=device
                        ),
                        extend_seq_lens=torch.tensor(
                            [prefix_len], dtype=torch.int64, device=device
                        ),
                        extend_seq_lens_cpu=[prefix_len],
                        global_num_token_non_padded_cpu=prefix_len,
                        req_all_ids_flat=torch.tensor(req_toks, dtype=torch.int64),
                        req_all_ids_lens=torch.tensor(
                            [len(req_toks)], dtype=torch.int64
                        ),
                        iteration_ids=runner_ids.plan(
                            req_pool_indices=torch.tensor(
                                [row_id], dtype=torch.int32, device=device
                            ),
                            seq_lens=torch.tensor(
                                [prefix_len], dtype=torch.int32, device=device
                            ),
                            seq_lens_cpu=torch.tensor([prefix_len], dtype=torch.int32),
                            write_virtual=p_slots,
                        ),
                    )
                    self.attn_backend.init_forward_metadata(fb_seed)
                    with worker._draft_canary_ctx(fb_seed, steps=[self.step_id]):
                        self.model.forward(
                            fb_seed.input_ids, fb_seed.positions, fb_seed
                        )
                torch.cuda.synchronize(device)

            def forward(self, fb: ForwardBatch):
                if fail_on_step == self.step_id:
                    raise RuntimeError("injected step failure")
                if run_mlp_sync:
                    fb.prepare_mlp_sync_batch(self)
                if fb.needs_forward_metadata_init():
                    self.attn_backend.init_forward_metadata(fb)
                if corrupt_step_one and self.step_id == 1:
                    fb.input_ids = fb.input_ids.clone()
                    fb.input_ids[num_draft_tokens] = 777  # Second request's first row
                stores = self.attn_backend.resolve(fb.forward_mode).swa_stores
                seen_steps.append(
                    {
                        "ids": fb.input_ids[:live_tokens].tolist(),
                        "hidden": fb.spec_info.hidden_states[:live_tokens].tolist(),
                        "padded_bs": int(fb.batch_size),
                        "padded_tokens": int(fb.input_ids.shape[0]),
                        "swa_stores": stores.tolist() if stores is not None else None,
                    }
                )
                out = self.model.forward(fb.input_ids, fb.positions, fb)
                return SimpleNamespace(logits_output=out)

        worker.draft_runner_list = [_StepRunner(s) for s in range(num_steps)]
        for r in worker.draft_runner_list:
            if r.canary_manager is not None:
                r.seed_prefixes()
        worker.cuda_graph_runner_for_draft_extend = None

        worker.plan_stream = None
        worker.plan_stream_ctx = contextlib.nullcontext()
        worker._compute_boundary_kv_locs_positions = lambda b: (None, None)
        worker._apply_deferred_mamba_init_to_draft_pools = lambda f: None
        worker._fill_boundary_kv_front_and_update_stash = lambda *a, **kw: None

        orig_hidden = torch.zeros((live_tokens, 4), device=device)
        accept_t = torch.tensor(accept_lens_list, dtype=torch.int32, device=device)
        spec_info = EagleDraftExtendInput(
            hidden_states=orig_hidden,
            num_correct_drafts=(accept_t - 1).clamp(min=0),
            num_accept_tokens=accept_t,
            num_tokens_per_req=num_draft_tokens,
        )
        it_plan = runner_ids.plan(
            req_pool_indices=torch.arange(
                1, 1 + live_bs, dtype=torch.int32, device=device
            ),
            seq_lens=torch.full(
                (live_bs,),
                prefix_len + num_draft_tokens,
                dtype=torch.int32,
                device=device,
            ),
            seq_lens_cpu=torch.full(
                (live_bs,), prefix_len + num_draft_tokens, dtype=torch.int32
            ),
            write_virtual=full_write_slots,
        )
        fb = ForwardBatch(
            forward_mode=(
                ForwardMode.IDLE if live_bs == 0 else ForwardMode.DRAFT_EXTEND_V2
            ),
            batch_size=live_bs,
            input_ids=orig_input_ids.clone(),
            req_pool_indices=torch.arange(
                1, 1 + live_bs, dtype=torch.int64, device=device
            ),
            seq_lens=torch.full(
                (live_bs,), prefix_len, dtype=torch.int64, device=device
            ),
            out_cache_loc=full_write_slots,
            seq_lens_sum=prefix_len * live_bs,
            positions=positions,
            extend_seq_lens=torch.full(
                (live_bs,), num_draft_tokens, dtype=torch.int32, device=device
            ),
            extend_start_loc=torch.arange(live_bs, dtype=torch.int32, device=device)
            * num_draft_tokens,
            req_all_ids_flat=torch.tensor(all_ids_flat, dtype=torch.int64),
            req_all_ids_lens=torch.tensor(all_ids_lens, dtype=torch.int64),
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            is_extend_in_batch=False,
            can_run_dp_prefill_cuda_graph=False,
            global_num_tokens_cpu=[b * num_draft_tokens for b in rank_bs_list],
            global_num_tokens_for_logprob_cpu=list(rank_bs_list),
            iteration_ids=it_plan,
        )

        batch = SimpleNamespace(
            seq_lens=fb.seq_lens,
            seq_lens_cpu=None,
            forward_mode=fb.forward_mode,
            multimodal_inputs=[None] * live_bs,
            model_config=SimpleNamespace(vocab_size=1024),
        )
        batch_result = SimpleNamespace(
            accept_lens=torch.tensor(
                accept_lens_list, dtype=torch.int64, device=device
            ),
            # Non-widened draft extend borrows the target's predictions.
            next_token_ids=fb.input_ids,
            logits_output=SimpleNamespace(hidden_states=orig_hidden),
            next_draft_input=SimpleNamespace(
                topk_p=None, topk_index=None, hidden_states=None, draft_probs=None
            ),
            can_run_cuda_graph=False,
        )

        total_tp = attn_tp_size * dp_size
        with (
            get_parallel().override(
                tp_size=total_tp,
                tp_rank=rank_idx * attn_tp_size,
                moe_tp_size=total_tp,
                moe_ep_size=1,
                moe_dp_size=1,
                attn_tp_size=attn_tp_size,
                attn_tp_rank=0,
                attn_dp_size=dp_size,
                attn_dp_rank=rank_idx,
                attn_cp_size=1,
                attn_cp_rank=0,
                dp_size=dp_size,
                dp_rank=rank_idx,
                num_dp_ranks=dp_size,
                attn_dp_enabled=(dp_size > 1),
            ),
            mock.patch.object(common_mod.ForwardBatch, "init_new", return_value=fb),
            mock.patch.object(common_mod, "maybe_detect_oob"),
            mock.patch.object(common_mod, "is_npu", return_value=False),
            mock.patch.object(mle_mod, "require_gathered_buffer", return_value=True),
        ):
            try:
                MultiLayerEagleWorkerV2._draft_extend_for_decode(
                    worker, batch, batch_result
                )
            finally:
                # Neither rotation nor per-step padding may mutate the base batch.
                self.assertIs(batch_result.next_token_ids, fb.input_ids)
                torch.testing.assert_close(fb.input_ids, orig_input_ids)
                self.assertEqual(len(fb.req_pool_indices), live_bs)
                self.assertIs(fb.spec_info.hidden_states, orig_hidden)

        violations = [
            int(
                r.canary_manager._device_state.violation_log.violation_write_index.item()
            )
            for r in worker.draft_runner_list
            if r.canary_manager is not None
        ]
        live_labels = [
            (
                fb_band.labels.view(torch.int64)[full_write_slots].cpu(),
                sw_band.labels.view(torch.int64)[lut[full_write_slots]].cpu(),
            )
            for fb_band, sw_band in step_bands
        ]
        return {
            "seen_steps": seen_steps,
            "topk_index": batch_result.next_draft_input.topk_index.cpu(),
            "topk_p": batch_result.next_draft_input.topk_p.cpu(),
            "worker": worker,
            "violations": violations,
            "live_labels": live_labels,
            "expected_live_swa": lut[full_write_slots].cpu().tolist(),
            "runner_ids": runner_ids,
            "req_toks_per_req": req_toks_per_req,
            "pool": pool,
        }

    def test_eager_draft_steps_match_with_and_without_canary(self):
        for ranks, tp in (([2], 1), ([2, 3], 2), ([2], 4)):
            with self.subTest(ranks=ranks, tp=tp):
                args = dict(
                    num_steps=2,
                    rank_bs_list=ranks,
                    attn_tp_size=tp,
                    accept_lens_list=[1, 3],
                )
                off = self._run_eager_draft_extend(**args, canary_enabled=False)
                on = self._run_eager_draft_extend(**args)
                self.assertEqual(on["seen_steps"], off["seen_steps"])
                torch.testing.assert_close(on["topk_index"], off["topk_index"])
                torch.testing.assert_close(on["topk_p"], off["topk_p"])
                # The first request accepted one token and the second accepted three.
                ids = off["seen_steps"][1]["ids"]
                self.assertEqual([ids[0], *ids[3:]], [50, 138, 139, 50])
                self.assertEqual(off["seen_steps"][1]["hidden"], [[1.0] * 4] * 6)

    def test_dp_max_len_and_attn_tp_alignment_across_2_3_4_steps(self):
        # The worker requires exactly one more draft token than steps.
        bad_override = get_context().override_server_args(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=2,
            speculative_num_draft_tokens=4,
            disable_radix_cache=True,
        )
        bad_override.install()
        try:
            with self.assertRaisesRegex(
                AssertionError,
                "speculative_num_draft_tokens == speculative_num_steps \\+ 1",
            ):
                MultiLayerEagleWorkerV2(
                    server_args=SimpleNamespace(),
                    gpu_id=0,
                    nccl_port=0,
                    target_worker=SimpleNamespace(
                        model_config=SimpleNamespace(vocab_size=1024, context_len=4096)
                    ),
                )
        finally:
            bad_override.restore()

        # Compare live labels with the same rank run without DP or TP padding.
        for steps, ranks, rank, tp, rows in (
            (2, [2, 3], 0, 2, 10),
            (2, [2, 3], 1, 2, 10),
            (3, [11, 12], 0, 1, 48),
            (3, [1, 2], 0, 1, 8),
            (4, [1, 2], 0, 1, 10),
        ):
            with self.subTest(steps=steps, ranks=ranks, rank=rank, tp=tp):
                padded = self._run_eager_draft_extend(
                    num_steps=steps, rank_bs_list=ranks, rank_idx=rank, attn_tp_size=tp
                )
                ref = self._run_eager_draft_extend(
                    num_steps=steps, rank_bs_list=[ranks[rank]], run_mlp_sync=False
                )
                self.assertEqual(padded["violations"], [0] * steps)
                self.assertEqual(ref["violations"], [0] * steps)
                torch.testing.assert_close(padded["topk_index"], ref["topk_index"])
                torch.testing.assert_close(padded["live_labels"], ref["live_labels"])
                padding = rows - ranks[rank] * (steps + 1)
                stores = padded["expected_live_swa"] + [0] * padding
                self.assertEqual(len(padded["seen_steps"]), steps)
                for step in padded["seen_steps"]:
                    self.assertEqual(step["padded_tokens"], rows)
                    self.assertEqual(step["padded_bs"], max(ranks))
                    self.assertEqual(step["swa_stores"], stores)

        # TP=4 pads six live rows to eight. Only the second request has
        # known tokens at offset two, since it accepted all three tokens.
        tp4_clean = self._run_eager_draft_extend(
            num_steps=2,
            rank_bs_list=[2],
            attn_tp_size=4,
            accept_lens_list=[1, 3],
        )
        tp4_unpadded = self._run_eager_draft_extend(
            num_steps=2,
            rank_bs_list=[2],
            accept_lens_list=[1, 3],
            run_mlp_sync=False,
        )
        self.assertEqual(tp4_clean["violations"], [0, 0])
        self.assertEqual(tp4_clean["seen_steps"][1]["padded_tokens"], 8)
        self.assertEqual(tp4_clean["seen_steps"][1]["padded_bs"], 2)
        p_full_s1, p_swa_s1 = tp4_clean["live_labels"][1]
        u_full_s1, u_swa_s1 = tp4_unpadded["live_labels"][1]
        self.assertTrue(torch.equal(p_full_s1, u_full_s1))
        self.assertTrue(torch.equal(p_swa_s1, u_swa_s1))
        req1_toks = tp4_clean["req_toks_per_req"][1]
        self.assertEqual(
            p_full_s1[:, CANARY_FIELD_TOKEN].tolist(),
            [UNKNOWN_TOKEN] * 3 + req1_toks[8:10] + [UNKNOWN_TOKEN],
        )

        # Corrupt a known token and require a violation on the next read.
        tp4_bad = self._run_eager_draft_extend(
            num_steps=2,
            rank_bs_list=[2],
            attn_tp_size=4,
            accept_lens_list=[1, 3],
            corrupt_step_one=True,
        )
        self.assertEqual(
            int(tp4_bad["live_labels"][1][0][3, CANARY_FIELD_TOKEN].item()), 777
        )

        def _verify_req1_step1(res) -> int:
            worker = res["worker"]
            r1 = worker.draft_runner_list[1]
            r_ids = res["runner_ids"]
            dev = torch.device("cuda")
            req1_row = 2
            req1_slots = res["pool"].req_to_token[req1_row, :9]
            out_loc = req1_slots[7:8].to(torch.int64)
            fb_chk = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=1,
                input_ids=torch.tensor([139], dtype=torch.int64, device=dev),
                req_pool_indices=torch.tensor(
                    [req1_row], dtype=torch.int64, device=dev
                ),
                seq_lens=torch.tensor([8], dtype=torch.int64, device=dev),
                out_cache_loc=out_loc,
                seq_lens_sum=8,
                positions=torch.tensor([7], dtype=torch.int64, device=dev),
                req_all_ids_flat=torch.tensor(
                    res["req_toks_per_req"][1], dtype=torch.int64
                ),
                req_all_ids_lens=torch.tensor(
                    [len(res["req_toks_per_req"][1])], dtype=torch.int64
                ),
                iteration_ids=r_ids.plan(
                    req_pool_indices=torch.tensor(
                        [req1_row], dtype=torch.int32, device=dev
                    ),
                    seq_lens=torch.tensor([8], dtype=torch.int32, device=dev),
                    seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
                    write_virtual=out_loc,
                ),
            )
            r1.attn_backend.init_forward_metadata(fb_chk)
            with worker._draft_canary_ctx(fb_chk, steps=[1]):
                r1.model.forward(fb_chk.input_ids, fb_chk.positions, fb_chk)
            return int(
                r1.canary_manager._device_state.violation_log.violation_write_index.item()
            )

        self.assertEqual(_verify_req1_step1(tp4_clean), 0)
        self.assertGreater(_verify_req1_step1(tp4_bad), 0)

        # Idle and equal-rank controls (2 steps, 3 tokens/req, TP=2).
        idle = self._run_eager_draft_extend(
            num_steps=2, rank_bs_list=[0, 3], rank_idx=0, attn_tp_size=2
        )
        self.assertEqual(idle["violations"], [0, 0])
        self.assertEqual(tuple(idle["topk_index"].shape), (0, 2))

        eq = self._run_eager_draft_extend(
            num_steps=2, rank_bs_list=[2, 2], rank_idx=0, attn_tp_size=1
        )
        self.assertEqual(eq["violations"], [0, 0])
        self.assertEqual(eq["topk_index"].tolist(), [[50, 51], [50, 51]])

        # Fail after the first rotation to exercise cleanup on the error path.
        with self.assertRaisesRegex(RuntimeError, "injected step failure"):
            self._run_eager_draft_extend(
                num_steps=2, rank_bs_list=[2, 3], fail_on_step=1
            )

    def test_real_cuda_graph_replay_varies_live_bs_in_one_bucket(self):
        """Real torch.cuda.CUDAGraph capture & replay of step-1 (offset=2)
        DRAFT_EXTEND_V2 in one bucket (bs=4, captured_req_width=3, 12 rows)
        replayed with raw_bs = 1, 2, and 4 via fill_draft_extend_prepare_buffers_native."""
        num_steps = 2
        num_draft_tokens = 3
        bucket_bs = 4
        prefix_len = 6
        total_rows = bucket_bs * num_draft_tokens

        self._configure_draft(num_steps)
        device = torch.device("cuda")
        pool = make_req_to_token_pool(device, max_reqs=8, max_seq_len=16)
        band = make_band(device=device, num_slots=128, kv_token_id_vs_position_offset=2)

        class _StaticTableAttn:
            def __init__(self):
                self.table = torch.zeros(
                    (bucket_bs, 16), dtype=torch.int32, device=device
                )

            def prepare(self, req_pool_indices: torch.Tensor) -> None:
                self.table.copy_(
                    pool.req_to_token.index_select(0, req_pool_indices.long())
                )

            def physical_rows(self, fb, *, sub_pool="full"):
                return PhysicalRows.table(self.table, 1)

        attn = _StaticTableAttn()
        manager = CanaryManager(
            backend_provider=lambda: attn,
            config=make_config(
                mode=CanaryMode.LOG,
                enable_verify_token_assert=True,
                enable_write_input_assert=True,
            ),
            perturb_config=make_perturb_config(),
            bands=(band,),
            device=device,
            req_to_token_pool=pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=128,
                per_forward_write_req_capacity=8,
                per_forward_write_entry_capacity=32,
            ),
            swa_window_size=0,
            speculative_num_steps=num_steps,
            is_eagle_draft_decode=True,
            runner_label="cg_bucket_step1",
        )
        manager.mark_init_finished()

        class _StubModel:
            def forward(self, input_ids, positions, forward_batch):
                return SimpleNamespace(auxiliary_device_output=None)

        runner = SimpleNamespace(
            model=_StubModel(),
            attn_backend=attn,
            capture_head_hooks=[],
            canary_manager=manager,
            shared_read_done_event=None,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            kv_offload_fenced_on_forward_stream=False,
        )
        _attach_to_model_runner(model_runner=runner, manager=manager)

        # Seed valid prefixes for rows 1..4 on step 1 (offset=2).
        req_toks = {}
        req_write_slots = {}
        for r in range(1, bucket_bs + 1):
            base_slot = 1 + (r - 1) * 12
            slots = list(range(base_slot, base_slot + prefix_len + num_draft_tokens))
            pool.req_to_token[r, : len(slots)] = torch.tensor(
                slots, dtype=torch.int32, device=device
            )
            toks = [100 * r + i for i in range(prefix_len + num_draft_tokens + 4)]
            req_toks[r] = toks
            req_write_slots[r] = slots[prefix_len:]
            fb_seed = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                input_ids=torch.tensor(
                    [toks[p + 2] for p in range(prefix_len)],
                    dtype=torch.int64,
                    device=device,
                ),
                req_pool_indices=torch.tensor([r], dtype=torch.int64, device=device),
                seq_lens=torch.tensor([prefix_len], dtype=torch.int64, device=device),
                out_cache_loc=torch.tensor(
                    slots[:prefix_len], dtype=torch.int64, device=device
                ),
                seq_lens_sum=prefix_len,
                positions=torch.arange(prefix_len, dtype=torch.int64, device=device),
                extend_prefix_lens=torch.zeros(1, dtype=torch.int64, device=device),
                extend_seq_lens=torch.tensor(
                    [prefix_len], dtype=torch.int64, device=device
                ),
                extend_seq_lens_cpu=[prefix_len],
                global_num_token_non_padded_cpu=prefix_len,
                req_all_ids_flat=torch.tensor(toks, dtype=torch.int64),
                req_all_ids_lens=torch.tensor([len(toks)], dtype=torch.int64),
            )
            bind_iteration(fb_seed, pool.req_to_token)
            attn.prepare(torch.tensor([r, 0, 0, 0], dtype=torch.int64, device=device))
            with (
                manager.with_ops_outside_graph(
                    single_forward_indices=[0], maybe_inaccurate_forward_batch=fb_seed
                ),
                manager.with_active_single_forward_manager(0),
            ):
                runner.model.forward(fb_seed.input_ids, fb_seed.positions, fb_seed)

        # Static graph buffers for bucket bs=4, captured_req_width=3.
        buf_input_ids = torch.zeros(total_rows, dtype=torch.int64, device=device)
        buf_positions = torch.zeros(total_rows, dtype=torch.int64, device=device)
        buf_out_cache_loc = torch.zeros(total_rows, dtype=torch.int64, device=device)
        buf_seq_lens = torch.ones(bucket_bs, dtype=torch.int64, device=device)
        buf_req_pool = torch.zeros(bucket_bs, dtype=torch.int64, device=device)
        buf_num_correct = torch.zeros(bucket_bs, dtype=torch.int32, device=device)
        buf_num_accept = torch.full((bucket_bs,), -1, dtype=torch.int32, device=device)
        buf_select_idx = torch.zeros(bucket_bs, dtype=torch.int64, device=device)
        buf_ext_lens = torch.full(
            (bucket_bs,), num_draft_tokens, dtype=torch.int32, device=device
        )
        static_spec = EagleDraftExtendInput(
            num_correct_drafts=buf_num_correct,
            num_accept_tokens=buf_num_accept,
            num_tokens_per_req=num_draft_tokens,
        )
        static_fb = ForwardBatch(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            batch_size=bucket_bs,
            input_ids=buf_input_ids,
            req_pool_indices=buf_req_pool,
            seq_lens=buf_seq_lens,
            out_cache_loc=buf_out_cache_loc,
            seq_lens_sum=bucket_bs,
            positions=buf_positions,
            extend_seq_lens=buf_ext_lens,
            spec_info=static_spec,
        )
        bind_iteration(static_fb, pool.req_to_token)
        attn.prepare(buf_req_pool)

        # Capture real CUDA graph once for bucket bs=4.
        stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(device)
        with (
            manager.with_active_single_forward_manager(0),
            torch.cuda.graph(graph, stream=stream),
        ):
            runner.model.forward(static_fb.input_ids, static_fb.positions, static_fb)

        # Vary live rows and acceptance lengths within one captured bucket.
        for raw_bs, acc in ((1, [3]), (2, [1, 3]), (4, [1, 2, 3, 2])):
            with self.subTest(raw_bs=raw_bs, acc=acc):
                # Reset write-slot labels and verify padded lanes stay untouched/masked.
                buf_input_ids.fill_(555)
                buf_positions.zero_()
                buf_out_cache_loc.zero_()
                buf_req_pool.zero_()
                src_ids = []
                src_pos = []
                src_loc = []
                src_all_flat = []
                src_all_lens = []
                for idx in range(raw_bs):
                    r = idx + 1
                    toks = req_toks[r]
                    src_all_flat.extend(toks)
                    src_all_lens.append(len(toks))
                    for j in range(num_draft_tokens):
                        p = prefix_len + j
                        src_ids.append(toks[p + 2])
                        src_pos.append(p)
                        src_loc.append(req_write_slots[r][j])
                src_ids_t = torch.tensor(src_ids, dtype=torch.int64, device=device)
                src_pos_t = torch.tensor(src_pos, dtype=torch.int64, device=device)
                src_loc_t = torch.tensor(src_loc, dtype=torch.int64, device=device)
                src_seq_t = torch.full(
                    (raw_bs,),
                    prefix_len + num_draft_tokens,
                    dtype=torch.int64,
                    device=device,
                )
                src_req_t = torch.arange(
                    1, raw_bs + 1, dtype=torch.int64, device=device
                )
                with torch.cuda.stream(stream):
                    fill_draft_extend_prepare_buffers_native(
                        buf_input_ids,
                        buf_positions,
                        buf_out_cache_loc,
                        src_ids_t,
                        src_pos_t,
                        src_loc_t,
                        buf_seq_lens,
                        buf_req_pool,
                        buf_num_correct,
                        buf_num_accept,
                        buf_select_idx,
                        None,
                        src_seq_t,
                        src_req_t,
                        torch.tensor(
                            [a - 1 for a in acc], dtype=torch.int32, device=device
                        ),
                        torch.tensor(acc, dtype=torch.int32, device=device),
                        None,
                        None,
                        None,
                        None,
                        None,
                        raw_bs,
                        bucket_bs,
                        num_draft_tokens,
                        0,
                        10,  # large fill value: padded lanes must STILL mask via accept=-1!
                    )
                    attn.prepare(buf_req_pool)
                    # Outside-graph bracket receives the unpadded logical batch
                    # (matching MultiLayerEagleWorkerV2._draft_extend_for_decode),
                    # while graph.replay() runs on the static bucket_bs=4 buffers.
                    replay_fb = ForwardBatch(
                        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                        batch_size=raw_bs,
                        input_ids=src_ids_t,
                        req_pool_indices=src_req_t,
                        seq_lens=src_seq_t,
                        out_cache_loc=src_loc_t,
                        seq_lens_sum=raw_bs * (prefix_len + num_draft_tokens),
                        positions=src_pos_t,
                        extend_seq_lens=torch.full(
                            (raw_bs,),
                            num_draft_tokens,
                            dtype=torch.int32,
                            device=device,
                        ),
                        req_all_ids_flat=torch.tensor(src_all_flat, dtype=torch.int64),
                        req_all_ids_lens=torch.tensor(src_all_lens, dtype=torch.int64),
                        spec_info=static_spec,
                    )
                    with manager.with_ops_outside_graph(
                        single_forward_indices=[0],
                        maybe_inaccurate_forward_batch=replay_fb,
                    ):
                        graph.replay()
                torch.cuda.synchronize(device)
                self.assertEqual(src_ids_t.tolist(), src_ids)
                self.assertEqual(
                    int(
                        manager._device_state.violation_log.violation_write_index.item()
                    ),
                    0,
                )
                for idx in range(raw_bs):
                    r = idx + 1
                    known_bound = prefix_len + acc[idx] + 1
                    toks = req_toks[r]
                    expected = [
                        toks[prefix_len + j + 2]
                        if (prefix_len + j + 2) < known_bound
                        else UNKNOWN_TOKEN
                        for j in range(num_draft_tokens)
                    ]
                    actual = [
                        int(
                            band.labels.view(torch.int64)[
                                req_write_slots[r][j], CANARY_FIELD_TOKEN
                            ].item()
                        )
                        for j in range(num_draft_tokens)
                    ]
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
