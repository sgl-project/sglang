# SPDX-License-Identifier: Apache-2.0
"""Bit-exact 8+4+COO MoE encoding, config validation, and coalesced audit invariants."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import os
import random
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.moe.bispec_dual_fidelity import (
    compute_resident_packed_bytes,
    pack_bf16_to_8p4_coo,
    reconstruct_bf16_from_8p4_coo,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    _record_spec_verify,
)
from sglang.srt.mem_cache.allocation_sizing import get_decode_ahead
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.bispec_coalesced_verifier import (
    BiSpecLookaheadRule,
    BiSpecOnlineController,
    RequestFilterState,
    build_coalesced_audit_layout,
    find_suffix_continuation,
    materialize_qlen_tree_mask,
    resolve_request_audit_commit,
    select_audit_bucket,
    should_arm_hedge,
    should_terminate_filtering,
    splice_suffix_branches_into_tree,
)
from sglang.srt.speculative.bispec_config import (
    configure_bispec,
    resolve_bispec_launch_defaults,
)
from sglang.srt.speculative.bispec_moe_runtime import (
    validate_and_log_bispec_moe_packing,
)
from sglang.srt.speculative.bispec_worker import (
    _bispec_calibration_bs_overhead_ms,
    _bispec_warmup_moe_m_buckets,
    _compute_target_sampling_probs,
    _select_bispec_capture_bs,
    _validate_target_verify_attn_backend,
)
from sglang.srt.speculative.spec_decoding_metrics import populate_spec_info
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import _reserved_names


class TestBiSpecInvariants(CustomTestCase):
    def test_exhaustive_all_65280_finite_bf16_patterns_and_subfloor_sidecar(self):
        # Enumerate every 16-bit code and keep all 65,280 finite BF16 patterns
        # (+0.0, -0.0, all 254 subnormals, and all 65,024 normals up to +-3.3895e38).
        all_u16 = torch.arange(65536, dtype=torch.int32)
        finite_u16 = all_u16[(all_u16 & 0x7F80) != 0x7F80].to(torch.int16)
        self.assertEqual(int(finite_u16.numel()), 65280)

        padded_u16 = torch.zeros((65536,), dtype=torch.int16)
        padded_u16[:65280] = finite_u16
        weights = padded_u16.view(torch.bfloat16).reshape(1, 512, 128).clone()

        packed_all = pack_bf16_to_8p4_coo(weights)
        reconstructed_all = reconstruct_bf16_from_8p4_coo(packed_all)
        self.assertTrue(
            torch.equal(reconstructed_all.view(torch.int16), weights.view(torch.int16))
        )
        # Plane A must never emit FP8 E4M3FN NaN (0x7F or 0xFF), even for +-3.3895e38.
        pa_mag = packed_all.plane_a.view(torch.uint8) & 0x7F
        self.assertFalse(bool((pa_mag == 0x7F).any().item()))
        self.assertEqual(
            compute_resident_packed_bytes(packed_all),
            int(packed_all.stats["resident_packed_bytes"]),
        )

        # Subfloor dead columns (including negative subfloor +-0x01D5 and mixed outliers).
        gen = torch.Generator(device="cpu").manual_seed(2026)
        sub_w = (
            torch.randn((2, 64, 128), generator=gen, dtype=torch.float32) * 0.04
        ).to(torch.bfloat16)
        sub_w[0, 0, :] = 0.0
        sub_w[0, 3, 17] = torch.tensor(12.5, dtype=torch.bfloat16)
        sub_u16 = sub_w.view(torch.int16)
        sub_u16[1, 5, 33] = 0x0042
        sub_u16[0, :, 7] = 0x01D5
        sub_u16[0, 1::2, 7] = -32299  # 0x81D5 (-subfloor)
        sub_u16[0, 2, 7] = torch.tensor(3.25, dtype=torch.bfloat16).view(torch.int16)
        sub_u16[1, :, 64] = 0x01D5

        packed_sub = pack_bf16_to_8p4_coo(sub_w)
        rec_sub = reconstruct_bf16_from_8p4_coo(packed_sub)
        self.assertTrue(torch.equal(rec_sub.view(torch.int16), sub_w.view(torch.int16)))
        self.assertEqual(int(packed_sub.stats["subfloor_cols"]), 2)
        self.assertLess(
            int(packed_sub.stats["resident_packed_bytes"]),
            int(packed_sub.stats["bf16_bytes"]),
        )

        # Public entrypoint geometry & non-finite validation.
        with self.assertRaises(ValueError):
            pack_bf16_to_8p4_coo(torch.zeros((1, 16, 64), dtype=torch.bfloat16))
        bad_nan = torch.zeros((1, 32, 64), dtype=torch.bfloat16)
        bad_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            pack_bf16_to_8p4_coo(bad_nan)

    def test_coalesced_audit_mask_bitpack_bounds_and_quorum_ceiling(self):
        s0 = RequestFilterState(
            committed_seq_len=10,
            is_greedy=True,
            carry_tokens=[11, 12, 13],
            carry_preds=[12, 13, 14],
            filter_rounds=1,
            min_margin=0.8,
            weakest_pos=1,
            hedge_token=99,
        )
        # Stochastic requests never arm greedy runner-up hedges.
        s1 = RequestFilterState(
            committed_seq_len=6,
            is_greedy=False,
            carry_tokens=[50],
            carry_preds=[51],
            min_margin=0.2,
            weakest_pos=0,
            hedge_token=88,
        )

        audit_width = 8
        hedge_flags = [
            should_arm_hedge(s0, enable_hedge=True, audit_capacity=audit_width),
            should_arm_hedge(s1, enable_hedge=True, audit_capacity=audit_width),
        ]
        self.assertEqual(hedge_flags, [True, False])

        qmask0 = torch.tensor(
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, False, True, False],
                [True, True, False, True],
            ],
            dtype=torch.bool,
        )
        sub_toks0 = torch.tensor([14, 21, 22, 31], dtype=torch.int64)
        sub_pos0 = torch.tensor([13, 14, 14, 15], dtype=torch.int64)
        sub_rnt0 = [1, 3, -1, -1]
        sub_rns0 = [-1, 2, -1, -1]

        qmask1 = torch.tril(torch.ones((7, 7), dtype=torch.bool))
        sub_toks1 = torch.arange(51, 58, dtype=torch.int64)
        sub_pos1 = torch.arange(7, 14, dtype=torch.int64)
        # Nodes 5 and 6 are isolated rectangular padding slots not reachable from root 0.
        sub_rnt1 = [1, 2, 3, 4, -1, -1, -1]
        sub_rns1 = [-1] * 7

        layout = build_coalesced_audit_layout(
            [s0, s1],
            hedge_flags=hedge_flags,
            sub_tokens_list=[sub_toks0, sub_toks1],
            sub_positions_list=[sub_pos0, sub_pos1],
            sub_qlen_masks_2d=[qmask0, qmask1],
            sub_rnt_cpu_list=[sub_rnt0, sub_rnt1],
            sub_rns_cpu_list=[sub_rns0, sub_rns1],
            audit_width=audit_width,
            spec_steps=3,
            tree_mask_mode=TreeMaskMode.QLEN_ONLY,
            device="cpu",
        )

        m0 = layout.custom_mask[:64].view(8, 8)
        self.assertEqual(layout.hedge_positions, [7, -1])
        # Proposed draft count = carry + reachable non-root lookahead + armed hedge
        # (excludes root/bonus and isolated rectangular padding):
        # s0: 3 + 3 + 1 = 7; s1: 1 + 4 + 0 = 5.
        self.assertEqual(layout.proposed_draft_counts, [7, 5])

        self.assertTrue(
            torch.equal(m0[:3, :3], torch.tril(torch.ones((3, 3), dtype=torch.bool)))
        )
        self.assertFalse(bool(m0[:3, 3:].any()))
        self.assertTrue(bool(m0[3:7, :3].all()))
        self.assertTrue(torch.equal(m0[3:7, 3:7], qmask0))
        self.assertFalse(bool(m0[3:7, 7].any()))
        self.assertTrue(
            torch.equal(
                m0[7],
                torch.tensor(
                    [True, True, False, False, False, False, False, True],
                    dtype=torch.bool,
                ),
            )
        )

        full_layout = build_coalesced_audit_layout(
            [s0, s1],
            hedge_flags=hedge_flags,
            sub_tokens_list=[sub_toks0, sub_toks1],
            sub_positions_list=[sub_pos0, sub_pos1],
            sub_qlen_masks_2d=[qmask0, qmask1],
            sub_rnt_cpu_list=[sub_rnt0, sub_rnt1],
            sub_rns_cpu_list=[sub_rns0, sub_rns1],
            audit_width=audit_width,
            spec_steps=3,
            tree_mask_mode=TreeMaskMode.FULL_MASK,
            device="cpu",
        )
        req0_full = full_layout.custom_mask[: 8 * 18].view(8, 18)
        self.assertTrue(bool(req0_full[:, :10].all()))
        self.assertTrue(torch.equal(req0_full[:, 10:], m0))

        # Bitpacking must reject audit_width > 32 instead of silently truncating to int32.
        s_wide = RequestFilterState(committed_seq_len=4)
        with self.assertRaises(ValueError):
            build_coalesced_audit_layout(
                [s_wide],
                hedge_flags=[False],
                sub_tokens_list=[torch.zeros((40,), dtype=torch.int64)],
                sub_positions_list=[torch.arange(4, 44, dtype=torch.int64)],
                sub_qlen_masks_2d=[torch.tril(torch.ones((40, 40), dtype=torch.bool))],
                sub_rnt_cpu_list=[[-1] * 40],
                sub_rns_cpu_list=[[-1] * 40],
                audit_width=40,
                spec_steps=3,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                device="cpu",
            )

        # Fractional quorum uses ceil(bs * ratio): bs=3, ratio=0.5 requires >= 2 risky requests.
        safe_a = RequestFilterState(
            committed_seq_len=5, carry_tokens=[1], carry_preds=[2], min_margin=4.0
        )
        safe_b = RequestFilterState(
            committed_seq_len=5, carry_tokens=[1], carry_preds=[2], min_margin=4.0
        )
        risky_c = RequestFilterState(
            committed_seq_len=5, carry_tokens=[1], carry_preds=[2], min_margin=0.4
        )
        need_1of3, _ = should_terminate_filtering(
            [safe_a, safe_b, risky_c],
            remaining_token_budgets=[10, 10, 10],
            max_filter_steps=6,
            max_chain_tokens=24,
            margin_threshold=1.4,
            quorum_ratio=0.5,
            max_audit_width=32,
        )
        self.assertFalse(need_1of3)
        need_2of3, by_quorum = should_terminate_filtering(
            [safe_a, risky_c, risky_c],
            remaining_token_budgets=[10, 10, 10],
            max_filter_steps=6,
            max_chain_tokens=24,
            margin_threshold=1.4,
            quorum_ratio=0.5,
            max_audit_width=32,
        )
        self.assertTrue(need_2of3)
        self.assertTrue(by_quorum)

    def test_audit_commit_greedy_hedge_and_stochastic_residual_invariants(self):
        state = RequestFilterState(
            committed_seq_len=10,
            is_greedy=True,
            carry_tokens=[11, 12, 13],
            carry_preds=[12, 13, 14],
            filter_rounds=2,
            min_margin=0.6,
            weakest_pos=1,
            hedge_token=99,
        )
        draft_row = [11, 12, 13, 14, 21, 22, 31, 99]
        rnt_row = [1, 2, 3, 4, 6, -1, -1, -1]
        rns_row = [-1, -1, 7, -1, 5, -1, -1, -1]

        pass_decision = resolve_request_audit_commit(
            state,
            draft_tokens_row=draft_row,
            greedy_preds_row=[12, 13, 14, 22, 88, 77, 66, 55],
            retrieve_next_token_row=rnt_row,
            retrieve_next_sibling_row=rns_row,
            hedge_pos=7,
            max_new_tokens_remaining=16,
            stop_token_ids={999},
        )
        self.assertEqual(pass_decision.accept_indices, [0, 1, 2, 3, 5])
        self.assertEqual(pass_decision.accept_tokens, [12, 13, 14, 22, 77])

        hedge_decision = resolve_request_audit_commit(
            state,
            draft_tokens_row=draft_row,
            greedy_preds_row=[12, 99, 14, 22, 88, 77, 66, 55],
            retrieve_next_token_row=rnt_row,
            retrieve_next_sibling_row=rns_row,
            hedge_pos=7,
            max_new_tokens_remaining=16,
            stop_token_ids={999},
        )
        self.assertTrue(hedge_decision.hedge_hit)
        self.assertEqual(hedge_decision.accept_indices, [0, 1, 7])
        self.assertEqual(hedge_decision.accept_tokens, [12, 99, 55])

        # R9 P2-3: Trimming via EOS or remaining-token cap before the hedge row
        # must NOT fabricate a hedge hit even when len(accept_tokens) >= 2.
        eos_trimmed_hedge = resolve_request_audit_commit(
            state,
            draft_tokens_row=draft_row,
            greedy_preds_row=[12, 99, 14, 22, 88, 77, 66, 55],
            retrieve_next_token_row=rnt_row,
            retrieve_next_sibling_row=rns_row,
            hedge_pos=7,
            max_new_tokens_remaining=16,
            stop_token_ids={99},
        )
        self.assertEqual(eos_trimmed_hedge.accept_indices, [0, 1])
        self.assertEqual(eos_trimmed_hedge.accept_tokens, [12, 99])
        self.assertFalse(eos_trimmed_hedge.hedge_hit)

        cap_trimmed_hedge = resolve_request_audit_commit(
            state,
            draft_tokens_row=draft_row,
            greedy_preds_row=[12, 99, 14, 22, 88, 77, 66, 55],
            retrieve_next_token_row=rnt_row,
            retrieve_next_sibling_row=rns_row,
            hedge_pos=7,
            max_new_tokens_remaining=2,
            stop_token_ids={999},
        )
        self.assertEqual(cap_trimmed_hedge.accept_indices, [0, 1])
        self.assertFalse(cap_trimmed_hedge.hedge_hit)

        self.assertGreaterEqual(
            select_audit_bucket(
                [state],
                hedge_flags=[True],
                base_draft_tokens=8,
                max_audit_width=32,
            ),
            8,
        )

        # Missing proposal distributions on a stochastic carry must fail loudly.
        bad_stoch = RequestFilterState(
            committed_seq_len=4,
            is_greedy=False,
            carry_tokens=[1],
            carry_preds=[2],
            carry_proposal_probs=[],
        )
        with self.assertRaises(ValueError):
            resolve_request_audit_commit(
                bad_stoch,
                draft_tokens_row=[1, 2],
                greedy_preds_row=[0, 0],
                retrieve_next_token_row=[1, -1],
                retrieve_next_sibling_row=[-1, -1],
                hedge_pos=-1,
                max_new_tokens_remaining=2,
                stop_token_ids=set(),
                target_probs_row=torch.full((2, 4), 0.25),
            )

        # 4-category residual rejection across partially disjoint supports reproduces p.
        p = torch.tensor([0.45, 0.35, 0.20, 0.00], dtype=torch.float32)
        q = torch.tensor([0.10, 0.55, 0.00, 0.35], dtype=torch.float32)
        rng = random.Random(12345)
        counts = torch.zeros(4, dtype=torch.float64)
        num_trials = 12000
        q_cdf = torch.cumsum(q, dim=0)
        p_pair = torch.stack([p, p], dim=0)
        for _ in range(num_trials):
            u = rng.random()
            proposed = int(
                torch.searchsorted(q_cdf, torch.tensor(u)).clamp(max=3).item()
            )
            s_stoch = RequestFilterState(
                committed_seq_len=4,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[proposed],
                carry_proposal_probs=[q],
            )
            dec = resolve_request_audit_commit(
                s_stoch,
                draft_tokens_row=[1, proposed],
                greedy_preds_row=[0, 0],
                retrieve_next_token_row=[1, -1],
                retrieve_next_sibling_row=[-1, -1],
                hedge_pos=-1,
                max_new_tokens_remaining=1,
                stop_token_ids=set(),
                target_probs_row=p_pair,
                rng=rng,
            )
            counts[dec.accept_tokens[0]] += 1.0
        empirical = (counts / num_trials).to(torch.float32)
        tvd = 0.5 * float(torch.abs(empirical - p).sum().item())
        self.assertLess(tvd, 0.015)
        self.assertEqual(float(counts[3].item()), 0.0)

    def test_non_bispec_zero_blast_radius_and_unsupported_config_rejection(self):
        # supports_mixed_chunk() must remain pure and callable before RuntimeContext publish.
        self.assertTrue(SpeculativeAlgorithm.EAGLE.supports_mixed_chunk())
        self.assertTrue(SpeculativeAlgorithm.EAGLE3.supports_mixed_chunk())
        self.assertIn("BISPEC", _reserved_names())
        with self.assertRaises(ValueError):
            SpeculativeAlgorithm.from_string("BISPEC")

        valid_base = {
            "model_path": "",
            "speculative_algorithm": "EAGLE3",
            "enable_bispec": True,
            "device": "cuda",
            "speculative_num_steps": 4,
            "speculative_eagle_topk": 1,
            "speculative_num_draft_tokens": 5,
        }
        # Positive control must pass configure_bispec cleanly.
        configure_bispec(ServerArgs(**valid_base))

        for bad_kwargs, expected_regex in (
            ({"attn_dp_size": 2, "tp_size": 2}, "enable-dp-attention"),
            ({"tp_size": 2}, "tp_size == 1"),
            ({"ep_size": 2}, "ep_size == 1"),
            ({"enable_unified_memory": True}, "enable-unified-memory"),
            ({"enable_torch_compile": True}, "enable-torch-compile"),
            ({"enable_lora": True}, "enable-lora"),
            ({"enable_eplb": True}, "enable-eplb"),
            ({"enable_return_routed_experts": True}, "enable-return-routed-experts"),
            ({"enable_return_indexer_topk": True}, "enable-return-indexer-topk"),
            ({"enable_memory_saver": True}, "enable-memory-saver"),
            ({"cpu_offload_gb": 4}, "cpu-offload-gb"),
            ({"offload_group_size": 2}, "offload-group-size"),
            ({"load_format": "presharded"}, "load-format 'presharded'"),
            ({"load_format": "remote"}, "load-format 'remote'"),
            ({"load_format": "remote_instance"}, "load-format 'remote_instance'"),
            (
                {"model_path": "http://127.0.0.1:8000/weights"},
                "load-format 'remote'",
            ),
            (
                {"remote_instance_weight_loader_seed_instance_ip": "127.0.0.1"},
                "remote-instance weight loading",
            ),
            (
                {"remote_instance_weight_loader_start_seed_via_transfer_engine": True},
                "start-seed-via-transfer-engine",
            ),
            ({"weight_cache_mode": "daemon"}, "weight-cache-mode 'daemon'"),
            ({"moe_a2a_backend": "deepep"}, "moe-a2a-backend"),
            ({"attention_backend": "trtllm_mha"}, "supports attention backends"),
            (
                {"speculative_accept_threshold_single": 0.5},
                "speculative-accept-threshold-single",
            ),
            ({"speculative_eagle_topk": 0}, "speculative_eagle_topk >= 1"),
            (
                {
                    "speculative_num_steps": 4,
                    "speculative_eagle_topk": 2,
                    "speculative_num_draft_tokens": 3,
                },
                "speculative-num-draft-tokens >= --speculative-num-steps",
            ),
            (
                {
                    "speculative_num_steps": 2,
                    "speculative_eagle_topk": 2,
                    "speculative_num_draft_tokens": 10,
                },
                "candidate pool capacity",
            ),
            (
                {"speculative_bispec_max_chain_tokens": 1024},
                "CUDA tree verification limit",
            ),
            ({"kv_canary": "raise"}, "--kv-canary"),
            ({"kv_canary": "log"}, "--kv-canary"),
        ):
            merged = dict(valid_base)
            merged.update(bad_kwargs)
            with self.assertRaisesRegex(ValueError, expected_regex):
                configure_bispec(ServerArgs(**merged))

        # Single-forward BiSpec (max_filter_steps=0) stays compatible with --kv-canary.
        configure_bispec(
            ServerArgs(
                **{
                    **valid_base,
                    "kv_canary": "raise",
                    "speculative_bispec_max_filter_steps": 0,
                }
            )
        )

        # P2-2: BiSpec keeps conservative default max_running_requests=48 even on narrow
        # custom geometry where stock EAGLE3 scales above 48 on >=80GB CUDA GPUs.
        from unittest.mock import patch

        from sglang.srt.arg_groups.speculative_hook import (
            _default_speculative_max_running_requests,
        )
        from sglang.srt.mem_cache.allocation_sizing import (
            decode_ahead_for_config,
            req_to_token_row_width,
        )

        narrow_bispec = ServerArgs(
            model_path="",
            speculative_algorithm="EAGLE3",
            enable_bispec=True,
            device="cuda",
            speculative_num_steps=7,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=8,
            speculative_bispec_max_chain_tokens=3,
        )
        narrow_eagle = ServerArgs(
            model_path="",
            speculative_algorithm="EAGLE3",
            enable_bispec=False,
            device="cuda",
            speculative_num_steps=7,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=8,
        )
        with (
            patch(
                "sglang.srt.arg_groups.speculative_hook.get_device_memory_capacity",
                return_value=81559,
            ),
            patch(
                "sglang.srt.arg_groups.speculative_hook._vram_headroom_max_running_requests",
                return_value=64,
            ),
        ):
            self.assertEqual(
                _default_speculative_max_running_requests(narrow_bispec), 48
            )
            self.assertEqual(
                _default_speculative_max_running_requests(narrow_eagle), 64
            )
        self.assertEqual(
            req_to_token_row_width(
                4096,
                page_size=1,
                speculative_algorithm="EAGLE3",
                speculative_num_steps=6,
                speculative_eagle_topk=4,
                max_draft_tokens=48,
                enable_bispec=True,
                bispec_base_draft_tokens=32,
                bispec_max_chain_tokens=36,
                bispec_enable_hedge=True,
            ),
            4096
            + decode_ahead_for_config(
                alloc_page_size=1,
                speculative_algorithm="EAGLE3",
                speculative_num_steps=6,
                speculative_eagle_topk=4,
                max_draft_tokens=48,
                enable_bispec=True,
                bispec_base_draft_tokens=32,
                bispec_max_chain_tokens=36,
                bispec_enable_hedge=True,
            ),
        )

        # Bare SimpleNamespace without spec_num_proposed_drafts must not fail settlement.
        bare_req = SimpleNamespace(
            spec_verify_ct=0,
            spec_num_correct_drafts=0,
            update_spec_correct_drafts_histogram=lambda _n: None,
        )
        _record_spec_verify(bare_req, 3, None, None)
        self.assertEqual(bare_req.spec_verify_ct, 1)
        self.assertEqual(bare_req.spec_num_correct_drafts, 3)
        self.assertFalse(hasattr(bare_req, "spec_num_proposed_drafts"))

        # Partial geometry: (steps=4, draft=5, topk=None) resolves topk=1 cleanly,
        # while (steps=3, draft=8, topk=None) raises a descriptive ValueError.
        partial_chain = ServerArgs(
            model_path="",
            speculative_algorithm="EAGLE3",
            enable_bispec=True,
            speculative_num_steps=4,
            speculative_num_draft_tokens=5,
            device="cuda",
        )
        resolve_bispec_launch_defaults(partial_chain)
        configure_bispec(partial_chain)
        with self.assertRaisesRegex(ValueError, "speculative-eagle-topk"):
            resolve_bispec_launch_defaults(
                ServerArgs(
                    model_path="",
                    speculative_algorithm="EAGLE3",
                    enable_bispec=True,
                    speculative_num_steps=3,
                    speculative_num_draft_tokens=8,
                    device="cuda",
                )
            )

        # Dynamic per-request proposal override prevents spec_accept_rate > 1.0.
        meta_info: dict = {}
        populate_spec_info(
            meta_info,
            num_draft_tokens=5,
            completion_tokens=9,
            verify_ct=1,
            num_correct_drafts=8,
            num_proposed_drafts=12,
            num_cap_tokens=None,
            num_block_accept_tokens=None,
            correct_drafts_histogram=[0] * 8 + [1],
            cap_lens_histogram=None,
        )
        self.assertAlmostEqual(meta_info["spec_accept_rate"], 8.0 / 12.0, places=6)
        self.assertEqual(meta_info["spec_num_proposed_drafts"], 12)

        # Split HybridAttnBackend resolves TARGET_VERIFY cleanly; SWA target runners fail.
        TritonStub = type(
            "TritonAttnBackend",
            (),
            {
                "use_mla": False,
                "needs_cpu_seq_lens": False,
                "resolve": lambda self, _mode: self,
            },
        )
        FAStub = type(
            "FlashAttentionBackend",
            (),
            {
                "fa_impl_ver": 3,
                "has_swa": False,
                "needs_cpu_seq_lens": False,
                "resolve": lambda self, _mode: self,
            },
        )
        self.addCleanup(reset_context)
        with tempfile.TemporaryDirectory() as tmp_model_dir:
            with open(os.path.join(tmp_model_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "architectures": ["Qwen3MoeForCausalLM"],
                        "model_type": "qwen3_moe",
                        "hidden_size": 128,
                        "intermediate_size": 256,
                        "moe_intermediate_size": 64,
                        "num_experts": 8,
                        "num_experts_per_tok": 2,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "num_hidden_layers": 2,
                        "vocab_size": 256,
                    },
                    f,
                )
            reset_context()
            with unittest.mock.patch(
                "sglang.srt.arg_groups.speculative_hook.current_platform.supports_speculative_algorithm",
                return_value=True,
            ):
                publish(
                    ServerArgs(
                        model_path=tmp_model_dir,
                        speculative_algorithm="BISPEC",
                        speculative_draft_model_path=tmp_model_dir,
                        speculative_num_steps=4,
                        speculative_eagle_topk=1,
                        speculative_num_draft_tokens=5,
                        speculative_bispec_max_chain_tokens=16,
                        speculative_bispec_enable_hedge=True,
                        attention_backend="triton",
                        device="cpu",
                        speculative_bispec_enable_dual_plane_experts=False,
                    ),
                    role="test",
                )
            runner_ok = SimpleNamespace(
                kv_cache_dtype=torch.bfloat16,
                token_to_kv_pool=None,
                req_to_token_pool=None,
                runner_ids=None,
                sliding_window_size=None,
            )
            hybrid_attn = HybridAttnBackend(
                model_runner=runner_ok,
                prefill_backend=FAStub(),
                decode_backend=TritonStub(),
            )
            _validate_target_verify_attn_backend(
                hybrid_attn,
                target_runner=runner_ok,
            )
            with self.assertRaises(ValueError):
                _validate_target_verify_attn_backend(
                    hybrid_attn,
                    target_runner=SimpleNamespace(sliding_window_size=4096),
                )
            # Tight KV decode-ahead bound: 2 * max(5, 16 + 5, 24) = 48 (not 80).
            self.assertEqual(get_decode_ahead(), 48)

            # Transition accounting: target-only -> 2 fixed EAGLE rounds (4 each) ->
            # 1 dynamic BiSpec round (0 correct / 4 proposed) -> 1 fixed EAGLE round (2 / 4).
            trans_req = SimpleNamespace(
                spec_verify_ct=0,
                spec_target_only_ct=0,
                spec_num_correct_drafts=0,
                spec_num_proposed_drafts=None,
                update_spec_correct_drafts_histogram=lambda _n: None,
            )
            _record_spec_verify(trans_req, 0, None, None, has_draft_proposals=False)
            _record_spec_verify(trans_req, 4, None, None)
            _record_spec_verify(trans_req, 4, None, None)
            _record_spec_verify(trans_req, 0, None, None, num_proposed_drafts=4)
            _record_spec_verify(trans_req, 2, None, None)
            self.assertEqual(trans_req.spec_num_correct_drafts, 10)
            self.assertEqual(trans_req.spec_num_proposed_drafts, 16)
            trans_meta: dict = {}
            populate_spec_info(
                trans_meta,
                num_draft_tokens=5,
                completion_tokens=15,
                verify_ct=trans_req.spec_verify_ct,
                target_only_ct=trans_req.spec_target_only_ct,
                num_correct_drafts=trans_req.spec_num_correct_drafts,
                num_proposed_drafts=trans_req.spec_num_proposed_drafts,
                num_cap_tokens=None,
                num_block_accept_tokens=None,
                correct_drafts_histogram=None,
                cap_lens_histogram=None,
            )
            self.assertAlmostEqual(
                trans_meta["spec_accept_rate"], 10.0 / 16.0, places=6
            )

            # Enabling dual-plane packing on a dense model (0 FusedMoE layers) must fail loudly.
            reset_context()
            pack_args = ServerArgs(
                model_path=tmp_model_dir,
                speculative_algorithm="EAGLE3",
                enable_bispec=True,
                speculative_bispec_enable_dual_plane_experts=True,
                device="cpu",
            )
            pack_args._resolution_finished = True
            publish(pack_args, role="test")
            with self.assertRaises(RuntimeError):
                validate_and_log_bispec_moe_packing(torch.nn.Linear(8, 8))

            # Mixed greedy (temp=0.0) + stochastic (temp=0.7) temperature guard stays finite.
            mix_logits = torch.tensor(
                [[0.0, 3.0, 0.0, -1.0], [2.0, 1.0, 0.5, -2.0]], dtype=torch.float32
            )
            s_cpu = SamplingBatchInfo(
                vocab_size=4,
                device="cpu",
                temperatures=torch.tensor([[0.0], [0.7]], dtype=torch.float32),
                top_ps=torch.tensor([1.0, 1.0], dtype=torch.float32),
                top_ks=torch.tensor([-1, -1], dtype=torch.int32),
                min_ps=torch.tensor([0.0, 0.0], dtype=torch.float32),
                facts=SamplingFacts(),
            )
            probs_cpu = _compute_target_sampling_probs(
                mix_logits, s_cpu, rows_per_request=1
            )
            self.assertTrue(bool(torch.isfinite(probs_cpu).all().item()))
            torch.testing.assert_close(
                probs_cpu.sum(dim=-1), torch.ones((2,), dtype=torch.float32)
            )
            reset_context()

    def test_dense_intermediate_buckets_dynamic_w_star_suffix_and_2tok_hedge(self):
        # Compact intermediate audit buckets (20, 28, 40) eliminate staircase jumps.
        s_20 = RequestFilterState(
            committed_seq_len=16,
            is_greedy=True,
            carry_tokens=list(range(14)),
            carry_preds=list(range(1, 15)),
            min_margin=0.3,
            weakest_pos=4,
            hedge_token=77,
        )
        self.assertEqual(
            select_audit_bucket(
                [s_20],
                hedge_flags=[True],
                base_draft_tokens=16,
                max_audit_width=48,
                prefer_lookahead=5,
            ),
            20,
        )
        self.assertEqual(
            select_audit_bucket(
                [s_20],
                hedge_flags=[True],
                base_draft_tokens=16,
                max_audit_width=48,
                prefer_lookahead=13,
            ),
            28,
        )
        s_40 = RequestFilterState(
            committed_seq_len=16,
            is_greedy=True,
            carry_tokens=list(range(27)),
            carry_preds=list(range(1, 28)),
            min_margin=0.3,
            weakest_pos=8,
            hedge_token=77,
        )
        self.assertEqual(
            select_audit_bucket(
                [s_40],
                hedge_flags=[True],
                base_draft_tokens=32,
                max_audit_width=48,
                prefer_lookahead=12,
            ),
            40,
        )

        # MoE-OptTree W* prunes uncertain prose trees to narrow buckets and expands
        # high-confidence deep trunks across intermediate/wide buckets.
        ctrl = BiSpecOnlineController(
            draft_width=32,
            max_audit_width=48,
            num_experts=128,
            num_experts_per_tok=8,
        )
        low_conf_scores = [0.55, 0.22, 0.10] + [0.003] * 28
        w_low, _, _ = ctrl.select_optimal_direct_width(
            low_conf_scores, batch_size=1, min_rem_budget=64, min_width=8
        )
        self.assertIn(w_low, (8, 12))

        high_conf_scores = [max(0.18, 0.96 - 0.026 * i) for i in range(31)]
        w_high, _, raw_high = ctrl.select_optimal_direct_width(
            high_conf_scores, batch_size=1, min_rem_budget=64, min_width=8
        )
        self.assertGreaterEqual(w_high, 20)
        self.assertGreater(raw_high, 10.0)

        # Cross-domain calibration drop + per-request reset prevents prose starvation.
        for _ in range(4):
            ctrl.observe_draft_score_calibration(4.0, 0.5)
        low_alpha = ctrl.draft_alpha
        self.assertLess(low_alpha, 0.65)
        ctrl.reset_for_new_request()
        self.assertGreater(ctrl.draft_alpha, low_alpha + 0.15)

        # In-request suffix matcher prefers longest match and breaks ties by recency.
        hist = [
            10,
            20,
            30,
            40,
            50,
            101,
            102,
            9,
            20,
            30,
            40,
            50,
            201,
            202,
            203,
            7,
            20,
            30,
            40,
            50,
        ]
        cont, mlen = find_suffix_continuation(hist, max_cont=6, min_match=4)
        self.assertEqual(mlen, 4)
        self.assertEqual(cont[:3], [201, 202, 203])
        empty_cont, empty_mlen = find_suffix_continuation(
            [1, 2, 3, 1, 2], max_cont=4, min_match=4
        )
        self.assertEqual((empty_cont, empty_mlen), ([], 0))

        # 2-token shadow hedge recovery commits both hedge tokens + 2nd hedge prediction.
        s_2h = RequestFilterState(
            committed_seq_len=10,
            is_greedy=True,
            carry_tokens=[11, 12, 13],
            carry_preds=[12, 13, 14],
            filter_rounds=1,
            min_margin=0.25,
            weakest_pos=1,
            hedge_token=91,
            hedge_next_token=92,
        )
        layout_2h = build_coalesced_audit_layout(
            [s_2h],
            hedge_flags=[True],
            sub_tokens_list=[[14, 15, 16]],
            sub_positions_list=[[13, 14, 15]],
            sub_qlen_masks_2d=[torch.tril(torch.ones((3, 3), dtype=torch.bool))],
            sub_rnt_cpu_list=[[1, 2, -1]],
            sub_rns_cpu_list=[[-1, -1, -1]],
            audit_width=8,
            spec_steps=4,
            tree_mask_mode=TreeMaskMode.QLEN_ONLY,
            device="cpu",
        )
        self.assertEqual(layout_2h.hedge_positions, [6])
        self.assertEqual(layout_2h.draft_tokens_cpu[0][6:8], [91, 92])
        dec_2h = resolve_request_audit_commit(
            s_2h,
            draft_tokens_row=layout_2h.draft_tokens_cpu[0],
            greedy_preds_row=[12, 91, 14, 15, 16, 17, 92, 93],
            retrieve_next_token_row=layout_2h.retrieve_next_token_cpu[0],
            retrieve_next_sibling_row=layout_2h.retrieve_next_sibling_cpu[0],
            hedge_pos=layout_2h.hedge_positions[0],
            max_new_tokens_remaining=16,
            stop_token_ids=set(),
        )
        self.assertTrue(dec_2h.hedge_hit)
        self.assertEqual(dec_2h.accept_indices, [0, 1, 6, 7])
        self.assertEqual(dec_2h.accept_tokens, [12, 91, 92, 93])

    def test_graph_topology_depth_mask_suffix_lifecycle_and_continuous_batch_contracts(
        self,
    ):
        from unittest.mock import patch

        from sglang.srt.layers.attention.verify_mask import maybe_create_verify_mask
        from sglang.srt.speculative.bispec_worker import (
            AuditGraphEntry,
            BiSpecVerifyInput,
            _materialized_eagle_verify_mask_mode,
            can_replay_audit_graph_entry,
            lookup_request_bound_suffix,
            resolve_audit_mask_mode_and_buffer,
            sanitize_suffix_continuation,
            select_audit_verify_dispatch,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftInput
        from sglang.srt.speculative.spec_utils import select_top_k_tokens

        def _make_vi(*, width: int, depth: int, tree_topk: int) -> BiSpecVerifyInput:
            vi = BiSpecVerifyInput(
                draft_token=torch.zeros((width,), dtype=torch.int64),
                custom_mask=torch.ones((width * width,), dtype=torch.bool),
                positions=torch.arange(width, dtype=torch.int64),
                retrieve_index=torch.arange(width, dtype=torch.long).view(1, width),
                retrieve_next_token=torch.full((1, width), -1, dtype=torch.long),
                retrieve_next_sibling=torch.full((1, width), -1, dtype=torch.long),
                retrieve_cum_len=None,
                spec_steps=max(1, depth - 1),
                topk=1 if tree_topk == 1 else 8,
                draft_token_num=width,
                capture_hidden_mode=None,
                seq_lens_sum=8,
                seq_lens_cpu=torch.tensor([8], dtype=torch.int64),
            )
            vi.bispec_max_accept_chain = depth
            vi.bispec_tree_topk = tree_topk
            return vi

        # 1. Causal-only W=4 graph rejects branching trees, while custom-mask
        #    bucket graphs enforce captured tree-depth bounds.
        causal_w4 = AuditGraphEntry(
            attn_backend="triton_chain",
            graph_runner="cg_w4_chain",
            allows_branching=False,
            max_tree_depth_cap=4,
        )
        self.assertTrue(
            can_replay_audit_graph_entry(
                causal_w4, _make_vi(width=4, depth=4, tree_topk=1)
            )
        )
        self.assertFalse(
            can_replay_audit_graph_entry(
                causal_w4, _make_vi(width=4, depth=3, tree_topk=-1)
            )
        )

        fa3_d8 = AuditGraphEntry(
            attn_backend="fa3",
            graph_runner="cg_w24_d8",
            allows_branching=True,
            max_tree_depth_cap=8,
        )
        fa3_w24 = AuditGraphEntry(
            attn_backend="fa3",
            graph_runner="cg_w24_d24",
            allows_branching=True,
            max_tree_depth_cap=24,
        )
        self.assertTrue(
            can_replay_audit_graph_entry(
                fa3_d8, _make_vi(width=24, depth=8, tree_topk=-1)
            )
        )
        for deep_d in (9, 12, 24, 48):
            vi_deep = _make_vi(width=max(24, deep_d), depth=deep_d, tree_topk=-1)
            self.assertFalse(can_replay_audit_graph_entry(fa3_d8, vi_deep))
            self.assertEqual(
                can_replay_audit_graph_entry(fa3_w24, vi_deep), deep_d <= 24
            )

        # 2. Uncaptured topk=1 FA3 irregular suffix verify forces FULL_MASK and skips
        #    the undersized QLEN_ONLY buffer allocated with is_read=False.
        unread_qlen_mask = maybe_create_verify_mask(
            is_draft_runner=False,
            skip_prefill=False,
            max_bs=2,
            max_kv_len=128,
            num_draft_tokens=8,
            device="cpu",
            is_read=False,
        )
        assert unread_qlen_mask is not None
        self.assertEqual(unread_qlen_mask.mode, TreeMaskMode.QLEN_ONLY)
        self.assertFalse(unread_qlen_mask.is_read)
        fa3_topk1_stub = SimpleNamespace(verify_mask=unread_qlen_mask)
        with patch(
            "sglang.srt.speculative.bispec_worker.default_tree_mask_mode",
            return_value=TreeMaskMode.FULL_MASK,
        ):
            mode_irreg, buf_irreg = resolve_audit_mask_mode_and_buffer(
                fa3_topk1_stub,
                bs=2,
                width=8,
                base_draft_width=8,
                is_irregular_tree=True,
                can_use_bucket_graph=False,
                fallback_tree_mask_mode=TreeMaskMode.FULL_MASK,
            )
        self.assertEqual(mode_irreg, TreeMaskMode.FULL_MASK)
        self.assertIsNone(buf_irreg)

        # P0-B: Raw topk=1 FA3 chain (layout=None, QLEN_ONLY 4x4=16 mask on prefix 4096,
        # even when seq_lens_cpu is None and GPU default tree_mask_mode is FULL_MASK)
        # must reject FULL_MASK custom-mask W=4 bucket graph and bind base causal graph.
        mat_mode_fa3 = _materialized_eagle_verify_mask_mode(
            fa3_topk1_stub, TreeMaskMode.FULL_MASK
        )
        self.assertEqual(mat_mode_fa3, TreeMaskMode.QLEN_ONLY)
        vi_raw_fa3 = BiSpecVerifyInput(
            draft_token=torch.zeros((4,), dtype=torch.int64),
            custom_mask=torch.tril(torch.ones((4, 4), dtype=torch.bool)).reshape(-1),
            positions=torch.arange(4096, 4100, dtype=torch.int64),
            retrieve_index=torch.arange(4, dtype=torch.long).view(1, 4),
            retrieve_next_token=torch.tensor([[1, 2, 3, -1]], dtype=torch.long),
            retrieve_next_sibling=torch.full((1, 4), -1, dtype=torch.long),
            retrieve_cum_len=None,
            spec_steps=3,
            topk=1,
            draft_token_num=4,
            capture_hidden_mode=None,
            seq_lens_sum=0,
            seq_lens_cpu=None,
        )
        vi_raw_fa3.bispec_max_accept_chain = 4
        vi_raw_fa3.bispec_tree_topk = 1
        vi_raw_fa3.bispec_mask_mode = mat_mode_fa3
        fa3_custom_w4 = AuditGraphEntry(
            attn_backend="fa3_custom_w4_full",
            graph_runner="cg_fa3_custom_w4",
            allows_branching=True,
            max_tree_depth_cap=4,
            expected_mask_mode=TreeMaskMode.FULL_MASK,
            reads_custom_mask=True,
        )
        fa3_base_w4 = AuditGraphEntry(
            attn_backend="fa3_base_w4_chain",
            graph_runner="cg_fa3_base_w4",
            allows_branching=False,
            max_tree_depth_cap=4,
            expected_mask_mode=TreeMaskMode.QLEN_ONLY,
            reads_custom_mask=False,
        )
        self.assertFalse(
            can_replay_audit_graph_entry(
                fa3_custom_w4,
                vi_raw_fa3,
                producer_mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        # Even without bispec_mask_mode and with seq_lens_cpu=None, FULL_MASK capacity
        # check (min_cells = bs * w * (w + 1) = 20 > 16) and custom_mask=None rejection
        # independently reject QLEN_ONLY or missing custom masks.
        vi_unmarked = BiSpecVerifyInput(
            draft_token=vi_raw_fa3.draft_token,
            custom_mask=vi_raw_fa3.custom_mask,
            positions=vi_raw_fa3.positions,
            retrieve_index=vi_raw_fa3.retrieve_index,
            retrieve_next_token=vi_raw_fa3.retrieve_next_token,
            retrieve_next_sibling=vi_raw_fa3.retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=3,
            topk=1,
            draft_token_num=4,
            capture_hidden_mode=None,
            seq_lens_sum=None,
            seq_lens_cpu=None,
        )
        vi_unmarked.bispec_max_accept_chain = 4
        vi_unmarked.bispec_tree_topk = 1
        self.assertFalse(
            can_replay_audit_graph_entry(
                fa3_custom_w4,
                vi_unmarked,
                producer_mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        vi_unmarked.custom_mask = None
        self.assertFalse(
            can_replay_audit_graph_entry(
                fa3_custom_w4,
                vi_unmarked,
                producer_mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        sel_entry, sel_attn = select_audit_verify_dispatch(
            vi_raw_fa3,
            width=4,
            base_draft_width=4,
            layout_is_none=True,
            is_pure_chain_audit=True,
            producer_mask_mode=TreeMaskMode.FULL_MASK,
            bucket_entry=fa3_custom_w4,
            base_entry=fa3_base_w4,
            base_attn_backend="fa3_base_w4_chain",
        )
        self.assertIs(sel_entry, fa3_base_w4)
        self.assertEqual(sel_attn, "fa3_base_w4_chain")

        # 3. Continuous-batching pool-indexed FutureMap relay + shallow-to-deep
        #    select_top_k_tokens require persistent configured topk width across draft_extend.
        from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
        from sglang.srt.model_executor.forward_mode import ForwardMode

        cfg_topk = 8
        surviving_after_shallow = EagleDraftInput(
            topk_p=torch.full((1, cfg_topk), 0.125, dtype=torch.float32),
            topk_index=torch.arange(cfg_topk, dtype=torch.int64).view(1, cfg_topk),
            hidden_states=torch.ones((1, 16), dtype=torch.float32),
            bonus_tokens=torch.tensor([42], dtype=torch.int64),
        )
        fresh_prefill = EagleDraftInput(
            topk_p=torch.full((1, cfg_topk), 0.125, dtype=torch.float32),
            topk_index=(torch.arange(cfg_topk, dtype=torch.int64) + 10).view(
                1, cfg_topk
            ),
            hidden_states=torch.full((1, 16), 2.0, dtype=torch.float32),
            bonus_tokens=torch.tensor([99], dtype=torch.int64),
        )
        mismatched_width = EagleDraftInput(
            topk_p=torch.full((1, 2), 0.5, dtype=torch.float32),
            topk_index=torch.tensor([[7, 8]], dtype=torch.int64),
            hidden_states=torch.ones((1, 16), dtype=torch.float32),
            bonus_tokens=torch.tensor([7], dtype=torch.int64),
        )
        publish(
            ServerArgs(model_path="dummy", disable_overlap_schedule=True), role="test"
        )
        try:
            with patch("sglang.srt.managers.overlap_utils._is_cuda", False):
                future_map = FutureMap(
                    device="cpu",
                    spec_algo=SpeculativeAlgorithm.EAGLE3,
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.zeros((8, 16), dtype=torch.int32)
                    ),
                )
            slot0 = torch.tensor([0], dtype=torch.int64)
            slot1 = torch.tensor([1], dtype=torch.int64)
            future_map.stash(
                slot0,
                RelayPayload.from_draft_input(surviving_after_shallow),
                indices_cpu=slot0,
            )
            future_map.stash(
                slot1,
                RelayPayload.from_draft_input(fresh_prefill),
                indices_cpu=slot1,
            )
            slot2 = torch.tensor([2], dtype=torch.int64)
            with self.assertRaises(RuntimeError):
                future_map.stash(
                    slot2,
                    RelayPayload.from_draft_input(mismatched_width),
                    indices_cpu=slot2,
                )
            merged_batch = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
                req_pool_indices_cpu=torch.tensor([0, 1], dtype=torch.int64),
                seq_lens=torch.tensor([16, 20], dtype=torch.int64),
                spec_info=None,
            )
            future_map._resolve_spec_extras(merged_batch)
            merged_draft = merged_batch.spec_info
        finally:
            reset_context()
        self.assertIsInstance(merged_draft, EagleDraftInput)
        self.assertEqual(tuple(merged_draft.topk_p.shape), (2, cfg_topk))
        self.assertEqual(tuple(merged_draft.topk_index.shape), (2, cfg_topk))
        self.assertEqual(
            merged_draft.topk_index.tolist(),
            [list(range(cfg_topk)), list(range(10, 10 + cfg_topk))],
        )
        self.assertEqual(merged_draft.bonus_tokens.tolist(), [42, 99])
        in_ids, hid_rep, scores_0, _ = select_top_k_tokens(
            0,
            merged_draft.topk_p,
            merged_draft.topk_index,
            merged_draft.hidden_states,
            None,
            cfg_topk,
        )
        self.assertEqual(tuple(in_ids.shape), (2 * cfg_topk,))
        self.assertEqual(tuple(hid_rep.shape), (2 * cfg_topk, 16))
        self.assertEqual(tuple(scores_0.shape), (2, cfg_topk))

        # 4. Request-bound suffix index isolates sequential requests reusing the same
        #    client rid, survives output retraction, and excludes multimodal/OOV IDs.
        pattern_12 = list(range(100, 112))
        cont_10 = list(range(200, 210))
        req_a = SimpleNamespace(
            rid="shared-client-rid",
            origin_input_ids=pattern_12 + cont_10,
            output_ids=list(pattern_12[:8]),
            multimodal_inputs=None,
        )
        # Grow output_ids incrementally to trigger hit on req_a.
        self.assertEqual(lookup_request_bound_suffix(req_a, 10, vocab_size=1000)[0], [])
        req_a.output_ids.extend(pattern_12[8:])
        hit_a, mlen_a = lookup_request_bound_suffix(req_a, 10, vocab_size=1000)
        self.assertEqual(mlen_a, 12)
        self.assertEqual(hit_a, cont_10)

        # Retraction (output_ids shrinks from 12 -> 6 and regrows differently) rebuilds cleanly.
        req_a.output_ids = list(pattern_12[:6])
        self.assertEqual(
            lookup_request_bound_suffix(req_a, 10, vocab_size=1000), ([], 0)
        )
        req_a.output_ids.extend([701, 702, 703, 704, 705, 706])
        self.assertEqual(
            lookup_request_bound_suffix(req_a, 10, vocab_size=1000), ([], 0)
        )

        # In-place equal-length output replacement or interior prompt replacement invalidates cache.
        req_a.output_ids = list(pattern_12)
        self.assertEqual(
            lookup_request_bound_suffix(req_a, 10, vocab_size=1000), (cont_10, 12)
        )
        req_a.origin_input_ids = (
            [pattern_12[0]]
            + [801, 802, 803, 804, 805, 806, 807, 808, 809, 810]
            + [pattern_12[-1]]
            + cont_10
        )
        self.assertEqual(
            lookup_request_bound_suffix(req_a, 10, vocab_size=1000), ([], 0)
        )

        # Sequential distinct request reusing rid="shared-client-rid" with 80 prompt
        # tokens + 2 output tokens must not IndexError or leak req_a's continuation.
        req_b = SimpleNamespace(
            rid="shared-client-rid",
            origin_input_ids=list(range(300, 380)),
            output_ids=[381, 382],
            multimodal_inputs=None,
        )
        self.assertEqual(
            lookup_request_bound_suffix(req_b, 12, vocab_size=1000), ([], 0)
        )

        # Equal-length replacement sharing rid and ending with req_a's pattern_12
        # (appearing only once in req_c) must not reuse req_a's continuation.
        req_c = SimpleNamespace(
            rid="shared-client-rid",
            origin_input_ids=list(range(500, 522)),
            output_ids=list(pattern_12),
            multimodal_inputs=None,
        )
        self.assertEqual(
            lookup_request_bound_suffix(req_c, 12, vocab_size=1000), ([], 0)
        )

        # Multimodal requests and out-of-vocab placeholder IDs never enter target verify.
        req_mm = SimpleNamespace(
            rid="mm-req",
            origin_input_ids=pattern_12 + cont_10,
            output_ids=list(pattern_12),
            multimodal_inputs=object(),
        )
        self.assertEqual(
            lookup_request_bound_suffix(req_mm, 12, vocab_size=1000), ([], 0)
        )
        self.assertEqual(
            sanitize_suffix_continuation([10, 20, 32005, 30], 32000), [10, 20]
        )
        req_oov = SimpleNamespace(
            rid="oov-req",
            origin_input_ids=pattern_12
            + [201, 202, 99999, 204, 205, 206, 207, 208, 209],
            output_ids=list(pattern_12),
            multimodal_inputs=None,
        )
        self.assertEqual(
            lookup_request_bound_suffix(req_oov, 12, vocab_size=1000), ([], 0)
        )

    def test_lookahead_rule_bootstrap_pricing_and_survival_adaptation(self):
        """Regression guard for BiSpecLookaheadRule bootstrap, Bellman pricing,
        bounded survival adaptation, and removal of the BS<=4 filter bypass.

        Turns red if two-point log-log latency bootstrap collapses, precomputed_mass
        diverges from paths, cheap narrow passes fail to beat immediate audit,
        stale carry hits prevent survival_prob from dropping on rollbacks, or
        BiSpecOnlineController reintroduces a hard BS<=4 filter bypass.
        """
        buckets = (4, 8, 12, 16, 20, 24, 28, 32, 40, 48)
        rule = BiSpecLookaheadRule(
            sizes=buckets, fresh=8, proposal=32, survival_cap=20.0
        )

        # 1. Cold bootstrap: 1st cruise trial + 1st audit + 2nd cruise trial (self-heals
        #    cold spike) + maximally separated 2nd audit width.
        self.assertEqual(rule.choose([0], [99.0]), 0)
        rule.observe(0, 42.0)  # cold JIT spike
        w1 = rule.choose([0], [99.0])
        self.assertIn(w1, buckets)
        self.assertGreater(w1, 8)
        rule.observe(w1, 30.0)  # cold first audit spike
        # 2nd cruise trial self-heals cold trial_time spike (42.0 -> 8.0).
        self.assertEqual(rule.choose([0], [99.0]), 0)
        rule.observe(0, 8.0)
        self.assertAlmostEqual(rule.trial_time, 8.0, places=3)
        w2 = rule.choose([0], [99.0])
        self.assertNotEqual(w2, w1)
        self.assertIn(w2, (buckets[0], buckets[-1]))
        # Negative bootstrap slope (w2 > w1 but t2 < t1) discards cold first audit.
        if w2 > w1:
            rule.observe(w2, 22.0)
            self.assertEqual(rule.verifies, 1)
            self.assertEqual(rule.var, 0.0)

        # Exact power-law latency modeling 48L Full8p4 exact audit: t(w) = 14.0 * (w / 4)^0.25
        t1 = 14.0 * ((w1 / 4.0) ** 0.25)
        t2 = 14.0 * ((w2 / 4.0) ** 0.25)
        rule_fit = BiSpecLookaheadRule(sizes=buckets, fresh=8, proposal=32)
        rule_fit.observe(0, 7.5)
        rule_fit.observe(0, 7.5)
        rule_fit.observe(w1, t1)
        rule_fit.observe(w2, t2)
        self.assertAlmostEqual(rule_fit.beta, 0.25, places=3)

        # 2. High-confidence valid depth-7 probability tree (each level sums <= 1.0,
        #    total expected draft acceptance ~5.3 <= 7) cruises on cheap narrow trials
        #    (7.5 ms vs 16.6 ms audit) and matches precomputed_mass vs raw paths identically.
        high_scores = (
            [0.95, 0.90, 0.85, 0.78, 0.68, 0.55, 0.40] + [0.015] * 16 + [0.002] * 24
        )
        pre_mass = [[0.0]]
        acc = 0.0
        for s in sorted(high_scores, reverse=True):
            acc += s
            pre_mass[0].append(acc)
        act_paths = rule_fit.choose([0], [99.0], paths=[high_scores])
        act_pre = rule_fit.choose([0], [99.0], precomputed_mass=pre_mass)
        self.assertEqual(act_paths, 0)
        self.assertEqual(act_pre, act_paths)

        # When narrow trials become nearly as expensive as exact audit, rule skips cruising.
        rule_slow_narrow = BiSpecLookaheadRule(sizes=buckets, fresh=8, proposal=32)
        rule_slow_narrow.observe(0, 14.0)
        rule_slow_narrow.observe(0, 14.0)
        rule_slow_narrow.observe(w1, t1)
        rule_slow_narrow.observe(w2, t2)
        self.assertGreater(
            rule_slow_narrow.choose([0], [99.0], precomputed_mass=pre_mass), 0
        )

        # Forced verify on broad high-mass tree picks wide bucket; concentrated low-mass
        # prose tree picks compact W*.
        broad_scores = [
            0.50,
            0.48,
            0.45,
            0.42,
            0.38,
            0.35,
            0.32,
            0.28,
            0.25,
            0.22,
            0.20,
            0.18,
            0.16,
            0.15,
            0.14,
            0.13,
            0.12,
            0.11,
            0.10,
            0.09,
            0.08,
            0.07,
            0.06,
            0.05,
        ] + [0.01] * 23
        w_high = rule_fit.choose([0], [99.0], must_verify=True, paths=[broad_scores])
        self.assertGreaterEqual(w_high, 24)
        low_scores = [0.45, 0.18, 0.08] + [0.002] * 44
        w_low = rule_fit.choose([0], [99.0], must_verify=True, paths=[low_scores])
        self.assertLessEqual(w_low, 16)

        # 3. Bounded survival posterior adapts quickly when rollbacks begin.
        for _ in range(10):
            rule_fit.observe(16, 13.0, kept=6, misses=0)
        q_high = rule_fit.survival_prob
        self.assertGreater(q_high, 0.95)
        for _ in range(12):
            rule_fit.observe(16, 13.0, kept=1, misses=4)
        self.assertLess(rule_fit.survival_prob, 0.65)
        # Collapsed survival + risky carry margin triggers audit instead of cruising.
        self.assertGreater(rule_fit.choose([12], [0.05], precomputed_mass=pre_mass), 12)

        # 4. Context-length deconfounding: mixing long-prompt narrow audits (S=1100, W=12)
        #    with short-prompt wide audits (S=200, W=48) must NOT collapse beta to 0.
        rule_ctx = BiSpecLookaheadRule(sizes=buckets, fresh=8, proposal=32)
        rule_ctx.observe(0, 14.0, seq_len=300.0)
        rule_ctx.observe(0, 18.0, seq_len=1100.0)
        # True model: t(W, S) = 13.0 * (W / 4)^0.25 * exp(0.25 * (S / 1000))
        for w_obs, s_obs in (
            (12, 1100.0),
            (48, 200.0),
            (16, 1050.0),
            (48, 300.0),
            (8, 950.0),
            (32, 350.0),
        ):
            t_obs = (
                13.0
                * ((w_obs / 4.0) ** 0.25)
                * (2.718281828 ** (0.25 * s_obs / 1000.0))
            )
            rule_ctx.observe(w_obs, t_obs, seq_len=s_obs)
        self.assertGreater(rule_ctx.beta, 0.18)
        self.assertGreater(rule_ctx.beta_seq, 0.15)
        self.assertLess(
            rule_ctx.estimate_audit_ms(16, seq_len=300.0),
            rule_ctx.estimate_audit_ms(16, seq_len=1100.0),
        )

        # 5. Hardware-calibrated base table preserves BS=4 plateau (M=48==M=64),
        #    adapts instantaneously across seq_len shifts (S=1120 -> S=300), and
        #    yield_scales stops money-losing low-yield cruises on overconfident drafts.
        bs4_base = {
            4: 15.0,
            8: 18.0,
            12: 23.4,
            16: 23.5,
            20: 25.0,
            24: 26.2,
            32: 28.2,
            48: 33.0,
        }
        rule_hw = BiSpecLookaheadRule(
            sizes=tuple(bs4_base.keys()),
            fresh=8,
            proposal=32,
            base_audit_ms=bs4_base,
            base_trial_ms=14.5,
        )
        # Observe long-context GSM8K (S=1120) latency -> learns KV slope, then
        # immediately predicts short-context MATH-500 (S=300) without stale lag.
        rule_hw.observe(0, 21.5, seq_len=1120.0)
        rule_hw.observe(16, 30.5, seq_len=1120.0)
        self.assertLess(
            rule_hw.estimate_trial_ms(seq_len=300.0),
            rule_hw.estimate_trial_ms(seq_len=1120.0) - 3.5,
        )
        # On BS=4 plateau where W=16 costs almost identically to W=12, direct verify
        # picks >=16 instead of wasting the saturated tile on W=12.
        w_plateau = rule_hw.choose(
            [0] * 4,
            [99.0] * 4,
            must_verify=True,
            paths=[broad_scores] * 4,
            seq_len=1120.0,
        )
        self.assertGreaterEqual(w_plateau, 16)
        # Low-yield overconfident draft (yield_scale=0.30) with narrow trial close
        # to compact audit stops money-losing cruise and picks compact W*.
        bs1_base = {4: 13.5, 8: 14.8, 12: 16.0, 16: 17.2, 24: 19.5, 32: 21.5, 48: 25.0}
        rule_cal = BiSpecLookaheadRule(
            sizes=tuple(bs1_base.keys()),
            fresh=8,
            proposal=32,
            base_audit_ms=bs1_base,
            base_trial_ms=14.2,
        )
        rule_cal.observe(16, 17.7, kept=19, misses=1, seq_len=200.0)
        overconf = [0.65, 0.55, 0.45, 0.35, 0.25, 0.18, 0.12] + [0.02] * 40
        act_low_yield = rule_cal.choose(
            [0],
            [99.0],
            paths=[overconf],
            seq_len=200.0,
            yield_scales=[0.30],
        )
        self.assertGreater(act_low_yield, 0)
        self.assertLessEqual(act_low_yield, 12)

        # 6. BS<=4 no longer hard-bypasses narrow filtering on cold start.
        ctrl = BiSpecOnlineController(
            draft_width=32,
            max_audit_width=48,
            num_experts=128,
            num_experts_per_tok=8,
        )
        self.assertFalse(ctrl.should_bypass_filtering(batch_size=1, min_rem_budget=32))
        self.assertFalse(ctrl.should_bypass_filtering(batch_size=4, min_rem_budget=32))

    def _assert_valid_eagle_tree(
        self,
        parents: torch.Tensor,
        ids: torch.Tensor,
        beam: int,
        depth: int,
        width: int,
    ) -> None:
        bs = ids.shape[0]
        parent_stride = beam * (depth - 1) + 1
        self.assertEqual(tuple(parents.shape), (bs, parent_stride))
        self.assertEqual(tuple(ids.shape), (bs, width - 1))
        max_valid_sel = parent_stride * beam
        for b in range(bs):
            sel = [int(x) for x in ids[b].tolist()]
            par = [int(x) for x in parents[b].tolist()]
            self.assertEqual(len(set(sel)), len(sel), "Duplicate node IDs")
            sel_set = set(sel)
            for sv in sel:
                self.assertGreaterEqual(sv, 0)
                self.assertLess(sv, max_valid_sel)
                cur = sv
                steps = 0
                while True:
                    steps += 1
                    self.assertLessEqual(steps, depth, f"Tree depth > {depth}")
                    ptb = cur // beam
                    if ptb == 0:
                        break
                    self.assertLess(ptb, parent_stride)
                    p_tok_idx = par[ptb]
                    self.assertIn(
                        p_tok_idx,
                        sel_set,
                        f"Missing parent {p_tok_idx} for node {cur} (row {b})",
                    )
                    cur = p_tok_idx

    def test_splice_suffix_branches_preserves_eagle_tree_invariants(self):
        """Regression guard for prepend_pending_tree + splice_suffix_branches_into_tree.

        Turns red if spliced trees violate eagle.cuh's parent_width check, leave
        dangling -1 root parents when carry_len == 0, duplicate node IDs, exceed
        new_depth, or evict high-mass neural draft nodes.
        """
        from sglang.kernels.ops.speculative.bispec_tree_walk import prepend_pending_tree

        _assert_valid_eagle_tree = self._assert_valid_eagle_tree

        beam = 4
        base_steps = 4
        width = 16
        # Build a valid base 2-row draft pool (depth 1: 0..3, depth 2: 4..19, depth 3: 20..35).
        p_len = beam * (base_steps - 1) + 1
        base_parents = torch.full((2, p_len), -1, dtype=torch.long)
        for g in range(1, beam + 1):
            base_parents[:, g] = g - 1
        for g in range(beam + 1, p_len):
            base_parents[:, g] = beam + (g - beam - 1)

        # Row 0: 3-token carry stem; Row 1: 0 carry (tests c_len==0 match & root-slot splice).
        raw_ids = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            ],
            dtype=torch.long,
        )
        raw_toks = torch.arange(100, 132, dtype=torch.long).view(2, 16)
        # First 4 nodes high probability, tail leaves low probability (< 0.02 each).
        raw_scores = torch.tensor(
            [
                [0.95, 0.85, 0.70, 0.55] + [0.01] * 12,
                [0.95, 0.85, 0.70, 0.55] + [0.01] * 12,
            ],
            dtype=torch.float32,
        )
        prefixes = [[501, 502, 503], []]
        p_out, ids_out, toks_out = prepend_pending_tree(
            base_parents, raw_ids, raw_toks, raw_scores, prefixes, beam, width
        )
        base_depth = base_steps + 3
        _assert_valid_eagle_tree(p_out, ids_out, beam, base_depth, width)

        # Construct matching scores tensor [bs, width-1] for the prepended tree.
        aud_scores = torch.tensor(
            [
                [1.0, 1.0, 1.0, 0.95, 0.85, 0.70, 0.55] + [0.01] * 8,
                [0.95, 0.85, 0.70, 0.55] + [0.01] * 11,
            ],
            dtype=torch.float32,
        )
        # Row 0 attaches to carry tip; Row 1 uses free depth-1 slot 3 (c_len == 0, no match).
        suf_p, suf_ids, suf_toks, suf_depth, n_spliced = (
            splice_suffix_branches_into_tree(
                p_out,
                ids_out,
                toks_out,
                aud_scores,
                [[901, 902, 903, 904], [801, 802, 803, 804]],
                [3, 0],
                beam=beam,
                width=width,
                base_depth=base_depth,
            )
        )
        self.assertEqual(n_spliced, 2)
        _assert_valid_eagle_tree(suf_p, suf_ids, beam, suf_depth, width)
        self.assertIn(901, suf_toks[0].tolist())
        self.assertIn(801, suf_toks[1].tolist())

        # Row 1 with c_len == 0 matching depth-1 token raw_toks[1, 0] == 116 attaches to match_id=0.
        suf_p2, suf_ids2, suf_toks2, suf_depth2, n_spliced2 = (
            splice_suffix_branches_into_tree(
                p_out,
                ids_out,
                toks_out,
                aud_scores,
                [[], [116, 811, 812, 813]],
                [3, 0],
                beam=beam,
                width=width,
                base_depth=base_depth,
            )
        )
        self.assertEqual(n_spliced2, 1)
        _assert_valid_eagle_tree(suf_p2, suf_ids2, beam, suf_depth2, width)
        self.assertIn(811, suf_toks2[1].tolist())

        # High-mass neural scores refuse eviction (max_evict_score_sum guard).
        high_aud_scores = torch.full((2, width - 1), 0.5, dtype=torch.float32)
        _, _, _, _, n_spliced_none = splice_suffix_branches_into_tree(
            p_out,
            ids_out,
            toks_out,
            high_aud_scores,
            [[901, 902, 903], [801, 802, 803]],
            [3, 0],
            beam=beam,
            width=width,
            base_depth=base_depth,
        )
        self.assertEqual(n_spliced_none, 0)

    def test_splitkv_chain_graph_entry_contracts(self):
        """Split-KV chain entries bypass custom_mask for tree_topk==1 while rejecting
        branching or over-deep verify inputs. Fails if _make_audit_graph_entry marks
        splitkv chain graphs as branching or ignores max_tree_depth_cap.
        """
        from sglang.srt.speculative.bispec_worker import (
            _make_audit_graph_entry,
            can_replay_audit_graph_entry,
        )

        fake_splitkv_attn = SimpleNamespace(
            use_verify_splitkv=True,
            verify_mask=SimpleNamespace(mode=TreeMaskMode.FULL_MASK, is_read=True),
        )
        entry = _make_audit_graph_entry(
            fake_splitkv_attn,
            object(),
            allows_branching=False,
            max_tree_depth_cap=8,
        )
        self.assertFalse(entry.reads_custom_mask)
        self.assertIsNone(entry.expected_mask_mode)

        chain_vi = SimpleNamespace(
            tree_topk=1, max_tree_depth=8, custom_mask=None, draft_token_num=8
        )
        self.assertTrue(can_replay_audit_graph_entry(entry, chain_vi))
        branch_vi = SimpleNamespace(
            tree_topk=-1, max_tree_depth=4, custom_mask=None, draft_token_num=8
        )
        self.assertFalse(can_replay_audit_graph_entry(entry, branch_vi))
        deep_vi = SimpleNamespace(
            tree_topk=1, max_tree_depth=9, custom_mask=None, draft_token_num=8
        )
        self.assertFalse(can_replay_audit_graph_entry(entry, deep_vi))

    def test_dual_width_bellman_policy_and_mixed_width_survival(self):
        """Dual-width Bellman cruise pricing, width-aware narrow expert budgets,
        and per-segment mixed-width survival attribution. Fails if compact vs wide
        survival posteriors cross-contaminate or attribute early rejections to the
        final cruise width instead of the originating segment.
        """
        from sglang.srt.speculative.bispec_moe_runtime import (
            _effective_filter_budget_ratio,
        )
        from sglang.srt.speculative.bispec_worker import _attribute_carry_survival

        # Width-aware narrow expert budget ratio scales cleanly across BS and W.
        self.assertAlmostEqual(
            _effective_filter_budget_ratio(0.25, 1, tree_width=16),
            0.25 * 0.875,
            places=4,
        )
        self.assertAlmostEqual(
            _effective_filter_budget_ratio(0.25, 4, tree_width=16),
            0.25 * 0.75 * 2.0,
            places=4,
        )
        self.assertAlmostEqual(
            _effective_filter_budget_ratio(0.25, 1, tree_width=32), 0.25, places=4
        )
        self.assertAlmostEqual(
            _effective_filter_budget_ratio(0.25, 4, tree_width=32), 0.50, places=4
        )

        dual_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 20, 24, 32, 48),
            fresh=8,
            proposal=32,
            base_audit_ms={
                4: 16.3,
                8: 18.2,
                12: 20.2,
                16: 20.8,
                24: 24.7,
                32: 27.2,
                48: 33.2,
            },
            base_trial_ms=17.1,
            alt_proposal=16,
            base_alt_trial_ms=13.0,
            base_kv_slope=2.2,
            cruise_margin=1.02,
        )
        conc_scores = [0.85, 0.78, 0.70, 0.62, 0.50, 0.35, 0.20, 0.12] + [0.005] * 39
        self.assertEqual(
            dual_rule.choose(
                [0] * 4, [99.0] * 4, paths=[conc_scores] * 4, seq_len=1150.0
            ),
            0,
        )
        self.assertEqual(dual_rule.last_chosen_trial_width, 16)
        broad_scores = (
            [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65] + [0.16] * 24 + [0.01] * 16
        )
        self.assertEqual(
            dual_rule.choose(
                [0] * 4, [99.0] * 4, paths=[broad_scores] * 4, seq_len=200.0
            ),
            0,
        )
        self.assertEqual(dual_rule.last_chosen_trial_width, 32)

        # Mixed-width carry attribution: req 0 rejects inside W=16 segment (pos 1 of 3);
        # req 1 survives W=16 (4 of 4) and rejects inside W=32 segment (pos 4 of 6).
        surv_by_w, tot_k, tot_m, tot_chk = _attribute_carry_survival(
            carry_lens=[6, 6],
            non_terminal_flags=[True, True],
            num_correct_drafts_per_req=[1, 4],
            carry_segments=[[(16, 3), (32, 3)], [(16, 4), (32, 2)]],
            fallback_width=32,
            audit_width=16,
        )
        self.assertEqual(surv_by_w, {16: (5, 1), 32: (0, 1)})
        self.assertEqual((tot_k, tot_m, tot_chk), (5, 2, 12))

        # P2-3: Tentative terminal carry ([A, B] from W=16 + [C, EOS] from W=32) still
        # credits a genuine earlier rejection at B (corr=1) to W=16, while full
        # acceptance (corr=4) records zero misses.
        term_miss, tk, tm, _ = _attribute_carry_survival(
            carry_lens=[4],
            non_terminal_flags=[False],
            num_correct_drafts_per_req=[1],
            carry_segments=[[(16, 2), (32, 2)]],
            fallback_width=32,
            audit_width=16,
        )
        self.assertEqual(term_miss, {16: (1, 1)})
        self.assertEqual((tk, tm), (1, 1))
        term_pass, _, tm_pass, _ = _attribute_carry_survival(
            carry_lens=[4],
            non_terminal_flags=[False],
            num_correct_drafts_per_req=[4],
            carry_segments=[[(16, 2), (32, 2)]],
            fallback_width=32,
            audit_width=16,
        )
        self.assertEqual(term_pass, {16: (2, 0), 32: (2, 0)})
        self.assertEqual(tm_pass, 0)

        # P2-6: Untested carry tokens beyond audit_width - 1 are censored (no fabricated
        # rejection when all 3 placed carry tokens pass a W=4 audit), and an uncalibrated
        # rule with only W=4 available refuses to initiate a bootstrap cruise.
        cens_map, ck, cm, cchk = _attribute_carry_survival(
            carry_lens=[5],
            non_terminal_flags=[True],
            num_correct_drafts_per_req=[3],
            carry_segments=[[(16, 3), (32, 2)]],
            fallback_width=32,
            audit_width=4,
        )
        self.assertEqual(cens_map, {16: (3, 0)})
        self.assertEqual((ck, cm, cchk), (3, 0, 3))
        tiny_rule = BiSpecLookaheadRule(sizes=(4,), fresh=2, proposal=16)
        self.assertEqual(tiny_rule.choose([0], [99.0]), 4)

        # P2-7: Existing compact carries are priced with q16 rather than q32, shifting
        # optimal audit width down when compact survival is depressed (q16=0.5, q32=0.99).
        seg_rule = BiSpecLookaheadRule(
            sizes=(8, 12, 16, 24, 32, 48),
            fresh=8,
            proposal=32,
            base_audit_ms={8: 12.0, 12: 14.0, 16: 16.0, 24: 20.0, 32: 24.0, 48: 32.0},
            base_trial_ms=11.0,
            alt_proposal=16,
            base_alt_trial_ms=9.0,
        )
        seg_rule.hits, seg_rule.misses = 99.0, 1.0
        seg_rule.alt_hits, seg_rule.alt_misses = 10.0, 10.0
        rich_fresh = [0.85] * 24 + [0.05] * 23
        w_wide_carry = seg_rule.choose(
            [6],
            [20.0],
            must_verify=True,
            paths=[rich_fresh],
            carry_segments=[[(32, 6)]],
        )
        w_compact_carry = seg_rule.choose(
            [6],
            [20.0],
            must_verify=True,
            paths=[rich_fresh],
            carry_segments=[[(16, 6)]],
        )
        self.assertGreater(w_wide_carry, w_compact_carry)

        # P2-8: Periodic controller probes advance after either action and never lock in
        # when c_cnt == 16 (cruise preferred) or d_cnt == 16 (direct preferred).
        ctrl_probe = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        ctrl_probe._live_telemetry_active = True
        ctrl_probe._direct_count_by_bs[1] = 2
        ctrl_probe._cruise_count_by_bs[1] = 16
        ctrl_probe.ema_direct_rate_by_bs[1] = 0.20
        ctrl_probe.ema_cruise_rate_by_bs[1] = 0.30
        decisions_c = [
            ctrl_probe.should_bypass_filtering(batch_size=1, min_rem_budget=32)
            for _ in range(32)
        ]
        # Exactly 2 direct probes in 32 steps (steps 16 and 32), never sticky.
        self.assertEqual(sum(decisions_c), 2)
        self.assertTrue(decisions_c[15])
        self.assertFalse(decisions_c[16])

        ctrl_probe_d = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        ctrl_probe_d._live_telemetry_active = True
        ctrl_probe_d._direct_count_by_bs[1] = 16
        ctrl_probe_d._cruise_count_by_bs[1] = 2
        ctrl_probe_d.ema_direct_rate_by_bs[1] = 0.30
        ctrl_probe_d.ema_cruise_rate_by_bs[1] = 0.20
        decisions_d = [
            ctrl_probe_d.should_bypass_filtering(batch_size=1, min_rem_budget=32)
            for _ in range(32)
        ]
        # Exactly 2 cruise probes (False) in 32 steps (steps 16 and 32), never sticky.
        self.assertEqual(decisions_d.count(False), 2)
        self.assertFalse(decisions_d[15])
        self.assertTrue(decisions_d[16])

        before_q32 = dual_rule.survival_prob
        before_q16 = dual_rule.alt_survival_prob
        dual_rule.observe(
            16,
            22.0,
            seq_len=1100.0,
            trial_width=32,
            survival_by_width={16: (1, 8)},
        )
        self.assertLess(dual_rule.alt_survival_prob, before_q16 - 0.15)
        self.assertAlmostEqual(dual_rule.survival_prob, before_q32, places=6)

        depressed_alt_q = dual_rule.alt_survival_prob
        for _ in range(10):
            dual_rule.observe(16, 22.0, seq_len=1100.0)
        self.assertGreater(dual_rule.alt_survival_prob, depressed_alt_q + 0.05)

        # Compact W=16 trial estimate stays strictly <= W=32 even after noisy observations.
        dual_rule.observe(0, 26.0, seq_len=1100.0, trial_width=16)
        self.assertLess(
            dual_rule.estimate_trial_ms(seq_len=1100.0, proposal_width=16),
            dual_rule.estimate_trial_ms(seq_len=1100.0),
        )
        # Laplace miss floor keeps calibrated survival_prob < 1.0 after clean streaks.
        for _ in range(15):
            dual_rule.observe(16, 22.0, kept=12, misses=0, seq_len=1100.0)
        self.assertLess(dual_rule.survival_prob, 0.999)
        self.assertGreater(dual_rule.survival_prob, 0.99)

        # Cold-start spike guard, monotonic base table, and KV-slope prior.
        rule_spike = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 24, 32, 48),
            fresh=8,
            proposal=16,
            base_audit_ms={4: 11.5, 8: 16.6, 12: 15.7, 16: 17.4, 32: 19.0, 48: 23.2},
            base_trial_ms=13.0,
            base_kv_slope=2.5,
            cruise_margin=1.09,
        )
        self.assertGreaterEqual(
            rule_spike.estimate_audit_ms(12, seq_len=0.0),
            rule_spike.estimate_audit_ms(8, seq_len=0.0),
        )
        self.assertGreater(
            rule_spike.estimate_trial_ms(seq_len=1100.0),
            rule_spike.estimate_trial_ms(seq_len=100.0) + 2.0,
        )
        before_tr = rule_spike.estimate_trial_ms(seq_len=300.0)
        rule_spike.observe(0, 35.0, seq_len=1120.0)
        self.assertAlmostEqual(
            rule_spike.estimate_trial_ms(seq_len=300.0), before_tr, places=4
        )

    def test_qlen_only_triton_eligibility_and_wrapper_guards(self):
        """QLEN_ONLY Triton eligibility checks per-layer attention parameters and KV dtype,
        and refuses to forward unconverted compact masks to stock FULL_MASK extend attention.
        Fails if layer-level logit_cap/xai_temperature_len/sliding_window_size, unsupported
        KV dtypes, or a missing model bypasses rejection, or if fallback accepts a compact mask.
        """
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _can_use_bispec_qlen_only_triton,
        )

        def _make_triton_stub(page_size: int = 1):
            orig_ext = lambda *args, **kwargs: "fallback"
            return (
                type(
                    "TritonAttnBackend",
                    (),
                    {
                        "extend_attention_fwd": staticmethod(orig_ext),
                        "is_draft_runner": False,
                        "skip_prefill": False,
                        "page_size": page_size,
                        "use_mla": False,
                        "enable_deterministic": False,
                        "verify_reads_window_kv_only": False,
                        "window_lengths": {},
                        "use_verify_splitkv": False,
                        "device": "cpu",
                        "_verify_mask": None,
                        "get_cuda_graph_seq_len_fill_value": lambda self: 1,
                        "init_cuda_graph_state": lambda self, max_bs, max_num_tokens, *a, **kw: (
                            setattr(
                                self,
                                "_verify_mask",
                                SimpleNamespace(
                                    buffer=torch.zeros(
                                        max_bs * 16 * 1024, dtype=torch.uint8
                                    ),
                                    mode=TreeMaskMode.FULL_MASK,
                                ),
                            )
                        ),
                    },
                )(),
                orig_ext,
            )

        def _make_target_worker(*layers, kv_cache_dtype=torch.bfloat16):
            mock_mc = SimpleNamespace(
                attn_logit_softcapping=None,
                dtype=torch.bfloat16,
                head_dim=128,
                v_head_dim=128,
                hidden_size=4096,
                num_attention_heads=32,
                get_num_attention_heads=lambda tp: 32 // tp,
                get_num_kv_heads=lambda tp: 4 // tp,
            )
            mock_model = SimpleNamespace(modules=lambda: list(layers))
            return SimpleNamespace(
                model_runner=SimpleNamespace(
                    model_config=mock_mc,
                    model=mock_model,
                    kv_cache_dtype=kv_cache_dtype,
                    sliding_window_size=-1,
                    tp_size=1,
                )
            )

        good_layer = SimpleNamespace(
            logit_cap=0.0,
            xai_temperature_len=-1,
            sliding_window_size=-1,
            qk_head_dim=128,
            v_head_dim=128,
            tp_q_head_num=32,
            tp_k_head_num=4,
            tp_v_head_num=4,
        )
        good_tw = _make_target_worker(good_layer)

        triton_qlen_stub, orig_ext = _make_triton_stub(page_size=1)
        self.assertTrue(
            _can_use_bispec_qlen_only_triton(triton_qlen_stub, good_tw, width=16)
        )
        qlen_worker = SimpleNamespace(
            tree_mask_mode=TreeMaskMode.FULL_MASK, target_worker=good_tw
        )
        BiSpecWorkerV2._bind_bispec_tree_verify_attn(
            qlen_worker, triton_qlen_stub, max_bs=4, width=16
        )
        bound_fn = triton_qlen_stub.extend_attention_fwd
        self.assertIsNot(bound_fn, orig_ext)
        self.assertTrue(
            getattr(triton_qlen_stub, "_bispec_tree_verify_attn_bound", False)
        )
        # Idempotent second binding keeps the same wrapper.
        BiSpecWorkerV2._bind_bispec_tree_verify_attn(
            qlen_worker, triton_qlen_stub, max_bs=4, width=16
        )
        self.assertIs(triton_qlen_stub.extend_attention_fwd, bound_fn)
        triton_qlen_stub.init_cuda_graph_state(4, 64)
        self.assertEqual(triton_qlen_stub._verify_mask.mode, TreeMaskMode.QLEN_ONLY)
        self.assertEqual(triton_qlen_stub._verify_mask.buffer.numel(), 4 * 17 * 16)
        self.assertEqual(triton_qlen_stub._verify_mask.buffer.dtype, torch.uint8)

        # Validate _guarded_qlen_only_fallback directly: reject unconverted compact masks
        # while forwarding 64-cell prefix-inclusive FULL_MASKs ((prefix=12 + q_len=4) * 4).
        from sglang.srt.speculative.bispec_worker import (
            _is_expanded_full_mask_for_fallback,
            _make_guarded_qlen_only_fallback,
            _resolve_bispec_tree_verify_warmup_kv_dtype,
        )

        cpu_q = torch.zeros((4, 32, 128), dtype=torch.bfloat16)
        cpu_kv = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
        cpu_qo = torch.tensor([0, 4], dtype=torch.int32)
        cpu_kv_ind = torch.tensor([0, 12], dtype=torch.int32)
        cpu_kv_idx = torch.arange(12, dtype=torch.int32)
        compact_mask = torch.ones((16,), dtype=torch.bool)
        # Unconverted compact mask fails the expanded-FULL_MASK guard directly and raises.
        self.assertFalse(
            _is_expanded_full_mask_for_fallback(
                compact_mask,
                torch.tensor([0, 16], dtype=torch.int32),
                cpu_qo,
                cpu_kv_ind,
            )
        )
        guarded_fb = _make_guarded_qlen_only_fallback(orig_ext)
        with self.assertRaises(RuntimeError):
            guarded_fb(
                cpu_q,
                cpu_kv,
                cpu_kv,
                cpu_q,
                cpu_kv,
                cpu_kv,
                cpu_qo,
                cpu_kv_ind,
                cpu_kv_idx,
                compact_mask,
                True,
                torch.tensor([0, 16], dtype=torch.int32),
                4,
                1.0,
                1.0,
            )
        # Converted FULL_MASK ((prefix=12 + q_len=4) * 4 = 64 cells) and custom_mask=None
        # pass the fallback guard cleanly and delegate to orig_ext.
        expanded_mask = torch.ones((64,), dtype=torch.bool)
        expanded_indptr = torch.tensor([0, 64], dtype=torch.int32)
        self.assertTrue(
            _is_expanded_full_mask_for_fallback(
                expanded_mask, expanded_indptr, cpu_qo, cpu_kv_ind
            )
        )
        fb_res = guarded_fb(
            cpu_q,
            cpu_kv,
            cpu_kv,
            cpu_q,
            cpu_kv,
            cpu_kv,
            cpu_qo,
            cpu_kv_ind,
            cpu_kv_idx,
            expanded_mask,
            True,
            expanded_indptr,
            4,
            1.0,
            1.0,
        )
        self.assertEqual(fb_res, "fallback")
        fb_none = guarded_fb(
            cpu_q,
            cpu_kv,
            cpu_kv,
            cpu_q,
            cpu_kv,
            cpu_kv,
            cpu_qo,
            cpu_kv_ind,
            cpu_kv_idx,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
        )
        self.assertEqual(fb_none, "fallback")

        # Hardware-agnostic KV-cache dtype contracts for QLEN_ONLY eligibility & warmup:
        # standard BF16 is accepted while unsupported integer/packed storage is rejected.
        int8_tw = _make_target_worker(good_layer, kv_cache_dtype=torch.int8)
        self.assertFalse(
            _can_use_bispec_qlen_only_triton(triton_qlen_stub, int8_tw, width=16)
        )
        self.assertEqual(
            _resolve_bispec_tree_verify_warmup_kv_dtype(
                triton_qlen_stub, good_tw.model_runner
            ),
            torch.bfloat16,
        )
        self.assertIsNone(
            _resolve_bispec_tree_verify_warmup_kv_dtype(
                triton_qlen_stub, int8_tw.model_runner
            )
        )
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        if fp4_dtype is not None:
            fp4_tw = _make_target_worker(good_layer, kv_cache_dtype=fp4_dtype)
            self.assertIsNone(
                _resolve_bispec_tree_verify_warmup_kv_dtype(
                    triton_qlen_stub, fp4_tw.model_runner
                )
            )

        # Non-Triton backend stays untouched.
        fa_stub = type(
            "FlashAttentionBackend",
            (),
            {"extend_attention_fwd": staticmethod(orig_ext)},
        )()
        BiSpecWorkerV2._bind_bispec_tree_verify_attn(qlen_worker, fa_stub, max_bs=8)
        self.assertIs(fa_stub.extend_attention_fwd, orig_ext)

        # Reject page_size != 1, missing attention layers, and per-layer Grok-like caps.
        triton_p16, _ = _make_triton_stub(page_size=16)
        self.assertFalse(
            _can_use_bispec_qlen_only_triton(triton_p16, good_tw, width=16)
        )
        self.assertFalse(
            _can_use_bispec_qlen_only_triton(
                triton_qlen_stub, _make_target_worker(), width=16
            )
        )
        for bad_kwargs in (
            {"logit_cap": 30.0},
            {"xai_temperature_len": 128},
            {"sliding_window_size": 4096},
            {"v_head_dim": 64},
            {"score_mod": object()},
        ):
            bad_layer = SimpleNamespace(**{**good_layer.__dict__, **bad_kwargs})
            bad_tw = _make_target_worker(good_layer, bad_layer)
            self.assertFalse(
                _can_use_bispec_qlen_only_triton(triton_qlen_stub, bad_tw, width=16),
                f"Expected QLEN_ONLY rejection for layer override {bad_kwargs}",
            )

    def test_carry_splice_nonmonotonic_scores_and_depth1_trees(self):
        """Carry prepending and suffix splicing preserve tree invariants on non-monotonic
        scores and depth-1 [bs, 0] parent tables. Fails if _prepend_carry_tree_fast or
        splice_suffix_branches_into_tree assumes monotonic rank or non-empty parents.
        """
        from sglang.kernels.ops.speculative.bispec_tree_walk import (
            prepend_pending_tree,
        )
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _lookup_carry_suffix_fast,
            lookup_request_bound_suffix,
        )

        fast_w = SimpleNamespace(
            topk=4,
            _col_ar_gpu=None,
            _carry_lens_pin=None,
            _carry_toks_pin=None,
        )
        parents_t = torch.tensor(
            [[-1, 0, 1, 2, 3, 4, 5, 6, 7], [-1, 0, 1, 2, 3, 4, 5, 6, 7]],
            dtype=torch.int64,
        )
        p_ids = torch.arange(15, dtype=torch.int64).unsqueeze(0).repeat(2, 1)
        p_toks = torch.arange(100, 115, dtype=torch.int64).unsqueeze(0).repeat(2, 1)
        # Non-monotonic branch scores (high-scoring child branches interleaved with low roots).
        p_scores = torch.tensor(
            [
                [
                    0.40,
                    0.90,
                    0.30,
                    0.85,
                    0.88,
                    0.25,
                    0.82,
                    0.15,
                    0.79,
                    0.10,
                    0.05,
                    0.75,
                    0.04,
                    0.02,
                    0.01,
                ],
                [
                    0.92,
                    0.20,
                    0.89,
                    0.15,
                    0.10,
                    0.86,
                    0.05,
                    0.84,
                    0.04,
                    0.80,
                    0.78,
                    0.03,
                    0.02,
                    0.01,
                    0.01,
                ],
            ],
            dtype=torch.float32,
        )
        p_rank = p_scores.argsort(dim=1, descending=True, stable=True)
        self.assertFalse(torch.equal(p_rank[0], torch.arange(15)))
        for carries, aw in (
            ([[], []], 8),
            ([[501, 502], [601]], 12),
            ([[701, 702, 703], []], 16),
        ):
            ref_p, ref_i, ref_t = prepend_pending_tree(
                parents_t, p_ids, p_toks, p_scores, carries, 4, aw
            )
            got_p, got_i, got_t = BiSpecWorkerV2._prepend_carry_tree_fast(
                fast_w,
                parents_t,
                p_ids,
                p_toks,
                p_rank,
                carries,
                [len(c) for c in carries],
                audit_width=aw,
                max_carry=max(len(c) for c in carries),
                use_cuda_events=False,
            )
            self.assertTrue(torch.equal(got_p, ref_p))
            self.assertTrue(torch.equal(got_i, ref_i))
            self.assertTrue(torch.equal(got_t, ref_t))

        # Depth-1 EAGLE trees have parents.shape == (bs, 0). Prepending a carry must
        # materialize root sentinel slot 0 = -1 and valid stem parent pointers.
        d1_parents = torch.empty((2, 0), dtype=torch.int64)
        d1_ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
        d1_toks = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int64)
        d1_scores = torch.tensor(
            [[0.30, 0.90, 0.60, 0.20], [0.80, 0.40, 0.70, 0.10]], dtype=torch.float32
        )
        d1_rank = d1_scores.argsort(dim=1, descending=True, stable=True)
        d1_p, d1_i, d1_t = BiSpecWorkerV2._prepend_carry_tree_fast(
            fast_w,
            d1_parents,
            d1_ids,
            d1_toks,
            d1_rank,
            [[501, 502], [601]],
            [2, 1],
            audit_width=5,
            max_carry=2,
            use_cuda_events=False,
        )
        self.assertEqual(d1_p.shape, (2, 1 + 2 * 4))
        self.assertEqual(d1_p[0, 0].item(), -1)
        self.assertEqual(d1_p[0, 1].item(), 0)
        self.assertEqual(d1_p[0, 2].item(), 4)
        self.assertEqual(d1_p[1, 0].item(), -1)
        self.assertEqual(d1_p[1, 1].item(), 0)
        self.assertEqual(d1_p[1, 2].item(), -1)
        self.assertEqual(d1_t[0, :2].tolist(), [501, 502])
        self.assertEqual(d1_i[0, 2].item() // 4, 2)
        self.assertEqual(d1_i[1, 1].item() // 4, 1)

        # Depth-1 suffix splicing on parents.shape == (bs, 0) with valid depth-1 beam=8
        # (>= 7 fresh candidates) must reserve slot 0 = -1.
        d1_w = 8
        d1_beam = 8
        d1_s_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6]], dtype=torch.int64)
        d1_s_toks = torch.tensor([[10, 11, 12, 13, 14, 15, 16]], dtype=torch.int64)
        d1_s_scores = torch.tensor(
            [[0.90, 0.80, 0.70, 0.005, 0.005, 0.005, 0.005]], dtype=torch.float32
        )
        sp_p, sp_i, sp_t, sp_depth, n_sp = splice_suffix_branches_into_tree(
            torch.empty((1, 0), dtype=torch.int64),
            d1_s_ids,
            d1_s_toks,
            d1_s_scores,
            [[10, 901, 902, 903]],
            [0],
            beam=d1_beam,
            width=d1_w,
            base_depth=1,
        )
        self.assertEqual(n_sp, 1)
        self.assertEqual(sp_p[0, 0].item(), -1)
        self.assertEqual(sp_p[0, 1].item(), 0)
        self.assertGreaterEqual(sp_depth, 4)
        self.assertIn(901, sp_t[0].tolist())
        # Every spliced node's parent slot resolves cleanly above slot 0.
        self.assertEqual(sp_i[0, -3].item() // d1_beam, 1)

        # O(1)-gated _lookup_carry_suffix_fast skips non-matching carries and recovers
        # exact matches when a carry chain extends into an in-request 4-gram repeat.
        req_suf = SimpleNamespace(
            origin_input_ids=[10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93],
            output_ids=[1, 2, 10, 20],
        )
        lookup_request_bound_suffix(
            req_suf, 8, vocab_size=1000, min_match=4, min_cont=3
        )
        self.assertEqual(
            _lookup_carry_suffix_fast(
                req_suf, [999, 998, 997], 6, vocab_size=1000, min_match=4, min_cont=3
            ),
            ([], 0),
        )
        c_hit, m_hit = _lookup_carry_suffix_fast(
            req_suf, [30, 40, 50], 6, vocab_size=1000, min_match=4, min_cont=3
        )
        self.assertGreaterEqual(m_hit, 4)
        self.assertEqual(c_hit[:4], [60, 70, 80, 90])

    def test_spec_fp8_lmhead_max_rows_and_padded_survival_isolation(self):
        """Oversized eager filter batches bypass SpecFP8LMHead so captured scratch stays
        immutable (P1-1), and shrinking padded graph batches zero trailing survival rows
        (P2-1). Fails if >max_rows dispatches to the FP8 head or padded rows retain state.
        """
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _run_spec_fp8_verify_lm_head,
        )

        class _FakeHead:
            max_rows = 512

            def pack_top2_summary(self, h, out_dtype=torch.float32):
                return torch.zeros((h.shape[0], 4), dtype=out_dtype)

        head = _FakeHead()
        self.assertIsNotNone(
            _run_spec_fp8_verify_lm_head(head, torch.zeros((512, 8)), mode="greedy")
        )
        self.assertIsNone(
            _run_spec_fp8_verify_lm_head(head, torch.zeros((544, 8)), mode="greedy")
        )

        surv_worker = SimpleNamespace(
            _filter_node_weights=torch.ones((64,), dtype=torch.float32),
            _filter_exact_mask=torch.ones((64,), dtype=torch.int32),
        )
        BiSpecWorkerV2._zero_padded_filter_survival_rows(surv_worker, 3 * 16, 4 * 16)
        self.assertTrue(torch.all(surv_worker._filter_node_weights[:48] == 1.0))
        self.assertTrue(torch.all(surv_worker._filter_node_weights[48:64] == 0.0))
        self.assertTrue(torch.all(surv_worker._filter_exact_mask[:48] == 1))
        self.assertTrue(torch.all(surv_worker._filter_exact_mask[48:64] == 0))

    def test_verify_mask_capacity_guard_and_compact_walk_bounds(self):
        """Unmatched wider audits force fresh FULL_MASK allocation while preserving mask
        metadata (P1-2), and compact cruise widths bound walk depth cleanly (P1-6).
        Fails if an undersized base buffer is reused or compact walk depth exceeds W.
        """
        from sglang.srt.layers.attention.verify_mask import VerifyMask
        from sglang.srt.speculative.bispec_worker import (
            _resolve_build_verify_attn_backend,
            _step_max_walk_for_width,
        )

        base_vm = VerifyMask(
            buffer=torch.zeros(131200, dtype=torch.bool),
            mode=TreeMaskMode.FULL_MASK,
            max_bs=2,
            is_read=True,
        )
        base_attn = SimpleNamespace(verify_mask=base_vm)
        wide_resolved = _resolve_build_verify_attn_backend(
            base_attn,
            bs=2,
            width=12,
            seq_lens_sum=12288,
            has_matched_bucket=False,
            base_draft_width=8,
        )
        self.assertIsNot(wide_resolved, base_attn)
        self.assertFalse(wide_resolved.verify_mask.fits(2))
        self.assertEqual(wide_resolved.verify_mask.mode, TreeMaskMode.FULL_MASK)
        self.assertTrue(wide_resolved.verify_mask.is_read)

        same_resolved = _resolve_build_verify_attn_backend(
            base_attn,
            bs=2,
            width=8,
            seq_lens_sum=12288,
            has_matched_bucket=False,
            base_draft_width=8,
        )
        self.assertIs(same_resolved, base_attn)

        self.assertEqual(_step_max_walk_for_width(16, 16), 16)
        self.assertEqual(_step_max_walk_for_width(16, 32), 17)

    def test_greedy_quorum_and_request_eos_stop_matching(self):
        """Greedy filtering honors ceiling-based margin quorum over non-empty carries
        (P2-2) and enables global GPU EOS checking only when every request shares the
        model EOS stop set (P2-4).
        """
        from sglang.srt.speculative.bispec_worker import (
            _batch_matches_global_eos,
            _greedy_quorum_reached,
        )

        self.assertTrue(
            _greedy_quorum_reached(
                [3, 2], [0.40, 2.50], bs=2, margin_threshold=0.55, quorum_ratio=0.5
            )
        )
        self.assertFalse(
            _greedy_quorum_reached(
                [0, 0], [0.40, 0.40], bs=2, margin_threshold=0.55, quorum_ratio=0.5
            )
        )
        self.assertFalse(
            _greedy_quorum_reached(
                [3, 2, 2],
                [0.40, 2.50, 2.10],
                bs=3,
                margin_threshold=0.55,
                quorum_ratio=0.5,
            )
        )
        self.assertTrue(
            _greedy_quorum_reached(
                [3, 2, 2],
                [0.40, 0.50, 2.10],
                bs=3,
                margin_threshold=0.55,
                quorum_ratio=0.5,
            )
        )

        hf_eos = {151643, 151645}
        req_std = SimpleNamespace(sampling_params=SimpleNamespace(ignore_eos=False))
        req_ign = SimpleNamespace(sampling_params=SimpleNamespace(ignore_eos=True))
        self.assertTrue(
            _batch_matches_global_eos([req_std, req_std], [hf_eos, hf_eos], hf_eos)
        )
        self.assertFalse(
            _batch_matches_global_eos([req_std, req_ign], [hf_eos, set()], hf_eos)
        )
        self.assertFalse(_batch_matches_global_eos([req_std], [{999}], hf_eos))

    def test_controller_recovery_probe_timing_and_telemetry_isolation(self):
        """Low-survival bypass executes measured recovery trials instead of locking in
        indefinitely (P2-A), periodic probes always record timing regardless of step%8
        cadence (P2-B), and stochastic/zero-round steps never contaminate greedy cruise
        throughput (P2-F).
        """
        from sglang.srt.speculative.bispec_worker import (
            _classify_chain_audit_step_kind,
            _should_record_bispec_step_timing,
        )

        # P2-A: 6 failed 1-token filter cycles arm a 7-step bypass cooldown, then force
        # measured recovery trials instead of 128/128 indefinite direct lock-in.
        ctrl_rec = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for _ in range(6):
            ctrl_rec.update(
                rounds_run=1,
                filter_phase_ms=8.0,
                tip_draft_ms=2.0,
                audit_width=8,
                audit_ms=16.0,
                carry_lens=[1],
                accept_lens=[1],
                carry_hits=[0],
                used_zero_draft_audit=False,
                batch_size=1,
            )
        self.assertLess(ctrl_rec.ema_carry_survival, 0.35)
        self.assertLess(ctrl_rec.ema_filter_gain, 1.35)
        cruise_trials = 0
        for _ in range(128):
            bypass = ctrl_rec.should_bypass_filtering(batch_size=1, min_rem_budget=32)
            if not bypass:
                cruise_trials += 1
                self.assertTrue(ctrl_rec.last_decision_was_probe)
                # Still failing filter trial legitimately rearms one 7-step cooldown.
                ctrl_rec.update(
                    rounds_run=1,
                    filter_phase_ms=8.0,
                    tip_draft_ms=2.0,
                    audit_width=8,
                    audit_ms=16.0,
                    carry_lens=[1],
                    accept_lens=[1],
                    carry_hits=[0],
                    used_zero_draft_audit=False,
                    batch_size=1,
                )
        self.assertGreaterEqual(cruise_trials, 10)
        self.assertLess(cruise_trials, 32)

        # P2-B: Combined 100-step worker timing cadence + controller policy guarantees
        # periodic probes are timed in BOTH preference directions (Direct vs Cruise).
        for prefer_direct in (True, False):
            ctrl_sim = BiSpecOnlineController(draft_width=8, max_audit_width=16)
            ctrl_sim._live_telemetry_active = True
            d_rate = 0.30 if prefer_direct else 0.18
            c_rate = 0.18 if prefer_direct else 0.30
            for step_ct in range(1, 101):
                bypass = ctrl_sim.should_bypass_filtering(
                    batch_size=1, min_rem_budget=32
                )
                timed = _should_record_bispec_step_timing(
                    step_ct, is_probe=ctrl_sim.last_decision_was_probe
                )
                if timed:
                    ctrl_sim.observe_realized_step(
                        step_kind="direct" if bypass else "cruise",
                        batch_size=1,
                        elapsed_gpu_ms=10.0,
                        num_accept_tokens=int(
                            round(10.0 * (d_rate if bypass else c_rate))
                        ),
                    )
            self.assertGreaterEqual(ctrl_sim._direct_count_by_bs.get(1, 0), 5)
            self.assertGreaterEqual(ctrl_sim._cruise_count_by_bs.get(1, 0), 5)

        # P2-F: Stochastic and 0-round audits never contaminate greedy cruise throughput.
        self.assertEqual(
            _classify_chain_audit_step_kind(
                any_stochastic=True, rounds_run=0, use_zero_draft_audit=False
            ),
            "stochastic_direct",
        )
        self.assertEqual(
            _classify_chain_audit_step_kind(
                any_stochastic=True, rounds_run=2, use_zero_draft_audit=False
            ),
            "stochastic_cruise",
        )
        self.assertEqual(
            _classify_chain_audit_step_kind(
                any_stochastic=False, rounds_run=0, use_zero_draft_audit=False
            ),
            "direct",
        )
        self.assertEqual(
            _classify_chain_audit_step_kind(
                any_stochastic=False, rounds_run=0, use_zero_draft_audit=True
            ),
            "suffix",
        )
        ctrl_iso = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for kind in ("stochastic_direct", "stochastic_cruise", "suffix", "fallback"):
            ctrl_iso.observe_realized_step(
                step_kind=kind,
                batch_size=1,
                elapsed_gpu_ms=25.0,
                num_accept_tokens=2,
            )
        self.assertFalse(ctrl_iso._live_telemetry_active)
        self.assertEqual(ctrl_iso._cruise_count_by_bs, {})
        self.assertEqual(ctrl_iso._direct_count_by_bs, {})

    def test_partial_capture_proposal_widths_walk_censoring_and_exact_carry_hits(self):
        """Partial audit capture preserves physical W=32/W=16 proposal calibration (P2-C),
        capacity-limited walks censor yield updates & cap Bellman increments (P2-D), and
        chain survival uses original_carry_hits before hedge recovery or EOS trim (P2-E).
        """
        from sglang.srt.speculative.bispec_worker import _should_update_yield_from_walk

        # P2-C: Audit capture capped at W=16 still preserves primary W=32 (14.0ms) and
        # alternate W=16 (9.8ms) proposal widths, calibrations, and survival posteriors.
        part_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16),
            fresh=4,
            proposal=32,
            base_audit_ms={4: 11.0, 8: 13.0, 12: 15.0, 16: 17.0},
            base_trial_ms=14.0,
            alt_proposal=16,
            base_alt_trial_ms=9.8,
        )
        self.assertEqual(part_rule.proposal, 32)
        self.assertEqual(part_rule.alt_proposal, 16)
        self.assertAlmostEqual(
            part_rule.estimate_trial_ms(seq_len=0.0, proposal_width=16), 10.3, places=2
        )
        self.assertAlmostEqual(
            part_rule.estimate_trial_ms(seq_len=0.0, proposal_width=32), 14.5, places=2
        )
        # Survival updates for W=16 stay isolated from W=32 even when sizes[-1] == 16.
        before_q32 = part_rule.survival_prob
        part_rule.observe(16, 18.0, kept=1, misses=4, trial_width=16)
        self.assertLess(part_rule.alt_survival_prob, before_q32 - 0.1)
        self.assertAlmostEqual(part_rule.survival_prob, before_q32, places=6)

        # P2-D: --speculative-bispec-max-chain-tokens 1 (walk_cap=1 < step_max_walk=7)
        # censors yield updates and caps Bellman prospective cruise increments to 1 token.
        self.assertFalse(
            _should_update_yield_from_walk(
                reached_stop=False, rem_after=100, walk_cap=1, step_max_walk=7
            )
        )
        self.assertTrue(
            _should_update_yield_from_walk(
                reached_stop=False, rem_after=100, walk_cap=7, step_max_walk=7
            )
        )
        cap_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms={4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0},
            base_trial_ms=12.0,
        )
        strong_paths = [[0.95, 0.90, 0.85, 0.80, 0.75, 0.70] + [0.05] * 25]
        # Uncapped high-mass tree chooses to cruise (0); walk_cap=1 refuses to pay 12ms
        # for at most 1 tentative token and audits directly (> 0).
        self.assertEqual(
            cap_rule.choose([0], [99.0], paths=strong_paths, max_walk_caps=[7]), 0
        )
        self.assertGreater(
            cap_rule.choose([0], [99.0], paths=strong_paths, max_walk_caps=[1]), 0
        )

        # P2-E: 3-token carry rejecting at pos 1 with 2-token hedge recovery credits 1
        # original carry hit (not 3), and 1-token terminal EOS carry credits 1 (not 0).
        st_hedge = RequestFilterState(
            committed_seq_len=10,
            is_greedy=True,
            carry_tokens=[100, 101, 102],
            carry_preds=[101, 102, 103],
            weakest_pos=1,
            hedge_token=202,
            hedge_next_token=203,
        )
        dec_hedge = resolve_request_audit_commit(
            st_hedge,
            draft_tokens_row=[100, 101, 102, 103, 202, 203],
            greedy_preds_row=[101, 202, 999, 999, 203, 204],
            retrieve_next_token_row=[1, 2, 3, -1, 5, -1],
            retrieve_next_sibling_row=[-1, -1, -1, -1, -1, -1],
            hedge_pos=4,
            max_new_tokens_remaining=32,
            stop_token_ids=set(),
        )
        self.assertTrue(dec_hedge.hedge_hit)
        self.assertEqual(len(dec_hedge.accept_tokens), 4)
        self.assertEqual(dec_hedge.original_carry_hits, 1)

        st_eos = RequestFilterState(
            committed_seq_len=10,
            is_greedy=True,
            carry_tokens=[100],
            carry_preds=[999],
        )
        dec_eos = resolve_request_audit_commit(
            st_eos,
            draft_tokens_row=[100, 999],
            greedy_preds_row=[999, 1000],
            retrieve_next_token_row=[1, -1],
            retrieve_next_sibling_row=[-1, -1],
            hedge_pos=-1,
            max_new_tokens_remaining=32,
            stop_token_ids={999},
        )
        self.assertEqual(dec_eos.accept_tokens, [999])
        self.assertEqual(dec_eos.original_carry_hits, 1)

        ctrl_hits = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_hits.ema_carry_survival = 0.0
        ctrl_hits.update(
            rounds_run=1,
            filter_phase_ms=8.0,
            tip_draft_ms=2.0,
            audit_width=8,
            audit_ms=15.0,
            carry_lens=[3],
            accept_lens=[len(dec_hedge.accept_tokens)],
            carry_hits=[dec_hedge.original_carry_hits],
            used_zero_draft_audit=False,
            batch_size=1,
        )
        self.assertAlmostEqual(
            ctrl_hits.ema_carry_survival, 0.25 * (1.0 / 3.0), places=5
        )
        ctrl_eos = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_eos.ema_carry_survival = 0.0
        ctrl_eos.update(
            rounds_run=1,
            filter_phase_ms=8.0,
            tip_draft_ms=2.0,
            audit_width=8,
            audit_ms=15.0,
            carry_lens=[1],
            accept_lens=[len(dec_eos.accept_tokens)],
            carry_hits=[dec_eos.original_carry_hits],
            used_zero_draft_audit=False,
            batch_size=1,
        )
        self.assertAlmostEqual(ctrl_eos.ema_carry_survival, 0.25 * 1.0, places=5)

    def test_walk_out_bufs_growth_and_small_legal_tree_max_width(self):
        """Walk output buffers clear and grow safely across bs=2->1->3 and increasing
        tree_width without triggering kernel undersized-buffer errors (P1-B), and legal
        small trees (steps=1, topk=2, draft_tokens=3) respect max_width=3 without
        duplicating candidates or inflating proposal counts (P2-J).
        """
        from sglang.kernels.ops.speculative.bispec_tree_walk import (
            _resolve_walk_outputs,
        )
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _ensure_walk_out_bufs,
        )

        # P1-B: bs=2 -> bs=1 (reuse) -> bs=3 (clear & grow) + growing tree_width.
        cache: dict[str, torch.Tensor] = {}
        _ensure_walk_out_bufs(cache, bs=2, max_walk=7, tree_width=16)
        r2 = _resolve_walk_outputs(
            cache,
            [("nodes", (2, 7), torch.int32), ("evict_mask", (2 * 16,), torch.int32)],
            [],
            bs=2,
            device=torch.device("cpu"),
        )
        n2, e2 = r2["nodes"], r2["evict_mask"]
        self.assertEqual(tuple(n2.shape), (2, 7))
        self.assertEqual(e2.numel(), 32)
        # Shrinking bs=2 -> bs=1 reuses cached backing tensor.
        _ensure_walk_out_bufs(cache, bs=1, max_walk=7, tree_width=16)
        r1 = _resolve_walk_outputs(
            cache,
            [("nodes", (1, 7), torch.int32)],
            [],
            bs=1,
            device=torch.device("cpu"),
        )
        self.assertEqual(r1["nodes"].data_ptr(), n2.data_ptr())
        # Growing bs=1 -> bs=3 clears undersized cache and allocates (3, 7) cleanly.
        _ensure_walk_out_bufs(cache, bs=3, max_walk=7, tree_width=16)
        self.assertEqual(cache, {})
        r3 = _resolve_walk_outputs(
            cache,
            [("nodes", (3, 7), torch.int32), ("evict_mask", (3 * 16,), torch.int32)],
            [],
            bs=3,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(r3["nodes"].shape), (3, 7))
        self.assertEqual(r3["evict_mask"].numel(), 48)
        # Growing tree_width=16 -> 32 at same bs=3 clears undersized evict_mask.
        _ensure_walk_out_bufs(cache, bs=3, max_walk=7, tree_width=32)
        self.assertEqual(cache, {})

        # P2-J: (steps=1, topk=2, draft_tokens=3) supplies max_width=3 < smallest
        # standard bucket (4); rule must return 3 (never 4), with zero ID duplication.
        small_rule = BiSpecLookaheadRule(sizes=(4, 8, 12, 16), fresh=2, proposal=3)
        chosen_w = small_rule.choose(
            [0], [99.0], max_width=3, precomputed_mass=[[0.0, 0.7, 0.9]]
        )
        self.assertEqual(chosen_w, 3)
        fast_w = SimpleNamespace(
            topk=2, _col_ar_gpu=None, _carry_lens_pin=None, _carry_toks_pin=None
        )
        p_out, ids_out, toks_out = BiSpecWorkerV2._prepend_carry_tree_fast(
            fast_w,
            torch.empty((1, 0), dtype=torch.int64),
            torch.tensor([[0, 1]], dtype=torch.int64),
            torch.tensor([[505, 701]], dtype=torch.int64),
            torch.tensor([[0, 1]], dtype=torch.int64),
            [[]],
            [0],
            audit_width=chosen_w,
            max_carry=0,
            use_cuda_events=False,
        )
        self.assertEqual(p_out.shape, (1, 0))
        self.assertEqual(ids_out[0].tolist(), [0, 1])
        self.assertEqual(toks_out[0].tolist(), [505, 701])

    def test_per_bs_timing_untimed_recovery_and_stochastic_bypass_isolation(self):
        """Per-BS/action timing prevents alternating-BS starvation and times short-budget
        initial cruise exploration (P2-G), untimed direct audits relax depressed greedy
        tree survival posteriors (P2-H), and failed stochastic filter cycles never arm
        the greedy low-survival bypass (P2-I).
        """
        from sglang.srt.speculative.bispec_worker import (
            _should_record_bispec_step_timing,
        )

        # P2-G: 400-step alternating BS=1/BS=2 where BS=1 direct degrades from 0.30 to
        # 0.10 after step 12; per-BS/action timing refreshes BS=1 direct and switches
        # to cruising (0.20), and short-budget (rem=6) initial cruise sets probe=True.
        ctrl_alt = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_alt._live_telemetry_active = True
        act_cts: dict[tuple[int, str], int] = {}
        bs1_cruises_late = 0
        for g_step in range(1, 401):
            bs_cur = 1 if (g_step % 2 == 1) else 2
            bypass = ctrl_alt.should_bypass_filtering(
                batch_size=bs_cur, min_rem_budget=32
            )
            act = "direct" if bypass else "cruise"
            act_cts[(bs_cur, act)] = act_cts.get((bs_cur, act), 0) + 1
            if _should_record_bispec_step_timing(
                act_cts[(bs_cur, act)], is_probe=ctrl_alt.last_decision_was_probe
            ):
                if bs_cur == 1 and act == "direct":
                    rate = 0.30 if g_step <= 12 else 0.10
                elif bs_cur == 1:
                    rate = 0.20
                else:
                    rate = 0.25
                ctrl_alt.observe_realized_step(
                    step_kind=act,
                    batch_size=bs_cur,
                    elapsed_gpu_ms=10.0,
                    num_accept_tokens=max(1, int(round(10.0 * rate))),
                )
            if bs_cur == 1 and g_step > 100 and not bypass:
                bs1_cruises_late += 1
        self.assertGreater(ctrl_alt._direct_count_by_bs.get(1, 0), 2)
        self.assertLess(ctrl_alt.ema_direct_rate_by_bs[1], 0.15)
        self.assertGreater(bs1_cruises_late, 100)

        # Short-budget (rem=6) initial cruise exploration marks last_decision_was_probe.
        ctrl_short = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_short._live_telemetry_active = True
        ctrl_short._direct_count_by_bs[1] = 2
        ctrl_short.ema_direct_rate_by_bs[1] = 0.25
        self.assertFalse(
            ctrl_short.should_bypass_filtering(batch_size=1, min_rem_budget=6)
        )
        self.assertTrue(ctrl_short.last_decision_was_probe)

        # P2-H: Calibrated greedy tree rule recovers from depressed survival over untimed
        # direct verifies via relax_survival_on_direct_verify() and resumes cruising.
        rec_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms={4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0},
            base_trial_ms=13.5,
        )
        paths_h = [[0.92, 0.88, 0.82, 0.76, 0.70, 0.62] + [0.02] * 25]
        # Depress survival enough that cruising pauses initially.
        rec_rule.observe_survival(2, 10, trial_width=32)
        self.assertGreater(rec_rule.choose([0], [99.0], paths=paths_h), 0)
        resumed = False
        for _ in range(1000):
            act_h = rec_rule.choose([0], [99.0], paths=paths_h)
            if act_h == 0:
                resumed = True
                break
            # Untimed direct audit still calls relax_survival_on_direct_verify().
            rec_rule.relax_survival_on_direct_verify()
        self.assertTrue(resumed)

        # P2-I: 7 failed stochastic filter cycles must NOT contaminate greedy filter
        # quality stats or arm the greedy bypass when greedy cruise beats direct 4x.
        ctrl_st = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_st._live_telemetry_active = True
        ctrl_st._direct_count_by_bs[1] = 3
        ctrl_st._cruise_count_by_bs[1] = 3
        ctrl_st.ema_direct_rate_by_bs[1] = 0.10
        ctrl_st.ema_cruise_rate_by_bs[1] = 0.40
        ctrl_st.ema_carry_survival = 0.9968
        ctrl_st.ema_filter_gain = 3.0
        for _ in range(7):
            ctrl_st.update(
                rounds_run=1,
                filter_phase_ms=12.0,
                tip_draft_ms=2.0,
                audit_width=8,
                audit_ms=16.0,
                carry_lens=[1],
                accept_lens=[1],
                carry_hits=[0],
                used_zero_draft_audit=False,
                batch_size=1,
                is_stochastic=True,
            )
        self.assertAlmostEqual(ctrl_st.ema_carry_survival, 0.9968, places=4)
        self.assertAlmostEqual(ctrl_st.ema_filter_gain, 3.0, places=4)
        self.assertFalse(
            ctrl_st.should_bypass_filtering(batch_size=1, min_rem_budget=32)
        )

    def test_pending_probes_bounded_tree_recovery_isolated_audit_ms_and_prefix_merge(
        self,
    ):
        """Short-budget requests retain pending cruise probes until eligible (P2-K),
        uncalibrated and 15ms-calibrated tree rules recover via bounded periodic
        exploration (P2-M), unisolated stochastic sampling overhead never pollutes
        shared audit latency (P2-N), suffix splicing merges longest matching prefixes
        without duplicate token paths (P2-O), and bitpacked masks refuse incompatible
        reusable buffer dtypes.
        """
        # P2-K (1): Actual committed-token budget progression where every 16th direct
        # step (4 committed tokens/step from rem=66 -> 62 -> ... -> 6) lands on rem=6.
        # Disabling pending-probe deferral starves cruising to 0 across all 400 steps;
        # deferred probing fires on the next long-budget request and discovers 0.40>0.25.
        ctrl_pk = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_pk._live_telemetry_active = True
        ctrl_pk._warmup_seen_by_bs[1] = 3
        ctrl_pk._direct_count_by_bs[1] = 2
        ctrl_pk._cruise_count_by_bs[1] = 1
        ctrl_pk.ema_direct_rate_by_bs[1] = 0.25
        ctrl_pk.ema_cruise_rate_by_bs[1] = 0.20
        cruises_after = 0
        rem = 66
        for _ in range(400):
            bypass = ctrl_pk.should_bypass_filtering(batch_size=1, min_rem_budget=rem)
            if not bypass:
                cruises_after += 1
                if ctrl_pk.last_decision_was_probe or (cruises_after % 8 == 0):
                    ctrl_pk.observe_realized_step(
                        step_kind="cruise",
                        batch_size=1,
                        elapsed_gpu_ms=10.0,
                        num_accept_tokens=4,
                    )
                rem -= 4
            else:
                rem -= 4
            if rem <= 4:
                rem = 66
        self.assertGreater(cruises_after, 100)
        self.assertGreater(ctrl_pk.ema_cruise_rate_by_bs[1], 0.35)

        # P2-K (2): A preference reversal onto a short-budget ordinary cruise (rem=5)
        # must NOT discard a pending cruise probe armed at rem=6; it must fire on the
        # next eligible (rem >= 8) step even after preference flips back to direct.
        ctrl_rev = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_rev._live_telemetry_active = True
        ctrl_rev._warmup_seen_by_bs[1] = 3
        ctrl_rev._direct_count_by_bs[1] = 2
        ctrl_rev._cruise_count_by_bs[1] = 1
        ctrl_rev.ema_direct_rate_by_bs[1] = 0.25
        ctrl_rev.ema_cruise_rate_by_bs[1] = 0.20
        ctrl_rev._probe_step_by_bs[1] = 15
        # Step 16 at rem=6 arms pending probe and returns direct.
        self.assertTrue(
            ctrl_rev.should_bypass_filtering(batch_size=1, min_rem_budget=6)
        )
        self.assertTrue(ctrl_rev._pending_cruise_probe_by_bs[1])
        # Direct degrades below cruise; rem=5 runs ordinary cruise without clearing probe.
        ctrl_rev.ema_direct_rate_by_bs[1] = 0.18
        self.assertFalse(
            ctrl_rev.should_bypass_filtering(batch_size=1, min_rem_budget=5)
        )
        self.assertFalse(ctrl_rev.last_decision_was_probe)
        self.assertTrue(ctrl_rev._pending_cruise_probe_by_bs[1])
        # Short-budget cruise drags cruise EMA back below direct; rem=3 stays direct.
        ctrl_rev.ema_cruise_rate_by_bs[1] = 0.15
        self.assertTrue(
            ctrl_rev.should_bypass_filtering(batch_size=1, min_rem_budget=3)
        )
        self.assertTrue(ctrl_rev._pending_cruise_probe_by_bs[1])
        # Next long-budget step (rem=51) must service and clear the deferred probe.
        self.assertFalse(
            ctrl_rev.should_bypass_filtering(batch_size=1, min_rem_budget=51)
        )
        self.assertTrue(ctrl_rev.last_decision_was_probe)
        self.assertFalse(ctrl_rev._pending_cruise_probe_by_bs[1])

        # P2-K (3): Analytical branch enforces the same rem >= 8 probe threshold.
        ctrl_ana = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_ana._filter_obs = 1
        ctrl_ana._direct_obs = 1
        ctrl_ana._analytical_probe_step = 15
        ctrl_ana.ema_filter_step_ms = 80.0
        self.assertTrue(
            ctrl_ana.should_bypass_filtering(batch_size=1, min_rem_budget=6)
        )
        self.assertTrue(ctrl_ana._pending_analytical_probe)
        self.assertFalse(
            ctrl_ana.should_bypass_filtering(batch_size=1, min_rem_budget=8)
        )
        self.assertTrue(ctrl_ana.last_decision_was_probe)
        self.assertFalse(ctrl_ana._pending_analytical_probe)

        # P2-M: Post-bootstrap uncalibrated and 15ms-calibrated tree rules recover on
        # the exact 32-direct periodic cadence and re-arm after failed probes.
        paths_m = [[0.92, 0.88, 0.84, 0.80, 0.75, 0.70] + [0.02] * 25]
        uncal_rule = BiSpecLookaheadRule(sizes=(4, 8, 12, 16, 32), fresh=4, proposal=32)
        # Complete bootstrap fully (rounds >= 3, verifies >= 3, var > 0).
        for _ in range(3):
            uncal_rule.observe(0, 13.0)
        uncal_rule.observe(8, 16.0, kept=80, misses=0)
        uncal_rule.observe(32, 26.0, kept=20, misses=0)
        uncal_rule.observe(8, 16.0, kept=0, misses=4)
        self.assertGreater(uncal_rule.rounds, 2)
        self.assertGreater(uncal_rule.var, 1e-9)
        uncal_probes: list[int] = []
        for step_idx in range(1, 101):
            act_u = uncal_rule.choose([0], [99.0], paths=paths_m)
            if act_u == 0:
                uncal_probes.append(step_idx)
                # Failed probe leaves survival depressed and must re-arm for +32 directs.
                uncal_rule.observe_survival(0, 4, trial_width=32)
            else:
                uncal_rule.relax_survival_on_direct_verify()
        self.assertEqual(uncal_probes, [33, 66, 99])

        cal15_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms={4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0},
            base_trial_ms=15.0,
        )
        cal15_rule.hits, cal15_rule.misses = 99.01, 0.99
        cal15_probes: list[int] = []
        for step_idx in range(1, 101):
            act_c = cal15_rule.choose([0], [99.0], paths=paths_m)
            if act_c == 0:
                cal15_probes.append(step_idx)
                # Failed probe keeps survival depressed so re-arming requires periodic cadence.
                cal15_rule.observe_survival(0, 2, trial_width=32)
            else:
                cal15_rule.relax_survival_on_direct_verify()
        self.assertEqual(cal15_probes, [33, 66, 99])

        # P2-N: Unisolated stochastic audit_ms (with 2ms sampling overhead) does not
        # inflate shared exact-audit latency estimates when pure_target_fwd_ms is None.
        ctrl_pn = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for _ in range(6):
            ctrl_pn.update(
                rounds_run=0,
                filter_phase_ms=0.0,
                tip_draft_ms=2.0,
                audit_width=12,
                audit_ms=16.5,
                carry_lens=[0],
                accept_lens=[4],
                used_zero_draft_audit=False,
                batch_size=1,
                audit_ext_ms=0.5,
                is_stochastic=False,
            )
        before_w12 = ctrl_pn.estimate_audit_ms(12, batch_size=1)
        for _ in range(7):
            ctrl_pn.update(
                rounds_run=1,
                filter_phase_ms=10.0,
                tip_draft_ms=2.0,
                audit_width=12,
                audit_ms=18.5,
                carry_lens=[2],
                accept_lens=[3],
                carry_hits=[2],
                used_zero_draft_audit=False,
                batch_size=1,
                audit_ext_ms=0.5,
                is_stochastic=True,
                pure_target_fwd_ms=None,
            )
        self.assertAlmostEqual(
            ctrl_pn.estimate_audit_ms(12, batch_size=1), before_w12, places=6
        )

        # P2-O: Suffix splicing merges longest retained matching prefix ([101, 105])
        # before attaching novel continuation ([301, 77]), yielding 7 distinct token paths.
        beam_o = 4
        parents_o = torch.tensor([[-1, 0, 1, 2, 3]], dtype=torch.int64)
        ids_o = torch.tensor([[0, 1, 2, 4, 5, 8, 9]], dtype=torch.int64)
        toks_o = torch.tensor([[101, 102, 103, 105, 106, 107, 108]], dtype=torch.int64)
        scores_o = torch.tensor(
            [[0.95, 0.85, 0.75, 0.90, 0.65, 0.005, 0.005]], dtype=torch.float32
        )
        sp_p, sp_ids, sp_toks, sp_depth, n_sp = splice_suffix_branches_into_tree(
            parents_o,
            ids_o,
            toks_o,
            scores_o,
            [[101, 105, 301, 77]],
            [0],
            beam=beam_o,
            width=8,
            base_depth=2,
        )
        self.assertEqual(n_sp, 1)
        self.assertGreaterEqual(sp_depth, 4)
        # Reconstruct full token path for every non-root node and verify all 7 are unique.
        id_to_tok = {
            int(nid): int(tok)
            for nid, tok in zip(sp_ids[0].tolist(), sp_toks[0].tolist())
        }
        par_row = sp_p[0].tolist()
        paths_set: set[tuple[int, ...]] = set()
        for nid in sp_ids[0].tolist():
            path: list[int] = []
            cur = int(nid)
            while True:
                path.append(id_to_tok[cur])
                ptb = cur // beam_o
                if ptb == 0:
                    break
                cur = int(par_row[ptb])
            paths_set.add(tuple(reversed(path)))
        self.assertEqual(len(paths_set), 7)
        self.assertIn((101, 105, 301), paths_set)
        self.assertIn((101, 105, 301, 77), paths_set)

        # Cross-boundary packed-mask guard: incompatible reusable buffer dtypes (bool/int32)
        # must not receive a numeric copy of uint8 packed bits.
        st_m = RequestFilterState(committed_seq_len=4, is_greedy=True)
        for bad_dtype in (torch.bool, torch.int32):
            bad_buf = torch.zeros((16,), dtype=bad_dtype)
            layout_bp = build_coalesced_audit_layout(
                [st_m],
                hedge_flags=[False],
                sub_tokens_list=[[10, 11, 12, 13]],
                sub_positions_list=[[4, 5, 6, 7]],
                sub_qlen_masks_2d=[
                    [
                        [True, False, False, False],
                        [True, True, False, False],
                        [True, True, True, False],
                        [True, True, True, True],
                    ]
                ],
                sub_rnt_cpu_list=[[1, 2, 3, -1]],
                sub_rns_cpu_list=[[-1, -1, -1, -1]],
                audit_width=4,
                spec_steps=3,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                device=torch.device("cpu"),
                tree_mask_buf=bad_buf,
            )
            self.assertEqual(layout_bp.custom_mask.dtype, torch.uint8)
            self.assertEqual(layout_bp.custom_mask.tolist(), [1, 3, 7, 15])

    def test_suffix_fixed_point_convergence_on_w28_and_w32_mixed_batches(self):
        """Prefix-merging in splice_suffix_branches_into_tree converges past 4 retries.

        Fails if the fixed-point loop is capped at 4 iterations (leaving kept_ids one
        node short and crashing torch.stack on mixed BS=2 batches).
        """
        beam = 4

        def _unique_paths(
            parents_row: list[int], ids_row: list[int], toks_row: list[int]
        ) -> set[tuple[int, ...]]:
            id_to_tok = {int(i): int(t) for i, t in zip(ids_row, toks_row)}
            out: set[tuple[int, ...]] = set()
            for nid in ids_row:
                path: list[int] = []
                cur = int(nid)
                while True:
                    path.append(id_to_tok[cur])
                    ptb = cur // beam
                    if ptb == 0:
                        break
                    cur = int(parents_row[ptb])
                out.add(tuple(reversed(path)))
            return out

        # W28 (no carry, steps=6, topk=4): 5 matching prefix nodes at 1-indexed
        # descending score ranks [4, 8, 22, 23, 24] force cur_ls: 6 -> 5 -> 4 -> 3 -> 2.
        parents_28 = [-1, 0, 1, 2, 3, 4, 20, 24, 28] + [-1] * 12
        ids_28 = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            28,
            32,
        ]
        toks_28 = [1000 + i for i in range(27)]
        for idx, tok in ((0, 501), (4, 502), (20, 503), (24, 504), (25, 505)):
            toks_28[idx] = tok
        # Assign descending scores preserving parent >= child monotonicity with
        # matching chain [0, 4, 20, 24, 28] at 0-indexed ranks [3, 7, 21, 22, 23].
        rank_to_pos = [
            1,
            2,
            3,
            0,  # ranks 0..3 (depth-1; node 0 is rank 3)
            8,
            9,
            10,
            4,  # ranks 4..7 (node 4 is rank 7)
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            5,
            6,
            7,
            21,
            22,  # ranks 8..20
            20,  # rank 21 -> id 20 (tok 503)
            24,  # rank 22 -> id 24 (tok 504)
            25,  # rank 23 -> id 28 (tok 505)
            26,  # rank 24 -> id 32 (leaf child of 28)
            19,  # rank 25 -> id 19 (leaf child of 3)
            23,  # rank 26 -> id 23 (leaf child of 4)
        ]
        scores_28 = [0.0] * 27
        for r, pos in enumerate(rank_to_pos):
            scores_28[pos] = 0.99 - 0.01 * r if r < 21 else 0.025 - 0.004 * (r - 21)

        p28_t = torch.tensor([parents_28, parents_28], dtype=torch.int64)
        i28_t = torch.tensor([ids_28, ids_28], dtype=torch.int64)
        t28_t = torch.tensor([toks_28, toks_28], dtype=torch.int64)
        s28_t = torch.tensor([scores_28, scores_28], dtype=torch.float32)
        sp_p28, sp_i28, sp_t28, sp_d28, n_sp28 = splice_suffix_branches_into_tree(
            p28_t,
            i28_t,
            t28_t,
            s28_t,
            [[501, 502, 503, 504, 505, 701, 702], []],
            [0, 0],
            beam=beam,
            width=28,
            base_depth=6,
        )
        self.assertEqual(n_sp28, 1)
        self.assertEqual(tuple(sp_i28.shape), (2, 27))
        self.assertEqual(tuple(sp_t28.shape), (2, 27))
        self._assert_valid_eagle_tree(sp_p28, sp_i28, beam, sp_d28, 28)
        paths_28 = _unique_paths(
            sp_p28[0].tolist(), sp_i28[0].tolist(), sp_t28[0].tolist()
        )
        self.assertEqual(len(paths_28), 27)
        self.assertIn((501, 502, 503, 504, 505, 701), paths_28)
        self.assertIn((501, 502, 503, 504, 505, 701, 702), paths_28)

        # W32 (3-token carry, topk=4): 28 fresh nodes with cap_ls=7 shrink across
        # 5+ retries (7 -> 5 -> 4 -> 3 -> 2) and must still stack cleanly at shape (2, 31).
        # Stem slots: ids [0, 4, 8] (parents[0]=-1, parents[1]=0, parents[2]=4, tip=8).
        # Fresh nodes attach under tip 8 at ptb=3 (ids 12..15) and expand below.
        parents_32 = [
            -1,
            0,
            4,
            8,  # ptb 0..3 (stem + depth-1 fresh under carry tip 8)
            12,
            13,
            14,
            15,  # ptb 4..7 (depth-2 fresh)
            16,  # ptb 8 (children of 16 -> ids 32..35)
            32,  # ptb 9 (child 36)
            36,  # ptb 10 (child 40)
            40,  # ptb 11 (child 44)
            44,  # ptb 12 (child 48)
        ] + [-1] * 24
        ids_32 = [
            0,
            4,
            8,  # 3-token carry stem
            12,
            13,
            14,
            15,  # 4 fresh depth-1 under carry tip 8
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            40,
            44,
            48,  # total 3 + 28 = 31 nodes
        ]
        toks_32 = [2000 + i for i in range(31)]
        for idx, tok in ((3, 601), (7, 602), (23, 603), (27, 604), (28, 605)):
            toks_32[idx] = tok
        # Fresh indices are 3..30 (28 nodes); rank matching chain [12, 16, 32, 36, 40]
        # at fresh 0-indexed ranks [3, 7, 22, 23, 24] so cur_ls: 7 -> 5 -> 4 -> 3 -> 2.
        fresh_rank_to_pos = [
            4,
            5,
            6,
            3,  # ranks 0..3 (id 12 is rank 3)
            11,
            12,
            13,
            7,  # ranks 4..7 (id 16 is rank 7)
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            8,
            9,
            10,
            24,
            25,  # ranks 8..21
            23,  # rank 22 -> id 32 (tok 603)
            27,  # rank 23 -> id 36 (tok 604)
            28,  # rank 24 -> id 40 (tok 605)
            29,  # rank 25 -> id 44
            30,  # rank 26 -> id 48
            26,  # rank 27 -> id 35
        ]
        scores_32 = [1.0, 1.0, 1.0] + [0.0] * 28
        for r, pos in enumerate(fresh_rank_to_pos):
            scores_32[pos] = 0.99 - 0.01 * r if r < 22 else 0.024 - 0.003 * (r - 22)

        p32_t = torch.tensor([parents_32, parents_32], dtype=torch.int64)
        i32_t = torch.tensor([ids_32, ids_32], dtype=torch.int64)
        t32_t = torch.tensor([toks_32, toks_32], dtype=torch.int64)
        s32_t = torch.tensor([scores_32, scores_32], dtype=torch.float32)
        sp_p32, sp_i32, sp_t32, sp_d32, n_sp32 = splice_suffix_branches_into_tree(
            p32_t,
            i32_t,
            t32_t,
            s32_t,
            [[601, 602, 603, 604, 605, 801, 802], []],
            [3, 3],
            beam=beam,
            width=32,
            base_depth=10,
        )
        self.assertEqual(n_sp32, 1)
        self.assertEqual(tuple(sp_i32.shape), (2, 31))
        self.assertEqual(tuple(sp_t32.shape), (2, 31))
        self._assert_valid_eagle_tree(sp_p32, sp_i32, beam, sp_d32, 32)
        paths_32 = _unique_paths(
            sp_p32[0].tolist(), sp_i32[0].tolist(), sp_t32[0].tolist()
        )
        self.assertEqual(len(paths_32), 31)
        stem_pref = (toks_32[0], toks_32[1], toks_32[2])
        self.assertIn(stem_pref + (601, 602, 603, 604, 605, 801, 802), paths_32)

    def test_forced_direct_timing_carry_prefilter_chain_backfill_and_bitpack_mask(self):
        """Forced-direct greedy batches must not consume greedy-tree timing slots,
        cached carry suffix prefilter must match uncached on boundary 3-grams, chain
        suffix overlap must backfill unused neural slots without duplicates, and
        materialize_qlen_tree_mask must emit truthful QLEN_ONLY_BITPACKING / fallback.
        """
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _advance_greedy_tree_timing_counter,
            _lookup_carry_suffix_fast,
            _should_record_greedy_tree_round_events,
            lookup_request_bound_suffix,
        )

        # 1. Forced-direct greedy interleaving must NOT starve eligible BS=2 timing.
        base_audit_ms = {4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0}
        rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms=base_audit_ms,
            base_trial_ms=13.5,
        )
        paths_2 = [[0.86, 0.80, 0.72, 0.64, 0.56, 0.48] + [0.02] * 25] * 2
        for _ in range(16):
            rule.observe(0, 13.5, trial_width=32)
            rule.observe(32, base_audit_ms[32], kept=8, misses=0, trial_width=32)
        self.assertEqual(rule.choose([0, 0], [99.0, 99.0], paths=paths_2), 0)
        step_ct_by_bs: dict[int, int] = {}
        eligible_samples = 0
        cruises = 0
        for _ in range(200):
            # Interleaved forced-direct batch (observe_rule_latency=False).
            fd_ct = _advance_greedy_tree_timing_counter(
                step_ct_by_bs, 2, observe_rule_latency=False
            )
            self.assertFalse(
                _should_record_greedy_tree_round_events(
                    use_cuda_events=True,
                    observe_rule_latency=False,
                    rule_rounds=rule.rounds,
                    rule_verifies=rule.verifies,
                    greedy_tree_ct=fd_ct,
                )
            )
            # Eligible ordinary greedy batch (observe_rule_latency=True).
            el_ct = _advance_greedy_tree_timing_counter(
                step_ct_by_bs, 2, observe_rule_latency=True
            )
            rec = _should_record_greedy_tree_round_events(
                use_cuda_events=True,
                observe_rule_latency=True,
                rule_rounds=rule.rounds,
                rule_verifies=rule.verifies,
                greedy_tree_ct=el_ct,
            )
            act = rule.choose([0, 0], [99.0, 99.0], paths=paths_2)
            if act == 0:
                cruises += 1
                if rec:
                    eligible_samples += 1
                    rule.observe(0, 17.5, trial_width=32)
            elif rec:
                eligible_samples += 1
                rule.observe(act, base_audit_ms[act])
        self.assertGreaterEqual(eligible_samples, 70)
        self.assertGreater(rule.estimate_trial_ms(), 16.5)
        self.assertLess(cruises, 50)

        # 2. Cached carry suffix prefilter matches uncached across committed boundary.
        req_suf = SimpleNamespace(
            origin_input_ids=list(range(1, 13)),
            output_ids=list(range(101, 109)),
        )
        carry_rep = list(range(101, 109))
        uncached_cont, uncached_mlen = _lookup_carry_suffix_fast(
            req_suf, carry_rep, 12, vocab_size=1000
        )
        self.assertEqual(uncached_mlen, 8)
        self.assertEqual(uncached_cont, carry_rep)
        # Populate incremental 3-gram cache (whose table stops before total_n).
        lookup_request_bound_suffix(
            req_suf, 12, vocab_size=1000, min_match=4, min_cont=3
        )
        cached_cont, cached_mlen = _lookup_carry_suffix_fast(
            req_suf, carry_rep, 12, vocab_size=1000
        )
        self.assertEqual(cached_mlen, uncached_mlen)
        self.assertEqual(cached_cont, uncached_cont)
        miss_cont, miss_mlen = _lookup_carry_suffix_fast(
            req_suf, list(range(201, 209)), 12, vocab_size=1000
        )
        self.assertEqual((miss_cont, miss_mlen), ([], 0))

        # 3. Chain suffix overlap backfills unused reserved slots with neural nodes.
        full_toks = [100, 101, 102, 103, 104, 105, 106, 107]
        full_rnt = [1, 2, 3, 4, 5, 6, 7, -1]
        full_rns = [-1] * 8

        def _reachable_count(rnt: list[int], rns: list[int]) -> int:
            seen: set[int] = set()
            stack = [0]
            while stack:
                u = stack.pop()
                if u in seen or u < 0:
                    continue
                seen.add(u)
                ch = rnt[u]
                while ch >= 0:
                    stack.append(ch)
                    ch = rns[ch]
            return len(seen)

        # Fully overlapping 4-token suffix must keep all 8 neural chain nodes reachable.
        toks_ov, pos_ov, _qm_ov, rnt_ov, rns_ov = (
            BiSpecWorkerV2._extract_connected_lookahead_subtree(
                full_toks_row=full_toks,
                full_rnt_row=full_rnt,
                full_rns_row=full_rns,
                t_new=8,
                t_neural_cap=6,
                seq_tip=10,
                suffix_cont=[101, 102, 103, 104],
            )
        )
        self.assertEqual(_reachable_count(rnt_ov, rns_ov), 8)
        self.assertEqual(toks_ov, full_toks)
        self.assertEqual(pos_ov, list(range(10, 18)))

        # Partially overlapping suffix keeps novel branch AND backfills neural slot.
        toks_po, _pos_po, _qm_po, rnt_po, rns_po = (
            BiSpecWorkerV2._extract_connected_lookahead_subtree(
                full_toks_row=full_toks,
                full_rnt_row=full_rnt,
                full_rns_row=full_rns,
                t_new=8,
                t_neural_cap=6,
                seq_tip=10,
                suffix_cont=[101, 102, 999],
            )
        )
        self.assertEqual(_reachable_count(rnt_po, rns_po), 8)
        self.assertIn(999, toks_po)
        self.assertIn(106, toks_po)

        # Suffix matching past t_neural_cap deduplicates token 106 and connects 107.
        toks_deep, _pos_deep, _qm_deep, rnt_deep, rns_deep = (
            BiSpecWorkerV2._extract_connected_lookahead_subtree(
                full_toks_row=full_toks,
                full_rnt_row=full_rnt,
                full_rns_row=full_rns,
                t_new=8,
                t_neural_cap=6,
                seq_tip=10,
                suffix_cont=[101, 102, 103, 104, 105, 106],
            )
        )
        self.assertEqual(_reachable_count(rnt_deep, rns_deep), 8)
        self.assertEqual(toks_deep, full_toks)

        # 4. Custom tree mask materialization packs QLEN_ONLY_BITPACKING truthfully and
        # falls back to FULL_MASK when audit_width > 32 (never mislabeling bool masks).
        q4 = torch.tril(torch.ones((1, 4, 4), dtype=torch.bool))
        bad_bool_buf = torch.zeros((16,), dtype=torch.bool)
        mask4, mode4 = materialize_qlen_tree_mask(
            q4, [4], TreeMaskMode.QLEN_ONLY_BITPACKING, reuse_buf=bad_bool_buf
        )
        self.assertEqual(mode4, TreeMaskMode.QLEN_ONLY_BITPACKING)
        self.assertEqual(mask4.dtype, torch.uint8)
        self.assertEqual(mask4.tolist(), [1, 3, 7, 15])
        self.assertFalse(bool(bad_bool_buf.any()))

        q36 = torch.tril(torch.ones((1, 36, 36), dtype=torch.bool))
        mask36, mode36 = materialize_qlen_tree_mask(
            q36, [4], TreeMaskMode.QLEN_ONLY_BITPACKING
        )
        self.assertEqual(mode36, TreeMaskMode.FULL_MASK)
        self.assertEqual(mask36.dtype, torch.bool)
        self.assertEqual(int(mask36.numel()), 36 * (4 + 36))

    def test_per_bs_cooldown_decorrelated_timing_budget_bellman_cache_order_and_cd(
        self,
    ):
        """Covers Codex R7 P2-2..P2-7 invariants:
        - P2-2: Per-BS low-survival cooldown isolates BS=1 pending probes from BS=2 failures.
        - P2-3: Decorrelated greedy timing + untimed-cruise backstop prevents alternating-budget
          cruise starvation and produces steady-state adjacent timed pairs for sched-gap updates.
        - P2-4: BiSpecLookaheadRule.choose bounds immediate, reference, and post-cruise rewards
          by remaining output budgets (never cruising on rem=7 when direct W8 strictly dominates).
        - P2-5: _lookup_carry_suffix_fast validates cached prompt/output prefix and invalidates
          stale cache entries on equal-length history replacement.
        - P2-6: _mine_coalesced_suffix_continuations is order-independent when row 0 stops.
        - P2-7: _consume_suffix_cooldown suppresses exactly N cycles for cooldown N in {4, 2, 1}.
        """
        from sglang.srt.speculative.bispec_worker import (
            _advance_greedy_tree_timing_counter,
            _consume_suffix_cooldown,
            _lookup_carry_suffix_fast,
            _mine_coalesced_suffix_continuations,
            _should_record_greedy_tree_round_events,
            lookup_request_bound_suffix,
        )

        # P2-2: BS=2 failing filter observations must never starve BS=1's pending probe.
        ctrl = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl._live_telemetry_active = True
        for bs_i in (1, 2):
            ctrl._warmup_seen_by_bs[bs_i] = 3
            ctrl._direct_count_by_bs[bs_i] = 2
            ctrl._cruise_count_by_bs[bs_i] = 1
            ctrl.ema_direct_rate_by_bs[bs_i] = 0.25
            ctrl.ema_cruise_rate_by_bs[bs_i] = 0.20
        ctrl._probe_step_by_bs[1] = 15
        self.assertTrue(ctrl.should_bypass_filtering(batch_size=1, min_rem_budget=6))
        self.assertTrue(ctrl._pending_cruise_probe_by_bs[1])
        # Drive BS=2 into repeated low-survival cooldowns.
        for _ in range(6):
            ctrl.update(
                rounds_run=1,
                filter_phase_ms=8.0,
                tip_draft_ms=2.0,
                audit_width=8,
                audit_ms=16.0,
                carry_lens=[1, 1],
                accept_lens=[1, 1],
                carry_hits=[0, 0],
                used_zero_draft_audit=False,
                batch_size=2,
            )
        self.assertTrue(ctrl.should_bypass_filtering(batch_size=2, min_rem_budget=32))
        self.assertEqual(ctrl._bypass_countdown_by_bs.get(2, 0), 7)
        # BS=1 must immediately service its pending probe despite BS=2's active cooldown.
        self.assertFalse(ctrl.should_bypass_filtering(batch_size=1, min_rem_budget=32))
        self.assertTrue(ctrl.last_decision_was_probe)
        self.assertFalse(ctrl._pending_cruise_probe_by_bs[1])
        # BS=2's cooldown remains intact for BS=2 itself.
        self.assertEqual(ctrl._bypass_countdown_by_bs.get(2, 0), 7)

        # P2-3: Alternating eligible cycles (e.g. cruise on odd, direct on even) still
        # time cruises, adapt trial latency from 13.5 -> >16.5 ms, AND produce steady-state
        # adjacent timed pairs for scheduler-gap calibration; untimed-cruise backstop also
        # triggers even against adversarial timing selection.
        base_audit_ms = {4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0}
        rule_alt = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms=base_audit_ms,
            base_trial_ms=13.5,
        )
        paths_alt = [[0.86, 0.80, 0.72, 0.64, 0.56, 0.48] + [0.02] * 25] * 2
        for _ in range(16):
            rule_alt.observe(0, 13.5, trial_width=32)
            rule_alt.observe(32, base_audit_ms[32], kept=8, misses=0, trial_width=32)
        cts: dict[int, int] = {}
        timed_cruises = 0
        untimed_streak = 0
        prev_timed = False
        adjacent_pairs = 0
        for step_i in range(200):
            ct = _advance_greedy_tree_timing_counter(cts, 2, observe_rule_latency=True)
            rec = _should_record_greedy_tree_round_events(
                use_cuda_events=True,
                observe_rule_latency=True,
                rule_rounds=rule_alt.rounds,
                rule_verifies=rule_alt.verifies,
                greedy_tree_ct=ct,
                untimed_cruises=untimed_streak,
            )
            if rec and prev_timed:
                adjacent_pairs += 1
            prev_timed = rec
            rem_cur = [32, 32] if (step_i % 2 == 0) else [5, 5]
            act = rule_alt.choose(
                [0, 0],
                [99.0, 99.0],
                paths=paths_alt,
                rem_budgets=rem_cur,
                max_walk_caps=[min(7, r) for r in rem_cur],
            )
            if act == 0:
                if rec:
                    timed_cruises += 1
                    untimed_streak = 0
                    rule_alt.observe(0, 17.5, trial_width=32)
                else:
                    untimed_streak += 1
            elif rec:
                rule_alt.observe(act, base_audit_ms[act])
        self.assertGreater(timed_cruises, 0)
        self.assertGreater(rule_alt.estimate_trial_ms(), 16.5)
        self.assertGreaterEqual(adjacent_pairs, 20)
        # Adversarial untimed-cruise backstop forces recording once streak reaches 4.
        self.assertTrue(
            _should_record_greedy_tree_round_events(
                use_cuda_events=True,
                observe_rule_latency=True,
                rule_rounds=20,
                rule_verifies=20,
                greedy_tree_ct=1,
                untimed_cruises=4,
            )
        )

        # P2-4: Budget-bounded Bellman pricing never cruises when remaining budget=7
        # makes direct W8 (0.366 tok/ms) strictly superior to cruise+audit (<=0.237 tok/ms).
        rule_b = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32),
            fresh=4,
            proposal=32,
            base_audit_ms={4: 16.0, 8: 18.0, 12: 20.0, 16: 21.0, 32: 27.0},
            base_trial_ms=13.5,
        )
        paths_hi = [[0.98**j for j in range(1, 7)] + [0.0] * 25] * 2
        self.assertEqual(
            rule_b.choose(
                [0, 0],
                [99.0, 99.0],
                paths=paths_hi,
                max_walk_caps=[7, 7],
                rem_budgets=[7, 7],
            ),
            8,
        )
        # Same paths with ample remaining budget (rem=32) still cruise.
        self.assertEqual(
            rule_b.choose(
                [0, 0],
                [99.0, 99.0],
                paths=paths_hi,
                max_walk_caps=[7, 7],
                rem_budgets=[32, 32],
            ),
            0,
        )

        # P2-5: Equal-length replacement of cached output invalidates stale cache.
        req_mut = SimpleNamespace(
            origin_input_ids=list(range(1, 13)),
            output_ids=list(range(101, 109)),
        )
        lookup_request_bound_suffix(
            req_mut, 12, vocab_size=1000, min_match=4, min_cont=3
        )
        # Replace final 2 committed tokens in-place while preserving output length.
        req_mut.output_ids = [101, 102, 103, 104, 105, 106, 207, 208]
        carry_mut = [101, 102, 103, 104, 105, 106]
        cont_cached, mlen_cached = _lookup_carry_suffix_fast(
            req_mut, carry_mut, 12, vocab_size=1000
        )
        self.assertEqual(mlen_cached, 6)
        self.assertEqual(cont_cached, [207, 208, 101, 102, 103, 104, 105, 106])
        self.assertIsNone(req_mut._bispec_suffix_state)

        # P2-6: Stopped row 0 must not suppress suffix mining for an eligible row 1.
        req_stop = SimpleNamespace(
            origin_input_ids=[1, 2, 3, 4, 5, 6],
            output_ids=[10, 11],
        )
        req_elig = SimpleNamespace(
            origin_input_ids=[1, 2, 3, 4, 50, 51, 52, 53, 60, 61, 62, 63],
            output_ids=[50, 51, 52, 53],
        )
        st_stop = RequestFilterState(
            committed_seq_len=8, is_greedy=True, reached_stop=True
        )
        st_elig = RequestFilterState(
            committed_seq_len=16, is_greedy=True, reached_stop=False
        )
        c_fwd, m_fwd = _mine_coalesced_suffix_continuations(
            [req_stop, req_elig],
            [st_stop, st_elig],
            [32, 32],
            max_audit_width=16,
            vocab_size=1000,
            all_greedy=True,
        )
        c_rev, m_rev = _mine_coalesced_suffix_continuations(
            [req_elig, req_stop],
            [st_elig, st_stop],
            [32, 32],
            max_audit_width=16,
            vocab_size=1000,
            all_greedy=True,
        )
        self.assertIsNone(c_fwd[0])
        self.assertEqual(c_fwd[1], [60, 61, 62, 63, 50, 51, 52, 53])
        self.assertEqual(c_fwd[1], c_rev[0])
        self.assertEqual(m_fwd[1], m_rev[0])

        # P2-7: Cooldown N suppresses exactly N cycles before re-enabling suffix lookup.
        for assigned_cd in (4, 2, 1, 0):
            req_cd = SimpleNamespace(_bispec_suf_cd=assigned_cd)
            suppressed_cycles = 0
            for _ in range(assigned_cd + 2):
                if _consume_suffix_cooldown(req_cd):
                    suppressed_cycles += 1
                else:
                    break
            self.assertEqual(suppressed_cycles, assigned_cd)
            self.assertEqual(req_cd._bispec_suf_cd, 0)

    def test_long_context_extrapolation_uncal_budget_chain_cd_eager_w7_and_stoch_margin(
        self,
    ):
        """Covers Codex R8 P1-1 and P2-1..P2-4 invariants:
        - P1-1: Uncalibrated audit latency extrapolation clamps context-length log shift so
          abrupt 200 -> 524,288-token jumps never overflow math.exp().
        - P2-1: Uncalibrated periodic probe (rounds <= 2, verifies % 24 == 0) honors rem >= 8
          while preserving cold-start exploration when budget allows.
        - P2-2: Greedy topk=1 coalesced suffix mining respects the pre-decrement cooldown snapshot.
        - P2-3: Eager bucket resolution includes legal nonstandard draft widths (e.g. W7)
          while keeping the W4-only guard and partial-capture bounds intact.
        - P2-4: Stochastic quorum margins reflect post-sampling log-probability gaps after
          temperature scaling (0.4 raw gap at T=0.5 -> 0.8 log-prob gap > 0.55 threshold).
        """
        import math

        from sglang.srt.speculative.bispec_config import BISPEC_AUDIT_BUCKETS
        from sglang.srt.speculative.bispec_worker import (
            _compute_stochastic_prob_margins,
            _consume_suffix_cooldown,
            _mine_coalesced_suffix_continuations,
            _resolve_lookahead_rule_sizes,
        )

        # P1-1: Abrupt context jump from S=200/500 to S=8,192 and S=524,288 stays finite.
        uncal_lc = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32, 48), fresh=4, proposal=32
        )
        uncal_lc.observe(0, 12.0, seq_len=200)
        uncal_lc.observe(0, 12.0, seq_len=200)
        uncal_lc.observe(8, 16.0, seq_len=200)
        uncal_lc.observe(48, 24.0, seq_len=200)
        uncal_lc.observe(8, 33.0, seq_len=500)
        self.assertGreater(uncal_lc.beta_seq, 1.0)
        est_8k = uncal_lc.estimate_audit_ms(8, seq_len=8192)
        est_512k = uncal_lc.estimate_audit_ms(8, seq_len=524288)
        self.assertTrue(math.isfinite(est_8k) and est_8k < 200.0)
        self.assertTrue(math.isfinite(est_512k) and est_512k < 200.0)
        paths_lc = [[0.92, 0.88, 0.82, 0.76, 0.70, 0.62] + [0.02] * 41]
        act_512k = uncal_lc.choose([0], [99.0], paths=paths_lc, seq_len=524288)
        self.assertIn(act_512k, (0, 4, 8, 12, 16, 32, 48))

        # P2-1: Uncalibrated periodic probe respects rem >= 8 while cold-start runs at rem=32.
        paths_hi = [[0.98**j for j in range(1, 7)] + [0.0] * 25] * 2
        uncal_b = BiSpecLookaheadRule(sizes=(4, 8, 12, 16, 32), fresh=4, proposal=32)
        self.assertEqual(
            uncal_b.choose([0, 0], [99.0, 99.0], paths=paths_hi, rem_budgets=[32, 32]),
            0,
        )
        uncal_b.observe(0, 13.5)
        uncal_b.observe(0, 13.5)
        uncal_b.observe(8, 18.0)
        uncal_b.observe(32, 27.0)
        while uncal_b.verifies < 23:
            uncal_b.observe(8, 18.0)
        for v_target in (23, 24, 25):
            while uncal_b.verifies < v_target:
                uncal_b.observe(8, 18.0)
            self.assertEqual(
                uncal_b.choose(
                    [0, 0],
                    [99.0, 99.0],
                    paths=paths_hi,
                    max_walk_caps=[7, 7],
                    rem_budgets=[7, 7],
                ),
                8,
            )
        # Same verifies==24 boundary with ample budget (rem=32) still probes.
        uncal_b.verifies = 24
        self.assertEqual(
            uncal_b.choose([0, 0], [99.0, 99.0], paths=paths_hi, rem_budgets=[32, 32]),
            0,
        )

        # P2-2: Greedy chain coalesced suffix mining honors pre-decrement cooldown snapshot.
        req_chain = SimpleNamespace(
            origin_input_ids=[1, 2, 3, 4, 50, 51, 52, 53, 60, 61, 62, 63],
            output_ids=[10, 11],
            _bispec_suf_cd=1,
        )
        st_chain = RequestFilterState(
            committed_seq_len=14,
            is_greedy=True,
            carry_tokens=[11, 50, 51, 52],
            carry_preds=[50, 51, 52, 53],
        )
        sup_cycle1 = [_consume_suffix_cooldown(req_chain)]
        self.assertEqual(sup_cycle1, [True])
        self.assertEqual(req_chain._bispec_suf_cd, 0)
        c1, m1 = _mine_coalesced_suffix_continuations(
            [req_chain],
            [st_chain],
            [32],
            max_audit_width=16,
            vocab_size=1000,
            all_greedy=True,
            suffix_suppressed=sup_cycle1,
        )
        self.assertEqual(c1, [None])
        self.assertEqual(m1, [0])
        sup_cycle2 = [_consume_suffix_cooldown(req_chain)]
        self.assertEqual(sup_cycle2, [False])
        c2, m2 = _mine_coalesced_suffix_continuations(
            [req_chain],
            [st_chain],
            [32],
            max_audit_width=16,
            vocab_size=1000,
            all_greedy=True,
            suffix_suppressed=sup_cycle2,
        )
        self.assertEqual(c2[0], [60, 61, 62, 63, 10, 11, 50, 51, 52, 53])
        self.assertEqual(m2[0], 4)

        # P2-3: Eager nonstandard W7 is selectable (restoring cruising) while W4-only
        # and partial-capture bounds remain enforced.
        eager_w7_sizes = _resolve_lookahead_rule_sizes(
            BISPEC_AUDIT_BUCKETS,
            draft_width=7,
            max_audit_width=16,
            has_captured_buckets=False,
        )
        self.assertIn(7, eager_w7_sizes)
        rule_w7 = BiSpecLookaheadRule(sizes=eager_w7_sizes, fresh=2, proposal=7)
        self.assertEqual(
            rule_w7.choose(
                [0],
                [99.0],
                max_width=7,
                paths=[[0.95, 0.90, 0.85, 0.80, 0.75, 0.70]],
            ),
            0,
        )
        eager_w4_sizes = _resolve_lookahead_rule_sizes(
            BISPEC_AUDIT_BUCKETS,
            draft_width=4,
            max_audit_width=4,
            has_captured_buckets=False,
        )
        self.assertEqual(eager_w4_sizes, (4,))
        self.assertEqual(
            BiSpecLookaheadRule(sizes=eager_w4_sizes, fresh=2, proposal=4).choose(
                [0], [99.0], max_width=4, paths=[[0.95, 0.90, 0.85]]
            ),
            4,
        )
        partial_cap_sizes = _resolve_lookahead_rule_sizes(
            (4, 8, 12),
            draft_width=32,
            max_audit_width=32,
            has_captured_buckets=True,
        )
        self.assertEqual(partial_cap_sizes, (4, 8, 12))

        # P2-4: Post-sampling stochastic log-probability gap scales inversely with temperature.
        raw_logits = torch.tensor([[[1.4, 1.0, -10.0]]], dtype=torch.float32)
        greedy_gap = float(raw_logits[0, 0, 0] - raw_logits[0, 0, 1])
        self.assertAlmostEqual(greedy_gap, 0.4, places=5)
        self.assertLess(greedy_gap, 0.55)
        q_probs_t05 = torch.softmax(raw_logits / 0.5, dim=-1)
        stoch_gap = float(_compute_stochastic_prob_margins(q_probs_t05)[0, 0])
        self.assertAlmostEqual(stoch_gap, 0.8, places=4)
        self.assertGreater(stoch_gap, 0.55)

        # R9 P2-1: Unmeasured uncalibrated trials (rounds == 0) must NOT cruise on
        # short-budget rem=7 requests via a 0.5ms placeholder cost.
        unmeas_rule = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16, 32), fresh=4, proposal=32
        )
        unmeas_rule.observe(8, 18.0)
        unmeas_rule.observe(32, 27.0)
        for v_target in (23, 24, 25):
            while unmeas_rule.verifies < v_target:
                unmeas_rule.observe(8, 18.0)
            self.assertEqual(unmeas_rule.rounds, 0)
            self.assertEqual(
                unmeas_rule.choose(
                    [0, 0],
                    [99.0, 99.0],
                    paths=paths_hi,
                    max_walk_caps=[7, 7],
                    rem_budgets=[7, 7],
                ),
                8,
            )
        # Once a real trial is measured, rem=7 still chooses W8 while rem=32 cruises.
        unmeas_rule.observe(0, 13.5)
        self.assertEqual(
            unmeas_rule.choose(
                [0, 0],
                [99.0, 99.0],
                paths=paths_hi,
                max_walk_caps=[7, 7],
                rem_budgets=[7, 7],
            ),
            8,
        )
        self.assertEqual(
            unmeas_rule.choose(
                [0, 0],
                [99.0, 99.0],
                paths=paths_hi,
                max_walk_caps=[7, 7],
                rem_budgets=[32, 32],
            ),
            0,
        )

        # R9 P2-2: Capture-time FULL_MASK fallback guard rejects unverified compact masks
        # and non-boolean masks instead of accepting bs * W^2 compact storage.
        from sglang.srt.speculative.bispec_worker import (
            BiSpecWorkerV2,
            _is_expanded_full_mask_for_fallback,
            _record_direct_chain_bypass_metrics,
            _resolve_next_audit_end_ev,
        )

        compact_w4 = torch.ones((16,), dtype=torch.bool)
        qo_w4 = torch.tensor([0, 4], dtype=torch.int32)
        kv_w4 = torch.tensor([0, 12], dtype=torch.int32)
        mi_w4 = torch.tensor([0, 64], dtype=torch.int32)
        self.assertFalse(
            _is_expanded_full_mask_for_fallback(
                compact_w4, mi_w4, qo_w4, kv_w4, max_len_extend=4, is_capturing=True
            )
        )
        self.assertFalse(
            _is_expanded_full_mask_for_fallback(
                torch.ones((64,), dtype=torch.uint8),
                mi_w4,
                qo_w4,
                kv_w4,
                max_len_extend=4,
                is_capturing=False,
            )
        )

        # R8 P2-5 & P2-6: Direct chain bypass updates direct metrics + histogram cleanly,
        # and scheduler-gap audit end events are retained ONLY for rule-eligible audits.
        metric_stub = SimpleNamespace(
            _metric_cycles=0,
            _metric_filter_rounds=0,
            _metric_carry_proposed=0,
            _metric_hedge_hits=0,
            _metric_direct_steps=0,
            _metric_direct_width_sum=0,
            _metric_suffix_fast_hits=0,
            _metric_suffix_piggyback_hits=0,
            _metric_suffix_spliced=0,
            _metric_audit_width_hist={},
            _lookahead_rules_by_bs={},
            _metric_cr_n=0,
            _metric_au_n=0,
            _metric_cruise_w_counts={},
            _metric_cruise_cg_hit=0,
            _metric_cruise_cg_miss=0,
            _metric_cr_d_ms=0.0,
            _metric_cr_v_ms=0.0,
            _metric_cr_e_ms=0.0,
            _metric_au_d_ms=0.0,
            _metric_au_v_ms=0.0,
            _metric_au_e_ms=0.0,
        )
        _record_direct_chain_bypass_metrics(metric_stub, bs=2, width=8)
        log_str = BiSpecWorkerV2.spec_metrics_log_suffix(metric_stub)
        self.assertIn("direct/suffix(fast/piggy/splice): 2/0/0/0", log_str)
        self.assertIn("mean direct W*: 8.00", log_str)
        self.assertIn("width hist: {8: 2}", log_str)

        sentinel_ev = object()
        self.assertEqual(
            _resolve_next_audit_end_ev(2, sentinel_ev, observe_rule_latency=True),
            (2, sentinel_ev),
        )
        self.assertIsNone(
            _resolve_next_audit_end_ev(2, sentinel_ev, observe_rule_latency=False)
        )
        self.assertIsNone(
            _resolve_next_audit_end_ev(2, None, observe_rule_latency=True)
        )

        # R10 P2-1: Exact fraction quorum avoids binary-float ceil(25 * 0.28) == 8 trap.
        from sglang.srt.speculative.bispec_worker import (
            _classify_direct_chain_bypass_step_kind,
            _greedy_quorum_reached,
            lookup_request_bound_suffix,
        )

        carry_25 = [2] * 25
        margins_7_risky = [0.1] * 7 + [2.0] * 18
        margins_6_risky = [0.1] * 6 + [2.0] * 19
        self.assertTrue(
            _greedy_quorum_reached(
                carry_25,
                margins_7_risky,
                bs=25,
                margin_threshold=0.55,
                quorum_ratio=0.28,
            )
        )
        self.assertFalse(
            _greedy_quorum_reached(
                carry_25,
                margins_6_risky,
                bs=25,
                margin_threshold=0.55,
                quorum_ratio=0.28,
            )
        )
        states_7_risky = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2],
                min_margin=m_v,
                filter_rounds=1,
            )
            for m_v in margins_7_risky
        ]
        self.assertEqual(
            should_terminate_filtering(
                states_7_risky,
                remaining_token_budgets=[32] * 25,
                max_filter_steps=5,
                max_chain_tokens=36,
                margin_threshold=0.55,
                quorum_ratio=0.28,
                max_audit_width=32,
                enable_hedge=True,
            ),
            (True, True),
        )
        states_7_risky[6].min_margin = 2.0
        self.assertEqual(
            should_terminate_filtering(
                states_7_risky,
                remaining_token_budgets=[32] * 25,
                max_filter_steps=5,
                max_chain_tokens=36,
                margin_threshold=0.55,
                quorum_ratio=0.28,
                max_audit_width=32,
                enable_hedge=True,
            ),
            (False, False),
        )

        # R10 P2-2: Incremental suffix index expires keys outside the 3,072-token rolling
        # window so memory stays bounded and matches fresh rebuild identically.
        early_pat = [700, 701, 702, 703, 704, 705, 706, 707, 708, 709]
        early_cont = [800, 801, 802, 803, 804, 805, 806, 807, 808, 809]
        req_inc = SimpleNamespace(
            origin_input_ids=early_pat + early_cont,
            output_ids=[1000, 1001, 1002, 1003],
        )
        lookup_request_bound_suffix(
            req_inc, 12, vocab_size=100000, min_match=6, min_cont=6
        )
        # Advance incrementally past the 3,072-token rolling window in multi-token steps.
        next_tok = 1004
        for _ in range(80):
            req_inc.output_ids.extend(range(next_tok, next_tok + 50))
            next_tok += 50
            lookup_request_bound_suffix(
                req_inc, 12, vocab_size=100000, min_match=6, min_cont=6
            )
        # Repeat the expired early pattern at the tail: incremental must match fresh rebuild.
        req_inc.output_ids.extend(early_pat)
        inc_cont, inc_mlen = lookup_request_bound_suffix(
            req_inc, 12, vocab_size=100000, min_match=6, min_cont=6
        )
        req_fresh = SimpleNamespace(
            origin_input_ids=list(req_inc.origin_input_ids),
            output_ids=list(req_inc.output_ids),
        )
        fresh_cont, fresh_mlen = lookup_request_bound_suffix(
            req_fresh, 12, vocab_size=100000, min_match=6, min_cont=6
        )
        self.assertEqual((inc_cont, inc_mlen), ([], 0))
        self.assertEqual((inc_cont, inc_mlen), (fresh_cont, fresh_mlen))
        self.assertEqual(
            req_inc._bispec_suffix_state[4], req_fresh._bispec_suffix_state[4]
        )
        self.assertLessEqual(len(req_inc._bispec_suffix_state[4]), 3072)

        # R10 P2-3: Forced short-budget direct chain bypasses are excluded from
        # discretionary throughput EMAs so they cannot reverse long-budget preference.
        self.assertEqual(
            _classify_direct_chain_bypass_step_kind(forced_short_direct=True),
            "forced_direct",
        )
        self.assertEqual(
            _classify_direct_chain_bypass_step_kind(forced_short_direct=False),
            "direct",
        )
        ctrl_fd = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_fd._live_telemetry_active = True
        ctrl_fd._warmup_seen_by_bs[1] = 3
        ctrl_fd._direct_count_by_bs[1] = 2
        ctrl_fd._cruise_count_by_bs[1] = 1
        ctrl_fd.ema_direct_rate_by_bs[1] = 0.25
        ctrl_fd.ema_cruise_rate_by_bs[1] = 0.20
        for _ in range(4):
            ctrl_fd.observe_realized_step(
                step_kind=_classify_direct_chain_bypass_step_kind(
                    forced_short_direct=True
                ),
                batch_size=1,
                elapsed_gpu_ms=15.0,
                num_accept_tokens=1,
            )
        self.assertAlmostEqual(ctrl_fd.ema_direct_rate_by_bs[1], 0.25, places=6)
        self.assertTrue(
            ctrl_fd.should_bypass_filtering(batch_size=1, min_rem_budget=32)
        )

        # R11 P2-1: max_filter_steps == 0 remains BiSpec-cycle-eligible (routing through
        # forced-direct accounting rather than fallback), while logprob still falls back.
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.speculative.bispec_coalesced_verifier import (
            resolve_carry_audit_buckets,
        )

        zero_step_worker = SimpleNamespace(
            draft_runner=object(),
            speculative_num_steps=3,
            max_filter_steps=0,
        )
        ok_req = SimpleNamespace(
            return_logprob=False,
            return_sampling_mask=False,
            grammar=None,
            custom_logit_processor=None,
            sampling_params=SimpleNamespace(sampling_seed=None),
        )
        ok_facts = SimpleNamespace(
            edits_logits=False,
            seeded=False,
            custom_logit_processor=False,
            watermark=False,
            logit_bias=False,
        )
        ok_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            reqs=[ok_req],
            spec_info=None,
            return_logprob=False,
            has_grammar=False,
            sampling_info=SimpleNamespace(
                facts=ok_facts,
                penalties=None,
                sampling_mask_batch_indices=None,
                sampling_seeds=None,
            ),
        )
        ctx_args = ServerArgs(model_path="dummy", device="cpu")
        ctx_args._resolution_finished = True
        try:
            publish(ctx_args, role="test")
            self.assertTrue(
                BiSpecWorkerV2._can_use_bispec_cycle(zero_step_worker, ok_batch)
            )
            lp_batch = SimpleNamespace(**{**ok_batch.__dict__, "return_logprob": True})
            self.assertFalse(
                BiSpecWorkerV2._can_use_bispec_cycle(zero_step_worker, lp_batch)
            )
        finally:
            reset_context()

        # R11 P2-3: Shared carry-audit bucket filtering excludes W4 when topk > 1 and
        # draft_width >= 8 so controller zero-draft pricing matches actual audit width.
        ctrl_st_bk = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        st_carry2 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[10, 11],
                carry_preds=[11, 12],
                filter_rounds=2,
            )
        ]
        all_bks = (4, 8, 12, 16, 20, 24, 28, 32, 48)
        exec_bks = resolve_carry_audit_buckets(all_bks, topk=4, draft_width=32)
        self.assertNotIn(4, exec_bks)
        self.assertFalse(
            ctrl_st_bk.should_use_zero_draft_audit(
                st_carry2,
                triggered_by_quorum=True,
                elapsed_filter_ms=16.0,
                buckets=exec_bks,
                enable_hedge=True,
            )
        )
        self.assertEqual(
            select_audit_bucket(
                st_carry2,
                hedge_flags=[False],
                base_draft_tokens=32,
                max_audit_width=48,
                prefer_lookahead=12,
                buckets=exec_bks,
            ),
            16,
        )
        # Chain (topk == 1) retains W4 cleanly.
        self.assertIn(4, resolve_carry_audit_buckets(all_bks, topk=1, draft_width=8))

        # R11 P2-4: Exact stochastic log-prob gap preserves gaps > 27.63 and returns
        # +inf for single-token support; RequestFilterState defaults to +inf min_margin.
        self.assertTrue(math.isinf(RequestFilterState(committed_seq_len=8).min_margin))
        p_extreme = torch.tensor(
            [[[1.0 - 1e-15, 1e-15, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64
        )
        m_extreme = _compute_stochastic_prob_margins(p_extreme)
        self.assertGreater(float(m_extreme[0, 0]), 34.0)
        self.assertTrue(math.isinf(float(m_extreme[0, 1])))
        self.assertFalse(
            should_terminate_filtering(
                [
                    RequestFilterState(
                        committed_seq_len=16,
                        is_greedy=False,
                        carry_tokens=[1, 2],
                        min_margin=float(m_extreme[0, 0]),
                        filter_rounds=1,
                    )
                ],
                remaining_token_budgets=[32],
                max_filter_steps=5,
                max_chain_tokens=36,
                margin_threshold=30.0,
                quorum_ratio=0.5,
                max_audit_width=32,
                enable_hedge=True,
            )[1]
        )

        # R11 P2-5: find_suffix_continuation aligns its rolling window with
        # lookup_request_bound_suffix across exact distances 3070, 3071, 3072, 3073.
        pat6 = [901, 902, 903, 904, 905, 906]
        cont6 = [951, 952, 953, 954, 955, 956]
        for dist, expect_hit in (
            (3070, True),
            (3071, True),
            (3072, True),
            (3073, False),
        ):
            filler_len = dist - len(pat6) - len(cont6)
            hist_d = pat6 + cont6 + list(range(2000, 2000 + filler_len)) + pat6
            req_d = SimpleNamespace(
                origin_input_ids=hist_d[:12], output_ids=hist_d[12:]
            )
            c_idx, m_idx = lookup_request_bound_suffix(
                req_d, 6, vocab_size=100000, min_match=6, min_cont=6
            )
            c_scan, m_scan = find_suffix_continuation(hist_d, 6, min_match=6)
            if expect_hit:
                self.assertEqual((c_idx, m_idx), (cont6, 6))
                self.assertEqual((c_scan, m_scan), (cont6, 6))
            else:
                self.assertEqual((c_idx, m_idx), ([], 0))
                self.assertEqual((c_scan, m_scan), ([], 0))

        # R12 P2-1..P2-6 regressions:
        from sglang.srt.speculative.bispec_worker import _select_bispec_cycle_route

        # R12 P2-1: max_filter_steps == 0 routes greedy trees through forced_direct.
        self.assertEqual(
            _select_bispec_cycle_route(
                max_filter_steps=0, any_stochastic=False, topk=4
            ),
            "forced_direct",
        )
        self.assertEqual(
            _select_bispec_cycle_route(
                max_filter_steps=5, any_stochastic=False, topk=4
            ),
            "greedy_tree",
        )
        self.assertEqual(
            _select_bispec_cycle_route(max_filter_steps=5, any_stochastic=True, topk=4),
            "chain_or_stochastic",
        )

        # R12 P2-2: W4-only partial capture never restores W4 for branching trees.
        w4_only_resolved = resolve_carry_audit_buckets(
            (4,), topk=4, draft_width=32, max_audit_width=48
        )
        self.assertEqual(w4_only_resolved, (32,))
        self.assertNotIn(4, w4_only_resolved)
        self.assertEqual(
            resolve_carry_audit_buckets(
                (4,), topk=4, draft_width=32, max_audit_width=16
            ),
            (16,),
        )

        # R12 P2-3: Throughput stopping prices executable W16 tip-draft width (not
        # forbidden W8 zero-draft) after 1 filter round with 4 stochastic carry tokens.
        ctrl_stop = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        st_1r4c = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4],
                carry_preds=[2, 3, 4, 5],
                filter_rounds=1,
            )
        ]
        self.assertFalse(
            ctrl_stop.should_stop_cruising_for_throughput(
                st_1r4c,
                elapsed_filter_ms=10.0,
                buckets=(8, 12, 16, 20, 24, 28, 32, 48),
                enable_hedge=True,
            )
        )

        # R12 P2-4: Suffix-aware zero-draft prices the expanded W12 width (matching audit
        # layout) instead of unexpanded W4, reversing zero-draft selection at 6ms elapsed.
        ctrl_suf_zd = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        st_2r2c = [
            RequestFilterState(
                committed_seq_len=24,
                is_greedy=True,
                carry_tokens=[10, 11],
                carry_preds=[11, 12],
                filter_rounds=2,
            )
        ]
        self.assertFalse(
            ctrl_suf_zd.should_use_zero_draft_audit(
                st_2r2c,
                triggered_by_quorum=False,
                elapsed_filter_ms=6.0,
                buckets=(4, 8, 12, 16, 24, 32),
                enable_hedge=True,
                zero_draft_prefer_lookahead=13,
            )
        )

        # R12 P2-5, R13 P2-2, R14 P2-3, & R14 P2-4: Independently discriminating
        # analytical direct-bypass regressions where removing round limits, chain caps,
        # 1-round zero-draft eligibility, or all-request mixed-budget eligibility
        # each independently flips its assertion.
        bks_w16 = (4, 8, 12, 16, 24, 32)
        bks_w32 = (8, 12, 16, 20, 24, 28, 32, 48)

        # (1) Round limit alone binds: max_filter_steps=2 bypasses while 3 cruises.
        ctrl_rlim = BiSpecOnlineController(draft_width=16, max_audit_width=32)
        ctrl_rlim._filter_obs = 1
        self.assertTrue(
            ctrl_rlim.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=bks_w16,
                max_filter_steps=2,
                max_chain_tokens=36,
            )
        )
        ctrl_rlim._analytical_probe_step = 0
        self.assertFalse(
            ctrl_rlim.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=bks_w16,
                max_filter_steps=3,
                max_chain_tokens=36,
            )
        )

        # (2) Chain cap alone binds (6 < 3 * 3.2 = 9.6): cap=6 bypasses while cap=16 cruises.
        ctrl_ccap = BiSpecOnlineController(draft_width=16, max_audit_width=32)
        ctrl_ccap._filter_obs = 1
        self.assertTrue(
            ctrl_ccap.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=bks_w16,
                max_filter_steps=3,
                max_chain_tokens=6,
            )
        )
        ctrl_ccap._analytical_probe_step = 0
        self.assertFalse(
            ctrl_ccap.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=bks_w16,
                max_filter_steps=3,
                max_chain_tokens=16,
            )
        )

        # (3) 1-round zero-draft eligibility alone binds: rem=6 (rem_after=2 > 1)
        # prohibits W8 zero-draft -> bypasses, while rem=5 (rem_after=1 <= 1) cruises.
        ctrl_1rzd = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        ctrl_1rzd._filter_obs = 1
        ctrl_1rzd.ema_filter_gain = 4.0
        ctrl_1rzd.ema_lookahead_gain = 1.0
        self.assertTrue(
            ctrl_1rzd.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=6,
                buckets=bks_w32,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )
        ctrl_1rzd._analytical_probe_step = 0
        self.assertFalse(
            ctrl_1rzd.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=5,
                buckets=bks_w32,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )

        # (4) R14 P2-4: Mixed budgets [5, 32] disallow 1-round W8 zero-draft because
        # request 1 is non-terminal (32 - 4 = 28 > 1) -> bypasses, whereas [5, 5] cruises.
        ctrl_mixb = BiSpecOnlineController(draft_width=32, max_audit_width=48)
        ctrl_mixb._filter_obs = 1
        ctrl_mixb.ema_filter_gain = 4.0
        ctrl_mixb.ema_lookahead_gain = 1.0
        self.assertTrue(
            ctrl_mixb.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=5,
                remaining_token_budgets=[5, 32],
                buckets=bks_w32,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )
        ctrl_mixb._analytical_probe_step = 0
        self.assertFalse(
            ctrl_mixb.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=5,
                remaining_token_budgets=[5, 5],
                buckets=bks_w32,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )

        # R12 P2-6, R13 P2-4, & R13 P2-7: Use nondefault timings (audit_draft_ms=3.5,
        # two 1.0ms tentative extensions -> total_ext_ms=2.0, audit_ext_ms=1.8) via
        # _extract_pure_filter_phase_ms so reverting either filter-ext subtraction or
        # pure tip_draft_ms separation turns the test red.
        from sglang.srt.speculative.bispec_worker import (
            _classify_direct_chain_bypass_step_kind,
            _classify_greedy_tree_step_kind,
            _extract_pure_filter_phase_ms,
            _record_custom_audit_metrics,
            _StepTelemetryEvent,
        )

        ctrl_sep = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for _ in range(20):
            pure_flt_ms = _extract_pure_filter_phase_ms(
                filter_total_ms=18.0, total_ext_ms=2.0
            )
            ctrl_sep.update(
                rounds_run=2,
                filter_phase_ms=pure_flt_ms,
                tip_draft_ms=3.5,
                audit_width=12,
                audit_ms=18.5,
                carry_lens=[4],
                accept_lens=[6],
                carry_hits=[4],
                used_zero_draft_audit=False,
                batch_size=1,
                audit_ext_ms=1.8,
            )
        self.assertAlmostEqual(ctrl_sep.ema_filter_step_ms, 8.0, places=3)
        self.assertAlmostEqual(ctrl_sep.ema_tip_draft_ms, 3.5, places=2)
        self.assertAlmostEqual(ctrl_sep.ema_draft_extend_ms, 1.8, places=2)

        # R13 P2-1, P2-3, & R14 P2-1/P2-3/P2-5/P2-6: Unified immediate carry-audit pricing:
        # (a) 2-round, 4-token stochastic carry @ 10ms prices actual tip-draft W16 -> continues.
        st_2r4c = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4],
                carry_preds=[2, 3, 4, 5],
                filter_rounds=2,
            )
        ]
        self.assertFalse(
            ctrl_stop.should_stop_cruising_for_throughput(
                st_2r4c,
                elapsed_filter_ms=10.0,
                buckets=bks_w32,
                enable_hedge=True,
            )
        )
        # (b) Discriminating suffix-expansion stopping test: without suffix expansion
        # (suffix_lens=[0]), W4 zero-draft beats cruising at 6ms (stops=True); with
        # 12-token suffix expanding w_zero to W12, cruising wins (stops=False).
        ctrl_suf_stop = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        ctrl_suf_stop.ema_filter_gain = 2.0
        ctrl_suf_stop.ema_carry_survival = 0.99
        ctrl_suf_stop.ema_lookahead_gain = 1.5
        self.assertTrue(
            ctrl_suf_stop.should_stop_cruising_for_throughput(
                st_2r2c,
                elapsed_filter_ms=6.0,
                buckets=bks_w16,
                enable_hedge=False,
                zero_draft_suffix_lens=[0],
            )
        )
        self.assertFalse(
            ctrl_suf_stop.should_stop_cruising_for_throughput(
                st_2r2c,
                elapsed_filter_ms=6.0,
                buckets=bks_w16,
                enable_hedge=False,
                zero_draft_suffix_lens=[12],
            )
        )
        # (c) 1-round, 4-token stochastic carry with 5-token initial budget (rem_after=[1])
        # forces immediate zero-draft W8 and stops cruising.
        self.assertTrue(
            ctrl_stop.should_stop_cruising_for_throughput(
                st_1r4c,
                elapsed_filter_ms=10.0,
                buckets=bks_w32,
                enable_hedge=True,
                remaining_token_budgets=[1],
            )
        )
        # (d) R14 P2-1: Per-request suffix pricing prevents suffix credit from leaking to
        # unmatched greedy peers in heterogeneous batches (reverses zero-draft decision).
        ctrl_het_suf = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        ctrl_het_suf.ema_carry_survival = 0.99
        ctrl_het_suf.ema_lookahead_gain = 1.5
        st_het_suf = [
            RequestFilterState(
                committed_seq_len=24,
                is_greedy=True,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
            ),
            RequestFilterState(
                committed_seq_len=24,
                is_greedy=True,
                carry_tokens=[4, 5],
                carry_preds=[5, 6],
                filter_rounds=2,
            ),
        ]
        self.assertTrue(
            ctrl_het_suf.should_use_zero_draft_audit(
                st_het_suf,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w16,
                enable_hedge=False,
                zero_draft_suffix_lens=[4, 4],
            )
        )
        self.assertFalse(
            ctrl_het_suf.should_use_zero_draft_audit(
                st_het_suf,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w16,
                enable_hedge=False,
                zero_draft_suffix_lens=[4, 0],
            )
        )
        # (e) R14 P2-5: Executable next-walk cap reverses stopping when chain capacity
        # allows only 1 more token (max_chain_tokens=4 with 3 existing carries).
        ctrl_ncap = BiSpecOnlineController(draft_width=8, max_audit_width=12)
        st_3c = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3],
                carry_preds=[2, 3, 4],
                filter_rounds=1,
            )
        ]
        self.assertTrue(
            ctrl_ncap.should_stop_cruising_for_throughput(
                st_3c,
                elapsed_filter_ms=12.0,
                buckets=(4, 8, 12),
                enable_hedge=False,
                next_walk_caps=[1],
            )
        )
        self.assertFalse(
            ctrl_ncap.should_stop_cruising_for_throughput(
                st_3c,
                elapsed_filter_ms=12.0,
                buckets=(4, 8, 12),
                enable_hedge=False,
                next_walk_caps=[4],
            )
        )
        # (f) R14 P2-6: EOS-terminated rows receive only reachable commit credit (1.0
        # for 1-carry stochastic EOS, plus bounded hedge recovery only when armed) and
        # flip mixed-terminal batches toward zero-draft vs all-active tip-draft.
        ctrl_term = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        self.assertAlmostEqual(
            ctrl_term._estimate_terminal_row_yield(
                carry_len=1, surv=0.90, h_slots=0, weakest_pos=-1, budget_cap=32.0
            ),
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            ctrl_term._estimate_terminal_row_yield(
                carry_len=1, surv=0.90, h_slots=1, weakest_pos=0, budget_cap=32.0
            ),
            1.05,
            places=6,
        )
        st_mix_term = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[999],
                filter_rounds=2,
                reached_stop=True,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[2, 3],
                carry_preds=[3, 4],
                filter_rounds=2,
                reached_stop=False,
            ),
        ]
        st_mix_act = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[999],
                filter_rounds=2,
                reached_stop=False,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[2, 3],
                carry_preds=[3, 4],
                filter_rounds=2,
                reached_stop=False,
            ),
        ]
        self.assertTrue(
            ctrl_term.should_use_zero_draft_audit(
                st_mix_term,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
            )
        )
        self.assertFalse(
            ctrl_term.should_use_zero_draft_audit(
                st_mix_act,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
            )
        )

        # R14 P2-7: ema_lookahead_gain measures excess over carry_len + 1 on genuine
        # full-carry passes and excludes carry rollbacks / hedge recoveries.
        ctrl_la = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for _ in range(20):
            ctrl_la.update(
                rounds_run=1,
                filter_phase_ms=8.0,
                tip_draft_ms=2.0,
                audit_width=12,
                audit_ms=16.0,
                carry_lens=[2],
                accept_lens=[4],
                carry_hits=[2],
                used_zero_draft_audit=False,
            )
        self.assertAlmostEqual(ctrl_la.ema_lookahead_gain, 1.0, places=2)
        la_before_hedge = ctrl_la.ema_lookahead_gain
        for _ in range(20):
            ctrl_la.update(
                rounds_run=1,
                filter_phase_ms=8.0,
                tip_draft_ms=2.0,
                audit_width=12,
                audit_ms=16.0,
                carry_lens=[2],
                accept_lens=[4],
                carry_hits=[1],
                hedge_hit_flags=[True],
                used_zero_draft_audit=False,
            )
        self.assertEqual(ctrl_la.ema_lookahead_gain, la_before_hedge)

        # R14 P2-8: Eager nonstandard direct widths (e.g., W7) record observations for
        # the executed width itself alongside smaller buckets.
        ctrl_w7 = BiSpecOnlineController(draft_width=7, max_audit_width=16)
        ctrl_w7.observe_direct_chain_accept_lens(
            audit_width=7, accept_lens=[1], buckets=(4, 8, 12, 16)
        )
        self.assertEqual(ctrl_w7.estimate_direct_tau(7), 1.0)
        ctrl_w7_idx = BiSpecOnlineController(draft_width=7, max_audit_width=16)
        ctrl_w7_idx.observe_direct_accept_indices(
            audit_width=7, accept_indices_rows=[[0]], buckets=(4, 8, 12, 16)
        )
        self.assertEqual(ctrl_w7_idx.estimate_direct_tau(7), 1.0)

        # R14 P2-9: Periodic full-width exploration is consumed once per checkpoint,
        # skipped for exhausted output budgets, and skipped on stochastic directs.
        ctrl_exp = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        for _ in range(12):
            ctrl_exp.observe_direct_chain_accept_lens(
                audit_width=8, accept_lens=[1], buckets=(4, 8, 12, 16)
            )
        self.assertEqual(
            ctrl_exp.select_direct_verify_width(
                batch_size=1, min_rem_budget=1, buckets=(4, 8)
            ),
            4,
        )
        self.assertEqual(
            ctrl_exp.select_direct_verify_width(
                batch_size=1, min_rem_budget=32, buckets=(4, 8), allow_explore=False
            ),
            4,
        )
        self.assertEqual(
            ctrl_exp.select_direct_verify_width(
                batch_size=1, min_rem_budget=32, buckets=(4, 8), allow_explore=True
            ),
            8,
        )
        for _ in range(3):
            self.assertEqual(
                ctrl_exp.select_direct_verify_width(
                    batch_size=1, min_rem_budget=32, buckets=(4, 8), allow_explore=True
                ),
                4,
            )

        # R13 P2-5, R14 P2-2, & R14 P2-3: Exercise event classification directly through
        # BiSpecWorkerV2.on_verify_complete_cpu: forced greedy-tree and custom 0-round
        # direct events never contaminate _direct_obs, while genuine discretionary direct
        # chain bypasses advance _direct_obs and trigger analytical recovery probes.
        class _CallbackWorkerHarness(BiSpecWorkerV2):
            def __init__(self, ctrl: BiSpecOnlineController, buckets: tuple[int, ...]):
                self.adaptive_controller = None
                self._ema_recent_acc_len = 3.0
                self._pending_step_events = []
                self._pending_sched_gap_events = []
                self._pending_cruise_events = []
                self._ready_step_telemetry = []
                self._pending_suffix_reqs_queue = []
                self._online_controller = ctrl
                self.active_audit_buckets = buckets
                self.audit_bucket_runners = {}
                self._lookahead_rules_by_bs = {}
                self.speculative_num_draft_tokens = ctrl.draft_width
                self.speculative_num_steps = ctrl.draft_steps
                self.max_audit_width = ctrl.max_audit_width
                self.topk = 1
                self.filter_draft_width = ctrl.draft_width
                self.filter_alt_entry = None
                self._calibrated_base_audit_ms = {}

        ctrl_dobs = BiSpecOnlineController(draft_width=8, max_audit_width=16)
        ctrl_dobs._filter_obs = 1
        ctrl_dobs.ema_filter_step_ms = 80.0
        cb_worker = _CallbackWorkerHarness(ctrl_dobs, (4, 8, 12, 16))
        forced_gt_kind = _classify_greedy_tree_step_kind(
            rounds_run=0, observe_rule_latency=False
        )
        self.assertEqual(forced_gt_kind, "forced_direct")
        self.assertEqual(
            _classify_greedy_tree_step_kind(rounds_run=0, observe_rule_latency=True),
            "direct",
        )
        self.assertEqual(
            _classify_greedy_tree_step_kind(rounds_run=1, observe_rule_latency=False),
            "cruise_splice",
        )
        cb_worker._pending_step_events.extend(
            [
                _StepTelemetryEvent(
                    step_kind=forced_gt_kind,
                    batch_size=1,
                    width=8,
                    observe_rule_latency=False,
                ),
                _StepTelemetryEvent(
                    step_kind="direct",
                    batch_size=1,
                    width=8,
                    observe_rule_latency=False,
                    observe_direct_chain_tau=False,
                ),
                _StepTelemetryEvent(
                    step_kind=_classify_direct_chain_bypass_step_kind(
                        forced_short_direct=False
                    ),
                    batch_size=1,
                    width=8,
                    observe_rule_latency=False,
                    observe_direct_chain_tau=True,
                ),
            ]
        )
        cb_worker.on_verify_complete_cpu([0], batch_size=1)
        self.assertEqual(ctrl_dobs._direct_obs, 0)
        cb_worker.on_verify_complete_cpu([0], batch_size=1)
        self.assertEqual(ctrl_dobs._direct_obs, 0)
        cb_worker.on_verify_complete_cpu([3], batch_size=1)
        self.assertEqual(ctrl_dobs._direct_obs, 1)
        self.assertEqual(ctrl_dobs.estimate_direct_tau(8), 4.0)
        probed_analytical = False
        for _ in range(20):
            if not ctrl_dobs.should_bypass_filtering(
                batch_size=1, min_rem_budget=32, buckets=(4, 8, 12, 16)
            ):
                probed_analytical = True
                self.assertTrue(ctrl_dobs.last_decision_was_probe)
                break
        self.assertTrue(probed_analytical)

        # R13 P2-6: Zero-round immediate stochastic_direct custom audits update direct
        # step and direct width counters alongside width histogram.
        st_direct_stub = SimpleNamespace(
            _metric_cycles=0,
            _metric_filter_rounds=0,
            _metric_carry_proposed=0,
            _metric_hedge_hits=0,
            _metric_direct_steps=0,
            _metric_direct_width_sum=0,
            _metric_suffix_fast_hits=0,
            _metric_suffix_piggyback_hits=0,
            _metric_suffix_spliced=0,
            _metric_audit_width_hist={4: 1},
            _lookahead_rules_by_bs={},
            _metric_cr_n=0,
            _metric_au_n=0,
            _metric_cruise_w_counts={},
            _metric_cruise_cg_hit=0,
            _metric_cruise_cg_miss=0,
            _metric_cr_d_ms=0.0,
            _metric_cr_v_ms=0.0,
            _metric_cr_e_ms=0.0,
            _metric_au_d_ms=0.0,
            _metric_au_v_ms=0.0,
            _metric_au_e_ms=0.0,
        )
        _record_custom_audit_metrics(
            st_direct_stub,
            bs=1,
            rounds_run=0,
            chain_lens=[0],
            hedge_hits_batch=0,
            audit_width=4,
        )
        st_log = BiSpecWorkerV2.spec_metrics_log_suffix(st_direct_stub)
        self.assertIn("direct/suffix(fast/piggy/splice): 1/0/0/0", st_log)
        self.assertIn("mean direct W*: 4.00", st_log)
        self.assertIn("width hist: {4: 1}", st_log)

        # R15 B15-1..B15-6 & R14 P2-1 qualification regressions:
        # B15-1: Per-width hedge eligibility disarms 1-carry hedge on W4 zero-draft
        # (4 - 1 = 3 < 4), reversing immediate audit choice to W12 tip-draft.
        bks_full = (4, 8, 12, 16, 20, 24, 28, 32, 48)
        ctrl_b15_1 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        st_b15_1 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1],
                carry_preds=[999],
                filter_rounds=1,
                reached_stop=True,
                min_margin=1.0,
                weakest_pos=0,
                hedge_token=42,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[2, 3],
                carry_preds=[3, 4],
                filter_rounds=1,
                reached_stop=False,
            ),
        ]
        use_zd_b1, _rate_b1, w_b1 = ctrl_b15_1._price_immediate_carry_audit(
            st_b15_1,
            triggered_by_quorum=False,
            elapsed_filter_ms=10.0,
            buckets=bks_full,
            enable_hedge=True,
        )
        self.assertFalse(use_zd_b1)
        self.assertEqual(w_b1, 12)
        self.assertEqual(
            ctrl_b15_1._executable_hedge_slots(
                st_b15_1[0], audit_width=4, enable_hedge=True, zero_draft=True
            ),
            0,
        )
        self.assertEqual(
            ctrl_b15_1._executable_hedge_slots(
                st_b15_1[0], audit_width=12, enable_hedge=True, zero_draft=False
            ),
            1,
        )

        # B15-2: Projected tip width combines carry + lookahead + hedge per request
        # before taking max (carries [3, 4] -> W16, not W20, continuing at 6ms),
        # mirrors the 2-token hedge reservation in next-round tip slots, and aggregates
        # projected zero-draft width per request rather than across peers.
        ctrl_b15_2 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        st_b15_2 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3],
                carry_preds=[2, 3, 4],
                filter_rounds=1,
                min_margin=1.0,
                weakest_pos=0,
                hedge_token=42,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4],
                carry_preds=[2, 3, 4, 5],
                filter_rounds=1,
            ),
        ]
        self.assertFalse(
            ctrl_b15_2.should_stop_cruising_for_throughput(
                st_b15_2,
                elapsed_filter_ms=6.0,
                buckets=bks_full,
                enable_hedge=True,
            )
        )
        ctrl_b15_2_h2 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        ctrl_b15_2_h2.ema_lookahead_gain = 4.0
        st_b15_2_h2 = RequestFilterState(
            committed_seq_len=16,
            is_greedy=True,
            carry_tokens=[1, 2, 3],
            carry_preds=[2, 3, 4],
            filter_rounds=1,
            min_margin=1.0,
            weakest_pos=0,
            hedge_token=42,
            hedge_next_token=43,
        )
        st_b15_2_h1 = RequestFilterState(
            committed_seq_len=16,
            is_greedy=True,
            carry_tokens=[1, 2, 3],
            carry_preds=[2, 3, 4],
            filter_rounds=1,
            min_margin=1.0,
            weakest_pos=0,
            hedge_token=42,
            hedge_next_token=-1,
        )
        self.assertTrue(
            ctrl_b15_2_h2.should_stop_cruising_for_throughput(
                [st_b15_2_h2],
                elapsed_filter_ms=15.0,
                buckets=(4, 8, 12),
                enable_hedge=True,
                next_walk_caps=[3],
            )
        )
        self.assertFalse(
            ctrl_b15_2_h2.should_stop_cruising_for_throughput(
                [st_b15_2_h1],
                elapsed_filter_ms=15.0,
                buckets=(4, 8, 12),
                enable_hedge=True,
                next_walk_caps=[3],
            )
        )
        ctrl_b15_2_zd = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        ctrl_b15_2_zd.ema_filter_gain = 4.0
        ctrl_b15_2_zd.ema_tip_draft_ms = 25.0
        ctrl_b15_2_zd.ema_filter_step_ms = 25.0
        st_b15_2_zd = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
                min_margin=1.0,
                weakest_pos=0,
                hedge_token=42,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
            ),
        ]
        # Per-request next_need_zd: req0 5+2+1=8, req1 6+2+0=8 -> W8 (continues=False);
        # swapping walk caps yields req0 6+2+1=9 -> W12 (stops=True).
        self.assertFalse(
            ctrl_b15_2_zd.should_stop_cruising_for_throughput(
                st_b15_2_zd,
                elapsed_filter_ms=6.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=True,
                next_walk_caps=[3, 4],
            )
        )
        self.assertTrue(
            ctrl_b15_2_zd.should_stop_cruising_for_throughput(
                st_b15_2_zd,
                elapsed_filter_ms=6.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=True,
                next_walk_caps=[4, 3],
            )
        )

        # B15-3: Projected entirely-terminal batches exclude unavailable tip-draft
        # across both next-round stopping and analytical bypass independently of B15-4.
        ctrl_b15_3 = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        ctrl_b15_3.ema_carry_survival = 0.45
        st_b15_3 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[2],
                filter_rounds=1,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[3],
                carry_preds=[4],
                filter_rounds=1,
            ),
        ]
        self.assertTrue(
            ctrl_b15_3.should_stop_cruising_for_throughput(
                st_b15_3,
                elapsed_filter_ms=20.0,
                buckets=bks_w16,
                enable_hedge=False,
                remaining_token_budgets=[2, 2],
                next_walk_caps=[2, 2],
            )
        )
        ctrl_b15_3_next = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        ctrl_b15_3_next.ema_tip_draft_ms = 0.05
        ctrl_b15_3_next.ema_draft_extend_ms = 0.05
        ctrl_b15_3_next.ema_filter_step_ms = 0.7
        ctrl_b15_3_next._observed_bucket_ms[(2, 4)] = 15.0
        ctrl_b15_3_next._observed_bucket_ms[(2, 8)] = 35.0
        ctrl_b15_3_next._observed_bucket_ms[(2, 12)] = 1.0
        st_b15_3_next = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[2],
                filter_rounds=2,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[3],
                carry_preds=[4],
                filter_rounds=2,
            ),
        ]
        self.assertTrue(
            ctrl_b15_3_next.should_stop_cruising_for_throughput(
                st_b15_3_next,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
                remaining_token_budgets=[3, 3],
                next_walk_caps=[2, 2],
            )
        )
        self.assertFalse(
            ctrl_b15_3_next.should_stop_cruising_for_throughput(
                st_b15_3_next,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
                remaining_token_budgets=[4, 4],
                next_walk_caps=[2, 2],
            )
        )
        ctrl_b15_3_ana = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        ctrl_b15_3_ana._filter_obs = 1
        ctrl_b15_3_ana.ema_filter_gain = 4.0
        ctrl_b15_3_ana.ema_tip_draft_ms = 0.1
        ctrl_b15_3_ana.ema_draft_extend_ms = 0.1
        ctrl_b15_3_ana._observed_bucket_ms[(1, 8)] = 40.0
        ctrl_b15_3_ana._observed_bucket_ms[(1, 16)] = 5.0
        ctrl_b15_3_ana.ema_direct_tau_by_width[8] = 3.8
        ctrl_b15_3_ana._observed_direct_widths.add(8)
        self.assertTrue(
            ctrl_b15_3_ana.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=5,
                buckets=(4, 8, 12, 16),
                max_filter_steps=1,
                max_chain_tokens=4,
            )
        )
        ctrl_b15_3_ana._analytical_probe_step = 0
        self.assertFalse(
            ctrl_b15_3_ana.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=6,
                buckets=(4, 8, 12, 16),
                max_filter_steps=1,
                max_chain_tokens=4,
            )
        )

        # B15-4: Mixed remaining budgets bound additional lookahead by max(0, rem_after - 1)
        # BEFORE survival across immediate, projected next-round, and analytical pricing.
        ctrl_b15_4 = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        st_b15_4 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4],
                carry_preds=[2, 3, 4, 5],
                filter_rounds=2,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[6, 7, 8, 9],
                carry_preds=[7, 8, 9, 10],
                filter_rounds=2,
            ),
        ]
        self.assertTrue(
            ctrl_b15_4.should_use_zero_draft_audit(
                st_b15_4,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w16,
                enable_hedge=False,
                remaining_token_budgets=[1, 20],
            )
        )
        self.assertFalse(
            ctrl_b15_4.should_use_zero_draft_audit(
                st_b15_4,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w16,
                enable_hedge=False,
                remaining_token_budgets=[20, 20],
            )
        )
        ctrl_b15_4_proj = BiSpecOnlineController(draft_width=8, max_audit_width=32)
        ctrl_b15_4_proj.ema_filter_step_ms = 14.0
        self.assertTrue(
            ctrl_b15_4_proj.should_stop_cruising_for_throughput(
                st_b15_3_next,
                elapsed_filter_ms=4.0,
                buckets=bks_w16,
                enable_hedge=False,
                remaining_token_budgets=[4, 20],
                next_walk_caps=[3, 3],
            )
        )
        self.assertFalse(
            ctrl_b15_4_proj.should_stop_cruising_for_throughput(
                st_b15_3_next,
                elapsed_filter_ms=4.0,
                buckets=bks_w16,
                enable_hedge=False,
                remaining_token_budgets=[20, 20],
                next_walk_caps=[3, 3],
            )
        )
        ctrl_b15_4_ana = BiSpecOnlineController(draft_width=16, max_audit_width=48)
        ctrl_b15_4_ana._filter_obs = 1
        ctrl_b15_4_ana.ema_filter_gain = 4.0
        ctrl_b15_4_ana.ema_lookahead_gain = 2.4
        ctrl_b15_4_ana.ema_direct_tau_by_width[16] = 4.2
        ctrl_b15_4_ana._observed_direct_widths.add(16)
        self.assertTrue(
            ctrl_b15_4_ana.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=5,
                remaining_token_budgets=[5, 32],
                buckets=bks_full,
                max_filter_steps=1,
                max_chain_tokens=4,
            )
        )
        ctrl_b15_4_ana._analytical_probe_step = 0
        self.assertFalse(
            ctrl_b15_4_ana.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=8,
                remaining_token_budgets=[8, 32],
                buckets=bks_full,
                max_filter_steps=1,
                max_chain_tokens=4,
            )
        )

        # B15-5: Branching tree (steps=1, topk=2, draft_width=3) caps tip lookahead at
        # draft_steps=1 across immediate, projected next-round, and analytical pricing.
        ctrl_b15_5_d1 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=1
        )
        ctrl_b15_5_d2 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=2
        )
        st_b15_5 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1],
                carry_preds=[2],
                filter_rounds=1,
            )
        ]
        self.assertFalse(
            ctrl_b15_5_d1.should_stop_cruising_for_throughput(
                st_b15_5,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
                next_walk_caps=[2],
            )
        )
        self.assertTrue(
            ctrl_b15_5_d2.should_stop_cruising_for_throughput(
                st_b15_5,
                elapsed_filter_ms=10.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=False,
                next_walk_caps=[2],
            )
        )
        # Projected depth isolation: immediate selects W4 zero-draft for both d1 & d2,
        # while next-round W8 tip-draft flips stopping on draft_steps=1 vs 2.
        ctrl_b15_5_p1 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=1
        )
        ctrl_b15_5_p2 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=2
        )
        for c_proj in (ctrl_b15_5_p1, ctrl_b15_5_p2):
            c_proj.ema_tip_draft_ms = 2.0
            c_proj.ema_draft_extend_ms = 0.5
            c_proj.ema_lookahead_gain = 2.0
            c_proj.ema_carry_survival = 0.95
            c_proj.ema_filter_gain = 2.0
            c_proj.ema_filter_step_ms = 6.0
            c_proj._observed_bucket_ms[(1, 4)] = 6.0
            c_proj._observed_bucket_ms[(1, 8)] = 16.0
        st_b15_5_p = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
            )
        ]
        self.assertTrue(
            ctrl_b15_5_p1._price_immediate_carry_audit(
                st_b15_5_p,
                triggered_by_quorum=False,
                elapsed_filter_ms=5.0,
                buckets=(4, 8),
                enable_hedge=False,
            )[0]
        )
        self.assertTrue(
            ctrl_b15_5_p1.should_stop_cruising_for_throughput(
                st_b15_5_p,
                elapsed_filter_ms=5.0,
                buckets=(4, 8),
                enable_hedge=False,
                next_walk_caps=[2],
            )
        )
        self.assertFalse(
            ctrl_b15_5_p2.should_stop_cruising_for_throughput(
                st_b15_5_p,
                elapsed_filter_ms=5.0,
                buckets=(4, 8),
                enable_hedge=False,
                next_walk_caps=[2],
            )
        )
        # Analytical depth isolation: identical direct tau & gain=2.0, only Plan B depth flips.
        ctrl_b15_5_a1 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=1
        )
        ctrl_b15_5_a2 = BiSpecOnlineController(
            draft_width=3, max_audit_width=16, draft_steps=2
        )
        for c_ana in (ctrl_b15_5_a1, ctrl_b15_5_a2):
            c_ana._filter_obs = 1
            c_ana.ema_filter_gain = 2.0
            c_ana.ema_filter_step_ms = 6.0
            c_ana.ema_direct_tau_by_width[3] = 2.0
            c_ana._observed_direct_widths.add(3)
        self.assertTrue(
            ctrl_b15_5_a1.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=(4, 8, 12, 16),
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )
        self.assertFalse(
            ctrl_b15_5_a2.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=32,
                buckets=(4, 8, 12, 16),
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )

        # B15-6: Cold-start direct prior and analytical per-round carry gain clamp to
        # executable small-chain limits (W2 steps=1: BS=8 cruises, BS=6 bypasses).
        ctrl_b15_6 = BiSpecOnlineController(
            draft_width=2, max_audit_width=40, draft_steps=1
        )
        ctrl_b15_6._filter_obs = 1
        self.assertEqual(ctrl_b15_6.estimate_direct_tau(2), 2.0)
        self.assertFalse(
            ctrl_b15_6.should_bypass_filtering(
                batch_size=8,
                min_rem_budget=5,
                buckets=bks_full,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )
        ctrl_b15_6._analytical_probe_step = 0
        self.assertTrue(
            ctrl_b15_6.should_bypass_filtering(
                batch_size=6,
                min_rem_budget=5,
                buckets=bks_full,
                max_filter_steps=1,
                max_chain_tokens=36,
            )
        )

        # R14 P2-1 qualification: omitting zero_draft_suffix_lens on a multi-request
        # batch never synthesizes suffix credit across peers from a scalar preference.
        self.assertFalse(
            ctrl_het_suf.should_use_zero_draft_audit(
                st_het_suf,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w16,
                enable_hedge=False,
                zero_draft_prefer_lookahead=5,
            )
        )

        # R16 B16-1..B16-4 regressions:
        # B16-1: Analytical bypass separates physical carry width (6.4 -> W12, not W8)
        # from credited carry yield (rem - 1 = 6) and terminates once a round exhausts budget.
        ctrl_b16_1 = BiSpecOnlineController(
            draft_width=12, max_audit_width=48, draft_steps=11
        )
        ctrl_b16_1._filter_obs = 1
        ctrl_b16_1.ema_direct_tau_by_width[12] = 4.15
        ctrl_b16_1._observed_direct_widths.add(12)
        self.assertTrue(
            ctrl_b16_1.should_bypass_filtering(
                batch_size=3,
                min_rem_budget=7,
                remaining_token_budgets=[7, 7, 7],
                buckets=bks_full,
                max_filter_steps=2,
                max_chain_tokens=36,
            )
        )
        ctrl_b16_1_term = BiSpecOnlineController(
            draft_width=12, max_audit_width=48, draft_steps=11
        )
        ctrl_b16_1_term._filter_obs = 1
        ctrl_b16_1_term.ema_filter_gain = 5.0
        ctrl_b16_1_term.ema_direct_tau_by_width[12] = 4.0
        ctrl_b16_1_term._observed_direct_widths.add(12)
        self.assertTrue(
            ctrl_b16_1_term.should_bypass_filtering(
                batch_size=2,
                min_rem_budget=5,
                remaining_token_budgets=[5, 32],
                buckets=bks_full,
                max_filter_steps=2,
                max_chain_tokens=36,
            )
        )

        # B16-2: Terminal hedge recovery bounds extension by max(0, budget_cap - weakest - 1)
        # before survival weighting (5 EOS carries, weakest_pos=4, budget_cap=5 -> 4.095100),
        # reversing mixed-batch audit selection from W16 tip-draft to W8 zero-draft.
        ctrl_b16_2 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        self.assertAlmostEqual(
            ctrl_b16_2._estimate_terminal_row_yield(
                carry_len=5, surv=0.90, h_slots=1, weakest_pos=4, budget_cap=5.0
            ),
            4.095100,
            places=6,
        )
        ctrl_b16_2.ema_lookahead_gain = 2.3
        st_b16_2 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 999],
                filter_rounds=2,
                reached_stop=True,
                min_margin=1.0,
                weakest_pos=4,
                hedge_token=42,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 6],
                filter_rounds=2,
                reached_stop=False,
            ),
        ]
        self.assertTrue(
            ctrl_b16_2.should_use_zero_draft_audit(
                st_b16_2,
                triggered_by_quorum=False,
                elapsed_filter_ms=30.0,
                buckets=bks_full,
                enable_hedge=True,
                remaining_token_budgets=[0, 20],
            )
        )
        self.assertFalse(
            ctrl_b16_2.should_use_zero_draft_audit(
                st_b16_2,
                triggered_by_quorum=False,
                elapsed_filter_ms=30.0,
                buckets=bks_full,
                enable_hedge=True,
                remaining_token_budgets=[2, 20],
            )
        )

        # B16-3: BiSpecLookaheadRule.choose() credits zero fresh neural lookahead to
        # EOS-terminated carries (selects W4 when reached_stop=[True] vs W5 when False).
        rule_b16_3 = BiSpecLookaheadRule(
            sizes=(4, 5),
            fresh=2,
            proposal=5,
            base_audit_ms={4: 10.0, 5: 10.8},
            base_trial_ms=5.0,
            draft_steps=4,
        )
        mass_b16_3 = [[0.0, 0.90, 1.70, 2.40, 3.00]]
        self.assertEqual(
            rule_b16_3.choose(
                [1],
                [5.0],
                must_verify=True,
                precomputed_mass=mass_b16_3,
                rem_budgets=[32],
                reached_stop=[True],
            ),
            4,
        )
        self.assertAlmostEqual(rule_b16_3.price, 5.5 / 10.5, places=6)
        self.assertEqual(
            rule_b16_3.choose(
                [1],
                [5.0],
                must_verify=True,
                precomputed_mass=mass_b16_3,
                rem_budgets=[32],
                reached_stop=[False],
            ),
            5,
        )
        rule_b16_3_uncal = BiSpecLookaheadRule(
            sizes=(4, 8, 12, 16), fresh=2, proposal=8
        )
        self.assertEqual(
            rule_b16_3_uncal.choose(
                [1],
                [5.0],
                must_verify=False,
                precomputed_mass=mass_b16_3,
                rem_budgets=[32],
                reached_stop=[True],
            ),
            4,
        )

        # B16-4: Calibrated acceptance mass in BiSpecLookaheadRule and
        # select_optimal_direct_width independently enforces both executable depth
        # and available candidate-slot bounds.
        rule_b16_4_d1 = BiSpecLookaheadRule(
            sizes=(4, 5),
            fresh=2,
            proposal=5,
            base_audit_ms={4: 10.0, 5: 10.3},
            base_trial_ms=5.0,
            draft_steps=1,
        )
        rule_b16_4_d4 = BiSpecLookaheadRule(
            sizes=(4, 5),
            fresh=2,
            proposal=5,
            base_audit_ms={4: 10.0, 5: 10.3},
            base_trial_ms=5.0,
            draft_steps=4,
        )
        mass_b16_4 = [[0.0, 0.50, 0.80, 0.93, 0.99]]
        self.assertEqual(
            rule_b16_4_d1.choose(
                [0],
                [5.0],
                must_verify=True,
                precomputed_mass=mass_b16_4,
                yield_scales=[1.10],
            ),
            4,
        )
        self.assertEqual(
            rule_b16_4_d4.choose(
                [0],
                [5.0],
                must_verify=True,
                precomputed_mass=mass_b16_4,
                yield_scales=[1.10],
            ),
            5,
        )
        rule_b16_4_slot = BiSpecLookaheadRule(
            sizes=(4, 8),
            fresh=2,
            proposal=8,
            base_audit_ms={4: 10.0, 8: 10.4},
            base_trial_ms=5.0,
            draft_steps=10,
        )
        mass_b16_4_slot = [[0.0, 0.9, 1.8, 2.7, 2.7, 2.7, 2.7, 2.7]]
        self.assertEqual(
            rule_b16_4_slot.choose(
                [0],
                [5.0],
                must_verify=True,
                precomputed_mass=mass_b16_4_slot,
                yield_scales=[1.25],
            ),
            8,
        )
        ctrl_b16_4_opt = BiSpecOnlineController(
            draft_width=8, max_audit_width=16, draft_steps=7
        )
        ctrl_b16_4_opt.draft_alpha = 1.8
        w_b16_4_opt, _r_opt, _ = ctrl_b16_4_opt.select_optimal_direct_width(
            [0.95, 0.95, 0.95, 0.0, 0.0, 0.0, 0.0],
            batch_size=1,
            min_rem_budget=32,
            buckets=(4, 8),
        )
        self.assertEqual(w_b16_4_opt, 8)
        _w4, r_b16_4_w4, _ = ctrl_b16_4_opt.select_optimal_direct_width(
            [0.95, 0.95, 0.95, 0.0, 0.0, 0.0, 0.0],
            batch_size=1,
            min_rem_budget=32,
            buckets=(4,),
        )
        denom_b16_4 = (
            ctrl_b16_4_opt.ema_tip_draft_ms
            + ctrl_b16_4_opt.estimate_audit_ms(4, batch_size=1)
            + ctrl_b16_4_opt.ema_draft_extend_ms
            + 0.08
        )
        self.assertAlmostEqual(r_b16_4_w4 * denom_b16_4, 4.0, places=5)
        ctrl_b16_4_dep = BiSpecOnlineController(
            draft_width=8, max_audit_width=16, draft_steps=2
        )
        ctrl_b16_4_dep.draft_alpha = 1.0
        _w4d, r_b16_4_d2, _ = ctrl_b16_4_dep.select_optimal_direct_width(
            [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95],
            batch_size=1,
            min_rem_budget=32,
            buckets=(4,),
        )
        self.assertAlmostEqual(r_b16_4_d2 * denom_b16_4, 3.0, places=5)

        # R17 B17-1 & B17-2 regressions:
        # B17-1: Analytical bypass terminates round enumeration once all_terminal holds
        # (prevents projecting an unavailable 2nd filter round when rem_after <= 1).
        ctrl_b17_1 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        ctrl_b17_1.update(
            rounds_run=1,
            filter_phase_ms=3.0,
            tip_draft_ms=2.0,
            audit_width=8,
            audit_ms=60.0,
            carry_lens=[6],
            accept_lens=[7],
            carry_hits=[6],
            used_zero_draft_audit=True,
            batch_size=1,
        )
        self.assertTrue(
            ctrl_b17_1.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=7,
                buckets=bks_full,
                max_filter_steps=1,
            )
        )
        ctrl_b17_1._analytical_probe_step = 0
        self.assertTrue(
            ctrl_b17_1.should_bypass_filtering(
                batch_size=1,
                min_rem_budget=7,
                buckets=bks_full,
                max_filter_steps=2,
            )
        )

        # B17-2: Request-local stop tokens and remaining budgets suppress inexecutable
        # hedge branches (and 2nd hedge slots) before width selection and yield pricing.
        from sglang.srt.speculative.bispec_worker import _sanitize_hedge_tokens

        self.assertEqual(_sanitize_hedge_tokens(999, 43, {999}), (-1, -1))
        self.assertEqual(_sanitize_hedge_tokens(42, 999, {999}), (42, -1))
        self.assertEqual(_sanitize_hedge_tokens(42, 43, {999}), (42, 43))
        st_b17_2 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 999],
                filter_rounds=2,
                reached_stop=True,
                min_margin=1.0,
                weakest_pos=3,
                hedge_token=999,
            ),
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=False,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 6],
                filter_rounds=2,
                reached_stop=False,
            ),
        ]
        use_zd_s, _r_s, w_s = ctrl_b16_2._price_immediate_carry_audit(
            st_b17_2,
            triggered_by_quorum=False,
            elapsed_filter_ms=30.0,
            buckets=bks_full,
            enable_hedge=True,
            remaining_token_budgets=[2, 20],
            stop_token_sets=[{999}, set()],
        )
        use_zd_o, _r_o, w_o = ctrl_b16_2._price_immediate_carry_audit(
            st_b17_2,
            triggered_by_quorum=False,
            elapsed_filter_ms=30.0,
            buckets=bks_full,
            enable_hedge=True,
            remaining_token_budgets=[2, 20],
            stop_token_sets=[set(), set()],
        )
        self.assertEqual((use_zd_s, w_s), (True, 8))
        self.assertEqual((use_zd_o, w_o), (False, 16))
        st_b17_6c = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3, 4, 5, 6],
                carry_preds=[2, 3, 4, 5, 6, 7],
                filter_rounds=2,
                reached_stop=False,
                min_margin=1.0,
                weakest_pos=5,
                hedge_token=42,
            )
        ]
        self.assertFalse(
            should_arm_hedge(
                st_b17_6c[0],
                enable_hedge=True,
                audit_capacity=48,
                max_new_tokens_remaining=6,
            )
        )
        self.assertEqual(
            ctrl_b16_2._price_immediate_carry_audit(
                st_b17_6c,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_full,
                enable_hedge=True,
                remaining_token_budgets=[0],
            )[2],
            8,
        )
        self.assertEqual(
            ctrl_b16_2._price_immediate_carry_audit(
                st_b17_6c,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_full,
                enable_hedge=True,
                remaining_token_budgets=[1],
            )[2],
            12,
        )
        st_b17_h2 = RequestFilterState(
            committed_seq_len=16,
            is_greedy=True,
            carry_tokens=[1, 2, 3],
            carry_preds=[2, 3, 4],
            filter_rounds=2,
            min_margin=1.0,
            weakest_pos=1,
            hedge_token=42,
            hedge_next_token=999,
        )
        self.assertEqual(
            ctrl_b16_2._executable_hedge_slots(
                st_b17_h2,
                audit_width=12,
                enable_hedge=True,
                zero_draft=True,
                budget_cap=10.0,
                stop_token_ids={999},
            ),
            1,
        )
        self.assertEqual(
            ctrl_b16_2._executable_hedge_slots(
                st_b17_h2,
                audit_width=12,
                enable_hedge=True,
                zero_draft=True,
                budget_cap=10.0,
                stop_token_ids=set(),
            ),
            2,
        )
        self.assertEqual(
            ctrl_b16_2._executable_hedge_slots(
                st_b17_h2,
                audit_width=12,
                enable_hedge=True,
                zero_draft=True,
                budget_cap=3.0,
                stop_token_ids=set(),
            ),
            1,
        )

        # R18 B18-1..B18-3 regressions:
        # B18-1: Suffix sanitization truncates strictly BEFORE any active request-local
        # stop token across mining, fast-path eligibility, carry lookup, and pricing.
        from sglang.srt.speculative.bispec_coalesced_verifier import (
            zero_draft_prefer_lookahead_per_request,
        )
        from sglang.srt.speculative.bispec_worker import (
            _lookup_carry_suffix_fast,
            _mine_coalesced_suffix_continuations,
            lookup_request_bound_suffix,
            sanitize_suffix_continuation,
        )

        self.assertEqual(
            sanitize_suffix_continuation([99, 100, 101], 1000, stop_token_ids={99}), []
        )
        self.assertEqual(
            sanitize_suffix_continuation([10, 20, 99, 100], 1000, stop_token_ids={99}),
            [10, 20],
        )
        self.assertEqual(
            sanitize_suffix_continuation([99, 100, 101], 1000, stop_token_ids=set()),
            [99, 100, 101],
        )
        pat_b18 = [11, 12, 13, 14, 15, 16]
        hist_b18 = pat_b18 + [99, 201, 202, 203, 204, 205, 206, 207, 301, 302] + pat_b18
        req_b18_s = SimpleNamespace(
            origin_input_ids=hist_b18[:16],
            output_ids=hist_b18[16:-6],
            sampling_params=SimpleNamespace(ignore_eos=False),
            get_stop_token_ids=lambda: {99},
        )
        st_b18_s = RequestFilterState(
            committed_seq_len=len(hist_b18) - 6,
            is_greedy=True,
            carry_tokens=pat_b18,
            carry_preds=pat_b18,
            filter_rounds=2,
        )
        conts_b18_stop, mlens_b18_stop = _mine_coalesced_suffix_continuations(
            [req_b18_s],
            [st_b18_s],
            [18],
            max_audit_width=48,
            vocab_size=1000,
            all_greedy=True,
            stop_sets=[{99}],
        )
        conts_b18_open, mlens_b18_open = _mine_coalesced_suffix_continuations(
            [req_b18_s],
            [st_b18_s],
            [18],
            max_audit_width=48,
            vocab_size=1000,
            all_greedy=True,
            stop_sets=[set()],
        )
        self.assertEqual((conts_b18_stop, mlens_b18_stop), ([None], [0]))
        self.assertIsNotNone(conts_b18_open[0])
        self.assertGreaterEqual(len(conts_b18_open[0] or ()), 8)
        ctrl_b18_1 = BiSpecOnlineController(draft_width=8, max_audit_width=48)
        self.assertEqual(
            ctrl_b18_1._price_immediate_carry_audit(
                [st_b18_s],
                triggered_by_quorum=True,
                elapsed_filter_ms=10.0,
                buckets=bks_full,
                enable_hedge=False,
                zero_draft_suffix_lens=[
                    len(c) if c is not None else 0 for c in conts_b18_stop
                ],
                remaining_token_budgets=[12],
            )[2],
            8,
        )
        self.assertEqual(
            ctrl_b18_1._price_immediate_carry_audit(
                [st_b18_s],
                triggered_by_quorum=True,
                elapsed_filter_ms=10.0,
                buckets=bks_full,
                enable_hedge=False,
                zero_draft_suffix_lens=[
                    len(c) if c is not None else 0 for c in conts_b18_open
                ],
                remaining_token_budgets=[12],
            )[2],
            16,
        )
        req_b18_fast = SimpleNamespace(
            origin_input_ids=pat_b18
            + [101, 102, 99, 103, 104, 105, 106, 107, 301, 302],
            output_ids=pat_b18,
        )
        self.assertEqual(
            lookup_request_bound_suffix(
                req_b18_fast,
                8,
                vocab_size=1000,
                min_match=6,
                min_cont=6,
                stop_token_ids={99},
            ),
            ([], 0),
        )
        self.assertEqual(
            lookup_request_bound_suffix(
                req_b18_fast,
                8,
                vocab_size=1000,
                min_match=6,
                min_cont=6,
                stop_token_ids=set(),
            )[1],
            6,
        )
        req_b18_carry = SimpleNamespace(
            origin_input_ids=pat_b18 + [101, 102, 99, 103, 104, 105, 301, 302],
            output_ids=[303, 304],
        )
        self.assertEqual(
            _lookup_carry_suffix_fast(
                req_b18_carry,
                pat_b18,
                6,
                vocab_size=1000,
                min_match=4,
                min_cont=3,
                stop_token_ids={99},
            ),
            ([], 0),
        )
        self.assertEqual(
            _lookup_carry_suffix_fast(
                req_b18_carry,
                pat_b18,
                6,
                vocab_size=1000,
                min_match=4,
                min_cont=3,
                stop_token_ids=set(),
            )[1],
            6,
        )

        # B18-2: Heterogeneous suffix lengths size zero-draft width PER REQUEST before
        # taking batch max (Req A carry=10 suf=0 + Req B carry=2 suf=7 -> W12, not W20)
        # consistently across pricing and layout selection.
        st_b18_2 = [
            RequestFilterState(
                committed_seq_len=20,
                is_greedy=True,
                carry_tokens=list(range(10)),
                carry_preds=list(range(1, 11)),
                filter_rounds=2,
            ),
            RequestFilterState(
                committed_seq_len=20,
                is_greedy=True,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
            ),
        ]
        use_zd_b18_2, _r_b18_2, w_b18_2 = ctrl_b18_1._price_immediate_carry_audit(
            st_b18_2,
            triggered_by_quorum=True,
            elapsed_filter_ms=10.0,
            buckets=bks_full,
            enable_hedge=False,
            zero_draft_suffix_lens=[0, 7],
        )
        _, pref_la_b18_2 = zero_draft_prefer_lookahead_per_request(
            st_b18_2, suffix_lens=[0, 7]
        )
        w_layout_b18_2 = select_audit_bucket(
            st_b18_2,
            hedge_flags=[False, False],
            base_draft_tokens=8,
            max_audit_width=48,
            prefer_lookahead=2,
            prefer_lookahead_per_req=pref_la_b18_2,
            buckets=bks_full,
        )
        self.assertTrue(use_zd_b18_2)
        self.assertEqual(w_b18_2, 12)
        self.assertEqual(w_layout_b18_2, 12)

        # B18-3: Reconcile provisional hedge reservation against candidate-width capacity
        # so promoting W7 -> W8 (where 8 - 5 = 3 < 4 disarms the hedge) never widens
        # immediate layout, immediate pricing, or projected next-round pricing.
        bks_w7 = (4, 7, 8, 12, 16, 20, 24, 28, 32, 48)
        ctrl_b18_3 = BiSpecOnlineController(
            draft_width=7, max_audit_width=48, draft_steps=6
        )
        st_b18_3 = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 6],
                filter_rounds=2,
                min_margin=1.0,
                weakest_pos=2,
                hedge_token=42,
            )
        ]
        prelim_h_b18_3 = [
            should_arm_hedge(
                st_b18_3[0],
                enable_hedge=True,
                audit_capacity=48,
                max_new_tokens_remaining=6,
            )
        ]
        self.assertEqual(prelim_h_b18_3, [True])
        self.assertEqual(
            select_audit_bucket(
                st_b18_3,
                hedge_flags=prelim_h_b18_3,
                base_draft_tokens=7,
                max_audit_width=48,
                prefer_lookahead=2,
                buckets=bks_w7,
            ),
            7,
        )
        self.assertEqual(
            ctrl_b18_3._price_immediate_carry_audit(
                st_b18_3,
                triggered_by_quorum=False,
                elapsed_filter_ms=10.0,
                buckets=bks_w7,
                enable_hedge=True,
                remaining_token_budgets=[1],
            )[2],
            7,
        )
        # Projected next-round B18-3 reconciliation: identical immediate W4, while
        # next-round 5-carry projection reconciles to W7 (continues=False) vs W8 (stops=True).
        ctrl_b18_3p = BiSpecOnlineController(
            draft_width=7, max_audit_width=48, draft_steps=6
        )
        ctrl_b18_3p.ema_tip_draft_ms = 25.0
        ctrl_b18_3p.ema_filter_gain = 4.0
        ctrl_b18_3p.ema_filter_step_ms = 18.0
        ctrl_b18_3p._observed_bucket_ms[(1, 4)] = 10.0
        ctrl_b18_3p._observed_bucket_ms[(1, 7)] = 10.0
        ctrl_b18_3p._observed_bucket_ms[(1, 8)] = 35.0
        st_b18_3p = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1],
                carry_preds=[2],
                filter_rounds=2,
                min_margin=1.0,
                weakest_pos=0,
                hedge_token=42,
            )
        ]
        self.assertEqual(
            ctrl_b18_3p._price_immediate_carry_audit(
                st_b18_3p,
                triggered_by_quorum=False,
                elapsed_filter_ms=5.0,
                buckets=bks_w7,
                enable_hedge=True,
            )[2],
            4,
        )
        self.assertFalse(
            ctrl_b18_3p.should_stop_cruising_for_throughput(
                st_b18_3p,
                elapsed_filter_ms=5.0,
                buckets=bks_w7,
                enable_hedge=True,
                next_walk_caps=[4],
            )
        )
        self.assertTrue(
            ctrl_b18_3p.should_stop_cruising_for_throughput(
                st_b18_3p,
                elapsed_filter_ms=5.0,
                buckets=(4, 8, 12, 16),
                enable_hedge=True,
                next_walk_caps=[4],
            )
        )

        # R19 B19-1: Partial-capture reconciliation keeps preferred-lookahead and
        # minimum-lookahead passes separate so a discarded hedge never re-arms at W12
        # (5 + 7 + 1 = 13 > 12) across immediate layout, immediate tip pricing, and
        # projected next-round tip pricing (rejecting both oscillating W12 & unreconciled W8).
        bks_b19_partial = (4, 7, 8, 12)
        st_b19_imm = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2, 3, 4, 5],
                carry_preds=[2, 3, 4, 5, 6],
                filter_rounds=1,
                min_margin=1.0,
                weakest_pos=2,
                hedge_token=42,
            )
        ]
        self.assertEqual(
            select_audit_bucket(
                st_b19_imm,
                hedge_flags=[True],
                base_draft_tokens=7,
                max_audit_width=48,
                prefer_lookahead=12,
                buckets=bks_b19_partial,
            ),
            7,
        )
        use_zd_b19, _r_b19, w_b19 = ctrl_b18_3._price_immediate_carry_audit(
            st_b19_imm,
            triggered_by_quorum=False,
            elapsed_filter_ms=10.0,
            buckets=bks_b19_partial,
            enable_hedge=True,
            remaining_token_budgets=[10],
        )
        self.assertFalse(use_zd_b19)
        self.assertEqual(w_b19, 7)

        ctrl_b19_proj = BiSpecOnlineController(
            draft_width=7, max_audit_width=48, draft_steps=6
        )
        ctrl_b19_proj.ema_lookahead_gain = 2.0
        ctrl_b19_proj.ema_tip_draft_ms = 1.0
        ctrl_b19_proj.ema_draft_extend_ms = 0.5
        ctrl_b19_proj.ema_filter_step_ms = 12.0
        ctrl_b19_proj._observed_bucket_ms[(1, 7)] = 10.0
        ctrl_b19_proj._observed_bucket_ms[(1, 8)] = 10.0
        ctrl_b19_proj._observed_bucket_ms[(1, 12)] = 11.0
        st_b19_proj = [
            RequestFilterState(
                committed_seq_len=16,
                is_greedy=True,
                carry_tokens=[1, 2],
                carry_preds=[2, 3],
                filter_rounds=2,
                min_margin=1.0,
                weakest_pos=0,
                hedge_token=42,
            )
        ]
        # With enable_hedge=True, next_carry=5 on buckets=(4,7,8,12) reconciles
        # w_next_tip to W7 (1 tip slot -> stops=True); both oscillating W12 and
        # unreconciled W8 (2 tip slots) would flip to False. With enable_hedge=False,
        # W12 satisfies 5 + 7 = 12 cleanly -> continues=False.
        self.assertTrue(
            ctrl_b19_proj.should_stop_cruising_for_throughput(
                st_b19_proj,
                elapsed_filter_ms=6.0,
                buckets=bks_b19_partial,
                enable_hedge=True,
                next_walk_caps=[3],
            )
        )
        self.assertFalse(
            ctrl_b19_proj.should_stop_cruising_for_throughput(
                st_b19_proj,
                elapsed_filter_ms=6.0,
                buckets=bks_b19_partial,
                enable_hedge=False,
                next_walk_caps=[3],
            )
        )

    def test_large_bs_warmup_buckets_and_piecewise_calibration_overhead(self):
        """Fails if BS<=32 capture cap leaks [64], BS<=8 warmup drifts, or BS=16/32 overhead mismatches."""
        # P2-1 hard cap: oversized-only capture lists never leak BS>32 into BiSpec capture.
        self.assertEqual(_select_bispec_capture_bs([1, 2, 4]), [1, 2, 4])
        self.assertEqual(_select_bispec_capture_bs([1, 8, 16, 32, 64]), [1, 8, 16, 32])
        self.assertEqual(_select_bispec_capture_bs([33]), [])
        self.assertEqual(_select_bispec_capture_bs([64]), [])
        self.assertEqual(_select_bispec_capture_bs([0, -2, 64, 128]), [])
        self.assertEqual(_select_bispec_capture_bs([]), [])

        full4, nar4, sr4 = _bispec_warmup_moe_m_buckets(
            max_cap_bs=4, max_cap_w=48, flt_w=32, draft_w=32
        )
        full8, nar8, sr8 = _bispec_warmup_moe_m_buckets(
            max_cap_bs=8, max_cap_w=48, flt_w=32, draft_w=32
        )
        self.assertEqual((full4, nar4, sr4), (full8, nar8, sr8))
        self.assertEqual(max(full4), 601)
        self.assertEqual(max(nar4), 128)
        self.assertEqual(max(sr4), 128)

        full16, nar16, sr16 = _bispec_warmup_moe_m_buckets(
            max_cap_bs=16, max_cap_w=48, flt_w=32, draft_w=32
        )
        self.assertIn(768, full16)
        self.assertNotIn(1024, full16)
        self.assertEqual(max(nar16), 512)
        self.assertIn(512, sr16)

        full32, nar32, sr32 = _bispec_warmup_moe_m_buckets(
            max_cap_bs=32, max_cap_w=48, flt_w=32, draft_w=32
        )
        for req_m in (512, 640, 768, 1024, 1025, 1536):
            self.assertIn(req_m, full32)
        self.assertEqual(max(full32), 1536)
        self.assertIn(512, nar32)
        self.assertIn(1024, nar32)
        self.assertIn(1024, sr32)

        # Excessive capture_bs (>32) caps warmup extent safely at 32 * width.
        full64, nar64, sr64 = _bispec_warmup_moe_m_buckets(
            max_cap_bs=64, max_cap_w=48, flt_w=32, draft_w=32
        )
        self.assertEqual((full64, nar64, sr64), (full32, nar32, sr32))

        # Small max_cap_w respects reachable M without adding unreachable large buckets.
        full16_w8, nar16_w8, _ = _bispec_warmup_moe_m_buckets(
            max_cap_bs=16, max_cap_w=8, flt_w=8, draft_w=8
        )
        self.assertEqual(max(full16_w8), 601)
        self.assertEqual(max(nar16_w8), 128)

        # BS<=8 matches legacy 0.10*(bs-1); BS=16/32 apply sublinear 0.04 slope above 8.
        for bs_small in (1, 2, 4, 8):
            self.assertAlmostEqual(
                _bispec_calibration_bs_overhead_ms(bs_small),
                0.10 * float(bs_small - 1),
                places=9,
            )
        self.assertAlmostEqual(_bispec_calibration_bs_overhead_ms(16), 1.02, places=9)
        self.assertAlmostEqual(_bispec_calibration_bs_overhead_ms(32), 1.66, places=9)


if __name__ == "__main__":
    unittest.main()
