# SPDX-License-Identifier: Apache-2.0
"""Contracts for BiSpec speculative-pass FP8 LM head, GPU tree walks, and tree packing.

Guards:
- Top-1/Top-2 parity (>=99%) of per-row FP8 single-pass LM head against exact BF16
  at V=151,936 on both SM90+ TMA and portable standard-Triton paths.
- Bit-exact batch invariance (max|batch[j] - row1[j]| == 0) between batched
  speculative passes and single-row lazy rollback materialization.
- CUDA Graph capture/replay safety (self-zeroing top-2 accumulators, dynamic
  seed/temperature buffers, and zero-sync GPU tree walks).
- Greedy and stochastic GPU tree walks (float32/float64 summaries, eviction masks,
  cap=0 frozen requests, dynamic EOS sets, and cyclic/OOB sibling termination).
- Exact ancestor support mass across FULL_MASK / QLEN_ONLY / QLEN_ONLY_BITPACKING
  and ancestry-preserving vectorized prefix tree splicing.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.quantization.fp8_bytes import fp8_loads_from_bytes
from sglang.kernels.ops.speculative.bispec_spec_lmhead import (
    SpecFP8LMHead,
    _supports_tma,
    can_use_spec_fp8_lmhead,
)
from sglang.kernels.ops.speculative.bispec_tree_verify_attn import (
    _WORKSPACE_CACHE,
    _bispec_tree_verify_combine_stage2_kernel,
    _bispec_tree_verify_prefix_stage1_kernel,
    _expand_compact_mask_to_full_mask,
    _has_non_overlapping_3d_layout,
    _normalize_device,
    bispec_tree_verify_splitkv_fwd,
    can_handle_bispec_tree_verify,
    make_bispec_tree_verify_extend_fwd,
    warmup_bispec_tree_verify_attn,
)
from sglang.kernels.ops.speculative.bispec_tree_walk import (
    _tensors_overlap,
    bispec_filter_tree_walk,
    bispec_filter_tree_walk_stoch,
    bispec_top2_logits_summary,
    compute_prefix_mass,
    prepend_pending_tree,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _trace_eagle_paths(
    parents: list[int], node_ids: list[int], tokens: list[int], beam: int
) -> list[tuple[int, ...]]:
    table: dict[int, tuple[int, ...]] = {-1: ()}
    for j, tok in zip(node_ids, tokens):
        table[j] = table[parents[j // beam]] + (tok,)
    return list(table.values())[1:]


def _pack_qlen_bits(qlen_2d: torch.Tensor) -> torch.Tensor:
    width = qlen_2d.shape[0]
    shifts = torch.arange(width, device=qlen_2d.device, dtype=torch.int64)
    packed = (qlen_2d.to(torch.int64) << shifts.unsqueeze(0)).sum(dim=-1)
    if width <= 8:
        return packed.to(torch.uint8)
    if width <= 16:
        return packed.to(torch.uint16)
    return packed.to(torch.int32)


class TestBiSpecTreePackingInvariants(CustomTestCase):
    def test_prepend_pending_tree_preserves_ancestry_and_topological_ties(self):
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        p = [-1, 0, 1, 4, 2]
        ids = [0, 1, 2, 3, 4, 5, 6, 8]
        scores = [0.6, 0.4, 0.33, 0.2, 0.4, 0.0, 0.4, 0.0]
        tokens = [10 + j for j in ids]
        prefixes = [[], [19], [20, 21, 22]]
        orig_paths = _trace_eagle_paths(p, ids, tokens, 2)

        for dev in devices:
            src = [
                torch.tensor([p] * 3, dtype=torch.int64, device=dev),
                torch.tensor([ids] * 3, dtype=torch.int64, device=dev),
                torch.tensor([tokens] * 3, dtype=torch.int64, device=dev),
                torch.tensor([scores] * 3, dtype=torch.float32, device=dev),
            ]
            for width in range(4, 10):
                ps, js, ts = prepend_pending_tree(*src, prefixes, 2, width)
                self.assertEqual(ps.shape, (3, 11))
                self.assertEqual(js.shape, (3, width - 1))
                self.assertEqual(ts.shape, (3, width - 1))
                self.assertEqual(ps.device.type, dev.type)
                for i, prefix in enumerate(prefixes):
                    keep = sorted(
                        sorted(range(8), key=lambda j: -scores[j])[
                            : width - 1 - len(prefix)
                        ]
                    )
                    expected = [tuple(prefix[: j + 1]) for j in range(len(prefix))] + [
                        tuple(prefix) + orig_paths[j] for j in keep
                    ]
                    got = _trace_eagle_paths(
                        ps[i].tolist(), js[i].tolist(), ts[i].tolist(), 2
                    )
                    self.assertEqual(got, expected)

            # Empty prefixes preserve parent layout and select top-ranked fresh nodes.
            ps0, js0, ts0 = prepend_pending_tree(*src, [[], [], []], 2, 5)
            self.assertEqual(ps0.shape, (3, 5))
            self.assertTrue(torch.equal(ps0, src[0]))
            self.assertEqual(js0.shape, (3, 4))

            # Full-stem row (len(prefix) == width - 1) keeps zero fresh nodes safely.
            ps_full, js_full, ts_full = prepend_pending_tree(
                *src, [[30, 31, 32], [40], []], 2, 4
            )
            self.assertEqual(
                _trace_eagle_paths(
                    ps_full[0].tolist(), js_full[0].tolist(), ts_full[0].tolist(), 2
                ),
                [(30,), (30, 31), (30, 31, 32)],
            )

            # Boundary rejections: prefix leaves no room for root, or beam <= 0.
            with self.assertRaises(ValueError):
                prepend_pending_tree(*src, prefixes, 2, 3)
            with self.assertRaises(ValueError):
                prepend_pending_tree(*src, prefixes, 0, 5)

            # Depth-1 EAGLE supplies [B, 0] parents; preserve empty parents when
            # prefixes are empty, and synthesize root (-1) + stems otherwise.
            empty_parents = torch.empty((3, 0), dtype=torch.int64, device=dev)
            ps_e0, js_e0, ts_e0 = prepend_pending_tree(
                empty_parents, src[1], src[2], src[3], [[], [], []], 2, 4
            )
            self.assertEqual(ps_e0.shape, (3, 0))
            self.assertEqual(js_e0.shape, (3, 3))
            self.assertEqual(ts_e0.shape, (3, 3))

            ps_e1, js_e1, ts_e1 = prepend_pending_tree(
                empty_parents, src[1], src[2], src[3], [[], [19], [20, 21]], 2, 4
            )
            self.assertEqual(ps_e1.shape, (3, 1 + 2 * 2))
            self.assertEqual(ps_e1[:, 0].tolist(), [-1, -1, -1])
            self.assertEqual(
                _trace_eagle_paths(
                    ps_e1[2].tolist(), js_e1[2].tolist(), ts_e1[2].tolist(), 2
                )[:2],
                [(20,), (20, 21)],
            )

            # Zero fresh candidates (num_fresh == 0) with full-stem prefixes.
            zero_ids = torch.empty((2, 0), dtype=torch.int64, device=dev)
            zero_toks = torch.empty((2, 0), dtype=torch.int64, device=dev)
            zero_scores = torch.empty((2, 0), dtype=torch.float32, device=dev)
            zero_p = torch.empty((2, 0), dtype=torch.int64, device=dev)
            ps_z, js_z, ts_z = prepend_pending_tree(
                zero_p, zero_ids, zero_toks, zero_scores, [[7, 8, 9], [1, 2, 3]], 2, 4
            )
            self.assertEqual(
                _trace_eagle_paths(
                    ps_z[0].tolist(), js_z[0].tolist(), ts_z[0].tolist(), 2
                ),
                [(7,), (7, 8), (7, 8, 9)],
            )
            self.assertEqual(
                _trace_eagle_paths(
                    ps_z[1].tolist(), js_z[1].tolist(), ts_z[1].tolist(), 2
                ),
                [(1,), (1, 2), (1, 2, 3)],
            )

    def test_compute_prefix_mass_matches_ancestor_sum_across_mask_modes(self):
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        # Batch of 2 trees of width k=5:
        # Req 0: chain 0 -> 1 -> 2, and branch 0 -> 3 -> 4
        # Req 1: star 0 -> {1, 2, 3, 4}
        qlen_0 = torch.tensor(
            [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 0, 0, 1, 0],
                [1, 0, 0, 1, 1],
            ],
            dtype=torch.bool,
        )
        qlen_1 = torch.tensor(
            [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0],
                [1, 0, 0, 1, 0],
                [1, 0, 0, 0, 1],
            ],
            dtype=torch.bool,
        )
        qlen_3d = torch.stack((qlen_0, qlen_1), dim=0)
        mass_cpu = torch.tensor(
            [[1.0, 0.8, 0.4, 0.5, 0.2], [1.0, 0.2, 0.1, 0.05, 0.05]],
            dtype=torch.float32,
        )
        # Expected ancestor support normalized by root support.clamp_min(1):
        # Req 0 raw: [2.9, 1.2, 0.4, 0.7, 0.2] / 2.9
        # Req 1 raw: [1.4, 0.2, 0.1, 0.05, 0.05] / 1.4
        expected = torch.tensor(
            [
                [2.9 / 2.9, 1.2 / 2.9, 0.4 / 2.9, 0.7 / 2.9, 0.2 / 2.9],
                [1.4 / 1.4, 0.2 / 1.4, 0.1 / 1.4, 0.05 / 1.4, 0.05 / 1.4],
            ],
            dtype=torch.float32,
        )
        seq_lens_cpu = torch.tensor([7, 13], dtype=torch.int32)

        # Build FULL_MASK flat layout: each row has seq_len True prefix entries + qlen row.
        seg0 = torch.cat((torch.ones((5, 7), dtype=torch.bool), qlen_0), dim=1)
        seg1 = torch.cat((torch.ones((5, 13), dtype=torch.bool), qlen_1), dim=1)
        full_mask_cpu = torch.cat((seg0.reshape(-1), seg1.reshape(-1)), dim=0)
        bitpacked_cpu = torch.cat(
            (_pack_qlen_bits(qlen_0), _pack_qlen_bits(qlen_1)), dim=0
        )

        for dev in devices:
            mass = mass_cpu.to(dev)
            seq_lens = seq_lens_cpu.to(dev)
            exp = expected.to(dev)

            out_full = compute_prefix_mass(
                full_mask_cpu.to(dev),
                seq_lens,
                mass,
                tree_mask_mode=TreeMaskMode.FULL_MASK,
            )
            torch.testing.assert_close(out_full, exp, atol=1e-6, rtol=1e-6)

            # Auto-detect FULL_MASK and oversized pre-allocated QLEN_ONLY buffer.
            out_auto = compute_prefix_mass(full_mask_cpu.to(dev), seq_lens, mass)
            torch.testing.assert_close(out_auto, exp, atol=1e-6, rtol=1e-6)

            oversized_qlen = torch.zeros((200,), dtype=torch.bool, device=dev)
            oversized_qlen[:50].copy_(qlen_3d.reshape(-1).to(dev))
            out_qlen = compute_prefix_mass(
                oversized_qlen,
                seq_lens,
                mass,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY,
            )
            torch.testing.assert_close(out_qlen, exp, atol=1e-6, rtol=1e-6)

            out_bits = compute_prefix_mass(
                bitpacked_cpu.to(dev),
                seq_lens,
                mass,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            torch.testing.assert_close(out_bits, exp, atol=1e-6, rtol=1e-6)

            # Width-32 uint32 bitpacking (actual EAGLE producer dtype for widths 17..32),
            # including bit 31 set, auto-detected without explicit tree_mask_mode.
            q32 = torch.tril(torch.ones((32, 32), dtype=torch.bool, device=dev))
            shifts32 = torch.arange(32, device=dev, dtype=torch.int64)
            packed32_i32 = (
                (q32.to(torch.int64) << shifts32[None, :]).sum(dim=-1).to(torch.int32)
            )
            packed32_u32 = packed32_i32.view(torch.uint32)
            packed32_u8 = packed32_i32.view(torch.uint8).contiguous()
            mass32 = torch.ones((1, 32), dtype=torch.float32, device=dev)
            sl32 = torch.tensor([10], dtype=torch.int32, device=dev)
            exp32 = compute_prefix_mass(
                q32.unsqueeze(0), sl32, mass32, tree_mask_mode=TreeMaskMode.QLEN_ONLY
            )
            out_u32_auto = compute_prefix_mass(packed32_u32, sl32, mass32)
            out_u8_raw = compute_prefix_mass(
                packed32_u8,
                sl32,
                mass32,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            torch.testing.assert_close(out_u32_auto, exp32, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out_u8_raw, exp32, atol=1e-6, rtol=1e-6)

            # Undersized 1-byte/row uint8 layout for width=16 must be rejected explicitly.
            bad_u8_w16 = torch.ones((16,), dtype=torch.uint8, device=dev)
            with self.assertRaises(ValueError):
                compute_prefix_mass(
                    bad_u8_w16,
                    sl32,
                    torch.ones((1, 16), dtype=torch.float32, device=dev),
                    tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                )

            # P2-B: misaligned contiguous byte slice uint8[33][1:] AND eagle.cuh-style
            # wider preallocated uint32[16] carrying 2-byte rows at width=16.
            q16 = torch.tril(torch.ones((16, 16), dtype=torch.bool, device=dev))
            shifts16 = torch.arange(16, device=dev, dtype=torch.int64)
            packed16_i16 = (
                (q16.to(torch.int64) << shifts16[None, :]).sum(dim=-1).to(torch.int16)
            )
            mass16 = torch.ones((1, 16), dtype=torch.float32, device=dev)
            exp16 = compute_prefix_mass(
                q16.unsqueeze(0), sl32, mass16, tree_mask_mode=TreeMaskMode.QLEN_ONLY
            )
            padded_bytes = torch.zeros((33,), dtype=torch.uint8, device=dev)
            padded_bytes[1:].copy_(packed16_i16.view(torch.uint8))
            misaligned_u8 = padded_bytes[1:]
            self.assertEqual(misaligned_u8.data_ptr() % 2, 1)
            out_misaligned = compute_prefix_mass(
                misaligned_u8,
                sl32,
                mass16,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            torch.testing.assert_close(out_misaligned, exp16, atol=1e-6, rtol=1e-6)

            wide_u32 = torch.zeros((16,), dtype=torch.uint32, device=dev)
            wide_u32.view(torch.uint8)[:32].copy_(packed16_i16.view(torch.uint8))
            out_wide_u32 = compute_prefix_mass(
                wide_u32,
                sl32,
                mass16,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            torch.testing.assert_close(out_wide_u32, exp16, atol=1e-6, rtol=1e-6)
            # P2-P: auto-detection (tree_mask_mode=None) must route wider multi-byte
            # integer masks (uint32[16] at W=16) AND raw bool packed storage ([1, 3]
            # bytes viewed as torch.bool at W=2) to bitpacking rather than FULL_MASK.
            out_wide_u32_auto = compute_prefix_mass(wide_u32, sl32, mass16)
            torch.testing.assert_close(out_wide_u32_auto, exp16, atol=1e-6, rtol=1e-6)

            raw_bool_packed = torch.tensor([1, 3], dtype=torch.uint8, device=dev).view(
                torch.bool
            )
            mass2 = torch.ones((1, 2), dtype=torch.float32, device=dev)
            sl0 = torch.tensor([0], dtype=torch.int32, device=dev)
            exp_bool_packed = compute_prefix_mass(
                raw_bool_packed,
                sl0,
                mass2,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            auto_bool_packed = compute_prefix_mass(raw_bool_packed, sl0, mass2)
            torch.testing.assert_close(
                auto_bool_packed, exp_bool_packed, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                auto_bool_packed,
                torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )
            # 3D [bs, W, W] int32 is unambiguously dense QLEN_ONLY under auto-detect,
            # and R5-9: non-square 3D [bs, W, prefix + W] int32 is dense FULL_MASK.
            dense_i32_3d = torch.tensor(
                [[[1, 0], [1, 1]]], dtype=torch.int32, device=dev
            )
            torch.testing.assert_close(
                compute_prefix_mass(dense_i32_3d, sl0, mass2),
                exp_bool_packed,
                atol=1e-6,
                rtol=1e-6,
            )
            dense_full_i32_3d = torch.tensor(
                [[[1, 1, 0], [1, 1, 1]]], dtype=torch.int32, device=dev
            )
            sl1 = torch.tensor([1], dtype=torch.int32, device=dev)
            torch.testing.assert_close(
                compute_prefix_mass(dense_full_i32_3d, sl1, mass2),
                torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )
            # R9-A2a-walk P2: dense padded 3D FULL_MASK [bs=2, k=2, total_cols=4] with
            # ragged seq_lens=[1, 2] must index physical total_cols=4 (never ragged offset).
            dense_padded_3d = torch.tensor(
                [
                    [
                        [1, 1, 0, 0],
                        [1, 1, 1, 0],
                    ],  # req 0 (seq_len=1): cols [1,2]=[[1,0],[1,1]]
                    [
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ],  # req 1 (seq_len=2): cols [2,3]=[[1,0],[0,1]]
                ],
                dtype=torch.int32,
                device=dev,
            )
            sl_rag = torch.tensor([1, 2], dtype=torch.int32, device=dev)
            mass_2x2 = torch.ones((2, 2), dtype=torch.float32, device=dev)
            torch.testing.assert_close(
                compute_prefix_mass(dense_padded_3d, sl_rag, mass_2x2),
                torch.tensor([[1.0, 0.5], [1.0, 1.0]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )
            # R9-A2a-walk P2: rebased uint8 packed mask with aligned data_ptr() % 2 == 0
            # AND odd storage_offset() == 1 must clone before view(int16) for width=9.
            raw_base_u8 = torch.zeros((64,), dtype=torch.uint8, device=dev)
            dl_odd = torch.utils.dlpack.from_dlpack(
                torch.utils.dlpack.to_dlpack(raw_base_u8[1:])
            )
            odd_u8 = dl_odd[1:19]
            self.assertEqual(odd_u8.data_ptr() % 2, 0)
            self.assertEqual(odd_u8.storage_offset() % 2, 1)
            # Fill width=9 identity diagonal (node i attends to itself + root 0).
            for r_i in range(9):
                bits = 1 | (1 << r_i)
                odd_u8[2 * r_i] = bits & 0xFF
                odd_u8[2 * r_i + 1] = (bits >> 8) & 0xFF
            mass9 = torch.ones((1, 9), dtype=torch.float32, device=dev)
            out_odd9 = compute_prefix_mass(
                odd_u8,
                sl0,
                mass9,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
            expected_odd9 = torch.full(
                (1, 9), 1.0 / 9.0, dtype=torch.float32, device=dev
            )
            expected_odd9[0, 0] = 1.0
            torch.testing.assert_close(out_odd9, expected_odd9, atol=1e-6, rtol=1e-6)
            # R10-A2a-walk P2-1 & R11 P2-1: singleton strided int16 [::2] AND oversized
            # expanded packed storage int16[1].expand(1 << 32) (incl. cross-device CPU->CUDA)
            # must restrict to required logical elements BEFORE cloning / transfer.
            singleton_i16 = torch.tensor([0x0301, 0], dtype=torch.int16, device=dev)[
                ::2
            ]
            self.assertTrue(singleton_i16.is_contiguous())
            self.assertEqual(singleton_i16.stride(-1), 2)
            torch.testing.assert_close(
                compute_prefix_mass(
                    singleton_i16,
                    sl0,
                    mass2,
                    tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                ),
                torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )
            huge_packed_cpu = torch.tensor([0x0301], dtype=torch.int16).expand(1 << 32)
            torch.testing.assert_close(
                compute_prefix_mass(
                    huge_packed_cpu,
                    sl0,
                    mass2,
                    tree_mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                ),
                torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )
            # R10-A2a-walk P2-2: noncontiguous 3D dense FULL_MASK works directly via
            # gather without flattening or duplicating device transfers.
            noncontig_3d = torch.zeros((2, 2, 8), dtype=torch.int32, device=dev)[
                :, :, ::2
            ]
            noncontig_3d.copy_(dense_padded_3d)
            self.assertFalse(noncontig_3d.is_contiguous())
            torch.testing.assert_close(
                compute_prefix_mass(noncontig_3d, sl_rag, mass_2x2),
                torch.tensor([[1.0, 0.5], [1.0, 1.0]], dtype=torch.float32, device=dev),
                atol=1e-6,
                rtol=1e-6,
            )


class TestSpecFP8LMHeadEligibility(CustomTestCase):
    def test_can_use_spec_fp8_lmhead_rejects_unsupported_heads(self):
        cpu_linear = torch.nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
        self.assertFalse(can_use_spec_fp8_lmhead(None, tp_size=1))
        self.assertFalse(can_use_spec_fp8_lmhead(cpu_linear, tp_size=1))

        if not torch.cuda.is_available():
            return

        dev = torch.device("cuda")
        good = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16, device=dev)
        expected_good = (getattr(torch.version, "hip", None) is None) and (
            torch.cuda.get_device_capability(dev) >= (8, 0)
        )
        self.assertEqual(can_use_spec_fp8_lmhead(good, tp_size=1), expected_good)
        # R10-A2b-1: explicitly reject ROCm/HIP builds even if capability >= (8, 0).
        with mock.patch.object(torch.version, "hip", "6.2"):
            self.assertFalse(can_use_spec_fp8_lmhead(good, tp_size=1))
        self.assertFalse(can_use_spec_fp8_lmhead(good, tp_size=2))
        self.assertFalse(can_use_spec_fp8_lmhead(good, tp_size=1, logit_scale=0.5))
        self.assertFalse(
            can_use_spec_fp8_lmhead(good, tp_size=1, final_logit_softcapping=30.0)
        )

        biased = torch.nn.Linear(128, 256, bias=True, dtype=torch.bfloat16, device=dev)
        self.assertFalse(can_use_spec_fp8_lmhead(biased, tp_size=1))

        fp16_head = torch.nn.Linear(
            128, 256, bias=False, dtype=torch.float16, device=dev
        )
        self.assertFalse(can_use_spec_fp8_lmhead(fp16_head, tp_size=1))

        lora_head = SimpleNamespace(weight=good.weight, bias=None, base_layer=good)
        self.assertFalse(can_use_spec_fp8_lmhead(lora_head, tp_size=1))

        class _FakeQuantMethod:
            pass

        quant_head = SimpleNamespace(
            weight=good.weight, bias=None, quant_method=_FakeQuantMethod()
        )
        self.assertFalse(can_use_spec_fp8_lmhead(quant_head, tp_size=1))


@unittest.skipUnless(
    torch.cuda.is_available()
    and getattr(torch.version, "hip", None) is None
    and torch.cuda.get_device_capability()[0] >= 8,
    "SpecFP8LMHead Triton kernels require NVIDIA CUDA SM80+",
)
class TestSpecFP8LMHeadKernels(CustomTestCase):
    def test_top2_parity_against_bf16_at_152k_vocab_both_tma_and_portable(self):
        torch.manual_seed(7)
        dev = torch.device("cuda")
        vocab_size, hidden_dim, num_rows = 151936, 2048, 64
        weight = (
            torch.randn((vocab_size, hidden_dim), device=dev, dtype=torch.float32)
            * 0.02
        ).to(torch.bfloat16)
        # Realistic hidden states aligned with a top-1 and runner-up direction per row
        # so BF16 top-1/top-2 reflect peaked LLM output distributions.
        hidden = torch.randn((num_rows, hidden_dim), device=dev, dtype=torch.bfloat16)
        chosen1 = torch.randint(0, vocab_size, (num_rows,), device=dev)
        chosen2 = (chosen1 + 137) % vocab_size
        hidden = (hidden * 0.25 + weight[chosen1] * 18.0 + weight[chosen2] * 11.0).to(
            torch.bfloat16
        )

        ref_logits = F.linear(hidden, weight).float()
        ref_vals, ref_idx = torch.topk(ref_logits, 2, dim=-1)
        ref_top1 = ref_idx[:, 0]
        ref_top2 = ref_idx[:, 1]

        modes = [False]
        if _supports_tma(dev):
            modes.insert(0, True)

        for use_tma in modes:
            head = SpecFP8LMHead(weight, max_rows=128, use_tma=use_tma)
            if use_tma:
                self.assertTrue(head.use_tma)
            else:
                self.assertFalse(head.use_tma)

            sum_f64 = head.pack_top2_summary(hidden, out_dtype=torch.float64)
            sum_f32 = head.pack_top2_summary(hidden, out_dtype=torch.float32)
            t1, t2, marg, v1 = head.pack_top2_components(hidden)

            self.assertEqual(sum_f64.dtype, torch.float64)
            self.assertEqual(sum_f32.dtype, torch.float32)
            self.assertTrue(torch.equal(sum_f64[:, 0].to(torch.int32), t1))
            self.assertTrue(torch.equal(sum_f64[:, 1].to(torch.int32), t2))
            torch.testing.assert_close(
                sum_f64[:, 2].float(), marg, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(sum_f32[:, 3], v1, atol=1e-6, rtol=1e-6)

            top1_parity = (t1.to(torch.int64) == ref_top1).float().mean().item()
            top2_parity = (t2.to(torch.int64) == ref_top2).float().mean().item()
            self.assertGreaterEqual(
                top1_parity,
                0.99,
                f"use_tma={use_tma} top1 parity {top1_parity:.4f} < 0.99",
            )
            self.assertGreaterEqual(
                top2_parity,
                0.99,
                f"use_tma={use_tma} top2 parity {top2_parity:.4f} < 0.99",
            )

            # Single-row materialized logits must match pack_top2_summary exactly.
            for row_j in (0, 17, 63):
                row_logits = head.materialize_single_row_logits(hidden[row_j])
                rvals, ridx = torch.topk(row_logits, 2)
                self.assertEqual(int(t1[row_j].item()), int(ridx[0].item()))
                self.assertEqual(int(t2[row_j].item()), int(ridx[1].item()))
                self.assertEqual(float(v1[row_j].item()), float(rvals[0].item()))
                self.assertAlmostEqual(
                    float(marg[row_j].item()),
                    float((rvals[0] - rvals[1]).item()),
                    places=5,
                )

    def test_batch_invariance_zero_drift_batch_vs_single_row_tma_and_portable(self):
        torch.manual_seed(19)
        dev = torch.device("cuda")
        # Include non-128-aligned vocab (3077) and non-128-aligned K (192) on portable.
        configs: list[tuple[int, int, bool]] = [(3077, 256, False), (3077, 192, False)]
        if _supports_tma(dev):
            configs.insert(0, (3077, 256, True))

        for vocab_size, hidden_dim, use_tma in configs:
            weight = (
                torch.randn((vocab_size, hidden_dim), device=dev, dtype=torch.float32)
                * 0.04
            ).to(torch.bfloat16)
            head = SpecFP8LMHead(weight, max_rows=128, use_tma=use_tma)
            # M=96 spans two BM=64 tiles so both tile 0 and tile 1 are verified.
            hidden = torch.randn((96, hidden_dim), device=dev, dtype=torch.bfloat16)
            temps = torch.full((96,), 0.75, device=dev, dtype=torch.float32)

            top2_batch = head.pack_top2_summary(hidden).clone()
            stoch_batch = head.sample_gumbel_lse_summary(
                hidden, temperatures=temps, seed=12345
            ).clone()

            for j in (0, 1, 31, 63, 64, 95):
                top2_one = head.pack_top2_summary(hidden[j : j + 1])
                self.assertTrue(
                    torch.equal(top2_batch[j], top2_one[0]),
                    f"Batch invariance violated in pack_top2_summary for "
                    f"(V={vocab_size}, K={hidden_dim}, use_tma={use_tma}, j={j})",
                )

                stoch_one = head.sample_gumbel_lse_summary(
                    hidden[j : j + 1], temperatures=temps[j : j + 1], seed=12345
                )
                # lse (col 3) and p_top1 (col 2) depend purely on row logits -> bit-exact 0 diff.
                self.assertEqual(
                    float((stoch_batch[j, 3] - stoch_one[0, 3]).abs().item()),
                    0.0,
                )
                self.assertEqual(
                    float((stoch_batch[j, 2] - stoch_one[0, 2]).abs().item()),
                    0.0,
                )

                # Lazy rollback single-row probs must match batched q_chosen and p_top1.
                probs_1row = head.materialize_single_row_probs(hidden[j], 0.75)
                tok_j = int(stoch_batch[j, 0].item())
                self.assertAlmostEqual(
                    float(stoch_batch[j, 1].item()),
                    float(probs_1row[tok_j].item()),
                    places=5,
                )
                self.assertAlmostEqual(
                    float(stoch_batch[j, 2].item()),
                    float(probs_1row.max().item()),
                    places=5,
                )

    def test_stochastic_gumbel_lse_determinism_and_exact_reference(self):
        torch.manual_seed(31)
        dev = torch.device("cuda")
        vocab_size, hidden_dim, num_rows = 4096, 256, 16
        weight = (
            torch.randn((vocab_size, hidden_dim), device=dev, dtype=torch.float32)
            * 0.05
        ).to(torch.bfloat16)
        head = SpecFP8LMHead(weight, max_rows=32)
        hidden = torch.randn((num_rows, hidden_dim), device=dev, dtype=torch.bfloat16)
        temps = torch.linspace(0.4, 1.4, num_rows, device=dev, dtype=torch.float32)

        s1 = head.sample_gumbel_lse_summary(
            hidden, temperatures=temps, seed=777, out_dtype=torch.float64
        ).clone()
        s2 = head.sample_gumbel_lse_summary(
            hidden, temperatures=temps, seed=777, out_dtype=torch.float64
        ).clone()
        s_diff = head.sample_gumbel_lse_summary(
            hidden, temperatures=temps, seed=778, out_dtype=torch.float64
        ).clone()
        s_f32 = head.sample_gumbel_lse_summary(
            hidden, temperatures=temps, seed=777, out_dtype=torch.float32
        ).clone()

        self.assertTrue(torch.equal(s1, s2))
        self.assertFalse(torch.equal(s1[:, 0], s_diff[:, 0]))
        self.assertTrue(
            torch.equal(s1[:, 0].to(torch.int32), s_f32[:, 0].to(torch.int32))
        )
        torch.testing.assert_close(
            s1[:, 1:].float(), s_f32[:, 1:], atol=1e-6, rtol=1e-6
        )
        self.assertTrue(torch.equal(head.last_pruned_h[:num_rows], hidden))

        for r in range(num_rows):
            logits_r = head.materialize_single_row_logits(hidden[r])
            scaled = logits_r * (1.0 / float(temps[r].item()))
            lse_ref = torch.logsumexp(scaled, dim=-1).item()
            probs_ref = torch.softmax(scaled, dim=-1)
            tok_r = int(s1[r, 0].item())
            self.assertAlmostEqual(float(s1[r, 3].item()), lse_ref, places=4)
            self.assertAlmostEqual(
                float(s1[r, 1].item()), float(probs_ref[tok_r].item()), places=5
            )
            self.assertAlmostEqual(
                float(s1[r, 2].item()), float(probs_ref.max().item()), places=5
            )

    def test_cuda_graph_replay_and_warmup(self):
        torch.manual_seed(41)
        dev = torch.device("cuda")
        vocab_size, hidden_dim, num_rows = 4096, 256, 32
        weight = (
            torch.randn((vocab_size, hidden_dim), device=dev, dtype=torch.float32)
            * 0.04
        ).to(torch.bfloat16)
        head = SpecFP8LMHead(weight, max_rows=64, out_dtype=torch.float32)
        head.warmup(row_counts=(16, 32), include_stochastic=True)

        static_h = torch.randn((num_rows, hidden_dim), device=dev, dtype=torch.bfloat16)
        # Warmup before capture.
        _ = head.pack_top2_summary(static_h)
        _ = head.sample_gumbel_lse_summary(static_h)
        torch.cuda.synchronize()

        g_greedy = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_greedy):
            cg_greedy_out = head.pack_top2_summary(static_h)

        g_stoch = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_stoch):
            cg_stoch_out = head.sample_gumbel_lse_summary(static_h)

        for step_idx in range(3):
            fresh_h = torch.randn(
                (num_rows, hidden_dim), device=dev, dtype=torch.bfloat16
            )
            static_h.copy_(fresh_h)
            g_greedy.replay()
            got_greedy = cg_greedy_out.clone()
            ref_greedy = head.pack_top2_summary(fresh_h).clone()
            self.assertTrue(torch.equal(got_greedy, ref_greedy))

            head.set_stochastic_params(
                temperatures=0.6 + 0.2 * step_idx,
                seed=500 + step_idx,
                num_rows=num_rows,
            )
            g_stoch.replay()
            got_stoch = cg_stoch_out.clone()
            ref_stoch = head.sample_gumbel_lse_summary(fresh_h).clone()
            self.assertTrue(torch.equal(got_stoch, ref_stoch))

    def test_from_lm_head_trims_padded_vocab_and_handles_ties(self):
        dev = torch.device("cuda")
        # Padded rows [100..127] have huge weight values and MUST be ignored.
        weight = torch.zeros((128, 128), device=dev, dtype=torch.bfloat16)
        weight[10, :] = 1.0
        weight[25, :] = 1.0  # Exact tie with token 10 -> smallest ID (10) wins top1.
        weight[110, :] = 50.0  # Padded row beyond org_vocab_size=100.
        fake_head = SimpleNamespace(weight=weight, org_vocab_size=100)

        head = SpecFP8LMHead.from_lm_head(fake_head, max_rows=8)
        self.assertEqual(head.V, 100)
        h = torch.ones((2, 128), device=dev, dtype=torch.bfloat16)
        t1, t2, marg, _ = head.pack_top2_components(h)
        self.assertEqual(t1.tolist(), [10, 10])
        self.assertEqual(t2.tolist(), [25, 25])
        torch.testing.assert_close(
            marg, torch.zeros((2,), device=dev, dtype=torch.float32), atol=1e-6, rtol=0
        )

    def test_overflow_immutability_output_isolation_strided_invtemp_and_extreme_temp(
        self,
    ):
        torch.manual_seed(51)
        dev = torch.device("cuda")
        vocab_size, hidden_dim = 2048, 256
        weight = (
            torch.randn((vocab_size, hidden_dim), device=dev, dtype=torch.float32)
            * 0.04
        ).to(torch.bfloat16)
        head = SpecFP8LMHead(weight, max_rows=16, out_dtype=torch.float32)
        orig_inv_ptr = head.inv_temp_buf.data_ptr()
        orig_seed_ptr = head.seed_buf.data_ptr()

        # 1) Capture CUDA graph at M=16, run eager overflow M=24 (> max_rows),
        #    then replay captured graph and verify zero pointer invalidation / aliasing.
        static_h = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        _ = head.pack_top2_summary(static_h)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = head.pack_top2_summary(static_h)

        overflow_h = torch.randn((24, hidden_dim), device=dev, dtype=torch.bfloat16)
        ov_greedy = head.pack_top2_summary(overflow_h)
        ov_stoch = head.sample_gumbel_lse_summary(
            overflow_h, temperatures=0.8, seed=99, save_hidden=True
        )
        self.assertEqual(head.inv_temp_buf.data_ptr(), orig_inv_ptr)
        self.assertEqual(head.seed_buf.data_ptr(), orig_seed_ptr)
        self.assertEqual(ov_greedy.shape, (24, 4))
        self.assertEqual(ov_stoch.shape, (24, 4))
        # P2-H: eager overflow with save_hidden=True must capture full [24, K] snapshot.
        self.assertEqual(tuple(head.last_pruned_h.shape), (24, hidden_dim))
        self.assertTrue(torch.equal(head.last_pruned_h, overflow_h))

        # Replay graph and ensure eager calls do not overwrite cg_out or each other.
        fresh_h = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        static_h.copy_(fresh_h)
        g.replay()
        cg_snapshot = cg_out.clone()
        eager_g1 = head.pack_top2_summary(fresh_h)
        eager_s1 = head.sample_gumbel_lse_summary(fresh_h, temperatures=0.9, seed=11)
        self.assertTrue(torch.equal(cg_out, cg_snapshot))
        self.assertTrue(torch.equal(cg_out, eager_g1))
        self.assertFalse(torch.equal(eager_g1, eager_s1))
        r1_a = head.materialize_single_row_logits(fresh_h[0])
        r1_b = head.materialize_single_row_logits(fresh_h[1])
        self.assertNotEqual(r1_a.data_ptr(), r1_b.data_ptr())

        # P2-H & P2-V: concurrent stochastic CUDA-graph captures on two independent streams
        # own isolated hidden-state snapshots and establish explicit stream dependencies
        # before side-stream reads.
        default_stream = torch.cuda.current_stream(dev)
        st_a = torch.cuda.Stream()
        st_b = torch.cuda.Stream()
        h_in_a = torch.full((16, hidden_dim), 0.25, device=dev, dtype=torch.bfloat16)
        h_in_b = torch.full((16, hidden_dim), -0.5, device=dev, dtype=torch.bfloat16)
        inv_a = torch.full((16,), 1.0, device=dev, dtype=torch.float32)
        inv_b = torch.full((16,), 1.0, device=dev, dtype=torch.float32)
        seed_a = torch.tensor([101], device=dev, dtype=torch.int32)
        seed_b = torch.tensor([202], device=dev, dtype=torch.int32)
        st_a.wait_stream(default_stream)
        st_b.wait_stream(default_stream)
        with torch.cuda.stream(st_a):
            _ = head.sample_gumbel_lse_summary(
                h_in_a, inv_temperatures=inv_a, seed=seed_a, save_hidden=True
            )
        with torch.cuda.stream(st_b):
            _ = head.sample_gumbel_lse_summary(
                h_in_b, inv_temperatures=inv_b, seed=seed_b, save_hidden=True
            )
        torch.cuda.synchronize()
        g_sa = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sa, stream=st_a):
            out_sa = head.sample_gumbel_lse_summary(
                h_in_a, inv_temperatures=inv_a, seed=seed_a, save_hidden=True
            )
            snap_sa = head.last_pruned_h
        g_sb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sb, stream=st_b):
            out_sb = head.sample_gumbel_lse_summary(
                h_in_b, inv_temperatures=inv_b, seed=seed_b, save_hidden=True
            )
            snap_sb = head.last_pruned_h
        self.assertNotEqual(snap_sa.data_ptr(), snap_sb.data_ptr())
        self.assertNotEqual(out_sa.data_ptr(), out_sb.data_ptr())
        new_a = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        new_b = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        h_in_a.copy_(new_a)
        h_in_b.copy_(new_b)
        st_a.wait_stream(default_stream)
        st_b.wait_stream(default_stream)
        with torch.cuda.stream(st_a):
            g_sa.replay()
        with torch.cuda.stream(st_b):
            g_sb.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(snap_sa, new_a))
        self.assertTrue(torch.equal(snap_sb, new_b))

        # P2-S: same-stream multi-graph capture using explicit hidden_snapshot_out
        # preserves exact per-graph snapshots across interleaved A -> B -> A replays.
        expl_snap_a = torch.empty((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        expl_snap_b = torch.empty((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        _ = head.sample_gumbel_lse_summary(
            h_in_a,
            inv_temperatures=inv_a,
            seed=seed_a,
            hidden_snapshot_out=expl_snap_a,
        )
        torch.cuda.synchronize()
        g_same_a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_same_a):
            _ = head.sample_gumbel_lse_summary(
                h_in_a,
                inv_temperatures=inv_a,
                seed=seed_a,
                hidden_snapshot_out=expl_snap_a,
            )
        g_same_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_same_b):
            _ = head.sample_gumbel_lse_summary(
                h_in_b,
                inv_temperatures=inv_b,
                seed=seed_b,
                hidden_snapshot_out=expl_snap_b,
            )
        val_a1 = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        val_b1 = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        val_a2 = torch.randn((16, hidden_dim), device=dev, dtype=torch.bfloat16)
        h_in_a.copy_(val_a1)
        g_same_a.replay()
        self.assertTrue(torch.equal(expl_snap_a, val_a1))
        h_in_b.copy_(val_b1)
        g_same_b.replay()
        self.assertTrue(torch.equal(expl_snap_b, val_b1))
        self.assertTrue(torch.equal(expl_snap_a, val_a1))
        h_in_a.copy_(val_a2)
        g_same_a.replay()
        self.assertTrue(torch.equal(expl_snap_a, val_a2))
        self.assertTrue(torch.equal(expl_snap_b, val_b1))

        # 2) Noncontiguous (zero-stride expanded AND stride-2) inv_temperatures must stage safely.
        inv_exp = torch.tensor([1.25], device=dev, dtype=torch.float32).expand(16)
        inv_contig = torch.full((16,), 1.25, device=dev, dtype=torch.float32)
        s_exp = head.sample_gumbel_lse_summary(
            fresh_h, inv_temperatures=inv_exp, seed=321
        )
        s_con = head.sample_gumbel_lse_summary(
            fresh_h, inv_temperatures=inv_contig, seed=321
        )
        self.assertTrue(torch.equal(s_exp, s_con))

        inv_backing = torch.linspace(0.5, 2.0, 32, device=dev, dtype=torch.float32)
        inv_strided2 = inv_backing[::2]
        self.assertEqual(inv_strided2.stride(0), 2)
        s_str2 = head.sample_gumbel_lse_summary(
            fresh_h, inv_temperatures=inv_strided2, seed=321
        )
        s_str2_ref = head.sample_gumbel_lse_summary(
            fresh_h, inv_temperatures=inv_strided2.contiguous(), seed=321
        )
        self.assertTrue(torch.equal(s_str2, s_str2_ref))

        # P2-J: empty seed tensor must raise ValueError before kernel launch.
        empty_seed = torch.empty((0,), dtype=torch.int32, device=dev)
        with self.assertRaises(ValueError):
            head.sample_gumbel_lse_summary(fresh_h, temperatures=0.8, seed=empty_seed)
        with self.assertRaises(ValueError):
            head.set_seed(empty_seed)

        # 3) Extreme T=1e-6 with two identical large logits (128.0) in distinct tiles:
        #    centered softmax must yield q_chosen == 0.5, p_top1 == 0.5, and FP64 LSE
        #    must preserve log(2) alongside m_raw * 1e6.
        w_tie = torch.zeros((512, 128), device=dev, dtype=torch.bfloat16)
        w_tie[5, :] = 1.0
        w_tie[300, :] = 1.0  # Different 128-row tile, identical dot product = 128.0
        tie_head = SpecFP8LMHead(w_tie, max_rows=8)
        h_tie = torch.ones((4, 128), device=dev, dtype=torch.bfloat16)
        s_ext = tie_head.sample_gumbel_lse_summary(h_tie, temperatures=1e-6, seed=7)
        logits_ext = tie_head.materialize_single_row_logits(h_tie[0])
        probs_ext = tie_head.materialize_single_row_probs(h_tie[0], 1e-6)
        expected_lse = float(logits_ext.max().item()) * 1e6 + math.log(2.0)
        for r in range(4):
            tok = int(s_ext[r, 0].item())
            self.assertIn(tok, (5, 300))
            self.assertAlmostEqual(float(s_ext[r, 1].item()), 0.5, places=4)
            self.assertAlmostEqual(float(s_ext[r, 2].item()), 0.5, places=4)
            self.assertAlmostEqual(
                float(s_ext[r, 3].item()) - expected_lse, 0.0, delta=1e-3
            )
        self.assertAlmostEqual(float(probs_ext[5].item()), 0.5, places=4)
        self.assertAlmostEqual(float(probs_ext[300].item()), 0.5, places=4)

        # P2-I: T < 1e-6 AND explicit inv_temperatures > 1e6 (direct + set_stochastic_params)
        # must clamp identically to 1e6 and agree with materialize_single_row_probs.
        w_tiny = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
        w_tiny[0, :1] = 0.0
        w_tiny[1, :1] = 2.0**-10
        tiny_head = SpecFP8LMHead(w_tiny, max_rows=4)
        h_tiny = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_tiny[:, 0] = 2.0**-10
        p_tiny = tiny_head.materialize_single_row_probs(h_tiny[0], 1e-7)
        s_tiny = tiny_head.sample_gumbel_lse_summary(h_tiny, temperatures=1e-7, seed=9)
        inv_huge = torch.full((2,), 1e7, device=dev, dtype=torch.float32)
        s_tiny_inv = tiny_head.sample_gumbel_lse_summary(
            h_tiny, inv_temperatures=inv_huge, seed=9
        )
        tiny_head.set_stochastic_params(inv_temperatures=inv_huge, seed=9, num_rows=2)
        s_tiny_buf = tiny_head.sample_gumbel_lse_summary(h_tiny)
        for s_cand in (s_tiny, s_tiny_inv, s_tiny_buf):
            tok0 = int(s_cand[0, 0].item())
            self.assertAlmostEqual(
                float(s_cand[0, 1].item()), float(p_tiny[tok0].item()), places=5
            )
            self.assertAlmostEqual(
                float(s_cand[0, 2].item()), float(p_tiny.max().item()), places=5
            )

        # P2-G & P2-R: K not divisible by 4 (K=17), misaligned BF16 hidden slices
        # (data_ptr() % 8 == 2), and tiny-magnitude rows (2^-60 with W=2^60) must
        # quantize identically between CUDA JIT and portable Triton without a 1e-12 floor.
        w_k17 = (torch.randn((256, 17), device=dev, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )
        k17_head = SpecFP8LMHead(w_k17, max_rows=8)
        h_k17 = torch.randn((4, 17), device=dev, dtype=torch.bfloat16)
        top2_k17 = k17_head.pack_top2_summary(h_k17)
        self.assertTrue(torch.isfinite(top2_k17).all())

        h_backing = torch.randn((4 * hidden_dim + 1,), device=dev, dtype=torch.bfloat16)
        h_misaligned = h_backing[1:].view(4, hidden_dim)
        self.assertTrue(h_misaligned.is_contiguous())
        self.assertEqual(h_misaligned.data_ptr() % 8, 2)
        top2_mis = head.pack_top2_summary(h_misaligned)
        top2_aligned = head.pack_top2_summary(h_misaligned.clone())
        self.assertTrue(torch.equal(top2_mis, top2_aligned))

        w_scale_ext = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
        w_scale_ext[1, 0] = 2.0**60
        ext_head = SpecFP8LMHead(w_scale_ext, max_rows=4)
        h_tiny_backing = torch.zeros((2 * 128 + 1,), device=dev, dtype=torch.bfloat16)
        h_tiny_mis = h_tiny_backing[1:].view(2, 128)
        h_tiny_mis[:, 0] = 2.0**-60
        self.assertEqual(h_tiny_mis.data_ptr() % 8, 2)
        t_mis = ext_head.pack_top2_summary(h_tiny_mis)
        t_aln = ext_head.pack_top2_summary(h_tiny_mis.clone())
        self.assertTrue(torch.equal(t_mis, t_aln))
        self.assertEqual(int(t_mis[0, 0].item()), 1)
        self.assertAlmostEqual(float(t_mis[0, 3].item()), 1.0, places=2)

        # P2-8: huge FP8 row scales (2^80 * 2^80 = 7.28e42 > FP32_MAX) with disjoint
        # nonzero coordinates (exact zero dot) must return 0.0, NEVER 0 * inf = NaN.
        w_ovf = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
        w_ovf[0, 1] = 2.0**80
        w_ovf[1, 0] = 2.0**20
        ovf_head = SpecFP8LMHead(w_ovf, max_rows=4)
        h_ovf = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_ovf[:, 0] = 2.0**80
        top2_ovf = ovf_head.pack_top2_summary(h_ovf)
        self.assertTrue(torch.isfinite(top2_ovf).all())
        self.assertEqual(int(top2_ovf[0, 0].item()), 1)
        logits_ovf = ovf_head.materialize_single_row_logits(h_ovf[0])
        self.assertTrue(torch.isfinite(logits_ovf).all())
        self.assertEqual(float(logits_ovf[0].item()), 0.0)
        stoch_ovf = ovf_head.sample_gumbel_lse_summary(h_ovf, temperatures=1.0, seed=5)
        self.assertTrue(torch.isfinite(stoch_ovf).all())

        # P2-9: Python int seed inside CUDA graph capture must use device-side fill
        # (no synchronous H2D copy error).
        g_int_seed = torch.cuda.CUDAGraph()
        _ = head.sample_gumbel_lse_summary(static_h, temperatures=0.8, seed=7)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_int_seed):
            out_int_seed = head.sample_gumbel_lse_summary(
                static_h, temperatures=0.8, seed=7
            )
        g_int_seed.replay()
        torch.cuda.synchronize()
        ref_int_seed = head.sample_gumbel_lse_summary(
            static_h, temperatures=0.8, seed=7
        )
        self.assertTrue(torch.equal(out_int_seed, ref_int_seed))

        # P2-7: full 64-bit unclipped Gumbel noise overcomes logit gap 19 at V=1,048,576,
        # matching exact softmax non-zero probability (~0.00584, never impossible 0.0).
        w_gap19 = torch.zeros((1048576, 128), device=dev, dtype=torch.bfloat16)
        w_gap19[0, 0] = 19.0
        gap_head = SpecFP8LMHead(w_gap19, max_rows=64)
        h_gap19 = torch.zeros((64, 128), device=dev, dtype=torch.bfloat16)
        h_gap19[:, 0] = 1.0
        p_gap19 = gap_head.materialize_single_row_probs(h_gap19[0], 1.0)
        expected_non0 = float(1.0 - p_gap19[0].item())
        self.assertGreater(expected_non0, 0.005)
        non0_draws = 0
        total_draws = 64 * 40
        for s_idx in range(40):
            s_gap = gap_head.sample_gumbel_lse_summary(
                h_gap19, temperatures=1.0, seed=1000 + s_idx
            )
            non0_draws += int((s_gap[:, 0] != 0).sum().item())
        self.assertGreater(non0_draws, 0)
        self.assertLess(abs(non0_draws / total_draws - expected_non0), 0.006)

        # 4) SM80/SM86 byte-backed uint8 + e4m3_from_byte path parity & batch invariance.
        byte_head = SpecFP8LMHead(
            weight, max_rows=32, use_tma=False, _force_byte_decode=True
        )
        self.assertTrue(byte_head.decode_fp8_bytes)
        self.assertFalse(byte_head.use_fp8_dot)
        b_top2 = byte_head.pack_top2_summary(fresh_h)
        b_one = byte_head.pack_top2_summary(fresh_h[3:4])
        self.assertTrue(torch.equal(b_top2[3], b_one[0]))
        b_stoch = byte_head.sample_gumbel_lse_summary(
            fresh_h, temperatures=0.8, seed=42
        )
        b_probs = byte_head.materialize_single_row_probs(fresh_h[3], 0.8)
        self.assertAlmostEqual(
            float(b_stoch[3, 1].item()),
            float(b_probs[int(b_stoch[3, 0].item())].item()),
            places=5,
        )

        # R5-18: W8A16 (_force_byte_decode=True) with h=2^120*e0, w0=e0, w1=2*e0 must
        # prescale h by exact power of two so 448*2^120 never overflows FP32 dot acc.
        w_w8 = torch.zeros((256, 128), device=dev, dtype=torch.bfloat16)
        w_w8[0, 0] = 1.0
        w_w8[1, 0] = 2.0
        w8_head = SpecFP8LMHead(
            w_w8, max_rows=4, use_tma=False, _force_byte_decode=True
        )
        h_w8 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_w8[:, 0] = 2.0**120
        t2_w8 = w8_head.pack_top2_summary(h_w8)
        self.assertTrue(torch.isfinite(t2_w8).all())
        self.assertEqual(int(t2_w8[0, 0].item()), 1)
        self.assertEqual(int(t2_w8[0, 1].item()), 0)
        self.assertAlmostEqual(float(t2_w8[0, 2].item()) / (2.0**120), 1.0, places=3)
        self.assertAlmostEqual(float(t2_w8[0, 3].item()) / (2.0**121), 1.0, places=3)
        l1_w8 = w8_head.materialize_single_row_logits(h_w8[0])
        self.assertTrue(torch.isfinite(l1_w8).all())
        self.assertAlmostEqual(float(l1_w8[0].item()) / (2.0**120), 1.0, places=3)
        self.assertAlmostEqual(float(l1_w8[1].item()) / (2.0**121), 1.0, places=3)

        # R5-19: batched sampling and rollback agree on extreme finite span [-2^127, 0, +2^127]
        # at T=2^126 (widened FP64 centering prevents FP32 subtraction overflow).
        w_r519 = torch.zeros((129, 128), device=dev, dtype=torch.bfloat16)
        w_r519[:127, 0] = -(2.0**63)
        w_r519[127, 0] = 0.0
        w_r519[128, 0] = 2.0**63
        head_r519 = SpecFP8LMHead(w_r519, max_rows=4)
        h_r519 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_r519[:, 0] = 2.0**64
        temp_r519 = float(2.0**126)
        s_r519 = head_r519.sample_gumbel_lse_summary(
            h_r519, temperatures=temp_r519, seed=13
        )
        p_r519 = head_r519.materialize_single_row_probs(h_r519[0], temp_r519)
        expected_p_top1 = 1.0 / (127.0 * math.exp(-4.0) + math.exp(-2.0) + 1.0)
        self.assertAlmostEqual(float(s_r519[0, 2].item()), expected_p_top1, places=4)
        self.assertAlmostEqual(float(p_r519.max().item()), expected_p_top1, places=4)
        self.assertAlmostEqual(
            float(s_r519[0, 1].item()),
            float(p_r519[int(s_r519[0, 0].item())].item()),
            places=4,
        )

        # R5-20: all--inf tile followed by finite tile yields exact point mass (zero NaN).
        w_r520 = torch.zeros((129, 128), device=dev, dtype=torch.bfloat16)
        w_r520[:128, 0] = -(2.0**80)
        w_r520[128, 0] = 0.0
        head_r520 = SpecFP8LMHead(w_r520, max_rows=4)
        h_r520 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_r520[:, 0] = 2.0**80
        s_r520 = head_r520.sample_gumbel_lse_summary(h_r520, temperatures=1.0, seed=17)
        p_r520 = head_r520.materialize_single_row_probs(h_r520[0], 1.0)
        self.assertTrue(torch.isfinite(s_r520).all())
        self.assertEqual(int(s_r520[0, 0].item()), 128)
        self.assertAlmostEqual(float(s_r520[0, 1].item()), 1.0, places=5)
        self.assertAlmostEqual(float(s_r520[0, 2].item()), 1.0, places=5)
        self.assertAlmostEqual(float(p_r520[128].item()), 1.0, places=5)

        # R5-21: weight quantizer preserves tiny rows (2^-60) without a 1e-12 floor.
        w_r521 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_r521[1, 0] = 2.0**-60
        head_r521 = SpecFP8LMHead(w_r521, max_rows=4)
        h_r521 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_r521[:, 0] = 2.0**60
        t2_r521 = head_r521.pack_top2_summary(h_r521)
        self.assertEqual(int(t2_r521[0, 0].item()), 1)
        self.assertAlmostEqual(float(t2_r521[0, 3].item()), 1.0, places=2)
        p_r521 = head_r521.materialize_single_row_probs(h_r521[0], 1.0)
        self.assertAlmostEqual(
            float(p_r521[1].item()), 1.0 / (1.0 + math.exp(-1.0)), places=3
        )

        # R6-A2b-1: W8A16 with mixed huge + tiny coordinates (h = 2^120*e0 + 2^-14*e1,
        # w0 = 0, w1 = 2^14*e1) must NOT erase 2^-14 via BF16 prescaling subnormal flush.
        w_a2b1 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_a2b1[1, 1] = 2.0**14
        head_a2b1 = SpecFP8LMHead(
            w_a2b1, max_rows=4, use_tma=False, _force_byte_decode=True
        )
        h_a2b1 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_a2b1[:, 0] = 2.0**120
        h_a2b1[:, 1] = 2.0**-14
        t2_a2b1 = head_a2b1.pack_top2_summary(h_a2b1)
        self.assertEqual(int(t2_a2b1[0, 0].item()), 1)
        self.assertAlmostEqual(float(t2_a2b1[0, 3].item()), 1.0, places=4)
        p_a2b1 = head_a2b1.materialize_single_row_probs(h_a2b1[0], 1.0)
        self.assertAlmostEqual(
            float(p_a2b1[1].item()), 1.0 / (1.0 + math.exp(-1.0)), places=4
        )

        # R6-A2b-2: tiny scales (2^-120, 2^-121) divide in FP64 without 1.0/sc FP32 overflow
        # in BOTH weight quantization and misaligned portable activation quantization
        # (persisted FP32 scales give 1 + 3*2^-23 ~ 1.00000036, exact to 5+ decimal places).
        w_a2b2 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_a2b2[1, 0] = 2.0**-120
        w_a2b2[1, 1:] = 2.0**-121
        head_a2b2 = SpecFP8LMHead(w_a2b2, max_rows=4)
        h_a2b2 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_a2b2[:, 1] = 2.0**121
        l_a2b2 = head_a2b2.materialize_single_row_logits(h_a2b2[0])
        self.assertTrue(torch.isfinite(l_a2b2).all())
        self.assertAlmostEqual(float(l_a2b2[1].item()), 1.0, places=5)
        # Portable activation quantizer with misaligned tiny hidden row (2^-120, 2^-121).
        w_act_tiny = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_act_tiny[1, 1] = 2.0**121
        head_act_tiny = SpecFP8LMHead(w_act_tiny, max_rows=4)
        h_act_backing = torch.zeros((2 * 128 + 1,), device=dev, dtype=torch.bfloat16)
        h_act_mis = h_act_backing[1:].view(2, 128)
        h_act_mis[:, 0] = 2.0**-120
        h_act_mis[:, 1] = 2.0**-121
        t2_act = head_act_tiny.pack_top2_summary(h_act_mis)
        self.assertTrue(torch.isfinite(t2_act).all())
        self.assertEqual(int(t2_act[0, 0].item()), 1)
        self.assertAlmostEqual(float(t2_act[0, 3].item()), 1.0, places=5)

        # R6-A2b-3: +inf maxima ([0, +inf], [+inf, +inf]) and all--inf rows ([-inf, -inf])
        # agree between batched sampler and rollback with zero NaN.
        w_pinf = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_pinf[1, 0] = 2.0**80
        head_pinf = SpecFP8LMHead(w_pinf, max_rows=4)
        h_inf = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_inf[:, 0] = 2.0**80
        s_pinf = head_pinf.sample_gumbel_lse_summary(h_inf, temperatures=1.0, seed=5)
        p_pinf = head_pinf.materialize_single_row_probs(h_inf[0], 1.0)
        self.assertFalse(torch.isnan(s_pinf).any())
        self.assertFalse(torch.isnan(p_pinf).any())
        self.assertEqual(int(s_pinf[0, 0].item()), 1)
        self.assertAlmostEqual(float(s_pinf[0, 1].item()), 1.0, places=5)
        self.assertAlmostEqual(float(s_pinf[0, 2].item()), 1.0, places=5)
        self.assertAlmostEqual(float(p_pinf[1].item()), 1.0, places=5)

        w_both_pinf = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_both_pinf[:, 0] = 2.0**80
        head_bpinf = SpecFP8LMHead(w_both_pinf, max_rows=4)
        s_bpinf = head_bpinf.sample_gumbel_lse_summary(h_inf, temperatures=1.0, seed=5)
        p_bpinf = head_bpinf.materialize_single_row_probs(h_inf[0], 1.0)
        self.assertFalse(torch.isnan(s_bpinf).any())
        self.assertAlmostEqual(float(s_bpinf[0, 1].item()), 0.5, places=5)
        self.assertAlmostEqual(float(s_bpinf[0, 2].item()), 0.5, places=5)
        self.assertAlmostEqual(float(p_bpinf[0].item()), 0.5, places=5)

        w_all_ninf = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_all_ninf[:, 0] = -(2.0**80)
        head_ninf = SpecFP8LMHead(w_all_ninf, max_rows=4)
        s_ninf = head_ninf.sample_gumbel_lse_summary(h_inf, temperatures=1.0, seed=5)
        p_ninf = head_ninf.materialize_single_row_probs(h_inf[0], 1.0)
        self.assertFalse(torch.isnan(s_ninf).any())
        self.assertFalse(torch.isnan(p_ninf).any())
        self.assertEqual(int(s_ninf[0, 0].item()), 0)
        self.assertEqual(float(s_ninf[0, 1].item()), 0.0)
        self.assertEqual(float(s_ninf[0, 2].item()), 0.0)
        self.assertEqual(float(s_ninf[0, 3].item()), float("-inf"))
        self.assertEqual(float(p_ninf.max().item()), 0.0)

        # R6-A2b-4: FP64 greedy summary computes margin in FP64 ([+2^127, -2^127] -> 2^128).
        w_span = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_span[0, 0] = 2.0**63
        w_span[1, 0] = -(2.0**63)
        head_span = SpecFP8LMHead(w_span, max_rows=4, out_dtype=torch.float64)
        h_span = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_span[:, 0] = 2.0**64
        t2_span = head_span.pack_top2_summary(h_span, out_dtype=torch.float64)
        self.assertTrue(torch.isfinite(t2_span).all())
        self.assertAlmostEqual(float(t2_span[0, 2].item()) / (2.0**128), 1.0, places=3)

        # R6-A2b-5: signed -0.0 canonicalizes to +0.0 so min-ID tie-break selects token 0.
        w_negz = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_negz[0, 0] = -(2.0**-100)
        head_negz = SpecFP8LMHead(w_negz, max_rows=4)
        h_negz = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_negz[:, 0] = 2.0**-100
        t2_negz = head_negz.pack_top2_summary(h_negz)
        self.assertEqual(int(t2_negz[0, 0].item()), 0)
        self.assertEqual(int(t2_negz[0, 1].item()), 1)

        # R6-A2b-6: FP64 tensor temperature T=2^128 computes 1/T in FP64 before FP32 cast,
        # matching rollback (p_top1 ~ 0.731059, not 0.5).
        t_f64 = torch.full((2,), 2.0**128, dtype=torch.float64, device=dev)
        s_tf64 = head_span.sample_gumbel_lse_summary(h_span, temperatures=t_f64, seed=7)
        head_span.set_stochastic_params(temperatures=t_f64, seed=7, num_rows=2)
        s_tf64_buf = head_span.sample_gumbel_lse_summary(h_span)
        p_tf64 = head_span.materialize_single_row_probs(h_span[0], float(2.0**128))
        expected_p_tf64 = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(float(s_tf64[0, 2].item()), expected_p_tf64, places=3)
        self.assertAlmostEqual(
            float(s_tf64_buf[0, 2].item()), expected_p_tf64, places=3
        )
        self.assertAlmostEqual(float(p_tf64.max().item()), expected_p_tf64, places=3)

        # R6-A2b-7: explicit valid_vocab_size == weight.shape[0] overrides org_vocab_size.
        fake_full_head = SimpleNamespace(
            weight=torch.zeros((128, 128), device=dev, dtype=torch.bfloat16),
            org_vocab_size=100,
        )
        head_full_v = SpecFP8LMHead.from_lm_head(
            fake_full_head, max_rows=4, valid_vocab_size=128
        )
        self.assertEqual(head_full_v.V, 128)

        # R6-A2b-8 & R7-A2b-4: unified signed-int32 seed normalization, buffered seed
        # equivalence, empty-batch validation, atomic parameter mutation, and negative
        # num_rows rejection across all set_stochastic_params branches.
        s_seed0 = head.sample_gumbel_lse_summary(fresh_h, temperatures=1.0, seed=0)
        s_seed_hi = head.sample_gumbel_lse_summary(
            fresh_h, temperatures=1.0, seed=(1 << 31)
        )
        s_seed_hi_t = head.sample_gumbel_lse_summary(
            fresh_h,
            temperatures=1.0,
            seed=torch.tensor([1 << 31], dtype=torch.int64, device=dev),
        )
        head.set_stochastic_params(
            temperatures=1.0, seed=(1 << 31), num_rows=fresh_h.shape[0]
        )
        s_seed_hi_buf = head.sample_gumbel_lse_summary(fresh_h)
        self.assertFalse(torch.equal(s_seed0[:, 0], s_seed_hi[:, 0]))
        self.assertTrue(torch.equal(s_seed_hi, s_seed_hi_t))
        self.assertTrue(torch.equal(s_seed_hi, s_seed_hi_buf))
        multi_seed = torch.tensor([1, 2], dtype=torch.int32, device=dev)
        with self.assertRaises(ValueError):
            head.set_seed(multi_seed)
        with self.assertRaises(ValueError):
            head.sample_gumbel_lse_summary(fresh_h, temperatures=1.0, seed=multi_seed)
        with self.assertRaises(ValueError):
            head.sample_gumbel_lse_summary(fresh_h[:0], seed=multi_seed)
        with self.assertRaises(ValueError):
            head.sample_gumbel_lse_summary(
                fresh_h[:0],
                temperatures=1.0,
                inv_temperatures=torch.ones((1,), dtype=torch.float32, device=dev),
            )
        inv_before = head.inv_temp_buf.clone()
        with self.assertRaises(ValueError):
            head.set_stochastic_params(temperatures=0.25, seed=multi_seed)
        self.assertTrue(torch.equal(head.inv_temp_buf, inv_before))
        with self.assertRaises(ValueError):
            head.set_stochastic_params(temperatures=2.0, num_rows=-1)
        self.assertTrue(torch.equal(head.inv_temp_buf, inv_before))
        with self.assertRaises(ValueError):
            head.set_stochastic_params(
                temperatures=torch.full((4,), 2.0, dtype=torch.float32, device=dev),
                num_rows=-1,
            )
        self.assertTrue(torch.equal(head.inv_temp_buf, inv_before))
        with self.assertRaises(ValueError):
            head.set_stochastic_params(
                inv_temperatures=torch.full((4,), 0.5, dtype=torch.float32, device=dev),
                num_rows=-1,
            )
        self.assertTrue(torch.equal(head.inv_temp_buf, inv_before))

        # R7-A2b-1: dense W8A16 (K=32, h=2^127, w0=448*2^-126, w1=448*2^-125) stays finite
        # via two-band FP32 W8A16 accumulation (never overflowing 32*2^127*448).
        w_r7_1 = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
        w_r7_1[0, :] = 448.0 * (2.0**-126)
        w_r7_1[1, :] = 448.0 * (2.0**-125)
        head_r7_1 = SpecFP8LMHead(
            w_r7_1, max_rows=4, use_tma=False, _force_byte_decode=True
        )
        h_r7_1 = torch.full((2, 32), 2.0**127, device=dev, dtype=torch.bfloat16)
        t2_r7_1 = head_r7_1.pack_top2_summary(h_r7_1)
        self.assertTrue(torch.isfinite(t2_r7_1).all())
        self.assertEqual(int(t2_r7_1[0, 0].item()), 1)
        self.assertEqual(int(t2_r7_1[0, 1].item()), 0)
        self.assertAlmostEqual(float(t2_r7_1[0, 2].item()), 28672.0, delta=1.0)
        self.assertAlmostEqual(float(t2_r7_1[0, 3].item()), 57344.0, delta=1.0)
        l_r7_1 = head_r7_1.materialize_single_row_logits(h_r7_1[0])
        self.assertTrue(torch.isfinite(l_r7_1).all())
        self.assertAlmostEqual(float(l_r7_1[0].item()), 28672.0, delta=1.0)
        self.assertAlmostEqual(float(l_r7_1[1].item()), 57344.0, delta=1.0)
        s_r7_1 = head_r7_1.sample_gumbel_lse_summary(h_r7_1, temperatures=1.0, seed=11)
        self.assertTrue(torch.isfinite(s_r7_1).all())
        self.assertEqual(int(s_r7_1[0, 0].item()), 1)
        self.assertAlmostEqual(float(s_r7_1[0, 2].item()), 1.0, places=5)

        # R7-A2b-2: subnormal W8A16 coordinate (h=2^-133*e1, w1=448*2^119*e0+2^113*e1)
        # preserves exact logit 2^-20 without underflowing low-band accumulation.
        w_r7_2 = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
        w_r7_2[1, 0] = 448.0 * (2.0**119)
        w_r7_2[1, 1] = 2.0**113
        head_r7_2 = SpecFP8LMHead(
            w_r7_2, max_rows=4, use_tma=False, _force_byte_decode=True
        )
        h_r7_2 = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
        h_r7_2[:, 1] = 2.0**-133
        t2_r7_2 = head_r7_2.pack_top2_summary(h_r7_2)
        self.assertTrue(torch.isfinite(t2_r7_2).all())
        self.assertEqual(int(t2_r7_2[0, 0].item()), 1)
        self.assertAlmostEqual(float(t2_r7_2[0, 3].item()) / (2.0**-20), 1.0, places=4)
        l_r7_2 = head_r7_2.materialize_single_row_logits(h_r7_2[0])
        self.assertEqual(float(l_r7_2[0].item()), 0.0)
        self.assertAlmostEqual(float(l_r7_2[1].item()) / (2.0**-20), 1.0, places=4)
        s_r7_2 = head_r7_2.sample_gumbel_lse_summary(
            h_r7_2, temperatures=float(2.0**-20), seed=19
        )
        p_r7_2 = head_r7_2.materialize_single_row_probs(h_r7_2[0], float(2.0**-20))
        self.assertAlmostEqual(
            float(s_r7_2[0, 2].item()), float(p_r7_2.max().item()), places=4
        )

        # R7-A2b-3: mixed [-inf, 0] in one tile with T=2^151 (inv_t rounds to 0.0)
        # must NOT produce (-inf - 0) * 0 = NaN; batched sampler matches rollback (tok=1, q=p=1).
        w_r7_3 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        w_r7_3[0, 0] = -(2.0**80)
        h_r7_3 = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16)
        h_r7_3[:, 0] = 2.0**80
        t_r7_3 = torch.full((2,), 2.0**151, dtype=torch.float64, device=dev)
        r7_3_modes: list[tuple[bool, bool]] = [(False, False), (False, True)]
        if _supports_tma(dev):
            r7_3_modes.insert(0, (True, False))
        for use_tma_3, force_bd_3 in r7_3_modes:
            head_r7_3 = SpecFP8LMHead(
                w_r7_3,
                max_rows=4,
                use_tma=use_tma_3,
                _force_byte_decode=force_bd_3,
            )
            s_r7_3 = head_r7_3.sample_gumbel_lse_summary(
                h_r7_3, temperatures=t_r7_3, seed=23
            )
            p_r7_3 = head_r7_3.materialize_single_row_probs(h_r7_3[0], float(2.0**151))
            self.assertFalse(torch.isnan(s_r7_3).any())
            self.assertFalse(torch.isnan(p_r7_3).any())
            self.assertEqual(int(s_r7_3[0, 0].item()), 1)
            self.assertAlmostEqual(float(s_r7_3[0, 1].item()), 1.0, places=5)
            self.assertAlmostEqual(float(s_r7_3[0, 2].item()), 1.0, places=5)
            self.assertAlmostEqual(float(p_r7_3[1].item()), 1.0, places=5)

        # R6-A2b-10 & R8-A2b-1: eager overflow M=4,194,241 (> 65535*64 grid.y limit)
        # chunks cleanly at 65,536 rows, preserves exact endpoints, full hidden snapshots
        # across every chunk, and bit-exact Philox RNG continuity across the 65,536 boundary.
        w_tiny_ovf = torch.zeros((2, 16), device=dev, dtype=torch.bfloat16)
        w_tiny_ovf[1, 0] = 2.0
        head_tiny_ovf = SpecFP8LMHead(w_tiny_ovf, max_rows=16, use_tma=False)
        h_huge_m = torch.ones((4_194_241, 16), device=dev, dtype=torch.bfloat16)
        h_huge_m[0, 1] = 3.0
        h_huge_m[65_536, 2] = 5.0
        h_huge_m[4_194_240, 3] = 7.0
        out_huge_top2 = head_tiny_ovf.pack_top2_summary(
            h_huge_m, out_dtype=torch.float32
        )
        self.assertEqual(tuple(out_huge_top2.shape), (4_194_241, 4))
        self.assertEqual(int(out_huge_top2[0, 0].item()), 1)
        self.assertEqual(int(out_huge_top2[65_536, 0].item()), 1)
        self.assertEqual(int(out_huge_top2[-1, 0].item()), 1)
        out_huge_stoch = head_tiny_ovf.sample_gumbel_lse_summary(
            h_huge_m,
            temperatures=1.0,
            seed=3,
            save_hidden=True,
            out_dtype=torch.float32,
        )
        self.assertEqual(tuple(out_huge_stoch.shape), (4_194_241, 4))
        self.assertEqual(tuple(head_tiny_ovf.last_pruned_h.shape), (4_194_241, 16))
        self.assertTrue(torch.equal(head_tiny_ovf.last_pruned_h, h_huge_m))
        for row_idx in (0, 65_536, 4_194_239, 4_194_240):
            p_ovf_ref = head_tiny_ovf.materialize_single_row_probs(
                h_huge_m[row_idx], 1.0
            )
            self.assertTrue(torch.isfinite(out_huge_stoch[row_idx]).all())
            tok_ovf = int(out_huge_stoch[row_idx, 0].item())
            self.assertAlmostEqual(
                float(out_huge_stoch[row_idx, 1].item()),
                float(p_ovf_ref[tok_ovf].item()),
                places=5,
            )
            self.assertAlmostEqual(
                float(out_huge_stoch[row_idx, 2].item()),
                float(p_ovf_ref.max().item()),
                places=5,
            )
        # Verify global row_offset preserves bit-exact Philox RNG continuity across
        # the real 65,536 overflow chunk boundary (unchunked M=65,552 vs chunked M=4,194,256).
        w_tie_ovf = torch.zeros((16, 16), device=dev, dtype=torch.bfloat16)
        head_tie_ovf = SpecFP8LMHead(w_tie_ovf, max_rows=16, use_tma=False)
        h_tie_m = torch.ones((1, 16), device=dev, dtype=torch.bfloat16).expand(
            4_194_256, 16
        )
        out_tie_stoch = head_tie_ovf.sample_gumbel_lse_summary(
            h_tie_m,
            temperatures=1.0,
            seed=99,
            save_hidden=False,
            out_dtype=torch.float32,
        )
        out_tie_ref = head_tie_ovf.sample_gumbel_lse_summary(
            h_tie_m[:65_552],
            temperatures=1.0,
            seed=99,
            save_hidden=False,
            out_dtype=torch.float32,
        )
        self.assertTrue(torch.equal(out_tie_stoch[:65_552], out_tie_ref))
        self.assertFalse(
            torch.equal(out_tie_stoch[:16, 0], out_tie_stoch[65_536:65_552, 0])
        )
        self.assertFalse(
            torch.equal(out_tie_stoch[:16, 0], out_tie_stoch[4_194_240:4_194_256, 0])
        )

        # R8-A2b-3 & R9-A2b-1..3: reject storage overlap between contiguous out /
        # hidden_snapshot_out and live inputs or internal replay buffers across ALL
        # output-producing methods, isolate implicit eager snapshots on overlap, and
        # accept disjoint backing-slab views.
        w_ov = torch.randn((32, 16), device=dev, dtype=torch.bfloat16)
        head_ov = SpecFP8LMHead(w_ov, max_rows=16, use_tma=False)
        h_ov = torch.randn((8, 16), device=dev, dtype=torch.bfloat16)
        buf_ov = torch.full((8, 4), 2.0, dtype=torch.float32, device=dev)
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov,
                inv_temperatures=buf_ov.view(-1)[:8],
                seed=7,
                out=buf_ov,
                out_dtype=torch.float32,
            )
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov,
                temperatures=buf_ov.view(-1)[:8],
                seed=7,
                out=buf_ov,
                out_dtype=torch.float32,
            )
        h_alias_slab = torch.zeros((8, 16), dtype=torch.bfloat16, device=dev)
        out_alias_h = h_alias_slab.view(torch.float32).view(-1)[:32].view(8, 4)
        self.assertTrue(out_alias_h.is_contiguous())
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.pack_top2_summary(
                h_alias_slab, out=out_alias_h, out_dtype=torch.float32
            )
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_alias_slab,
                temperatures=1.0,
                seed=7,
                out=out_alias_h,
                out_dtype=torch.float32,
            )
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov,
                temperatures=1.0,
                seed=7,
                hidden_snapshot_out=h_ov,
                out_dtype=torch.float32,
            )
        snap_alias_slab = torch.zeros((8, 16), dtype=torch.bfloat16, device=dev)
        out_alias_snap = snap_alias_slab.view(torch.float32).view(-1)[:32].view(8, 4)
        self.assertTrue(out_alias_snap.is_contiguous())
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov,
                temperatures=1.0,
                seed=7,
                out=out_alias_snap,
                hidden_snapshot_out=snap_alias_slab,
                out_dtype=torch.float32,
            )
        # Independent replay-buffer protection (temperatures=1.0 so inv_temp_buf is not active).
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov[:1],
                temperatures=1.0,
                seed=7,
                out=head_ov.inv_temp_buf[:4].view(1, 4),
                out_dtype=torch.float32,
            )
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.sample_gumbel_lse_summary(
                h_ov[:1],
                temperatures=1.0,
                seed=7,
                hidden_snapshot_out=head_ov.inv_temp_buf[:8]
                .view(torch.bfloat16)
                .view(1, 16),
                out_dtype=torch.float32,
            )
        # R9-A2b-1: greedy and rollback outputs must also reject replay-buffer overlap.
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.pack_top2_summary(
                h_ov[:1],
                out=head_ov.inv_temp_buf[:4].view(1, 4),
                out_dtype=torch.float32,
            )
        w_ov4 = torch.randn((4, 16), device=dev, dtype=torch.bfloat16)
        head_ov4 = SpecFP8LMHead(w_ov4, max_rows=8, use_tma=False)
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov4.materialize_single_row_logits(
                h_ov[0], out=head_ov4.inv_temp_buf[:4]
            )
        logits_slab = torch.zeros((32,), dtype=torch.float32, device=dev)
        with self.assertRaisesRegex(ValueError, "must not alias"):
            head_ov.materialize_single_row_logits(
                logits_slab[:8].view(torch.bfloat16), out=logits_slab
            )
        # R9-A2b-2: implicit eager snapshot (head_ov.last_pruned_h) must be isolated
        # when caller out or inv_temperatures aliases scratch.last_pruned_h.
        _ = head_ov.sample_gumbel_lse_summary(
            h_ov, temperatures=1.0, seed=5, save_hidden=True, out_dtype=torch.float32
        )
        h_ov2 = torch.randn((8, 16), device=dev, dtype=torch.bfloat16)
        ref_ov2_t1 = head_ov.sample_gumbel_lse_summary(
            h_ov2, temperatures=1.0, seed=17, save_hidden=False, out_dtype=torch.float32
        )
        out_from_snap = head_ov.last_pruned_h[:4].view(torch.float32).view(8, 4)
        got_from_snap = head_ov.sample_gumbel_lse_summary(
            h_ov2,
            temperatures=1.0,
            seed=17,
            save_hidden=True,
            out=out_from_snap,
            out_dtype=torch.float32,
        )
        self.assertTrue(torch.equal(got_from_snap, ref_ov2_t1))
        self.assertTrue(torch.equal(head_ov.last_pruned_h[:8], h_ov2))
        # Re-prime scratch.last_pruned_h and pass inv_temperatures aliasing it.
        _ = head_ov.sample_gumbel_lse_summary(
            h_ov, temperatures=1.0, seed=5, save_hidden=True, out_dtype=torch.float32
        )
        inv_t_from_snap = head_ov.last_pruned_h[0, :16].view(torch.float32)[:8]
        inv_t_from_snap.fill_(2.5)
        ref_ov2_inv = head_ov.sample_gumbel_lse_summary(
            h_ov2,
            inv_temperatures=torch.full((8,), 2.5, dtype=torch.float32, device=dev),
            seed=19,
            save_hidden=False,
            out_dtype=torch.float32,
        )
        got_inv_snap = head_ov.sample_gumbel_lse_summary(
            h_ov2,
            inv_temperatures=inv_t_from_snap,
            seed=19,
            save_hidden=True,
            out_dtype=torch.float32,
        )
        self.assertTrue(torch.equal(got_inv_snap, ref_ov2_inv))
        self.assertTrue(
            torch.equal(
                inv_t_from_snap, torch.full((8,), 2.5, dtype=torch.float32, device=dev)
            )
        )
        self.assertTrue(torch.equal(head_ov.last_pruned_h[:8], h_ov2))
        # Disjoint slices from the same backing slabs succeed cleanly.
        slab_h_ok = torch.randn((16, 16), dtype=torch.bfloat16, device=dev)
        slab_o_ok = torch.full((12, 4), 2.0, dtype=torch.float32, device=dev)
        out_disj = head_ov.sample_gumbel_lse_summary(
            slab_h_ok[:8],
            inv_temperatures=slab_o_ok[8:].view(-1)[:8],
            seed=11,
            hidden_snapshot_out=slab_h_ok[8:],
            out=slab_o_ok[:8],
            out_dtype=torch.float32,
        )
        ref_disj = head_ov.sample_gumbel_lse_summary(
            slab_h_ok[:8],
            inv_temperatures=slab_o_ok[8:].view(-1)[:8],
            seed=11,
            save_hidden=False,
            out_dtype=torch.float32,
        )
        self.assertTrue(torch.equal(out_disj, ref_disj))
        self.assertTrue(torch.equal(slab_h_ok[8:], slab_h_ok[:8]))


@unittest.skipUnless(
    torch.cuda.is_available(), "BiSpec tree walk Triton kernels require CUDA"
)
class TestBiSpecFilterTreeWalkKernels(CustomTestCase):
    def test_greedy_walk_float32_evict_mask_frozen_and_cuda_graph(self):
        dev = torch.device("cuda")
        # Batch of 2 requests, tree_width=5:
        # Req 0 (active, cap=4): 0(tok=5)->pred=7 -> child 2(tok=7)->pred=40 -> child 3(tok=40)->pred=209(EOS)
        # Req 1 (frozen, cap=0): walk_len=0, all 5 slots marked evicted.
        summary_f32 = torch.zeros((2, 5, 4), device=dev, dtype=torch.float32)
        summary_f32[0, 0] = torch.tensor([7.0, 19.0, 0.25, 4.0])
        summary_f32[0, 2] = torch.tensor([40.0, 31.0, 3.0, 5.0])
        summary_f32[0, 3] = torch.tensor([209.0, 12.0, 5.0, 6.0])
        summary_f32[0, 1] = torch.tensor([88.0, 11.0, 1.0, 2.0])  # hedge child of root

        draft_tokens = torch.tensor(
            [[5, 19, 7, 40, 99], [1, 2, 3, 4, 5]], device=dev, dtype=torch.int64
        )
        rnt = torch.tensor([[1, -1, 3, -1, -1], [1, -1, -1, -1, -1]], device=dev)
        rns = torch.tensor([[-1, 2, -1, -1, -1], [-1, -1, -1, -1, -1]], device=dev)
        walk_caps = torch.tensor([4, 0], device=dev, dtype=torch.int32)
        eos_tokens = torch.tensor(
            [200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
            device=dev,
            dtype=torch.int32,
        )

        # Also test bispec_top2_logits_summary float32 output compatibility.
        tiny_logits = torch.full((2, 64), -5.0, device=dev, dtype=torch.bfloat16)
        tiny_logits[0, 7] = 4.0
        tiny_logits[0, 19] = 3.0
        tiny_sum_f32 = bispec_top2_logits_summary(tiny_logits, out_dtype=torch.float32)
        self.assertEqual(tiny_sum_f32.dtype, torch.float32)
        self.assertEqual(int(tiny_sum_f32[0, 0].item()), 7)
        self.assertEqual(int(tiny_sum_f32[0, 1].item()), 19)

        # Preallocated buffers for CUDA Graph replay.
        bufs = {
            "nodes": torch.empty((2, 4), dtype=torch.int32, device=dev),
            "tokens": torch.empty((2, 4), dtype=torch.int32, device=dev),
            "preds": torch.empty((2, 4), dtype=torch.int32, device=dev),
            "walk_len": torch.empty((2,), dtype=torch.int32, device=dev),
            "min_margin": torch.empty((2,), dtype=torch.float32, device=dev),
            "weakest_loc": torch.empty((2,), dtype=torch.int32, device=dev),
            "hedge_token": torch.empty((2,), dtype=torch.int32, device=dev),
            "hedge_next": torch.empty((2,), dtype=torch.int32, device=dev),
            "reached_eos": torch.empty((2,), dtype=torch.int32, device=dev),
            "evict_mask": torch.empty((10,), dtype=torch.uint8, device=dev),
        }
        # Warmup before CUDA graph capture.
        bispec_filter_tree_walk(
            summary_f32,
            draft_tokens,
            rnt,
            rns,
            walk_caps,
            eos_tokens,
            num_eos=10,
            tree_width=5,
            max_walk=4,
            return_hedge_next=True,
            return_evict_mask=True,
            out_bufs=bufs,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = bispec_filter_tree_walk(
                summary_f32,
                draft_tokens,
                rnt,
                rns,
                walk_caps,
                eos_tokens,
                num_eos=10,
                tree_width=5,
                max_walk=4,
                return_hedge_next=True,
                return_evict_mask=True,
                out_bufs=bufs,
            )
        g.replay()
        (
            nodes,
            toks,
            preds,
            wlens,
            min_m,
            weak_loc,
            hedge_tok,
            hit_eos,
            hedge_nxt,
            evict,
        ) = out

        self.assertEqual(wlens.tolist(), [3, 0])
        self.assertEqual(nodes[0, :3].tolist(), [0, 2, 3])
        self.assertEqual(toks[0, :3].tolist(), [5, 7, 40])
        self.assertEqual(preds[0, :3].tolist(), [7, 40, 209])
        self.assertAlmostEqual(float(min_m[0].item()), 0.25, places=5)
        self.assertEqual(int(weak_loc[0].item()), 0)
        self.assertEqual(int(hedge_tok[0].item()), 19)
        self.assertEqual(int(hedge_nxt[0].item()), 88)
        self.assertEqual(hit_eos.tolist(), [1, 0])
        # Walked nodes {0, 2, 3} kept (0); nodes {1, 4} and all frozen req 1 slots evicted (1).
        self.assertEqual(evict.tolist(), [0, 1, 0, 0, 1, 1, 1, 1, 1, 1])

        # Mutate inputs in-place and replay the captured graph to confirm outputs refresh
        # cleanly (not stale values left over from warmup).
        walk_caps.copy_(torch.tensor([1, 1], device=dev, dtype=torch.int32))
        summary_f32[1, 0] = torch.tensor([200.0, 9.0, 0.5, 3.0], device=dev)
        g.replay()
        self.assertEqual(wlens.tolist(), [1, 1])
        self.assertEqual(nodes[0, :1].tolist(), [0])
        self.assertEqual(nodes[1, :1].tolist(), [0])
        self.assertEqual(hit_eos.tolist(), [0, 1])
        self.assertEqual(evict.tolist(), [0, 1, 1, 1, 1, 0, 1, 1, 1, 1])

    def test_stochastic_walk_signal_evict_mask_cyclic_bounds_and_cuda_graph(self):
        dev = torch.device("cuda")
        # Req 0: valid 3-step walk hitting EOS at step 2; min_ptop1=0.35, min_qch=0.20
        # Req 1: cyclic sibling link (1 <-> 2) + OOB sentinel -> terminates after root (len=1)
        # Req 2: frozen (cap=0) -> len=0, all slots evicted
        stoch = torch.zeros((3, 4, 4), device=dev, dtype=torch.float64)
        stoch[0, 0] = torch.tensor([11.0, 0.45, 0.60, 2.0])
        stoch[0, 2] = torch.tensor([22.0, 0.20, 0.35, 1.5])
        stoch[0, 3] = torch.tensor([209.0, 0.80, 0.80, 3.0])
        stoch[1, 0] = torch.tensor([77.0, 0.50, 0.55, 1.0])

        draft = torch.tensor(
            [[10, 99, 11, 22], [5, 88, 89, 90], [1, 2, 3, 4]],
            device=dev,
            dtype=torch.int64,
        )
        rnt = torch.tensor(
            [[1, -1, 3, -1], [1, -1, -1, -1], [1, -1, -1, -1]], device=dev
        )
        rns = torch.tensor(
            [[-1, 2, 99, -1], [-1, 2, 1, -1], [-1, -1, -1, -1]], device=dev
        )
        caps = torch.tensor([4, 4, 0], device=dev, dtype=torch.int32)
        eos = torch.tensor(
            [200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
            device=dev,
            dtype=torch.int32,
        )

        # Verify both float64 and float32 summaries under CUDA Graph replay.
        for summary_t in (stoch, stoch.float()):
            _ = bispec_filter_tree_walk_stoch(
                summary_t,
                draft,
                rnt,
                rns,
                caps,
                eos,
                num_eos=10,
                tree_width=4,
                max_walk=4,
                return_evict_mask=True,
            )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                (
                    nodes,
                    toks,
                    preds,
                    qch,
                    wlens,
                    min_p1,
                    min_q,
                    hit_eos,
                    evict,
                ) = bispec_filter_tree_walk_stoch(
                    summary_t,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=10,
                    tree_width=4,
                    max_walk=4,
                    return_evict_mask=True,
                )
            g.replay()

            self.assertEqual(wlens.tolist(), [3, 1, 0])
            self.assertEqual(nodes[0, :3].tolist(), [0, 2, 3])
            self.assertEqual(toks[0, :3].tolist(), [10, 11, 22])
            self.assertEqual(preds[0, :3].tolist(), [11, 22, 209])
            torch.testing.assert_close(
                qch[0, :3].cpu(),
                torch.tensor([0.45, 0.20, 0.80], dtype=torch.float64),
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertAlmostEqual(float(min_p1[0].item()), 0.35, places=5)
            self.assertAlmostEqual(float(min_q[0].item()), 0.20, places=5)
            self.assertAlmostEqual(float(min_p1[2].item()), 99.0, places=5)
            self.assertEqual(hit_eos.tolist(), [1, 0, 0])
            self.assertEqual(
                evict.tolist(),
                [0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            )

    def test_tree_walk_distinct_output_strides_and_validation(self):
        dev = torch.device("cuda")
        summary = torch.zeros((2, 4, 4), device=dev, dtype=torch.float32)
        summary[0, 0] = torch.tensor([11.0, 12.0, 1.0, 5.0])
        summary[0, 1] = torch.tensor([13.0, 14.0, 0.5, 4.0])
        summary[1, 0] = torch.tensor([21.0, 22.0, 0.8, 5.0])
        summary[1, 2] = torch.tensor([23.0, 24.0, 0.2, 4.0])

        draft = torch.tensor([[10, 11, 99, 98], [20, 97, 21, 96]], device=dev)
        rnt = torch.tensor([[1, -1, -1, -1], [2, -1, -1, -1]], device=dev)
        rns = torch.full((2, 4), -1, device=dev)
        caps = torch.tensor([4, 4], device=dev, dtype=torch.int32)
        eos = torch.tensor([999], device=dev, dtype=torch.int32)

        # Oversized nodes [2, 16] paired with freshly allocated [2, 4] tokens/preds/q_chosen
        # must use distinct strides without OOB writes, populate partial_bufs for eager reuse,
        # and still raise ValueError if reused for a larger batch size.
        partial_bufs = {"nodes": torch.full((2, 16), -7, dtype=torch.int32, device=dev)}
        nodes, toks, preds, wlens, *_ = bispec_filter_tree_walk(
            summary,
            draft,
            rnt,
            rns,
            caps,
            eos,
            num_eos=1,
            tree_width=4,
            max_walk=4,
            out_bufs=partial_bufs,
        )
        self.assertEqual(wlens.tolist(), [2, 2])
        self.assertEqual(nodes[0, :2].tolist(), [0, 1])
        self.assertEqual(nodes[1, :2].tolist(), [0, 2])
        self.assertEqual(toks[1, :2].tolist(), [20, 21])
        self.assertEqual(preds[1, :2].tolist(), [21, 23])
        self.assertIn("tokens", partial_bufs)
        self.assertIn("preds", partial_bufs)
        self.assertIn("walk_len", partial_bufs)
        toks_ptr = partial_bufs["tokens"].data_ptr()
        nodes2, toks2, *_ = bispec_filter_tree_walk(
            summary,
            draft,
            rnt,
            rns,
            caps,
            eos,
            num_eos=1,
            tree_width=4,
            max_walk=4,
            out_bufs=partial_bufs,
        )
        self.assertEqual(toks2.data_ptr(), toks_ptr)
        self.assertTrue(torch.equal(nodes2, nodes))

        # Reusing bs=2 partial_bufs for bs=3 must still raise ValueError (strict validation).
        with self.assertRaises(ValueError):
            bispec_filter_tree_walk(
                torch.zeros((3, 4, 4), device=dev, dtype=torch.float32),
                torch.zeros((3, 4), device=dev, dtype=torch.int32),
                torch.full((3, 4), -1, device=dev, dtype=torch.int32),
                torch.full((3, 4), -1, device=dev, dtype=torch.int32),
                torch.ones((3,), device=dev, dtype=torch.int32),
                eos,
                num_eos=1,
                tree_width=4,
                max_walk=4,
                out_bufs=partial_bufs,
            )

        # P2-5: active greedy walk with margin >= 99.0 (100.0 and +inf) must initialize
        # min_margin / weakest_loc / hedge_token from step 0 rather than sentinel 99.0 / -1.
        hi_sum = torch.zeros((2, 4, 4), device=dev, dtype=torch.float32)
        hi_sum[0, 0] = torch.tensor([50.0, 51.0, 100.0, 100.0])
        hi_sum[1, 0] = torch.tensor([60.0, 61.0, float("inf"), 2.0])
        _, _, _, hi_lens, hi_min_m, hi_wloc, hi_hedge, _ = bispec_filter_tree_walk(
            hi_sum,
            draft,
            torch.full((2, 4), -1, device=dev, dtype=torch.int32),
            rns,
            torch.tensor([1, 1], device=dev, dtype=torch.int32),
            eos,
            num_eos=1,
            tree_width=4,
            max_walk=4,
        )
        self.assertEqual(hi_lens.tolist(), [1, 1])
        self.assertEqual(float(hi_min_m[0].item()), 100.0)
        self.assertTrue(math.isinf(float(hi_min_m[1].item())))
        self.assertEqual(hi_wloc.tolist(), [0, 0])
        self.assertEqual(hi_hedge.tolist(), [51, 61])

        # P1-3: input shape/capacity/device validation in BOTH greedy and stochastic walks.
        for walk_fn in (bispec_filter_tree_walk, bispec_filter_tree_walk_stoch):
            # Short walk_caps (length 1 < bs=2)
            with self.assertRaises(ValueError):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps[:1],
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                )
            # Short summary (only 1 request < bs=2)
            with self.assertRaises(ValueError):
                walk_fn(
                    summary[:1],
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                )
            # Short draft_tokens
            with self.assertRaises(ValueError):
                walk_fn(
                    summary,
                    draft[:1],
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                )
            # Undersized retrieve_next_sibling
            with self.assertRaises(ValueError):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns[:1],
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                )
            # R5-5: reject float/bool metadata tensors and non-1D eos_tokens even when num_eos=0.
            for bad_args in (
                (draft.float(), rnt, rns, caps, eos, 1),
                (draft.bool(), rnt, rns, caps, eos, 1),
                (draft, rnt.float(), rns, caps, eos, 1),
                (draft, rnt, rns.float(), caps, eos, 1),
                (draft, rnt, rns, caps.float(), eos, 1),
                (draft, rnt, rns, caps.bool(), eos, 1),
                (draft, rnt, rns, caps, eos.float(), 1),
                (draft, rnt, rns, caps, eos.view(1, 1), 0),
            ):
                with self.assertRaises(ValueError):
                    walk_fn(
                        summary,
                        bad_args[0],
                        bad_args[1],
                        bad_args[2],
                        bad_args[3],
                        bad_args[4],
                        num_eos=bad_args[5],
                        tree_width=4,
                        max_walk=4,
                    )

        # P2-6: float32 bispec_top2_logits_summary rejects vocab_size > 2^24.
        with self.assertRaises(ValueError):
            bispec_top2_logits_summary(
                torch.zeros((1,), device=dev, dtype=torch.float32).expand(
                    1, (1 << 24) + 2
                ),
                out_dtype=torch.float32,
            )

        # R5-10: FP64 input logits preserve full double precision during Top-2 selection.
        f64_close = torch.tensor(
            [[1.0, 1.0 + 2.0**-30]], device=dev, dtype=torch.float64
        )
        s_f64_close = bispec_top2_logits_summary(f64_close, out_dtype=torch.float64)
        self.assertEqual(int(s_f64_close[0, 0].item()), 1)
        self.assertEqual(int(s_f64_close[0, 1].item()), 0)
        self.assertAlmostEqual(float(s_f64_close[0, 2].item()), 2.0**-30, places=15)

        # R5-11: V=67,108,864 exceeds 65535*1024; strided tile loop stays within grid.y limit,
        # AND non-constant multi-tile peak past tile 1024 (V=2,000,000) is selected accurately.
        huge_exp = torch.tensor([1.5], device=dev, dtype=torch.float32).expand(
            1, 67_108_864
        )
        s_huge = bispec_top2_logits_summary(huge_exp, out_dtype=torch.float64)
        self.assertEqual(int(s_huge[0, 0].item()), 0)
        self.assertEqual(int(s_huge[0, 1].item()), 1)
        self.assertEqual(float(s_huge[0, 2].item()), 0.0)
        self.assertEqual(float(s_huge[0, 3].item()), 1.5)
        late_peak = torch.zeros((1, 2_000_000), device=dev, dtype=torch.float32)
        late_peak[0, 1_500_007] = 5.0
        late_peak[0, 1_999_999] = 8.0
        s_late = bispec_top2_logits_summary(late_peak, out_dtype=torch.float64)
        self.assertEqual(int(s_late[0, 0].item()), 1_999_999)
        self.assertEqual(int(s_late[0, 1].item()), 1_500_007)
        self.assertAlmostEqual(float(s_late[0, 2].item()), 3.0, places=5)

        # R6-12: FP32 [2^127, -2^127] widens to FP64 before subtraction -> finite margin 2^128.
        f32_wide = torch.tensor(
            [[2.0**127, -(2.0**127)]], device=dev, dtype=torch.float32
        )
        s_f32_wide = bispec_top2_logits_summary(f32_wide, out_dtype=torch.float64)
        self.assertTrue(torch.isfinite(s_f32_wide).all())
        self.assertEqual(int(s_f32_wide[0, 0].item()), 0)
        self.assertEqual(int(s_f32_wide[0, 1].item()), 1)
        self.assertAlmostEqual(
            float(s_f32_wide[0, 2].item()) / (2.0**128), 1.0, places=6
        )

        # R6-13: FP64 greedy walk preserves FP64 margin precision ([1+2^-30, 1] -> weakest=1).
        f64_walk_sum = torch.zeros((1, 2, 4), device=dev, dtype=torch.float64)
        f64_walk_sum[0, 0] = torch.tensor(
            [11.0, 50.0, 1.0 + 2.0**-30, 4.0], dtype=torch.float64
        )
        f64_walk_sum[0, 1] = torch.tensor([12.0, 60.0, 1.0, 4.0], dtype=torch.float64)
        _, _, _, wl_f64, _, wloc_f64, htok_f64, _ = bispec_filter_tree_walk(
            f64_walk_sum,
            torch.tensor([[10, 11]], dtype=torch.int32, device=dev),
            torch.tensor([[1, -1]], dtype=torch.int32, device=dev),
            torch.tensor([[-1, -1]], dtype=torch.int32, device=dev),
            torch.tensor([2], dtype=torch.int32, device=dev),
            torch.tensor([999], dtype=torch.int32, device=dev),
            num_eos=1,
            tree_width=2,
            max_walk=2,
        )
        self.assertEqual(wl_f64.tolist(), [2])
        self.assertEqual(wloc_f64.tolist(), [1])
        self.assertEqual(htok_f64.tolist(), [60])

        # R6-16: int64 metadata (cap=2^32, child=2^32+1, sibling=2^32+2, draft=2^32+7,
        # eos=2^32+7) must compare in int64 without silently wrapping to int32 in BOTH walks.
        r616_sum = torch.zeros((1, 2, 4), device=dev, dtype=torch.float64)
        r616_sum[0, 0] = torch.tensor([7.0, 0.5, 0.5, 1.0], dtype=torch.float64)
        r616_draft = torch.tensor([[5, 7]], dtype=torch.int64, device=dev)
        r616_rnt = torch.tensor([[(1 << 32) + 1, -1]], dtype=torch.int64, device=dev)
        r616_rns = torch.tensor([[-1, -1]], dtype=torch.int64, device=dev)
        r616_caps = torch.tensor([1 << 32], dtype=torch.int64, device=dev)
        r616_eos = torch.tensor([(1 << 32) + 7], dtype=torch.int64, device=dev)
        _, _, _, wl_g64, _, _, _, eos_g64 = bispec_filter_tree_walk(
            r616_sum,
            r616_draft,
            r616_rnt,
            r616_rns,
            r616_caps,
            r616_eos,
            num_eos=1,
            tree_width=2,
            max_walk=2,
        )
        self.assertEqual(wl_g64.tolist(), [1])
        self.assertEqual(eos_g64.tolist(), [0])
        _, _, _, _, wl_s64, _, _, eos_s64 = bispec_filter_tree_walk_stoch(
            r616_sum,
            r616_draft,
            r616_rnt,
            r616_rns,
            r616_caps,
            r616_eos,
            num_eos=1,
            tree_width=2,
            max_walk=2,
        )
        self.assertEqual(wl_s64.tolist(), [1])
        self.assertEqual(eos_s64.tolist(), [0])
        # Oversized draft_token=(1<<32)+7 and sibling=(1<<32)+2 must NOT wrap in int32.
        r616_draft_hi = torch.tensor(
            [[5, (1 << 32) + 7]], dtype=torch.int64, device=dev
        )
        r616_rnt_ok = torch.tensor([[1, -1]], dtype=torch.int64, device=dev)
        r616_rns_ok = torch.tensor([[-1, -1]], dtype=torch.int64, device=dev)
        _, _, _, wl_g64_tok, _, _, _, _ = bispec_filter_tree_walk(
            r616_sum,
            r616_draft_hi,
            r616_rnt_ok,
            r616_rns_ok,
            r616_caps,
            r616_eos,
            num_eos=1,
            tree_width=2,
            max_walk=2,
        )
        self.assertEqual(wl_g64_tok.tolist(), [1])
        _, _, _, _, wl_s64_tok, _, _, _ = bispec_filter_tree_walk_stoch(
            r616_sum,
            r616_draft_hi,
            r616_rnt_ok,
            r616_rns_ok,
            r616_caps,
            r616_eos,
            num_eos=1,
            tree_width=2,
            max_walk=2,
        )
        self.assertEqual(wl_s64_tok.tolist(), [1])
        # Sibling=(1<<32)+2 on tree_width=3: int32 wrap would jump to node 2 (draft=7, wl=2);
        # exact int64 bounds check stops at wl=1 in both greedy and stochastic walks.
        r616_sum3 = torch.zeros((1, 3, 4), dtype=torch.float32, device=dev)
        r616_sum3[0, 0] = torch.tensor([7.0, 8.0, 1.0, 5.0])
        r616_draft3 = torch.tensor([[5, 99, 7]], dtype=torch.int64, device=dev)
        r616_rnt3 = torch.tensor([[1, -1, -1]], dtype=torch.int64, device=dev)
        r616_rns3 = torch.tensor(
            [[-1, (1 << 32) + 2, -1]], dtype=torch.int64, device=dev
        )
        r616_caps3 = torch.tensor([3], dtype=torch.int32, device=dev)
        _, _, _, wl_g64_sib, _, _, _, _ = bispec_filter_tree_walk(
            r616_sum3,
            r616_draft3,
            r616_rnt3,
            r616_rns3,
            r616_caps3,
            r616_eos,
            num_eos=1,
            tree_width=3,
            max_walk=3,
        )
        self.assertEqual(wl_g64_sib.tolist(), [1])
        _, _, _, _, wl_s64_sib, _, _, _ = bispec_filter_tree_walk_stoch(
            r616_sum3,
            r616_draft3,
            r616_rnt3,
            r616_rns3,
            r616_caps3,
            r616_eos,
            num_eos=1,
            tree_width=3,
            max_walk=3,
        )
        self.assertEqual(wl_s64_sib.tolist(), [1])

        # R6-17, R7-10, R8-P1-3, R8-P2-7 & R9-A2a-walk P1/P2: reject overlapping storage
        # across distinct out_bufs keys, original noncontiguous live inputs (before
        # .contiguous() normalization), and DLPack-rebased physical aliases, while
        # ACCEPTING disjoint strided views (including finite unequal strides and 3D split).
        shared_buf = torch.zeros((2, 4), dtype=torch.int32, device=dev)
        dl_slab = torch.zeros((3, 4), dtype=torch.int32, device=dev)
        dl_alias = torch.utils.dlpack.from_dlpack(
            torch.utils.dlpack.to_dlpack(dl_slab[1:])
        )
        self.assertTrue(_tensors_overlap(dl_slab[:2], dl_alias))
        slab_col = torch.zeros((2, 8), dtype=torch.int32, device=dev)
        slab_row = torch.zeros((4, 4), dtype=torch.int32, device=dev)
        slab_unequal = torch.zeros((3, 8), dtype=torch.int32, device=dev)
        self.assertFalse(_tensors_overlap(slab_unequal[:2, :4], slab_unequal[::2, 4:]))
        slab_fin = torch.zeros((5, 4), dtype=torch.int32, device=dev)
        self.assertFalse(_tensors_overlap(slab_fin[:4:2], slab_fin[1::3]))
        self.assertTrue(_tensors_overlap(slab_fin[:4:2], slab_fin[2::2]))
        slab_3d_w = torch.zeros((2, 2, 32), dtype=torch.bfloat16, device=dev)
        self.assertFalse(_tensors_overlap(slab_3d_w[:, :, :16], slab_3d_w[:, :, 16:]))
        for walk_fn in (bispec_filter_tree_walk, bispec_filter_tree_walk_stoch):
            with self.assertRaisesRegex(ValueError, "alias"):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": shared_buf, "tokens": shared_buf},
                )
            with self.assertRaisesRegex(ValueError, "alias"):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": dl_slab[:2], "tokens": dl_alias},
                )
            # R9-A2a-walk P1 & R10 P1: noncontiguous / huge-expanded walk_caps aliasing
            # out_bufs["nodes"] must be caught BEFORE any .contiguous() copy allocates
            # memory (no 16 GiB OOM on expand(1<<32), no caller buffer corruption).
            nodes_nc = torch.ones((2, 4), dtype=torch.int32, device=dev)
            walk_caps_nc = nodes_nc[:, 0]
            self.assertFalse(walk_caps_nc.is_contiguous())
            with self.assertRaisesRegex(ValueError, "aliases live input"):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    walk_caps_nc,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": nodes_nc},
                )
            self.assertEqual(walk_caps_nc.tolist(), [1, 1])
            walk_caps_huge = nodes_nc[0, :1].expand(1 << 32)
            bad_partial_bufs = {"nodes": nodes_nc}
            with self.assertRaisesRegex(ValueError, "aliases live input"):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    walk_caps_huge,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs=bad_partial_bufs,
                )
            self.assertEqual(list(bad_partial_bufs.keys()), ["nodes"])
            # R11-A2a-walk P1-1: partial out_bufs aliasing an input must reject BEFORE
            # allocating missing buffers (bs=65536, max_walk=65536 -> no 16 GiB nodes
            # allocation and caller dict remains untouched).
            big_bs = 65536
            big_caps = torch.ones((big_bs,), dtype=torch.int32, device=dev)
            bad_big_bufs = {"walk_len": big_caps}
            with self.assertRaisesRegex(ValueError, "aliases live input"):
                walk_fn(
                    torch.zeros((1, 2, 4), dtype=torch.float32, device=dev).expand(
                        big_bs, 2, 4
                    ),
                    torch.zeros((1, 2), dtype=torch.int64, device=dev).expand(
                        big_bs, 2
                    ),
                    torch.full((1, 2), -1, dtype=torch.int64, device=dev).expand(
                        big_bs, 2
                    ),
                    torch.full((1, 2), -1, dtype=torch.int64, device=dev).expand(
                        big_bs, 2
                    ),
                    big_caps,
                    eos,
                    num_eos=1,
                    tree_width=2,
                    max_walk=65536,
                    out_bufs=bad_big_bufs,
                )
            self.assertEqual(list(bad_big_bufs.keys()), ["walk_len"])
            draft_i32 = draft.to(torch.int32)
            with self.assertRaisesRegex(ValueError, "aliases live input"):
                walk_fn(
                    summary,
                    draft_i32,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": draft_i32},
                )
            with self.assertRaisesRegex(ValueError, "alias"):
                walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": slab_fin[:4:2], "tokens": slab_fin[2::2]},
                )
            wl_idx = 3 if walk_fn is bispec_filter_tree_walk else 4
            ref_out = walk_fn(
                summary,
                draft,
                rnt,
                rns,
                caps,
                eos,
                num_eos=1,
                tree_width=4,
                max_walk=4,
            )
            for slab_buf, n_view, t_view in (
                (slab_col, slab_col[:, :4], slab_col[:, 4:]),
                (slab_row, slab_row[::2, :], slab_row[1::2, :]),
                (slab_unequal, slab_unequal[:2, :4], slab_unequal[::2, 4:]),
                (slab_fin, slab_fin[:4:2], slab_fin[1::3]),
            ):
                slab_buf.fill_(-7)
                disj_out = walk_fn(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": n_view, "tokens": t_view},
                )
                self.assertEqual(disj_out[wl_idx].tolist(), ref_out[wl_idx].tolist())
                for r_i, wl_i in enumerate(ref_out[wl_idx].tolist()):
                    self.assertTrue(
                        torch.equal(disj_out[0][r_i, :wl_i], ref_out[0][r_i, :wl_i])
                    )
                    self.assertTrue(
                        torch.equal(disj_out[1][r_i, :wl_i], ref_out[1][r_i, :wl_i])
                    )

        s_nodes, s_toks, s_preds, s_qch, s_lens, *_ = bispec_filter_tree_walk_stoch(
            summary,
            draft,
            rnt,
            rns,
            caps,
            eos,
            num_eos=1,
            tree_width=4,
            max_walk=4,
            out_bufs={"nodes": torch.empty((2, 16), dtype=torch.int32, device=dev)},
        )
        self.assertEqual(s_lens.tolist(), [2, 2])
        self.assertEqual(s_nodes[1, :2].tolist(), [0, 2])
        self.assertEqual(s_toks[1, :2].tolist(), [20, 21])
        self.assertEqual(s_preds[1, :2].tolist(), [21, 23])
        self.assertAlmostEqual(float(s_qch[1, 1].item()), 24.0, places=4)

        # Invalid out_bufs dtype / undersized / non-unit inner stride / overlapping rows
        # (P2-A: stride=(0, 1) expanded rows) must raise ValueError.
        for bad_buf in (
            torch.empty((2, 4), dtype=torch.int64, device=dev),
            torch.empty((2, 2), dtype=torch.int32, device=dev),
            torch.empty((2, 8), dtype=torch.int32, device=dev)[:, ::2],
            torch.empty((1, 4), dtype=torch.int32, device=dev).expand(2, 4),
        ):
            with self.assertRaises(ValueError):
                bispec_filter_tree_walk(
                    summary,
                    draft,
                    rnt,
                    rns,
                    caps,
                    eos,
                    num_eos=1,
                    tree_width=4,
                    max_walk=4,
                    out_bufs={"nodes": bad_buf},
                )

        # P1-E + P2-L: bispec_top2_logits_summary handles non-unit vocab strides
        # (expanded stride=(0,0) and strided [:, ::2]) and -inf runner-up ties cleanly.
        exp_logits = torch.tensor([3.5], device=dev, dtype=torch.float32).expand(2, 8)
        s_exp = bispec_top2_logits_summary(exp_logits)
        self.assertEqual(s_exp[:, 0].tolist(), [0.0, 0.0])
        self.assertEqual(s_exp[:, 1].tolist(), [1.0, 1.0])
        self.assertEqual(s_exp[:, 2].tolist(), [0.0, 0.0])

        full_l = torch.randn((3, 2050), device=dev, dtype=torch.float32)
        strided_l = full_l[:, ::2]
        self.assertEqual(strided_l.stride(1), 2)
        self.assertTrue(
            torch.equal(
                bispec_top2_logits_summary(strided_l),
                bispec_top2_logits_summary(strided_l.contiguous()),
            )
        )

        # [2.0, -inf], [-inf, 2.0], [-inf, -inf] single-tile & multi-tile (V=1025)
        edge2 = torch.tensor(
            [
                [2.0, float("-inf")],
                [float("-inf"), 2.0],
                [float("-inf"), float("-inf")],
            ],
            device=dev,
            dtype=torch.float32,
        )
        s_edge2 = bispec_top2_logits_summary(edge2)
        self.assertEqual(s_edge2[:, 0].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(s_edge2[:, 1].tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(float(s_edge2[2, 2].item()), 0.0)

        edge_mt = torch.full((2, 1025), float("-inf"), device=dev, dtype=torch.float32)
        edge_mt[0, 0] = 2.0
        edge_mt[1, 1024] = 2.0
        s_edge_mt = bispec_top2_logits_summary(edge_mt)
        self.assertEqual(s_edge_mt[:, 0].tolist(), [0.0, 1024.0])
        self.assertEqual(s_edge_mt[:, 1].tolist(), [1.0, 0.0])


def _make_branching_tree_mask_2d(
    width: int, device: torch.device, seed: int
) -> torch.Tensor:
    """Build a valid branching draft tree attention mask [width, width] (root=0)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    parents = [-1]
    for node in range(1, width):
        parents.append(int(torch.randint(0, node, (1,), generator=gen).item()))
    mask = torch.zeros((width, width), dtype=torch.bool)
    for node in range(width):
        cur = node
        while cur >= 0:
            mask[node, cur] = True
            cur = parents[cur]
    return mask.to(device)


def _build_full_and_qlen_masks(
    prefix_lens: list[int], width: int, device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    full_segs = []
    qlen_segs = []
    bit_segs = []
    indptr = [0]
    for idx, p_len in enumerate(prefix_lens):
        tree_2d = _make_branching_tree_mask_2d(width, device, seed=seed + idx * 17)
        qlen_segs.append(tree_2d.reshape(-1))
        if width <= 32:
            bit_segs.append(_pack_qlen_bits(tree_2d))
        if p_len > 0:
            seg = torch.cat(
                (torch.ones((width, p_len), dtype=torch.bool, device=device), tree_2d),
                dim=1,
            )
        else:
            seg = tree_2d
        full_segs.append(seg.reshape(-1))
        indptr.append(indptr[-1] + seg.numel())
    full_mask = torch.cat(full_segs, dim=0)
    mask_indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
    qlen_mask = torch.cat(qlen_segs, dim=0)
    bit_mask = torch.cat(bit_segs, dim=0) if bit_segs else torch.empty(0, device=device)
    return full_mask, mask_indptr, qlen_mask, bit_mask


@unittest.skipUnless(
    torch.cuda.is_available(), "BiSpec tree-verify split-KV attention requires CUDA"
)
class TestBiSpecTreeVerifySplitKVAttn(CustomTestCase):
    def test_parity_across_widths_batch_sizes_gqa_and_mixed_prefix_lens(self):
        torch.manual_seed(101)
        dev = torch.device("cuda")
        head_dim = 128
        sm_scale = 1.0 / (head_dim**0.5)

        # Cover bs in {1, 2, 4}, mixed prefix_lens [0, 19, 513, 1450],
        # W in {4, 6, 8, 12, 16, 24, 32, 48}, and G in {1, 4, 8}.
        cases = [
            (1, [513], 4, 32, 4),
            (1, [1450], 6, 32, 4),
            (2, [0, 19], 8, 32, 4),
            (2, [19, 513], 12, 16, 4),
            (4, [0, 19, 513, 1450], 16, 32, 4),
            (4, [0, 19, 513, 1450], 24, 32, 4),
            (4, [0, 19, 513, 1450], 32, 32, 4),
            (4, [0, 19, 513, 1450], 48, 32, 4),
            (2, [0, 513], 16, 8, 8),  # G=1 (MHA)
            (2, [19, 1450], 32, 16, 4),  # G=4
        ]
        for bs, prefix_lens, width, h_q, h_kv in cases:
            total_prefix = sum(prefix_lens)
            pool_size = max(64, total_prefix + 32)
            k_buf = (torch.randn((pool_size, h_kv, head_dim), device=dev) * 0.25).to(
                torch.bfloat16
            )
            v_buf = (torch.randn((pool_size, h_kv, head_dim), device=dev) * 0.25).to(
                torch.bfloat16
            )
            q = (torch.randn((bs * width, h_q, head_dim), device=dev) * 0.25).to(
                torch.bfloat16
            )
            ke = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
                torch.bfloat16
            )
            ve = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
                torch.bfloat16
            )
            qo_indptr = torch.arange(
                0, (bs + 1) * width, width, dtype=torch.int32, device=dev
            )
            kv_indptr = torch.tensor(
                [0] + [sum(prefix_lens[: i + 1]) for i in range(bs)],
                dtype=torch.int32,
                device=dev,
            )
            kv_indices = (
                torch.randperm(pool_size, device=dev, dtype=torch.int32)[:total_prefix]
                if total_prefix > 0
                else torch.empty((0,), dtype=torch.int32, device=dev)
            )
            full_mask, mask_indptr, qlen_mask, bit_mask = _build_full_and_qlen_masks(
                prefix_lens, width, dev, seed=width * 13 + bs
            )

            o_ref = torch.empty_like(q)
            extend_attention_fwd(
                q,
                ke,
                ve,
                o_ref,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                full_mask,
                True,
                mask_indptr,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )

            # 1) FULL_MASK
            o_full = torch.empty_like(q)
            ran = bispec_tree_verify_splitkv_fwd(
                q,
                ke,
                ve,
                o_full,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                full_mask,
                True,
                mask_indptr,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                mask_mode=TreeMaskMode.FULL_MASK,
            )
            self.assertTrue(ran)
            torch.testing.assert_close(
                o_full,
                o_ref,
                atol=1e-2,
                rtol=1e-2,
                msg=f"FULL_MASK mismatch for bs={bs} W={width} H_Q={h_q} H_KV={h_kv}",
            )

            # 2) QLEN_ONLY
            o_qlen = torch.empty_like(q)
            ran_q = bispec_tree_verify_splitkv_fwd(
                q,
                ke,
                ve,
                o_qlen,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                qlen_mask,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                mask_mode=TreeMaskMode.QLEN_ONLY,
            )
            self.assertTrue(ran_q)
            torch.testing.assert_close(o_qlen, o_ref, atol=1e-2, rtol=1e-2)

            # 3) QLEN_ONLY_BITPACKING (when width <= 32)
            if width <= 32:
                o_bit = torch.empty_like(q)
                ran_b = bispec_tree_verify_splitkv_fwd(
                    q,
                    ke,
                    ve,
                    o_bit,
                    k_buf,
                    v_buf,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    bit_mask,
                    True,
                    None,
                    width,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                )
                self.assertTrue(ran_b)
                torch.testing.assert_close(o_bit, o_ref, atol=1e-2, rtol=1e-2)

    def test_causal_none_mask_identity_kv_fp8_scales_and_sinks(self):
        torch.manual_seed(202)
        dev = torch.device("cuda")
        bs, width, h_q, h_kv, head_dim = 4, 16, 32, 4, 128
        prefix_lens = [0, 19, 513, 1450]
        total_prefix = sum(prefix_lens)
        sm_scale = 1.0 / (head_dim**0.5)

        q = (torch.randn((bs * width, h_q, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        ke = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        ve = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        qo_indptr = torch.arange(
            0, (bs + 1) * width, width, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.tensor(
            [0] + [sum(prefix_lens[: i + 1]) for i in range(bs)],
            dtype=torch.int32,
            device=dev,
        )
        kv_indices = torch.arange(total_prefix, dtype=torch.int32, device=dev)
        sinks = torch.randn((h_q,), device=dev, dtype=torch.float32) * 0.5

        # (a) custom_mask=None (causal chain) + identity_kv_indices=True + sinks
        k_bf16 = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        v_bf16 = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        o_ref_c = torch.empty_like(q)
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_ref_c,
            k_bf16,
            v_bf16,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sinks=sinks,
            identity_kv_indices=True,
        )
        o_got_c = torch.empty_like(q)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q,
                ke,
                ve,
                o_got_c,
                k_bf16,
                v_bf16,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sinks=sinks,
                identity_kv_indices=True,
            )
        )
        torch.testing.assert_close(o_got_c, o_ref_c, atol=1e-2, rtol=1e-2)

        # (b) FP8 KV cache + non-unit k_scale/v_scale (float & 0-d CUDA tensor) + FULL_MASK + sinks
        k_fp8 = (
            (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 2.0)
            .clamp(-400.0, 400.0)
            .to(torch.float8_e4m3fn)
        )
        v_fp8 = (
            (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 2.0)
            .clamp(-400.0, 400.0)
            .to(torch.float8_e4m3fn)
        )
        k_sc, v_sc = 0.37, 0.63
        full_mask, mask_indptr, _, _ = _build_full_and_qlen_masks(
            prefix_lens, width, dev, seed=99
        )
        o_ref_fp8 = torch.empty_like(q)
        # P1-C: on < SM89 where Triton rejects fp8e4nv pointers, materialize BF16 for the oracle.
        ref_k_fp8 = k_fp8.to(q.dtype) if fp8_loads_from_bytes() else k_fp8
        ref_v_fp8 = v_fp8.to(q.dtype) if fp8_loads_from_bytes() else v_fp8
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_ref_fp8,
            ref_k_fp8,
            ref_v_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            k_sc,
            v_sc,
            sm_scale=sm_scale,
            sinks=sinks,
            bf16_dot=True,
        )
        for ks_arg, vs_arg in (
            (k_sc, v_sc),
            (
                torch.tensor(k_sc, device=dev, dtype=torch.float32),
                torch.tensor(v_sc, device=dev, dtype=torch.float32),
            ),
        ):
            o_got_fp8 = torch.empty_like(q)
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q,
                    ke,
                    ve,
                    o_got_fp8,
                    k_fp8,
                    v_fp8,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    full_mask,
                    True,
                    mask_indptr,
                    width,
                    ks_arg,
                    vs_arg,
                    sm_scale=sm_scale,
                    sinks=sinks,
                )
            )
            torch.testing.assert_close(o_got_fp8, o_ref_fp8, atol=1e-2, rtol=1e-2)

    def test_cuda_graph_replay_with_changing_kv_and_mask_indptr(self):
        torch.manual_seed(303)
        dev = torch.device("cuda")
        bs, width, h_q, h_kv, head_dim = 4, 16, 32, 4, 128
        sm_scale = 1.0 / (head_dim**0.5)
        max_kv_len = 1600
        pool_size = bs * max_kv_len + 64

        warmup_bispec_tree_verify_attn(
            h_q,
            h_kv,
            head_dim,
            widths=(4, 16, 32),
            batch_sizes=(1, 4),
            max_bs=8,
            device=dev,
        )

        k_buf = (torch.randn((pool_size, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        v_buf = (torch.randn((pool_size, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        q = (torch.randn((bs * width, h_q, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        ke = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        ve = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.25).to(
            torch.bfloat16
        )
        o_cg = torch.empty_like(q)
        qo_indptr = torch.arange(
            0, (bs + 1) * width, width, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=dev)
        kv_indices = torch.zeros((bs * max_kv_len,), dtype=torch.int32, device=dev)
        max_mask_cells = bs * width * (max_kv_len + width)
        custom_mask = torch.zeros((max_mask_cells,), dtype=torch.bool, device=dev)
        mask_indptr = torch.zeros((bs + 1,), dtype=torch.int32, device=dev)

        def _load_step(prefix_lens: list[int], seed: int) -> None:
            tot = sum(prefix_lens)
            kv_indptr.copy_(
                torch.tensor(
                    [0] + [sum(prefix_lens[: i + 1]) for i in range(bs)],
                    dtype=torch.int32,
                    device=dev,
                )
            )
            if tot > 0:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                perm = torch.randperm(pool_size, generator=gen, dtype=torch.int32)[:tot]
                kv_indices[:tot].copy_(perm.to(dev))
            fm, mi, _, _ = _build_full_and_qlen_masks(
                prefix_lens, width, dev, seed=seed
            )
            custom_mask[: fm.numel()].copy_(fm)
            mask_indptr.copy_(mi)

        wrapped_fwd = make_bispec_tree_verify_extend_fwd(
            extend_attention_fwd, max_bs=8, mask_mode=TreeMaskMode.FULL_MASK
        )

        # Capture with initial lengths [128, 256, 384, 512].
        _load_step([128, 256, 384, 512], seed=1)
        wrapped_fwd(
            q,
            ke,
            ve,
            o_cg,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            True,
            mask_indptr,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            wrapped_fwd(
                q,
                ke,
                ve,
                o_cg,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                True,
                mask_indptr,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )

        # Replay with dramatically different prefix_lens including 0 and 1450!
        for step_seed, p_lens in (
            (11, [0, 19, 513, 1450]),
            (22, [1450, 0, 1, 64]),
            (33, [0, 0, 0, 0]),
        ):
            _load_step(p_lens, seed=step_seed)
            g.replay()
            o_ref = torch.empty_like(q)
            extend_attention_fwd(
                q,
                ke,
                ve,
                o_ref,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                True,
                mask_indptr,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )
            torch.testing.assert_close(
                o_cg,
                o_ref,
                atol=1e-2,
                rtol=1e-2,
                msg=f"CUDA Graph replay mismatch for prefix_lens={p_lens}",
            )

    def test_wrapper_delegates_unsupported_cases_to_fallback(self):
        torch.manual_seed(404)
        dev = torch.device("cuda")
        bs, width, h_q, h_kv, head_dim = 2, 8, 8, 2, 64
        prefix_lens = [32, 48]
        total_prefix = sum(prefix_lens)
        k_buf = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        v_buf = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        q = (torch.randn((bs * width, h_q, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        ke = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        ve = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        o = torch.empty_like(q)
        qo_indptr = torch.arange(
            0, (bs + 1) * width, width, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.tensor([0, 32, 80], dtype=torch.int32, device=dev)
        kv_indices = torch.arange(total_prefix, dtype=torch.int32, device=dev)
        full_mask, mask_indptr, _, _ = _build_full_and_qlen_masks(
            prefix_lens, width, dev, seed=7
        )

        base_args = (
            q,
            ke,
            ve,
            o,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
        )
        self.assertTrue(can_handle_bispec_tree_verify(*base_args))
        self.assertFalse(can_handle_bispec_tree_verify(*base_args, page_size=16))
        self.assertFalse(
            can_handle_bispec_tree_verify(*base_args, score_mod=lambda *a: a[0])
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                *base_args,
                lse_extend=torch.empty((bs * width, h_q), device=dev),
            )
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                *base_args,
                block_boundaries=torch.full((bs, 2), -1, dtype=torch.int32, device=dev),
            )
        )
        self.assertFalse(can_handle_bispec_tree_verify(*base_args, logit_cap=30.0))
        self.assertFalse(
            can_handle_bispec_tree_verify(*base_args, sliding_window_size=64)
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(*base_args, xai_temperature_len=64)
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(*base_args, skip_prefix_custom_mask=False)
        )

        # Ragged batch (q_extend.shape[0] != bs * max_len_extend) and q_head_dim != v_head_dim.
        ragged_qo = torch.tensor([0, 6, 14], dtype=torch.int32, device=dev)
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q[:14],
                ke[:14],
                ve[:14],
                o[:14],
                k_buf,
                v_buf,
                ragged_qo,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                8,
            )
        )
        v_wide = torch.empty((bs * width, h_kv, 32), dtype=torch.bfloat16, device=dev)
        v_buf_wide = torch.empty(
            (total_prefix, h_kv, 32), dtype=torch.bfloat16, device=dev
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q,
                ke,
                v_wide,
                torch.empty((bs * width, h_q, 32), dtype=torch.bfloat16, device=dev),
                k_buf,
                v_buf_wide,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                width,
            )
        )

        # End-to-end wrapper fallback on logit_cap=30.0 & lse_extend must match extend_attention_fwd.
        wrapped = make_bispec_tree_verify_extend_fwd(extend_attention_fwd)
        o_wrap = torch.empty_like(q)
        o_ref = torch.empty_like(q)
        lse_wrap = torch.empty((bs * width, h_q), dtype=torch.float32, device=dev)
        lse_ref = torch.empty((bs * width, h_q), dtype=torch.float32, device=dev)
        wrapped(
            q,
            ke,
            ve,
            o_wrap,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            1.0,
            1.0,
            logit_cap=30.0,
            lse_extend=lse_wrap,
        )
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_ref,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            1.0,
            1.0,
            logit_cap=30.0,
            lse_extend=lse_ref,
        )
        self.assertTrue(torch.equal(o_wrap, o_ref))
        self.assertTrue(torch.equal(lse_wrap, lse_ref))

    def test_compact_mask_fallback_expands_to_full_mask_safely(self):
        """Regression for P1 #4 & P2 #8: QLEN_ONLY and uint32/byte-packed QLEN_ONLY_BITPACKING
        masks must expand to FULL_MASK + mask_indptr before delegating to fallback_extend_fwd."""
        torch.manual_seed(505)
        dev = torch.device("cuda")
        bs, width, h_q, h_kv, head_dim = 2, 20, 16, 4, 64
        prefix_lens = [512, 19]
        total_prefix = sum(prefix_lens)
        sm_scale = 1.0 / (head_dim**0.5)

        k_buf = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        v_buf = (torch.randn((total_prefix, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        q = (torch.randn((bs * width, h_q, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        ke = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        ve = (torch.randn((bs * width, h_kv, head_dim), device=dev) * 0.2).to(
            torch.bfloat16
        )
        qo_indptr = torch.arange(
            0, (bs + 1) * width, width, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.tensor([0, 512, 531], dtype=torch.int32, device=dev)
        kv_indices = torch.arange(total_prefix, dtype=torch.int32, device=dev)
        full_mask, mask_indptr, qlen_mask, bit_mask_i32 = _build_full_and_qlen_masks(
            prefix_lens, width, dev, seed=19
        )
        bit_mask_u32 = bit_mask_i32.view(torch.uint32)
        bit_mask_u8 = bit_mask_i32.view(torch.uint8).contiguous()

        # Reference via extend_attention_fwd with FULL_MASK and logit_cap=30.0.
        o_ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_ref,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )

        # QLEN_ONLY + logit_cap=30.0 fallback (mask_indptr=None) must match exact reference!
        wrapped_qlen = make_bispec_tree_verify_extend_fwd(
            extend_attention_fwd, mask_mode=TreeMaskMode.QLEN_ONLY
        )
        o_qlen_fb = torch.empty_like(q)
        wrapped_qlen(
            q,
            ke,
            ve,
            o_qlen_fb,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            qlen_mask,
            True,
            None,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        self.assertTrue(torch.equal(o_qlen_fb, o_ref))

        # QLEN_ONLY_BITPACKING (uint32 and raw byte buffer): BOTH fast path AND fallback!
        o_ref_fast = torch.empty_like(q)
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_ref_fast,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
        )
        wrapped_bit = make_bispec_tree_verify_extend_fwd(
            extend_attention_fwd, mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING
        )
        for packed_in in (bit_mask_u32, bit_mask_u8):
            o_bit_fast = torch.empty_like(q)
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q,
                    ke,
                    ve,
                    o_bit_fast,
                    k_buf,
                    v_buf,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    packed_in,
                    True,
                    None,
                    width,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                )
            )
            torch.testing.assert_close(o_bit_fast, o_ref_fast, atol=1e-2, rtol=1e-2)

            o_bit_fb = torch.empty_like(q)
            wrapped_bit(
                q,
                ke,
                ve,
                o_bit_fb,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                packed_in,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                logit_cap=30.0,
            )
            self.assertTrue(torch.equal(o_bit_fb, o_ref))

        # P2-B: width=16 misaligned uint8[bs*32+1][1:] and eagle.cuh-style wider uint32[bs*16]
        # on BOTH split-KV fast path and expanded fallback.
        w16 = 16
        q16 = q[: bs * w16].contiguous()
        ke16 = ke[: bs * w16].contiguous()
        ve16 = ve[: bs * w16].contiguous()
        qo16 = torch.arange(0, (bs + 1) * w16, w16, dtype=torch.int32, device=dev)
        fm16, mi16, _, bm16 = _build_full_and_qlen_masks(prefix_lens, w16, dev, seed=71)
        bm16_bytes = bm16.view(torch.uint8).contiguous()
        pad16 = torch.zeros((bm16_bytes.numel() + 1,), dtype=torch.uint8, device=dev)
        pad16[1:].copy_(bm16_bytes)
        misaligned16 = pad16[1:]
        self.assertEqual(misaligned16.data_ptr() % 2, 1)
        wide_u32_16 = torch.zeros((bs * w16,), dtype=torch.uint32, device=dev)
        wide_u32_16.view(torch.uint8)[: bm16_bytes.numel()].copy_(bm16_bytes)
        o_ref16_fast = torch.empty_like(q16)
        extend_attention_fwd(
            q16,
            ke16,
            ve16,
            o_ref16_fast,
            k_buf,
            v_buf,
            qo16,
            kv_indptr,
            kv_indices,
            fm16,
            True,
            mi16,
            w16,
            1.0,
            1.0,
            sm_scale=sm_scale,
        )
        o_ref16_fb = torch.empty_like(q16)
        extend_attention_fwd(
            q16,
            ke16,
            ve16,
            o_ref16_fb,
            k_buf,
            v_buf,
            qo16,
            kv_indptr,
            kv_indices,
            fm16,
            True,
            mi16,
            w16,
            1.0,
            1.0,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        for packed16_in in (misaligned16, wide_u32_16):
            o_fast = torch.empty_like(q16)
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q16,
                    ke16,
                    ve16,
                    o_fast,
                    k_buf,
                    v_buf,
                    qo16,
                    kv_indptr,
                    kv_indices,
                    packed16_in,
                    True,
                    None,
                    w16,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
                )
            )
            torch.testing.assert_close(o_fast, o_ref16_fast, atol=1e-2, rtol=1e-2)
            o_fb = torch.empty_like(q16)
            wrapped_bit(
                q16,
                ke16,
                ve16,
                o_fb,
                k_buf,
                v_buf,
                qo16,
                kv_indptr,
                kv_indices,
                packed16_in,
                True,
                None,
                w16,
                1.0,
                1.0,
                sm_scale=sm_scale,
                logit_cap=30.0,
            )
            self.assertTrue(torch.equal(o_fb, o_ref16_fb))

        # P2-C: compact fallback is CUDA-graph capture/replay safe (zero capture-time syncs).
        cg_o_fb = torch.empty_like(q)
        wrapped_qlen(
            q,
            ke,
            ve,
            cg_o_fb,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            qlen_mask,
            True,
            None,
            width,
            1.0,
            1.0,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        torch.cuda.synchronize()
        g_fb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fb):
            wrapped_qlen(
                q,
                ke,
                ve,
                cg_o_fb,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                qlen_mask,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                logit_cap=30.0,
            )
        cg_o_fb.zero_()
        g_fb.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_o_fb, o_ref))

        # P1-B: sliding-window attention with non-zero skipped prefix (window_kv_offsets=[448])
        # must expand compact QLEN_ONLY and QLEN_ONLY_BITPACKING masks safely in-bounds.
        sw_w, sw_vis, sw_skip = 8, 64, 448
        q_sw = q[:sw_w].contiguous()
        ke_sw = ke[:sw_w].contiguous()
        ve_sw = ve[:sw_w].contiguous()
        qo_sw = torch.tensor([0, sw_w], dtype=torch.int32, device=dev)
        kvi_sw = torch.tensor([0, sw_vis], dtype=torch.int32, device=dev)
        kvidx_sw = torch.arange(sw_vis, dtype=torch.int32, device=dev)
        woff_sw = torch.tensor([sw_skip], dtype=torch.int32, device=dev)
        _, _, qlen_sw, bit_sw = _build_full_and_qlen_masks([sw_vis], sw_w, dev, seed=83)
        full_sw_2d = torch.ones(
            (sw_w, sw_skip + sw_vis + sw_w), dtype=torch.bool, device=dev
        )
        full_sw_2d[:, sw_skip + sw_vis :].copy_(qlen_sw.view(sw_w, sw_w))
        mi_sw = torch.tensor([0, full_sw_2d.numel()], dtype=torch.int32, device=dev)
        o_sw_ref = torch.empty_like(q_sw)
        extend_attention_fwd(
            q_sw,
            ke_sw,
            ve_sw,
            o_sw_ref,
            k_buf,
            v_buf,
            qo_sw,
            kvi_sw,
            kvidx_sw,
            full_sw_2d.reshape(-1),
            True,
            mi_sw,
            sw_w,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=sw_vis,
            window_kv_offsets=woff_sw,
        )
        for sw_wrapper, sw_mask in ((wrapped_qlen, qlen_sw), (wrapped_bit, bit_sw)):
            o_sw_got = torch.empty_like(q_sw)
            sw_wrapper(
                q_sw,
                ke_sw,
                ve_sw,
                o_sw_got,
                k_buf,
                v_buf,
                qo_sw,
                kvi_sw,
                kvidx_sw,
                sw_mask,
                True,
                None,
                sw_w,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=sw_vis,
                window_kv_offsets=woff_sw,
            )
            self.assertTrue(torch.equal(o_sw_got, o_sw_ref))

        # P2-D: padded ragged compact batch (width=8, 16 query rows, qo_indptr=[0, 6, 14])
        # must be rejected by can_handle_bispec_tree_verify (with or without extend_seq_lens_cpu).
        q_pad = q[:16].contiguous()
        ke_pad = ke[:16].contiguous()
        ve_pad = ve[:16].contiguous()
        o_pad = torch.empty_like(q_pad)
        qo_rag = torch.tensor([0, 6, 14], dtype=torch.int32, device=dev)
        qlen_8 = torch.ones((2 * 8 * 8,), dtype=torch.bool, device=dev)
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_pad,
                ke_pad,
                ve_pad,
                o_pad,
                k_buf,
                v_buf,
                qo_rag,
                kv_indptr,
                kv_indices,
                qlen_8,
                True,
                None,
                8,
                mask_mode=TreeMaskMode.QLEN_ONLY,
            )
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_pad,
                ke_pad,
                ve_pad,
                o_pad,
                k_buf,
                v_buf,
                qo_rag,
                kv_indptr,
                kv_indices,
                qlen_8,
                True,
                None,
                8,
                extend_seq_lens_cpu=[6, 8],
                mask_mode=TreeMaskMode.QLEN_ONLY,
            )
        )
        with self.assertRaises(ValueError):
            wrapped_qlen(
                q_pad,
                ke_pad,
                ve_pad,
                o_pad,
                k_buf,
                v_buf,
                qo_rag,
                kv_indptr,
                kv_indices,
                qlen_8,
                True,
                None,
                8,
                1.0,
                1.0,
                extend_seq_lens_cpu=[6, 8],
            )

        # P1-C & shortened index_select coverage with NON-SEQUENTIAL kv_indices:
        # verify active-only gathering selects the exact permuted KV slots (not [:N]),
        # and P2-O / P2-2 CUDA-tensor scales fold safely in float32 without FP16 overflow.
        total_pref = int(kv_indices.shape[0])
        oversized_slots = total_pref + 64
        k_fp8_pool = (
            torch.randn((oversized_slots, h_kv, head_dim), device=dev) * 0.5
        ).to(torch.float8_e4m3fn)
        v_fp8_pool = (
            torch.randn((oversized_slots, h_kv, head_dim), device=dev) * 0.5
        ).to(torch.float8_e4m3fn)
        # Reversed non-sequential indices strictly residing in [64 .. oversized_slots - 1]
        # so slicing [:total_pref] would read completely different slots.
        nonseq_kv_indices = torch.arange(
            oversized_slots - 1,
            oversized_slots - 1 - total_pref,
            -1,
            dtype=torch.int32,
            device=dev,
        )
        seen_fb_info: list[tuple[torch.dtype, torch.dtype, int]] = []

        def _checking_fb(*args, **kwargs):
            seen_fb_info.append((args[4].dtype, args[5].dtype, int(args[4].shape[0])))
            return extend_attention_fwd(*args, **kwargs)

        wrapped_sm80 = make_bispec_tree_verify_extend_fwd(
            _checking_fb,
            mask_mode=TreeMaskMode.QLEN_ONLY,
            _force_fp8_byte_decode=True,
        )
        # Scalar float scale -> materializes to q.dtype with active length total_pref.
        o_sm80_scalar = torch.empty_like(q)
        wrapped_sm80(
            q,
            ke,
            ve,
            o_sm80_scalar,
            k_fp8_pool,
            v_fp8_pool,
            qo_indptr,
            kv_indptr,
            nonseq_kv_indices,
            qlen_mask,
            True,
            None,
            width,
            0.5,
            0.75,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        self.assertEqual(seen_fb_info[-1], (q.dtype, q.dtype, total_pref))
        o_sm80_scalar_ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            ke,
            ve,
            o_sm80_scalar_ref,
            k_fp8_pool.to(q.dtype),
            v_fp8_pool.to(q.dtype),
            qo_indptr,
            kv_indptr,
            nonseq_kv_indices,
            full_mask,
            True,
            mask_indptr,
            width,
            0.5,
            0.75,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        self.assertTrue(torch.equal(o_sm80_scalar, o_sm80_scalar_ref))

        # CUDA tensor scales -> folds in FP32 with active length total_pref.
        k_sc_cuda = torch.tensor(0.5, device=dev, dtype=torch.float32)
        v_sc_cuda = torch.tensor(0.75, device=dev, dtype=torch.float32)
        o_sm80_fb = torch.empty_like(q)
        wrapped_sm80(
            q,
            ke,
            ve,
            o_sm80_fb,
            k_fp8_pool,
            v_fp8_pool,
            qo_indptr,
            kv_indptr,
            nonseq_kv_indices,
            qlen_mask,
            True,
            None,
            width,
            k_sc_cuda,
            v_sc_cuda,
            sm_scale=sm_scale,
            logit_cap=30.0,
        )
        self.assertEqual(seen_fb_info[-1], (torch.float32, torch.float32, total_pref))
        torch.testing.assert_close(o_sm80_fb, o_sm80_scalar_ref, atol=2e-2, rtol=2e-2)

        # P2-2: FP16 fallback with prefix FP8 v=448 * CUDA v_scale=256 (=114,688 > FP16 max)
        # and equally weighted zero draft must yield 57,344.0 in FP16 (never +inf).
        q_f16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        ke_f16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        ve_f16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        kb_f16 = torch.zeros((1, 1, 16), dtype=torch.float8_e4m3fn, device=dev)
        vb_f16 = torch.full((1, 1, 16), 448.0, dtype=torch.float32, device=dev).to(
            torch.float8_e4m3fn
        )
        o_f16 = torch.empty_like(q_f16)
        wrapped_f16 = make_bispec_tree_verify_extend_fwd(extend_attention_fwd)
        wrapped_f16(
            q_f16,
            ke_f16,
            ve_f16,
            o_f16,
            kb_f16,
            vb_f16,
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0], dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            torch.tensor(1.0, dtype=torch.float32, device=dev),
            torch.tensor(256.0, dtype=torch.float32, device=dev),
            sm_scale=0.25,
            logit_cap=30.0,
        )
        self.assertTrue(torch.isfinite(o_f16).all())
        self.assertAlmostEqual(float(o_f16[0, 0, 0].item()), 57344.0, delta=1.0)

        # R5-7: when Q is already FP32 and k_scale is a CUDA tensor while v_scale is
        # scalar and v_buffer is FP16, ALL fallback operands (V and O included) must
        # promote to float32.
        seen_r57: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []

        def _check_r57_fb(*args, **kwargs):
            seen_r57.append((args[3].dtype, args[4].dtype, args[5].dtype))
            return extend_attention_fwd(*args, **kwargs)

        wrapped_r57 = make_bispec_tree_verify_extend_fwd(_check_r57_fb)
        q_r57 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_r57 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ve_r57 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        kb_r57 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        vb_r57 = torch.ones((1, 1, 16), dtype=torch.float16, device=dev)
        o_r57 = torch.empty((1, 1, 16), dtype=torch.float16, device=dev)
        wrapped_r57(
            q_r57,
            ke_r57,
            ve_r57,
            o_r57,
            kb_r57,
            vb_r57,
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0], dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            torch.tensor(1.0, dtype=torch.float32, device=dev),
            1.0,
            sm_scale=0.25,
            logit_cap=30.0,
        )
        self.assertEqual(seen_r57[-1], (torch.float32, torch.float32, torch.float32))
        self.assertAlmostEqual(float(o_r57[0, 0, 0].item()), 0.5, places=3)

        # R5-4: wrapper boundary itself rejects kv_indices=None with identity_kv_indices=False.
        with self.assertRaises(ValueError):
            wrapped_f16(
                q_f16,
                ke_f16,
                ve_f16,
                o_f16,
                kb_f16,
                vb_f16,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                None,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                identity_kv_indices=False,
            )

        # R5-12: valid non-overlapping strided view [2, 3, 16][:, ::2, :] (strides=(48,32,1))
        # must be accepted cleanly by both fast path and wrapper.
        o_strided_backing = torch.zeros((2, 3, 16), dtype=torch.bfloat16, device=dev)
        o_strided_view = o_strided_backing[:, ::2, :]
        self.assertEqual(tuple(o_strided_view.shape), (2, 2, 16))
        self.assertEqual(tuple(o_strided_view.stride()), (48, 32, 1))
        q_s12 = torch.zeros((2, 2, 16), dtype=torch.bfloat16, device=dev)
        ke_s12 = torch.zeros((2, 2, 16), dtype=torch.bfloat16, device=dev)
        ve_s12 = torch.zeros((2, 2, 16), dtype=torch.bfloat16, device=dev)
        kb_s12 = torch.zeros((4, 2, 16), dtype=torch.bfloat16, device=dev)
        vb_s12 = torch.ones((4, 2, 16), dtype=torch.bfloat16, device=dev)
        wrapped_f16(
            q_s12,
            ke_s12,
            ve_s12,
            o_strided_view,
            kb_s12,
            vb_s12,
            torch.tensor([0, 2], dtype=torch.int32, device=dev),
            torch.tensor([0, 4], dtype=torch.int32, device=dev),
            torch.arange(4, dtype=torch.int32, device=dev),
            None,
            True,
            None,
            2,
            1.0,
            1.0,
            sm_scale=0.25,
        )
        self.assertAlmostEqual(float(o_strided_view[0, 0, 0].item()), 0.8, delta=2e-2)
        self.assertTrue(
            torch.equal(
                o_strided_backing[:, 1, :],
                torch.zeros((2, 16), dtype=torch.bfloat16, device=dev),
            )
        )

        # R5-14: eligibility rejects cross-device / CPU operands and integer output dtypes.
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_s12,
                ke_s12.cpu(),
                ve_s12,
                o_strided_view,
                kb_s12,
                vb_s12,
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 4], dtype=torch.int32, device=dev),
                torch.arange(4, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
            )
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_s12,
                ke_s12,
                ve_s12,
                o_strided_view,
                kb_s12,
                vb_s12.cpu(),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 4], dtype=torch.int32, device=dev),
                torch.arange(4, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
            )
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_s12,
                ke_s12,
                ve_s12,
                torch.empty((2, 2, 16), dtype=torch.int32, device=dev),
                kb_s12,
                vb_s12,
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 4], dtype=torch.int32, device=dev),
                torch.arange(4, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
            )
        )

        # R5-1, R5-2, R5-3: device-side bounds protection on inconsistent FULL_MASK,
        # undersized/OOB kv_indices, mismatched K/V pool capacities, and OOB qo_indptr
        # executes safely with zero illegal GPU memory accesses.
        o_guard = torch.zeros((2, 2, 16), dtype=torch.bfloat16, device=dev)
        # R5-1: bs=1, W=2, prefix=1, mask_indptr=[0, 6] with 4-elem ones mask:
        # FULL_MASK uses custom_mask directly so row 0 (draft offsets 1, 2 < 4) attends
        # to prefix 0 (1.0) + draft 0,1 (0.0) -> 1/3; row 1 (draft offsets 4, 5 >= 4)
        # masks out both OOB draft slots -> prefix-only 1.0.
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_s12,
                ke_s12,
                ve_s12,
                o_guard,
                kb_s12,
                vb_s12,
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.ones((4,), dtype=torch.bool, device=dev),
                True,
                torch.tensor([0, 6], dtype=torch.int32, device=dev),
                2,
                1.0,
                1.0,
                sm_scale=0.25,
                mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        torch.testing.assert_close(
            o_guard[0].float(),
            torch.full((2, 16), 1.0 / 3.0, dtype=torch.float32, device=dev),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            o_guard[1].float(),
            torch.full((2, 16), 1.0, dtype=torch.float32, device=dev),
            atol=1e-2,
            rtol=1e-2,
        )
        # R5-2: undersized kv_indices (1 elem for kv_indptr=[0, 2]) clamps prefix_len
        # to 1 and clamps OOB slot [999] specifically to pool_max=3 (only slot 3 is 1.0),
        # giving row 0 = 0.5 and row 1 = 1/3; mismatched K/V pool sizes are rejected.
        vb_r52 = torch.zeros_like(vb_s12)
        vb_r52[3] = 1.0
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_s12,
                ke_s12,
                ve_s12,
                o_guard,
                kb_s12,
                vb_r52,
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([999], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        torch.testing.assert_close(
            o_guard[0].float(),
            torch.full((2, 16), 0.5, dtype=torch.float32, device=dev),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            o_guard[1].float(),
            torch.full((2, 16), 1.0 / 3.0, dtype=torch.float32, device=dev),
            atol=1e-2,
            rtol=1e-2,
        )
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_s12,
                ke_s12,
                ve_s12,
                o_guard,
                kb_s12,
                vb_s12[:2],
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
            )
        )
        # R5-3: OOB qo_indptr=[1, 3] with 2 allocated query rows must leave row 0 untouched
        # and write exact valid attention to row 1 with zero OOB store to row 2.
        o_guard.fill_(-99.0)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_s12,
                ke_s12,
                ve_s12,
                o_guard,
                kb_s12,
                vb_s12,
                torch.tensor([1, 3], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(
                o_guard[0], torch.full((2, 16), -99.0, dtype=torch.bfloat16, device=dev)
            )
        )
        self.assertTrue(
            torch.equal(
                o_guard[1], torch.full((2, 16), 0.5, dtype=torch.bfloat16, device=dev)
            )
        )

        # R6-1: int64 kv_indptr=[2**32, 2**32+1] with kv_bound=1 must clamp BOTH start
        # and end to kv_bound, yielding empty prefix (exact draft-only 0.0, not prefix 1.0).
        for id_kv in (False, True):
            o_r61 = torch.full((1, 1, 16), -5.0, dtype=torch.bfloat16, device=dev)
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q_s12[:1, :1],
                    ke_s12[:1, :1],
                    ve_s12[:1, :1],
                    o_r61,
                    kb_s12[:1, :1],
                    vb_s12[:1, :1],
                    torch.tensor([0, 1], dtype=torch.int64, device=dev),
                    torch.tensor(
                        [1 << 32, (1 << 32) + 1], dtype=torch.int64, device=dev
                    ),
                    torch.tensor([0], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    1,
                    1.0,
                    1.0,
                    sm_scale=0.25,
                    identity_kv_indices=id_kv,
                )
            )
            self.assertAlmostEqual(
                float(o_r61[0, 0, 0].float().item()), 0.0, delta=1e-3
            )

        # R6-2, R6-3 & R7-1: compact fallback rejects undersized/non-1D kv_indptr,
        # handles int32 wrap kv_indptr=[2147483647, -2147483648] with exact int64 parity,
        # and caps cumulative non-monotonic prefix_lens so mask_indptr[-1] <= mask.numel().
        with self.assertRaises(ValueError):
            _expand_compact_mask_to_full_mask(
                torch.ones((2,), dtype=torch.bool, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
                1,
                TreeMaskMode.QLEN_ONLY,
                cap_prefix_tokens=1,
            )
        wrapped_qlen_r62 = make_bispec_tree_verify_extend_fwd(
            extend_attention_fwd, mask_mode=TreeMaskMode.QLEN_ONLY
        )
        with self.assertRaises(ValueError):
            wrapped_qlen_r62(
                q_s12[:1],
                ke_s12[:1],
                ve_s12[:1],
                torch.empty_like(q_s12[:1]),
                kb_s12,
                vb_s12,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([[0, 1]], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.ones((1,), dtype=torch.bool, device=dev),
                True,
                None,
                1,
                1.0,
                1.0,
                logit_cap=30.0,
            )
        fm_neg, mi_neg = _expand_compact_mask_to_full_mask(
            torch.tensor([False], dtype=torch.bool, device=dev),
            torch.tensor([1, 0], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            1,
            TreeMaskMode.QLEN_ONLY,
            cap_prefix_tokens=1,
        )
        torch.cuda.synchronize()
        self.assertEqual(mi_neg.tolist(), [0, 1])
        self.assertEqual(fm_neg[:1].tolist(), [False])
        # R6-3: int32 [INT32_MAX, INT32_MIN] wraps to +1 if subtracted in int32,
        # but widens to int64 first -> clamped prefix_len=0, draft slot 0 = False.
        fm_wrap, mi_wrap = _expand_compact_mask_to_full_mask(
            torch.tensor([False], dtype=torch.bool, device=dev),
            torch.tensor([2147483647, -2147483648], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            1,
            TreeMaskMode.QLEN_ONLY,
            cap_prefix_tokens=1,
        )
        torch.cuda.synchronize()
        self.assertEqual(mi_wrap.tolist(), [0, 1])
        self.assertEqual(fm_wrap[:1].tolist(), [False])
        # R7-1, R8-P1-1 & R8-P1-2: compact mask expansion saturates individual
        # prefix_lens before cumsum (surviving int64 extreme endpoints without wrap)
        # and eager compact fallback rejects non-monotonic kv_indptr with ValueError.
        fm_r71, mi_r71 = _expand_compact_mask_to_full_mask(
            torch.tensor([False, False, False], dtype=torch.bool, device=dev),
            torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
            1,
            TreeMaskMode.QLEN_ONLY,
            cap_prefix_tokens=1,
        )
        torch.cuda.synchronize()
        self.assertEqual(mi_r71.tolist(), [0, 2, 3, 4])
        self.assertLessEqual(int(mi_r71[-1].item()), fm_r71.numel())
        self.assertEqual(fm_r71.tolist(), [True, False, False, False])
        i64_max = (1 << 63) - 1
        fm_p11, mi_p11 = _expand_compact_mask_to_full_mask(
            torch.tensor([False, False, False, False], dtype=torch.bool, device=dev),
            torch.tensor(
                [0, i64_max, 0, i64_max - 1, i64_max], dtype=torch.int64, device=dev
            ),
            torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=dev),
            1,
            TreeMaskMode.QLEN_ONLY,
            cap_prefix_tokens=1,
        )
        torch.cuda.synchronize()
        self.assertEqual(mi_p11.tolist(), [0, 2, 3, 4, 5])
        self.assertEqual(fm_p11.numel(), 5)
        self.assertEqual(fm_p11.tolist(), [True, False, False, False, False])
        with self.assertRaises(ValueError):
            wrapped_qlen_r62(
                torch.zeros((3, 2, 16), dtype=torch.bfloat16, device=dev),
                torch.zeros((3, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.zeros((3, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.empty((3, 2, 16), dtype=torch.bfloat16, device=dev),
                kb_s12[:1, :1],
                vb_s12[:1, :1],
                torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
                torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.tensor([False, False, False], dtype=torch.bool, device=dev),
                True,
                None,
                1,
                1.0,
                1.0,
                logit_cap=30.0,
            )

        # R7-2, R8-P1-3, R8-P1-4, R8-P1-5 & R8-P2-7: reject o_extend aliasing live
        # operands (including DLPack-rebased physical aliases and CUDA k_scale/v_scale),
        # reject non-monotonic qo_indptr eagerly, and accept 3D disjoint slab slices.
        q_r72 = torch.zeros((64, 1, 16), dtype=torch.bfloat16, device=dev)
        ke_r72 = torch.zeros((64, 1, 16), dtype=torch.bfloat16, device=dev)
        slab_dl_r8 = torch.zeros((65, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r72 = slab_dl_r8[:64]
        ve_r72[0] = 1.0
        o_dl_alias = torch.utils.dlpack.from_dlpack(
            torch.utils.dlpack.to_dlpack(slab_dl_r8[1:])
        )
        kb_r72 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r72 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        qo_r72 = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        kvi_r72 = torch.tensor([0, 0], dtype=torch.int32, device=dev)
        kvidx_r72 = torch.zeros((0,), dtype=torch.int32, device=dev)
        for aliased_o in (ve_r72, q_r72, ke_r72, o_dl_alias):
            self.assertFalse(
                can_handle_bispec_tree_verify(
                    q_r72,
                    ke_r72,
                    ve_r72,
                    aliased_o,
                    kb_r72,
                    vb_r72,
                    qo_r72,
                    kvi_r72,
                    kvidx_r72,
                    None,
                    True,
                    None,
                    64,
                )
            )
            with self.assertRaises(ValueError):
                wrapped_f16(
                    q_r72,
                    ke_r72,
                    ve_r72,
                    aliased_o,
                    kb_r72,
                    vb_r72,
                    qo_r72,
                    kvi_r72,
                    kvidx_r72,
                    None,
                    True,
                    None,
                    64,
                    1.0,
                    1.0,
                )
        # R8-P1-4: reject o_extend aliasing CUDA k_scale or v_scale.
        o_p14 = torch.ones((1, 2, 16), dtype=torch.float32, device=dev)
        for ks_p14, vs_p14 in ((o_p14[0, 0, :1], 1.0), (1.0, o_p14[0, 0, :1])):
            self.assertFalse(
                can_handle_bispec_tree_verify(
                    q_s12[:1],
                    ke_s12[:1],
                    ve_s12[:1],
                    o_p14,
                    kb_s12[:1],
                    vb_s12[:1],
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    1,
                    k_scale=ks_p14,
                    v_scale=vs_p14,
                )
            )
            with self.assertRaises(ValueError):
                wrapped_f16(
                    q_s12[:1],
                    ke_s12[:1],
                    ve_s12[:1],
                    o_p14,
                    kb_s12[:1],
                    vb_s12[:1],
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    1,
                    ks_p14,
                    vs_p14,
                )
        # R8-P1-5 & R9-A2a-attn P1-5: reject non-monotonic qo_indptr eagerly in BOTH
        # can_handle and the wrapper boundary (including forced fallback).
        q_p15 = torch.zeros((3, 2, 16), dtype=torch.bfloat16, device=dev)
        o_p15 = torch.empty_like(q_p15)
        self.assertTrue(
            can_handle_bispec_tree_verify(
                q_p15,
                q_p15,
                q_p15,
                o_p15,
                kb_s12[:2],
                vb_s12[:2],
                torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
                torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
            )
        )
        qo_nonmono = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=dev)
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q_p15,
                q_p15,
                q_p15,
                o_p15,
                kb_s12[:2],
                vb_s12[:2],
                qo_nonmono,
                torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
            )
        )
        for lcap_p15 in (0.0, 30.0):
            with self.assertRaisesRegex(ValueError, "monotonic"):
                wrapped_f16(
                    q_p15,
                    q_p15,
                    q_p15,
                    o_p15,
                    kb_s12[:2],
                    vb_s12[:2],
                    qo_nonmono,
                    torch.tensor([0, 1, 1, 2], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    1,
                    1.0,
                    1.0,
                    logit_cap=lcap_p15,
                )
        # R9-A2a-attn P1-1: captured compact fallback with nonzero base0 (cap_prefix=4,
        # kv_indptr=[2, 6], W=1, draft_mask=[False]) derives expanded mask from the
        # single effective eff_kv=[2, 4] so draft remains masked out (0.0, not 1/3).
        q_cap_nz = torch.zeros((1, 2, 16), dtype=torch.bfloat16, device=dev)
        ke_cap_nz = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_cap_nz = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_cap_nz = torch.zeros((4, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_cap_nz = torch.zeros((4, 1, 16), dtype=torch.bfloat16, device=dev)
        o_cap_nz = torch.full((1, 2, 16), -5.0, dtype=torch.bfloat16, device=dev)
        qo_cap_nz = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        kvi_cap_nz = torch.tensor([2, 4], dtype=torch.int32, device=dev)
        kvidx_cap_nz = torch.arange(4, dtype=torch.int32, device=dev)
        cm_cap_nz = torch.tensor([False], dtype=torch.bool, device=dev)
        # Warmup on valid eager kv_indptr, then capture with nonzero overflowing [2, 6].
        wrapped_qlen_r62(
            q_cap_nz,
            ke_cap_nz,
            ve_cap_nz,
            o_cap_nz,
            kb_cap_nz,
            vb_cap_nz,
            qo_cap_nz,
            kvi_cap_nz,
            kvidx_cap_nz,
            cm_cap_nz,
            True,
            None,
            1,
            1.0,
            1.0,
            sm_scale=0.25,
            logit_cap=30.0,
        )
        torch.cuda.synchronize()
        kvi_cap_nz.copy_(torch.tensor([2, 6], dtype=torch.int32, device=dev))
        o_cap_nz.fill_(-5.0)
        g_cap_nz = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap_nz):
            wrapped_qlen_r62(
                q_cap_nz,
                ke_cap_nz,
                ve_cap_nz,
                o_cap_nz,
                kb_cap_nz,
                vb_cap_nz,
                qo_cap_nz,
                kvi_cap_nz,
                kvidx_cap_nz,
                cm_cap_nz,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
                logit_cap=30.0,
            )
        g_cap_nz.replay()
        torch.cuda.synchronize()
        self.assertAlmostEqual(float(o_cap_nz[0, 0, 0].float().item()), 0.0, delta=1e-3)
        # R8-P2-7: accept 3D disjoint last-dim slab slices for Q/K/V vs O.
        slab_3d_p27 = torch.zeros((2, 2, 32), dtype=torch.bfloat16, device=dev)
        q_p27 = slab_3d_p27[:, :, :16]
        o_p27 = slab_3d_p27[:, :, 16:]
        self.assertTrue(
            can_handle_bispec_tree_verify(
                q_p27,
                q_p27[:, :1, :],
                q_p27[:, :1, :],
                o_p27,
                kb_s12[:1, :1],
                vb_s12[:1, :1],
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
            )
        )
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_p27,
                q_p27[:, :1, :],
                q_p27[:, :1, :],
                o_p27,
                kb_s12[:1, :1],
                vb_s12[:1, :1],
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        torch.testing.assert_close(
            o_p27[0].float(),
            torch.full((2, 16), 0.5, dtype=torch.float32, device=dev),
            atol=1e-2,
            rtol=1e-2,
        )

        # R7-9: FULL_MASK with prefix_len=INT32_MAX, W=2 must widen row_stride in int64
        # so row 1's draft mask offsets never wrap negative into cells 0..1.
        o_r79 = torch.full((2, 2, 16), -5.0, dtype=torch.bfloat16, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_s12,
                ke_s12,
                torch.ones_like(ve_s12),
                o_r79,
                kb_s12[:1],
                torch.zeros_like(vb_s12[:1]),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 2147483647], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.ones((4,), dtype=torch.bool, device=dev),
                True,
                torch.tensor([0, 4], dtype=torch.int32, device=dev),
                2,
                1.0,
                1.0,
                sm_scale=0.25,
                mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        torch.testing.assert_close(
            o_r79[1].float(),
            torch.zeros((2, 16), dtype=torch.float32, device=dev),
            atol=1e-3,
            rtol=1e-3,
        )

        # R6-5: exact 3D non-overlapping layout predicate accepts (3,2,16) strides (32,48,1)
        # and matches brute-force interval non-overlap across hundreds of layouts.
        o_r65_buf = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
        o_r65_view = torch.as_strided(o_r65_buf, (3, 2, 16), (32, 48, 1))
        self.assertTrue(_has_non_overlapping_3d_layout(o_r65_view))
        wrapped_f16(
            torch.zeros((3, 2, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((3, 2, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((3, 2, 16), dtype=torch.bfloat16, device=dev),
            o_r65_view,
            kb_s12,
            vb_s12,
            torch.tensor([0, 3], dtype=torch.int32, device=dev),
            torch.tensor([0, 3], dtype=torch.int32, device=dev),
            torch.arange(3, dtype=torch.int32, device=dev),
            None,
            True,
            None,
            3,
            1.0,
            1.0,
            sm_scale=0.25,
        )
        self.assertAlmostEqual(
            float(o_r65_view[0, 0, 0].float().item()), 0.75, delta=2e-2
        )
        # Gap [16..32) and [96..112) must remain untouched zero.
        self.assertEqual(float(o_r65_buf[16:32].abs().max().item()), 0.0)
        self.assertEqual(float(o_r65_buf[96:112].abs().max().item()), 0.0)
        dummy_cpu = torch.empty((2000,), dtype=torch.float32)
        for d0 in (1, 2, 3, 4, 5):
            for d1 in (1, 2, 3, 4):
                for d2 in (2, 3, 4):
                    for s0 in (0, 2, 3, 4, 6, 7, 8, 10, 12, 15):
                        for s1 in (0, 2, 3, 4, 6, 7, 8, 10, 12, 15):
                            v = torch.as_strided(dummy_cpu, (d0, d1, d2), (s0, s1, 1))
                            seen_cells: set[int] = set()
                            brute_disjoint = True
                            for i0 in range(d0):
                                for i1 in range(d1):
                                    st = i0 * s0 + i1 * s1
                                    for i2 in range(d2):
                                        if st + i2 in seen_cells:
                                            brute_disjoint = False
                                            break
                                        seen_cells.add(st + i2)
                                    if not brute_disjoint:
                                        break
                                if not brute_disjoint:
                                    break
                            self.assertEqual(
                                _has_non_overlapping_3d_layout(v),
                                brute_disjoint,
                                f"Mismatch for shape={(d0, d1, d2)} strides={(s0, s1, 1)}",
                            )

        # R6-11, R7-8, R8-P2-5 & R8-P2-6: fallback preserves promoted FP32 outputs in
        # FP32/BF16 O, preserves untouched padded rows in o_extend, and keeps BF16 V=2^127
        # with CUDA v_scale=2.0 finite via power-of-two rescaling (for zero & non-zero draft).
        for out_dt_r611 in (torch.float32, torch.bfloat16):
            o_r611 = torch.full((2, 1, 16), -99.0, dtype=out_dt_r611, device=dev)
            wrapped_f16(
                q_f16,
                ke_f16,
                ve_f16,
                o_r611,
                kb_f16,
                vb_f16,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                512.0,
                sm_scale=0.25,
                logit_cap=30.0,
            )
            self.assertTrue(torch.isfinite(o_r611).all())
            self.assertAlmostEqual(
                float(o_r611[0, 0, 0].float().item()), 114688.0, delta=512.0
            )
            self.assertTrue(
                torch.equal(
                    o_r611[1],
                    torch.full((1, 16), -99.0, dtype=out_dt_r611, device=dev),
                )
            )
        # R8-P2-5 & R8-P2-6: CUDA tensor v_scale=2.0 with BF16 V=2^127 on forced fallback.
        vs_p25 = torch.tensor([2.0], dtype=torch.float32, device=dev)
        vb_p25 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_p25[0, 0, 0] = 2.0**127
        for ve_val_p25, expected_p25 in ((0.0, 2.0**127), (2.0**127, 1.5 * (2.0**127))):
            ve_p25 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
            ve_p25[0, 0, 0] = ve_val_p25
            o_p25 = torch.full((2, 1, 16), -99.0, dtype=torch.bfloat16, device=dev)
            wrapped_f16(
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                ve_p25,
                o_p25,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                vb_p25,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                vs_p25,
                sm_scale=0.25,
                logit_cap=30.0,
            )
            self.assertTrue(torch.isfinite(o_p25).all())
            self.assertAlmostEqual(
                float(o_p25[0, 0, 0].float().item()) / expected_p25, 1.0, delta=2e-2
            )
            self.assertTrue(
                torch.equal(
                    o_p25[1],
                    torch.full((1, 16), -99.0, dtype=torch.bfloat16, device=dev),
                )
            )
        # R9-A2a-attn P2-5: lossy work_dtype (BF16 Q, FP16 O, CPU tensor scale=1.0)
        # must preserve untouched FP16 sentinel 1 + 2^-10 bit-for-bit (never BF16 1.0).
        sentinel_f16 = float(1.0 + 2.0**-10)
        o_f16_pad = torch.full(
            (2, 1, 16), sentinel_f16, dtype=torch.float16, device=dev
        )
        wrapped_f16(
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            o_f16_pad,
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0], dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            torch.tensor(1.0, dtype=torch.float32),
            1.0,
            sm_scale=0.25,
            logit_cap=30.0,
        )
        self.assertAlmostEqual(float(o_f16_pad[0, 0, 0].item()), 0.5, delta=1e-2)
        self.assertTrue(
            torch.equal(
                o_f16_pad[1],
                torch.full((1, 16), sentinel_f16, dtype=torch.float16, device=dev),
            )
        )
        # R9-A2a-attn P2-6: empty prefix with draft V=2^-24 and CUDA v_scale=2^127
        # must preserve independent draft 2^-24 (never rescaling draft to 2^-152 -> 0).
        ve_r9_draft = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r9_draft[0, 0, 0] = 2.0**-24
        o_r9_draft = torch.full((2, 1, 16), -99.0, dtype=torch.bfloat16, device=dev)
        wrapped_f16(
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            ve_r9_draft,
            o_r9_draft,
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 0], dtype=torch.int32, device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            1.0,
            torch.tensor([2.0**127], dtype=torch.float32, device=dev),
            sm_scale=0.25,
            logit_cap=30.0,
        )
        self.assertAlmostEqual(
            float(o_r9_draft[0, 0, 0].float().item()) / (2.0**-24), 1.0, delta=2e-2
        )
        self.assertTrue(
            torch.equal(
                o_r9_draft[1],
                torch.full((1, 16), -99.0, dtype=torch.bfloat16, device=dev),
            )
        )
        # R9-A2a-attn #7 & R10 P2-1: fallback CUDA k_scale=2.0 handles BOTH mixed-magnitude
        # Q=[2^-126, 2^125, 0...] AND all-zero Q=[0...] with K_prefix=[2^127, 0...]
        # cleanly in BOTH eager mode and CUDA graph capture (zero overflow / 0*inf NaN).
        kb_ksc = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_ksc[0, 0, 0] = 2.0**127
        vb_ksc = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ke_ksc = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_ksc = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ks_ksc = torch.tensor([2.0], dtype=torch.float32, device=dev)
        qo_ksc = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        kvi_ksc = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        kvidx_ksc = torch.tensor([0], dtype=torch.int32, device=dev)
        for q_vals, expected_ksc in (
            (((0, 2.0**-126), (1, 2.0**125)), 1.0 / (1.0 + math.exp(-1.0))),
            ((), 0.5),
        ):
            q_ksc = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
            for ch_idx, ch_val in q_vals:
                q_ksc[0, 0, ch_idx] = ch_val
            o_ksc = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
            wrapped_f16(
                q_ksc,
                ke_ksc,
                ve_ksc,
                o_ksc,
                kb_ksc,
                vb_ksc,
                qo_ksc,
                kvi_ksc,
                kvidx_ksc,
                None,
                True,
                None,
                1,
                ks_ksc,
                1.0,
                sm_scale=0.25,
                logit_cap=30.0,
            )
            self.assertTrue(torch.isfinite(o_ksc).all())
            self.assertAlmostEqual(
                float(o_ksc[0, 0, 0].item()), expected_ksc, delta=2e-2
            )
            # Also exercise captured on-device per-channel CUDA k_scale folding!
            o_ksc_cap = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
            torch.cuda.synchronize()
            g_ksc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ksc):
                wrapped_f16(
                    q_ksc,
                    ke_ksc,
                    ve_ksc,
                    o_ksc_cap,
                    kb_ksc,
                    vb_ksc,
                    qo_ksc,
                    kvi_ksc,
                    kvidx_ksc,
                    None,
                    True,
                    None,
                    1,
                    ks_ksc,
                    1.0,
                    sm_scale=0.25,
                    logit_cap=30.0,
                )
            g_ksc.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(o_ksc_cap).all())
            self.assertAlmostEqual(
                float(o_ksc_cap[0, 0, 0].item()), expected_ksc, delta=2e-2
            )
        # R11-A2a-attn P2-1: eager CUDA k_scale=2^121 (sm_scale=0.25 -> normal FP32
        # multiplier) passes directly as scalar so two requests sharing channel 0
        # (Q=[2^-126], K=[2^7] and Q=[2^125], K=[0]) both match exact logits 1 & 0.
        q_2r = torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev)
        q_2r[0, 0, 0] = 2.0**-126
        q_2r[1, 0, 0] = 2.0**125
        kb_2r = torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_2r[0, 0, 0] = 2.0**7
        vb_2r = torch.ones((2, 1, 16), dtype=torch.bfloat16, device=dev)
        o_2r = torch.empty((2, 1, 16), dtype=torch.float32, device=dev)
        wrapped_f16(
            q_2r,
            torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev),
            torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev),
            o_2r,
            kb_2r,
            vb_2r,
            torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
            torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            torch.tensor([2.0**121], dtype=torch.float32, device=dev),
            1.0,
            sm_scale=0.25,
            logit_cap=30.0,
        )
        self.assertTrue(torch.isfinite(o_2r).all())
        self.assertAlmostEqual(
            float(o_2r[0, 0, 0].item()), 1.0 / (1.0 + math.exp(-1.0)), delta=2e-2
        )
        self.assertAlmostEqual(float(o_2r[1, 0, 0].item()), 0.5, delta=2e-2)

        # R12-A2a-attn P2-3 & P2-4: unscaled separated prefix + FP64 v_scale merge
        # avoids BOTH pool-value coupling (unused pool row V=2^120 never shifts active
        # V=2^-80 at logit=-24) AND 64-token V=2^60 * v_scale=2^62 numerator overflow.
        q_p25v = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        q_p25v[0, 0, 0] = 1.0
        kb_p25v = torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_p25v[0, 0, 0] = -24.0
        vb_p25v = torch.zeros((2, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_p25v[0, 0, 0] = 2.0**-80
        vb_p25v[1, 0, 0] = 2.0**120  # unused pool row under identity_kv_indices
        o_p25v = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        lse_p25v = torch.empty((1, 1), dtype=torch.float32, device=dev)
        wrapped_f16(
            q_p25v,
            ke_ksc,
            ve_ksc,
            o_p25v,
            kb_p25v,
            vb_p25v,
            qo_ksc,
            kvi_ksc,
            kvidx_ksc,
            None,
            True,
            None,
            1,
            1.0,
            torch.tensor([2.0**100], dtype=torch.float32, device=dev),
            sm_scale=1.0,
            lse_extend=lse_p25v,
            identity_kv_indices=True,
        )
        expected_p25v = (math.exp(-24.0) / (1.0 + math.exp(-24.0))) * (2.0**20)
        self.assertTrue(torch.isfinite(o_p25v).all())
        self.assertAlmostEqual(
            float(o_p25v[0, 0, 0].item()) / expected_p25v, 1.0, delta=2e-2
        )
        # 64 prefix tokens with V=2^60, draft V=1, CUDA v_scale=2^62 -> (64*2^122+1)/65.
        kb_64v = torch.zeros((64, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_64v = torch.zeros((64, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_64v[:, :, 0] = 2.0**60
        ve_64v = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        o_64v = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        wrapped_f16(
            torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
            ke_ksc,
            ve_64v,
            o_64v,
            kb_64v,
            vb_64v,
            qo_ksc,
            torch.tensor([0, 64], dtype=torch.int32, device=dev),
            torch.arange(64, dtype=torch.int32, device=dev),
            None,
            True,
            None,
            1,
            1.0,
            torch.tensor([2.0**62], dtype=torch.float32, device=dev),
            sm_scale=1.0,
            logit_cap=30.0,
        )
        expected_64v = (64.0 * (2.0**122) + 1.0) / 65.0
        self.assertTrue(torch.isfinite(o_64v).all())
        self.assertAlmostEqual(
            float(o_64v[0, 0, 0].item()) / expected_64v, 1.0, delta=2e-2
        )

        # R13-A2a-attn P2-2: Stage 2 mass normalization prevents FP32 weight
        # underflow in BOTH final prefix+draft merge and cross-split prefix merge
        # when exp2(m_minor - m_major) = 2^-126 (normal FP32) and total mass > 2^24.
        ln2_r13 = math.log(2.0)
        # (a) End-to-end prefix+draft merge with 19,200,000 prefix tokens (3-row KV
        # pool indexed by kv_indices) at base-2 logit 127 (V=2^-100) + 1 draft token
        # at base-2 logit 1 (V=2^126): exp2(-126)=2^-126 (normal FP32), wd_norm < 2^-150
        # underflows FP32 to 0 -> old code returned 2^-100 instead of 1/19,200,000.
        n_split_p22 = 2_400_000  # divisible by BLOCK_N=128; 7 splits = 16.8M > 2^24
        n_pref_p22 = 8 * n_split_p22
        q_p22 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        q_p22[0, 0, 0] = 1.0
        kb_p22 = torch.zeros((3, 1, 16), dtype=torch.float32, device=dev)
        kb_p22[0, 0, 0] = 127.0
        kb_p22[1, 0, 0] = 1.0
        kb_p22[2, 0, 0] = -100.0
        vb_p22 = torch.zeros((3, 1, 16), dtype=torch.float32, device=dev)
        vb_p22[0, 0, 0] = 2.0**-100
        vb_p22[1, 0, 0] = 2.0**126
        ke_p22 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_p22[0, 0, 0] = 1.0
        ve_p22 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ve_p22[0, 0, 0] = 2.0**126
        kv_idx_p22 = torch.zeros((n_pref_p22,), dtype=torch.int32, device=dev)
        o_p22 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_p22,
                ke_p22,
                ve_p22,
                o_p22,
                kb_p22,
                vb_p22,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, n_pref_p22], dtype=torch.int32, device=dev),
                kv_idx_p22,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=ln2_r13,
            )
        )
        self.assertAlmostEqual(
            float(o_p22[0, 0, 0].item()) * float(n_pref_p22), 1.0, delta=2e-2
        )
        # (b) End-to-end cross-split merge: first 7 splits (16,800,000 > 2^24 tokens)
        # at base-2 logit 127 (V=2^-100), split 7 has 1 token at logit 1 (V=2^126) and
        # remaining tokens at logit -100 -> cross-split weight 2^-126 / 16.8M < 2^-150
        # underflows FP32 to 0 -> factored FP32 returns exact 1 / 16,800,000.
        n_major_p22 = 7 * n_split_p22
        kv_idx_p22[n_major_p22] = 1
        kv_idx_p22[n_major_p22 + 1 :] = 2
        ke_p22s = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_p22s[0, 0, 0] = -100.0
        ve_p22s = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        o_p22s = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_p22,
                ke_p22s,
                ve_p22s,
                o_p22s,
                kb_p22,
                vb_p22,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, n_pref_p22], dtype=torch.int32, device=dev),
                kv_idx_p22,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=ln2_r13,
            )
        )
        self.assertAlmostEqual(
            float(o_p22s[0, 0, 0].item()) * float(n_major_p22), 1.0, delta=2e-2
        )
        del kv_idx_p22
        # (c) Exact R13 P2-2 normal-exp2 counterexample in Stage 2:
        # m_p=127, l_p=2^25, o_p=2^-100 vs m_d=1, l_d=1, o_d=2^126 (exp2(-126)=2^-126
        # normal FP32, wd_norm=2^-151 underflows FP32 -> FP64 gives exact 2^-25)
        # for both prefix+draft merge and 2-split cross-split merge (both orders).
        ke_p22c = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_p22c[0, 0, 0] = 1.0
        dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        dummy_f32 = torch.ones((1,), dtype=torch.float32, device=dev)
        att_o1 = torch.zeros((1, 1, 1, 1, 16), dtype=torch.float32, device=dev)
        att_o1[0, 0, 0, 0, 0] = 2.0**-100
        att_m1 = torch.tensor([[[[127.0]]]], dtype=torch.float32, device=dev)
        att_l1 = torch.tensor([[[[float(2**25)]]]], dtype=torch.float32, device=dev)
        o_p22c = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        _bispec_tree_verify_combine_stage2_kernel[(1,)](
            att_o1,
            att_m1,
            att_l1,
            q_p22,
            ke_p22c,
            ve_p22,
            o_p22c,
            dummy_i32,
            dummy_i32,
            dummy_f32,
            ln2_r13,
            1.0,
            dummy_f32,
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([0, 64], dtype=torch.int32, device=dev),
            1,
            1,
            1,
            1,
            64,
            0,
            att_o1.stride(0),
            att_o1.stride(1),
            att_o1.stride(2),
            att_o1.stride(3),
            att_m1.stride(0),
            att_m1.stride(1),
            att_m1.stride(2),
            q_p22.stride(0),
            q_p22.stride(1),
            ke_p22c.stride(0),
            ke_p22c.stride(1),
            ve_p22.stride(0),
            ve_p22.stride(1),
            o_p22c.stride(0),
            o_p22c.stride(1),
            H_Q=1,
            KV_GROUP_NUM=1,
            Q_TILE=16,
            BLOCK_N_DRAFT=16,
            HEAD_DIM=16,
            BLOCK_D=16,
            BLOCK_N_PREFIX=64,
            COMPACT_WIDTH=1,
            MASK_MODE=0,
            IS_CAUSAL=True,
            HAS_SINK=False,
            V_SCALE_IS_TENSOR=False,
            USE_FP32_DRAFT_PV=True,
        )
        self.assertAlmostEqual(
            float(o_p22c[0, 0, 0].item()) / (2.0**-25), 1.0, delta=1e-4
        )
        for sp_vals in (
            ((127.0, float(2**25), 2.0**-100), (1.0, 1.0, 2.0**126)),
            ((1.0, 1.0, 2.0**126), (127.0, float(2**25), 2.0**-100)),
        ):
            att_o2 = torch.zeros((1, 1, 2, 1, 16), dtype=torch.float32, device=dev)
            att_m2 = torch.empty((1, 1, 2, 1), dtype=torch.float32, device=dev)
            att_l2 = torch.empty((1, 1, 2, 1), dtype=torch.float32, device=dev)
            for sp_i, (sp_m, sp_l, sp_v) in enumerate(sp_vals):
                att_m2[0, 0, sp_i, 0] = sp_m
                att_l2[0, 0, sp_i, 0] = sp_l
                att_o2[0, 0, sp_i, 0, 0] = sp_v
            o_p22cs = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
            _bispec_tree_verify_combine_stage2_kernel[(1,)](
                att_o2,
                att_m2,
                att_l2,
                q_p22,
                ke_p22s,
                ve_p22s,
                o_p22cs,
                dummy_i32,
                dummy_i32,
                dummy_f32,
                ln2_r13,
                1.0,
                dummy_f32,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                2,
                1,
                1,
                1,
                128,
                0,
                att_o2.stride(0),
                att_o2.stride(1),
                att_o2.stride(2),
                att_o2.stride(3),
                att_m2.stride(0),
                att_m2.stride(1),
                att_m2.stride(2),
                q_p22.stride(0),
                q_p22.stride(1),
                ke_p22s.stride(0),
                ke_p22s.stride(1),
                ve_p22s.stride(0),
                ve_p22s.stride(1),
                o_p22cs.stride(0),
                o_p22cs.stride(1),
                H_Q=1,
                KV_GROUP_NUM=1,
                Q_TILE=16,
                BLOCK_N_DRAFT=16,
                HEAD_DIM=16,
                BLOCK_D=16,
                BLOCK_N_PREFIX=64,
                COMPACT_WIDTH=1,
                MASK_MODE=0,
                IS_CAUSAL=True,
                HAS_SINK=False,
                V_SCALE_IS_TENSOR=False,
                USE_FP32_DRAFT_PV=True,
            )
            self.assertAlmostEqual(
                float(o_p22cs[0, 0, 0].item()) / (2.0**-25), 1.0, delta=1e-4
            )

        # R13-A2a-attn P2-3: captured CUDA k_scale=1.0 fallback must NOT apply
        # nonzero shift_q when |K_prefix * k_scale| already fits in FP32, preserving
        # sub-ULP draft K / Q precision even when unused pool rows sit at 2^127 or 2^-126.
        def _ieee_fp32_extend_attn_ref(
            q_ext,
            k_ext,
            v_ext,
            o_ext,
            k_buf,
            v_buf,
            qo_ind,
            kv_ind,
            kv_idx,
            custom_mask,
            is_causal,
            mask_ind,
            max_len_ext,
            k_scale=1.0,
            v_scale=1.0,
            sm_scale=None,
            logit_cap=0.0,
            identity_kv_indices=False,
            **kwargs,
        ):
            # Exact IEEE FP32 single-token reference attention (avoids TF32 mantissa
            # truncation so 2^-149 delta cancellation stays observable on H100).
            scale = (q_ext.shape[-1] ** -0.5) if sm_scale is None else float(sm_scale)
            lp = (q_ext[0:1, 0, :] * k_buf[0:1, 0, :]).sum(dim=-1) * scale
            ld = (q_ext[0:1, 0, :] * k_ext[0:1, 0, :]).sum(dim=-1) * scale
            if logit_cap > 0.0:
                lp = logit_cap * torch.tanh(lp / logit_cap)
                ld = logit_cap * torch.tanh(ld / logit_cap)
            logits = torch.stack([lp, ld], dim=-1)
            probs = torch.softmax(logits, dim=-1)
            o_ext[0, 0, :].copy_(
                probs[0, 0] * v_buf[0, 0, :] + probs[0, 1] * v_ext[0, 0, :]
            )

        wrapped_ieee_p23 = make_bispec_tree_verify_extend_fwd(
            _ieee_fp32_extend_attn_ref
        )
        a_p23 = (1.0 + 2.0**-11) * (2.0**-126)
        delta_p23 = 2.0**-149
        ks_one_p23 = torch.tensor([1.0], dtype=torch.float32, device=dev)
        vb_p23 = torch.zeros((2, 1, 16), dtype=torch.float32, device=dev)
        ve_p23 = torch.ones((1, 1, 16), dtype=torch.float32, device=dev)
        for unused_k_val, q_ch01, ke_ch01 in (
            # Unused pool row 2^127: old excess=3 shifted K_draft down by 8 -> delta lost.
            (2.0**127, (2.0**122, 2.0**122), (a_p23 + delta_p23, -(a_p23 - delta_p23))),
            # Unused pool row 2^-126: old underflow_k=4 shifted Q down by 16 -> delta lost.
            (
                2.0**-126,
                (a_p23 + delta_p23, -(a_p23 - delta_p23)),
                (2.0**122, 2.0**122),
            ),
        ):
            q_p23 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
            q_p23[0, 0, 0], q_p23[0, 0, 1], q_p23[0, 0, 2] = q_ch01[0], q_ch01[1], 1.0
            kb_p23 = torch.zeros((2, 1, 16), dtype=torch.float32, device=dev)
            kb_p23[0, 0, 2] = 2.0**-26  # active prefix row -> dot = 2^-26, logit = 1.0
            kb_p23[1, 0, 0] = unused_k_val  # unused pool row under identity_kv_indices
            kb_p23[1, 0, 1] = unused_k_val
            ke_p23 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
            ke_p23[0, 0, 0], ke_p23[0, 0, 1] = ke_ch01[0], ke_ch01[1]
            o_p23 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
            torch.cuda.synchronize()
            g_p23 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_p23):
                wrapped_ieee_p23(
                    q_p23,
                    ke_p23,
                    ve_p23,
                    o_p23,
                    kb_p23,
                    vb_p23,
                    qo_ksc,
                    kvi_ksc,
                    kvidx_ksc,
                    None,
                    True,
                    None,
                    1,
                    ks_one_p23,
                    1.0,
                    sm_scale=float(2**26),
                    logit_cap=30.0,
                    identity_kv_indices=True,
                )
            g_p23.replay()
            torch.cuda.synchronize()
            self.assertAlmostEqual(float(o_p23[0, 0, 0].item()), 0.5, delta=1e-3)

        # R6-14: CUDA k_scale/v_scale must be 1-element on q_extend.device (check both k & v).
        bad_scale_2 = torch.ones((2,), dtype=torch.float32, device=dev)
        bad_scale_cpu_2 = torch.ones((2,), dtype=torch.float32)
        for bad_k, bad_v in (
            (bad_scale_2, 1.0),
            (1.0, bad_scale_2),
            (bad_scale_cpu_2, 1.0),
            (1.0, bad_scale_cpu_2),
        ):
            self.assertFalse(
                can_handle_bispec_tree_verify(
                    q_s12,
                    ke_s12,
                    ve_s12,
                    o_guard,
                    kb_s12,
                    vb_s12,
                    torch.tensor([0, 2], dtype=torch.int32, device=dev),
                    torch.tensor([0, 2], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    2,
                    k_scale=bad_k,
                    v_scale=bad_v,
                )
            )
            with self.assertRaises(ValueError):
                wrapped_f16(
                    q_s12,
                    ke_s12,
                    ve_s12,
                    o_guard,
                    kb_s12,
                    vb_s12,
                    torch.tensor([0, 2], dtype=torch.int32, device=dev),
                    torch.tensor([0, 2], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    2,
                    bad_k,
                    bad_v,
                )

        # R6-15 & R7-11: Hq=65536, Hkv=1 launches 1D Stage 2 cleanly without exceeding CUDA
        # grid.y AND budgets eager workspace cap_rows under the 40 MiB floor (not 9 GiB).
        q_65k = torch.zeros((1, 65536, 16), dtype=torch.bfloat16, device=dev)
        ke_65k = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_65k = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_65k = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_65k = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        o_65k = torch.empty_like(q_65k)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_65k,
                ke_65k,
                ve_65k,
                o_65k,
                kb_65k,
                vb_65k,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertAlmostEqual(
            float(o_65k[0, 65535, 0].float().item()), 0.5, delta=1e-2
        )
        _, dev_idx_65k = _normalize_device(dev)
        key_65k = (
            dev_idx_65k,
            int(torch.cuda.current_stream(dev).cuda_stream),
            65536,
            16,
        )
        ws_65k = _WORKSPACE_CACHE[key_65k]
        self.assertLessEqual(ws_65k.cap_rows, 8)
        # R8-P2-8 & R9-A2a-attn P2-8: warmup_bispec_tree_verify_attn (including synthetic
        # probes with max_bs=4) must respect the 40 MiB floor budget (<= 8 rows = 36 MiB).
        _WORKSPACE_CACHE.pop(key_65k, None)
        warmup_bispec_tree_verify_attn(
            65536, 1, 16, widths=(1,), batch_sizes=(1,), device=dev
        )
        self.assertLessEqual(_WORKSPACE_CACHE[key_65k].cap_rows, 8)
        _WORKSPACE_CACHE.pop(key_65k, None)
        warmup_bispec_tree_verify_attn(
            65536, 1, 16, widths=(2,), batch_sizes=(1,), max_bs=4, device=dev
        )
        self.assertLessEqual(_WORKSPACE_CACHE[key_65k].cap_rows, 8)

        # P1-1: attention auto-detection (mask_mode=None) recognizes packed uint32[16]
        # both with and without mask_indptr, and rejects impossible FULL_MASK capacity.
        o_auto_nomi = torch.empty_like(q16)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q16,
                ke16,
                ve16,
                o_auto_nomi,
                k_buf,
                v_buf,
                qo16,
                kv_indptr,
                kv_indices,
                wide_u32_16,
                True,
                None,
                w16,
                1.0,
                1.0,
                sm_scale=sm_scale,
                mask_mode=None,
            )
        )
        torch.testing.assert_close(o_auto_nomi, o_ref16_fast, atol=1e-2, rtol=1e-2)
        o_auto_withmi = torch.empty_like(q16)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q16,
                ke16,
                ve16,
                o_auto_withmi,
                k_buf,
                v_buf,
                qo16,
                kv_indptr,
                kv_indices,
                wide_u32_16,
                True,
                mi16,
                w16,
                1.0,
                1.0,
                sm_scale=sm_scale,
                mask_mode=None,
            )
        )
        torch.testing.assert_close(o_auto_withmi, o_ref16_fast, atol=1e-2, rtol=1e-2)
        # Explicit FULL_MASK with impossible 16-element bool buffer for W=16 must be rejected.
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q16,
                ke16,
                ve16,
                o_auto_nomi,
                k_buf,
                v_buf,
                qo16,
                kv_indptr,
                kv_indices,
                torch.ones((16,), dtype=torch.bool, device=dev),
                True,
                mi16,
                w16,
                mask_mode=TreeMaskMode.FULL_MASK,
            )
        )

        # P1-2: kv_indices=None must be rejected whenever identity_kv_indices=False.
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q,
                ke,
                ve,
                o_ref,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                None,
                full_mask,
                True,
                mask_indptr,
                width,
                identity_kv_indices=False,
            )
        )
        self.assertTrue(
            can_handle_bispec_tree_verify(
                q,
                ke,
                ve,
                o_ref,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                None,
                full_mask,
                True,
                mask_indptr,
                width,
                identity_kv_indices=True,
            )
        )

        # P2-1: overlapping expanded o_extend must raise ValueError at wrapper entry.
        bad_o_exp = torch.empty((1, h_q, head_dim), dtype=q.dtype, device=dev).expand(
            q.shape[0], h_q, head_dim
        )
        with self.assertRaises(ValueError):
            wrapped_qlen(
                q,
                ke,
                ve,
                bad_o_exp,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                qlen_mask,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                logit_cap=30.0,
            )

        # P2-E & P2-M: NVIDIA CUDA must reject float8_e4m3fnuz on fast path AND
        # materialize to q.dtype cleanly on stock fallback (never passing fp8e4b8 to Triton).
        if torch.version.hip is None:
            k_fnuz = (torch.randn_like(k_buf.float()) * 0.5).to(torch.float8_e4m3fnuz)
            v_fnuz = (torch.randn_like(v_buf.float()) * 0.5).to(torch.float8_e4m3fnuz)
            self.assertFalse(
                can_handle_bispec_tree_verify(
                    q,
                    ke,
                    ve,
                    o_ref,
                    k_fnuz,
                    v_fnuz,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    full_mask,
                    True,
                    mask_indptr,
                    width,
                )
            )
            o_fnuz_fb = torch.empty_like(q)
            wrapped_qlen(
                q,
                ke,
                ve,
                o_fnuz_fb,
                k_fnuz,
                v_fnuz,
                qo_indptr,
                kv_indptr,
                kv_indices,
                qlen_mask,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )
            o_fnuz_ref = torch.empty_like(q)
            extend_attention_fwd(
                q,
                ke,
                ve,
                o_fnuz_ref,
                k_fnuz.to(q.dtype),
                v_fnuz.to(q.dtype),
                qo_indptr,
                kv_indptr,
                kv_indices,
                full_mask,
                True,
                mask_indptr,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
            )
            self.assertTrue(torch.equal(o_fnuz_fb, o_fnuz_ref))

        # Part B P1-A: explicit KV dtype whitelist rejects packed FP4 (float4_e2m1fn_x2)
        # in both can_handle_bispec_tree_verify and warmup_bispec_tree_verify_attn.
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        if fp4_dtype is not None:
            k_fp4 = torch.zeros_like(k_buf, dtype=torch.uint8).view(fp4_dtype)
            v_fp4 = torch.zeros_like(v_buf, dtype=torch.uint8).view(fp4_dtype)
            self.assertFalse(
                can_handle_bispec_tree_verify(
                    q,
                    ke,
                    ve,
                    o_ref,
                    k_fp4,
                    v_fp4,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    full_mask,
                    True,
                    mask_indptr,
                    width,
                )
            )
            warmup_bispec_tree_verify_attn(
                h_q,
                h_kv,
                head_dim,
                widths=(4,),
                batch_sizes=(1,),
                kv_dtype=fp4_dtype,
                device="cuda",
            )

        # P1-G: expanded scalar QLEN_ONLY mask, expanded sinks, and strided-2 indptr/indices
        # views must normalize cleanly on fast path without reading out-of-stride garbage.
        w8 = 8
        q8 = q[:w8].contiguous()
        ke8 = ke[:w8].contiguous()
        ve8 = ve[:w8].contiguous()
        qo8_str = torch.tensor([0, 999, w8, 999], dtype=torch.int32, device=dev)[::2]
        kv8_str = torch.tensor([0, 999, 64, 999], dtype=torch.int32, device=dev)[::2]
        kvidx8_str = torch.arange(128, dtype=torch.int32, device=dev)[::2]
        exp_mask8 = torch.tensor(True, device=dev, dtype=torch.bool).expand(w8 * w8)
        exp_sinks = torch.tensor([0.25], device=dev, dtype=torch.float32).expand(h_q)
        o_str = torch.empty_like(q8)
        o_con = torch.empty_like(q8)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q8,
                ke8,
                ve8,
                o_str,
                k_buf,
                v_buf,
                qo8_str,
                kv8_str,
                kvidx8_str,
                exp_mask8,
                True,
                None,
                w8,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sinks=exp_sinks,
                mask_mode=TreeMaskMode.QLEN_ONLY,
            )
        )
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q8,
                ke8,
                ve8,
                o_con,
                k_buf,
                v_buf,
                qo8_str.contiguous(),
                kv8_str.contiguous(),
                kvidx8_str.contiguous(),
                exp_mask8.contiguous(),
                True,
                None,
                w8,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sinks=exp_sinks.contiguous(),
                mask_mode=TreeMaskMode.QLEN_ONLY,
            )
        )
        self.assertTrue(torch.equal(o_str, o_con))

        # P1-H: expanded FULL_MASK offsets exceeding INT32_MAX must raise ValueError
        # before any int32 cast or scatter (257 reqs * W=64 * prefix=131072 > INT32_MAX).
        huge_bs, huge_w, huge_pref = 257, 64, 131072
        huge_qo = torch.arange(
            0, (huge_bs + 1) * huge_w, huge_w, dtype=torch.int32, device=dev
        )
        huge_kv = torch.arange(
            0, (huge_bs + 1) * huge_pref, huge_pref, dtype=torch.int32, device=dev
        )
        huge_qlen = torch.ones(
            (huge_bs * huge_w * huge_w,), dtype=torch.bool, device=dev
        )
        with self.assertRaises(ValueError):
            _expand_compact_mask_to_full_mask(
                huge_qlen,
                huge_kv,
                huge_qo,
                huge_w,
                TreeMaskMode.QLEN_ONLY,
                cap_prefix_tokens=huge_bs * huge_pref,
            )

        # P2-N: head_dim=16 FP8 KV fallback (logit_cap=30.0, bf16_dot=False) must
        # materialize BF16 KV cleanly instead of crashing NVIDIA Triton K>=32 FP8 dot.
        d16_fb = 16
        sm16_fb = 1.0 / (d16_fb**0.5)
        q16_fb = torch.randn((4, 8, d16_fb), dtype=torch.bfloat16, device=dev) * 0.2
        ke16_fb = torch.randn((4, 2, d16_fb), dtype=torch.bfloat16, device=dev) * 0.2
        ve16_fb = torch.randn((4, 2, d16_fb), dtype=torch.bfloat16, device=dev) * 0.2
        kb16_fb = (torch.randn((64, 2, d16_fb), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        vb16_fb = (torch.randn((64, 2, d16_fb), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        o16_fb = torch.empty_like(q16_fb)
        o16_fb_ref = torch.empty_like(q16_fb)
        qo16_fb = torch.tensor([0, 4], dtype=torch.int32, device=dev)
        kv16_fb = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        kvidx16_fb = torch.arange(64, dtype=torch.int32, device=dev)
        wrapped_none = make_bispec_tree_verify_extend_fwd(extend_attention_fwd)
        wrapped_none(
            q16_fb,
            ke16_fb,
            ve16_fb,
            o16_fb,
            kb16_fb,
            vb16_fb,
            qo16_fb,
            kv16_fb,
            kvidx16_fb,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=sm16_fb,
            logit_cap=30.0,
        )
        extend_attention_fwd(
            q16_fb,
            ke16_fb,
            ve16_fb,
            o16_fb_ref,
            kb16_fb.to(q16_fb.dtype),
            vb16_fb.to(q16_fb.dtype),
            qo16_fb,
            kv16_fb,
            kvidx16_fb,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=sm16_fb,
            logit_cap=30.0,
        )
        self.assertTrue(torch.equal(o16_fb, o16_fb_ref))

        # P2-K: warmup_bispec_tree_verify_attn checks CUDA availability before device resolution.
        with mock.patch("torch.cuda.is_available", return_value=False):
            with mock.patch(
                "torch.cuda.current_device",
                side_effect=AssertionError(
                    "must not query current_device without CUDA"
                ),
            ):
                warmup_bispec_tree_verify_attn(
                    h_q, h_kv, head_dim, widths=(4,), batch_sizes=(1,), device="cuda"
                )

        # Undersized 1-byte/row uint8 mask for width=20 must be rejected by can_handle.
        bad_u8 = torch.ones((bs * width,), dtype=torch.uint8, device=dev)
        self.assertFalse(
            can_handle_bispec_tree_verify(
                q,
                ke,
                ve,
                o_ref,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                bad_u8,
                True,
                None,
                width,
                mask_mode=TreeMaskMode.QLEN_ONLY_BITPACKING,
            )
        )

    def test_fp8_pv_underflow_counterexample_byte_decode_head16_and_multistream(self):
        """Regression for P1 #5, #6, #7 and P2 #10, #11."""
        dev = torch.device("cuda")
        # 1) Codex P1 #6 counterexample: width=4, G=8, D=128, S=128, Q=e0, K[64]=80*e0, V[:64]=e0.
        bs, width, h_q, h_kv, head_dim, prefix_len = 1, 4, 32, 4, 128, 128
        sm_scale = 1.0 / (head_dim**0.5)
        q = torch.zeros((bs * width, h_q, head_dim), dtype=torch.bfloat16, device=dev)
        q[:, :, 0] = 1.0
        ke = torch.zeros((bs * width, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        ve = torch.zeros((bs * width, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        k_fp8 = torch.zeros(
            (prefix_len, h_kv, head_dim), dtype=torch.float32, device=dev
        )
        k_fp8[64, :, 0] = 80.0
        k_fp8 = k_fp8.to(torch.float8_e4m3fn)
        v_fp8 = torch.zeros(
            (prefix_len, h_kv, head_dim), dtype=torch.float32, device=dev
        )
        v_fp8[:64, :, 0] = 1.0
        v_fp8 = v_fp8.to(torch.float8_e4m3fn)

        qo_indptr = torch.tensor([0, width], dtype=torch.int32, device=dev)
        kv_indptr = torch.tensor([0, prefix_len], dtype=torch.int32, device=dev)
        kv_indices = torch.arange(prefix_len, dtype=torch.int32, device=dev)

        # Exact FP32 reference for query 0: 64 keys with logit 0 (V=1), 63 prefix + 1 draft with
        # logit 0 (V=0), and 1 key (idx 64) with logit 80 / sqrt(128) (V=0).
        logits_0 = torch.zeros((prefix_len + 1,), dtype=torch.float32, device=dev)
        logits_0[64] = 80.0 * sm_scale
        probs_0 = torch.softmax(logits_0, dim=0)
        expected_val = float(probs_0[:64].sum().item())  # ~0.04903

        for force_bytes in (False, True):
            o_fp8 = torch.empty_like(q)
            ran = bispec_tree_verify_splitkv_fwd(
                q,
                ke,
                ve,
                o_fp8,
                k_fp8,
                v_fp8,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                width,
                1.0,
                1.0,
                sm_scale=sm_scale,
                _force_fp8_byte_decode=force_bytes,
            )
            self.assertTrue(ran)
            got_val = float(o_fp8[0, 0, 0].float().item())
            self.assertAlmostEqual(
                got_val,
                expected_val,
                delta=1e-3,
                msg=f"FP8 P*V underflow (force_bytes={force_bytes}): got {got_val} vs {expected_val}",
            )

        # 2) P2 #11: head_dim=16 with FP8 KV pool must match exact float32 reference parity.
        d16 = 16
        sm16 = 1.0 / (d16**0.5)
        q16 = torch.randn((4, 8, d16), dtype=torch.bfloat16, device=dev) * 0.2
        ke16 = torch.randn((4, 2, d16), dtype=torch.bfloat16, device=dev) * 0.2
        ve16 = torch.randn((4, 2, d16), dtype=torch.bfloat16, device=dev) * 0.2
        kb16 = (torch.randn((64, 2, d16), device=dev) * 0.5).to(torch.float8_e4m3fn)
        vb16 = (torch.randn((64, 2, d16), device=dev) * 0.5).to(torch.float8_e4m3fn)
        o16 = torch.empty_like(q16)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q16,
                ke16,
                ve16,
                o16,
                kb16,
                vb16,
                torch.tensor([0, 4], dtype=torch.int32, device=dev),
                torch.tensor([0, 64], dtype=torch.int32, device=dev),
                torch.arange(64, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                4,
                1.0,
                1.0,
                sm_scale=sm16,
            )
        )
        # Exact FP32 GQA reference for head_dim=16 (64 prefix + 4 causal draft keys).
        k_all16 = torch.cat([kb16.float(), ke16.float()], dim=0).repeat_interleave(
            4, dim=1
        )  # [68, 8, 16]
        v_all16 = torch.cat([vb16.float(), ve16.float()], dim=0).repeat_interleave(
            4, dim=1
        )  # [68, 8, 16]
        scores16 = torch.einsum("qhd,khd->hqk", q16.float(), k_all16) * sm16
        causal_mask16 = torch.ones((4, 68), dtype=torch.bool, device=dev)
        causal_mask16[:, 64:] = torch.tril(
            torch.ones((4, 4), dtype=torch.bool, device=dev)
        )
        scores16 = scores16.masked_fill(~causal_mask16.unsqueeze(0), float("-inf"))
        ref16 = torch.einsum("hqk,khd->qhd", torch.softmax(scores16, dim=-1), v_all16)
        torch.testing.assert_close(o16.float(), ref16, atol=2e-2, rtol=2e-2)

        # 3) P1 #5 & P2 #10: warmup(device="cuda") normalizes to the exact same cache key
        #    and capacity as "cuda:0", and two independent CUDA graphs replay concurrently
        #    on separate streams with distinct exact outputs and zero workspace races.
        self.assertEqual(_normalize_device("cuda"), _normalize_device("cuda:0"))
        cur_stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        _, dev_idx = _normalize_device("cuda")
        cache_key = (dev_idx, cur_stream_ptr, h_q, head_dim)
        # P2-3: split-KV merge keeps normalized denominator l separate from max m so
        # huge equal logits (2^28) preserve exact 2/3 mass instead of collapsing to 1/2.
        q_lse = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        q_lse[:, :, 0] = 2.0**15
        ke_lse = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_lse[:, :, 0] = 2.0**15
        ve_lse = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        kb_lse = torch.zeros((2, 1, 16), dtype=torch.float32, device=dev)
        kb_lse[:, :, 0] = 2.0**15
        vb_lse = torch.zeros((2, 1, 16), dtype=torch.float32, device=dev)
        vb_lse[:, :, 0] = 1.0
        o_lse = torch.empty_like(q_lse)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_lse,
                ke_lse,
                ve_lse,
                o_lse,
                kb_lse,
                vb_lse,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.arange(2, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertAlmostEqual(float(o_lse[0, 0, 0].item()), 2.0 / 3.0, delta=1e-3)

        # R5-15: 256 prefix tokens with V = 2^120*e0 across 2 splits of 128 must keep
        # o_p normalized via bounded convex weights (no FP32 2^128 numerator overflow).
        q_ov = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ke_ov = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_ov = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_ov = torch.zeros((256, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_ov = torch.zeros((256, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_ov[:, :, 0] = 2.0**120
        o_ov = torch.empty_like(q_ov)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_ov,
                ke_ov,
                ve_ov,
                o_ov,
                kb_ov,
                vb_ov,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 256], dtype=torch.int32, device=dev),
                torch.arange(256, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(o_ov).all())
        self.assertAlmostEqual(
            float(o_ov[0, 0, 0].float().item()) / ((256.0 / 257.0) * (2.0**120)),
            1.0,
            delta=2e-2,
        )

        # R5-16: FP16 Q + E4M3FN KV with logit -18 (e^-18 < FP16 min subnormal) uses
        # FP32 PV dot so contributing values are preserved (~0.05546, never 0.0).
        q_r16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        q_r16[0, 0, 0] = 1.0
        ke_r16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        ve_r16 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        kb_r16_f = torch.zeros((128, 1, 16), dtype=torch.float32, device=dev)
        kb_r16_f[1:, 0, 0] = -72.0  # -72 * 0.25 = -18.0
        kb_r16 = kb_r16_f.to(torch.float8_e4m3fn)
        vb_r16_f = torch.zeros((128, 1, 16), dtype=torch.float32, device=dev)
        vb_r16_f[1:, 0, 0] = 448.0
        vb_r16 = vb_r16_f.to(torch.float8_e4m3fn)
        o_r16 = torch.empty_like(q_r16)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r16,
                ke_r16,
                ve_r16,
                o_r16,
                kb_r16,
                vb_r16,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                torch.arange(128, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                128.0,
                sm_scale=0.25,
            )
        )
        expected_r16 = (127.0 * math.exp(-18.0) * 448.0 * 128.0) / (
            2.0 + 127.0 * math.exp(-18.0)
        )
        self.assertAlmostEqual(
            float(o_r16[0, 0, 0].float().item()), expected_r16, delta=1e-3
        )

        # R5-17: BF16 Q = 2^20*e0 with FP16 prefix K = 2^-14*e0 (logit = 16) must upcast
        # K to BF16 rather than narrowing BF16 Q to FP16 (+inf).
        q_r17 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        q_r17[0, 0, 0] = 2.0**20
        ke_r17 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r17 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_r17 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        kb_r17[0, 0, 0] = 2.0**-14
        vb_r17 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        vb_r17[0, 0, 0] = 1.0
        o_r17 = torch.empty_like(q_r17)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r17,
                ke_r17,
                ve_r17,
                o_r17,
                kb_r17,
                vb_r17,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
                bf16_dot=False,
            )
        )
        self.assertTrue(torch.isfinite(o_r17).all())
        self.assertAlmostEqual(
            float(o_r17[0, 0, 0].float().item()),
            1.0 / (1.0 + math.exp(-16.0)),
            delta=1e-2,
        )

        # R6-7: reverse mixed precision FP16 Q + BF16 prefix K/V (V=2^16, K=2^16) must NOT
        # narrow BF16 K/V to FP16 infinity; zero draft -> exact 32768.0 finite.
        q_r67 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        q_r67[0, 0, 0] = 2.0**-12
        ke_r67 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        ve_r67 = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        kb_r67 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_r67[0, 0, 0] = 2.0**16  # > FP16 max!
        vb_r67 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r67[0, 0, 0] = 2.0**16  # > FP16 max!
        o_r67 = torch.empty_like(q_r67)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r67,
                ke_r67,
                ve_r67,
                o_r67,
                kb_r67,
                vb_r67,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        # Q*K*sm_scale = 2^-12 * 2^16 * 0.25 = 4.0; draft logit = 0 -> w = sigmoid(4) * 65536 = 64357.
        # Also check equal-logit Q=0 -> 32768.0 exact!
        self.assertTrue(torch.isfinite(o_r67).all())
        q_r67_z = torch.zeros((1, 1, 16), dtype=torch.float16, device=dev)
        o_r67_z = torch.empty_like(q_r67_z)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r67_z,
                ke_r67,
                ve_r67,
                o_r67_z,
                kb_r67,
                vb_r67,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertAlmostEqual(
            float(o_r67_z[0, 0, 0].float().item()), 32768.0, delta=16.0
        )

        # R6-8: ordinary FP16 Q + FP16 prefix V=57344 (v_scale=1, logit=-18) AND FP16 draft PV
        # must both preserve ~0.05546 via FP32 PV accumulation (never flushed to FP16 0.0).
        kb_r68 = torch.zeros((128, 1, 16), dtype=torch.float16, device=dev)
        kb_r68[1:, 0, 0] = -72.0
        vb_r68 = torch.zeros((128, 1, 16), dtype=torch.float16, device=dev)
        vb_r68[1:, 0, 0] = 57344.0
        o_r68 = torch.empty_like(q_r16)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r16,
                ke_r16,
                ve_r16,
                o_r68,
                kb_r68,
                vb_r68,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                torch.arange(128, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertAlmostEqual(
            float(o_r68[0, 0, 0].float().item()), expected_r16, delta=1e-3
        )
        # Draft FP16 PV underflow check (128 causal draft keys, query 127 sees all 128).
        qd_r68 = torch.zeros((128, 1, 16), dtype=torch.float16, device=dev)
        qd_r68[127, 0, 0] = 1.0
        ked_r68 = torch.zeros((128, 1, 16), dtype=torch.float16, device=dev)
        ked_r68[:127, 0, 0] = -72.0
        ved_r68 = torch.zeros((128, 1, 16), dtype=torch.float16, device=dev)
        ved_r68[:127, 0, 0] = 57344.0
        od_r68 = torch.empty_like(qd_r68)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                qd_r68,
                ked_r68,
                ved_r68,
                od_r68,
                torch.zeros((1, 1, 16), dtype=torch.float16, device=dev),
                torch.zeros((1, 1, 16), dtype=torch.float16, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                128,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertAlmostEqual(
            float(od_r68[127, 0, 0].float().item()), expected_r16, delta=1e-3
        )

        # Standard FP32 online-softmax operational domain: 128 equal-logit prefix &
        # draft tokens with large V=2^118 stay finite ((128/129)*2^118) and large
        # in-domain Q@K (2^55 * 2^55 * 0.25) stay exact across both stages.
        kb_r69 = torch.zeros((128, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r69 = torch.zeros((128, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r69[:, :, 0] = 2.0**118
        o_r69 = torch.empty_like(q_ov)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_ov,
                ke_ov,
                ve_ov,
                o_r69,
                kb_r69,
                vb_r69,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                torch.arange(128, dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(o_r69).all())
        self.assertAlmostEqual(
            float(o_r69[0, 0, 0].float().item()) / ((128.0 / 129.0) * (2.0**118)),
            1.0,
            delta=2e-2,
        )

        q_r610 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        q_r610[0, 0, 0] = 2.0**55
        ke_r610 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r610 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_r610 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_r610[0, 0, 0] = 2.0**55
        vb_r610 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r610[0, 0, 0] = 1.0
        o_r610 = torch.empty_like(q_r610)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r610,
                ke_r610,
                ve_r610,
                o_r610,
                kb_r610,
                vb_r610,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(o_r610).all())
        self.assertAlmostEqual(float(o_r610[0, 0, 0].float().item()), 1.0, delta=1e-2)

        qd_r69 = torch.zeros((128, 1, 16), dtype=torch.bfloat16, device=dev)
        ked_r69 = torch.zeros((128, 1, 16), dtype=torch.bfloat16, device=dev)
        ved_r69 = torch.zeros((128, 1, 16), dtype=torch.bfloat16, device=dev)
        ved_r69[:, :, 0] = 2.0**118
        od_r69 = torch.empty_like(qd_r69)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                qd_r69,
                ked_r69,
                ved_r69,
                od_r69,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.tensor([0, 128], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                128,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(od_r69).all())
        self.assertAlmostEqual(
            float(od_r69[127, 0, 0].float().item()) / ((128.0 / 129.0) * (2.0**118)),
            1.0,
            delta=2e-2,
        )

        # R7-3 & R8-P2-1: 2-query causal tile with Q[0]=[1]+[2^-126]*255 and large
        # neighbor Q[1]=2^40*e0 must NOT tile-prescale Q[0] (which would flush 2^-126
        # to 0 -> 0.5 instead of ~0.7303).
        q_r73 = torch.zeros((2, 1, 256), dtype=torch.bfloat16, device=dev)
        q_r73[0, 0, :] = 2.0**-126
        q_r73[0, 0, 0] = 1.0
        q_r73[1, 0, 0] = 2.0**40
        kb_r73 = torch.full((1, 1, 256), 2.0**127, dtype=torch.bfloat16, device=dev)
        kb_r73[0, 0, 0] = 0.0
        vb_r73 = torch.ones((1, 1, 256), dtype=torch.bfloat16, device=dev)
        ke_r73 = torch.zeros((2, 1, 256), dtype=torch.bfloat16, device=dev)
        ve_r73 = torch.zeros((2, 1, 256), dtype=torch.bfloat16, device=dev)
        o_r73 = torch.empty_like(q_r73)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r73,
                ke_r73,
                ve_r73,
                o_r73,
                kb_r73,
                vb_r73,
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=2.0**-9,
            )
        )
        expected_r73 = 1.0 / (1.0 + math.exp(-255.0 / 256.0))
        self.assertAlmostEqual(
            float(o_r73[0, 0, 0].float().item()), expected_r73, delta=2e-2
        )

        # R8-P2-3: FP32 Q=2^14*e0 with K_prefix == K_draft == (1 + 2^-12)*e0 uses exact
        # IEEE FP32 matmul in BOTH stages (0.5 parity, never 0.982 TF32 rounding drift).
        q_p23 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        q_p23[0, 0, 0] = float(2.0**14)
        k_p23 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        k_p23[0, 0, 0] = 1.0 + float(2.0**-12)
        vb_p23 = torch.ones((1, 1, 16), dtype=torch.float32, device=dev)
        ve_p23 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        o_p23 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_p23,
                k_p23,
                ve_p23,
                o_p23,
                k_p23,
                vb_p23,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=1.0,
            )
        )
        self.assertAlmostEqual(float(o_p23[0, 0, 0].item()), 0.5, delta=1e-4)

        # R9-A2a-attn #6: mixed FP32 Q=(1+2^-12, 1) + BF16 prefix K=(2^14, -2^14) +
        # FP32 draft K=(2^14, -2^14) must use IEEE FP32 QK in Stage 1 too (0.5, not 0.018).
        q_mix32 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        q_mix32[0, 0, 0] = 1.0 + float(2.0**-12)
        q_mix32[0, 0, 1] = 1.0
        ke_mix32 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        ke_mix32[0, 0, 0] = float(2.0**14)
        ke_mix32[0, 0, 1] = -float(2.0**14)
        kb_mix16 = ke_mix32.to(torch.bfloat16)
        vb_mix16 = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_mix32 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        o_mix32 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_mix32,
                ke_mix32,
                ve_mix32,
                o_mix32,
                kb_mix16,
                vb_mix16,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=1.0,
            )
        )
        self.assertAlmostEqual(float(o_mix32[0, 0, 0].item()), 0.5, delta=1e-4)

        # R8-P2-4 & R9-A2a-attn P2-4: Stage 2 FP64 final mix o_p*(wp_norm*v_scale) avoids
        # BOTH underflow (2.06e-9 * 2^-126 * 2^127 -> 4.122e-9) AND large-weight shift
        # overflow (wp_norm=0.5, o_p=2^10, v_scale=2^102 -> 2^111, never inf).
        q_p24 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        q_p24[0, 0, 0] = 1.0
        kb_p24 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_p24[0, 0, 0] = -20.0
        vb_p24 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_p24[0, 0, 0] = 2.0**127
        ke_p24 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_p24 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        o_p24 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_p24,
                ke_p24,
                ve_p24,
                o_p24,
                kb_p24,
                vb_p24,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                float(2.0**-126),
                sm_scale=1.0,
            )
        )
        expected_p24 = (math.exp(-20.0) / (1.0 + math.exp(-20.0))) * 2.0
        self.assertAlmostEqual(
            float(o_p24[0, 0, 0].item()) / expected_p24, 1.0, delta=2e-2
        )
        vb_p24_hi = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_p24_hi[0, 0, 0] = 2.0**10
        o_p24_hi = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                ke_p24,
                ve_p24,
                o_p24_hi,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                vb_p24_hi,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                float(2.0**102),
                sm_scale=1.0,
            )
        )
        self.assertTrue(torch.isfinite(o_p24_hi).all())
        self.assertAlmostEqual(
            float(o_p24_hi[0, 0, 0].item()) / (2.0**111), 1.0, delta=1e-2
        )

        # R11-A2a-attn P2-7: uniform FP32 base-2 scaling in Stage 1 prefix and Stage 2
        # draft preserves exact prefix/draft tie symmetry (Q=6144, K_prefix=2048,
        # K_draft=4096, k_scale=2.0, sm_scale=0.625 -> identical logit -> 0.5 weight).
        q_tie = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        q_tie[0, 0, 0] = 6144.0
        kb_tie = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        kb_tie[0, 0, 0] = 2048.0
        ke_tie = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ke_tie[0, 0, 0] = 4096.0
        vb_tie = torch.ones((1, 1, 16), dtype=torch.bfloat16, device=dev)
        for ks_tie in (2.0, torch.tensor([2.0], dtype=torch.float32, device=dev)):
            o_tie = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q_tie,
                    ke_tie,
                    ve_p24,
                    o_tie,
                    kb_tie,
                    vb_tie,
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0, 1], dtype=torch.int32, device=dev),
                    torch.tensor([0], dtype=torch.int32, device=dev),
                    None,
                    True,
                    None,
                    1,
                    ks_tie,
                    1.0,
                    sm_scale=0.625,
                )
            )
            self.assertTrue(torch.isfinite(o_tie).all())
            self.assertAlmostEqual(float(o_tie[0, 0, 0].item()), 0.5, delta=1e-3)

        # R10-A2a-attn P2-4: Stage 2 retains FP64 through prefix + draft addition so
        # V_prefix=2^127, V_draft=-2^127, v_scale=4.0 cancels 2^128 - 2^126 = 3*2^126
        # cleanly without narrowing 2^128 to FP32 inf first.
        vb_r10_4 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r10_4[0, 0, 0] = 2.0**127
        ve_r10_4 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r10_4[0, 0, 0] = -(2.0**127)
        o_r10_4 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                ke_p24,
                ve_r10_4,
                o_r10_4,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                vb_r10_4,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                4.0,
                sm_scale=1.0,
            )
        )
        self.assertTrue(torch.isfinite(o_r10_4).all())
        self.assertAlmostEqual(
            float(o_r10_4[0, 0, 0].item()) / (3.0 * (2.0**126)), 1.0, delta=1e-2
        )

        # R7-5: W=512 draft with logit 0 (V=0), logit -87 (V=2^127), remaining -87 (V=0)
        # keeps probabilities unshifted so exp(-87) never underflows BF16 (~2.80, not 0.0).
        q_r75 = torch.zeros((512, 1, 16), dtype=torch.bfloat16, device=dev)
        q_r75[:, 0, 0] = 1.0
        ke_r75 = torch.zeros((512, 1, 16), dtype=torch.bfloat16, device=dev)
        ke_r75[1:, 0, 0] = -87.0
        ve_r75 = torch.zeros((512, 1, 16), dtype=torch.bfloat16, device=dev)
        ve_r75[1, 0, 0] = 2.0**127
        o_r75 = torch.empty_like(q_r75)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_r75,
                ke_r75,
                ve_r75,
                o_r75,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                torch.tensor([0, 512], dtype=torch.int32, device=dev),
                torch.tensor([0, 0], dtype=torch.int32, device=dev),
                torch.zeros((0,), dtype=torch.int32, device=dev),
                None,
                True,
                None,
                512,
                1.0,
                1.0,
                sm_scale=1.0,
            )
        )
        expected_r75 = math.exp(-87.0) * (2.0**127)
        self.assertTrue(torch.isfinite(o_r75).all())
        self.assertAlmostEqual(
            float(o_r75[511, 0, 0].float().item()), expected_r75, delta=0.15
        )

        # R7-6: BF16 Q with FP32 prefix V=FP32_MAX, zero draft, FP32 O preserves FP32 PV
        # without narrowing V to BF16 (+inf) -> finite ~0.5 * FP32_MAX.
        f32_max = float(torch.finfo(torch.float32).max)
        kb_r76 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        vb_r76 = torch.zeros((1, 1, 16), dtype=torch.float32, device=dev)
        vb_r76[0, 0, 0] = f32_max
        o_r76 = torch.empty((1, 1, 16), dtype=torch.float32, device=dev)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_ov,
                ke_ov,
                ve_ov,
                o_r76,
                kb_r76,
                vb_r76,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(o_r76).all())
        self.assertAlmostEqual(
            float(o_r76[0, 0, 0].item()) / (0.5 * f32_max), 1.0, delta=1e-2
        )

        # R7-7: prefix V=2^127 with v_scale=2.0 and equal-logit zero draft applies v_scale
        # at Stage 2 convex merge (wp_norm * v_scale in FP64) -> finite 2^127 (not inf).
        vb_r77 = torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev)
        vb_r77[0, 0, 0] = 2.0**127
        o_r77 = torch.empty_like(q_ov)
        self.assertTrue(
            bispec_tree_verify_splitkv_fwd(
                q_ov,
                ke_ov,
                ve_ov,
                o_r77,
                torch.zeros((1, 1, 16), dtype=torch.bfloat16, device=dev),
                vb_r77,
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0, 1], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                None,
                True,
                None,
                1,
                1.0,
                2.0,
                sm_scale=0.25,
            )
        )
        self.assertTrue(torch.isfinite(o_r77).all())
        self.assertAlmostEqual(
            float(o_r77[0, 0, 0].float().item()) / (2.0**127), 1.0, delta=2e-2
        )

        def _jit_cache_size(fn) -> int:
            if hasattr(fn, "device_caches"):
                return len(fn.device_caches[dev_idx][0])
            return len(fn.cache[dev_idx])

        # P2-T, P2-4 & R5-13: warmup deduplication covers COMPACT_WIDTH, (num_splits == 1),
        # and noncompact w == 1 / div16 specializations, so BOTH compact ((16,16), (1,12))
        # and noncompact FULL_MASK ((1,1), (1,2) with varying prefix_len=19) launches hit
        # already-warmed Triton specializations with zero recompilation.
        warmup_bispec_tree_verify_attn(
            h_q,
            h_kv,
            head_dim,
            widths=(1, 2, 4, 12, 16),
            batch_sizes=(1, 2, 16),
            mask_modes=(TreeMaskMode.FULL_MASK, TreeMaskMode.QLEN_ONLY),
            device="cuda",
        )
        s1_cache_after = _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel)
        s2_cache_after = _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel)
        self.assertGreater(s1_cache_after, 0)
        self.assertGreater(s2_cache_after, 0)
        for chk_bs, chk_w, chk_mode, chk_pref in (
            (16, 16, TreeMaskMode.QLEN_ONLY, 64),
            (1, 12, TreeMaskMode.QLEN_ONLY, 64),
            (1, 1, TreeMaskMode.FULL_MASK, 19),
            (1, 2, TreeMaskMode.FULL_MASK, 19),
        ):
            q_chk = torch.zeros(
                (chk_bs * chk_w, h_q, head_dim), dtype=torch.bfloat16, device=dev
            )
            ke_chk = torch.zeros(
                (chk_bs * chk_w, h_kv, head_dim), dtype=torch.bfloat16, device=dev
            )
            ve_chk = torch.zeros(
                (chk_bs * chk_w, h_kv, head_dim), dtype=torch.bfloat16, device=dev
            )
            o_chk = torch.empty_like(q_chk)
            kb_chk = torch.zeros(
                (chk_bs * chk_pref, h_kv, head_dim), dtype=torch.bfloat16, device=dev
            )
            vb_chk = torch.zeros(
                (chk_bs * chk_pref, h_kv, head_dim), dtype=torch.bfloat16, device=dev
            )
            if chk_mode == TreeMaskMode.FULL_MASK:
                cm_chk = torch.ones(
                    (chk_bs * chk_w * (chk_pref + chk_w),), dtype=torch.bool, device=dev
                )
                mi_chk = torch.arange(0, chk_bs + 1, dtype=torch.int32, device=dev) * (
                    chk_w * (chk_pref + chk_w)
                )
            else:
                cm_chk = torch.ones(
                    (chk_bs * chk_w * chk_w,), dtype=torch.bool, device=dev
                )
                mi_chk = None
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q_chk,
                    ke_chk,
                    ve_chk,
                    o_chk,
                    kb_chk,
                    vb_chk,
                    torch.arange(
                        0, (chk_bs + 1) * chk_w, chk_w, dtype=torch.int32, device=dev
                    ),
                    torch.arange(
                        0,
                        (chk_bs + 1) * chk_pref,
                        chk_pref,
                        dtype=torch.int32,
                        device=dev,
                    ),
                    torch.arange(chk_bs * chk_pref, dtype=torch.int32, device=dev),
                    cm_chk,
                    True,
                    mi_chk,
                    chk_w,
                    1.0,
                    1.0,
                    extend_seq_lens_cpu=[chk_w] * chk_bs,
                    mask_mode=chk_mode,
                )
            )
        self.assertEqual(
            _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel), s1_cache_after
        )
        self.assertEqual(
            _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel),
            s2_cache_after,
        )

        # R6-6 & R8-JIT: verify stride-div16 (bs=9, Hq=Hkv=1, D=24, W=2 vs W=3),
        # Stage 2 tile-count boundaries (W=240, 256, 479, 481), and zero serving-time JIT
        # misses on Qwen3-30B-shape arbitrary prompt/tree widths (W=1,3,5,6,9,17,45,256,857).
        for r66_hq, r66_hkv, r66_d, r66_bs, r66_ws in (
            (1, 1, 24, 9, (2, 3)),
            (1, 1, 16, 1, (240, 256, 479, 481)),
        ):
            warmup_bispec_tree_verify_attn(
                r66_hq,
                r66_hkv,
                r66_d,
                widths=r66_ws,
                batch_sizes=(r66_bs,),
                mask_modes=(TreeMaskMode.FULL_MASK,),
                device="cuda",
            )
            s1_r66 = _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel)
            s2_r66 = _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel)
            for chk_w in r66_ws:
                chk_pref = 19
                q_c = torch.zeros(
                    (r66_bs * chk_w, r66_hq, r66_d), dtype=torch.bfloat16, device=dev
                )
                ke_c = torch.zeros(
                    (r66_bs * chk_w, r66_hkv, r66_d), dtype=torch.bfloat16, device=dev
                )
                ve_c = torch.zeros(
                    (r66_bs * chk_w, r66_hkv, r66_d), dtype=torch.bfloat16, device=dev
                )
                o_c = torch.empty_like(q_c)
                kb_c = torch.zeros(
                    (r66_bs * chk_pref, r66_hkv, r66_d),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                vb_c = torch.zeros(
                    (r66_bs * chk_pref, r66_hkv, r66_d),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                cm_c = torch.ones(
                    (r66_bs * chk_w * (chk_pref + chk_w),),
                    dtype=torch.bool,
                    device=dev,
                )
                mi_c = torch.arange(0, r66_bs + 1, dtype=torch.int32, device=dev) * (
                    chk_w * (chk_pref + chk_w)
                )
                self.assertTrue(
                    bispec_tree_verify_splitkv_fwd(
                        q_c,
                        ke_c,
                        ve_c,
                        o_c,
                        kb_c,
                        vb_c,
                        torch.arange(
                            0,
                            (r66_bs + 1) * chk_w,
                            chk_w,
                            dtype=torch.int32,
                            device=dev,
                        ),
                        torch.arange(
                            0,
                            (r66_bs + 1) * chk_pref,
                            chk_pref,
                            dtype=torch.int32,
                            device=dev,
                        ),
                        torch.arange(r66_bs * chk_pref, dtype=torch.int32, device=dev),
                        cm_c,
                        True,
                        mi_c,
                        chk_w,
                        1.0,
                        1.0,
                        extend_seq_lens_cpu=[chk_w] * r66_bs,
                        mask_mode=TreeMaskMode.FULL_MASK,
                    )
                )
            self.assertEqual(
                _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel), s1_r66
            )
            self.assertEqual(
                _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel), s2_r66
            )
        # Qwen3-30B-shape serving-time zero-JIT check across arbitrary widths & prompt prefills.
        warmup_bispec_tree_verify_attn(
            32,
            4,
            128,
            widths=(4, 8, 12, 16, 20, 24, 28, 32, 40, 48),
            batch_sizes=(1,),
            mask_modes=(TreeMaskMode.QLEN_ONLY, TreeMaskMode.FULL_MASK, None),
            device="cuda",
        )
        s1_q3 = _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel)
        s2_q3 = _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel)
        for chk_w, chk_mode in (
            (1, None),
            (3, None),
            (5, None),
            (6, None),
            (9, None),
            (17, None),
            (45, None),
            (256, None),
            (857, None),
            (5, TreeMaskMode.FULL_MASK),
            (6, TreeMaskMode.FULL_MASK),
            (857, TreeMaskMode.FULL_MASK),
        ):
            chk_pref = 19
            q_q3 = torch.zeros((chk_w, 32, 128), dtype=torch.bfloat16, device=dev)
            ke_q3 = torch.zeros((chk_w, 4, 128), dtype=torch.bfloat16, device=dev)
            ve_q3 = torch.zeros((chk_w, 4, 128), dtype=torch.bfloat16, device=dev)
            o_q3 = torch.empty_like(q_q3)
            kb_q3 = torch.zeros((chk_pref, 4, 128), dtype=torch.bfloat16, device=dev)
            vb_q3 = torch.zeros((chk_pref, 4, 128), dtype=torch.bfloat16, device=dev)
            cm_q3 = (
                None
                if chk_mode is None
                else torch.ones(
                    (chk_w * (chk_pref + chk_w),), dtype=torch.bool, device=dev
                )
            )
            mi_q3 = (
                None
                if chk_mode is None
                else torch.tensor(
                    [0, chk_w * (chk_pref + chk_w)], dtype=torch.int32, device=dev
                )
            )
            self.assertTrue(
                bispec_tree_verify_splitkv_fwd(
                    q_q3,
                    ke_q3,
                    ve_q3,
                    o_q3,
                    kb_q3,
                    vb_q3,
                    torch.tensor([0, chk_w], dtype=torch.int32, device=dev),
                    torch.tensor([0, chk_pref], dtype=torch.int32, device=dev),
                    torch.arange(chk_pref, dtype=torch.int32, device=dev),
                    cm_q3,
                    True,
                    mi_q3,
                    chk_w,
                    1.0,
                    1.0,
                    extend_seq_lens_cpu=[chk_w],
                    mask_mode=TreeMaskMode.FULL_MASK if chk_mode is None else chk_mode,
                )
            )
        self.assertEqual(
            _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel), s1_q3
        )
        self.assertEqual(
            _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel), s2_q3
        )
        # R9-A2a-attn #9, R10 P2-2, R11 P2-2/P2-10 & R12 P2-1: reachable non-compact
        # warmup probes enumerate complete alignment periods across every split regime
        # (incl. D=20 W=65 and D=129 bs=6 W=12) plus non-unit scalar k_scale=2.0.
        for w9_hq, w9_hkv, w9_d, w9_bs, w9_warm_ws, w9_chk_ws, w9_sinks, w9_ks in (
            (32, 4, 128, 1, (4,), (5, 17, 129), True, 2.0),
            (32, 32, 128, 1, (4, 8, 12, 16), (33, 65, 129), False, 1.0),
            (32, 4, 128, 16, (4,), (5, 9, 17), True, 1.0),
            (32, 4, 24, 1, (4,), (5, 6), False, 1.0),
            (32, 4, 20, 1, (4,), (5, 6, 8, 17, 65, 66, 68, 129), False, 1.0),
            (18, 3, 129, 6, (4,), (5, 6, 8, 12), False, 1.0),
        ):
            warmup_bispec_tree_verify_attn(
                w9_hq,
                w9_hkv,
                w9_d,
                widths=w9_warm_ws,
                batch_sizes=(w9_bs,),
                mask_modes=(TreeMaskMode.FULL_MASK, None),
                include_sinks=w9_sinks,
                device="cuda",
            )
            s1_w9 = _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel)
            s2_w9 = _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel)
            sinks_w9 = (
                torch.zeros((w9_hq,), dtype=torch.float32, device=dev)
                if w9_sinks
                else None
            )
            for chk_w in w9_chk_ws:
                for chk_mode in (None, TreeMaskMode.FULL_MASK):
                    chk_pref = 19
                    q_w9 = torch.zeros(
                        (w9_bs * chk_w, w9_hq, w9_d), dtype=torch.bfloat16, device=dev
                    )
                    ke_w9 = torch.zeros(
                        (w9_bs * chk_w, w9_hkv, w9_d), dtype=torch.bfloat16, device=dev
                    )
                    ve_w9 = torch.zeros(
                        (w9_bs * chk_w, w9_hkv, w9_d), dtype=torch.bfloat16, device=dev
                    )
                    o_w9 = torch.empty_like(q_w9)
                    kb_w9 = torch.zeros(
                        (w9_bs * chk_pref, w9_hkv, w9_d),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    vb_w9 = torch.zeros(
                        (w9_bs * chk_pref, w9_hkv, w9_d),
                        dtype=torch.bfloat16,
                        device=dev,
                    )
                    cm_w9 = (
                        None
                        if chk_mode is None
                        else torch.ones(
                            (w9_bs * chk_w * (chk_pref + chk_w),),
                            dtype=torch.bool,
                            device=dev,
                        )
                    )
                    mi_w9 = (
                        None
                        if chk_mode is None
                        else torch.arange(0, w9_bs + 1, dtype=torch.int32, device=dev)
                        * (chk_w * (chk_pref + chk_w))
                    )
                    self.assertTrue(
                        bispec_tree_verify_splitkv_fwd(
                            q_w9,
                            ke_w9,
                            ve_w9,
                            o_w9,
                            kb_w9,
                            vb_w9,
                            torch.arange(
                                0,
                                (w9_bs + 1) * chk_w,
                                chk_w,
                                dtype=torch.int32,
                                device=dev,
                            ),
                            torch.arange(
                                0,
                                (w9_bs + 1) * chk_pref,
                                chk_pref,
                                dtype=torch.int32,
                                device=dev,
                            ),
                            torch.arange(
                                w9_bs * chk_pref, dtype=torch.int32, device=dev
                            ),
                            cm_w9,
                            True,
                            mi_w9,
                            chk_w,
                            w9_ks,
                            1.0,
                            sinks=sinks_w9,
                            extend_seq_lens_cpu=[chk_w] * w9_bs,
                            mask_mode=TreeMaskMode.FULL_MASK
                            if chk_mode is None
                            else chk_mode,
                        )
                    )
            self.assertEqual(
                _jit_cache_size(_bispec_tree_verify_prefix_stage1_kernel), s1_w9
            )
            self.assertEqual(
                _jit_cache_size(_bispec_tree_verify_combine_stage2_kernel), s2_w9
            )
        self.assertIn(cache_key, _WORKSPACE_CACHE)
        ws_after_cuda = _WORKSPACE_CACHE[cache_key]
        cap_after_cuda = ws_after_cuda.cap_rows
        self.assertGreaterEqual(cap_after_cuda, 2048)
        warmup_bispec_tree_verify_attn(
            h_q, h_kv, head_dim, widths=(4, 16), batch_sizes=(1, 2), device="cuda:0"
        )
        self.assertIs(_WORKSPACE_CACHE[cache_key], ws_after_cuda)
        self.assertEqual(_WORKSPACE_CACHE[cache_key].cap_rows, cap_after_cuda)

        default_stream = torch.cuda.current_stream(dev)
        s_a = torch.cuda.Stream()
        s_b = torch.cuda.Stream()
        q_a = torch.full((4, h_q, head_dim), 0.1, dtype=torch.bfloat16, device=dev)
        q_b = torch.full((4, h_q, head_dim), -0.1, dtype=torch.bfloat16, device=dev)
        kb_a = torch.full((256, h_kv, head_dim), 0.2, dtype=torch.bfloat16, device=dev)
        vb_a = torch.full((256, h_kv, head_dim), 1.0, dtype=torch.bfloat16, device=dev)
        kb_b = torch.full((256, h_kv, head_dim), 0.2, dtype=torch.bfloat16, device=dev)
        vb_b = torch.full((256, h_kv, head_dim), -1.0, dtype=torch.bfloat16, device=dev)
        o_a = torch.empty_like(q_a)
        o_b = torch.empty_like(q_b)
        qo_1 = torch.tensor([0, 4], dtype=torch.int32, device=dev)
        kvi_1 = torch.tensor([0, 256], dtype=torch.int32, device=dev)
        kvidx_1 = torch.arange(256, dtype=torch.int32, device=dev)
        # P2-V: synchronize producer writes on default stream before side-stream warmups.
        s_a.wait_stream(default_stream)
        s_b.wait_stream(default_stream)
        with torch.cuda.stream(s_a):
            bispec_tree_verify_splitkv_fwd(
                q_a, ke, ve, o_a, kb_a, vb_a, qo_1, kvi_1, kvidx_1, None, True, None, 4
            )
        with torch.cuda.stream(s_b):
            bispec_tree_verify_splitkv_fwd(
                q_b, ke, ve, o_b, kb_b, vb_b, qo_1, kvi_1, kvidx_1, None, True, None, 4
            )
        torch.cuda.synchronize()
        g_a = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_a, stream=s_a):
            bispec_tree_verify_splitkv_fwd(
                q_a, ke, ve, o_a, kb_a, vb_a, qo_1, kvi_1, kvidx_1, None, True, None, 4
            )
        g_b = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_b, stream=s_b):
            bispec_tree_verify_splitkv_fwd(
                q_b, ke, ve, o_b, kb_b, vb_b, qo_1, kvi_1, kvidx_1, None, True, None, 4
            )
        o_a.zero_()
        o_b.zero_()
        s_a.wait_stream(default_stream)
        s_b.wait_stream(default_stream)
        with torch.cuda.stream(s_a):
            g_a.replay()
        with torch.cuda.stream(s_b):
            g_b.replay()
        torch.cuda.synchronize()
        self.assertGreater(float(o_a.float().mean().item()), 0.9)
        self.assertLess(float(o_b.float().mean().item()), -0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
