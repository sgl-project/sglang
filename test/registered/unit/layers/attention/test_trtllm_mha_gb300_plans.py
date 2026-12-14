# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""trtllm_mha's GB300 (sm_103) Prims-TS / trtllm-gen verify plans of the 7 GB300 release
configs, per batch they run, against the measured plans, and the VR (sm_107) plans unchanged
(CPU; device capability and FlashInfer internals faked)."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import trtllm_mha_backend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

envs = trtllm_mha_backend.envs
GB300, VR = (10, 3), (10, 7)


class _Attn:
    """A RadixAttention stand-in (isinstance is patched to accept it)."""

    def __init__(self, window, kv_heads=1, attn_type=AttentionType.DECODER):
        self.sliding_window_size = window
        self.attn_type = attn_type
        self.tp_q_head_num, self.tp_k_head_num = 8 * kv_heads, kv_heads
        self.head_dim = self.v_head_dim = 128


def _backend():
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.is_draft_runner = False
    backend.data_type = torch.float8_e4m3fn
    backend.swa_data_type = torch.bfloat16
    backend.q_data_type = torch.bfloat16
    backend.is_xqa_impl = False
    backend.is_nvfp4_kvcache = False
    backend.speculative_num_draft_tokens = 8
    backend.decode_seq_len_splits = 1
    backend.expand_encoder_only_verify = False
    backend.device = "cpu"
    backend.page_size = 64
    backend.max_num_pages = 16
    return backend


@contextlib.contextmanager
def _env(cc, window_split_ok=False, **flags):
    with contextlib.ExitStack() as stack:
        for name, value in flags.items():
            stack.enter_context(getattr(envs, name).override(value))
        stack.enter_context(
            patch.object(
                trtllm_mha_backend.torch.cuda, "get_device_capability", return_value=cc
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend.trtllm_mha_prims_ts_fi,
                "available",
                return_value=True,
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "prims_ts_window_split_supported",
                return_value=window_split_ok,
            )
        )
        stack.enter_context(patch.object(trtllm_mha_backend, "RadixAttention", _Attn))
        made = []
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "PrimsTSVerifyAttention",
                side_effect=lambda families, **kw: (
                    made.append(families) or SimpleNamespace(families=families, **kw)
                ),
            )
        )
        yield made


def _swa_family(cc, kv_heads, window_split_ok=False, **flags):
    backend = _backend()
    runner = SimpleNamespace(
        model=SimpleNamespace(
            modules=lambda: [_Attn(-1, kv_heads), _Attn(511, kv_heads)]
        )
    )
    with _env(
        cc,
        window_split_ok,
        SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET=True,
        SGLANG_TRTLLM_MHA_PRIMS_TS_SWA=True,
        SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT=True,
        **flags,
    ) as made:
        backend._init_prims_ts(runner)
    ((swa,),) = made  # the BF16-Q target family over FP8 K/V is never planned
    return swa


def _plans(fam, max_bs, q_len):
    return [
        (b, fam.splits_for(b, q_len), dict(fam.fields_for(b, q_len)))
        for b in range(1, max_bs + 1)
    ]


# The 7 GB300 release configs' attention knobs: (KV heads per rank, verify q_len, largest
# batch, SWA_BF16_SPLITS, SWA_BF16_STAGES, SWA_TG_BS, FULL_ATTN_KV_SPLITS_TABLE).
CONFIGS = {
    "G1": (1, 8, 1, "vts", "auto", "vt", ""),
    "G2": (2, 8, 1, "auto", "auto", "", ""),
    "G3": (1, 8, 14, "vts", "auto", "vt", "auto"),
    "G4": (1, 8, 24, "vts", "auto", "vt", "auto"),
    "G5": (1, 8, 36, "vts", "auto", "vt", "auto"),
    "G6": (2, 7, 24, "auto", "100000:0", "", "auto"),
    "G7": (2, 7, 48, "auto", "100000:0", "", "auto"),
}

_NI1 = {"num_insts_kv": 1}
_NI1_TQ16 = {"num_insts_kv": 1, "tile_size_q": 16}
_NI1_S6 = {"num_insts_kv": 1, "kv_stages": 6}


def _measured_gb300_plan(config, b):
    """The measured BF16 SWA plan on GB300 with FlashInfer patch 0005:
    (splits, fields); splits 0 = one split."""
    kv_heads, q_len = CONFIGS[config][:2]
    if kv_heads == 1:  # vts at TP8, q_len 8
        if b <= 3:
            return 5, _NI1
        if b <= 7:
            return 5, _NI1_TQ16
        return 0, _NI1_S6 if b <= 40 else {"num_insts_kv": 1, "kv_stages": 4}
    # auto at TEP4 (window-split table by cc only; tile_q 16 entry skipped at q_len 7)
    if b <= 3:
        return 5, _NI1
    if b <= 7 and q_len % 2 == 0:
        return 5, _NI1_TQ16
    return 0, {}


def _stock_gb300_plan(config, b):
    """The same on stock FlashInfer 0.7.7 (no patch 0005, no window split): "vts" runs
    the GB300 "vt" table (one KV instance + 6 stages to B40), the "auto" table's split
    entries run one split with their fields."""
    kv_heads = CONFIGS[config][0]
    splits, fields = _measured_gb300_plan(config, b)
    if splits <= 1:
        return splits, fields
    return 0, _NI1_S6 if kv_heads == 1 else fields


class TestGB300SwaPlans(CustomTestCase):
    def test_stages_auto_tables(self):
        for cc, kv_heads, want in (
            (
                GB300,
                1,
                (
                    (16, ()),
                    (64, (("kv_stages", 6),)),
                    (95, ()),
                    (100000, (("kv_stages", 3),)),
                ),
            ),
            (GB300, 2, ()),
            (VR, 1, ()),
            (VR, 2, ()),
        ):
            with self.subTest(cc=cc, kv_heads=kv_heads):
                swa = _swa_family(
                    cc,
                    kv_heads,
                    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="",
                )
                self.assertEqual(swa.batch_config_fields, want)
        swa = _swa_family(
            GB300,
            2,
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="",
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES="100000:0",
        )
        self.assertEqual(swa.batch_config_fields, ((100000, ()),))
        self.assertEqual(swa.fields_for(48, 7), ())
        swa = _swa_family(
            GB300,
            1,
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="",
        )
        self.assertEqual(
            [dict(swa.fields_for(b, 8)) for b in (1, 16, 17, 64, 65, 95, 96, 200)],
            [
                {},
                {},
                {"kv_stages": 6},
                {"kv_stages": 6},
                {},
                {},
                {"kv_stages": 3},
                {"kv_stages": 3},
            ],
        )

    def _config_family(self, cc, config, window_split_ok):
        kv_heads, _, _, splits, stages = CONFIGS[config][:5]
        return _swa_family(
            cc,
            kv_heads,
            window_split_ok,
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS=splits,
            SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES=stages,
        )

    def test_gb300_configs_with_patch_0005_equal_measured(self):
        for config, (_, q_len, max_bs, *_) in CONFIGS.items():
            with self.subTest(config=config):
                fam = self._config_family(GB300, config, True)
                self.assertEqual(fam.split_kv_mode, "cluster_smem_reduction")
                self.assertEqual(fam.min_loop_iters, 1)
                self.assertEqual(
                    _plans(fam, max_bs, q_len),
                    [(b, *_measured_gb300_plan(config, b)) for b in range(1, max_bs + 1)],
                )

    def test_gb300_configs_on_stock_flashinfer(self):
        # STRICT is on in all 7 configs: "vts" at (10, 3) used to fall back to a "vt"
        # table that did not exist and raised; now it runs the GB300 vt table.
        for config, (_, q_len, max_bs, *_) in CONFIGS.items():
            with self.subTest(config=config):
                fam = self._config_family(GB300, config, False)
                self.assertEqual(fam.split_kv_mode, "")
                self.assertEqual(
                    _plans(fam, max_bs, q_len),
                    [(b, *_stock_gb300_plan(config, b)) for b in range(1, max_bs + 1)],
                )

    def test_vr_plans_unchanged(self):
        # The VR tables (vts / vt at 1 KV head, "auto" = one split, automatic).
        vr_vt = [(b, 0, _NI1_S6 if b <= 20 else _NI1) for b in range(1, 129)]
        fam = _swa_family(VR, 1, SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="vts")
        self.assertEqual(_plans(fam, 128, 8), vr_vt)
        self.assertEqual(_plans(fam, 128, 7), vr_vt)
        fam = _swa_family(
            VR, 1, True, SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS="vts"
        )
        self.assertEqual(
            _plans(fam, 24, 7)[:9],
            [(b, 5, {"num_insts_kv": 1, "kv_stages": 6}) for b in range(1, 5)]
            + [(b, 5, _NI1_TQ16) for b in range(5, 9)]
            + [(9, 0, _NI1_S6)],
        )
        for kv_heads in (1, 2):
            for window_split_ok in (False, True):
                fam = _swa_family(VR, kv_heads, window_split_ok)  # "auto"
                self.assertEqual(
                    (fam.batch_splits, fam.batch_config_fields, fam.split_kv_mode),
                    ((), (), ""),
                )

    def test_swa_tg_bs_vt_ranges(self):
        backend = _backend()
        for cc, kv_heads, want in (
            (GB300, 1, ((77, 1 << 30),)),
            (GB300, 2, ((39, 1 << 30),)),
            (VR, 1, ((107, 1 << 30),)),
            (VR, 2, ()),
        ):
            backend._swa_tg_spec, backend._swa_tg_by_kv_heads = "vt", {}
            with patch.object(
                trtllm_mha_backend.torch.cuda, "get_device_capability", return_value=cc
            ):
                self.assertEqual(backend._swa_tg_ranges_for(kv_heads), want)
        # G1 / G3-G5 (TP8, SWA_TG_BS=vt) never reach B77: Prims-TS at every batch.
        self.assertGreater(77, max(CONFIGS[g][2] for g in ("G1", "G3", "G4", "G5")))


class TestGB300FullAttnKvSplits(CustomTestCase):
    """SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE next to the explicit
    FULL_ATTN_KV_SPLITS=32 / _MIN_BS=1 of all 7 configs: the KV split count of a global
    (window_left -1) trtllm-gen verify call per batch."""

    def _splits(self, cc, table, kv_heads, batch):
        backend = _backend()
        backend._full_attn_kv_splits = 32
        backend._full_attn_kv_split_min_bs = 1
        backend._device_sm_count, backend._full_attn_kv_split_max_ctas = 152, 4032
        backend._full_attn_kv_split_table = (
            trtllm_mha_backend._parse_full_attn_kv_split_table(table, cc)
        )
        kv_cache = torch.empty(1, kv_heads, 64, 1)  # HND: KV heads at dim -3
        with patch.object(trtllm_mha_backend, "_trtllm_decode_sm_count", lambda n: n):
            sm_count = backend._full_attn_kv_split_scope(
                window_left=-1, batch_size=batch, kv_cache=kv_cache
            )
        base = batch * kv_heads
        if isinstance(sm_count, int):
            return sm_count // base
        return max(1, 152 // base)  # FlashInfer's own choice

    def test_gb300_configs_equal_measured(self):
        measured_rows = {1: 64, 5: 48, 6: 25, 10: 24, 48: 12}  # base CTAs -> splits
        for config, (kv_heads, _, max_bs, *_, table) in CONFIGS.items():
            with self.subTest(config=config):
                got = [
                    self._splits(GB300, table, kv_heads, b)
                    for b in range(1, max_bs + 1)
                ]
                want = [
                    measured_rows[b * kv_heads]
                    if table and b * kv_heads in measured_rows
                    else max(32, 152 // (b * kv_heads))
                    for b in range(1, max_bs + 1)
                ]
                self.assertEqual(got, want)

    def test_vr_and_off_keep_the_fixed_split(self):
        for cc, table in ((VR, "auto"), (VR, ""), (GB300, "")):
            for kv_heads in (1, 2):
                self.assertEqual(
                    [self._splits(cc, table, kv_heads, b) for b in range(1, 49)],
                    [max(32, 152 // (b * kv_heads)) for b in range(1, 49)],
                )
        self.assertEqual(
            trtllm_mha_backend._parse_full_attn_kv_split_table("auto", VR), ()
        )
        self.assertEqual(
            trtllm_mha_backend._parse_full_attn_kv_split_table(" 2-4:16, 9:8", VR),
            ((2, 4, 16), (9, 9, 8)),
        )
        with self.assertRaises(ValueError):
            trtllm_mha_backend._parse_full_attn_kv_split_table("4-2:16", GB300)


if __name__ == "__main__":
    unittest.main()
