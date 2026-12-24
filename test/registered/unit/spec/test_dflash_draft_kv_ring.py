import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _resolve_dflash_draft_kv_ring,
    _resolve_dspark_draft_kv_ring,
)
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.mistral_utils import _remap_mistral_dspark_args
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_holds_whole_heads,
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_pool_rows,
    draft_kv_ring_rows_per_req,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
SWITCH = envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING
SWA_MLA_DRAFT = {
    "num_hidden_layers": 5,
    "dflash_config": {"attention_mode": "mla"},
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 1024,
}
SWA_MHA_DRAFT = {
    "num_hidden_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 2048,
}


@contextlib.contextmanager
def _switch(value=True):
    """``value=None`` leaves the switch unset, so its default applies."""
    with SWITCH.override(True if value is None else value):
        if value is None:
            SWITCH.clear()
        yield


def _args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        speculative_draft_attention_backend="cutedsl_mla",
        dcp_size=8,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


class TestResolveDraftKVRing(CustomTestCase):
    def _resolve(self, args, draft_cfg=SWA_MLA_DRAFT) -> bool:
        """``draft_cfg=None``: the decision must not load the draft config."""
        load = patch(
            f"{HOOK_MODULE}._load_draft_hf_config",
            return_value=draft_cfg,
            side_effect=None if draft_cfg else AssertionError("draft config loaded"),
        )
        with load:
            _resolve_dflash_draft_kv_ring(args)
        return resolution_result(args, "speculative_dflash_draft_kv_ring")

    def _assert_rejected(self, args, draft_cfg=SWA_MLA_DRAFT):
        with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1"):
            self._resolve(args, draft_cfg=draft_cfg)

    def test_on_for_a_sliding_mla_draft(self):
        for backend in ("cutedsl_mla", "trtllm_mla"):
            with self.subTest(backend=backend), _switch():
                args = _args(speculative_draft_attention_backend=backend)
                self.assertTrue(self._resolve(args))

    def test_on_under_pd(self):
        for backend in ("mooncake", "nixl"):
            with self.subTest(backend=backend), _switch():
                args = _args(
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend=backend,
                )
                self.assertTrue(self._resolve(args))

    def test_rejected_by_launch_flags_without_loading_the_draft(self):
        cases = {
            "prefill over mori": _args(
                disaggregation_mode="prefill", disaggregation_transfer_backend="mori"
            ),
            "decode host receive": _args(
                disaggregation_mode="decode",
                disaggregation_decode_host_receive_threshold=0.5,
            ),
            "unified": _args(enable_unified_memory=True),
            "flashinfer": _args(speculative_draft_attention_backend="flashinfer"),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(args, draft_cfg=None)

    def test_rejected_for_drafts_it_does_not_fit(self):
        cases = {
            "mixed": dict(
                SWA_MLA_DRAFT,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
            ),
            "not mla": dict(SWA_MLA_DRAFT, dflash_config={}),
        }
        for name, draft_cfg in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(_args(), draft_cfg=draft_cfg)

    def test_rejected_under_dcp_when_the_draft_does_not_run_dcp(self):
        # Ascend drafts run without DCP, so their rows are not DCP-collapsed.
        with (
            _switch(),
            patch("sglang.srt.configs.model_config.is_npu", return_value=True),
        ):
            self._assert_rejected(_args(dcp_size=8))
            self.assertTrue(self._resolve(_args(dcp_size=1)))


def _mha_args(**overrides) -> ServerArgs:
    kwargs = dict(speculative_draft_attention_backend="trtllm_mha", dcp_size=1)
    kwargs.update(overrides)
    return _args(**kwargs)


class TestResolveMHADraftKVRing(CustomTestCase):
    def _resolve(self, args, draft_cfg=SWA_MHA_DRAFT, cuda=True) -> bool:
        with patch.object(current_platform, "is_cuda", return_value=cuda):
            return TestResolveDraftKVRing._resolve(self, args, draft_cfg=draft_cfg)

    def _assert_rejected(self, args, draft_cfg=SWA_MHA_DRAFT, cuda=True):
        with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1"):
            self._resolve(args, draft_cfg=draft_cfg, cuda=cuda)

    def test_on_for_a_sliding_mha_draft(self):
        cases = {
            "trtllm_mha": _mha_args(),
            "trtllm_mha 128-token pages": _mha_args(page_size=128),
            "fa3": _mha_args(speculative_draft_attention_backend="fa3", page_size=256),
            "fa4": _mha_args(speculative_draft_attention_backend="fa4", page_size=256),
            "fa3 prefill over nixl": _mha_args(
                speculative_draft_attention_backend="fa3",
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="nixl",
            ),
            "fa3 decode over nixl": _mha_args(
                speculative_draft_attention_backend="fa3",
                disaggregation_mode="decode",
                disaggregation_transfer_backend="nixl",
            ),
            "pd prefill over mooncake": _mha_args(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
            ),
            "pd decode over mooncake": _mha_args(
                disaggregation_mode="decode",
                disaggregation_transfer_backend="mooncake",
            ),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self.assertTrue(self._resolve(args))

    def test_trtllm_mha_disables_default_ring_for_split_pages(self):
        with _switch(None):
            self.assertFalse(self._resolve(_mha_args(page_size=256)))

    def test_trtllm_mha_rejects_explicit_ring_for_split_pages(self):
        with (
            _switch(),
            self.assertRaisesRegex(
                ValueError,
                "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1, but trtllm_mha splits "
                "256-token pages into 64-token kernel pages",
            ),
        ):
            self._resolve(_mha_args(page_size=256))

    def test_mha_rejected_by_launch_flags_without_loading_the_draft(self):
        cases = {
            "dcp": _mha_args(dcp_size=8),
            "attn cp": _mha_args(attn_cp_size=2),
            "dp attention": _mha_args(attn_dp_size=2),
            "draft window": _mha_args(speculative_draft_window_size=512),
            "split pages": _mha_args(page_size=256),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(args, draft_cfg=None)
        with self.subTest("not cuda"), _switch():
            self._assert_rejected(_mha_args(), draft_cfg=None, cuda=False)

    def test_mha_rejected_for_drafts_it_does_not_fit(self):
        cases = {
            "mixed": dict(
                SWA_MHA_DRAFT,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
            ),
            "mla": SWA_MLA_DRAFT,
        }
        for name, draft_cfg in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(_mha_args(), draft_cfg=draft_cfg)


# The mtp block of Mistral-Large-4-1T-A52B-NVFP4's params.json.
ML4_MTP = {
    "n_layers": 3,
    "depth": 3,
    "ragged_attention": "2048,2048,2048",
    "target_activation_layers": "1,18,36,54,71",
    "norm_strategy": "eagle",
    "dspark": {
        "markov_rank": 512,
        "head_type": "rnn",
        "draft_input": "position_specific",
    },
}


def _ml4_config() -> PretrainedConfig:
    """The Mistral Large 4 config as far as its bundled DSpark draft reads it."""
    return PretrainedConfig(
        **_remap_mistral_dspark_args(
            {"model_type": "mistral_large_4", "num_hidden_layers": 72, "mtp": ML4_MTP}
        )
    )


def _m31_quark_config() -> PretrainedConfig:
    """MiniMax M3.1's Quark export, as far as the target and its draft are read."""
    weight = {"dtype": "fp8_e4m3", "block_size": [1, 32], "scale_type": "e8m0"}
    return PretrainedConfig(
        architectures=["DSparkMiniMaxDraftModel"],
        quantization_config={
            "quant_method": "quark",
            "layer_quant_config": {"*self_attn*": {"weight": weight}},
        },
        sliding_window=4096,
        dspark_config={"use_dense_ffn": True, "ffn_hidden_size": 128},
        dspark_block_size=7,
        dspark_markov_rank=8,
        dspark_noise_token_id=1,
        dflash_config={
            "num_hidden_layers": 5,
            "num_target_layers": 60,
            "target_layer_ids": [1, 30, 59],
            "layer_types": ["sliding_attention"] * 5,
        },
    )


class TestResolveDSparkDraftKVRing(CustomTestCase):
    def _resolve(
        self, target, *, sm100=True, gfx950=False, load_draft=False, **overrides
    ):
        args = ServerArgs(
            model_path="dummy",
            speculative_algorithm="DSPARK",
            speculative_draft_model_path="dummy",
            speculative_num_draft_tokens=4,
            **overrides,
        )
        args._model_config = SimpleNamespace(hf_config=target)
        with (
            patch(
                f"{HOOK_MODULE}._load_draft_hf_config",
                return_value=target,
                side_effect=None
                if load_draft
                else AssertionError("draft config loaded"),
            ),
            override_platform(is_sm100=sm100, is_gfx95=gfx950, is_hip=gfx950),
            patch.object(current_platform, "is_cuda", return_value=not gfx950),
        ):
            _resolve_dspark_draft_kv_ring(args)
        return (
            resolution_result(args, "speculative_dflash_draft_kv_ring"),
            resolution_result(args, "speculative_draft_attention_backend"),
        )

    def test_on_by_default_for_the_mistral_large_4_draft(self):
        ml4 = _ml4_config()
        for switch, overrides in (
            (None, {}),
            (True, {"disaggregation_mode": "decode"}),
        ):
            with self.subTest(switch=switch), _switch(switch):
                self.assertEqual(
                    self._resolve(ml4, load_draft=True, **overrides),
                    (True, "trtllm_mha"),
                )

    def test_off_where_it_does_not_fit_with_the_draft_backend_kept(self):
        ml4 = _ml4_config()
        with _switch(False):
            self.assertEqual(self._resolve(ml4), (False, None))
        for overrides, error in (
            ({"dcp_size": 2}, "context-parallel"),
            ({"page_size": 256}, "splits 256-token pages"),
            ({"sm100": False}, "SM100"),
            ({"attn_dp_size": 2}, None),
            ({"speculative_draft_attention_backend": "flashinfer"}, None),
            ({"disaggregation_mode": "prefill"}, None),
        ):
            with self.subTest(**overrides), _switch(None):
                backend = overrides.get("speculative_draft_attention_backend")
                self.assertEqual(self._resolve(ml4, **overrides), (False, backend))
                if error:
                    with _switch(True), self.assertRaisesRegex(ValueError, error):
                        self._resolve(ml4, **overrides)

    def test_minimax_m31_on_gfx950_runs_it_on_request(self):
        m31 = _m31_quark_config()
        gfx950 = dict(sm100=False, gfx950=True, page_size=128, load_draft=True)
        for switch, on in ((None, False), (False, False), (True, True)):
            for mode in ("null", "prefill", "decode"):
                with self.subTest(switch=switch, mode=mode), _switch(switch):
                    self.assertEqual(
                        self._resolve(m31, disaggregation_mode=mode, **gfx950),
                        (on, "triton" if on else None),
                    )
        for overrides, error in (
            ({"speculative_draft_attention_backend": "flashinfer"}, "a triton draft"),
            ({"attn_dp_size": 2}, "DP attention"),
        ):
            with (
                self.subTest(**overrides),
                _switch(True),
                self.assertRaisesRegex(ValueError, error),
            ):
                self._resolve(m31, **gfx950, **overrides)

    def test_other_dspark_drafts_keep_a_full_pool(self):
        other = PretrainedConfig(architectures=["Qwen3ForCausalLM"])
        for switch in (None, True):
            with self.subTest(switch=switch), _switch(switch):
                self.assertEqual(self._resolve(other), (False, None))


WINDOW_LEFT = 1023
BLOCK = 8
_NO_MEM_POOL = SimpleNamespace(maybe_get_custom_mem_pool=lambda: None)


def _ring(dcp, req_to_token_rows=4, dcp_rank=0, pool=_NO_MEM_POOL):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=req_to_token_rows,
        device="cpu",
        window_left=WINDOW_LEFT,
        dcp_rank=dcp_rank,
        pool=pool,
    )


class TestDraftKVRingWholeHeads(CustomTestCase):
    def test_rows_hold_every_head_only_when_no_rank_splits_them(self):
        for local, total, expected in (
            (1, 1, True),
            (8, 8, True),
            (1, 8, False),
            (None, 1, False),
        ):
            with self.subTest(local=local, total=total):
                cfg = SimpleNamespace(get_total_num_kv_heads=lambda total=total: total)
                pool = (
                    SimpleNamespace()
                    if local is None
                    else SimpleNamespace(head_num=local)
                )
                self.assertEqual(draft_kv_ring_holds_whole_heads(pool, cfg), expected)


class TestDraftKVRingLayout(CustomTestCase):
    def test_window_and_block_never_share_a_row(self):
        for dcp in (1, 8):
            with self.subTest(dcp=dcp):
                ring = _ring(dcp)
                p = 123457
                # The block's rows and every row a query in that block can read.
                keys = torch.arange(p - WINDOW_LEFT, p + BLOCK)
                locs = ring.locs(torch.full_like(keys, 2), keys)
                self.assertEqual(locs.unique().numel(), keys.numel())

    def test_extend_keeps_only_the_readable_tail(self):
        ring = _ring(8)
        lens = torch.tensor([3000, 40])
        prefix = torch.tensor([0, 100])
        positions = torch.cat(
            [torch.arange(int(a), int(a + n)) for a, n in zip(prefix, lens)]
        )
        locs = ring.extend_locs(
            req_pool_indices=torch.tensor([1, 2]),
            positions=positions,
            extend_lens=lens,
            seq_ends=prefix + lens,
        )
        first, second = locs[:3000], locs[3000:]
        kept = first != 0
        self.assertEqual(int(kept.sum()), ring.span)
        self.assertTrue(bool(kept[-ring.span :].all()))
        self.assertEqual(first[kept].unique().numel(), ring.span)
        self.assertTrue(bool((second != 0).all()))

    def test_the_floor_resets_when_the_slot_is_allocated_again(self):
        pool = ReqToTokenPool(
            size=3, row_width=8, device="cpu", enable_memory_saver=False
        )
        ring = _ring(1)
        slot = pool.alloc_rows(1)[0]
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot))
        ring.record_floors([req], [100], pool.req_generation)
        ring.record_floors([req], [3000], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 100)
        # The same request gets the same slot back, as after a retraction.
        pool.free_rows([slot])
        self.assertEqual(pool.alloc_rows(1), [slot])
        ring.record_floors([req], [5], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 5)


PAGE = 64
MHA_WINDOW_LEFT = 2047


def _paged_ring(req_to_token_rows=4, block=BLOCK):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=MHA_WINDOW_LEFT, block_size=block, page_size=PAGE
        ),
        dcp_size=1,
        req_to_token_rows=req_to_token_rows,
        device="cpu",
        window_left=MHA_WINDOW_LEFT,
        dcp_rank=0,
        pool=_NO_MEM_POOL,
        page_size=PAGE,
    )


class TestPagedDraftKVRing(CustomTestCase):
    def test_geometry_is_whole_pages(self):
        for block in (1, 8, 16):
            rows = draft_kv_ring_paged_rows_per_req(
                window_left=MHA_WINDOW_LEFT, block_size=block, page_size=PAGE
            )
            self.assertEqual(rows % PAGE, 0)
            self.assertGreaterEqual(rows, MHA_WINDOW_LEFT + 1 + block + PAGE)
        # The pool's sink is one page, so the last request's last row still fits.
        ring = _paged_ring(req_to_token_rows=6)
        pool_rows = draft_kv_ring_pool_rows(
            req_to_token_rows=6, rows_per_req=ring.rows_per_req, page_size=PAGE
        )
        self.assertEqual(pool_rows, PAGE + 6 * ring.rows_per_req)
        last = ring.locs(torch.tensor([5]), torch.tensor([ring.rows_per_req - 1]))
        self.assertEqual(int(last), pool_rows - 1)

    def test_page_table_reads_the_rows_locs_write(self):
        ring = _paged_ring()
        width = 200
        cols = (torch.arange(width) % ring.pages_per_req).to(torch.int32)
        reqs = torch.tensor([3, 0, 2])
        table = torch.empty((3, width), dtype=torch.int32)
        ring.fill_page_table(reqs, cols, table)
        ring.min_pos[reqs] = torch.tensor([0, 777, 5000], dtype=torch.int32)
        for i, (req, floor) in enumerate(zip(reqs.tolist(), [0, 777, 5000])):
            for end in (floor + 1, floor + 2100, floor + 9000):
                keys = torch.arange(max(floor, end - MHA_WINDOW_LEFT - BLOCK), end)
                locs = ring.locs(torch.full_like(keys, req), keys)
                rel = keys - floor
                self.assertTrue(
                    torch.equal(locs // PAGE, table[i, rel // PAGE].to(torch.int64))
                )
                self.assertTrue(torch.equal(locs % PAGE, rel % PAGE))

    def test_window_and_block_never_share_a_page(self):
        ring = _paged_ring()
        req = torch.tensor([1])
        for floor in (0, 13, 64):
            ring.min_pos[req] = floor
            for prefix in range(floor, floor + 3 * PAGE + 5, 7):
                prefix += 10_000
                keys = torch.arange(
                    max(floor, prefix - MHA_WINDOW_LEFT), prefix + BLOCK
                )
                locs = ring.locs(req.expand_as(keys), keys)
                logical = (keys - floor) // PAGE
                physical = locs // PAGE
                self.assertEqual(logical.unique().numel(), physical.unique().numel())
                self.assertEqual(locs.unique().numel(), keys.numel())
                # Page 0 is the sink, no request row lands there.
                self.assertTrue(bool((physical >= 1).all()))

    def test_relative_seq_lens_floor_and_clamp(self):
        ring = _paged_ring()
        ring.min_pos[torch.tensor([1, 2])] = torch.tensor([100, 9], dtype=torch.int32)
        seq_lens = torch.tensor([150, 5, 40], dtype=torch.int64)
        rel = ring.relative_seq_lens(torch.tensor([1, 2, 0]), seq_lens)
        self.assertEqual(rel.tolist(), [50, 0, 40])
        self.assertEqual(rel.dtype, torch.int64)

    def test_window_indices_are_the_rows_locs_write(self):
        ring = _paged_ring()
        reqs = torch.tensor([3, 0, 2, 1])
        floors = [0, 777, 5000, 40]
        ring.min_pos[reqs] = torch.tensor(floors, dtype=torch.int32)
        for window in (1, MHA_WINDOW_LEFT):
            for past in (1, 2047, 2048, 9001):
                # The last request's slot still carries another one's floor.
                ends = torch.tensor([floors[0] + past, 777, 5000 + past, 7])
                indptr, rows, first = ring.window_indices(reqs, ends, window)
                expected, lens = [], []
                for req, floor, end in zip(reqs.tolist(), floors, ends.tolist()):
                    keys = torch.tensor(range(max(floor, end - window), end)).long()
                    expected.append(ring.locs(torch.full_like(keys, req), keys))
                    lens.append(keys.numel())
                self.assertEqual(indptr.diff().tolist(), lens)
                self.assertEqual(first.tolist(), (ends - torch.tensor(lens)).tolist())
                self.assertTrue(torch.equal(rows, torch.cat(expected)))

    def test_a_restored_window_starts_at_position_zero(self):
        ring = _paged_ring()
        generation = torch.zeros(4, dtype=torch.int64)
        reqs = [SimpleNamespace(kv=SimpleNamespace(req_pool_idx=s)) for s in (1, 2)]
        ring.record_floors(reqs, [4096, 8192], generation, restored=[False, True])
        self.assertEqual(ring.min_pos.tolist(), [0, 4096, 0, 0])
        # A later chunk keeps both floors, unless its window was restored.
        ring.record_floors(reqs, [6144, 9216], generation, restored=[False, False])
        self.assertEqual(ring.min_pos.tolist(), [0, 4096, 0, 0])
        ring.record_floors(reqs, [8192, 10240], generation, restored=[True, False])
        self.assertEqual(ring.min_pos.tolist(), [0, 0, 0, 0])
        ring.record_floors(reqs, [512, 640], generation + 1)
        self.assertEqual(ring.min_pos.tolist(), [0, 512, 640, 0])
        self.assertEqual(ring.floors, [0, 512, 640, 0])

    def test_extend_starts_at_the_floor(self):
        ring = _paged_ring()
        reqs = torch.tensor([2])
        prefix, n = 1000, 300
        ring.min_pos[reqs] = prefix
        positions = torch.arange(prefix, prefix + n)
        locs = ring.extend_locs(
            req_pool_indices=reqs,
            positions=positions,
            extend_lens=torch.tensor([n]),
            seq_ends=torch.tensor([prefix + n]),
        )
        base = PAGE + 2 * ring.rows_per_req
        self.assertEqual(locs.tolist(), list(range(base, base + n)))

    def test_mla_ring_keeps_its_layout(self):
        for dcp in (1, 8):
            ring = _ring(dcp)
            self.assertFalse(ring.paged)
            ring.min_pos.fill_(500)
            req = torch.tensor([3] * 40)
            pos = torch.arange(4000, 4040)
            expected = (
                1 + 3 * ring.rows_per_req + (pos // dcp) % ring.rows_per_req
            ) * dcp + pos % dcp
            self.assertTrue(torch.equal(ring.locs(req, pos), expected))

    def test_paged_ring_rejects_dcp_and_partial_pages(self):
        for rows, dcp in ((PAGE * 3 + 1, 1), (PAGE * 3, 2)):
            with self.subTest(rows=rows, dcp=dcp), self.assertRaises(ValueError):
                DFlashDraftKVRing(
                    rows_per_req=rows,
                    dcp_size=dcp,
                    req_to_token_rows=2,
                    device="cpu",
                    window_left=MHA_WINDOW_LEFT,
                    dcp_rank=0,
                    pool=_NO_MEM_POOL,
                    page_size=PAGE,
                )


class TestDraftKVRingPDTransfer(CustomTestCase):
    def _received(self, prefill_dcp, decode_dcp, seq_len):
        received = {}
        for rank in range(decode_dcp):
            src_rank = rank if prefill_dcp == decode_dcp else 0
            prefill = _ring(prefill_dcp, req_to_token_rows=8, dcp_rank=src_rank)
            decode = _ring(decode_dcp, req_to_token_rows=8, dcp_rank=rank)
            src, dst = draft_kv_ring_row_pairs(
                prefill.transfer_rows(3, seq_len).tolist(),
                decode.transfer_rows(5, seq_len).tolist(),
            )
            first = max(0, seq_len - WINDOW_LEFT - 1)
            positions = [p for p in range(first, seq_len) if p % decode_dcp == rank]
            received[rank] = (positions, src, dst, prefill, decode)
        return received

    def test_each_decode_rank_gets_the_window_positions_it_owns(self):
        for prefill_dcp, decode_dcp in ((1, 8), (8, 8)):
            for seq_len in (5, WINDOW_LEFT + 1, 5000):
                with self.subTest(prefill=prefill_dcp, decode=decode_dcp, L=seq_len):
                    received = self._received(prefill_dcp, decode_dcp, seq_len)
                    for positions, src, dst, prefill, decode in received.values():
                        pos = torch.tensor(positions, dtype=torch.int64)
                        # The rows each side's own locs give those positions.
                        self.assertEqual(
                            src,
                            (
                                prefill.locs(torch.full_like(pos, 3), pos)
                                // prefill_dcp
                            ).tolist(),
                        )
                        self.assertEqual(
                            dst,
                            (
                                decode.locs(torch.full_like(pos, 5), pos) // decode_dcp
                            ).tolist(),
                        )


class TestPagedDraftKVRingPDTransfer(CustomTestCase):
    def test_decode_reads_what_prefill_wrote(self):
        page, window_left, block = 4, 15, 4
        rows = draft_kv_ring_paged_rows_per_req(
            window_left=window_left, block_size=block, page_size=page
        )

        def ring():
            return DFlashDraftKVRing(
                rows_per_req=rows,
                dcp_size=1,
                req_to_token_rows=8,
                device="cpu",
                window_left=window_left,
                dcp_rank=0,
                pool=_NO_MEM_POOL,
                page_size=page,
            )

        for floor, seq_len in ((0, 7), (0, 40), (13, 14), (13, 50), (6, 300)):
            with self.subTest(floor=floor, seq_len=seq_len):
                prefill, decode = ring(), ring()
                pool_rows = page + 8 * rows
                src_pool = torch.full((pool_rows,), -1, dtype=torch.int64)
                dst_pool = torch.full((pool_rows,), -2, dtype=torch.int64)
                prefill.min_pos[3] = floor
                decode.min_pos[5] = 999
                positions = torch.arange(floor, seq_len)
                src_pool[prefill.locs(torch.full_like(positions, 3), positions)] = (
                    positions
                )
                src, dst = draft_kv_ring_row_pairs(
                    prefill.transfer_rows(3, seq_len).tolist(),
                    decode.transfer_rows(5, seq_len).tolist(),
                )
                self.assertEqual(len(src), rows)
                dst_pool[dst] = src_pool[src]
                decode.min_pos[5] = prefill.min_pos[3]
                keys = torch.arange(max(floor, seq_len - window_left), seq_len)
                got = dst_pool[decode.locs(torch.full_like(keys, 5), keys)]
                self.assertTrue(torch.equal(got, keys))
                cols = (torch.arange(128) % decode.pages_per_req).to(torch.int32)
                table = torch.empty((1, 128), dtype=torch.int32)
                decode.fill_page_table(torch.tensor([5]), cols, table)
                rel = keys - floor
                read = table[0, rel // page].to(torch.int64) * page + rel % page
                self.assertTrue(torch.equal(dst_pool[read], keys))


if __name__ == "__main__":
    unittest.main()
