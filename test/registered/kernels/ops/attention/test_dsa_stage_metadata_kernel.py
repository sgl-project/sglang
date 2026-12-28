"""The DSA stage metadata kernel writes the stock replay metadata of each spec stage.

For draft decode (multi-step backend, KPool fusion, plain and chain steps), target
verify and draft extend, a backend refreshed by the kernel must carry the same
consumable metadata as one refreshed by the stock replay path on the same inputs
(``assert_metadata_equal``), and every element the kernel owns must match the stock
value after its destinations were poisoned (the shadow-compare criterion: counted
fields whole, page tables over each row's live prefix rounded up to 128 tokens).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import stage_metadata_kernel as smk
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.dsa_metadata_kit import (
    BS,
    NEXT_N,
    ROUNDS,
    apply_metadata,
    assert_metadata_equal,
    inputs,
    make_backend,
    tensor_buffers,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_SENTINEL = -1515870811  # 0xA5A5A5A5
_STEPS = 5  # draft decode steps; the multi-step backend holds _STEPS - 1 backends


def _accept(mode):
    if not mode.is_draft_extend_v2():
        return None
    return SimpleNamespace(
        num_accept_tokens=torch.tensor(
            [1, 2, 5, NEXT_N], device="cuda", dtype=torch.int32
        )
    )


def _set_round(seq, req, lengths, requests):
    seq.copy_(torch.tensor(lengths, device="cuda"))
    req.copy_(torch.tensor(requests, device="cuda"))


def _calls():
    return {m: tuple(v) for m, v in smk._stats.items()}


class _MultiStep(DeepseekSparseAttnMultiStepBackend):
    # Wraps prebuilt step backends; the real __init__ needs a ModelRunner.
    def __init__(self, backends):
        self.attn_backends = backends
        self.speculative_num_steps = _STEPS
        self.topk = 1


def _multi(backends):
    return _MultiStep(backends)


def _decode_backends(seq, req, chain, drop_wide):
    backends = []
    for step in range(_STEPS - 1):
        if chain:
            with patch.object(DeepseekSparseAttnBackend, "draft_decode_len", step + 1):
                backend = make_backend(
                    ForwardMode.DECODE, seq, req, drop_wide=drop_wide
                )
            backend.draft_decode_len = step + 1
        else:
            backend = make_backend(ForwardMode.DECODE, seq, req, drop_wide=drop_wide)
        backends.append(backend)
    return backends


class TestDSAStageMetadataKernel(CustomTestCase):
    def _shadow_compare(self, plans, stock_metadatas, seq, mode, rerun):
        """Poison every destination the kernel owns, rerun it, compare with stock."""
        for pl in plans:
            for d in pl.dsts:
                for t, _ in d.values():
                    t.fill_(_SENTINEL)
        rerun()
        mismatches = 0
        for pl in plans:
            bs = BS
            n = 1 if pl.mode == smk.MODE_DECODE else NEXT_N
            rows = bs if pl.mode == smk.MODE_DECODE else bs * n
            add, max_len, pps, kpool = pl.page_spec
            s = seq[:bs].to(torch.int32)
            if pl.mode == smk.MODE_DECODE:
                kv = s + add
            elif pl.mode == smk.MODE_VERIFY:
                kv = (s + n).repeat_interleave(n)
            else:
                kv = s.repeat_interleave(n)
            blocks = torch.div(kv + 127, 128, rounding_mode="trunc").clamp(
                min=0, max=(max_len + 127) // 128
            )
            live = (blocks * 128).clamp(max=max_len).to(torch.int64)
            for d, stock_md in zip(pl.dsts, stock_metadatas[: len(pl.dsts)]):
                stock = tensor_buffers(stock_md)
                for key, (t, count) in d.items():
                    # A view can alias another field (e.g. the 2D ctx lens over
                    # cache_seqlens): pick the field of the same pointer and shape.
                    name = pl.field_of[(t.data_ptr(), tuple(t.shape))]
                    ref = stock[name]
                    if count is not None:
                        diff = (t.reshape(-1)[:count] != ref.reshape(-1)[:count]).sum()
                    elif key in ("pt1", "rpt", "prpt"):
                        div = (
                            1
                            if key == "pt1"
                            else (pps if key == "rpt" else pps * kpool)
                        )
                        cols = torch.div(live + div - 1, div, rounding_mode="floor")
                        if key == "prpt":
                            cols = cols.clamp(max=t.shape[1])
                        mask = (
                            torch.arange(t.shape[1], device=t.device)[None, :]
                            < cols[:, None]
                        )
                        diff = ((t[:rows] != ref[:rows]) & mask).sum()
                    elif key == "k_wloc":
                        diff = (t[:bs] != ref[:bs]).sum()
                    else:
                        diff = (t != ref).sum()
                    diff = int(diff.item())
                    if diff:
                        print(
                            f"STAGE_META_SHADOW mismatch {pl.mode} {key} ({name}): {diff}"
                        )
                    mismatches += diff
        return mismatches

    def _plans_for(self, backends):
        ids = tuple(id(b) for b in backends)
        found = []
        for key, pl in smk._plans.items():
            if key[3] == ids:
                found.append(pl)
        return found

    def _annotate(self, plans, backends):
        for pl in plans:
            field_of = {}
            for be in backends:
                for name, t in tensor_buffers(be.forward_metadata).items():
                    field_of[(t.data_ptr(), tuple(t.shape))] = name
            pl.field_of = field_of
            add = pl.key[2]
            b0 = backends[0]
            md = b0.forward_metadata
            if pl.mode == smk.MODE_DECODE:
                max_len = (
                    md.page_table_1.shape[1]
                    if md.page_table_1 is not None
                    else b0.max_kv_len
                )
            else:
                max_len = b0._graph_page_table_width(md)
            pl.page_spec = (add, max_len, b0.real_page_span, b0.dsa_index_kpool)

    def _check_single(self, mode, drop_wide):
        smk._plans.clear()
        seq, req = inputs(*ROUNDS[0])
        stock = make_backend(mode, seq, req, drop_wide=drop_wide)
        kernel = make_backend(mode, seq, req, drop_wide=drop_wide)
        shadow = make_backend(mode, seq, req, drop_wide=drop_wide)
        if drop_wide:
            self.assertIsNone(stock.forward_metadata.page_table_1)
        total = 0
        # One accept-length buffer for every round, like the served graph's static spec buffers (a fresh tensor per
        # round would key a new plan each round, by design).
        spec = _accept(mode)
        for lengths, requests in ROUNDS:
            _set_round(seq, req, lengths, requests)
            apply_metadata(stock, mode, seq, req, spec)
            before = _calls()
            with envs.SGLANG_OPT_DSA_STAGE_METADATA_KERNEL.override(True):
                apply_metadata(kernel, mode, seq, req, spec)
                apply_metadata(shadow, mode, seq, req, spec)
            after = _calls()
            m = smk.MODE_VERIFY if mode.is_target_verify() else smk.MODE_EXTEND
            self.assertEqual(
                after[m][1], before[m][1], f"kernel declined: {smk._logged}"
            )
            self.assertEqual(after[m][0], before[m][0] + 2)
            assert_metadata_equal(self, kernel.forward_metadata, stock.forward_metadata)
            plans = self._plans_for([shadow])
            self.assertEqual(len(plans), 1)
            self._annotate(plans, [shadow])

            def rerun():
                with envs.SGLANG_OPT_DSA_STAGE_METADATA_KERNEL.override(True):
                    apply_metadata(shadow, mode, seq, req, spec)

            total += self._shadow_compare(
                plans, [stock.forward_metadata], seq, mode, rerun
            )
        self.assertEqual(total, 0)
        print(
            f"S7 {mode.name} drop_wide={drop_wide}: "
            f"{len(ROUNDS)} rounds, consumable metadata equal, shadow mismatches 0"
        )

    def test_verify_and_extend(self):
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            for drop_wide in (False, True):
                with self.subTest(mode=mode, drop_wide=drop_wide):
                    self._check_single(mode, drop_wide)

    def _check_decode(self, chain, drop_wide):
        smk._plans.clear()
        seq, req = inputs(*ROUNDS[0])
        stock = _multi(_decode_backends(seq, req, chain, drop_wide))
        kernel = _multi(_decode_backends(seq, req, chain, drop_wide))
        shadow = _multi(_decode_backends(seq, req, chain, drop_wide))
        total = 0
        for lengths, requests in ROUNDS:
            _set_round(seq, req, lengths, requests)
            batch = SimpleNamespace(batch_size=BS, seq_lens=seq, req_pool_indices=req)
            DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                stock, batch
            )
            before = _calls()
            with envs.SGLANG_OPT_DSA_STAGE_METADATA_KERNEL.override(True):
                DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                    kernel, batch
                )
                DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                    shadow, batch
                )
            after = _calls()
            self.assertEqual(
                after[smk.MODE_DECODE][1],
                before[smk.MODE_DECODE][1],
                f"kernel declined: {smk._logged}",
            )
            for k, s in zip(kernel.attn_backends, stock.attn_backends):
                assert_metadata_equal(self, k.forward_metadata, s.forward_metadata)
            if chain:
                plans = []
                for be in shadow.attn_backends:
                    p = self._plans_for([be])
                    self._annotate(p, [be])
                    plans += p
                stock_mds = [b.forward_metadata for b in stock.attn_backends]
                # one plan per chain step, each with its own stock counterpart
                for pl, smd in zip(plans, stock_mds):

                    def rerun():
                        with envs.SGLANG_OPT_DSA_STAGE_METADATA_KERNEL.override(True):
                            DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                                shadow, batch
                            )

                    total += self._shadow_compare([pl], [smd], seq, None, rerun)
            else:
                plans = self._plans_for(shadow.attn_backends)
                self.assertEqual(len(plans), 1)
                self._annotate(plans, shadow.attn_backends)

                def rerun():
                    with envs.SGLANG_OPT_DSA_STAGE_METADATA_KERNEL.override(True):
                        DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay(
                            shadow, batch
                        )

                total += self._shadow_compare(
                    plans,
                    [b.forward_metadata for b in stock.attn_backends],
                    seq,
                    None,
                    rerun,
                )
        self.assertEqual(total, 0)
        print(
            f"S7 DECODE chain={chain} drop_wide={drop_wide}: "
            f"{_STEPS - 1} step backends, "
            f"{len(ROUNDS)} rounds, consumable metadata equal, shadow mismatches 0"
        )

    def test_draft_decode(self):
        for chain in (False, True):
            for drop_wide in (False, True):
                with self.subTest(chain=chain, drop_wide=drop_wide):
                    self._check_decode(chain, drop_wide)


if __name__ == "__main__":
    unittest.main()
