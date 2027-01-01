# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for the pure-PyTorch DFlash non-greedy sampling verification fallback."""

from __future__ import annotations

import math
import types
import unittest
from typing import Any, Optional
from unittest import mock

import msgspec
import torch
import torch.nn.functional as F

import sglang.srt.speculative.dflash_sampling_torch as dflash_sampling_torch
import sglang.srt.speculative.dflash_utils as dflash_utils
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import (
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _make_sampling_info(
    *,
    temperatures: list[float],
    top_ps: list[float] | None = None,
    top_ks: list[int] | None = None,
    min_ps: list[float] | None = None,
    is_all_greedy: bool = False,
    need_top_p: bool = False,
    need_top_k: bool = False,
    need_min_p: bool = False,
) -> Any:
    bs = len(temperatures)
    eff_top_ks = top_ks if top_ks is not None else [TOP_K_ALL] * bs
    return types.SimpleNamespace(
        temperatures=torch.tensor(temperatures, dtype=torch.float32).view(bs, 1),
        top_ps=torch.tensor(
            top_ps if top_ps is not None else [1.0] * bs, dtype=torch.float32
        ),
        top_ks=torch.tensor(eff_top_ks, dtype=torch.int32),
        min_ps=torch.tensor(
            min_ps if min_ps is not None else [0.0] * bs, dtype=torch.float32
        ),
        facts=SamplingFacts(
            all_greedy=is_all_greedy,
            any_greedy=any(
                t <= 0.0 or k == 1 for t, k in zip(temperatures, eff_top_ks)
            ),
            need_top_k=need_top_k,
            need_top_p=need_top_p,
            need_min_p=need_min_p,
        ),
    )


def _reference_target_probs_row(
    logits_row: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    need_top_p: bool,
    need_top_k: bool,
    need_min_p: bool,
) -> torch.Tensor:
    """Independent scalar-friendly reference target distribution for one row."""
    vocab_size = logits_row.shape[-1]
    if temperature <= 0.0:
        out = torch.zeros(vocab_size, dtype=torch.float32)
        out[int(torch.argmax(logits_row).item())] = 1.0
        return out

    probs = F.softmax(logits_row.float() / temperature, dim=-1)
    if need_top_p or need_top_k:
        sorted_probs, sorted_idx = probs.sort(descending=True)
        if need_top_p and top_p < 1.0:
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            sorted_probs = torch.where(
                (cumsum - sorted_probs) > top_p,
                torch.zeros_like(sorted_probs),
                sorted_probs,
            )
        if need_top_k:
            k = max(1, min(int(top_k), vocab_size))
            ranks = torch.arange(vocab_size)
            sorted_probs = torch.where(
                ranks >= k, torch.zeros_like(sorted_probs), sorted_probs
            )
        sorted_probs = sorted_probs / sorted_probs.sum()
        out = torch.zeros(vocab_size, dtype=torch.float32)
        out.scatter_(0, sorted_idx, sorted_probs)
        probs = out
    if need_min_p and min_p > 0.0:
        threshold = float(probs.max().item()) * min_p
        probs = torch.where(probs < threshold, torch.zeros_like(probs), probs)
        probs = probs / probs.sum()
    return probs


def _reference_chain_verify(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    temperatures: list[float],
    top_ps: list[float],
    top_ks: list[int],
    need_top_p: bool,
    need_top_k: bool,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    min_ps: list[float] | None = None,
    need_min_p: bool = False,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step-by-step scalar reference matching TreeSpeculativeSamplingTargetOnly."""
    bs, draft_token_num = candidates.shape
    vocab_size = next_token_logits.shape[-1]
    logits_3d = next_token_logits.view(bs, draft_token_num, vocab_size)
    thresh_acc = max(float(threshold_acc), 1e-9)
    eff_min_ps = min_ps if min_ps is not None else [0.0] * bs

    out_len = []
    out_bonus = []
    for b in range(bs):
        if temperatures[b] <= 0.0:
            argmax = logits_3d[b].argmax(dim=-1)
            num_correct = 0
            for step in range(draft_token_num - 1):
                if int(candidates[b, step + 1].item()) == int(argmax[step].item()):
                    num_correct += 1
                else:
                    break
            out_len.append(num_correct)
            out_bonus.append(int(argmax[num_correct].item()))
            continue

        q_rows = [
            _reference_target_probs_row(
                logits_3d[b, pos],
                temperature=temperatures[b],
                top_p=top_ps[b],
                top_k=top_ks[b],
                min_p=eff_min_ps[b],
                need_top_p=need_top_p,
                need_top_k=need_top_k,
                need_min_p=need_min_p,
            )
            for pos in range(draft_token_num)
        ]
        num_correct = 0
        rejected_id: int | None = None
        for step in range(draft_token_num - 1):
            draft_id = int(candidates[b, step + 1].item())
            q_val = float(q_rows[step][draft_id].item())
            coin = float(uniform_samples[b, step].item())
            if q_val > 0.0 and (coin < q_val / thresh_acc or q_val >= threshold_single):
                num_correct += 1
            else:
                rejected_id = draft_id
                break

        residual = q_rows[num_correct].clone()
        if rejected_id is not None:
            residual[rejected_id] = 0.0
        total = float(residual.sum().item())
        u = float(uniform_samples_for_final_sampling[b].item()) * total
        running = 0.0
        sampled_id: int | None = None
        last_pos = -1
        for v in range(vocab_size):
            val = float(residual[v].item())
            if val > 0.0:
                last_pos = v
            running += val
            if sampled_id is None and running > u:
                sampled_id = v
        if sampled_id is None:
            sampled_id = (
                last_pos if last_pos >= 0 else int(q_rows[num_correct].argmax().item())
            )
        out_len.append(num_correct)
        out_bonus.append(sampled_id)

    return (
        torch.tensor(out_len, dtype=torch.int32),
        torch.tensor(out_bonus, dtype=torch.int64),
    )


def _call_torch_verify(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    with (
        mock.patch.object(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True),
        mock.patch.object(dflash_utils, "tree_speculative_sampling_target_only", None),
    ):
        return dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(**kwargs)


class _RefCase(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    bs: int
    k: int
    temps: list[float]
    top_ps: list[float]
    top_ks: list[int]
    min_ps: list[float]
    need_top_p: bool = False
    need_top_k: bool = False
    need_min_p: bool = False
    max_top_k: Optional[int] = None
    uniform_top_k: Optional[int] = None
    thresh_single: float = 1.0
    thresh_acc: float = 1.0


_REFERENCE_CASES = (
    _RefCase(
        name="bs1_pure_temp",
        bs=1,
        k=4,
        temps=[0.8],
        top_ps=[1.0],
        top_ks=[TOP_K_ALL],
        min_ps=[0.0],
    ),
    _RefCase(
        name="bs4_pure_min_p",
        bs=4,
        k=4,
        temps=[0.9, 1.0, 1.2, 0.7],
        top_ps=[1.0] * 4,
        top_ks=[TOP_K_ALL] * 4,
        min_ps=[0.1, 0.25, 0.0, 0.5],
        need_min_p=True,
    ),
    _RefCase(
        name="bs8_top_p",
        bs=8,
        k=4,
        temps=[0.7, 1.0, 1.3, 0.5, 1.0, 0.9, 1.1, 0.6],
        top_ps=[0.5, 0.9, 0.95, 1.0, 0.8, 0.75, 0.95, 0.6],
        top_ks=[TOP_K_ALL] * 8,
        min_ps=[0.0] * 8,
        need_top_p=True,
    ),
    _RefCase(
        name="bs4_top_p_and_min_p",
        bs=4,
        k=4,
        temps=[0.9, 1.0, 1.2, 0.8],
        top_ps=[0.85, 0.95, 1.0, 0.7],
        top_ks=[TOP_K_ALL] * 4,
        min_ps=[0.05, 0.2, 0.15, 0.0],
        need_top_p=True,
        need_min_p=True,
    ),
    _RefCase(
        name="bs8_sparse_top_k",
        bs=8,
        k=5,
        temps=[1.0] * 8,
        top_ps=[1.0] * 8,
        top_ks=[1, 3, 5, 8, 2, 4, 8, 6],
        min_ps=[0.0] * 8,
        need_top_k=True,
        max_top_k=8,
    ),
    _RefCase(
        name="bs4_uniform_sparse_top_k_top_p_min_p",
        bs=4,
        k=4,
        temps=[0.9, 1.0, 1.2, 0.7],
        top_ps=[0.7, 0.9, 0.85, 1.0],
        top_ks=[6, 6, 6, 6],
        min_ps=[0.1, 0.0, 0.2, 0.05],
        need_top_p=True,
        need_top_k=True,
        need_min_p=True,
        max_top_k=6,
        uniform_top_k=6,
    ),
    _RefCase(
        name="bs4_dense_top_k_top_p",
        bs=4,
        k=4,
        temps=[0.9, 1.0, 1.2, 0.7],
        top_ps=[0.7, 0.9, 0.85, 1.0],
        top_ks=[1, 5, TOP_K_ALL, 10],
        min_ps=[0.0] * 4,
        need_top_p=True,
        need_top_k=True,
    ),
    _RefCase(
        name="bs4_custom_thresholds",
        bs=4,
        k=6,
        temps=[1.0, 0.8, 1.2, 0.9],
        top_ps=[0.9, 0.95, 0.8, 1.0],
        top_ks=[TOP_K_ALL] * 4,
        min_ps=[0.0] * 4,
        need_top_p=True,
        thresh_single=0.4,
        thresh_acc=0.7,
    ),
    _RefCase(
        name="bs3_draft_token_num_1",
        bs=3,
        k=1,
        temps=[1.0, 0.7, 1.4],
        top_ps=[0.95, 0.8, 1.0],
        top_ks=[TOP_K_ALL] * 3,
        min_ps=[0.0] * 3,
        need_top_p=True,
    ),
    _RefCase(
        name="bs4_zero_top_ks_disabled",
        bs=4,
        k=4,
        temps=[1.0, 0.8, 1.1, 0.9],
        top_ps=[0.95, 0.9, 0.85, 1.0],
        top_ks=[0, 0, 0, 0],
        min_ps=[0.0] * 4,
        need_top_p=True,
    ),
)


class _McRegime(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    temp: float
    top_p: float = 1.0
    top_k: int = TOP_K_ALL
    min_p: float = 0.0
    need_top_p: bool = False
    need_top_k: bool = False
    need_min_p: bool = False
    max_top_k: Optional[int] = None
    # Gumbel-max bonus sampling when True, explicit inverse-CDF coins otherwise.
    use_exp_race: bool = True
    # Draft token proposed at the first verify position.
    draft0: int = 0


_MC_REGIMES = (
    _McRegime(name="pure_temp", temp=1.2),
    _McRegime(name="top_p", temp=0.85, top_p=0.85, need_top_p=True, draft0=1),
    _McRegime(
        name="sparse_top_k", temp=1.0, top_k=5, need_top_k=True, max_top_k=5, draft0=2
    ),
    _McRegime(
        name="joint_topk_topp_sparse",
        temp=0.9,
        top_p=0.8,
        top_k=6,
        need_top_p=True,
        need_top_k=True,
        max_top_k=6,
        draft0=3,
    ),
    _McRegime(
        name="joint_topk_topp_dense",
        temp=0.9,
        top_p=0.8,
        top_k=6,
        need_top_p=True,
        need_top_k=True,
        draft0=8,
    ),
    _McRegime(
        name="min_p_and_top_p",
        temp=1.0,
        top_p=0.9,
        min_p=0.15,
        need_top_p=True,
        need_min_p=True,
        draft0=2,
    ),
    _McRegime(
        name="top_p_explicit_uniform",
        temp=1.0,
        top_p=0.9,
        need_top_p=True,
        use_exp_race=False,
        draft0=4,
    ),
)


class _TwoStageCase(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    temps: list[float]
    top_ps: list[float]
    top_ks: list[int]
    min_ps: list[float]
    need_top_k: bool = False
    need_min_p: bool = False


_TWO_STAGE_MIXED_TEMPS = [1.0, 0.8, 1.0, 1.0, 1.0, 0.0]
_TWO_STAGE_MIXED_TOP_PS = [0.90, 0.85, 0.95, 0.98, 1.0, 0.95]
_TWO_STAGE_CASES = (
    _TwoStageCase(
        name="mixed_covered_uncovered_unfiltered",
        temps=_TWO_STAGE_MIXED_TEMPS,
        top_ps=_TWO_STAGE_MIXED_TOP_PS,
        top_ks=[TOP_K_ALL] * 6,
        min_ps=[0.0] * 6,
    ),
    _TwoStageCase(
        name="mixed_with_min_p",
        temps=_TWO_STAGE_MIXED_TEMPS,
        top_ps=_TWO_STAGE_MIXED_TOP_PS,
        top_ks=[TOP_K_ALL] * 6,
        min_ps=[0.1, 0.0, 0.2, 0.05, 0.5, 0.0],
        need_min_p=True,
    ),
    _TwoStageCase(
        name="all_covered_by_topk_512",
        temps=_TWO_STAGE_MIXED_TEMPS,
        top_ps=_TWO_STAGE_MIXED_TOP_PS,
        top_ks=[64, 128, 256, 512, 32, 1],
        min_ps=[0.0] * 6,
        need_top_k=True,
    ),
    _TwoStageCase(
        name="all_unfiltered_top_p_1",
        temps=[1.0] * 6,
        top_ps=[1.0] * 6,
        top_ks=[TOP_K_ALL] * 6,
        min_ps=[0.0] * 6,
    ),
)


class TestDFlashSamplingVerifyDispatch(CustomTestCase):
    def test_dispatches_to_torch_fallback_when_kernel_unavailable(self) -> None:
        """Without the kernel, non-greedy rows are rejection-sampled instead of argmaxed."""
        logits = torch.tensor([[1.0, 5.0, 0.0], [0.0, 1.0, 4.0]], dtype=torch.float32)
        candidates = torch.tensor([[0, 1]], dtype=torch.int64)
        non_greedy = _make_sampling_info(
            temperatures=[1.0], top_ps=[0.95], need_top_p=True
        )
        with (
            get_context().override_server_args(
                speculative_accept_threshold_single=1.0,
                speculative_accept_threshold_acc=1.0,
            ),
            mock.patch.object(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True),
            mock.patch.object(
                dflash_utils, "tree_speculative_sampling_target_only", None
            ),
        ):
            correct_len, bonus = (
                dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=non_greedy,
                    uniform_samples=torch.zeros((1, 2)),
                    uniform_samples_for_final_sampling=torch.tensor([0.5]),
                )
            )
        ref_len, ref_bonus = _reference_chain_verify(
            candidates=candidates,
            next_token_logits=logits,
            temperatures=[1.0],
            top_ps=[0.95],
            top_ks=[TOP_K_ALL],
            need_top_p=True,
            need_top_k=False,
            uniform_samples=torch.zeros((1, 2)),
            uniform_samples_for_final_sampling=torch.tensor([0.5]),
        )
        torch.testing.assert_close(correct_len, ref_len)
        torch.testing.assert_close(bonus, ref_bonus)

    def test_preserves_kernel_path_when_kernel_available(self) -> None:
        """Where the kernel exists, verification still runs it, never the fallback."""
        called = {"kernel": False}

        def fake_kernel(**kwargs: Any) -> None:
            called["kernel"] = True
            kwargs["predicts"].fill_(2)
            kwargs["accept_index"].fill_(0)
            kwargs["accept_token_num"].fill_(1)

        info = _make_sampling_info(temperatures=[1.0])
        with (
            mock.patch.object(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", True),
            mock.patch.object(
                dflash_utils, "tree_speculative_sampling_target_only", fake_kernel
            ),
            mock.patch.object(
                dflash_utils,
                "compute_dflash_sampling_verify_torch",
                side_effect=AssertionError(
                    "torch fallback must not run when kernel exists"
                ),
            ),
        ):
            correct_len, bonus = (
                dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=torch.zeros((1, 2), dtype=torch.int64),
                    next_token_logits=torch.randn((2, 8)),
                    sampling_info=info,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                )
            )
        self.assertTrue(called["kernel"])
        torch.testing.assert_close(correct_len, torch.tensor([1], dtype=torch.int32))
        torch.testing.assert_close(bonus, torch.tensor([2], dtype=torch.int64))

    def test_raises_when_unavailable_flag_false(self) -> None:
        """Backends that opt out of sampling verify (NPU) still raise instead of verifying."""
        info = _make_sampling_info(temperatures=[1.0])
        with mock.patch.object(
            dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", False
        ):
            with self.assertRaises(RuntimeError):
                dflash_utils.compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=torch.zeros((1, 2), dtype=torch.int64),
                    next_token_logits=torch.randn((2, 8)),
                    sampling_info=info,
                )

    def test_fallback_reads_real_sampling_batch_info(self) -> None:
        """The fallback must read flags from a real SamplingBatchInfo, not a test double."""
        bs, k, vocab_size = 2, 3, 16
        torch.manual_seed(5)
        logits = torch.randn(bs * k, vocab_size)
        candidates = torch.randint(0, vocab_size, (bs, k), dtype=torch.int64)
        coins = torch.rand(bs, k)
        final_coins = torch.rand(bs)
        real_info = SamplingBatchInfo(
            vocab_size=vocab_size,
            device="cpu",
            temperatures=torch.tensor([[0.7], [1.3]], dtype=torch.float32),
            top_ps=torch.tensor([0.9, 0.8], dtype=torch.float32),
            top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32),
            min_ps=torch.zeros(bs, dtype=torch.float32),
            facts=SamplingFacts.from_top_ks(
                TOP_K_ALL, TOP_K_ALL, need_top_p=True, need_min_p=False
            ),
        )
        fake_info = _make_sampling_info(
            temperatures=[0.7, 1.3], top_ps=[0.9, 0.8], need_top_p=True
        )
        kwargs = dict(
            candidates=candidates,
            next_token_logits=logits,
            threshold_single=1.0,
            threshold_acc=1.0,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final_coins,
        )
        real = _call_torch_verify(sampling_info=real_info, **kwargs)
        fake = _call_torch_verify(sampling_info=fake_info, **kwargs)
        torch.testing.assert_close(real[0], fake[0])
        torch.testing.assert_close(real[1], fake[1])

        greedy_info = SamplingBatchInfo.greedy(bs, vocab_size=vocab_size, device="cpu")
        correct_len, bonus = _call_torch_verify(sampling_info=greedy_info, **kwargs)
        greedy_len, greedy_bonus = _call_torch_verify(sampling_info=None, **kwargs)
        torch.testing.assert_close(correct_len, greedy_len)
        torch.testing.assert_close(bonus, greedy_bonus)


class TestDFlashSamplingVerifyCorrectness(CustomTestCase):
    def test_greedy_equivalence_is_all_greedy_and_none_sampling_info(self) -> None:
        """All-greedy batches and a missing sampling_info verify exactly like argmax matching."""
        torch.manual_seed(17)
        for bs in (1, 8):
            for draft_token_num in (1, 4, 8):
                vocab_size = 32
                logits = torch.randn(bs * draft_token_num, vocab_size)
                target_argmax = logits.argmax(dim=-1).view(bs, draft_token_num)
                candidates = torch.randint(0, vocab_size, (bs, draft_token_num))
                if draft_token_num > 1:
                    candidates[0, 1:] = target_argmax[0, :-1]
                    if bs > 1:
                        candidates[1, 1] = (target_argmax[1, 0] + 1) % vocab_size
                    if bs > 2 and draft_token_num > 2:
                        candidates[2, 1] = target_argmax[2, 0]
                        candidates[2, 2] = (target_argmax[2, 1] + 1) % vocab_size

                expected_len, expected_bonus = _reference_chain_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    temperatures=[0.0] * bs,
                    top_ps=[1.0] * bs,
                    top_ks=[1] * bs,
                    need_top_p=False,
                    need_top_k=False,
                    uniform_samples=torch.full((bs, draft_token_num), 0.5),
                    uniform_samples_for_final_sampling=torch.full((bs,), 0.5),
                )

                for info in (
                    None,
                    _make_sampling_info(
                        temperatures=[1.0] * bs,
                        top_ks=[1] * bs,
                        is_all_greedy=True,
                        need_top_k=True,
                    ),
                    _make_sampling_info(
                        temperatures=[0.0] * bs,
                        is_all_greedy=False,
                        need_top_p=False,
                        need_top_k=False,
                    ),
                    _make_sampling_info(
                        temperatures=[0.0] * bs,
                        top_ps=[0.9] * bs,
                        is_all_greedy=False,
                        need_top_p=True,
                        need_top_k=False,
                    ),
                ):
                    with self.subTest(
                        bs=bs,
                        draft_token_num=draft_token_num,
                        info_none=info is None,
                    ):
                        got_len, got_bonus = _call_torch_verify(
                            candidates=candidates,
                            next_token_logits=logits,
                            sampling_info=info,
                            threshold_single=1.0,
                            threshold_acc=1.0,
                        )
                        self.assertEqual(got_len.dtype, torch.int32)
                        self.assertEqual(got_bonus.dtype, torch.int64)
                        torch.testing.assert_close(got_len, expected_len)
                        torch.testing.assert_close(got_bonus, expected_bonus)

    def test_zero_temp_rows_stay_greedy_with_elevated_thresholds_all_paths(
        self,
    ) -> None:
        """Greedy (T=0) rows must deterministically accept argmax even when thresholds > 1."""
        torch.manual_seed(123)
        for path_name, vocab_size, need_top_p, need_top_k, max_top_k in (
            ("dense", 32, False, False, None),
            ("sparse_topk", 32, False, True, 8),
            ("compact_sorted", 32, True, False, None),
            ("two_stage_top_p", 700, True, False, None),
        ):
            with self.subTest(path=path_name):
                bs, k = 2, 4
                logits = torch.randn(bs * k, vocab_size)
                argmax = logits.argmax(dim=-1).view(bs, k)
                candidates = torch.randint(0, vocab_size, (bs, k))
                # Row 0 is greedy (T=0) and matches every target argmax.
                candidates[0, 1:] = argmax[0, :-1]
                coins = torch.full((bs, k), 0.9, dtype=torch.float32)
                final_coins = torch.full((bs,), 0.5, dtype=torch.float32)
                info = _make_sampling_info(
                    temperatures=[0.0, 1.0],
                    top_ps=[1.0, 0.9],
                    top_ks=[TOP_K_ALL, 8 if need_top_k else TOP_K_ALL],
                    need_top_p=need_top_p,
                    need_top_k=need_top_k,
                )
                got_len, got_bonus = _call_torch_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=info,
                    max_top_k=max_top_k,
                    threshold_single=1.5,
                    threshold_acc=2.0,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                )
                self.assertEqual(int(got_len[0].item()), k - 1)
                self.assertEqual(int(got_bonus[0].item()), int(argmax[0, k - 1].item()))

    def test_exact_reference_equivalence_across_modes_including_min_p(self) -> None:
        """Given the same coins, every filter mode matches a scalar target-only reference."""
        torch.manual_seed(42)
        vocab_size = 24
        for case in _REFERENCE_CASES:
            with self.subTest(case=case.name):
                bs, k = case.bs, case.k
                logits = torch.randn(bs * k, vocab_size, dtype=torch.float32)
                candidates = torch.randint(0, vocab_size, (bs, k), dtype=torch.int64)
                coins = torch.rand(bs, k, dtype=torch.float32)
                final_coins = torch.rand(bs, dtype=torch.float32)
                info = _make_sampling_info(
                    temperatures=case.temps,
                    top_ps=case.top_ps,
                    top_ks=case.top_ks,
                    min_ps=case.min_ps,
                    need_top_p=case.need_top_p,
                    need_top_k=case.need_top_k,
                    need_min_p=case.need_min_p,
                )
                expected_len, expected_bonus = _reference_chain_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    temperatures=case.temps,
                    top_ps=case.top_ps,
                    top_ks=case.top_ks,
                    min_ps=case.min_ps,
                    need_top_p=case.need_top_p,
                    need_top_k=case.need_top_k,
                    need_min_p=case.need_min_p,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                    threshold_single=case.thresh_single,
                    threshold_acc=case.thresh_acc,
                )
                got_len, got_bonus = _call_torch_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=info,
                    max_top_k=case.max_top_k,
                    uniform_top_k_value=case.uniform_top_k,
                    threshold_single=case.thresh_single,
                    threshold_acc=case.thresh_acc,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                )
                torch.testing.assert_close(got_len, expected_len)
                torch.testing.assert_close(got_bonus, expected_bonus)

    def test_edge_cases_all_accept_all_reject_zero_mass_and_dtypes(self) -> None:
        """All-accept, all-reject, coin boundaries, zero draft mass, bf16 logits and int32 drafts."""
        logits_row0 = torch.tensor([0.0, math.log(0.6), math.log(0.4), -10.0])
        logits_row1 = torch.tensor([-10.0, 0.0, math.log(0.5), math.log(0.5)])
        logits_row2 = torch.tensor([0.0, 0.0, 0.0, 10.0])
        logits = torch.stack([logits_row0, logits_row1, logits_row2], dim=0)
        info = _make_sampling_info(
            temperatures=[1.0],
            top_ks=[3],
            need_top_k=True,
            need_top_p=False,
        )

        candidates_ok = torch.tensor([[0, 0, 1]], dtype=torch.int32)
        correct_len, bonus = _call_torch_verify(
            candidates=candidates_ok,
            next_token_logits=logits.to(torch.bfloat16),
            sampling_info=info,
            max_top_k=3,
            threshold_single=1.0,
            threshold_acc=1.0,
            uniform_samples=torch.zeros((1, 3)),
            uniform_samples_for_final_sampling=torch.tensor([0.5]),
        )
        self.assertEqual(int(correct_len[0].item()), 2)
        self.assertEqual(int(bonus[0].item()), 3)

        for final_u, expected_tok in ((0.1, 1), (0.9, 2), (1.0, 2)):
            correct_len, bonus = _call_torch_verify(
                candidates=candidates_ok,
                next_token_logits=logits,
                sampling_info=info,
                max_top_k=3,
                threshold_single=1.0,
                threshold_acc=1.0,
                uniform_samples=torch.full((1, 3), 0.99),
                uniform_samples_for_final_sampling=torch.tensor([final_u]),
            )
            self.assertEqual(int(correct_len[0].item()), 0)
            self.assertEqual(int(bonus[0].item()), expected_tok)

        candidates_zero = torch.tensor([[0, 3, 1]], dtype=torch.int64)
        correct_len, bonus = _call_torch_verify(
            candidates=candidates_zero,
            next_token_logits=logits,
            sampling_info=info,
            max_top_k=3,
            threshold_single=0.0,
            threshold_acc=1.0,
            uniform_samples=torch.zeros((1, 3)),
            uniform_samples_for_final_sampling=torch.tensor([0.0]),
        )
        self.assertEqual(int(correct_len[0].item()), 0)
        self.assertEqual(int(bonus[0].item()), 0)

    def test_distribution_recovery_unbiasedness_monte_carlo(self) -> None:
        """The first emitted token follows the filtered target distribution, Gumbel path included."""
        torch.manual_seed(2026)
        n_trials = 24000
        vocab_size = 10
        k = 3
        base_logits = torch.tensor(
            [
                [2.1, 1.5, 1.0, 0.6, 0.2, -0.3, -0.8, -1.2, -1.8, -2.5],
                [0.4, 2.0, 1.4, 0.9, 0.1, -0.2, -0.5, -1.0, -1.5, -2.0],
                [1.0, 0.8, 1.9, 0.5, 0.3, 0.0, -0.4, -0.9, -1.4, -2.1],
            ],
            dtype=torch.float32,
        )

        for regime in _MC_REGIMES:
            with self.subTest(regime=regime.name):
                q0 = _reference_target_probs_row(
                    base_logits[0],
                    temperature=regime.temp,
                    top_p=regime.top_p,
                    top_k=regime.top_k,
                    min_p=regime.min_p,
                    need_top_p=regime.need_top_p,
                    need_top_k=regime.need_top_k,
                    need_min_p=regime.need_min_p,
                )
                logits_batch = base_logits.unsqueeze(0).expand(n_trials, k, vocab_size)
                logits_flat = logits_batch.reshape(
                    n_trials * k, vocab_size
                ).contiguous()
                candidates = torch.tensor(
                    [[0, regime.draft0, 1]], dtype=torch.int64
                ).expand(n_trials, k)
                info = _make_sampling_info(
                    temperatures=[regime.temp] * n_trials,
                    top_ps=[regime.top_p] * n_trials,
                    top_ks=[regime.top_k] * n_trials,
                    min_ps=[regime.min_p] * n_trials,
                    need_top_p=regime.need_top_p,
                    need_top_k=regime.need_top_k,
                    need_min_p=regime.need_min_p,
                )
                coins = torch.rand(n_trials, k, dtype=torch.float32)
                final_coins = (
                    None
                    if regime.use_exp_race
                    else torch.rand(n_trials, dtype=torch.float32)
                )

                correct_len, bonus = _call_torch_verify(
                    candidates=candidates,
                    next_token_logits=logits_flat,
                    sampling_info=info,
                    max_top_k=regime.max_top_k,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                )
                first_emitted = torch.where(correct_len >= 1, candidates[:, 1], bonus)
                counts = torch.bincount(first_emitted, minlength=vocab_size).float()
                empirical = counts / n_trials

                zero_mask = q0 == 0.0
                if bool(zero_mask.any().item()):
                    self.assertEqual(float(counts[zero_mask].sum().item()), 0.0)

                tv_dist = 0.5 * float((empirical - q0).abs().sum().item())
                self.assertLess(
                    tv_dist,
                    0.015,
                    f"TV distance too large for {regime.name}: {tv_dist:.4f}",
                )
                pos = q0 > 0.0
                expected_counts = q0[pos] * n_trials
                chi2 = float(
                    ((counts[pos] - expected_counts) ** 2 / expected_counts)
                    .sum()
                    .item()
                )
                df = max(int(pos.sum().item()) - 1, 1)
                self.assertLess(
                    chi2,
                    df + 6.0 * math.sqrt(2.0 * df),
                    f"Chi-squared failed for {regime.name}: chi2={chi2:.2f}, df={df}",
                )

    def test_two_stage_fast_top_p_matches_reference_and_avoids_redundant_cdf(
        self,
    ) -> None:
        """The top-k-first top-p path is exact and samples each bonus token once."""
        torch.manual_seed(314)
        bs, k, vocab_size = 6, 4, 700
        logits = torch.zeros(bs * k, vocab_size, dtype=torch.float32)
        for row_idx in range(bs * k):
            req_id = row_idx // k
            if req_id in (0, 1):
                logits[row_idx] = -8.0
                logits[row_idx, :16] = torch.linspace(4.0, 0.5, 16)
            else:
                logits[row_idx] = torch.randn(vocab_size) * 0.05

        candidates = torch.randint(0, vocab_size, (bs, k), dtype=torch.int64)
        candidates[0, 1] = 0
        candidates[2, 1] = 600
        coins = torch.rand(bs, k, dtype=torch.float32)
        final_coins = torch.rand(bs, dtype=torch.float32)

        for case in _TWO_STAGE_CASES:
            with self.subTest(case=case.name):
                info = _make_sampling_info(
                    temperatures=case.temps,
                    top_ps=case.top_ps,
                    top_ks=case.top_ks,
                    min_ps=case.min_ps,
                    need_top_p=True,
                    need_top_k=case.need_top_k,
                    need_min_p=case.need_min_p,
                )
                ref_len, ref_bonus = _reference_chain_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    temperatures=case.temps,
                    top_ps=case.top_ps,
                    top_ks=case.top_ks,
                    min_ps=case.min_ps,
                    need_top_p=True,
                    need_top_k=case.need_top_k,
                    need_min_p=case.need_min_p,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                )

                cdf_rows_processed = 0
                orig_inv_cdf = dflash_sampling_torch._inverse_cdf_sample

                def _counting_inv_cdf(**kwargs: Any) -> torch.Tensor:
                    nonlocal cdf_rows_processed
                    cdf_rows_processed += kwargs["residual_probs"].shape[0]
                    return orig_inv_cdf(**kwargs)

                with mock.patch.object(
                    dflash_sampling_torch, "_inverse_cdf_sample", _counting_inv_cdf
                ):
                    got_len, got_bonus = _call_torch_verify(
                        candidates=candidates,
                        next_token_logits=logits,
                        sampling_info=info,
                        threshold_single=1.0,
                        threshold_acc=1.0,
                        uniform_samples=coins,
                        uniform_samples_for_final_sampling=final_coins,
                    )
                self.assertEqual(cdf_rows_processed, bs)
                torch.testing.assert_close(got_len, ref_len)
                torch.testing.assert_close(got_bonus, ref_bonus)

                got_len_u, got_bonus_u = _call_torch_verify(
                    candidates=candidates,
                    next_token_logits=logits,
                    sampling_info=info,
                    threshold_single=1.0,
                    threshold_acc=1.0,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=None,
                )
                torch.testing.assert_close(got_len_u, ref_len)
                self.assertTrue(
                    bool(((got_bonus_u >= 0) & (got_bonus_u < vocab_size)).all().item())
                )

    def test_mixed_top_p_unfiltered_rows_avoid_full_vocab_sort(self) -> None:
        """Rows without a top-p or top-k cutoff in a top-p batch skip the full-vocabulary sort."""
        g = torch.Generator().manual_seed(17)
        bs, k, vocab_size = 2, 4, 1024
        logits = torch.randn((bs * k, vocab_size), generator=g) * 5.0
        candidates = torch.randint(0, vocab_size, (bs, k), generator=g)
        u = torch.rand((bs, k), generator=g)
        u_final = torch.rand((bs,), generator=g)
        info = _make_sampling_info(
            temperatures=[1.0, 1.0],
            top_ps=[0.95, 1.0],
            top_ks=[TOP_K_ALL, TOP_K_ALL],
            need_top_p=True,
            need_top_k=False,
        )
        orig_sort = torch.Tensor.sort
        sort_calls = 0

        def _counting_sort(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            nonlocal sort_calls
            sort_calls += 1
            return orig_sort(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "sort", _counting_sort):
            got_len, got_bonus = _call_torch_verify(
                candidates=candidates,
                next_token_logits=logits,
                sampling_info=info,
                threshold_single=1.0,
                threshold_acc=1.0,
                uniform_samples=u,
                uniform_samples_for_final_sampling=u_final,
            )
        self.assertEqual(sort_calls, 0)
        ref_len, ref_bonus = _reference_chain_verify(
            candidates=candidates,
            next_token_logits=logits,
            temperatures=[1.0, 1.0],
            top_ps=[0.95, 1.0],
            top_ks=[TOP_K_ALL, TOP_K_ALL],
            need_top_p=True,
            need_top_k=False,
            uniform_samples=u,
            uniform_samples_for_final_sampling=u_final,
        )
        torch.testing.assert_close(got_len, ref_len)
        torch.testing.assert_close(got_bonus, ref_bonus)

    def test_input_validation_errors(self) -> None:
        """Inputs are validated before the fallback is chosen, so bad shapes still raise."""
        info = _make_sampling_info(temperatures=[1.0])
        with self.assertRaisesRegex(ValueError, "candidates must be 2D"):
            _call_torch_verify(
                candidates=torch.zeros(4, dtype=torch.int64),
                next_token_logits=torch.zeros(4, 8),
                sampling_info=info,
            )
        with self.assertRaisesRegex(ValueError, "next_token_logits must be 2D"):
            _call_torch_verify(
                candidates=torch.zeros((1, 4), dtype=torch.int64),
                next_token_logits=torch.zeros((1, 4, 8)),
                sampling_info=info,
            )
        with self.assertRaisesRegex(ValueError, "row count mismatch"):
            _call_torch_verify(
                candidates=torch.zeros((1, 4), dtype=torch.int64),
                next_token_logits=torch.zeros((3, 8)),
                sampling_info=info,
            )
        with self.assertRaisesRegex(ValueError, "uniform_samples shape mismatch"):
            _call_torch_verify(
                candidates=torch.zeros((1, 4), dtype=torch.int64),
                next_token_logits=torch.zeros((4, 8)),
                sampling_info=info,
                uniform_samples=torch.zeros((1, 3)),
                threshold_single=1.0,
                threshold_acc=1.0,
            )
        with self.assertRaisesRegex(
            ValueError, "uniform_samples_for_final_sampling shape mismatch"
        ):
            _call_torch_verify(
                candidates=torch.zeros((1, 4), dtype=torch.int64),
                next_token_logits=torch.zeros((4, 8)),
                sampling_info=info,
                uniform_samples_for_final_sampling=torch.zeros((2,)),
                threshold_single=1.0,
                threshold_acc=1.0,
            )

    def test_out_of_tree_coin_transform_is_uniform_below_one(self) -> None:
        """Exp(1) noise must map to coins in [0, 1); a coin of 1.0 breaks inverse-CDF sampling."""
        g = torch.Generator().manual_seed(7)
        exp_noise = torch.empty(10000).exponential_(generator=g)
        coins = dflash_sampling_torch._uniform_from_exponential(exp_noise)
        self.assertEqual(coins.dtype, torch.float32)
        self.assertGreaterEqual(float(coins.min().item()), 0.0)
        self.assertLess(float(coins.max().item()), 1.0)
        self.assertAlmostEqual(float(coins.mean().item()), 0.5, delta=0.02)

        extremes = dflash_sampling_torch._uniform_from_exponential(
            torch.tensor([0.0, 1e4])
        )
        self.assertEqual(float(extremes[0].item()), 0.0)
        self.assertLess(float(extremes[1].item()), 1.0)

    def test_real_sampling_batch_info_mixed_greedy_top_k_one(self) -> None:
        """Real SGLang greedy rows (T=1.0, top_k=1) stay deterministic on elevated thresholds and bf16 ties."""
        bs, k, vocab_size = 2, 4, 32
        torch.manual_seed(101)
        logits_bf16 = torch.randn(bs * k, vocab_size, dtype=torch.bfloat16)
        # Create tied max logits on row 0 (positions 0..k-1): indices 2, 5, 9 tie at 6.0.
        logits_bf16[:k].fill_(torch.tensor(-4.0, dtype=torch.bfloat16))
        logits_bf16[:k, [2, 5, 9]] = torch.tensor(6.0, dtype=torch.bfloat16)
        argmax = logits_bf16.argmax(dim=-1).view(bs, k)
        candidates = torch.randint(0, vocab_size, (bs, k), dtype=torch.int64)
        candidates[0, 1:] = argmax[0, :-1]
        coins = torch.full((bs, k), 0.9, dtype=torch.float32)
        final_coins = torch.full((bs,), 0.5, dtype=torch.float32)

        real_info = SamplingBatchInfo(
            vocab_size=vocab_size,
            device="cpu",
            temperatures=torch.tensor([[1.0], [0.8]], dtype=torch.float32),
            top_ps=torch.ones(bs, dtype=torch.float32),
            top_ks=torch.tensor([1, 8], dtype=torch.int32),
            min_ps=torch.zeros(bs, dtype=torch.float32),
            facts=SamplingFacts.from_top_ks(1, 8, need_top_p=False, need_min_p=False),
        )
        for max_top_k in (8, None):
            with self.subTest(max_top_k=max_top_k):
                got_len, got_bonus = _call_torch_verify(
                    candidates=candidates,
                    next_token_logits=logits_bf16,
                    sampling_info=real_info,
                    max_top_k=max_top_k,
                    threshold_single=1.5,
                    threshold_acc=2.0,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                )
                self.assertEqual(int(got_len[0].item()), k - 1)
                self.assertEqual(int(got_bonus[0].item()), int(argmax[0, k - 1].item()))

        # Raw T=0.0 with facts.any_greedy=False on the dense path must still pick argmax.
        dense_zero_info = SamplingBatchInfo(
            vocab_size=vocab_size,
            device="cpu",
            temperatures=torch.tensor([[0.0], [0.8]], dtype=torch.float32),
            top_ps=torch.ones(bs, dtype=torch.float32),
            top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32),
            min_ps=torch.zeros(bs, dtype=torch.float32),
            facts=SamplingFacts(
                all_greedy=False,
                any_greedy=False,
                need_top_k=False,
                need_top_p=False,
                need_min_p=False,
            ),
        )
        got_len, got_bonus = _call_torch_verify(
            candidates=candidates,
            next_token_logits=logits_bf16.float(),
            sampling_info=dense_zero_info,
            threshold_single=1.0,
            threshold_acc=1.0,
            uniform_samples=torch.full((bs, k), 0.99, dtype=torch.float32),
            uniform_samples_for_final_sampling=final_coins,
        )
        self.assertEqual(int(got_len[0].item()), k - 1)
        self.assertEqual(int(got_bonus[0].item()), int(argmax[0, k - 1].item()))

    def test_inverse_cdf_never_samples_zero_prob_index(self) -> None:
        """1-ULP cumsum drift over zero-probability entries must never select a masked token."""
        residual = torch.tensor([[0.0, 0.5, 0.0, 0.0, 0.5, 0.0]], dtype=torch.float32)
        coins = torch.tensor([0.5], dtype=torch.float32)
        fallback = torch.tensor([1], dtype=torch.int64)
        # Simulate a parallel cumsum rounding +1 ULP on zero-probability index 2.
        drifted_cdf = torch.tensor(
            [[0.0, 0.5, 0.5 + 1e-7, 0.5 + 1e-7, 1.0, 1.0]], dtype=torch.float32
        )
        with mock.patch.object(torch, "cumsum", return_value=drifted_cdf):
            sampled = dflash_sampling_torch._inverse_cdf_sample(
                residual_probs=residual, coins=coins, fallback_tokens=fallback
            )
        self.assertEqual(int(sampled[0].item()), 4)
        self.assertGreater(float(residual[0, int(sampled[0].item())].item()), 0.0)

    def test_sparse_topk_top_p_one_preserves_tail_when_logsumexp_drifts(self) -> None:
        """FP32 logsumexp drift making topk_mass > 1 must not drop tail tokens on top_p=1.0 rows."""
        bs, k, vocab_size = 2, 2, 1024
        torch.manual_seed(77)
        logits = torch.full((bs * k, vocab_size), float("-inf"), dtype=torch.float32)
        # 8 finite entries spanning a wide dynamic range; rest are -inf (grammar-masked).
        finite_vals = torch.tensor(
            [12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 0.0, -2.0], dtype=torch.float32
        )
        logits[:, :8] = finite_vals
        spec = dflash_sampling_torch._FilterSpec(
            top_ks=torch.full((bs * k,), 8, dtype=torch.int64),
            top_ps=torch.tensor([1.0, 1.0, 0.9, 0.9], dtype=torch.float32),
            min_ps=None,
            zero_temp=torch.zeros((bs * k,), dtype=torch.bool),
        )
        exp_temps = torch.ones((bs * k, 1), dtype=torch.float32)
        orig_lse = torch.logsumexp

        # Force topk logsumexp 1e-5 above full logsumexp to reproduce fp32 reduction drift.
        def drifted_lse(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            out = orig_lse(x, dim=dim)
            return out + 1e-5 if x.shape[-1] == 8 else out

        with mock.patch.object(torch, "logsumexp", side_effect=drifted_lse):
            topk_probs, _ = dflash_sampling_torch._build_sparse_topk_probs(
                logits_f32=logits,
                exp_temps=exp_temps,
                spec=spec,
                max_top_k=8,
                uniform_top_k_value=8,
            )
        self.assertTrue(bool((topk_probs[:k] > 0.0).all().item()))

    def test_out_of_tree_sample_uniform_coins_uses_exponential_transform(self) -> None:
        """Out-of-tree non-CPU devices sample acceptance coins via Exp(1), never torch.rand."""
        torch.manual_seed(11)
        orig_empty = torch.empty
        fake_dev = types.SimpleNamespace(type="privateuseone")
        with (
            mock.patch.object(
                dflash_sampling_torch.current_platform,
                "is_out_of_tree",
                return_value=True,
            ),
            mock.patch.object(
                torch,
                "rand",
                side_effect=AssertionError(
                    "out-of-tree non-CPU must not call torch.rand"
                ),
            ),
            mock.patch.object(
                torch,
                "empty",
                side_effect=lambda shape, dtype, device: orig_empty(
                    shape, dtype=dtype, device="cpu"
                ),
            ),
        ):
            coins = dflash_sampling_torch._sample_uniform_coins(
                shape=(10000,), device=fake_dev
            )
        self.assertEqual(coins.dtype, torch.float32)
        self.assertGreaterEqual(float(coins.min().item()), 0.0)
        self.assertLess(float(coins.max().item()), 1.0)
        self.assertAlmostEqual(float(coins.mean().item()), 0.5, delta=0.02)


if __name__ == "__main__":
    unittest.main()
