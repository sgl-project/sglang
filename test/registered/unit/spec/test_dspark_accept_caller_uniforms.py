"""Unit tests for caller-supplied uniform draws and target_probs in AcceptSampling."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_buffers(bs: int, draft_token_num: int, device: torch.device):
    total = bs * draft_token_num
    retrieve_index = torch.arange(total, dtype=torch.int32, device=device).view(
        bs, draft_token_num
    )
    retrieve_next_token = torch.full((bs, draft_token_num), -1, dtype=torch.int32)
    retrieve_next_sibling = torch.full((bs, draft_token_num), -1, dtype=torch.int32)
    predicts = torch.zeros(total, dtype=torch.int32, device=device)
    accept_index = retrieve_index.clone()
    accept_token_num = torch.zeros(bs, dtype=torch.int32, device=device)
    return (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    )


def _sampling_info(bs: int, *, truncates: bool = False):
    return SimpleNamespace(
        temperatures=torch.ones(bs, dtype=torch.float32),
        facts=SimpleNamespace(truncates=truncates),
    )


def _fake_chain_sampler(captured: dict):
    def _sampler(
        *,
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs=None,
        **kwargs,
    ):
        captured["uniform_samples"] = uniform_samples.clone()
        captured["uniform_samples_final"] = uniform_samples_for_final_sampling.clone()
        captured["target_probs"] = (
            None if target_probs is None else target_probs.clone()
        )
        # Encode deterministic outputs derived directly from the draws so any
        # mismatch in RNG order or shape changes the returned accept outcome.
        bs, width = candidates.shape
        gamma = width - 1
        accept_token_num.copy_(
            (uniform_samples[:, :gamma] < 0.5).sum(dim=-1).to(torch.int32)
        )
        for row in range(bs):
            bonus_idx = int(accept_index[row, accept_token_num[row]].item())
            predicts[bonus_idx] = int(
                (uniform_samples_for_final_sampling[row] * 1000).item()
            )

    return _sampler


class TestAcceptSamplingCallerUniforms(CustomTestCase):
    def test_chain_path_default_draw_matches_predrawn_uniforms(self):
        bs, gamma, vocab = 3, 4, 16
        width = gamma + 1
        candidates = torch.arange(bs * width, dtype=torch.int64).view(bs, width) % vocab
        target_logits = torch.randn(bs * width, vocab, dtype=torch.float32)
        draft_probs = torch.softmax(torch.randn(bs, gamma, vocab), dim=-1)
        info = _sampling_info(bs, truncates=False)
        draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

        cap_default: dict = {}
        cap_supplied: dict = {}

        with (
            patch.object(
                dspark_accept,
                "_get_or_create_chain_verify_buffers",
                side_effect=lambda bs, draft_token_num, device: _fake_buffers(
                    bs, draft_token_num, device
                ),
            ),
            patch.object(
                dspark_accept.SoftmaxTemp,
                "execute",
                side_effect=lambda logits, temperatures, rows_per_request: (
                    torch.softmax(logits, dim=-1)
                ),
            ),
            patch.object(
                dspark_accept,
                "chain_speculative_sampling_triton",
                side_effect=_fake_chain_sampler(cap_default),
            ),
        ):
            torch.manual_seed(1234)
            default_out = dspark_accept.AcceptSampling.torch(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
            )

        torch.manual_seed(1234)
        predrawn = torch.rand((bs, gamma), dtype=torch.float32)
        predrawn_final = torch.rand((bs,), dtype=torch.float32)

        with (
            patch.object(
                dspark_accept,
                "_get_or_create_chain_verify_buffers",
                side_effect=lambda bs, draft_token_num, device: _fake_buffers(
                    bs, draft_token_num, device
                ),
            ),
            patch.object(
                dspark_accept.SoftmaxTemp,
                "execute",
                side_effect=lambda logits, temperatures, rows_per_request: (
                    torch.softmax(logits, dim=-1)
                ),
            ),
            patch.object(
                dspark_accept,
                "chain_speculative_sampling_triton",
                side_effect=_fake_chain_sampler(cap_supplied),
            ),
        ):
            supplied_out = dspark_accept.AcceptSampling.torch(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
                uniform_samples=predrawn,
                uniform_samples_final=predrawn_final,
            )

        torch.testing.assert_close(
            cap_default["uniform_samples"], cap_supplied["uniform_samples"]
        )
        torch.testing.assert_close(
            cap_default["uniform_samples_final"], cap_supplied["uniform_samples_final"]
        )
        for lhs, rhs in zip(default_out, supplied_out, strict=True):
            torch.testing.assert_close(lhs, rhs)

    def test_split_accept_path_default_draw_matches_predrawn_uniforms(self):
        bs, gamma, vocab = 2, 3, 12
        width = gamma + 1
        candidates = torch.arange(bs * width, dtype=torch.int64).view(bs, width) % vocab
        target_logits = torch.randn(bs * width, vocab, dtype=torch.float32)
        draft_probs = torch.softmax(torch.randn(bs, gamma, vocab), dim=-1)
        info = _sampling_info(bs, truncates=False)
        draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

        cap_default: dict = {}
        cap_supplied: dict = {}

        class _CudaFlagTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:  # type: ignore[override]
                return True

        fake_cuda_logits = target_logits.as_subclass(_CudaFlagTensor)

        with (
            patch.object(dspark_accept, "_SPLIT_ACCEPT", True),
            patch.object(dspark_accept, "_is_npu", False),
            patch.object(
                dspark_accept,
                "_get_or_create_chain_verify_buffers",
                side_effect=lambda bs, draft_token_num, device: _fake_buffers(
                    bs, draft_token_num, device
                ),
            ),
            patch.object(
                dspark_accept,
                "chain_speculative_sampling_split",
                side_effect=_fake_chain_sampler(cap_default),
            ),
        ):
            torch.manual_seed(5678)
            default_out = dspark_accept.accept_sampling(
                candidates=candidates,
                target_logits=fake_cuda_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
            )

        torch.manual_seed(5678)
        predrawn = torch.rand((bs, gamma), dtype=torch.float32)
        predrawn_final = torch.rand((bs,), dtype=torch.float32)

        with (
            patch.object(dspark_accept, "_SPLIT_ACCEPT", True),
            patch.object(dspark_accept, "_is_npu", False),
            patch.object(
                dspark_accept,
                "_get_or_create_chain_verify_buffers",
                side_effect=lambda bs, draft_token_num, device: _fake_buffers(
                    bs, draft_token_num, device
                ),
            ),
            patch.object(
                dspark_accept,
                "chain_speculative_sampling_split",
                side_effect=_fake_chain_sampler(cap_supplied),
            ),
        ):
            supplied_out = dspark_accept.accept_sampling(
                candidates=candidates,
                target_logits=fake_cuda_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
                uniform_samples=predrawn,
                uniform_samples_final=predrawn_final,
            )

        torch.testing.assert_close(
            cap_default["uniform_samples"], cap_supplied["uniform_samples"]
        )
        torch.testing.assert_close(
            cap_default["uniform_samples_final"], cap_supplied["uniform_samples_final"]
        )
        for lhs, rhs in zip(default_out, supplied_out, strict=True):
            torch.testing.assert_close(lhs, rhs)

    def test_triton_entrypoint_forwards_uniforms_and_precomputed_target_probs(self):
        bs, gamma, vocab = 2, 3, 10
        width = gamma + 1
        candidates = torch.arange(bs * width, dtype=torch.int64).view(bs, width) % vocab
        target_logits = torch.randn(bs * width, vocab, dtype=torch.float32)
        precomputed_probs = torch.softmax(target_logits, dim=-1).view(bs, width, vocab)
        draft_probs = torch.softmax(torch.randn(bs, gamma, vocab), dim=-1)
        info = _sampling_info(bs, truncates=True)
        draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
        predrawn = torch.full((bs, gamma), 0.25, dtype=torch.float32)
        predrawn_final = torch.full((bs,), 0.75, dtype=torch.float32)
        captured: dict = {}

        with (
            patch.object(
                dspark_accept,
                "_get_or_create_chain_verify_buffers",
                side_effect=lambda bs, draft_token_num, device: _fake_buffers(
                    bs, draft_token_num, device
                ),
            ),
            patch.object(
                dspark_accept,
                "build_speculative_verify_target_probs",
                side_effect=AssertionError(
                    "should not recompute target_probs when caller supplies them"
                ),
            ),
            patch.object(
                dspark_accept,
                "chain_speculative_sampling_triton",
                side_effect=_fake_chain_sampler(captured),
            ),
            patch.object(
                dspark_accept,
                "gather_two_level_bonus_triton",
                side_effect=lambda accept_index, predicts, correct_len: torch.tensor(
                    [
                        int(predicts[accept_index[row, correct_len[row]]].item())
                        for row in range(bs)
                    ],
                    dtype=torch.int64,
                ),
            ),
        ):
            correct_len, bonus, trim = dspark_accept.AcceptSampling.triton(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
                uniform_samples=predrawn,
                uniform_samples_final=predrawn_final,
                target_probs=precomputed_probs,
            )

        torch.testing.assert_close(captured["uniform_samples"], predrawn)
        torch.testing.assert_close(captured["uniform_samples_final"], predrawn_final)
        torch.testing.assert_close(captured["target_probs"], precomputed_probs)
        torch.testing.assert_close(
            correct_len, torch.full((bs,), gamma, dtype=torch.int32)
        )
        torch.testing.assert_close(bonus, torch.full((bs,), 750, dtype=torch.int64))
        torch.testing.assert_close(trim, torch.zeros(bs, dtype=torch.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
