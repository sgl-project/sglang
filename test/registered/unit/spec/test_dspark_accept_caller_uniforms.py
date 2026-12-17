"""Unit tests for caller-supplied uniform draws and target_probs in AcceptSampling."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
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
        facts=SamplingFacts(need_top_k=truncates),
    )


def _sample_from_probs(probs: torch.Tensor, u: float) -> int:
    total = float(probs.sum().item())
    if total <= 0.0:
        return int(torch.argmax(probs).item())
    cdf = torch.cumsum(probs / total, dim=-1)
    idx = int(torch.searchsorted(cdf, torch.tensor(u, dtype=cdf.dtype)).item())
    return min(idx, probs.numel() - 1)


def _reference_chain_sampler(captured: dict):
    """Exact CPU reference for speculative chain rejection + residual/bonus sampling."""

    def _sampler(
        *,
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        draft_probs,
        target_probs=None,
        target_logits=None,
        temperatures=None,
        **kwargs,
    ):
        assert uniform_samples_for_final_sampling.is_contiguous(), (
            "downstream Triton kernels index uniform_samples_final with unit stride"
        )
        captured["uniform_samples"] = uniform_samples.clone()
        captured["uniform_samples_final"] = uniform_samples_for_final_sampling.clone()
        captured["uniform_samples_final_is_contiguous"] = (
            uniform_samples_for_final_sampling.is_contiguous()
        )
        captured["target_probs"] = (
            None if target_probs is None else target_probs.clone()
        )
        bs, width = candidates.shape
        gamma = width - 1
        if target_probs is None:
            logits = target_logits.view(bs, width, -1)
            probs = torch.softmax(logits / temperatures.view(bs, 1, 1), dim=-1)
        else:
            probs = target_probs
        for row in range(bs):
            accepted = 0
            u_final = float(uniform_samples_for_final_sampling[row].item())
            for step in range(gamma):
                tok = int(candidates[row, step + 1].item())
                p_tok = float(probs[row, step, tok].item())
                q_tok = float(draft_probs[row, step, tok].item())
                if float(uniform_samples[row, step].item()) * q_tok <= p_tok:
                    accepted += 1
                else:
                    residual = torch.clamp(
                        probs[row, step] - draft_probs[row, step], min=0.0
                    )
                    bonus_tok = _sample_from_probs(residual, u_final)
                    break
            else:
                bonus_tok = _sample_from_probs(probs[row, gamma], u_final)
            accept_token_num[row] = accepted
            bonus_idx = int(accept_index[row, accepted].item())
            predicts[bonus_idx] = bonus_tok

    return _sampler


_fake_chain_sampler = _reference_chain_sampler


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
        assert captured["uniform_samples_final_is_contiguous"]
        assert correct_len.dtype == torch.int32
        assert bonus.dtype == torch.int64
        torch.testing.assert_close(trim, torch.zeros(bs, dtype=torch.int32))

    def test_supplied_uniforms_and_strided_final_slice_control_accept_len_and_bonus(
        self,
    ):
        # Craft deterministic target/draft distributions where each row hits a
        # distinct accept length (0, 1, 2) and residual/bonus token, using a
        # non-contiguous uniform_samples_final slice u[:, -1] (stride gamma+1).
        bs, gamma, vocab = 3, 2, 4
        width = gamma + 1
        candidates = torch.tensor(
            [
                [0, 1, 2],
                [0, 1, 2],
                [0, 1, 2],
            ],
            dtype=torch.int64,
        )
        # Draft puts 0.8 on candidate token at step 0 (tok 1) and step 1 (tok 2).
        draft_probs = torch.zeros(bs, gamma, vocab, dtype=torch.float32)
        draft_probs[:, 0, 1] = 0.8
        draft_probs[:, 0, 0] = 0.2
        draft_probs[:, 1, 2] = 0.8
        draft_probs[:, 1, 0] = 0.2

        # Target puts 0.4 on draft candidate -> accept threshold p/q = 0.5.
        # Residual mass sits cleanly on tokens 2 (0.2) and 3 (0.4), normalized
        # to [0, 0, 1/3, 2/3]; bonus step (step 2) puts [0.25, 0.25, 0.25, 0.25].
        target_probs = torch.zeros(bs, width, vocab, dtype=torch.float32)
        target_probs[:, 0] = torch.tensor([0.0, 0.4, 0.2, 0.4])
        target_probs[:, 1] = torch.tensor([0.0, 0.2, 0.4, 0.4])
        target_probs[:, 2] = torch.tensor([0.25, 0.25, 0.25, 0.25])
        target_logits = torch.log(target_probs.clamp_min(1e-6)).view(bs * width, vocab)

        # Single combined (bs, gamma + 1) draw tensor: u[:, -1] has stride 3!
        # Row 0: u0=0.9 > 0.5 -> reject at step 0 (len=0); u_final=0.1 -> residual tok 2
        # Row 1: u0=0.1 <= 0.5, u1=0.9 > 0.5 -> accept 1, reject step 1 (len=1); u_final=0.9 -> residual tok 3
        # Row 2: u0=0.1, u1=0.1 -> accept all (len=2); u_final=0.6 -> bonus tok 2
        u = torch.tensor(
            [
                [0.9, 0.1, 0.1],
                [0.1, 0.9, 0.9],
                [0.1, 0.1, 0.6],
            ],
            dtype=torch.float32,
        )
        strided_final = u[:, -1]
        assert not strided_final.is_contiguous()

        info = _sampling_info(bs, truncates=True)
        draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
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
                "chain_speculative_sampling_triton",
                side_effect=_reference_chain_sampler(captured),
            ),
        ):
            correct_len, bonus, trim = dspark_accept.AcceptSampling.torch(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=width,
                uniform_samples=u[:, :gamma],
                uniform_samples_final=strided_final,
                target_probs=target_probs,
            )

        assert captured["uniform_samples_final_is_contiguous"]
        torch.testing.assert_close(
            captured["uniform_samples_final"], strided_final.contiguous()
        )
        torch.testing.assert_close(
            correct_len, torch.tensor([0, 1, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(bonus, torch.tensor([2, 3, 2], dtype=torch.int64))
        torch.testing.assert_close(trim, torch.zeros(bs, dtype=torch.int32))

    def test_mismatched_caller_tensor_shapes_raise_value_error(self):
        bs, gamma, vocab = 2, 3, 12
        width = gamma + 1
        candidates = torch.zeros((bs, width), dtype=torch.int64)
        target_logits = torch.zeros((bs * width, vocab), dtype=torch.float32)
        draft_probs = torch.full((bs, gamma, vocab), 1.0 / vocab, dtype=torch.float32)
        info = _sampling_info(bs, truncates=True)
        draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

        # Wrong vocab width with same total element count must NOT be reshaped silently.
        bad_target_probs_cases = [
            torch.zeros((bs, width, vocab // 2), dtype=torch.float32),
            torch.zeros((bs * width * 2, vocab // 2), dtype=torch.float32),
            torch.zeros((bs + 1, width, vocab), dtype=torch.float32),
            torch.zeros((bs, width - 1, vocab), dtype=torch.float32),
            torch.zeros((bs * width * vocab,), dtype=torch.float32),
        ]
        for bad_probs in bad_target_probs_cases:
            with self.subTest(target_probs_shape=tuple(bad_probs.shape)):
                with self.assertRaisesRegex(ValueError, "target_probs must have shape"):
                    dspark_accept.AcceptSampling.torch(
                        candidates=candidates,
                        target_logits=target_logits,
                        draft_probs=draft_probs,
                        sampling_info=info,
                        draft_input=draft_input,
                        gamma=gamma,
                        verify_num_draft_tokens=width,
                        target_probs=bad_probs,
                    )

        for bad_u in (
            torch.zeros((bs, width), dtype=torch.float32),
            torch.zeros((bs + 1, gamma), dtype=torch.float32),
        ):
            with self.subTest(uniform_samples_shape=tuple(bad_u.shape)):
                with self.assertRaisesRegex(
                    ValueError, "uniform_samples must have shape"
                ):
                    dspark_accept.AcceptSampling.torch(
                        candidates=candidates,
                        target_logits=target_logits,
                        draft_probs=draft_probs,
                        sampling_info=info,
                        draft_input=draft_input,
                        gamma=gamma,
                        verify_num_draft_tokens=width,
                        uniform_samples=bad_u,
                    )

        for bad_u_final in (
            torch.zeros((bs, 1), dtype=torch.float32),
            torch.zeros((bs + 1,), dtype=torch.float32),
        ):
            with self.subTest(uniform_samples_final_shape=tuple(bad_u_final.shape)):
                with self.assertRaisesRegex(
                    ValueError, "uniform_samples_final must have shape"
                ):
                    dspark_accept.AcceptSampling.torch(
                        candidates=candidates,
                        target_logits=target_logits,
                        draft_probs=draft_probs,
                        sampling_info=info,
                        draft_input=draft_input,
                        gamma=gamma,
                        verify_num_draft_tokens=width,
                        uniform_samples_final=bad_u_final,
                    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
