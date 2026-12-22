"""Correctness coverage for the ROCm Triton LFM3 gated short convolution."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.triton_gated_conv import (
    gated_causal_conv1d_decode_triton,
    gated_causal_conv1d_prefill_triton,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

PAD_SLOT_ID = -1


def _inputs(tokens: int, dim: int, slots: int, k: int, seed: int, dtype=torch.bfloat16):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def make(shape):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    proj = make((tokens, 3 * dim))
    weight = make((dim, k))
    state = make((slots, dim, k - 1))
    return proj, weight, state


def _reference_prefill(
    proj,
    weight,
    bias,
    state,
    query_start_loc,
    cache_indices,
    has_initial_state,
    dtype,
):
    dim = weight.shape[0]
    k = weight.shape[-1]
    b_gate, c_gate, x = proj.chunk(3, dim=-1)
    bx = b_gate.float() * x.float()
    out = torch.zeros((proj.shape[0], dim), device=proj.device, dtype=dtype)
    starts = query_start_loc.tolist()
    indices = cache_indices.tolist()
    has_init = has_initial_state.tolist()
    w = weight.float().unsqueeze(1)
    b = bias.float() if bias is not None else None
    for i, slot in enumerate(indices):
        if slot == PAD_SLOT_ID:
            continue
        s, e = starts[i], starts[i + 1]
        if s == e:
            continue
        seg = bx[s:e].transpose(0, 1)  # (D, T_i)
        if has_init[i]:
            state_i = state[slot].float()
        else:
            state_i = torch.zeros((dim, k - 1), device=proj.device, dtype=torch.float32)
        window = torch.cat([state_i, seg], dim=-1)
        y = F.conv1d(window.unsqueeze(0), w, bias=b, groups=dim)[0]
        out[s:e] = (c_gate[s:e].float() * y.transpose(0, 1)).to(dtype)
        state[slot] = window[:, -(k - 1) :].to(state.dtype)
    return out


def _reference_decode(proj, weight, bias, state, cache_indices, dtype):
    dim = weight.shape[0]
    k = weight.shape[-1]
    b_gate, c_gate, x = proj.chunk(3, dim=-1)
    bx = b_gate.float() * x.float()
    out = torch.zeros((proj.shape[0], dim), device=proj.device, dtype=dtype)
    w = weight.float()
    b = bias.float() if bias is not None else None
    for i, slot in enumerate(cache_indices.tolist()):
        if slot == PAD_SLOT_ID:
            continue
        window = torch.cat([state[slot].float(), bx[i].unsqueeze(-1)], dim=-1)
        y = (window * w).sum(dim=-1)
        if b is not None:
            y = y + b
        out[i] = (c_gate[i].float() * y).to(dtype)
        state[slot] = window[:, 1:].to(state.dtype)
    return out


class TestLFM3GatedConv(CustomTestCase):
    def test_prefill_matches_reference_for_variable_sequences(self):
        seq_lens = [1, 2, 33, 65]
        tokens = sum(seq_lens)
        dim, k, slots = 2051, 7, 4
        proj, weight, initial_state = _inputs(tokens, dim, slots, k, seed=1)
        bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
        query_start_loc = torch.tensor(
            [0, 1, 3, 36, tokens], device="cuda", dtype=torch.int32
        )
        cache_indices = torch.tensor(
            [2, PAD_SLOT_ID, 0, 3], device="cuda", dtype=torch.int32
        )
        has_initial_state = torch.tensor(
            [False, True, True, True], device="cuda", dtype=torch.bool
        )

        expected_state = initial_state.clone()
        expected = _reference_prefill(
            proj,
            weight,
            bias,
            expected_state,
            query_start_loc,
            cache_indices,
            has_initial_state,
            proj.dtype,
        )
        actual_state = initial_state.clone()
        actual = gated_causal_conv1d_prefill_triton(
            proj,
            actual_state,
            weight,
            bias,
            query_start_loc,
            cache_indices,
            has_initial_state,
            max(seq_lens),
        )
        active_tokens = torch.cat(
            [
                torch.full(
                    (seq_len,),
                    cache_index != PAD_SLOT_ID,
                    device="cuda",
                    dtype=torch.bool,
                )
                for seq_len, cache_index in zip(seq_lens, cache_indices.tolist())
            ]
        )
        torch.testing.assert_close(
            actual[active_tokens].float(),
            expected[active_tokens].float(),
            rtol=0.02,
            atol=0.05,
        )
        torch.testing.assert_close(
            actual_state.float(), expected_state.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(
            torch.equal(actual_state[1], initial_state[1]),
            "padded slot must not be modified",
        )

    def test_prefill_continuations_match_full_sequence(self):
        lengths = [1, 2, 31, 32, 33, 65]
        tokens = sum(lengths)
        for dim in (2048, 2051):
            for has_history in (False, True):
                with self.subTest(dim=dim, has_history=has_history):
                    proj, weight, initial_state = _inputs(tokens, dim, 1, 7, seed=6)
                    indices = torch.zeros(1, device="cuda", dtype=torch.int32)
                    has_initial = torch.tensor(
                        [has_history], device="cuda", dtype=torch.bool
                    )
                    expected_state = initial_state.clone()
                    expected = _reference_prefill(
                        proj,
                        weight,
                        None,
                        expected_state,
                        torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
                        indices,
                        has_initial,
                        proj.dtype,
                    )
                    actual_state = initial_state.clone()
                    chunks = []
                    offset = 0
                    for length in lengths:
                        end = offset + length
                        chunks.append(
                            gated_causal_conv1d_prefill_triton(
                                proj[offset:end],
                                actual_state,
                                weight,
                                None,
                                torch.tensor(
                                    [0, length], device="cuda", dtype=torch.int32
                                ),
                                indices,
                                has_initial,
                                length,
                            )
                        )
                        has_initial.fill_(True)
                        offset = end
                    torch.testing.assert_close(
                        torch.cat(chunks).float(),
                        expected.float(),
                        rtol=0.02,
                        atol=0.05,
                    )
                    torch.testing.assert_close(
                        actual_state.float(),
                        expected_state.float(),
                        rtol=0.02,
                        atol=0.05,
                    )

    def test_prefill_long_sequence_uses_wide_tile(self):
        dim, k, slots = 2048, 7, 2
        for seq_len, has_history in ((4096, True), (4097, False)):
            with self.subTest(seq_len=seq_len, has_history=has_history):
                proj, weight, initial_state = _inputs(
                    seq_len, dim, slots, k, seed=seq_len
                )
                qsl = torch.tensor([0, seq_len], device="cuda", dtype=torch.int32)
                slots_t = torch.tensor([1], device="cuda", dtype=torch.int32)
                has_initial = torch.tensor(
                    [has_history], device="cuda", dtype=torch.bool
                )
                expected_state = initial_state.clone()
                expected = _reference_prefill(
                    proj,
                    weight,
                    None,
                    expected_state,
                    qsl,
                    slots_t,
                    has_initial,
                    proj.dtype,
                )
                actual_state = initial_state.clone()
                actual = gated_causal_conv1d_prefill_triton(
                    proj,
                    actual_state,
                    weight,
                    None,
                    qsl,
                    slots_t,
                    has_initial,
                    seq_len,
                )
                torch.testing.assert_close(
                    actual.float(), expected.float(), rtol=0.02, atol=0.05
                )
                torch.testing.assert_close(
                    actual_state.float(),
                    expected_state.float(),
                    rtol=0.02,
                    atol=0.05,
                )

    def test_decode_matches_reference_and_preserves_padded_slots(self):
        tokens, dim, k, slots = 5, 2051, 7, 4
        proj, weight, initial_state = _inputs(tokens, dim, slots, k, seed=2)
        bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
        cache_indices = torch.tensor(
            [2, PAD_SLOT_ID, 0, 3, PAD_SLOT_ID],
            device="cuda",
            dtype=torch.int32,
        )
        expected_state = initial_state.clone()
        expected = _reference_decode(
            proj, weight, bias, expected_state, cache_indices, proj.dtype
        )
        actual_state = initial_state.clone()
        actual = gated_causal_conv1d_decode_triton(
            proj, actual_state, weight, bias, cache_indices
        )
        active_tokens = cache_indices != PAD_SLOT_ID
        torch.testing.assert_close(
            actual[active_tokens].float(),
            expected[active_tokens].float(),
            rtol=0.02,
            atol=0.05,
        )
        torch.testing.assert_close(
            actual_state.float(), expected_state.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(actual_state[1], initial_state[1]))


if __name__ == "__main__":
    unittest.main()
