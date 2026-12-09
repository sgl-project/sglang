"""CPU KDA kernels against an exact float64 recurrence.

Kept apart from test_kda_kernels.py because that module imports triton at the
top level and triton has no CPU backend, so a CPU runner cannot collect it.
"""

import unittest

import torch

from sglang.srt.layers.attention.linear.kernels.kda_cpu import (
    chunk_kda_cpu,
    fused_sigmoid_gating_delta_rule_update_kda_cpu,
    kda_gate,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

HEAD_K_DIM = 128
HEAD_V_DIM = 128
NUM_V_HEADS = 4
L2NORM_EPS = 1e-6


def build_case(sequence_lengths, num_slots, lower_bound, seed):
    """Inputs in the layouts KDAAttnBackend hands its kernels."""
    generator = torch.Generator().manual_seed(seed)
    tokens = sum(sequence_lengths)
    boundaries = [0]
    for length in sequence_lengths:
        boundaries.append(boundaries[-1] + length)

    def normal(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=generator).to(dtype)

    return {
        "q": normal(1, tokens, NUM_V_HEADS, HEAD_K_DIM),
        "k": normal(1, tokens, NUM_V_HEADS, HEAD_K_DIM),
        "v": normal(1, tokens, NUM_V_HEADS, HEAD_V_DIM),
        "a": normal(1, tokens, NUM_V_HEADS, HEAD_K_DIM),
        "b": normal(1, tokens, NUM_V_HEADS),
        "A_log": normal(1, 1, NUM_V_HEADS, 1, dtype=torch.float32),
        "dt_bias": normal(NUM_V_HEADS * HEAD_K_DIM, dtype=torch.float32),
        # The pool KDA allocates is float32, so the recurrence keeps its state.
        "ssm_states": torch.randn(
            num_slots, NUM_V_HEADS, HEAD_V_DIM, HEAD_K_DIM, generator=generator
        ).mul(0.1),
        "cache_indices": torch.arange(len(sequence_lengths), dtype=torch.int32),
        "query_start_loc": torch.tensor(boundaries, dtype=torch.int32),
        "lower_bound": lower_bound,
    }


def float64_reference(case, gate_raw):
    """The published gate and delta rule, token by token, in float64."""
    tokens = case["v"].shape[-3]
    q = case["q"].reshape(tokens, -1, HEAD_K_DIM).double()
    k = case["k"].reshape(tokens, -1, HEAD_K_DIM).double()
    v = case["v"].reshape(tokens, NUM_V_HEADS, -1).double()
    log_decay = kda_gate(
        gate_raw.reshape(tokens, NUM_V_HEADS, HEAD_K_DIM).double(),
        case["A_log"].reshape(-1).double(),
        case["dt_bias"].reshape(NUM_V_HEADS, HEAD_K_DIM).double(),
        case["lower_bound"],
        1.0,
        20.0,
    )
    beta = case["b"].reshape(tokens, NUM_V_HEADS).double().sigmoid()
    q = q * q.pow(2).sum(-1, keepdim=True).add(L2NORM_EPS).rsqrt()
    k = k * k.pow(2).sum(-1, keepdim=True).add(L2NORM_EPS).rsqrt()
    q = q.mul(HEAD_K_DIM**-0.5)

    states = case["ssm_states"].double().clone()
    outputs = torch.zeros_like(v)
    boundaries = case["query_start_loc"].tolist()
    for sequence, slot in enumerate(case["cache_indices"].tolist()):
        begin, end = boundaries[sequence], boundaries[sequence + 1]
        state = states[slot].clone()
        decays = log_decay[begin:end].exp()
        for offset in range(end - begin):
            key = k[begin + offset].unsqueeze(1)
            state = state * decays[offset].unsqueeze(1)
            delta = v[begin + offset] - state.mul(key).sum(-1)
            state = (
                state
                + delta.mul(beta[begin + offset].unsqueeze(-1)).unsqueeze(-1) * key
            )
            outputs[begin + offset] = state.mul(q[begin + offset].unsqueeze(1)).sum(-1)
        states[slot] = state
    return outputs, states


class TestKDACPUKernels(unittest.TestCase):
    def assert_matches_reference(self, got, want, *, name, cosine_floor):
        cosine = torch.nn.functional.cosine_similarity(
            got.double().flatten(), want.flatten(), dim=0
        ).item()
        self.assertGreater(cosine, cosine_floor, f"{name}: cosine {cosine}")

    def test_prefill_matches_the_exact_recurrence(self):
        for lengths, lower_bound in (
            ([137], -5.0),
            ([64, 31, 96], -5.0),
            ([80], None),
        ):
            with self.subTest(lengths=lengths, lower_bound=lower_bound):
                case = build_case(lengths, 4, lower_bound, 11)
                states = case["ssm_states"].clone()
                got = chunk_kda_cpu(
                    q=case["q"],
                    k=case["k"],
                    v=case["v"],
                    g=case["a"],
                    beta=case["b"],
                    initial_state=states,
                    initial_state_indices=case["cache_indices"],
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=case["query_start_loc"],
                    A_log=case["A_log"],
                    dt_bias=case["dt_bias"],
                    lower_bound=lower_bound,
                    beta_is_raw=True,
                )
                want_out, want_states = float64_reference(case, case["a"])
                self.assertEqual(got.shape, case["v"].shape)
                # The output is bfloat16, so its own rounding bounds the match.
                self.assert_matches_reference(
                    got.reshape(want_out.shape),
                    want_out,
                    name="prefill output",
                    cosine_floor=0.9999,
                )
                # The state carries into every later token, so it is float32
                # throughout and has to be far tighter than the output.
                self.assert_matches_reference(
                    states, want_states, name="prefill state", cosine_floor=0.99999999
                )

    def test_decode_matches_the_exact_recurrence(self):
        for lengths, slots in (([1], 4), ([1, 1, 1, 1], 8), ([1, 1], 4)):
            with self.subTest(batch=len(lengths)):
                case = build_case(lengths, slots, -5.0, 14)
                states = case["ssm_states"].clone()
                got = fused_sigmoid_gating_delta_rule_update_kda_cpu(
                    A_log=case["A_log"],
                    a=case["a"],
                    dt_bias=case["dt_bias"],
                    softplus_beta=1.0,
                    softplus_threshold=20.0,
                    q=case["q"],
                    k=case["k"],
                    v=case["v"],
                    b=case["b"],
                    initial_state_source=states,
                    initial_state_indices=case["cache_indices"],
                    cu_seqlens=case["query_start_loc"],
                    use_qk_l2norm_in_kernel=True,
                    is_kda=True,
                    lower_bound=-5.0,
                )
                want_out, want_states = float64_reference(case, case["a"])
                self.assertEqual(got.shape, case["v"].shape)
                self.assert_matches_reference(
                    got.reshape(want_out.shape),
                    want_out,
                    name="decode output",
                    cosine_floor=0.9999,
                )
                self.assert_matches_reference(
                    states, want_states, name="decode state", cosine_floor=0.99999999
                )

    def test_a_negative_slot_starts_from_zero_and_is_not_committed(self):
        case = build_case([16], 4, -5.0, 21)
        case["cache_indices"] = torch.tensor([-1], dtype=torch.int32)
        states = case["ssm_states"].clone()

        chunk_kda_cpu(
            q=case["q"],
            k=case["k"],
            v=case["v"],
            g=case["a"],
            beta=case["b"],
            initial_state=states,
            initial_state_indices=case["cache_indices"],
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=case["query_start_loc"],
            A_log=case["A_log"],
            dt_bias=case["dt_bias"],
            lower_bound=-5.0,
            beta_is_raw=True,
        )

        self.assertTrue(torch.equal(states, case["ssm_states"]))

    def test_the_unsupported_paths_are_refused_rather_than_ignored(self):
        case = build_case([8], 4, -5.0, 31)
        prefill = dict(
            q=case["q"],
            k=case["k"],
            v=case["v"],
            g=case["a"],
            beta=case["b"],
            initial_state=case["ssm_states"].clone(),
            initial_state_indices=case["cache_indices"],
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=case["query_start_loc"],
            A_log=case["A_log"],
            dt_bias=case["dt_bias"],
            lower_bound=-5.0,
            beta_is_raw=True,
        )
        # A silently dropped per-chunk snapshot corrupts prefix-cache restores.
        with self.assertRaises(NotImplementedError):
            chunk_kda_cpu(**dict(prefill, output_intermediate_states=True))
        with self.assertRaises(NotImplementedError):
            chunk_kda_cpu(
                **dict(prefill, track_state=torch.zeros(1, NUM_V_HEADS, 128, 128))
            )
        with self.assertRaises(NotImplementedError):
            chunk_kda_cpu(**dict(prefill, cu_seqlens=None))

        decode = dict(
            A_log=case["A_log"],
            a=case["a"],
            dt_bias=case["dt_bias"],
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=case["q"],
            k=case["k"],
            v=case["v"],
            b=case["b"],
            initial_state_source=case["ssm_states"].clone(),
            initial_state_indices=case["cache_indices"],
            cu_seqlens=case["query_start_loc"],
            use_qk_l2norm_in_kernel=True,
            is_kda=True,
            lower_bound=-5.0,
        )
        # The scalar-gate path has its own packed CPU kernel.
        with self.assertRaises(NotImplementedError):
            fused_sigmoid_gating_delta_rule_update_kda_cpu(**dict(decode, is_kda=False))
        with self.assertRaises(NotImplementedError):
            fused_sigmoid_gating_delta_rule_update_kda_cpu(
                **dict(decode, disable_state_update=True)
            )
        with self.assertRaises(NotImplementedError):
            fused_sigmoid_gating_delta_rule_update_kda_cpu(
                **dict(decode, cu_seqlens=None)
            )

    def test_the_cpu_kernel_declares_no_track_snapshot_support(self):
        """KDAAttnBackend asserts on this flag before it allocates the fp32
        track buffer. Declaring support the recurrence does not have would leave
        that buffer unwritten and corrupt a prefix-cache restore instead.
        """
        from sglang.srt.layers.attention.linear.kernels.kda_triton import (
            TritonKDAKernel,
        )
        from sglang.srt.utils import is_cpu

        if not is_cpu():
            self.skipTest("the CPU rebinding only applies on a CPU build")
        self.assertFalse(TritonKDAKernel.supports_track_state_snapshot)
        self.assertFalse(TritonKDAKernel.supports_fused_chain_verify)
        self.assertFalse(TritonKDAKernel.supports_packed_decode)


if __name__ == "__main__":
    unittest.main()
