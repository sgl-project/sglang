"""Check Triton GDN target verification against sequential packed decode."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")


def _dispatcher(batch_invariant, **config):
    triton = LinearAttnKernelBackend.TRITON
    backend = SimpleNamespace(
        _model_runner=SimpleNamespace(
            model_config=SimpleNamespace(hf_config=SimpleNamespace(**config))
        ),
        state_pool=SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.empty(0))
        ),
    )
    with patch.object(
        gdn_backend, "is_batch_invariant_mode_enabled", return_value=batch_invariant
    ):
        return gdn_backend.GDNAttnBackend._create_kernel_dispatcher(
            backend, LinearAttnBackends(decode=triton, prefill=triton, verify=triton)
        )


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "CUDA only")
class TestGDNVerifyBeta(unittest.TestCase):
    def test_default_and_model_overrides(self):
        self.assertEqual(_dispatcher(False).verify_kernel._recurrent_kwargs, {})
        opted_out = _dispatcher(True, gdn_round_beta_to_input_dtype=False)
        self.assertEqual(opted_out.verify_kernel._recurrent_kwargs, {})
        opted_in = _dispatcher(False, gdn_round_beta_to_input_dtype=True)
        self.assertTrue(
            opted_in.verify_kernel._recurrent_kwargs["round_beta_to_input_dtype"]
        )

    def test_batch_invariant_verify_matches_packed_decode(self):
        dispatcher = _dispatcher(True)
        steps, h, hv, dim = 16, 4, 8, 128
        gen = torch.Generator(device="cuda").manual_seed(42)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen)

        q = rand(1, steps, h, dim).bfloat16()
        k = rand(1, steps, h, dim).bfloat16()
        v = rand(1, steps, hv, dim).bfloat16()
        a, b = rand(steps, hv).bfloat16(), rand(steps, hv).bfloat16()
        params = dict(A_log=rand(hv), dt_bias=rand(hv))
        state = rand(1, hv, dim, dim) * 0.1
        initial = state.clone()
        slot = torch.zeros(1, device="cuda", dtype=torch.int32)
        snapshots = state.new_empty(1, steps, hv, dim, dim)
        verified = dispatcher.verify_kernel.target_verify(
            **params,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=state,
            cache_indices=slot,
            query_start_loc=torch.tensor([0, steps], device="cuda", dtype=torch.int32),
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=slot,
            cache_steps=steps,
            retrieve_parent_token=None,
        )
        self.assertTrue(torch.equal(state, initial))
        packed = torch.cat([x.reshape(steps, -1) for x in (q, k, v)], dim=1)
        for i in range(steps):
            out = dispatcher.decode_kernel.packed_decode(
                packed[i : i + 1],
                a[i : i + 1],
                b[i : i + 1],
                **params,
                scale=dim**-0.5,
                ssm_states=state,
                cache_indices=slot,
                num_v_heads=hv,
                head_v_dim=dim,
            )
            with self.subTest(step=i):
                torch.testing.assert_close(verified[:, i : i + 1], out, rtol=0, atol=0)
                torch.testing.assert_close(snapshots[:, i], state, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
