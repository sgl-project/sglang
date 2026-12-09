"""FlashInfer GDN verify writing its per-step states into a request-entry
scratch at arbitrary rows must match today's batch-positional verify bit for
bit: same output, same per-step states, nothing written outside its rows."""

import itertools
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-large")

# Qwen3-Next at TP1.
H, HV, K, V = 16, 32, 128, 128
ALLOCATED_STEPS = 8


def _capability():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


def _kernel(state_dtype):
    from flashinfer.gdn_decode import gated_delta_rule_mtp

    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
        FlashInferGDNKernel,
    )

    kernel = FlashInferGDNKernel()
    if state_dtype == torch.float32:
        # The float32-state entry SM90 runs; SM100 routes verify to the BF16
        # one, which this exercises on SM100 hardware as well.
        kernel._mtp_fn = gated_delta_rule_mtp
    return kernel


def _scratch(units, state_dtype):
    from sglang.srt.mem_cache.kv.decl import TensorPartDecl
    from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout

    state_bytes = HV * V * K * state_dtype.itemsize
    layout = TensorEntryLayout(
        (
            TensorPartDecl(
                name="ssm",
                shape=(ALLOCATED_STEPS, HV, V, K),
                dtype=state_dtype,
                layer_ids=(0, 1),
            ),
            TensorPartDecl(
                name="conv",
                shape=(ALLOCATED_STEPS, 3, 2 * H * K + HV * V),
                dtype=torch.bfloat16,
                layer_ids=(0, 1),
            ),
        ),
        row_alignments={"ssm": 32},
        pitch_multiple=state_bytes,
    )
    raw = torch.randint(
        0, 256, (units * layout.entry_bytes,), dtype=torch.uint8, device="cuda"
    )
    scratch = layout.views(raw, units)["ssm"][1]
    assert scratch.stride(0) > ALLOCATED_STEPS * HV * V * K
    return raw, scratch


def _inputs(bs, T, state_dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    slots = bs + 9
    ssm_states = randn(slots, HV, V, K, dtype=state_dtype, scale=0.1)
    cache_indices = (torch.randperm(slots - 1, generator=g, device="cuda")[:bs] + 1).to(
        torch.int32
    )
    # A quarter of a larger batch is graph padding.
    num_pad = bs // 4
    if num_pad:
        cache_indices[-num_pad:] = -1
    return dict(
        A_log=randn(HV, dtype=torch.float32, scale=0.5),
        dt_bias=randn(HV, scale=0.5),
        q=randn(1, bs * T, H, K),
        k=randn(1, bs * T, H, K),
        v=randn(1, bs * T, HV, V),
        a=randn(bs * T, HV),
        b=randn(bs * T, HV),
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        query_start_loc=torch.arange(
            0, bs * T + 1, T, dtype=torch.int32, device="cuda"
        ),
        cache_steps=T,
        retrieve_parent_token=None,
    )


@unittest.skipUnless(
    _capability() is not None and _capability()[0] in (9, 10),
    "FlashInfer GDN verify runs on SM90 and SM100",
)
class TestFlashInferGDNFlatScratch(CustomTestCase):
    def _check(self, state_dtype, bs, T):
        kernel = _kernel(state_dtype)
        d = _inputs(bs, T, state_dtype, seed=bs * 100 + T)
        live = d["cache_indices"] >= 0
        units = bs + 5
        rows = (torch.randperm(units - 1, device="cuda")[:bs] + 1).to(torch.int32)
        rows[~live] = 0  # padded rows run on the row-0 sink

        ssm_before = d["ssm_states"].clone()
        dense = torch.zeros(
            bs, ALLOCATED_STEPS, HV, V, K, dtype=state_dtype, device="cuda"
        )
        out_dense = kernel.target_verify(
            **d,
            intermediate_states_buffer=dense,
            intermediate_state_indices=torch.arange(
                bs, dtype=torch.int32, device="cuda"
            ),
        )
        self.assertTrue(torch.equal(d["ssm_states"], ssm_before))

        raw, scratch = _scratch(units, state_dtype)
        raw_before = raw.clone()
        out_flat = kernel.target_verify(
            **d,
            intermediate_states_buffer=scratch,
            intermediate_state_indices=rows,
            flat_scratch_rows=True,
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(d["ssm_states"], ssm_before))
        tokens = live.repeat_interleave(T)
        got = scratch[rows[live].long(), :T]
        self.assertTrue(torch.isfinite(got).all())
        if state_dtype == torch.float32 and bs * HV > 1024 and T <= 2:
            # FlashInfer tiles float32 MTP differently when it writes state
            # (get_mtp_config), so only the reduction order differs here.
            torch.testing.assert_close(
                out_flat[:, tokens], out_dense[:, tokens], rtol=0, atol=2e-4
            )
            torch.testing.assert_close(got, dense[live, :T], rtol=0, atol=1e-6)
        else:
            self.assertTrue(torch.equal(out_flat[:, tokens], out_dense[:, tokens]))
            self.assertTrue(torch.equal(got, dense[live, :T]))
        # Only steps [0, T) of the live rows and of the sink are written.
        after, before = raw.view(units, -1), raw_before.view(units, -1)
        begin = scratch.storage_offset() * scratch.element_size()
        end = begin + T * HV * V * K * scratch.element_size()
        written = set(rows.tolist())
        for unit in range(units):
            if unit in written:
                self.assertTrue(torch.equal(after[unit, :begin], before[unit, :begin]))
                self.assertTrue(torch.equal(after[unit, end:], before[unit, end:]))
            else:
                self.assertTrue(torch.equal(after[unit], before[unit]))

    def test_matches_batch_positional_verify(self):
        dtypes = [torch.float32]
        if _capability()[0] == 10:
            dtypes.append(torch.bfloat16)
        for state_dtype, bs, T in itertools.product(dtypes, (1, 32, 256), (1, 2, 4, 8)):
            if state_dtype == torch.float32 and bs == 1 and T == 1:
                # FlashInfer's float32 MTP rejects B = T = 1 in either mode.
                continue
            with self.subTest(state_dtype=state_dtype, bs=bs, T=T):
                self._check(state_dtype, bs, T)


if __name__ == "__main__":
    unittest.main()
