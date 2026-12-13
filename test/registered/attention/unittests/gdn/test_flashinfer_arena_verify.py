"""FlashInfer GDN verify that reads each committed state in place and writes
its per-step states into request scratch rows, both through one pool view of
the unified arena, must match today's batch-positional verify bit for bit:
same output, same per-step states, committed states untouched, nothing written
outside its rows."""

import itertools
import unittest

import torch

from sglang.srt.mem_cache.kv.decl import MHAGeometry
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import token_sub_pool

register_cuda_ci(est_time=180, stage="base-b", runner_config="1-gpu-large")

# Qwen3-Next at TP1.
H, HV, K, V = 16, 32, 128, 128
CONV_DIM = 2 * H * K + HV * V
ALLOCATED_STEPS = 8
MAX_BS = 256
SPARE = 16
LAYER = 1
# Committed states start past 2**31 elements of either state dtype.
ARENA_OFFSET_BYTES = 8 * 2**30 + 2**29
PATTERN = 0x5A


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


class _Arena:
    """An arena laid out as the unified pool lays it out, with temporal and
    scratch rows on the address granule: committed slots far into it and
    request rows after them, every band indexed from the arena's first byte."""

    def __init__(self, state_dtype):
        from sglang.srt.mem_cache.kv.decl import TensorPartDecl
        from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
        from sglang.srt.mem_cache.kv.layout.request import RequestSubPoolSpec
        from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
        from sglang.test.unified_allocator_fixtures import arena_of

        self.granule = ADDRESS_GRANULE_BYTES
        full = token_sub_pool(
            "full",
            "up",
            geometry=MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
            ),
            layer_num=1,
        )
        mamba = MambaSubPoolSpec(
            name="mamba",
            layer_num=2,
            grow_direction="down",
            conv_state_shapes=((CONV_DIM, 3),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(HV, V, K),
            temporal_dtype=state_dtype,
            address_granule=self.granule,
        )
        request = RequestSubPoolSpec(
            name="request",
            layer_num=2,
            grow_direction="float",
            parts=(
                TensorPartDecl(
                    name="ssm",
                    shape=(ALLOCATED_STEPS, HV, V, K),
                    dtype=state_dtype,
                    layer_ids=(0, 1),
                ),
                TensorPartDecl(
                    name="conv",
                    shape=(ALLOCATED_STEPS, 3, CONV_DIM),
                    dtype=torch.bfloat16,
                    layer_ids=(0, 1),
                ),
            ),
            # Laid out as the committed state, a whole number of granules
            # from the storage's first byte, as the storage plan places it.
            row_alignments=(("ssm", max(32, 16 * state_dtype.itemsize)),),
            offset_alignments=(("ssm", self.granule),),
            # A whole-state pitch, which the Triton verify kernel also needs.
            pitch_multiple=HV * V * K * state_dtype.itemsize,
        )
        self.slot_base = -(-ARENA_OFFSET_BYTES // mamba.entry_bytes())
        committed_end = (self.slot_base + MAX_BS + SPARE) * mamba.entry_bytes()
        self.row_base = -(-committed_end // request.entry_bytes())
        self.arena = arena_of(
            [full, mamba, request],
            total_bytes=(self.row_base + MAX_BS + SPARE) * request.entry_bytes(),
            device="cuda",
            enable_memory_saver=False,
        )
        self.sink_bytes = max(
            full.layout.entry_bytes, mamba.entry_bytes(), request.entry_bytes()
        )
        assert self.slot_base >= self.arena.first_entry("mamba")
        assert self.row_base >= self.arena.first_entry("request")
        _, self.temporal = mamba.views(self.arena)
        self.ssm = request.part_views(self.arena)["ssm"]
        assert self.ssm[LAYER].stride(0) > ALLOCATED_STEPS * HV * V * K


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
class TestFlashInferGDNArenaVerify(CustomTestCase):
    def setUp(self):
        from sglang.srt.runtime_context import reset_context
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()
        self.addCleanup(reset_context)

    def _check(self, kernel, arena, state_dtype, bs, T, prebuilt):
        from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
            arena_verify_indices,
        )

        d = _inputs(bs, T, state_dtype, seed=bs * 100 + T)
        live = d["cache_indices"] >= 0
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

        # Non-identity committed slots and scratch rows; a padded request keeps
        # slot -1 and runs on the row-0 sink.
        num_slots = d["ssm_states"].shape[0]
        arena_slots = (
            arena.slot_base + torch.randperm(MAX_BS + SPARE, device="cuda")[:num_slots]
        ).to(torch.int32)
        rows = (arena.row_base + torch.randperm(MAX_BS + SPARE, device="cuda")[:bs]).to(
            torch.int32
        )
        rows[~live] = 0
        cache_indices = torch.where(
            live, arena_slots[d["cache_indices"].clamp(min=0).long()], -1
        )
        raw = arena.arena.raw
        raw.fill_(PATTERN)
        temporal, ssm = arena.temporal, arena.ssm
        temporal[LAYER][arena_slots.long()] = d["ssm_states"]

        indices = arena_verify_indices(
            temporal, ssm, cache_indices, rows, T, arena.granule
        ).layer(LAYER)
        per_call = arena_verify_indices(
            temporal[LAYER].unsqueeze(0),
            ssm[LAYER].unsqueeze(0),
            cache_indices,
            rows,
            T,
            arena.granule,
        ).layer(0)
        self.assertTrue(torch.equal(indices.committed, per_call.committed))
        self.assertTrue(torch.equal(indices.scratch, per_call.scratch))

        out_arena = kernel.target_verify(
            **{**d, "ssm_states": temporal[LAYER], "cache_indices": cache_indices},
            intermediate_states_buffer=ssm[LAYER],
            intermediate_state_indices=rows,
            arena_scratch_rows=True,
            arena_indices=indices if prebuilt else None,
        )
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(temporal[LAYER][arena_slots.long()], d["ssm_states"])
        )
        tokens = live.repeat_interleave(T)
        got = ssm[LAYER][rows[live].long(), :T]
        self.assertTrue(torch.isfinite(got).all())
        if state_dtype == torch.float32 and bs * HV > 1024 and T <= 2:
            # FlashInfer tiles float32 MTP differently when it writes state
            # (get_mtp_config), so only the reduction order differs here.
            torch.testing.assert_close(
                out_arena[:, tokens], out_dense[:, tokens], rtol=0, atol=2e-4
            )
            torch.testing.assert_close(got, dense[live, :T], rtol=0, atol=1e-6)
        else:
            self.assertTrue(torch.equal(out_arena[:, tokens], out_dense[:, tokens]))
            self.assertTrue(torch.equal(got, dense[live, :T]))

        # Only steps [0, T) of the live rows (and the sink) are written: put
        # the pattern back there and over the committed states; nothing else
        # may differ from it.
        for row in rows[live].tolist():
            ssm[LAYER][row, :T].view(torch.uint8).fill_(PATTERN)
        for slot in arena_slots.tolist():
            temporal[LAYER][slot].view(torch.uint8).fill_(PATTERN)
        raw[: arena.sink_bytes].fill_(PATTERN)
        words = raw[: raw.numel() // 8 * 8].view(torch.int64)
        expected = int.from_bytes(bytes([PATTERN]) * 8, "little", signed=True)
        chunk = 2**27
        for begin in range(0, words.numel(), chunk):
            self.assertFalse(
                bool((words[begin : begin + chunk] != expected).any()),
                f"bytes written outside the verify rows near word {begin}",
            )

    def test_matches_batch_positional_verify(self):
        dtypes = [torch.float32]
        if _capability()[0] == 10:
            dtypes.append(torch.bfloat16)
        for state_dtype in dtypes:
            kernel = _kernel(state_dtype)
            arena = _Arena(state_dtype)
            for (bs, T), prebuilt in zip(
                itertools.product((1, 32, MAX_BS), (1, 2, 4, 8)),
                itertools.cycle((True, False)),
            ):
                if state_dtype == torch.float32 and bs == 1 and T == 1:
                    # FlashInfer's float32 MTP rejects B = T = 1 in either mode.
                    continue
                with self.subTest(state_dtype=state_dtype, bs=bs, T=T):
                    self._check(kernel, arena, state_dtype, bs, T, prebuilt)
            del arena
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
