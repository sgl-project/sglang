"""fused_replay_state_indices must be bit-identical to the unfused prep.

The unfused reference is the exact op sequence ``_replay_metadata`` used to
launch for the static hybrid pool:

    req_pool_indices[valid_bs:total_bs] = 0        # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]      # get_mamba_indices gather
    # identity v2p translate (static pool)
    mamba_indices[valid_bs:] = -1                  # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

The two paths must agree bit-for-bit, INCLUDING the side effect of zeroing the
padded rows of the static ``req_pool_indices`` replay buffer — captured kernels
gather with that buffer, so a non-zeroed padded row is a delayed illegal memory
access, not a visible diff. Both paths run on guard-padded buffers across a
bs x num_padding matrix (non-power-of-two sizes exercise the BS_UPPER masking):

1. the produced state indices are identical over the whole ``[0, total_bs)``
   range (padding sentinel rows included);
2. the ``req_pool_indices`` buffer ends up identical (padded rows zeroed);
3. neither buffer is written beyond ``total_bs`` (guard tails stay intact).
"""

import unittest

import torch

from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
    fused_replay_state_indices,
    unified_decode_state_indices,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

# Guard tail appended to every buffer; must stay untouched by both paths.
_GUARD = 8
_GUARD_SENTINEL = -7777
# Poison for the out buffer so unwritten cells inside [0, total_bs) are caught.
_OUT_POISON = -12345

_REQ_POOL_SIZE = 160
_MAMBA_POOL_SIZE = 4096


def _reference_chain(
    req_pool_indices: torch.Tensor,
    mapping: torch.Tensor,
    out_buf: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    v2p: torch.Tensor = None,
) -> None:
    """Replicates the _replay_metadata reference ops, in order, in place."""
    req_pool_indices[valid_bs:total_bs] = 0
    mamba_indices = mapping[req_pool_indices[:total_bs]]
    if v2p is not None:
        # Unified pool: virtual->physical slot translate, and it runs BEFORE
        # the padding sentinel -- captured kernels read physical ids.
        mamba_indices = v2p[mamba_indices].to(torch.int32)
    mamba_indices[valid_bs:] = -1
    out_buf[: len(mamba_indices)].copy_(mamba_indices)


def _make_requests(total_bs, gen):
    # Production dtypes: req_pool_indices int64 (static replay buffer),
    # req_index_to_mamba_index_mapping int32, state_indices_list int32.
    req_pool = torch.randint(
        0, _REQ_POOL_SIZE, (total_bs + _GUARD,), generator=gen, dtype=torch.int64
    )
    req_pool[total_bs:] = _GUARD_SENTINEL
    mapping = torch.randint(
        0, _MAMBA_POOL_SIZE, (_REQ_POOL_SIZE,), generator=gen, dtype=torch.int32
    )
    return req_pool, mapping


def _run_pair(
    req_ref, req_fused, out_ref, out_fused, mapping, valid_bs, total_bs, **options
):
    _reference_chain(
        req_pool_indices=req_ref,
        mapping=mapping,
        out_buf=out_ref,
        valid_bs=valid_bs,
        total_bs=total_bs,
        **options,
    )
    return fused_replay_state_indices(
        req_pool_indices=req_fused,
        mamba_index_mapping=mapping,
        out_state_indices=out_fused,
        valid_bs=valid_bs,
        total_bs=total_bs,
        **options,
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA (triton kernel)")
class TestUnifiedDecodeGraph(CustomTestCase):
    def test_live_tables_and_padding(self):
        req = torch.tensor([1, 2, 3, 4, 5], device="cuda")
        mapping = torch.arange(6, device="cuda", dtype=torch.int32)
        v2p = torch.arange(6, device="cuda") + 10
        v2p[0] = 0
        track = torch.tensor([3, 4, 1, -1, 99], device="cuda")
        out = torch.empty_like(mapping[:5])
        dest = torch.empty_like(req)
        starts = torch.empty_like(mapping)

        def prepare():
            unified_decode_state_indices(
                req_pool_indices=req,
                mamba_index_mapping=mapping,
                v2p=v2p,
                track_indices=track,
                out_state_indices=out,
                out_track_indices=dest,
                query_start_loc=starts,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            prepare()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare()
        graph.replay()
        self.assertEqual(out.tolist(), [11, 12, 13, 14, 15])
        self.assertEqual(dest.tolist(), [13, 14, 11, -1, -1])
        self.assertEqual(starts.tolist(), [0, 1, 2, 3, 4, 5])
        req[2:].zero_()
        mapping[1] = 3
        v2p[3] = 27
        v2p[4] = -1
        graph.replay()
        self.assertEqual(out.tolist(), [27, 12, -1, -1, -1])
        # The checkpoint scatter must skip the freed destination. Match
        # the live state table gather, including its negative sentinel.
        torch.testing.assert_close(dest[:2], v2p[track[:2]])
        self.assertEqual(dest.tolist(), [27, -1, 0, 0, 0])
        self.assertEqual(starts.tolist(), [0, 1, 2, 2, 2, 2])
        self.assertEqual(track.tolist(), [3, 4, 1, -1, 99])
        req.zero_()
        graph.replay()
        self.assertEqual(out.tolist(), [-1] * 5)
        self.assertEqual(starts.tolist(), [0] * 6)
        unified_decode_state_indices(
            req_pool_indices=req,
            mamba_index_mapping=mapping,
            v2p=v2p,
            track_indices=None,
            out_state_indices=out,
            out_track_indices=None,
            query_start_loc=starts,
        )
        self.assertEqual(out.tolist(), [-1] * 5)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA (triton kernel)")
class TestFusedReplayStateIndices(CustomTestCase):
    def _run_case(self, total_bs: int, num_padding: int, seed: int) -> None:
        device = torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        valid_bs = total_bs - num_padding

        req_pool, mapping = _make_requests(total_bs, gen)
        out = torch.full((total_bs + _GUARD,), _OUT_POISON, dtype=torch.int32)

        req_pool_ref = req_pool.to(device)
        req_pool_fused = req_pool.to(device)
        mapping_dev = mapping.to(device)
        out_ref = out.to(device)
        out_fused = out.to(device)

        returned = _run_pair(
            req_pool_ref,
            req_pool_fused,
            out_ref,
            out_fused,
            mapping_dev,
            valid_bs,
            total_bs,
        )
        torch.cuda.synchronize()

        case = f"{total_bs=} {num_padding=} {seed=}"
        # 1. state indices bit-identical over [0, total_bs), sentinels included
        self.assertTrue(
            torch.equal(out_ref[:total_bs], out_fused[:total_bs]),
            f"state indices mismatch ({case}):\n"
            f"  ref   {out_ref[:total_bs].tolist()}\n"
            f"  fused {out_fused[:total_bs].tolist()}",
        )
        # The returned view is what _replay_metadata forwards downstream.
        self.assertTrue(
            torch.equal(returned, out_fused[:total_bs]),
            f"returned view is not the filled buffer ({case})",
        )
        # 2. req_pool_indices side effect bit-identical (padded rows zeroed)
        self.assertTrue(
            torch.equal(req_pool_ref[:total_bs], req_pool_fused[:total_bs]),
            f"req_pool_indices mismatch ({case}):\n"
            f"  ref   {req_pool_ref[:total_bs].tolist()}\n"
            f"  fused {req_pool_fused[:total_bs].tolist()}",
        )
        # Explicit re-statement of the contract, independent of the reference:
        self.assertTrue(
            (req_pool_fused[valid_bs:total_bs] == 0).all(),
            f"padded req_pool_indices rows not zeroed ({case})",
        )
        self.assertTrue(
            (out_fused[valid_bs:total_bs] == -1).all(),
            f"padding sentinel rows not -1 ({case})",
        )
        self.assertFalse(
            (out_fused[:total_bs] == _OUT_POISON).any(),
            f"unwritten cells inside [0, total_bs) ({case})",
        )
        # 3. no out-of-range writes past total_bs (BS_UPPER > total_bs masking)
        for name, buf in (("req_pool", req_pool_fused), ("out", out_fused)):
            expected = _GUARD_SENTINEL if name == "req_pool" else _OUT_POISON
            self.assertTrue(
                (buf[total_bs:] == expected).all(),
                f"{name} guard tail clobbered ({case}): {buf[total_bs:].tolist()}",
            )

    def _run_v2p_case(self, total_bs: int, num_padding: int, seed: int) -> None:
        """Same equivalence, with the unified pool's virtual slot ids.

        The mapping yields VIRTUAL slots there and the kernel folds the v2p
        gather in, so the two must still agree element for element.
        """
        device = torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
        valid_bs = total_bs - num_padding

        req_pool, mapping = _make_requests(total_bs, gen)
        # Scrambled table with a tombstone, so a skipped gather cannot pass.
        v2p = torch.randperm(_MAMBA_POOL_SIZE + 1, generator=gen).to(torch.int64)
        v2p[7] = -1
        out = torch.full((total_bs + _GUARD,), _OUT_POISON, dtype=torch.int32)

        req_ref, req_fused = req_pool.clone().to(device), req_pool.clone().to(device)
        out_ref, out_fused = out.clone().to(device), out.clone().to(device)
        mapping_d, v2p_d = mapping.to(device), v2p.to(device)

        returned = _run_pair(
            req_ref,
            req_fused,
            out_ref,
            out_fused,
            mapping_d,
            valid_bs,
            total_bs,
            v2p=v2p_d,
        )
        case = f"v2p {total_bs=} {num_padding=} {seed=}"
        self.assertTrue(
            torch.equal(out_ref[:total_bs], out_fused[:total_bs]),
            f"state indices mismatch ({case}):\n"
            f"  ref   {out_ref[:total_bs].tolist()}\n"
            f"  fused {out_fused[:total_bs].tolist()}",
        )
        self.assertTrue(torch.equal(returned, out_fused[:total_bs]), case)
        self.assertTrue(
            torch.equal(req_pool_ref_tail := req_ref[total_bs:], req_fused[total_bs:]),
            f"guard tail diverged ({case}): {req_pool_ref_tail.tolist()}",
        )
        self.assertTrue(
            (out_fused[total_bs:] == _OUT_POISON).all(),
            f"out guard tail clobbered ({case})",
        )

    def _run_matrix(self, run_case, sizes, seeds):
        for total_bs in sizes:
            paddings = sorted({0, 1, total_bs // 2, total_bs - 1, total_bs})
            for num_padding in paddings:
                for seed in seeds:
                    with self.subTest(
                        total_bs=total_bs, num_padding=num_padding, seed=seed
                    ):
                        run_case(total_bs=total_bs, num_padding=num_padding, seed=seed)

    def test_v2p_matrix(self):
        self._run_matrix(self._run_v2p_case, (1, 7, 32, 33, 63, 64, 65, 129), (0, 1))

    def test_matrix(self):
        # Non-power-of-two sizes (7, 33) exercise the BS_UPPER in_range mask;
        # num_padding also covers fully padded batches and both sides of the 64-row floor.
        self._run_matrix(self._run_case, (1, 2, 7, 32, 33, 63, 64, 65, 129), (0, 1, 2))

    def test_shared_mamba_slots(self):
        # Multiple requests mapping to the same mamba slot (mapping is not
        # injective in general) must gather identically on both paths.
        mapping_const = torch.full((_REQ_POOL_SIZE,), 3, dtype=torch.int32)
        device = torch.device("cuda")
        total_bs, num_padding = 7, 2
        valid_bs = total_bs - num_padding
        req_pool = torch.arange(total_bs + _GUARD, dtype=torch.int64)
        out = torch.full((total_bs + _GUARD,), _OUT_POISON, dtype=torch.int32)

        req_ref, req_fused = req_pool.to(device), req_pool.to(device)
        out_ref, out_fused = out.to(device), out.to(device)
        mapping_dev = mapping_const.to(device)

        _run_pair(
            req_ref, req_fused, out_ref, out_fused, mapping_dev, valid_bs, total_bs
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_ref, out_fused))
        self.assertTrue(torch.equal(req_ref, req_fused))


if __name__ == "__main__":
    unittest.main()
