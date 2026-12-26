"""Lossless GDN tuple verify.

Target-verify keeps each draft step's (u, k, g) tuple instead of a full
[HV, V, K] state snapshot, and the commit replays the accepted prefix. Every
check here is exact (``torch.equal``) against the snapshot verify, driven
through the real pools, the real verify kernel and the real commit entry point
``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify``.
"""

import types
import unittest

import torch

from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention import hybrid_linear_attn_backend as hlab
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.memory_pool import (
    MambaPool,
    get_tensor_size_bytes,
    spec_intermediate_bytes_per_req,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-large-amd")
register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda"
NUM_LAYERS = 2
K = V = 128
CONV_KERNEL = 4
MAMBA_SLOTS = 12
# Five verify rows: per-row mamba slots and mamba-track destination slots.
SLOTS = [3, 0, 7, 5, 9]
TRACK_SLOTS = [10, 11, 1, 2, 4]
N = len(SLOTS)
ALL_ROWS = list(range(N))
# (k-heads, v-heads) per TP rank: Qwen3.6-35B-A3B at TP=1, and the shape that
# selects the gfx950-specific verify launch config on ROCm (one tile for a
# single request, another for a batch).
HEADS = [(16, 32), (4, 16)]


def _params(h, hv, ssm_dtype):
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=hv * V,
        n_groups=h,
        num_heads=hv,
        head_dim=V,
        state_size=K,
        conv_kernel=CONV_KERNEL,
    )
    return Mamba2CacheParams(
        shape=shape,
        layers=list(range(NUM_LAYERS)),
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=ssm_dtype),
    )


def _pool(lossless, d, h, hv, ssm_dtype, spec_slots=N, topk=1):
    return MambaPool(
        size=MAMBA_SLOTS,
        spec_state_size=spec_slots,
        cache_params=_params(h, hv, ssm_dtype),
        mamba_layer_ids=list(range(NUM_LAYERS)),
        device=DEVICE,
        speculative_num_draft_tokens=d,
        speculative_eagle_topk=topk,
        enable_linear_lossless_verify=lossless,
    )


def _fill(pools, seed):
    """Give every pool the same persistent state and conv windows."""
    for pool in pools:
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        cache = pool.mamba_cache

        def rand_like(t, scale=1.0):
            return (torch.randn(t.shape, generator=gen, device=DEVICE) * scale).to(
                t.dtype
            )

        cache.temporal.copy_(rand_like(cache.temporal, 0.1))
        for conv in cache.conv:
            conv.copy_(rand_like(conv))
        for phys in pool._intermediate_conv_window_phys:
            phys.copy_(rand_like(phys))


def _inputs(d, h, hv, seed, n=N):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t = n * d

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE)

    return [
        dict(
            q=rand(1, t, h, K).bfloat16(),
            k=rand(1, t, h, K).bfloat16(),
            v=rand(1, t, hv, V).bfloat16(),
            a=rand(t, hv).bfloat16(),
            b=rand(t, hv).bfloat16(),
            A_log=rand(hv).abs().log(),
            dt_bias=rand(hv),
        )
        for _ in range(NUM_LAYERS)
    ]


def _verify(pool, inputs, d, rows, sel=ALL_ROWS):
    """GDNAttnBackend.forward_extend's target-verify call, for every layer, on
    the verify rows ``sel``."""
    slots = torch.tensor([SLOTS[i] for i in sel], dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, len(sel) * d + 1, d, dtype=torch.int32, device=DEVICE)
    outs = []
    for layer, x in enumerate(inputs):
        lc = pool.mamba_cache.at_layer_idx(layer)
        lossless = lc.intermediate_ssm_u is not None
        outs.append(
            fused_sigmoid_gating_delta_rule_update(
                **x,
                initial_state_source=lc.temporal,
                initial_state_indices=slots,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                disable_state_update=True,
                intermediate_states_buffer=None if lossless else lc.intermediate_ssm,
                intermediate_state_indices=rows,
                cache_steps=d,
                u_states_buffer=lc.intermediate_ssm_u,
                k_states_buffer=lc.intermediate_ssm_k,
                g_states_buffer=lc.intermediate_ssm_g,
            )
        )
    return outs


def _commit(pool, last, track_idx, track_steps, req_pool_indices=None, sel=ALL_ROWS):
    """Drive the real commit hook with a minimal stand-in for the backend."""
    slots = torch.tensor([SLOTS[i] for i in sel], dtype=torch.int64, device=DEVICE)
    state_pool = types.SimpleNamespace(
        get_speculative_mamba2_params_all_layers=lambda: pool.mamba_cache,
        replayssm_is_kda=False,
        replayssm_is_mamba2=False,
        verify_scratch_by_request_unit=False,
    )
    # No PLE side-state parts are bound.
    layer_router = types.SimpleNamespace(part_view=lambda part: None)
    linear = types.SimpleNamespace(
        state_pool=state_pool,
        token_to_kv_pool=types.SimpleNamespace(layer_router=layer_router),
        accept_count=None,
        verify_intermediate_state_indices=torch.arange(
            N + 1, dtype=torch.int32, device=DEVICE
        ),
    )
    # The real backend resolves the raw-index switch in __init__; off is main's cast path.
    backend = types.SimpleNamespace(
        linear_attn_backend=linear, conv_scatter_raw_indices=False
    )
    backend._update_ple_state_after_mtp_verify = lambda *a: (
        hlab.HybridLinearAttnBackend._update_ple_state_after_mtp_verify(backend, *a)
    )
    hlab.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
        backend,
        last_correct_step_indices=last,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_steps,
        model=None,
        req_pool_indices=req_pool_indices,
        # The slots the verify forward resolved; track_idx is already physical.
        state_slots=ForwardStateSlots(slots, track_idx),
    )


def _accept_pattern(d, sel=ALL_ROWS):
    """Every accepted length (none, one, half, all) plus track crossings, for
    the verify rows ``sel``."""
    last = torch.tensor(
        [0, d - 1, min(1, d - 1), d // 2, -1], dtype=torch.int64, device=DEVICE
    )
    track = torch.tensor(
        [0, max(d - 2, 0), min(1, d - 1), -1, -1], dtype=torch.int64, device=DEVICE
    )
    track = torch.minimum(track, last)
    track_idx = torch.tensor(TRACK_SLOTS, dtype=torch.int64, device=DEVICE)
    return last[sel], track[sel], track_idx[sel]


class TestGdnLosslessVerify(CustomTestCase):
    def _run_pair(self, d, h, hv, ssm_dtype, seed, pp_rows=False, sel=ALL_ROWS):
        spec_slots = 8 if pp_rows else N
        stock = _pool(False, d, h, hv, ssm_dtype, spec_slots)
        lossless = _pool(True, d, h, hv, ssm_dtype, spec_slots)
        _fill([stock, lossless], seed)
        before = lossless.mamba_cache.temporal.clone()
        inputs = _inputs(d, h, hv, seed + 1, n=len(sel))
        if pp_rows:
            req_rows = torch.tensor([4, 1, 6, 0, 2], device=DEVICE)[sel]
            rows = req_rows.to(torch.int32)
        else:
            req_rows = None
            rows = torch.arange(N + 1, dtype=torch.int32, device=DEVICE)
        outs_stock = _verify(stock, inputs, d, rows, sel)
        outs_lossless = _verify(lossless, inputs, d, rows, sel)
        last, track, track_idx = _accept_pattern(d, sel)
        _commit(stock, last, track_idx, track, req_rows, sel)
        _commit(lossless, last, track_idx, track, req_rows, sel)
        torch.cuda.synchronize()
        return stock, lossless, outs_stock, outs_lossless, before, last, track_idx

    def _assert_identical(self, stock, lossless, outs_stock, outs_lossless):
        for a, b in zip(outs_stock, outs_lossless):
            self.assertTrue(torch.equal(a, b), "verify output differs")
        s, t = stock.mamba_cache, lossless.mamba_cache
        diff = (s.temporal.float() - t.temporal.float()).abs().max().item()
        self.assertTrue(torch.equal(s.temporal, t.temporal), f"max|d|={diff}")
        for a, b in zip(s.conv, t.conv):
            self.assertTrue(torch.equal(a, b), "conv state differs")

    def test_scratch_bytes_match_allocation(self):
        for lossless in (False, True):
            for d in (2, 4, 8):
                with self.subTest(lossless=lossless, d=d):
                    pool = _pool(lossless, d, 16, 32, torch.float32)
                    c = pool.mamba_cache
                    ssm = (
                        [
                            c.intermediate_ssm_u,
                            c.intermediate_ssm_k,
                            c.intermediate_ssm_g,
                        ]
                        if lossless
                        else [c.intermediate_ssm]
                    )
                    real = get_tensor_size_bytes(ssm) + get_tensor_size_bytes(
                        pool._intermediate_conv_window_phys
                    )
                    per_req = spec_intermediate_bytes_per_req(
                        _params(16, 32, torch.float32),
                        d,
                        speculative_eagle_topk=1,
                        enable_linear_lossless_verify=lossless,
                    )
                    self.assertEqual(per_req * (N + 1), real)
                    self.assertEqual(c.intermediate_ssm is None, lossless)

    def test_k_tuple_cache_uses_hk_heads(self):
        for h, hv in HEADS:
            with self.subTest(h=h, hv=hv):
                pool = _pool(True, 8, h, hv, torch.bfloat16)
                c = pool.mamba_cache
                self.assertEqual(c.intermediate_ssm_u.shape[3], hv)
                self.assertEqual(c.intermediate_ssm_k.shape[3], h)
                self.assertEqual(c.intermediate_ssm_g.shape[3], hv)

    def test_forward_extend_target_verify_4d_layer_slice_hk_lt_hv(self):
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        d = 8
        for h, hv in HEADS:
            with self.subTest(h=h, hv=hv):
                pool = _pool(True, d, h, hv, torch.bfloat16)
                _fill([pool], 21 + h)
                captured = []
                triton_verify = TritonGDNKernel()

                def _fake_verify_conv_update(mixed_qkv_reshaped, *args, **kwargs):
                    return mixed_qkv_reshaped

                def _fake_target_verify(**kw):
                    captured.append(kw)
                    return torch.zeros(
                        1, N * d, hv, V, dtype=torch.bfloat16, device=DEVICE
                    )

                backend = types.SimpleNamespace(
                    prefill_graph_metadata=None,
                    mis_metadata=None,
                    requires_contiguous_prefill_state=False,
                    _lossless_kernel_checked=False,
                    state_layer_cache=lambda lid: pool.mamba_cache.at_layer_idx(lid),
                    state_pool=pool,
                    req_to_token_pool=types.SimpleNamespace(size=MAMBA_SLOTS),
                    verify_intermediate_state_indices=torch.arange(
                        N + 1, dtype=torch.int32, device=DEVICE
                    ),
                    forward_metadata=types.SimpleNamespace(
                        query_start_loc=torch.arange(
                            0, N * d + 1, d, dtype=torch.int32, device=DEVICE
                        ),
                        mamba_cache_indices=torch.tensor(
                            SLOTS, dtype=torch.int32, device=DEVICE
                        ),
                        retrieve_next_token=None,
                        retrieve_next_sibling=None,
                        retrieve_parent_token=None,
                        verify_scratch_rows=None,
                    ),
                    _split_eager_qkv=lambda lyr, mqkv: (
                        mqkv[..., : h * K].view(1, N * d, h, K),
                        mqkv[..., h * K : 2 * h * K].view(1, N * d, h, K),
                        mqkv[..., 2 * h * K :].view(1, N * d, hv, V),
                    ),
                    _arena_verify_indices=lambda *a, **kw: None,
                    kernel_dispatcher=types.SimpleNamespace(
                        verify_kernel=triton_verify,
                        verify_conv_update=_fake_verify_conv_update,
                        target_verify=_fake_target_verify,
                    ),
                )
                backend._assert_lossless_verify_kernel = (
                    lambda: GDNAttnBackend._assert_lossless_verify_kernel(backend)
                )

                layer = types.SimpleNamespace(
                    layer_id=0,
                    conv_weights=None,
                    bias=None,
                    activation="silu",
                    A_log=torch.zeros(hv, dtype=torch.float32, device=DEVICE),
                    dt_bias=torch.zeros(hv, dtype=torch.float32, device=DEVICE),
                    num_v_heads=hv,
                    head_v_dim=V,
                )
                forward_batch = types.SimpleNamespace(
                    forward_mode=types.SimpleNamespace(is_target_verify=lambda: True),
                    req_pool_indices=torch.arange(N, dtype=torch.int32, device=DEVICE),
                    spec_info=types.SimpleNamespace(draft_token_num=d),
                )
                mixed_qkv = torch.zeros(
                    N * d, 2 * h * K + hv * V, dtype=torch.bfloat16, device=DEVICE
                )
                a = torch.zeros(N * d, hv, dtype=torch.bfloat16, device=DEVICE)
                b = torch.zeros(N * d, hv, dtype=torch.bfloat16, device=DEVICE)

                out = GDNAttnBackend.forward_extend(
                    backend, layer, forward_batch, mixed_qkv, a, b
                )
                self.assertEqual(out.shape, (1, N * d, hv, V))
                self.assertEqual(len(captured), 1)
                self.assertEqual(
                    tuple(captured[0]["u_states_buffer"].shape), (N + 1, d, hv, V)
                )
                self.assertEqual(
                    tuple(captured[0]["k_states_buffer"].shape), (N + 1, d, h, K)
                )

    def test_bit_exact_against_snapshot_verify(self):
        for h, hv in HEADS:
            for d in (2, 3, 4, 8, 16):
                with self.subTest(h=h, hv=hv, d=d):
                    stock, lossless, outs_s, outs_l, before, last, track_idx = (
                        self._run_pair(d, h, hv, torch.float32, seed=10 * d + h)
                    )
                    self._assert_identical(stock, lossless, outs_s, outs_l)
                    # Rows with nothing accepted or tracked keep their state.
                    touched = torch.zeros(
                        MAMBA_SLOTS + 1, dtype=torch.bool, device=DEVICE
                    )
                    slots = torch.tensor(SLOTS, device=DEVICE)
                    touched[slots[last >= 0]] = True
                    touched[track_idx[:3]] = True
                    t = lossless.mamba_cache.temporal
                    self.assertTrue(torch.equal(t[:, ~touched], before[:, ~touched]))

    def test_bit_exact_single_request(self):
        # A batch of one picks its own verify launch config on gfx950, so run
        # every accept pattern as its own batch.
        for h, hv in HEADS:
            for d in (2, 4, 8):
                for row in ALL_ROWS:
                    with self.subTest(h=h, hv=hv, d=d, row=row):
                        stock, lossless, outs_s, outs_l, *_ = self._run_pair(
                            d, h, hv, torch.float32, seed=10 * d + h + row, sel=[row]
                        )
                        self._assert_identical(stock, lossless, outs_s, outs_l)

    def test_bf16_state_pool(self):
        # The tuples stay fp32, so a bf16 pool commits bf16(h_t) like the
        # snapshot verify does.
        for d in (4, 8):
            with self.subTest(d=d):
                stock, lossless, outs_s, outs_l, *_ = self._run_pair(
                    d, 16, 32, torch.bfloat16, seed=d
                )
                self.assertEqual(
                    lossless.mamba_cache.intermediate_ssm_u.dtype, torch.float32
                )
                self._assert_identical(stock, lossless, outs_s, outs_l)

    def test_pp_stable_request_rows(self):
        # SGLANG_ENABLE_PP_SPEC keys verify rows by req_pool_indices; the
        # commit then replays the tuples from those rows.
        with envs.SGLANG_ENABLE_PP_SPEC.override(True):
            stock, lossless, outs_s, outs_l, *_ = self._run_pair(
                4, 16, 32, torch.float32, seed=7, pp_rows=True
            )
        self._assert_identical(stock, lossless, outs_s, outs_l)

    def test_track_replay_reads_pre_verify_state(self):
        # Replaying the accepted step in place first and the track step second
        # (the order a naive port uses) stores a wrong prefix-cache state.
        d = 4
        stock, _, _, _, before, last, track_idx = self._run_pair(
            d, 16, 32, torch.float32, seed=3
        )
        pool = _pool(True, d, 16, 32, torch.float32)
        _fill([pool], 3)
        _verify(
            pool,
            _inputs(d, 16, 32, 4),
            d,
            torch.arange(N + 1, dtype=torch.int32, device=DEVICE),
        )
        c = pool.mamba_cache
        slots = torch.tensor(SLOTS, device=DEVICE)
        rows = torch.arange(N, device=DEVICE)
        _, track, _ = _accept_pattern(d)
        hlab._reconstruct_ssm_from_tuples(
            c.temporal,
            c.intermediate_ssm_u,
            c.intermediate_ssm_k,
            c.intermediate_ssm_g,
            slots,
            rows,
            last,
        )
        hlab._reconstruct_ssm_from_tuples(
            c.temporal,
            c.intermediate_ssm_u,
            c.intermediate_ssm_k,
            c.intermediate_ssm_g,
            slots,
            rows,
            track,
            dest_indices=track_idx,
        )
        tracked = track_idx[track >= 0]
        self.assertFalse(
            torch.equal(c.temporal[:, tracked], stock.mamba_cache.temporal[:, tracked])
        )

    def test_out_of_range_rows_are_skipped(self):
        pool = _pool(True, 4, 16, 32, torch.float32)
        _fill([pool], 5)
        c = pool.mamba_cache
        snap = c.temporal.clone()
        cache_rows = c.intermediate_ssm_u.shape[1]
        hlab._reconstruct_ssm_from_tuples(
            c.temporal,
            c.intermediate_ssm_u,
            c.intermediate_ssm_k,
            c.intermediate_ssm_g,
            torch.tensor([-1, 0, 3, MAMBA_SLOTS + 1], device=DEVICE),
            torch.tensor([0, 1, cache_rows, 3], device=DEVICE),
            torch.zeros(4, dtype=torch.int64, device=DEVICE),
            dest_indices=torch.tensor([2, -1, MAMBA_SLOTS + 1, 2], device=DEVICE),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(c.temporal, snap))

    @unittest.skipIf(torch.version.hip is not None, "inline PTX is CUDA-only")
    def test_ptx_and_portable_replay_agree(self):
        d = 8
        stock, _, _, _, before, last, _ = self._run_pair(
            d, 16, 32, torch.float32, seed=11
        )
        for use_ptx in (True, False):
            with self.subTest(use_ptx=use_ptx):
                pool = _pool(True, d, 16, 32, torch.float32)
                _fill([pool], 11)
                _verify(
                    pool,
                    _inputs(d, 16, 32, 12),
                    d,
                    torch.arange(N + 1, dtype=torch.int32, device=DEVICE),
                )
                c = pool.mamba_cache
                slots = torch.tensor(SLOTS, device=DEVICE)
                hlab._reconstruct_ssm_from_tuples(
                    c.temporal,
                    c.intermediate_ssm_u,
                    c.intermediate_ssm_k,
                    c.intermediate_ssm_g,
                    slots,
                    torch.arange(N, device=DEVICE),
                    last,
                    use_ptx=use_ptx,
                )
                accepted = slots[last >= 0]
                self.assertTrue(
                    torch.equal(
                        c.temporal[:, accepted], stock.mamba_cache.temporal[:, accepted]
                    )
                )

    def test_rejects_tree_verify(self):
        with self.assertRaises(ValueError):
            _pool(True, 4, 16, 32, torch.float32, topk=2)

    def test_fused_track_and_commit_single_pass_boundaries(self):
        """Single-pass fused replay matches the two-pass track-then-main replay
        bit for bit across step orderings, negative/out-of-range indices, and
        mixed int32/int64 index dtypes."""
        d = 4
        hv = 8
        num_rows = 15
        num_slots = 32
        for ssm_dtype in (torch.float32, torch.bfloat16):
            for use_ptx in (True, False):
                if use_ptx and torch.version.hip is not None:
                    continue
                with self.subTest(ssm_dtype=ssm_dtype, use_ptx=use_ptx):
                    gen = torch.Generator(device=DEVICE).manual_seed(17)
                    ssm_ref = (
                        torch.randn(
                            NUM_LAYERS,
                            num_slots,
                            hv,
                            V,
                            K,
                            generator=gen,
                            device=DEVICE,
                        )
                        * 0.1
                    ).to(ssm_dtype)
                    ssm_fused = ssm_ref.clone()
                    u = torch.randn(
                        NUM_LAYERS, num_rows, d, hv, V, generator=gen, device=DEVICE
                    )
                    k = torch.randn(
                        NUM_LAYERS, num_rows, d, hv, K, generator=gen, device=DEVICE
                    )
                    g = (
                        torch.randn(
                            NUM_LAYERS, num_rows, d, hv, generator=gen, device=DEVICE
                        )
                        * 0.2
                        - 0.5
                    )
                    # Rows cover:
                    # 0: track < main
                    # 1: track == main
                    # 2: track > main
                    # 3: main < 0, track >= 0
                    # 4: main >= 0, track < 0
                    # 5: both < 0
                    # 6: both >= block (clamped to d - 1)
                    # 7: dest == num_slots (out of range), track_dest valid
                    # 8: track_dest < 0, dest valid
                    # 9: pool < 0 (neither written)
                    # 10: track_dest == dest with track_step > main_step >= 0 (main wins)
                    # 11: track_dest == num_slots (out of range), dest valid
                    # 12: track_dest == dest with main_step < 0, track_step >= 0 (track writes)
                    # 13: cache_idx < 0 (neither written)
                    # 14: cache_idx == num_rows (out of range, neither written)
                    pool_idx = torch.tensor(
                        [0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 10, 21, 22, 23, 24],
                        dtype=torch.int32,
                        device=DEVICE,
                    )
                    dest_idx = torch.tensor(
                        [0, 1, 2, 3, 4, 5, 6, num_slots, 8, 9, 11, 21, 25, 23, 24],
                        dtype=torch.int64,
                        device=DEVICE,
                    )
                    track_dest_idx = torch.tensor(
                        [
                            12,
                            13,
                            14,
                            15,
                            16,
                            17,
                            18,
                            19,
                            -1,
                            20,
                            11,
                            num_slots,
                            25,
                            26,
                            27,
                        ],
                        dtype=torch.int32,
                        device=DEVICE,
                    )
                    cache_idx = torch.tensor(
                        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, num_rows],
                        dtype=torch.int32,
                        device=DEVICE,
                    )
                    main_steps = torch.tensor(
                        [3, 2, 1, -1, 2, -1, 6, 2, 1, 2, 1, 2, -1, 2, 2],
                        dtype=torch.int64,
                        device=DEVICE,
                    )
                    track_steps = torch.tensor(
                        [1, 2, 3, 2, -1, -1, 5, 1, 2, 1, 3, 1, 2, 1, 1],
                        dtype=torch.int32,
                        device=DEVICE,
                    )

                    # Two-pass reference: track first, then main.
                    hlab._reconstruct_ssm_from_tuples(
                        ssm_ref,
                        u,
                        k,
                        g,
                        pool_idx,
                        cache_idx,
                        track_steps,
                        dest_indices=track_dest_idx,
                        use_ptx=use_ptx,
                    )
                    hlab._reconstruct_ssm_from_tuples(
                        ssm_ref,
                        u,
                        k,
                        g,
                        pool_idx,
                        cache_idx,
                        main_steps,
                        dest_indices=dest_idx,
                        use_ptx=use_ptx,
                    )

                    # Fused single-pass.
                    hlab._reconstruct_ssm_from_tuples(
                        ssm_fused,
                        u,
                        k,
                        g,
                        pool_idx,
                        cache_idx,
                        main_steps,
                        dest_indices=dest_idx,
                        use_ptx=use_ptx,
                        track_dest_indices=track_dest_idx,
                        track_step_indices=track_steps,
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(ssm_fused, ssm_ref))

        # Untracked commit path and mismatched index shape guards.
        stock = _pool(False, d, 16, 32, torch.float32)
        lossless = _pool(True, d, 16, 32, torch.float32)
        _fill([stock, lossless], 29)
        inputs = _inputs(d, 16, 32, 30)
        rows = torch.arange(N + 1, dtype=torch.int32, device=DEVICE)
        outs_s = _verify(stock, inputs, d, rows)
        outs_l = _verify(lossless, inputs, d, rows)
        last, _, _ = _accept_pattern(d)
        _commit(stock, last, track_idx=None, track_steps=None)
        _commit(lossless, last, track_idx=None, track_steps=None)
        torch.cuda.synchronize()
        self._assert_identical(stock, lossless, outs_s, outs_l)

        c = lossless.mamba_cache
        slots = torch.tensor(SLOTS, device=DEVICE)
        with self.assertRaises(AssertionError):
            hlab._reconstruct_ssm_from_tuples(
                c.temporal,
                c.intermediate_ssm_u,
                c.intermediate_ssm_k,
                c.intermediate_ssm_g,
                slots,
                torch.arange(N - 1, device=DEVICE),
                last,
            )
        with self.assertRaises(AssertionError):
            hlab._reconstruct_ssm_from_tuples(
                c.temporal,
                c.intermediate_ssm_u,
                c.intermediate_ssm_k,
                c.intermediate_ssm_g,
                slots,
                torch.arange(N, device=DEVICE),
                last,
                track_dest_indices=slots,
                track_step_indices=last[:-1],
            )


if __name__ == "__main__":
    unittest.main()
