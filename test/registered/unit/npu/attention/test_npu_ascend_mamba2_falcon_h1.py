import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMamba2AttnBackend,
    AscendMambaAttnBackendBase,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    Mamba2AttnBackend,
    Mamba2AttnBackendMixin,
)
from sglang.srt.layers.attention.mamba.mamba import (
    MambaMixer2,
    mamba2_A_by_layer,
    mamba_v2_sharded_weight_loader,
)
from sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated import Mixer2RMSNormGated
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-a-test-npu")


class _DummyMambaMixer2(MambaMixer2):
    def __init__(self, A):
        nn.Module.__init__(self)
        self.A = nn.Parameter(A.clone())


class _HybridLayer(nn.Module):
    def __init__(self, layer_id, attr_name, A):
        super().__init__()
        self.layer_id = layer_id
        setattr(self, attr_name, _DummyMambaMixer2(A))


def _pytorch_selective_step(state, x, dt, A, B, C, D):
    """One Mamba2 selective step in float32.

    state: (batch, nheads, headdim, dstate)
    x: (batch, nheads, headdim)
    dt: (batch, nheads) pre-softplus
    A: (nheads,)
    B, C: (batch, ngroups, dstate) with ngroups dividing nheads
    D: (nheads,)
    """
    batch, nheads, headdim, dstate = state.shape
    ngroups = B.shape[1]
    group = nheads // ngroups
    dt_f = torch.nn.functional.softplus(dt.float()).view(batch, nheads, 1, 1)
    dA = torch.exp(dt_f * A.float().view(1, nheads, 1, 1))
    B_h = B.float().repeat_interleave(group, dim=1).view(batch, nheads, 1, dstate)
    C_h = C.float().repeat_interleave(group, dim=1).view(batch, nheads, 1, dstate)
    new_state = state.float() * dA + x.float().unsqueeze(-1) * (dt_f * B_h)
    y = (new_state * C_h).sum(dim=-1)
    y = y + x.float() * D.float().view(1, nheads, 1)
    return new_state, y


class TestAscendMamba2FalconH1(CustomTestCase):
    def test_ascend_mamba2_backend_inheritance(self):
        self.assertTrue(issubclass(AscendMamba2AttnBackend, Mamba2AttnBackendMixin))
        self.assertTrue(issubclass(Mamba2AttnBackend, Mamba2AttnBackendMixin))
        self.assertTrue(issubclass(AscendMamba2AttnBackend, AscendMambaAttnBackendBase))

    def test_pad_slot_zero_and_replay_padding(self):
        backend = object.__new__(AscendMambaAttnBackendBase)
        backend.pad_slot_id = -1
        backend.device = torch.device("cpu")
        backend.state_indices_list = []
        backend.state_indices_list_gdn = []
        backend.query_start_loc_list = []
        backend.retrieve_next_token_list = []
        backend.retrieve_next_sibling_list = []
        backend.retrieve_parent_token_list = []
        backend.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda idx: torch.where(
                idx == 0, torch.zeros_like(idx), idx + 10
            )
        )

        backend.init_cuda_graph_state(2, 2)
        self.assertGreater(len(backend.state_indices_list), 0)
        for indices in backend.state_indices_list:
            self.assertTrue(torch.equal(indices, torch.zeros_like(indices)))
            self.assertFalse(torch.any(indices == -1).item())

        captured = backend._capture_metadata(
            2,
            torch.tensor([1, 0], dtype=torch.int32),
            ForwardMode.DECODE,
            None,
        )
        captured_slots = getattr(captured, "mamba_cache_indices", None)
        if captured_slots is None:
            captured_slots = backend.state_indices_list[0]
        self.assertEqual(captured_slots.tolist(), [11, 0])

        orig_req = torch.tensor([1, 2], dtype=torch.int32)
        metadata = backend._replay_metadata(
            2,
            orig_req,
            ForwardMode.DECODE,
            None,
            torch.tensor([5, 0], dtype=torch.int32),
        )
        self.assertEqual(orig_req.tolist(), [1, 0])
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [11, 0])
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 0)

    def test_mamba2_a_by_layer_supports_mixer_and_mamba(self):
        a0 = torch.ones(4)
        a1 = torch.full((4,), 2.0)
        model = nn.Module()
        model.layers = nn.ModuleList(
            [
                _HybridLayer(0, "mixer", a0),
                _HybridLayer(1, "mamba", a1),
            ]
        )

        got = mamba2_A_by_layer(model, [0, 1])
        got0, got1 = got[0], got[1]
        self.assertTrue(torch.equal(got0.detach().cpu().float(), a0))
        self.assertTrue(torch.equal(got1.detach().cpu().float(), a1))

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "NPU required"
    )
    def test_npu_mamba2_kernels_falcon_h1_shape(self):
        from sglang.kernels.ops.mamba.triton_ops.mamba_ssm import selective_state_update
        from sglang.kernels.ops.mamba.triton_ops.ssd_combined import (
            mamba_chunk_scan_combined,
        )

        device = torch.device("npu:0")
        torch.npu.set_device(device)
        nheads = 8
        headdim = 128
        dstate = 256
        ngroups = 1
        chunk_size = 128
        dtype = torch.bfloat16
        batch = 1
        seqlen = chunk_size

        g = torch.Generator(device="cpu")
        g.manual_seed(0)

        def npu_randn(*shape):
            return torch.randn(*shape, generator=g).to(device=device, dtype=dtype)

        x = npu_randn(batch, seqlen, nheads, headdim)
        dt = torch.rand(batch, seqlen, nheads, generator=g).to(
            device=device, dtype=dtype
        )
        A = -torch.exp(torch.randn(nheads, generator=g)).to(
            device=device, dtype=torch.float32
        )
        B = npu_randn(batch, seqlen, ngroups, dstate)
        C = npu_randn(batch, seqlen, ngroups, dstate)
        D = torch.ones(nheads, device=device, dtype=dtype)

        out_scan = torch.empty_like(x)
        final_states = mamba_chunk_scan_combined(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_softplus=True,
            return_final_states=True,
            out=out_scan,
        )
        for tensor in (out_scan, final_states):
            self.assertFalse(torch.isnan(tensor).any().item())
            self.assertFalse(torch.isinf(tensor).any().item())

        state = npu_randn(batch, nheads, headdim, dstate)
        x_step = npu_randn(batch, nheads, headdim)
        dt_step = torch.rand(batch, nheads, generator=g).to(device=device, dtype=dtype)
        B_step = npu_randn(batch, ngroups, dstate)
        C_step = npu_randn(batch, ngroups, dstate)
        state_before = state.detach().float().clone()

        A_d = A[:, None, None].expand(-1, headdim, dstate).to(torch.float32)
        dt_d = dt_step[:, :, None].expand(-1, -1, headdim)
        D_d = D[:, None].expand(-1, headdim)
        y = torch.empty_like(x_step)
        selective_state_update(
            state,
            x_step,
            dt_d,
            A_d,
            B_step,
            C_step,
            D=D_d,
            dt_softplus=True,
            out=y,
        )
        _, y_ref = _pytorch_selective_step(
            state_before, x_step, dt_step, A, B_step, C_step, D
        )
        self.assertFalse(torch.isnan(y).any().item())
        self.assertFalse(torch.isinf(y).any().item())
        torch.testing.assert_close(y.float().cpu(), y_ref.cpu(), atol=5e-2, rtol=5e-2)

    def test_mamba_v2_sharded_weight_loader_tp4_n_groups2(self):

        orig_n_groups = 2
        tp_size = 4
        d_state = 16
        intermediate_size = 32
        num_heads = 8
        group_shard_settings = (64, 32, 2)
        intermediate_settings = (32, 0, False)
        head_settings = (8, 0, False)
        self.assertEqual(orig_n_groups * d_state, 32)
        self.assertEqual(tp_size // orig_n_groups, 2)
        self.assertEqual(intermediate_size, 32)
        self.assertEqual(num_heads, 8)

        z = torch.arange(32 * 12, dtype=torch.float32).reshape(32, 12)
        x = torch.arange(32 * 12, dtype=torch.float32).reshape(32, 12) + 1000
        b = torch.arange(32 * 12, dtype=torch.float32).reshape(32, 12) + 2000
        c = torch.arange(32 * 12, dtype=torch.float32).reshape(32, 12) + 3000
        dt = torch.arange(8 * 12, dtype=torch.float32).reshape(8, 12) + 4000
        in_proj = torch.cat([z, x, b, c, dt], dim=0)
        conv_x = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
        conv_b = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4) + 500
        conv_c = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4) + 900
        conv1d = torch.cat([conv_x, conv_b, conv_c], dim=0)
        self.assertEqual(in_proj.shape, (136, 12))
        self.assertEqual(conv1d.shape, (96, 4))
        self.assertFalse(torch.equal(b[0:16], b[16:32]))
        self.assertFalse(torch.equal(c[0:16], c[16:32]))

        in_proj_spec = [
            intermediate_settings,
            intermediate_settings,
            group_shard_settings,
            group_shard_settings,
            head_settings,
        ]
        conv_spec = [
            intermediate_settings,
            group_shard_settings,
            group_shard_settings,
        ]

        def load(spec, loaded, rank):
            rows = sum(full_dim // tp_size for full_dim, _, _ in spec)
            param = torch.zeros(rows, loaded.shape[1], dtype=loaded.dtype)
            mamba_v2_sharded_weight_loader(spec, tp_size=tp_size, tp_rank=rank)(
                param, loaded
            )
            return param

        def spec_with(segments, duplicate_groups):
            group = (
                (64, 32, duplicate_groups)
                if duplicate_groups is True or duplicate_groups == tp_size
                else (32, 0, duplicate_groups)
            )
            if len(segments) == 5:
                return [
                    intermediate_settings,
                    intermediate_settings,
                    group,
                    group,
                    head_settings,
                ]
            return [intermediate_settings, group, group]

        # Device path first, then the same load with is_cpu() patched to True.
        with patch(
            "sglang.srt.layers.attention.mamba.mamba.is_cpu",
            return_value=False,
        ):
            in_parts = [load(in_proj_spec, in_proj, rank) for rank in range(tp_size)]
            conv_parts = [load(conv_spec, conv1d, rank) for rank in range(tp_size)]
            replicated_ref = [
                load(spec_with(in_proj_spec, tp_size), in_proj, rank)
                for rank in range(tp_size)
            ]
            # The Qwen CPU padding infers the source widths proportionally,
            # which does not hold for replicated groups; the loader must skip
            # it and produce the same shards.
            with patch(
                "sglang.srt.layers.attention.mamba.mamba.is_cpu",
                return_value=True,
            ):
                for rank in range(tp_size):
                    self.assertTrue(
                        torch.equal(load(in_proj_spec, in_proj, rank), in_parts[rank]),
                        f"in_proj rank {rank}",
                    )
                    self.assertTrue(
                        torch.equal(load(conv_spec, conv1d, rank), conv_parts[rank]),
                        f"conv1d rank {rank}",
                    )
                    self.assertTrue(
                        torch.equal(
                            load(spec_with(in_proj_spec, tp_size), in_proj, rank),
                            replicated_ref[rank],
                        ),
                        f"in_proj replicate-on-all rank {rank}",
                    )
            self.assertEqual(in_parts[0].shape, (50, 12))
            self.assertEqual(conv_parts[0].shape, (40, 4))

            for rank in (0, 1):
                self.assertTrue(torch.equal(in_parts[rank][16:32], b[0:16]))
                self.assertTrue(torch.equal(in_parts[rank][32:48], c[0:16]))
                self.assertTrue(torch.equal(conv_parts[rank][8:24], conv_b[0:16]))
                self.assertTrue(torch.equal(conv_parts[rank][24:40], conv_c[0:16]))
            for rank in (2, 3):
                self.assertTrue(torch.equal(in_parts[rank][16:32], b[16:32]))
                self.assertTrue(torch.equal(in_parts[rank][32:48], c[16:32]))
                self.assertTrue(torch.equal(conv_parts[rank][8:24], conv_b[16:32]))
                self.assertTrue(torch.equal(conv_parts[rank][24:40], conv_c[16:32]))
            self.assertFalse(torch.equal(in_parts[0][16:32], in_parts[2][16:32]))
            self.assertFalse(torch.equal(in_parts[0][32:48], in_parts[2][32:48]))

            self.assertTrue(
                torch.equal(torch.cat([part[0:8] for part in in_parts], 0), z)
            )
            self.assertTrue(
                torch.equal(torch.cat([part[8:16] for part in in_parts], 0), x)
            )
            self.assertTrue(
                torch.equal(torch.cat([part[48:50] for part in in_parts], 0), dt)
            )
            self.assertTrue(
                torch.equal(torch.cat([part[0:8] for part in conv_parts], 0), conv_x)
            )

            for rank in range(tp_size):
                replicated = load(spec_with(in_proj_spec, True), in_proj, rank)
                as_int = load(spec_with(in_proj_spec, tp_size), in_proj, rank)
                self.assertTrue(torch.equal(replicated, as_int))
                self.assertTrue(torch.equal(replicated[16:32], b[0:16]))
                self.assertTrue(torch.equal(replicated[32:48], c[0:16]))
                self.assertTrue(torch.equal(replicated[0:16], in_parts[rank][0:16]))
                self.assertTrue(torch.equal(replicated[48:50], in_parts[rank][48:50]))
                self.assertTrue(
                    torch.equal(
                        load(spec_with(conv_spec, True), conv1d, rank),
                        load(spec_with(conv_spec, tp_size), conv1d, rank),
                    )
                )
                plain = load(spec_with(in_proj_spec, False), in_proj, rank)
                expected_b = b[rank * 8 : (rank + 1) * 8]
                expected_c = c[rank * 8 : (rank + 1) * 8]
                self.assertTrue(
                    torch.equal(plain, load(spec_with(in_proj_spec, 1), in_proj, rank))
                )
                self.assertTrue(
                    torch.equal(
                        load(spec_with(conv_spec, False), conv1d, rank),
                        load(spec_with(conv_spec, 1), conv1d, rank),
                    )
                )
                self.assertTrue(torch.equal(plain[0:16], in_parts[rank][0:16]))
                self.assertTrue(torch.equal(plain[16:24], expected_b))
                self.assertTrue(torch.equal(plain[24:32], expected_c))
                self.assertTrue(torch.equal(plain[32:34], in_parts[rank][48:50]))

    def test_mixer2_rms_norm_gated_tp4_divisible_groups_equivalence(self):
        import torch.nn.functional as F

        from sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated import (
            Mixer2RMSNormGated,
        )

        full_hidden_size = 32
        full_n_groups = 2
        group_size = full_hidden_size // full_n_groups
        tp_size = 4
        per_rank = full_hidden_size // tp_size
        batch = 2
        self.assertEqual(group_size, 16)
        self.assertEqual(per_rank, 8)

        def parallel_of(size, rank):
            return SimpleNamespace(
                tp_size=size,
                tp_rank=rank,
                tp_group=None,
                attn_tp_size=size,
                attn_tp_rank=rank,
                attn_tp_group=None,
            )

        def patch_parallel(size, rank):
            topology = parallel_of(size, rank)
            return (
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.get_parallel",
                    return_value=topology,
                ),
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.is_dp_attention_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.linear.get_parallel",
                    return_value=topology,
                ),
            )

        for dtype, atol, rtol in (
            (torch.float32, 1e-5, 1e-5),
            (torch.bfloat16, 2e-2, 2e-2),
        ):
            torch.manual_seed(0)
            x = torch.randn(batch, full_hidden_size, dtype=dtype)
            gate = torch.randn(batch, full_hidden_size, dtype=dtype)
            weight = torch.randn(full_hidden_size, dtype=dtype)

            ref_patches = patch_parallel(1, 0)
            with ref_patches[0], ref_patches[1], ref_patches[2]:
                norm_ref = Mixer2RMSNormGated(
                    full_hidden_size, full_n_groups, use_rms_norm=True
                )
            norm_ref.weight = torch.nn.Parameter(weight.clone())
            ref = norm_ref.forward_native(x, gate)

            global_sq_sums = torch.zeros(batch, full_n_groups, dtype=torch.float32)
            for rank in range(tp_size):
                shard = slice(rank * per_rank, (rank + 1) * per_rank)
                x_r = x[:, shard]
                gate_r = gate[:, shard]
                sq_sums_r = (x_r * F.silu(gate_r.float())).pow(2).sum(dim=-1)
                group_idx = rank // (tp_size // full_n_groups)
                global_sq_sums[:, group_idx] += sq_sums_r
            self.assertEqual(tuple(global_sq_sums.shape), (batch, 2))

            # Capture what each rank actually hands to all_reduce (no
            # short-circuit): validates local sq_sums and group indexing.
            captured = []
            for rank in range(tp_size):
                shard = slice(rank * per_rank, (rank + 1) * per_rank)
                group_idx = rank // (tp_size // full_n_groups)

                def capture(t, _group_idx=group_idx):
                    self.assertEqual(tuple(t.shape), (batch, full_n_groups))
                    self.assertTrue(torch.any(t[..., _group_idx] != 0).item())
                    self.assertTrue(torch.all(t[..., 1 - _group_idx] == 0).item())
                    captured.append(t.detach().float().clone())
                    return t

                rank_patches = patch_parallel(tp_size, rank)
                with (
                    rank_patches[0],
                    rank_patches[1],
                    rank_patches[2],
                    patch(
                        "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.tensor_model_parallel_all_reduce",
                        side_effect=capture,
                    ),
                ):
                    mixer = Mixer2RMSNormGated(32, 2, use_rms_norm=True)
                    mixer.weight = torch.nn.Parameter(weight[shard].clone())
                    mixer.forward_native(x[:, shard], gate[:, shard])

            self.assertEqual(len(captured), tp_size)
            true_global_sq_sums = torch.stack(captured).sum(dim=0)
            torch.testing.assert_close(
                true_global_sq_sums, global_sq_sums, atol=atol, rtol=rtol
            )

            parts = []
            for rank in range(tp_size):
                shard = slice(rank * per_rank, (rank + 1) * per_rank)
                rank_patches = patch_parallel(tp_size, rank)
                with (
                    rank_patches[0],
                    rank_patches[1],
                    rank_patches[2],
                    patch(
                        "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.tensor_model_parallel_all_reduce",
                        side_effect=lambda t: true_global_sq_sums,
                    ),
                ):
                    mixer = Mixer2RMSNormGated(32, 2, use_rms_norm=True)
                    mixer.weight = torch.nn.Parameter(weight[shard].clone())
                    parts.append(mixer.forward_native(x[:, shard], gate[:, shard]))
            y_cat = torch.cat(parts, dim=-1)
            self.assertEqual(y_cat.shape, ref.shape)
            torch.testing.assert_close(y_cat, ref, atol=atol, rtol=rtol)

    def test_autotune_npu_ub_fallback_respects_96kb_budget(self):
        import triton

        from sglang.kernels.ops.mamba.triton_ops import autotune as autotune_mod

        budget = autotune_mod._NPU_UB_BUDGET_BYTES
        self.assertEqual(budget, 96 * 1024)
        # Clamped fallback tile (H=16, BLOCK=2048, 1 stage) still needs 128KB,
        # so the shrink loop must halve BLOCK_SIZE to fit the 96KB budget.
        clamped = {"BLOCK_SIZE_H": 16, "BLOCK_SIZE": 2048}
        self.assertGreater(autotune_mod._npu_ub_bytes(clamped, 1), budget)

        configs = [
            triton.Config(
                {"BLOCK_SIZE_H": 16, "BLOCK_SIZE": 2048, "USE_EXP2": 2},
                num_stages=2,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_SIZE_H": 32, "BLOCK_SIZE": 1024, "USE_EXP2": 2},
                num_stages=2,
                num_warps=8,
            ),
        ]
        prune = autotune_mod.prune_oversized_tiles(
            {"BLOCK_SIZE_H": ("h",), "BLOCK_SIZE": ("dim",)}
        )
        with patch.object(autotune_mod, "_is_npu", True):
            kept = prune(configs, {"h": 16, "dim": 16})

        self.assertGreater(len(kept), 0)
        for cfg in kept:
            self.assertLessEqual(cfg.num_warps, autotune_mod._NPU_MAX_WARPS)
            self.assertLessEqual(cfg.num_stages, autotune_mod._NPU_MAX_STAGES)
            for block, cap in autotune_mod._NPU_BLOCK_CAPS.items():
                self.assertLessEqual(cfg.kwargs.get(block, 0), cap)
            self.assertLessEqual(
                autotune_mod._npu_ub_bytes(cfg.kwargs, cfg.num_stages), budget
            )
        self.assertLess(kept[0].kwargs["BLOCK_SIZE"], 2048)
        for cfg in kept:
            self.assertEqual(cfg.kwargs["USE_EXP2"], 2)

        # MNK at their 16-element floor cannot shrink further. Under a 1KB
        # budget their 2KB working set must be rejected instead of launched.
        irreducible = [
            triton.Config(
                {
                    "BLOCK_SIZE_M": 16,
                    "BLOCK_SIZE_N": 16,
                    "BLOCK_SIZE_K": 16,
                    "USE_EXP2": 2,
                },
                num_stages=1,
                num_warps=4,
            )
        ]
        self.assertGreater(autotune_mod._npu_ub_bytes(irreducible[0].kwargs, 1), 1024)
        prune_mnk = autotune_mod.prune_oversized_tiles(
            {
                "BLOCK_SIZE_M": ("m",),
                "BLOCK_SIZE_N": ("n",),
                "BLOCK_SIZE_K": ("k",),
            }
        )
        with (
            patch.object(autotune_mod, "_is_npu", True),
            patch.object(autotune_mod, "_NPU_UB_BUDGET_BYTES", 1024),
            self.assertRaises(ValueError),
        ):
            prune_mnk(irreducible, {"m": 16, "n": 16, "k": 16})

    def test_ascend_mamba2_npu_graph_static_track_buffers_and_pad_isolation(self):
        backend = object.__new__(AscendMamba2AttnBackend)
        backend.pad_slot_id = -1
        backend.device = torch.device("cpu")
        backend.state_indices_list = []
        backend.state_indices_list_gdn = []
        backend.query_start_loc_list = []
        backend.retrieve_next_token_list = []
        backend.retrieve_next_sibling_list = []
        backend.retrieve_parent_token_list = []
        backend.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda idx: torch.where(
                idx == 0, torch.zeros_like(idx), idx + 10
            )
        )

        bs = 4
        backend.init_cuda_graph_state(bs, bs)
        track_indices_buf = backend.mamba_track_indices_buf
        track_mask_buf = backend.mamba_track_mask_buf
        indices_ptr = track_indices_buf.data_ptr()
        mask_ptr = track_mask_buf.data_ptr()

        backend._capture_metadata(
            bs,
            torch.tensor([1, 1, 0, 0], dtype=torch.int32),
            ForwardMode.DECODE,
            None,
        )
        self.assertEqual(track_indices_buf.data_ptr(), indices_ptr)
        self.assertEqual(track_mask_buf.data_ptr(), mask_ptr)

        # Dirty the static buffers so replay must actively clear padding rows.
        track_mask_buf.fill_(True)
        track_indices_buf.fill_(99)

        num_padding = 2
        orig_req = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        track_mask = torch.ones(bs, dtype=torch.bool)
        track_indices = torch.tensor([7, 9, 11, 13], dtype=torch.int32)
        backend._replay_metadata(
            bs,
            orig_req,
            ForwardMode.DECODE,
            None,
            torch.tensor([5, 6, 0, 0], dtype=torch.int32),
            num_padding=num_padding,
            mamba_track_mask=track_mask,
            mamba_track_indices=track_indices,
        )

        self.assertIs(backend.mamba_track_indices_buf, track_indices_buf)
        self.assertIs(backend.mamba_track_mask_buf, track_mask_buf)
        self.assertEqual(track_indices_buf.data_ptr(), indices_ptr)
        self.assertEqual(track_mask_buf.data_ptr(), mask_ptr)

        valid = bs - num_padding
        self.assertEqual(track_mask_buf[:valid].tolist(), [True] * valid)
        self.assertEqual(track_indices_buf[:valid].tolist(), [7, 9])
        self.assertFalse(torch.any(track_mask_buf[valid:bs]).item())
        self.assertEqual(track_indices_buf[valid:bs].tolist(), [0] * num_padding)

        # Slot zero inside the live prefix must clear both tracking tensors.
        track_mask_buf.fill_(True)
        track_indices_buf.fill_(99)
        backend._replay_metadata(
            bs,
            torch.tensor([5, 0, 6, 0], dtype=torch.int32),
            ForwardMode.DECODE,
            None,
            torch.tensor([5, 5, 5, 0], dtype=torch.int32),
            num_padding=1,
            mamba_track_mask=torch.ones(bs, dtype=torch.bool),
            mamba_track_indices=track_indices,
        )
        self.assertEqual(track_indices_buf.tolist(), [7, 0, 11, 0])
        self.assertEqual(track_mask_buf.tolist(), [True, False, True, False])

        # A mask without indices must never enable tracking on any row.
        backend._replay_metadata(
            bs,
            orig_req,
            ForwardMode.DECODE,
            None,
            torch.tensor([5, 6, 7, 8], dtype=torch.int32),
            mamba_track_mask=torch.ones(bs, dtype=torch.bool),
            mamba_track_indices=None,
        )
        self.assertEqual(track_indices_buf.tolist(), [0] * bs)
        self.assertFalse(torch.any(track_mask_buf).item())

    def test_mixer2_rms_norm_gated_forward_npu_simd_and_env_toggle(self):
        def make_norm(n_groups, tp_size, tp_rank=0, device="cpu", dtype=torch.float32):
            topology = SimpleNamespace(
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=None,
                attn_tp_size=tp_size,
                attn_tp_rank=tp_rank,
                attn_tp_group=None,
            )
            with (
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.get_parallel",
                    return_value=topology,
                ),
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.is_dp_attention_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.linear.get_parallel",
                    return_value=topology,
                ),
            ):
                norm = Mixer2RMSNormGated(32, n_groups, use_rms_norm=True)
            norm.weight = nn.Parameter(
                torch.randn(32 // tp_size, dtype=dtype, device=device)
            )
            return norm

        x = torch.randn(2, 32)
        gate = torch.randn(2, 32)
        norm = make_norm(2, 2)
        with (
            patch.dict(os.environ, {"SGLANG_NPU_FUSED_MAMBA_NORM": "0"}),
            patch.object(norm, "forward_native", return_value=x) as native,
            patch(
                "sgl_kernel_npu.fla.layernorm_gated.layer_norm_fwd_npu_simd",
                create=True,
            ) as fused,
        ):
            self.assertIs(norm.forward_npu(x, gate), x)
        native.assert_called_once_with(x, gate)
        fused.assert_not_called()

        with (
            patch.dict(os.environ, {"SGLANG_NPU_FUSED_MAMBA_NORM": "1"}),
            patch(
                "sgl_kernel_npu.fla.layernorm_gated.layer_norm_fwd_npu_simd",
                return_value=x.view(2, 32),
                create=True,
            ) as fused,
        ):
            torch.testing.assert_close(norm.forward_npu(x, gate), x)
        self.assertEqual(fused.call_count, 1)
        self.assertEqual(
            fused.call_args.kwargs["norm_before_gate"],
            False,
        )
        self.assertEqual(fused.call_args.kwargs["is_rms_norm"], True)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "NPU required"
    )
    def test_mixer2_rms_norm_gated_forward_npu_numerical_alignment(self):
        import torch.nn.functional as F

        def make_norm(n_groups, tp_size, tp_rank, device, dtype):
            topology = SimpleNamespace(
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=None,
                attn_tp_size=tp_size,
                attn_tp_rank=tp_rank,
                attn_tp_group=None,
            )
            with (
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.get_parallel",
                    return_value=topology,
                ),
                patch(
                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.is_dp_attention_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.linear.get_parallel",
                    return_value=topology,
                ),
            ):
                norm = Mixer2RMSNormGated(32, n_groups, use_rms_norm=True)
            norm.weight = nn.Parameter(
                torch.randn(32 // tp_size, device=device, dtype=dtype)
            )
            return norm

        device = torch.device("npu:0")
        torch.npu.set_device(device)
        for dtype, atol, rtol in (
            (torch.float32, 2e-5, 2e-5),
            (torch.bfloat16, 2e-2, 2e-2),
        ):
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                x = torch.randn(2, 32, device=device, dtype=dtype)
                gate = torch.randn(2, 32, device=device, dtype=dtype)
                weight = torch.randn(32, device=device, dtype=dtype)

                for n_groups, tp_size in ((1, 1), (2, 2), (2, 4)):
                    with self.subTest(n_groups=n_groups, tp_size=tp_size):
                        full_norm = make_norm(n_groups, 1, 0, device, dtype)
                        full_norm.weight = nn.Parameter(weight.clone())
                        reference = full_norm.forward_native(x, gate)
                        per_rank = 32 // tp_size
                        global_sq_sums = torch.zeros(2, n_groups, device=device)
                        for rank in range(tp_size):
                            shard = slice(rank * per_rank, (rank + 1) * per_rank)
                            gated = x[:, shard].float() * F.silu(gate[:, shard].float())
                            if n_groups == 1:
                                global_sq_sums[:, 0] += gated.pow(2).sum(dim=-1)
                            else:
                                group_idx = rank // (tp_size // n_groups)
                                global_sq_sums[:, group_idx] += gated.pow(2).sum(dim=-1)

                        for rank in range(tp_size):
                            shard = slice(rank * per_rank, (rank + 1) * per_rank)
                            norm = make_norm(n_groups, tp_size, rank, device, dtype)
                            norm.weight = nn.Parameter(weight[shard].clone())
                            with (
                                patch.dict(
                                    os.environ, {"SGLANG_NPU_FUSED_MAMBA_NORM": "1"}
                                ),
                                patch(
                                    "sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated.tensor_model_parallel_all_reduce",
                                    side_effect=lambda sums: global_sq_sums,
                                ),
                            ):
                                actual = norm.forward_npu(x[:, shard], gate[:, shard])
                            torch.testing.assert_close(
                                actual,
                                reference[:, shard],
                                atol=atol,
                                rtol=rtol,
                            )

    def test_mamba2_decode_view_hoisting_and_invalidation(self):
        mixer = _DummyMambaMixer2(torch.ones(4))
        mixer.conv1d = nn.Conv1d(4, 4, 3, groups=4)
        mixer.head_dim = 2
        mixer.ssm_state_size = 3
        mixer.dt_bias = nn.Parameter(torch.ones(4))
        mixer.D = nn.Parameter(torch.ones(4))
        mixer._cached_conv_w_key = None
        mixer._cached_conv_w = None
        mixer._cached_decode_ssm_key = None
        mixer._cached_decode_ssm_views = None

        with patch.dict(os.environ, {"SGLANG_NPU_HOIST_MAMBA_VIEWS": "1"}):
            conv_view = mixer._get_conv_weights_view()
            self.assertIs(mixer._get_conv_weights_view(), conv_view)
            self.assertEqual(
                mixer._get_conv_weights_view().data_ptr(), conv_view.data_ptr()
            )
            conv_version = mixer.conv1d.weight._version
            with torch.no_grad():
                mixer.conv1d.weight.copy_(mixer.conv1d.weight + 1)
            self.assertEqual(mixer.conv1d.weight._version, conv_version + 1)
            refreshed_conv = mixer._get_conv_weights_view()
            self.assertIsNot(refreshed_conv, conv_view)
            self.assertEqual(refreshed_conv.data_ptr(), conv_view.data_ptr())
            torch.testing.assert_close(refreshed_conv, mixer.conv1d.weight[:, 0, :])

            views = mixer._get_decode_ssm_views()
            self.assertIs(mixer._get_decode_ssm_views(), views)
            self.assertEqual(
                [v.data_ptr() for v in mixer._get_decode_ssm_views()],
                [v.data_ptr() for v in views],
            )
            a_version = mixer.A._version
            with torch.no_grad():
                mixer.A.copy_(mixer.A + 1)
            self.assertEqual(mixer.A._version, a_version + 1)
            refreshed_views = mixer._get_decode_ssm_views()
            self.assertIsNot(refreshed_views, views)
            self.assertIsNot(refreshed_views[0], views[0])
            self.assertEqual(refreshed_views[0].data_ptr(), views[0].data_ptr())
            torch.testing.assert_close(
                refreshed_views[0],
                mixer.A[:, None, None].expand(-1, mixer.head_dim, mixer.ssm_state_size),
            )

        with patch.dict(os.environ, {"SGLANG_NPU_HOIST_MAMBA_VIEWS": "0"}):
            first_conv = mixer._get_conv_weights_view()
            second_conv = mixer._get_conv_weights_view()
            self.assertIsNot(first_conv, second_conv)
            self.assertEqual(first_conv.data_ptr(), second_conv.data_ptr())
            torch.testing.assert_close(first_conv, second_conv)

            first_views = mixer._get_decode_ssm_views()
            second_views = mixer._get_decode_ssm_views()
            self.assertIsNot(first_views, second_views)
            for first, second in zip(first_views, second_views):
                self.assertIsNot(first, second)
                torch.testing.assert_close(first, second)

    def test_mamba2_view_helpers_accept_inference_tensors(self):
        # Parameters created under torch.inference_mode() have no version
        # counter; the helpers must fall back to the uncached path.
        with torch.inference_mode():
            mixer = _DummyMambaMixer2(torch.ones(4))
            mixer.conv1d = nn.Conv1d(4, 4, 3, groups=4)
            mixer.head_dim = 2
            mixer.ssm_state_size = 3
            mixer.dt_bias = nn.Parameter(torch.ones(4))
            mixer.D = nn.Parameter(torch.ones(4))
            mixer._cached_conv_w_key = None
            mixer._cached_conv_w = None
            mixer._cached_decode_ssm_key = None
            mixer._cached_decode_ssm_views = None
            self.assertTrue(mixer.conv1d.weight.is_inference())
            with self.assertRaises(RuntimeError):
                mixer.conv1d.weight._version

            with patch.dict(os.environ, {"SGLANG_NPU_HOIST_MAMBA_VIEWS": "1"}):
                conv_view = mixer._get_conv_weights_view()
                torch.testing.assert_close(conv_view, mixer.conv1d.weight[:, 0, :])
                views = mixer._get_decode_ssm_views()
                self.assertEqual(
                    views[0].shape, (4, mixer.head_dim, mixer.ssm_state_size)
                )
                self.assertEqual(views[0].dtype, torch.float32)
                self.assertEqual(views[1].shape, (4, mixer.head_dim))
                self.assertIsNone(mixer._cached_conv_w_key)
                self.assertIsNone(mixer._cached_decode_ssm_key)

                mixer.conv1d.weight.copy_(mixer.conv1d.weight + 1)
                mixer.A.copy_(mixer.A * 2)
                torch.testing.assert_close(
                    mixer._get_conv_weights_view(), mixer.conv1d.weight[:, 0, :]
                )
                torch.testing.assert_close(
                    mixer._get_decode_ssm_views()[0],
                    mixer.A[:, None, None].expand(
                        -1, mixer.head_dim, mixer.ssm_state_size
                    ),
                )


if __name__ == "__main__":
    unittest.main()
