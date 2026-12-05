"""KDA backend dispatch and ReplaySSM verify -> commit -> verify parity."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
    fused_kda_conv_gating_verify,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import model_capture_mode
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=110, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# One bf16 ulp: the fused and unfused kernels reduce K in different orders.
_OUTPUT_TOL = dict(rtol=2**-7, atol=1e-7)
# Fold and snapshot recurrence differ by ~1 fp32 ulp; a wrong-step commit
# moves elements by >= 1e-3, so 1e-5 still catches it.
_SNAPSHOT_ORACLE_TOL = dict(rtol=0, atol=1e-5)
# Max error over max |reference|, the bar the CuTe ring parity tests use. A
# dropped or misplaced FMA term in the recurrence moves it by O(1).
_CUTE_MAX_REL_ERR = 2e-2


def _max_rel_err(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).abs().max() / expected.abs().max()).item()


class TestKDAFusedVerifyBackend(CustomTestCase):
    def _make_case(self, batch_size=1, heads=2, v_heads=4, lower_bound=-5.0):
        torch.manual_seed(36821)
        steps, head_dim, num_layers = 4, 128, 2
        num_slots = batch_size + 3
        dim = (2 * heads + v_heads) * head_dim

        def randn(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, device="cuda", dtype=dtype) * 0.2

        layers = [
            SimpleNamespace(
                layer_id=i,
                num_q_heads=heads,
                num_k_heads=heads,
                num_v_heads=v_heads,
                head_q_dim=head_dim,
                head_k_dim=head_dim,
                head_v_dim=head_dim,
                q_dim=heads * head_dim,
                k_dim=heads * head_dim,
                v_dim=v_heads * head_dim,
                conv_weights=randn(dim, 4),
                bias=randn(dim),
                A_log=randn(v_heads, dtype=torch.float32),
                dt_bias=randn(v_heads * head_dim, dtype=torch.float32),
                lower_bound=lower_bound,
            )
            for i in range(num_layers)
        ]
        state = MambaPool.SpeculativeState(
            conv=[randn(num_layers, num_slots, 3, dim)],
            temporal=randn(
                num_layers,
                num_slots,
                v_heads,
                head_dim,
                head_dim,
                dtype=torch.float32,
            ),
            intermediate_ssm=None,
            intermediate_conv_window=[randn(num_layers, batch_size, steps, 3, dim)],
            replayssm_rawv=randn(num_layers, num_slots, v_heads, 16, head_dim),
            replayssm_rawk=randn(num_layers, num_slots, heads, 16, head_dim),
            replayssm_g=randn(
                num_layers, num_slots, v_heads, 16, head_dim, dtype=torch.float32
            ),
            replayssm_beta=randn(
                num_layers, num_slots, v_heads, 16, dtype=torch.float32
            ),
        )
        # Physical slots differ from scratch rows; reverse them to catch callers
        # accidentally committing by request index instead of mamba slot.
        slots = torch.arange(batch_size + 1, 1, -1, device="cuda", dtype=torch.int32)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            ragged_verify_layout=None,
            req_pool_indices=torch.arange(batch_size, device="cuda", dtype=torch.int32),
            spec_info=SimpleNamespace(draft_token_num=steps),
        )
        rounds = [
            [
                (
                    randn(batch_size * steps, dim),
                    randn(1, batch_size * steps, v_heads * head_dim),
                    randn(1, batch_size * steps, v_heads),
                )
                for _ in layers
            ]
            for _ in range(2)
        ]
        return layers, state, slots, batch, rounds

    def _make_backend(
        self,
        template,
        slots,
        steps,
        *,
        fused,
        ring=True,
        verify_backend=LinearAttnKernelBackend.TRITON,
    ):
        state = MambaPool.SpeculativeState(
            conv=[template.conv[0].clone()],
            temporal=template.temporal.clone(),
            intermediate_conv_window=[template.intermediate_conv_window[0].clone()],
            intermediate_ssm=(
                None
                if ring
                else template.temporal.new_zeros(
                    template.temporal.shape[0],
                    slots.numel(),
                    steps,
                    *template.temporal.shape[2:],
                )
            ),
            **{
                name: getattr(template, name).clone() if ring else None
                for name in (
                    "replayssm_rawv",
                    "replayssm_rawk",
                    "replayssm_g",
                    "replayssm_beta",
                )
            },
        )
        # Only the model/pool setup is a fixture. Verify, dispatch, ring fold and
        # conv rollback below all use the production backend and GPU kernels.
        backend = KDAAttnBackend.__new__(KDAAttnBackend)
        backend.state_layer_cache = state.at_layer_idx
        backend.state_pool = SimpleNamespace(
            replayssm_is_kda=ring,
            replayssm_request_ring=False,
            enable_linear_replayssm=False,
            get_speculative_mamba2_params_all_layers=lambda: state,
        )
        backend.req_to_token_pool = SimpleNamespace(size=state.temporal.shape[1])
        backend.forward_metadata = SimpleNamespace(
            query_start_loc=torch.arange(
                slots.numel() + 1, device="cuda", dtype=torch.int32
            )
            * steps,
            mamba_cache_indices=slots,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
            has_direct_parent=False,
            tree_depths=None,
            tree_max_depth=0,
            replayssm_ring_indices=None,
        )
        backend.verify_intermediate_state_indices = torch.arange(
            slots.numel(), device="cuda", dtype=torch.int32
        )
        backend.accept_lens_pool = None
        backend.kernel_dispatcher = KDAKernelDispatcher(
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
            verify_backend,
        )
        backend._fused_chain_verify_fn = (
            Mock(wraps=fused_kda_conv_gating_verify) if fused else None
        )
        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid.linear_attn_backend = backend
        return backend, hybrid, state

    @staticmethod
    def _verify(backend, layers, batch, inputs):
        return [
            backend.forward_extend(layer, batch, mixed, a, b)
            for layer, (mixed, a, b) in zip(layers, inputs)
        ]

    def test_verify_commit_verify(self):
        # B=1 exercises the enabled path. Platform override makes the dispatch
        # testable on any CUDA CI runner; it does not replace a GPU kernel.
        for platform, (heads, v_heads, lower_bound), num_accept_tokens in (
            ({"is_sm90": True}, (2, 2, None), 1),
            ({"is_sm90": True}, (2, 2, None), 2),
            ({"is_sm90": True}, (2, 2, None), 4),
            ({"is_sm90": True}, (2, 4, -5.0), 1),
            ({"is_sm90": True}, (2, 4, -5.0), 2),
            ({"is_sm90": True}, (2, 4, -5.0), 4),
            ({"is_sm90": False, "is_sm100": True}, (2, 4, -5.0), 2),
        ):
            with (
                self.subTest(
                    platform=platform,
                    heads=heads,
                    v_heads=v_heads,
                    lower_bound=lower_bound,
                    num_accept_tokens=num_accept_tokens,
                ),
                override_platform(**platform),
            ):
                layers, initial, slots, batch, rounds = self._make_case(
                    heads=heads, v_heads=v_heads, lower_bound=lower_bound
                )
                fused, fused_hybrid, fused_state = self._make_backend(
                    initial, slots, 4, fused=True
                )
                reference, ref_hybrid, ref_state = self._make_backend(
                    initial, slots, 4, fused=False
                )
                snapshots, _, snapshot_state = self._make_backend(
                    initial, slots, 4, fused=False, ring=False
                )
                out_fused = self._verify(fused, layers, batch, rounds[0])
                out_ref = self._verify(reference, layers, batch, rounds[0])
                self._verify(snapshots, layers, batch, rounds[0])
                for actual, expected in zip(out_fused, out_ref):
                    torch.testing.assert_close(actual, expected, **_OUTPUT_TOL)
                for state in (fused_state, ref_state):
                    torch.testing.assert_close(
                        state.temporal, initial.temporal, rtol=0, atol=0
                    )

                last_steps = torch.full_like(slots, num_accept_tokens - 1)
                for hybrid in (fused_hybrid, ref_hybrid):
                    hybrid.update_mamba_state_after_mtp_verify(
                        last_correct_step_indices=last_steps,
                        mamba_track_indices=None,
                        mamba_steps_to_track=None,
                        model=None,
                    )
                torch.testing.assert_close(
                    fused_state.temporal, ref_state.temporal, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    fused_state.conv[0], ref_state.conv[0], rtol=0, atol=0
                )
                # Independent snapshot oracle: equality between two ring
                # arms alone would miss a shared no-op / wrong-step commit.
                expected_ssm = initial.temporal.clone()
                expected_ssm[:, slots.long()] = snapshot_state.intermediate_ssm[
                    :, :, num_accept_tokens - 1
                ]
                torch.testing.assert_close(
                    fused_state.temporal, expected_ssm, **_SNAPSHOT_ORACLE_TOL
                )
                expected_conv = initial.conv[0].clone()
                for i, (mixed, _, _) in enumerate(rounds[0]):
                    history = torch.cat(
                        (
                            initial.conv[0][i, slots.long()],
                            mixed.view(1, 4, -1)[:, :num_accept_tokens],
                        ),
                        dim=1,
                    )
                    expected_conv[i, slots.long()] = history[:, -3:]
                torch.testing.assert_close(
                    fused_state.conv[0], expected_conv, rtol=0, atol=0
                )

                out_fused = self._verify(fused, layers, batch, rounds[1])
                out_ref = self._verify(reference, layers, batch, rounds[1])
                for actual, expected in zip(out_fused, out_ref):
                    torch.testing.assert_close(actual, expected, **_OUTPUT_TOL)
                self.assertEqual(fused._fused_chain_verify_fn.call_count, 4)

    def test_ring_dispatch_falls_back(self):
        # B=2 and the measured regression sizes on the enabled architectures,
        # plus B=1 on an architecture without ring measurements.
        sm90 = {"is_sm90": True, "is_sm100": False}
        sm100 = {"is_sm90": False, "is_sm100": True}
        other = {"is_sm90": False, "is_sm100": False}
        for platform, batch_size in (
            (sm90, 2),
            (sm90, 4),
            (sm90, 16),
            (sm90, 64),
            (sm100, 2),
            (sm100, 4),
            (sm100, 16),
            (other, 1),
            (other, 4),
        ):
            with (
                self.subTest(platform=platform, batch_size=batch_size),
                override_platform(**platform),
            ):
                layers, initial, slots, batch, rounds = self._make_case(batch_size)
                backend, _, state = self._make_backend(initial, slots, 4, fused=True)
                reference, _, ref_state = self._make_backend(
                    initial, slots, 4, fused=False
                )
                out = self._verify(backend, layers, batch, rounds[0])
                ref = self._verify(reference, layers, batch, rounds[0])
                backend._fused_chain_verify_fn.assert_not_called()
                for actual, expected in zip(out, ref):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in (
                    "replayssm_rawv",
                    "replayssm_rawk",
                    "replayssm_g",
                    "replayssm_beta",
                ):
                    torch.testing.assert_close(
                        getattr(state, name), getattr(ref_state, name), rtol=0, atol=0
                    )

    def test_snapshot_dispatch_is_unchanged(self):
        for platform in (
            {"is_sm90": True, "is_sm100": False},
            {"is_sm90": False, "is_sm100": True},
            {"is_sm90": False, "is_sm100": False},
        ):
            with self.subTest(platform=platform), override_platform(**platform):
                layers, initial, slots, batch, rounds = self._make_case(batch_size=4)
                backend, _, _ = self._make_backend(
                    initial, slots, 4, fused=True, ring=False
                )
                reference, _, _ = self._make_backend(
                    initial, slots, 4, fused=False, ring=False
                )
                out = self._verify(backend, layers, batch, rounds[0])
                ref = self._verify(reference, layers, batch, rounds[0])
                self.assertEqual(backend._fused_chain_verify_fn.call_count, 2)
                for actual, expected in zip(out, ref):
                    torch.testing.assert_close(actual, expected, **_OUTPUT_TOL)

    def test_nv_cutedsl_verify_matches_triton(self):
        """nv_cutedsl verify runs the CuTe kernel and matches Triton verify.

        A rejected capability gate falls back to Triton silently, so only the
        dispatch count proves the CuTe kernel ran. It runs in capture mode, as
        the CUDA graph runner does: SM90 keeps Triton for an eager verify.
        """
        if importlib.util.find_spec("cutlass") is None:
            self.skipTest("nvidia-cutlass-dsl is required")
        if torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("the CuTe KDA verify kernel targets SM90 and SM100")
        # 64 heads is GLM-5.3-Flash's KDA width at attention TP 1; H * N then
        # exceeds the SM count, so the kernel takes its narrow block.
        layers, initial, slots, batch, rounds = self._make_case(
            batch_size=4, heads=64, v_heads=64, lower_bound=-5.0
        )
        for layer in layers:
            layer.bias = None
            layer.conv_weights = layer.conv_weights.float()
        cute, _, cute_state = self._make_backend(
            initial,
            slots,
            4,
            fused=False,
            ring=False,
            verify_backend=LinearAttnKernelBackend.NV_CUTEDSL,
        )
        reference, _, ref_state = self._make_backend(
            initial, slots, 4, fused=False, ring=False
        )
        with (
            patch.object(
                KDAAttnBackend,
                "_run_dspark_cutedsl_mtp",
                wraps=KDAAttnBackend._run_dspark_cutedsl_mtp,
            ) as run_cute,
            model_capture_mode(),
        ):
            out_cute = self._verify(cute, layers, batch, rounds[0])
        self.assertEqual(run_cute.call_count, len(layers))
        out_ref = self._verify(reference, layers, batch, rounds[0])
        for actual, expected in zip(out_cute, out_ref):
            self.assertLess(
                _max_rel_err(actual.reshape(expected.shape), expected),
                _CUTE_MAX_REL_ERR,
            )
        self.assertLess(
            _max_rel_err(cute_state.intermediate_ssm, ref_state.intermediate_ssm),
            _CUTE_MAX_REL_ERR,
        )
        if torch.cuda.get_device_capability()[0] == 9:
            with patch.object(
                KDAAttnBackend,
                "_run_dspark_cutedsl_mtp",
                wraps=KDAAttnBackend._run_dspark_cutedsl_mtp,
            ) as run_eager:
                self._verify(cute, layers, batch, rounds[1])
            self.assertEqual(run_eager.call_count, 0)

    def test_ubtree_factorized_verify_fused_conv_and_fallback(self):
        from sglang.kernels.ops.attention.linear import (
            fused_kda_conv_tree_transform as fused_conv_mod,
        )
        from sglang.kernels.ops.attention.linear.kda_replayssm_tree_commit import (
            commit_kda_tree_after_verify,
        )

        width = 8
        parents = torch.tensor(
            [[-1, 0, 0, 1, 1, 2, 3, 6]], device="cuda", dtype=torch.int32
        )
        depths = torch.tensor(
            [[0, 1, 1, 2, 2, 2, 3, 4]], device="cuda", dtype=torch.int32
        )
        unused_links = torch.full_like(parents, -1)
        for heads, v_heads, expect_fused in ((2, 2, True), (2, 4, False)):
            with self.subTest(heads=heads, v_heads=v_heads, expect_fused=expect_fused):
                layers, initial, slots, _, _ = self._make_case(
                    batch_size=1, heads=heads, v_heads=v_heads, lower_bound=-5.0
                )
                for layer in layers:
                    layer.conv_weights = layer.conv_weights.float()
                num_layers = len(layers)
                head_dim = 128
                dim = (2 * heads + v_heads) * head_dim
                inputs = [
                    (
                        torch.randn(width, dim, device="cuda", dtype=torch.bfloat16)
                        * 0.2,
                        torch.randn(
                            1,
                            width,
                            v_heads * head_dim,
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                        * 0.2,
                        torch.randn(
                            1, width, v_heads, device="cuda", dtype=torch.bfloat16
                        )
                        * 0.2,
                    )
                    for _ in layers
                ]
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    ragged_verify_layout=None,
                    req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
                    spec_info=SimpleNamespace(draft_token_num=width),
                )
                tree_state = MambaPool.UBTreeSpeculativeState(
                    conv=[initial.conv[0].clone()],
                    temporal=initial.temporal.clone(),
                    intermediate_ssm=None,
                    intermediate_conv_window=[
                        torch.empty(
                            num_layers,
                            1,
                            width,
                            3,
                            dim,
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                    ],
                    tree_rawv=torch.empty(
                        num_layers,
                        1,
                        v_heads,
                        width,
                        head_dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    ),
                    tree_rawk=torch.empty(
                        num_layers,
                        1,
                        heads,
                        width,
                        head_dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    ),
                    tree_g=torch.empty(
                        num_layers,
                        1,
                        v_heads,
                        width,
                        head_dim,
                        device="cuda",
                        dtype=torch.float32,
                    ),
                    tree_beta=torch.empty(
                        num_layers,
                        1,
                        v_heads,
                        width,
                        device="cuda",
                        dtype=torch.float32,
                    ),
                )
                snap_state = MambaPool.SpeculativeState(
                    conv=[initial.conv[0].clone()],
                    temporal=initial.temporal.clone(),
                    intermediate_ssm=initial.temporal.new_zeros(
                        num_layers, 1, width, *initial.temporal.shape[2:]
                    ),
                    intermediate_conv_window=[
                        torch.empty(
                            num_layers,
                            1,
                            width,
                            3,
                            dim,
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                    ],
                )
                backends = []
                for state in (tree_state, snap_state):
                    backend = KDAAttnBackend.__new__(KDAAttnBackend)
                    backend.state_layer_cache = state.at_layer_idx
                    backend.state_pool = SimpleNamespace(
                        replayssm_is_kda=False,
                        replayssm_request_ring=False,
                        enable_linear_replayssm=False,
                        get_speculative_mamba2_params_all_layers=lambda s=state: s,
                    )
                    backend.req_to_token_pool = SimpleNamespace(
                        size=state.temporal.shape[1]
                    )
                    backend.forward_metadata = SimpleNamespace(
                        query_start_loc=torch.tensor(
                            [0, width], device="cuda", dtype=torch.int32
                        ),
                        mamba_cache_indices=slots,
                        retrieve_next_token=unused_links,
                        retrieve_next_sibling=unused_links,
                        retrieve_parent_token=parents,
                        has_direct_parent=True,
                        tree_depths=depths,
                        tree_max_depth=5,
                        replayssm_ring_indices=None,
                    )
                    backend.verify_intermediate_state_indices = torch.zeros(
                        1, device="cuda", dtype=torch.int32
                    )
                    backend.accept_lens_pool = None
                    backend.kernel_dispatcher = KDAKernelDispatcher(
                        LinearAttnKernelBackend.TRITON,
                        LinearAttnKernelBackend.TRITON,
                        LinearAttnKernelBackend.TRITON,
                    )
                    backend._fused_chain_verify_fn = None
                    backend._hip_chain_verify_fn = None
                    backends.append(backend)
                tree_backend, snap_backend = backends
                with patch.object(
                    fused_conv_mod,
                    "fused_kda_conv_tree_transform",
                    wraps=fused_conv_mod.fused_kda_conv_tree_transform,
                ) as fused_mock:
                    out_tree = self._verify(tree_backend, layers, batch, inputs)
                self.assertEqual(
                    fused_mock.call_count, len(layers) if expect_fused else 0
                )
                out_snap = self._verify(snap_backend, layers, batch, inputs)
                for actual, expected in zip(out_tree, out_snap):
                    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
                accept_index = torch.tensor(
                    [[0, 1, 3, 6]], device="cuda", dtype=torch.int32
                )
                accept_lens = torch.tensor([4], device="cuda", dtype=torch.int32)
                commit_kda_tree_after_verify(
                    spec_state=tree_state,
                    state_batch_indices=slots,
                    factor_cache_indices=torch.zeros(
                        1, device="cuda", dtype=torch.int32
                    ),
                    accept_index=accept_index,
                    accept_lens=accept_lens,
                    tree_width=width,
                )
                torch.testing.assert_close(
                    tree_state.temporal[:, slots[0]],
                    snap_state.intermediate_ssm[:, 0, 6],
                    rtol=1e-4,
                    atol=1e-4,
                )
                torch.testing.assert_close(
                    tree_state.conv[0][:, slots[0]],
                    snap_state.intermediate_conv_window[0][:, 0, 6],
                    rtol=0,
                    atol=0,
                )
                tree_backend.forward_metadata.query_start_loc = torch.tensor(
                    [0, width, 2 * width], device="cuda", dtype=torch.int32
                )
                with self.assertRaisesRegex(RuntimeError, "supports only BS=1"):
                    tree_backend.forward_extend(layers[0], batch, *inputs[0])


if __name__ == "__main__":
    unittest.main()
