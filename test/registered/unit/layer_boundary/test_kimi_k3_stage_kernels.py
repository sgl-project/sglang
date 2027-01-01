"""With SGLANG_K3_SP_ATTN_RES, Kimi K3's attention-residual bank stays on each
rank's shard across SP-MoE layers only when construction-time constraints hold."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.attention import attn_res
from sglang.kernels.ops.communication import attn_res_collective
from sglang.srt.distributed.device_communicators.symm_workspace import (
    V2_PUSH_SLOT,
    WorkspaceCapacity,
    WorkspaceRequest,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# A latent MoE on every layer after the first.
CONFIG = SimpleNamespace(
    is_moe=True,
    num_experts=8,
    first_k_dense_replace=1,
    moe_layer_freq=1,
    routed_expert_hidden_size=2,
    num_hidden_layers=4,
    is_kda_layer=lambda layer_idx: False,
)


class TestKimiK3BankOnShards(CustomTestCase):
    def test_the_shard_mode_is_decided_at_construction(self):
        # A rank holds only its own rows of the bank: no pipeline rank after
        # it, no draft model capturing the target's hidden states, and no
        # dense layer after an MoE layer.
        cases = {
            (None, 1, 1): True,
            ("EAGLE", 1, 1): True,
            (None, 2, 1): False,
            ("EAGLE3", 1, 1): False,
            ("DFLASH", 1, 1): False,
            ("DSPARK", 1, 1): False,
            (None, 1, 2): False,
        }
        for (algorithm, pp_size, moe_layer_freq), carries in cases.items():
            config = SimpleNamespace(
                **{
                    **vars(CONFIG),
                    "attn_res_block_size": 4,
                    "num_hidden_layers": 6,
                    "moe_layer_freq": moe_layer_freq,
                }
            )
            with (
                self.subTest(
                    algorithm=algorithm,
                    pp_size=pp_size,
                    moe_layer_freq=moe_layer_freq,
                ),
                patch.object(kimi_k3, "_shards_moe_rows", return_value=True),
                envs.SGLANG_K3_SP_ATTN_RES.override(True),
                patch.object(
                    kimi_k3, "get_parallel", lambda: SimpleNamespace(pp_size=pp_size)
                ),
                patch.object(
                    kimi_k3,
                    "get_spec",
                    lambda: SimpleNamespace(speculative_algorithm=algorithm),
                ),
            ):
                self.assertEqual(kimi_k3._carries_bank_slices(config), carries)


class _FakeBlackwellArch(DeviceArch):
    def __init__(self, major: int, minor: int, num_sms: int = 148) -> None:
        self._major = major
        self._minor = minor
        self.__dict__["num_sms"] = num_sms
        self.__dict__["name"] = f"FakeSM{major}{minor}"

    def is_sm(self, major: int, minor: int | None = None) -> bool:
        return self._major == major and (minor is None or self._minor == minor)

    def is_sm_at_least(self, major: int, minor: int = 0) -> bool:
        return (self._major, self._minor) >= (major, minor)


class TestKimiK3AttnResArFusion(CustomTestCase):
    @staticmethod
    def _fake_lease(*, world_size: int = 8, has_multicast: bool = True):
        req = WorkspaceRequest(
            owner="k3_attn_res_lamport",
            push_slot_bytes=V2_PUSH_SLOT,
            semaphores=attn_res_collective.PULL_AR_MAX_SEMAPHORES,
        )
        return SimpleNamespace(
            world_size=world_size,
            rank=0,
            has_multicast=has_multicast,
            request=req,
            get_communicator=lambda: "comm",
        )

    @staticmethod
    def _sample_inputs(num_tokens: int, nvb: int = 8):
        dim = attn_res._DIM
        return (
            torch.ones((num_tokens, dim), dtype=torch.bfloat16),
            torch.full((num_tokens, dim), 2.0, dtype=torch.bfloat16),
            torch.ones((num_tokens, nvb, dim), dtype=torch.bfloat16),
            torch.ones((dim,), dtype=torch.bfloat16),
            torch.ones((dim,), dtype=torch.bfloat16),
        )

    def test_lease_arch_gating_and_semaphore_sizing(self):
        fake_lease = self._fake_lease()
        self.assertFalse(
            WorkspaceCapacity(
                push_slot_bytes=V2_PUSH_SLOT, pull_bytes=0, semaphores=19
            ).fits(fake_lease.request)
        )
        self.assertTrue(
            WorkspaceCapacity(
                push_slot_bytes=V2_PUSH_SLOT, pull_bytes=0, semaphores=20
            ).fits(fake_lease.request)
        )

        for sm, fusion_override, k31_opt, expected in (
            ((10, 0), None, False, False),
            ((10, 3), None, False, False),
            ((10, 7), None, False, True),
            ((10, 0), True, False, True),
            ((10, 3), True, False, True),
            ((9, 0), True, False, False),
            ((10, 3), None, True, True),
            ((10, 3), False, True, False),
            ((10, 7), False, False, False),
        ):
            with self.subTest(sm=sm, fusion=fusion_override, k31_opt=k31_opt):
                captured: list[WorkspaceRequest] = []
                ctx_stack = [
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(
                        k31_opt
                    ),
                    patch.object(
                        k3_ar_fusion,
                        "current_arch",
                        return_value=_FakeBlackwellArch(*sm),
                    ),
                    patch.object(
                        k3_ar_fusion.ctx,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_size=8, tp_group="tp_group"),
                    ),
                    patch(
                        "sglang.srt.distributed.device_communicators.symm_workspace.request_group_workspace",
                        side_effect=lambda _g, req: (captured.append(req), fake_lease)[
                            1
                        ],
                    ),
                    patch.object(attn_res_collective, "register_comm"),
                ]
                if fusion_override is not None:
                    ctx_stack.append(envs.SGLANG_K3_AR_FUSION.override(fusion_override))
                with (
                    ctx_stack[0],
                    ctx_stack[1],
                    ctx_stack[2],
                    ctx_stack[3],
                    ctx_stack[4],
                ):
                    if len(ctx_stack) == 6:
                        with ctx_stack[5]:
                            lease = k3_ar_fusion._attn_res_lamport_lease.__wrapped__()
                    else:
                        lease = k3_ar_fusion._attn_res_lamport_lease.__wrapped__()
                if expected:
                    self.assertIs(lease, fake_lease)
                    expected_semaphores = (
                        0
                        if sm == (10, 7)
                        else attn_res_collective.PULL_AR_MAX_SEMAPHORES
                    )
                    self.assertEqual(captured[0].semaphores, expected_semaphores)
                else:
                    self.assertIsNone(lease)

    def test_pull_ar_dispatch_opt_in_headroom_and_aliasing_guards(self):
        x, residual, bank, cw, ow = self._sample_inputs(num_tokens=320, nvb=8)

        # SM107 stays on its existing path even when SGLANG_K3_AR_FUSION is explicitly enabled.
        for fusion_override in (None, True):
            with self.subTest(sm107_fusion=fusion_override):
                ctx_stack = [
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.override(
                        False
                    ),
                    patch.object(
                        k3_ar_fusion,
                        "_attn_res_lamport_lease",
                        return_value=self._fake_lease(),
                    ),
                    patch.object(
                        k3_ar_fusion,
                        "current_arch",
                        return_value=_FakeBlackwellArch(10, 7, 148),
                    ),
                    patch.object(k3_ar_fusion, "find_mc_ptr", return_value=0xABCD0000),
                ]
                with ctx_stack[0], ctx_stack[1], ctx_stack[2], ctx_stack[3]:
                    if fusion_override is not None:
                        with envs.SGLANG_K3_AR_FUSION.override(fusion_override):
                            res = k3_ar_fusion.attn_res_all_reduce(
                                x, residual, bank, cw, ow, 8, 1e-6
                            )
                    else:
                        res = k3_ar_fusion.attn_res_all_reduce(
                            x, residual, bank, cw, ow, 8, 1e-6
                        )
                self.assertIsNone(res)

        def fake_pull_ar(
            world_size,
            in_x,
            _res,
            _bank,
            _cw,
            _ow,
            normed,
            prefix_out,
            _nvb,
            _eps,
            *,
            input_mc_ptr,
        ):
            self.assertIs(prefix_out, in_x)
            self.assertEqual(input_mc_ptr, 0xABCD0000)
            normed.copy_(in_x * float(world_size))
            return normed, prefix_out

        with (
            envs.SGLANG_K3_AR_FUSION.override(True),
            patch.object(
                k3_ar_fusion, "_attn_res_lamport_lease", return_value=self._fake_lease()
            ),
            patch.object(
                k3_ar_fusion,
                "current_arch",
                return_value=_FakeBlackwellArch(10, 3, 148),
            ),
            patch.object(k3_ar_fusion, "find_mc_ptr", return_value=0xABCD0000),
            patch.object(
                attn_res_collective, "attn_res_fused_pull_ar", side_effect=fake_pull_ar
            ),
        ):
            out = k3_ar_fusion.attn_res_all_reduce(x, residual, bank, cw, ow, 8, 1e-6)
            self.assertIsNotNone(out)
            normed, prefix = out
            self.assertIs(prefix, x)
            self.assertTrue(torch.equal(normed, torch.full_like(x, 8.0)))
            self.assertIsNone(
                k3_ar_fusion.attn_res_all_reduce(x, x, bank, cw, ow, 8, 1e-6)
            )
            self.assertIsNone(
                k3_ar_fusion.attn_res_all_reduce(x, x.view_as(x), bank, cw, ow, 8, 1e-6)
            )

        # Unsupported token count (e.g. T=1024) short-circuits before arch/pointer queries.
        x_1k, res_1k, bank_1k, cw_1k, ow_1k = self._sample_inputs(
            num_tokens=1024, nvb=8
        )
        with (
            envs.SGLANG_K3_AR_FUSION.override(True),
            patch.object(
                k3_ar_fusion, "_attn_res_lamport_lease", return_value=self._fake_lease()
            ),
            patch.object(
                k3_ar_fusion,
                "current_arch",
                return_value=_FakeBlackwellArch(10, 3, 148),
            ),
            patch.object(
                k3_ar_fusion,
                "find_mc_ptr",
                side_effect=AssertionError("find_mc_ptr should not run at T=1024"),
            ),
        ):
            self.assertIsNone(
                k3_ar_fusion.attn_res_all_reduce(
                    x_1k, res_1k, bank_1k, cw_1k, ow_1k, 8, 1e-6
                )
            )

        # Insufficient SM count after 8-SM headroom reservation falls back.
        with (
            envs.SGLANG_K3_AR_FUSION.override(True),
            patch.object(
                k3_ar_fusion, "_attn_res_lamport_lease", return_value=self._fake_lease()
            ),
            patch.object(
                k3_ar_fusion, "current_arch", return_value=_FakeBlackwellArch(10, 3, 9)
            ),
            patch.object(k3_ar_fusion, "find_mc_ptr", return_value=0xABCD0000),
        ):
            self.assertIsNone(
                k3_ar_fusion.attn_res_all_reduce(x, residual, bank, cw, ow, 8, 1e-6)
            )

        # Non-in-place prefix_out requires an explicit prefix_mc_ptr.
        out_buf = torch.empty_like(x)
        sep_prefix = torch.empty_like(x)
        with self.assertRaisesRegex(ValueError, "prefix_mc_ptr is required"):
            attn_res_collective.attn_res_fused_pull_ar(
                8,
                x,
                residual,
                bank,
                cw,
                ow,
                out_buf,
                sep_prefix,
                8,
                1e-6,
                input_mc_ptr=0x1000,
            )


if __name__ == "__main__":
    unittest.main()
