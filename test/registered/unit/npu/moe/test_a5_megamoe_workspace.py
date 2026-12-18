import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@contextmanager
def reserve_environment(
    *, override=6, arch35=True, backend=MoeA2ABackend.ASCEND_OPS, prefill="fused_op"
):
    group = Mock()
    buffers = {}
    with (
        envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB.override(override),
        patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=arch35
        ),
        patch("sglang.srt.layers.moe.utils.get_moe_a2a_backend", return_value=backend),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_ascend_ops_config",
            return_value=AscendOpsConfig(prefill=prefill),
        ),
        patch.object(
            mega_moe,
            "get_parallel",
            return_value=SimpleNamespace(
                moe_ep_group=SimpleNamespace(device_group=group)
            ),
        ),
        patch.object(
            mega_moe, "get_resources", return_value=SimpleNamespace(buffers=buffers)
        ),
    ):
        yield group, buffers


class TestStartupReserve(unittest.TestCase):
    def test_explicit_override_only_until_provider_allocation(self):
        with reserve_environment() as (group, buffers):
            model = Mock()
            self.assertEqual(
                mega_moe.prepare_arch35_workspace(
                    model, "cpu", allow_preallocation=True
                ),
                6,
            )
            buffers[mega_moe._BUFFER_NAME] = {group: object()}
            self.assertEqual(
                mega_moe.prepare_arch35_workspace(
                    model, "cpu", allow_preallocation=True
                ),
                0,
            )
            model.modules.assert_not_called()

    def test_provider_allocation_uses_loaded_geometry_and_is_reused(self):
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization import moe_methods
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops

        override = envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB
        with reserve_environment() as (group, buffers):
            override.clear()
            group._get_backend.return_value.get_hccl_comm_name.return_value = "ep"
            config = SimpleNamespace(
                num_experts=256, hidden_size=6144, intermediate_size_per_partition=2048
            )
            dispatcher = SimpleNamespace(
                ep_group=group, _fused_buffer_capacity=8192, top_k=8
            )

            class W4A4Kernel:
                pass

            model = Mock()
            model.modules.return_value = [
                SimpleNamespace(
                    dispatcher=dispatcher,
                    moe_runner_config=config,
                    w2_kernel=W4A4Kernel(),
                )
            ]
            allocate = Mock(return_value=SimpleNamespace(ccl_buffer_size=6 << 30))
            with (
                patch.object(ascend_ops, "AscendOpsDispatcher", SimpleNamespace),
                patch.object(moe_methods, "NPUW4A4MXFP4MoEMethod", W4A4Kernel),
                patch(
                    "sglang.srt.hardware_backend.npu.quantization.dtype_utils._get_float4_e2m1fn_x2_dtype",
                    return_value=296,
                ),
                patch.object(
                    mega_moe,
                    "get_buffer",
                    side_effect=lambda k, f: buffers.setdefault(k, f()),
                ),
                patch.object(mega_moe, "_mega_moe_ops", return_value=(None, allocate)),
                patch.object(torch.distributed, "get_rank", return_value=0),
            ):
                device = torch.device("cpu")
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        model, device, allow_preallocation=False
                    ),
                    0,
                )
                model.modules.assert_not_called()
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        model, device, allow_preallocation=True
                    ),
                    0,
                )
                allocate.assert_called_once()
                self.assertIs(
                    mega_moe._get_symm_buffer(device, config, group, 8192, 8, 4, 296),
                    allocate.return_value,
                )
            allocate.assert_called_once_with(
                group,
                num_experts=256,
                num_max_tokens_per_rank=8192,
                num_topk=8,
                hidden=6144,
                intermediate_hidden=2048,
                max_recv_token_num=0,
                dispatch_quant_mode=4,
                dispatch_quant_out_dtype=296,
            )

    def test_negative_override_is_rejected(self):
        with (
            reserve_environment(override=-1),
            self.assertRaisesRegex(ValueError, "nonnegative"),
        ):
            mega_moe.prepare_arch35_workspace(None, "cpu", allow_preallocation=True)

    def test_off_without_arch35_fused_ascend_ops(self):
        cases = (
            dict(override=0),
            dict(override=6, arch35=False),
            dict(override=6, backend=MoeA2ABackend.DEEPEP),
            dict(override=6, prefill="allgather"),
        )
        for case in cases:
            with self.subTest(**case), reserve_environment(**case):
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        None, "cpu", allow_preallocation=True
                    ),
                    0,
                )


class TestRankLocalPrefillCapacity(unittest.TestCase):
    def test_bound_requires_sliced_rows_in_every_fused_ffn_variant(self):
        from sglang.srt.layers.layer_boundary.layout import TokenAxis
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops

        cases = (
            (16384, 4096, True, False, False, 2048, 4096),
            (32768, 4096, True, False, False, 4096, 4096),
            (32769, 8192, True, False, False, 4097, 8192),
            (32768, 4096, False, False, False, 32768, 32768),
            (32768, 4096, True, True, False, 32768, 32768),
            (32768, 4096, True, False, True, 32768, 32768),
        )
        for full, decode, sliced, mixed, resident, prefill, shared in cases:
            with (
                self.subTest(
                    full=full,
                    decode=decode,
                    sliced=sliced,
                    mixed=mixed,
                    resident=resident,
                ),
                reserve_environment() as (group, buffers),
            ):
                ep = SimpleNamespace(
                    device_group=group,
                    world_size=8,
                    rank_in_group=0,
                    ranks=list(range(8)),
                )
                parallel = SimpleNamespace(
                    moe_ep_group=ep,
                    attn_tp_group=ep,
                    tp_group=ep,
                    attn_tp_size=8,
                    dcp_size=8,
                    moe_ep_size=8,
                    attn_cp_size=1,
                    attn_dp_enabled=False,
                    moe_tp_size=1,
                )
                config = MoeRunnerConfig(
                    num_experts=256,
                    num_local_experts=32,
                    top_k=8,
                    hidden_size=6144,
                    is_gated=True,
                )
                with (
                    patch.object(ascend_ops, "get_parallel", return_value=parallel),
                    patch.object(mega_moe, "get_parallel", return_value=parallel),
                    patch.object(
                        ascend_ops, "max_prefill_buffer_tokens", return_value=full
                    ),
                    patch(
                        "sglang.srt.runtime_context.get_schedule",
                        return_value=SimpleNamespace(
                            chunked_prefill_size=full,
                            enable_mixed_chunk=mixed,
                        ),
                    ),
                    patch.object(
                        ascend_ops, "is_dp_attention_enabled", return_value=False
                    ),
                    envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(
                        decode
                    ),
                ):
                    dispatcher = ascend_ops.AscendOpsDispatcher(
                        config, AscendOpsConfig(prefill="fused_op", decode="fused_op")
                    )
                    experts = SimpleNamespace(dispatcher=dispatcher)
                    sliced_path = SimpleNamespace(
                        entry=SimpleNamespace(
                            input_rows=SimpleNamespace(sharded={TokenAxis.ATTN_TP})
                        )
                    )
                    alternate_path = (
                        sliced_path
                        if sliced
                        else SimpleNamespace(
                            entry=SimpleNamespace(
                                input_rows=SimpleNamespace(sharded=set())
                            )
                        )
                    )
                    layer = SimpleNamespace(
                        mlp=SimpleNamespace(experts=experts),
                        ffn_boundary=SimpleNamespace(
                            plan=SimpleNamespace(
                                paths={
                                    "ordinary": sliced_path,
                                    "fallback": alternate_path,
                                }
                            )
                        ),
                    )
                    model = SimpleNamespace(modules=lambda: (layer, experts))
                    if resident:
                        buffers[mega_moe._BUFFER_NAME] = {group: object()}
                    mega_moe.configure_arch35_prefill_capacity(
                        model, eager_prefill=True
                    )
                    self.assertEqual(dispatcher._fused_prefill_capacity, prefill)
                    self.assertEqual(dispatcher._fused_buffer_capacity, shared)

                    for is_prefill, capacity in ((True, prefill), (False, decode)):
                        empty_ids = torch.empty((0, 8), dtype=torch.int32)
                        weights = torch.empty((0, 8))
                        empty = torch.empty((0, 1))
                        result = dispatcher._dispatch_fused_op(
                            empty, weights, empty_ids, is_prefill
                        )
                        self.assertEqual(result.forward_state.buffer_capacity, shared)
                        self.assertEqual(
                            result.forward_state.phase,
                            "prefill" if is_prefill else "decode",
                        )
                        padded, _, _, _ = mega_moe._prepare_inputs(
                            empty, empty_ids, weights, shared, is_arch35=True
                        )
                        self.assertEqual(padded.shape[0], 1)
                        with self.assertRaisesRegex(
                            ValueError, f"capacity of {capacity}"
                        ):
                            dispatcher._dispatch_fused_op(
                                torch.empty((capacity + 1, 1)),
                                weights,
                                empty_ids,
                                is_prefill,
                            )


if __name__ == "__main__":
    unittest.main()
