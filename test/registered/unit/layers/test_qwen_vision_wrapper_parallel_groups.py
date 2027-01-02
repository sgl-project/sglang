"""Qwen vision wrappers and generation helpers retain their placement policies."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import (
    load_projection,
    parallel_scope,
    publish,
    rank_size,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, stage="weekly", runner_config="cpu")


def group_kwargs(cls, group):
    return {} if group is None else dict(parallel_group=group)


def build_qwen(model, group=None, *, replicated=False, width=32, quant_config=None):
    options = dict(quant_config=quant_config, use_data_parallel=replicated)
    if model.startswith("qwen25"):
        from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLMLP

        module = Qwen2_5_VLMLP(
            width,
            2 * width,
            bias=True,
            fuse_gate_up=model == "qwen25_fused",
            **options,
            **group_kwargs(Qwen2_5_VLMLP, group),
        )
        layers = (
            (module.gate_up_proj, module.down_proj)
            if module.fuse_gate_up
            else (module.gate_proj, module.up_proj, module.down_proj)
        )
    elif model == "qwen3_mlp":
        from sglang.srt.models.qwen3_vl import Qwen3_VisionMLP

        module = Qwen3_VisionMLP(
            width,
            2 * width,
            bias=True,
            **options,
            **group_kwargs(Qwen3_VisionMLP, group),
        )
        layers = (module.linear_fc1, module.linear_fc2)
    elif model == "qwen3_merger":
        from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionPatchMerger

        module = Qwen3VLMoeVisionPatchMerger(
            width,
            width,
            2 * width,
            spatial_merge_size=1,
            **options,
            **group_kwargs(Qwen3VLMoeVisionPatchMerger, group),
        )
        layers = (module.linear_fc1, module.linear_fc2)
    else:
        raise ValueError(model)
    return module, layers


class TestQwenVisionWrapperGroups(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_pipeline_vision_placement_requires_explicit_opt_in(self):
        """A derived wrapper may still need its tower on a later stage."""
        from sglang.srt.models import qwen3_vl
        from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration

        class DerivedVL(qwen3_vl.Qwen3VLForConditionalGeneration):
            pass

        publish(
            ServerArgs(model_path="dummy", device="cpu", pp_size=3),
            role="test",
            ranks=SpawnRanks(world_rank=1),
        )
        pp = SimpleNamespace(world_size=3, is_first_rank=False, is_last_rank=False)
        config = SimpleNamespace(
            text_config=SimpleNamespace(vocab_size=64, rope_scaling={}),
            vision_config=SimpleNamespace(deepstack_visual_indexes=[0]),
        )
        with (
            parallel_scope(pp_group=pp),
            patch.object(qwen3_vl, "Qwen3VLMoeVisionModel", torch.nn.Identity),
        ):
            for cls, keep in (
                (qwen3_vl.Qwen3VLForConditionalGeneration, False),
                (Qwen3VLMoeForConditionalGeneration, False),
                (DerivedVL, True),
            ):
                model = cls(config, language_model_cls=torch.nn.Identity)
                self.assertEqual(model.visual is not None, keep, cls.__name__)
                self.assertEqual(model.get_num_deepstack_embeddings(), 1)

    def test_native_projection_math_loaders_and_flags(self):
        for dp in (1, 2):
            reset_context()
            server = ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=4,
                attn_dp_size=dp,
                mm_attention_backend="sdpa",
            )
            publish(server, role="test", ranks=SpawnRanks(world_rank=3))
            initialize_dp_attention_flags(server)
            tp, attn = Mock(), Mock()
            tp.all_reduce.side_effect = lambda x: x * 2
            attn.all_reduce.side_effect = lambda x: x * 3
            for model in (
                "qwen25_fused",
                "qwen25_split",
                "qwen3_mlp",
                "qwen3_merger",
            ):
                for group, replicated in (
                    (None, False),
                    (None, True),
                    ("tp", False),
                    ("attn_tp", False),
                    ("replicated", False),
                ):
                    with self.subTest(
                        dp=dp, model=model, group=group, replicated=replicated
                    ):
                        module, layers = build_qwen(model, group, replicated=replicated)
                        selected = (
                            "replicated"
                            if replicated
                            else group
                            or ("attn_tp" if model.startswith("qwen3") else "tp")
                        )
                        expected_rank, expected_size = (
                            (0, 1)
                            if selected == "replicated"
                            else (3, 4)
                            if selected == "tp"
                            else (3 % (4 // dp), 4 // dp)
                        )
                        self.assertIs(module.tp_group, layers[0].tp_group)
                        self.assertFalse(hasattr(module, "tp_rank"))
                        self.assertFalse(hasattr(module, "tp_size"))
                        for index, layer in enumerate(layers):
                            weight, bias = load_projection(layer)
                            row = isinstance(layer, RowParallelLinear)
                            inputs = (
                                torch.arange(2 * weight.shape[1]).reshape(2, -1).float()
                                / 64
                            )
                            expected = F.linear(
                                inputs,
                                weight,
                                bias if not row or expected_rank == 0 else None,
                            )
                            dp_reduce = row and layer.use_dp_attention_reduce
                            if row and expected_size > 1:
                                expected *= 3 if dp_reduce else 2
                            tp.all_reduce.reset_mock()
                            attn.all_reduce.reset_mock()
                            with (
                                parallel_scope(tp_group=tp, attn_tp_group=attn),
                                patch(
                                    "sglang.srt.layers.linear.is_allocation_symmetric",
                                    return_value=False,
                                ),
                                patch(
                                    "sglang.srt.layers.linear.use_symmetric_memory",
                                    return_value=nullcontext(),
                                ) as allocator,
                            ):
                                actual = layer(inputs)[0]
                                torch.testing.assert_close(actual, expected)
                                if row:
                                    allocator.assert_called_once_with(
                                        attn
                                    ) if dp_reduce else allocator.assert_called_once_with(
                                        tp, disabled=True
                                    )
                                else:
                                    allocator.assert_not_called()
                                self.assertEqual(
                                    tp.all_reduce.call_count,
                                    int(row and expected_size > 1 and not dp_reduce),
                                )
                                self.assertEqual(
                                    attn.all_reduce.call_count,
                                    int(row and expected_size > 1 and dp_reduce),
                                )
                            self.assertEqual(
                                (
                                    rank_size(layer)[0],
                                    rank_size(layer)[1],
                                ),
                                (expected_rank, expected_size),
                            )
                        if model == "qwen25_split":
                            self.assertEqual(
                                isinstance(module.down_proj, ReplicatedLinear),
                                expected_size == 1,
                            )


if __name__ == "__main__":
    unittest.main()
