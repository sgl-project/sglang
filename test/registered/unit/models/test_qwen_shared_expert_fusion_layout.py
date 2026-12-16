"""What a Qwen-family MoE block builds for its shared expert.

The shared-expert layout is resolved once per model from the entry class, and
the block is then built under it the way each family builds it. Each case
pins the platform and the launch choices, and checks how many shared experts
the block fuses, how wide its router output is, whether it keeps a standalone
shared expert, and whether the model treats fusion as disabled.
"""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import Qwen2MoeConfig

from sglang.srt.configs.qwen3_5 import Qwen3_5MoeConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    initialize_moe_config,
    resolve_shared_experts_config,
)
from sglang.srt.models import qwen2_moe, qwen3_5, qwen3_5_text
from sglang.srt.models.qwen2_moe import Qwen2MoeForCausalLM, Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_TOP_K = 2
_NUM_EXPERTS = 4

# Module-level platform facts the Qwen fusion decision reads.
_PLATFORMS = {
    "cuda": dict(cuda=True, hip=False, aiter=False),
    "hip": dict(cuda=False, hip=True, aiter=False),
    "aiter": dict(cuda=False, hip=True, aiter=True),
    "cpu": dict(cuda=False, hip=False, aiter=False),
}


def _text_kwargs(shared_intermediate_size):
    return dict(
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_hidden_layers=2,
        num_experts=_NUM_EXPERTS,
        num_experts_per_tok=_TOP_K,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=shared_intermediate_size,
    )


def _qwen3_next_config(shared_intermediate_size=8):
    return Qwen3NextConfig(
        architectures=["Qwen3NextForCausalLM"],
        **_text_kwargs(shared_intermediate_size),
    )


def _qwen3_5_config(shared_intermediate_size=8):
    return Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config=_text_kwargs(shared_intermediate_size),
    )


def _qwen3_5_text_config(shared_intermediate_size=8):
    return _qwen3_5_config(shared_intermediate_size).text_config


def _qwen3_next_block(config, *, is_nextn=False):
    return Qwen2MoeSparseMoeBlock(
        layer_id=0,
        config=config,
        quant_config=None,
        is_nextn=is_nextn,
        reduce_results=False,
    )


def _qwen3_5_block(config):
    return Qwen2MoeSparseMoeBlock(
        layer_id=0,
        config=config,
        quant_config=None,
        reduce_results=False,
    )


def _qwen2_block(config):
    return Qwen2MoeSparseMoeBlock(
        layer_id=0, config=config, quant_config=None, reduce_results=False
    )


class TestQwenSharedExpertFusionLayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        initialize_moe_config()
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )

    @contextlib.contextmanager
    def _platform(self, name):
        facts = _PLATFORMS[name]
        with (
            patch.object(qwen2_moe, "_is_cuda", facts["cuda"]),
            patch.object(qwen2_moe, "_is_hip", facts["hip"]),
            patch.object(qwen2_moe, "_use_aiter", facts["aiter"]),
            patch.object(qwen3_5, "_is_cuda", facts["cuda"]),
            patch.object(qwen3_5, "_is_hip", facts["hip"]),
            patch.object(qwen3_5, "_use_aiter", facts["aiter"]),
        ):
            yield

    @contextlib.contextmanager
    def _per_rank_shared_slots_under_ep(self):
        # An all-to-all backend that gives each EP rank its own shared slots,
        # and that the checkpoint gate itself does not reject.
        with (
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            get_parallel().override(
                tp_size=2, attn_tp_size=2, moe_ep_size=2, moe_tp_size=1
            ),
        ):
            yield

    def _build(
        self, entry_class, hf_config, build_block, block_config=None, quant_config=None
    ):
        """Resolve the layout for ``entry_class`` and build one block under it.

        Also returns whether the model treats fusion as disabled: Qwen3.5
        layers read that through ``_disable_shared_experts_fusion`` (it also
        picks their alternate stream); the other families only through the
        layout.
        """
        layout = resolve_shared_experts_config(entry_class, hf_config, quant_config)
        with get_model().override(shared_experts=layout):
            block = build_block(block_config or hf_config)
            if build_block is _qwen3_5_block:
                model_disabled = qwen3_5._disable_shared_experts_fusion()
            else:
                model_disabled = layout.fusion_disabled
        return layout, block, model_disabled

    def _assert_block(self, block, *, fused, disabled, model_disabled):
        self.assertEqual(block.num_fused_shared_experts, fused)
        self.assertEqual(block.enable_shared_expert_fusion, fused > 0)
        # The router emits routed columns only; a fused shared column is
        # appended by the block after routing.
        self.assertEqual(block.topk.topk_config.top_k, _TOP_K)
        self.assertEqual(block.topk.topk_config.num_shared_topk_slots, 0)
        self.assertEqual(block.experts.top_k, _TOP_K + fused)
        self.assertEqual(block.experts.num_experts, _NUM_EXPERTS + fused)
        self.assertEqual(block.shared_expert is None, fused > 0)
        self.assertEqual(model_disabled, disabled)

    def _check(
        self,
        entry_class,
        hf_config,
        build_block,
        *,
        fused,
        disabled,
        block_config=None,
        quant_config=None,
    ):
        layout, block, model_disabled = self._build(
            entry_class, hf_config, build_block, block_config, quant_config
        )
        # The model's layout, not the block, decides the count.
        self.assertEqual(layout.num_fused_shared_experts, fused)
        self._assert_block(
            block, fused=fused, disabled=disabled, model_disabled=model_disabled
        )

    # Qwen3-Next: fuses on CUDA and on ROCm with aiter.

    def test_qwen3_next_fuses_on_cuda_and_aiter(self):
        for platform in ("cuda", "aiter"):
            with self.subTest(platform=platform), self._platform(platform):
                self._check(
                    Qwen3NextForCausalLM,
                    _qwen3_next_config(),
                    _qwen3_next_block,
                    fused=1,
                    disabled=False,
                )

    def test_qwen3_next_mtp_draft_fuses_like_target(self):
        with self._platform("cuda"):
            self._check(
                Qwen3NextForCausalLMMTP,
                _qwen3_next_config(),
                lambda config: _qwen3_next_block(config, is_nextn=True),
                fused=1,
                disabled=False,
            )

    def test_qwen3_next_without_fusing_platform_keeps_shared_expert(self):
        for platform in ("cpu", "hip"):
            with self.subTest(platform=platform), self._platform(platform):
                self._check(
                    Qwen3NextForCausalLM,
                    _qwen3_next_config(),
                    _qwen3_next_block,
                    fused=0,
                    disabled=False,
                )

    def test_qwen3_next_unfusable_checkpoint_keeps_shared_expert(self):
        # Shared and routed intermediate sizes differ.
        with self._platform("cuda"):
            self._check(
                Qwen3NextForCausalLM,
                _qwen3_next_config(shared_intermediate_size=16),
                _qwen3_next_block,
                fused=0,
                disabled=True,
            )

    def test_qwen3_next_per_rank_shared_slots_under_ep_keep_shared_expert(self):
        with self._platform("cuda"), self._per_rank_shared_slots_under_ep():
            self._check(
                Qwen3NextForCausalLM,
                _qwen3_next_config(),
                _qwen3_next_block,
                fused=0,
                disabled=False,
            )
        # The same backend without expert parallelism fuses.
        with (
            self._platform("cuda"),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
        ):
            self._check(
                Qwen3NextForCausalLM,
                _qwen3_next_config(),
                _qwen3_next_block,
                fused=1,
                disabled=False,
            )

    def test_qwen3_next_load_balancer_shared_routing_stays_off(self):
        observed = []
        fake_pipeline = SimpleNamespace(
            capabilities=SimpleNamespace(
                routes_shared_expert=True, requires_post_topk_routing=False
            ),
            is_applicable=lambda cfg: (observed.append(cfg), None)[1],
        )
        fake_sglang_adapter = SimpleNamespace(
            to_deployment_config=lambda _ctx, *, routes_shared_expert: SimpleNamespace(
                routes_shared_expert=routes_shared_expert
            )
        )
        fake_adapters = SimpleNamespace(sglang=fake_sglang_adapter)
        with (
            self._platform("cuda"),
            patch(
                "sglang.srt.eplb.moe_load_balancer_glue.get_configured_moe_load_balancer_pipeline",
                return_value=fake_pipeline,
            ),
            patch.dict(
                sys.modules,
                {
                    "evenmoe": SimpleNamespace(adapters=fake_adapters),
                    "evenmoe.adapters": fake_adapters,
                    "evenmoe.adapters.sglang": fake_sglang_adapter,
                },
            ),
        ):
            layout, block, _ = self._build(
                Qwen3NextForCausalLM, _qwen3_next_config(), _qwen3_next_block
            )
        self.assertFalse(observed[0].routes_shared_expert)
        self.assertFalse(layout.routed_by_load_balancer)
        self.assertFalse(block.topk.topk_config.shared_experts.routed_by_load_balancer)
        self.assertEqual(block.num_fused_shared_experts, 1)

    def test_quantization_method_can_veto_fusion(self):
        """A quantization method that keeps the shared expert out of the
        routed experts' scheme vetoes fusion for the whole model."""
        cases = (
            (Qwen3NextForCausalLM, "cuda", _qwen3_next_config(), None),
            (
                Qwen3_5MoeForConditionalGeneration,
                "aiter",
                _qwen3_5_config(),
                _qwen3_5_text_config(),
            ),
        )
        for entry_class, platform, hf_config, block_config in cases:
            for can_fuse in (True, False):
                with (
                    self.subTest(entry=entry_class.__name__, can_fuse=can_fuse),
                    self._platform(platform),
                ):
                    self._check(
                        entry_class,
                        hf_config,
                        (_qwen3_next_block if block_config is None else _qwen3_5_block),
                        block_config=block_config,
                        quant_config=SimpleNamespace(
                            can_fuse_shared_expert=lambda: can_fuse
                        ),
                        fused=1 if can_fuse else 0,
                        disabled=not can_fuse,
                    )

    # Qwen3.5: fuses only on ROCm with aiter.

    def test_qwen3_5_fuses_on_aiter_only(self):
        for platform, fused in (("aiter", 1), ("hip", 0), ("cuda", 0), ("cpu", 0)):
            with self.subTest(platform=platform), self._platform(platform):
                self._check(
                    Qwen3_5MoeForConditionalGeneration,
                    _qwen3_5_config(),
                    _qwen3_5_block,
                    block_config=_qwen3_5_text_config(),
                    fused=fused,
                    disabled=False,
                )

    def test_qwen3_5_entry_classes_fuse_alike(self):
        cases = (
            (qwen3_5.Qwen3_5MoeForCausalLM, _qwen3_5_text_config()),
            (qwen3_5_text.Qwen3_5MoeForCausalLM, _qwen3_5_text_config()),
            (Qwen3_5ForCausalLMMTP, _qwen3_5_config()),
        )
        for entry_class, hf_config in cases:
            with self.subTest(entry=entry_class.__module__), self._platform("aiter"):
                self._check(
                    entry_class,
                    hf_config,
                    _qwen3_5_block,
                    block_config=_qwen3_5_text_config(),
                    fused=1,
                    disabled=False,
                )

    def test_qwen3_5_unfusable_checkpoint_on_rocm_disables_fusion(self):
        with self._platform("aiter"):
            self._check(
                Qwen3_5MoeForConditionalGeneration,
                _qwen3_5_config(shared_intermediate_size=16),
                _qwen3_5_block,
                block_config=_qwen3_5_text_config(shared_intermediate_size=16),
                fused=0,
                disabled=True,
            )

    def test_qwen3_5_cutedsl_allreduce_fusion_disables_fusion(self):
        for platform in ("aiter", "cuda"):
            with (
                self.subTest(platform=platform),
                self._platform(platform),
                get_exec().comm.override(flashinfer_allreduce_fusion_backend="cutedsl"),
            ):
                self._check(
                    Qwen3_5MoeForConditionalGeneration,
                    _qwen3_5_config(),
                    _qwen3_5_block,
                    block_config=_qwen3_5_text_config(),
                    fused=0,
                    disabled=True,
                )

    def test_qwen3_5_launch_flag_disables_fusion(self):
        with (
            get_context().override_server_args(
                model_path="dummy", device="cpu", disable_shared_experts_fusion=True
            ),
            self._platform("aiter"),
        ):
            self._check(
                Qwen3_5MoeForConditionalGeneration,
                _qwen3_5_config(),
                _qwen3_5_block,
                block_config=_qwen3_5_text_config(),
                fused=0,
                disabled=True,
            )

    def test_qwen3_5_per_rank_shared_slots_under_ep_keep_shared_expert(self):
        with self._platform("aiter"), self._per_rank_shared_slots_under_ep():
            self._check(
                Qwen3_5MoeForConditionalGeneration,
                _qwen3_5_config(),
                _qwen3_5_block,
                block_config=_qwen3_5_text_config(),
                fused=0,
                disabled=False,
            )

    # Qwen2-MoE never fuses.

    def test_qwen2_moe_never_fuses(self):
        for platform in ("cuda", "aiter"):
            with self.subTest(platform=platform), self._platform(platform):
                config = Qwen2MoeConfig(
                    architectures=["Qwen2MoeForCausalLM"],
                    **_text_kwargs(8),
                )
                self._check(
                    Qwen2MoeForCausalLM,
                    config,
                    _qwen2_block,
                    fused=0,
                    disabled=False,
                )


if __name__ == "__main__":
    unittest.main()
