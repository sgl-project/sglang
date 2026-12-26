import unittest
from types import MethodType, SimpleNamespace

import torch
from transformers import PretrainedConfig

from sglang.srt.configs.minimax_vl import configure_minimax_m3_dspark
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.model_loader.loader import post_load_weights
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.dspark_minimax import (
    DSparkMiniMaxAttention,
    DSparkMiniMaxDraftModel,
)
from sglang.srt.runtime_context import get_context, get_parallel, get_platform
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="4-gpu-b200")


class Projection:
    def __init__(self, method, weight, scales, bias):
        self.quant_method = method
        self.weight = weight
        self.weight_scale_inv_swizzled = scales
        self.bias = bias

    def __call__(self, x):
        return self.quant_method.apply(self, x, self.bias), None


@unittest.skipUnless(
    torch.cuda.is_available() and get_platform().is_blackwell,
    "MXFP8 FlashInfer requires Blackwell",
)
class TestMiniMaxStackedKv(CustomTestCase):
    def test_cutedsl(self):
        self._check_backend("flashinfer_cutedsl")

    def test_cutlass(self):
        self._check_backend("flashinfer_cutlass")

    @torch.inference_mode()
    def _check_backend(self, backend):
        """Aligned swizzled KV tiles preserve layer order and partial-RoPE K/V."""
        from flashinfer import block_scale_interleave

        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", fp8_gemm_runner_backend=backend)
        )
        method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                use_mxfp8=True,
                weight_block_size=[1, 32],
            )
        )
        g = torch.Generator(device="cuda").manual_seed(42)
        for q_size, hidden in ((1024, 6144), (128, 160)):
            layers = []
            for _ in range(5):
                n = q_size + 256
                weight = torch.randn(n, hidden, device="cuda", generator=g).to(
                    torch.float8_e4m3fn
                )
                scales = torch.randint(
                    121,
                    129,
                    (n, hidden // 32),
                    device="cuda",
                    generator=g,
                    dtype=torch.uint8,
                )
                norm = GemmaRMSNorm(128, eps=1e-6).to(
                    device="cuda", dtype=torch.bfloat16
                )
                norm.weight.copy_(torch.randn(128, device="cuda", generator=g))
                attn = SimpleNamespace(
                    qkv_proj=Projection(
                        method, weight, block_scale_interleave(scales), None
                    ),
                    q_size=q_size,
                    kv_size=128,
                    num_kv_heads=1,
                    head_dim=128,
                    k_norm=norm,
                    rotary_emb=get_rope(
                        128,
                        rotary_dim=64,
                        max_position=4096,
                        base=10000.0,
                        is_neox_style=True,
                    ).cuda(),
                )
                for name in ("kv_proj_only", "apply_k_norm", "apply_k_rope"):
                    setattr(
                        attn,
                        name,
                        MethodType(getattr(DSparkMiniMaxAttention, name), attn),
                    )
                layers.append(SimpleNamespace(self_attn=attn))
            model = SimpleNamespace(layers=layers)
            stacked = DSparkMiniMaxDraftModel._stacked_ctx_kv_params(model)
            self.assertIsNotNone(stacked)
            for rows in (1, 8, 64, 512):
                with self.subTest(hidden=hidden, rows=rows):
                    x = torch.randn(
                        rows, hidden, device="cuda", dtype=torch.bfloat16, generator=g
                    )
                    positions = torch.arange(rows, device="cuda") + 17
                    ks, vs = DSparkMiniMaxDraftModel._project_ctx_kv_stacked(
                        model, ctx_hidden=x, positions=positions, stacked=stacked
                    )
                    for layer, k, v in zip(layers, ks, vs):
                        attn = layer.self_attn
                        rk, rv = attn.kv_proj_only(x)
                        rk = attn.apply_k_rope(positions, attn.apply_k_norm(rk))
                        torch.testing.assert_close(k.flatten(1), rk, rtol=0, atol=0)
                        torch.testing.assert_close(v.flatten(1), rv, rtol=0, atol=0)
            for attr, value in (("q_size", 64), ("kv_size", 32)):
                original = getattr(layers[0].self_attn, attr)
                setattr(layers[0].self_attn, attr, value)
                model._mxfp8_ctx_kv_cache = False
                self.assertIsNone(DSparkMiniMaxDraftModel._stacked_ctx_kv_params(model))
                setattr(layers[0].self_attn, attr, original)
            layers[0].self_attn.qkv_proj.bias = torch.zeros(n, device="cuda")
            model._mxfp8_ctx_kv_cache = False
            self.assertIsNone(DSparkMiniMaxDraftModel._stacked_ctx_kv_params(model))


class TestMiniMaxDraftWeightUpdate(CustomTestCase):
    def draft(self, device):
        config = configure_minimax_m3_dspark(
            PretrainedConfig(
                vocab_size=64,
                hidden_size=32,
                head_dim=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                rotary_dim=8,
                rope_theta=10000,
                max_position_embeddings=128,
                sliding_window=16,
                rms_norm_eps=1e-6,
                use_gemma_norm=True,
                hidden_act="silu",
                dflash_config={
                    "num_hidden_layers": 2,
                    "num_target_layers": 6,
                    "target_layer_ids": [1, 5],
                    "layer_types": ["sliding_attention"] * 2,
                },
                dspark_use_dense_ffn=True,
                dspark_ffn_hidden_size=256,
                dspark_block_size=7,
                dspark_markov_rank=16,
                dspark_noise_token_id=1,
            )
        )
        with (
            get_context().override_server_args(),
            get_parallel().override(
                tp_size=1,
                tp_group=SimpleNamespace(rank_in_group=0, world_size=1),
                attn_tp_size=1,
                attn_tp_rank=0,
            ),
            set_default_torch_dtype(torch.bfloat16),
            torch.device(device),
        ):
            return DSparkMiniMaxDraftModel(config)

    def test_draft_runs_the_hook_of_loaders_that_skip_load_weights(self):
        """Dummy and pre-sharded loads fill the parameters themselves, then call
        post_load_weights; the draft raised there and the server never started."""
        post_load_weights(self.draft("meta"))

    def test_context_kv_write_follows_weights_written_in_place(self):
        """A P2P refit writes the parameters itself and then only runs
        post_load_weights; a direct update runs neither load hook. The next
        context KV write must project with the new weights either way."""
        model = self.draft("cpu")
        attn = model.layers[0].self_attn
        pool = MHATokenToKVPool(
            size=8,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=attn.num_kv_heads,
            head_dim=attn.head_dim,
            layer_num=len(model.layers),
            device="cpu",
            enable_memory_saver=False,
        )
        hidden = torch.ones(1, model.config.hidden_size, dtype=torch.bfloat16)

        def p2p_refit(weights):
            for name, param in model.named_parameters():
                param.data.copy_(weights[name])
            post_load_weights(model)

        def direct_update(weights):
            _model_load_weights_direct(model, list(weights.items()))

        for value, update in enumerate((p2p_refit, p2p_refit, direct_update), start=1):
            with self.subTest(value=value, update=update.__name__):
                update(
                    {
                        name: torch.full_like(param, value)
                        for name, param in model.named_parameters()
                    }
                )
                bundle = model._fused_kv_write_bundle(pool)
                per_layer = [
                    kv
                    for layer in model.layers
                    for kv in layer.self_attn.kv_proj_only(hidden)
                ]
                self.assertTrue(
                    torch.equal(bundle.project(hidden), torch.cat(per_layer, dim=-1))
                )
                self.assertTrue(
                    torch.equal(
                        bundle.k_norm_weights,
                        torch.stack(model._fused_k_norm_weights()),
                    )
                )


if __name__ == "__main__":
    unittest.main()
