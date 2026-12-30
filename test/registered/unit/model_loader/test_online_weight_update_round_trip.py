"""GPU round-trip acceptance tests for online weight updates.

Verifies the online weight-update acceptance contract (load A -> update to B
through session/IPC paths -> compare parameters, data_ptr stability, and forward
logits against a fresh cold load of B), including split-bucket updates, partial
layer updates, and shared target/draft weights.
"""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from transformers import Qwen3Config

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.dp_attention import initialize_dp_attention
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader.loader import DefaultModelLoader, QuantizedRLModelLoader
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _make_tensor(shape, version: int) -> torch.Tensor:
    base = (
        torch.arange(math.prod(shape), device="cuda").reshape(shape) % 31 - 15
    ).float() / 64
    if len(shape) == 2:
        base *= ((torch.arange(shape[0], device="cuda") + version) % 17 + 1)[:, None]
        base *= (torch.arange(shape[1], device="cuda") // max(shape[1] // 4, 1) + 1)[
            None, :
        ]
    return (base + version / 128).to(torch.bfloat16)


def _qwen3_checkpoint(
    version: int, num_layers: int = 2
) -> list[tuple[str, torch.Tensor]]:
    weights = [
        ("model.embed_tokens.weight", _make_tensor((512, 512), version)),
        ("lm_head.weight", _make_tensor((512, 512), version)),
        ("model.norm.weight", _make_tensor((512,), version)),
    ]
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}"
        layer_version = version + layer * 3
        weights.extend(
            [
                (
                    f"{prefix}.input_layernorm.weight",
                    _make_tensor((512,), layer_version),
                ),
                (
                    f"{prefix}.post_attention_layernorm.weight",
                    _make_tensor((512,), layer_version),
                ),
                (
                    f"{prefix}.self_attn.q_proj.weight",
                    _make_tensor((512, 512), layer_version),
                ),
                (
                    f"{prefix}.self_attn.k_proj.weight",
                    _make_tensor((128, 512), layer_version),
                ),
                (
                    f"{prefix}.self_attn.v_proj.weight",
                    _make_tensor((128, 512), layer_version),
                ),
                (
                    f"{prefix}.self_attn.o_proj.weight",
                    _make_tensor((512, 512), layer_version),
                ),
                (
                    f"{prefix}.self_attn.q_norm.weight",
                    _make_tensor((64,), layer_version),
                ),
                (
                    f"{prefix}.self_attn.k_norm.weight",
                    _make_tensor((64,), layer_version),
                ),
                (
                    f"{prefix}.mlp.gate_proj.weight",
                    _make_tensor((1024, 512), layer_version),
                ),
                (
                    f"{prefix}.mlp.up_proj.weight",
                    _make_tensor((1024, 512), layer_version),
                ),
                (
                    f"{prefix}.mlp.down_proj.weight",
                    _make_tensor((512, 1024), layer_version),
                ),
            ]
        )
    return weights


def _build_qwen3(
    *,
    version: int,
    num_layers: int = 2,
    fp8: bool = False,
    weights: list[tuple[str, torch.Tensor]] | None = None,
) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=num_layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=512,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    quant_config = Fp8Config(is_checkpoint_fp8_serialized=False) if fp8 else None
    with torch.device("cuda"):
        model = Qwen3ForCausalLM(config, quant_config)
    source = _qwen3_checkpoint(version, num_layers) if weights is None else weights
    if fp8:
        loader = QuantizedRLModelLoader(LoadConfig(load_format=LoadFormat.FLASH_RL))
        loader.load_weights_and_postprocess(model, source, torch.device("cuda"))
    else:
        DefaultModelLoader.load_weights_and_postprocess(
            model, source, torch.device("cuda")
        )
    return model.eval()


def _make_cuda_updater(model: nn.Module) -> WeightUpdater:
    return WeightUpdater(
        tp_rank=0,
        device="cuda",
        gpu_id=0,
        model_config=SimpleNamespace(dtype=torch.bfloat16, model_path="dummy"),
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=MagicMock(),
        recapture_cuda_graph=None,
        get_model_runner=lambda: SimpleNamespace(load_config=LoadConfig(), model=model),
    )


def _assert_same_params_and_ptrs(
    actual: nn.Module,
    expected: nn.Module,
    original_ptrs: dict[str, int] | None = None,
) -> None:
    expected_params = dict(expected.named_parameters())
    for name, param in actual.named_parameters():
        ref = expected_params[name]
        assert param.shape == ref.shape, name
        assert param.dtype == ref.dtype, name
        if original_ptrs is not None:
            assert param.data_ptr() == original_ptrs[name], name
        torch.testing.assert_close(
            param.contiguous().reshape(-1).view(torch.uint8),
            ref.contiguous().reshape(-1).view(torch.uint8),
            rtol=0,
            atol=0,
            msg=name,
        )


def _embedding_mlp_head_logits(model: Qwen3ForCausalLM, token_ids: torch.Tensor):
    """Run embed -> layer 0..N norms & MLPs -> final norm -> lm_head (no KV pool needed)."""
    with torch.inference_mode():
        h = model.model.embed_tokens(token_ids)
        for layer in model.model.layers:
            residual = h
            h_norm = layer.input_layernorm(h)
            qkv, _ = layer.self_attn.qkv_proj(h_norm)
            o_in = qkv[..., : h.shape[-1]].contiguous()
            o_out, _ = layer.self_attn.o_proj(o_in)
            h, residual = layer.post_attention_layernorm(o_out, residual)
            h = layer.mlp(h)
            h = h + residual
        h = model.model.norm(h)
        return torch.matmul(h, model.lm_head.weight.t())


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestOnlineWeightUpdateRoundTrip(CustomTestCase):
    def setUp(self):
        if torch.distributed.is_initialized():
            self.skipTest("requires an isolated distributed test process")
        reset_context()
        self.addCleanup(reset_context)
        original = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original)
        torch.set_default_dtype(torch.bfloat16)
        server = ServerArgs(model_path="dummy", device="cuda", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        torch.cuda.set_device(0)
        rendezvous = tempfile.TemporaryDirectory()
        self.addCleanup(rendezvous.cleanup)
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=(Path(rendezvous.name) / "store").as_uri(),
        )
        self.addCleanup(destroy_distributed_environment)
        initialize_model_parallel()
        self.addCleanup(destroy_model_parallel)
        initialize_dp_attention(server)

    def test_multi_bucket_session_round_trip_matches_cold_load_bf16_and_fp8(self):
        """Load A -> update to B across 3 buckets -> parameters, ptrs, and logits match fresh B."""
        token_ids = torch.tensor([1, 7, 42, 128], device="cuda", dtype=torch.long)

        for fp8 in (False, True):
            with self.subTest(fp8=fp8):
                model = _build_qwen3(version=1, num_layers=2, fp8=fp8)
                ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}
                updater = _make_cuda_updater(model)

                source_b = _qwen3_checkpoint(version=17, num_layers=2)
                # Split across 3 buckets, keeping stacked projections intact for FP8.
                buckets = [
                    [item for item in source_b if ".layers.0." in item[0]],
                    [item for item in source_b if ".layers.1." in item[0]],
                    [item for item in source_b if ".layers." not in item[0]],
                ]

                with patch(
                    "sglang.srt.weight_cache.utils.get_model",
                    return_value=SimpleNamespace(weight_cache_mode="off"),
                ):
                    updater.begin_weight_update()
                    for bucket in buckets:
                        ok, msg = updater.load_weights_from_distributed(bucket)
                        self.assertTrue(ok, msg)
                    err = updater.end_weight_update(run_post_load=False)
                    self.assertIsNone(err)

                cold_b = _build_qwen3(version=17, num_layers=2, fp8=fp8)
                _assert_same_params_and_ptrs(model, cold_b, original_ptrs=ptrs)

                torch.testing.assert_close(
                    _embedding_mlp_head_logits(model, token_ids),
                    _embedding_mlp_head_logits(cold_b, token_ids),
                    rtol=0,
                    atol=0,
                )

    def test_partial_layer_update_and_shared_draft_weights_round_trip(self):
        """Partial update touches only layer 0; shared draft embed/lm_head see B in place."""
        token_ids = torch.tensor([3, 19, 64, 255], device="cuda", dtype=torch.long)
        model = _build_qwen3(version=2, num_layers=2, fp8=False)
        ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}

        # Simulate a draft model sharing embed_tokens and lm_head with target.
        draft_embed_ref = model.model.embed_tokens.weight
        draft_head_ref = model.lm_head.weight

        source_a = dict(_qwen3_checkpoint(version=2, num_layers=2))
        source_b = dict(_qwen3_checkpoint(version=23, num_layers=2))
        partial_update = [
            (n, t)
            for n, t in source_b.items()
            if n.startswith("model.layers.0.")
            or n in ("model.embed_tokens.weight", "lm_head.weight")
        ]

        updater = _make_cuda_updater(model)
        with patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            updater.begin_weight_update()
            ok, msg = updater.update_weights_from_tensor(partial_update)
            self.assertTrue(ok, msg)
            err = updater.end_weight_update(run_post_load=False)
            self.assertIsNone(err)

        mixed_weights = [
            (n, dict(partial_update).get(n, t)) for n, t in source_a.items()
        ]
        cold_mixed = _build_qwen3(
            version=2, num_layers=2, fp8=False, weights=mixed_weights
        )

        _assert_same_params_and_ptrs(model, cold_mixed, original_ptrs=ptrs)
        # Draft sees updated weights through the same storage without re-allocation.
        self.assertEqual(draft_embed_ref.data_ptr(), ptrs["model.embed_tokens.weight"])
        self.assertEqual(draft_head_ref.data_ptr(), ptrs["lm_head.weight"])
        torch.testing.assert_close(
            draft_embed_ref, cold_mixed.model.embed_tokens.weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            draft_head_ref, cold_mixed.lm_head.weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            _embedding_mlp_head_logits(model, token_ids),
            _embedding_mlp_head_logits(cold_mixed, token_ids),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
