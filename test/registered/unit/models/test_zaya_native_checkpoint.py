import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import sglang.srt.models.zaya as zaya_mod
from sglang.srt.arg_groups.overrides import _zaya_overrides
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.zaya import ZayaConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.zaya import (
    ZayaForCausalLM,
    _native_weights_to_legacy,
)
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestZayaNativeConfigAndWeights(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_single_process_dist(cls)

    def test_native_8b_and_76b_config_swa_and_remapper(self):
        cfg8 = ZayaConfig(
            hidden_size=2048,
            moe_intermediate_size=1024,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=128,
            num_experts=16,
            num_experts_per_tok=1,
            layer_types=["hybrid", "hybrid"],
            lm_head_bias=True,
        )
        self.assertEqual(cfg8.checkpoint_format, "native")
        self.assertEqual(cfg8.num_hidden_layers, 4)
        self.assertTrue(cfg8.lm_head_bias)
        self.assertIsNotNone(cfg8.mamba2_cache_params)
        self.assertEqual(cfg8.mamba2_cache_params.layers, [0, 2])

        cfg76 = ZayaConfig(
            layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid"],
            sliding_window=4096,
            moe_intermediate_size=4096,
            num_hidden_layers=3,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            hidden_size=4096,
            num_experts=24,
            num_experts_per_tok=1,
            rope_parameters={
                "hybrid": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 5000000,
                    "rope_type": "default",
                },
                "hybrid_sliding": {
                    "partial_rotary_factor": 0.5,
                    "rope_theta": 10000,
                    "rope_type": "default",
                },
            },
        )
        self.assertEqual(cfg76.get_attention_sliding_window_size(), 4095)
        self.assertEqual(cfg76.swa_rotary_base, 10000.0)
        self.assertEqual(cfg76.rope_theta, 5000000.0)
        self.assertEqual(cfg76.swa_attention_layer_ids, [0, 2])

        gate_up = torch.randn(2, 8, 4)
        down = torch.randn(2, 4, 4)
        mapped = dict(
            _native_weights_to_legacy(
                [
                    ("model.embed_tokens.weight", torch.ones(4, 4)),
                    ("model.norm.weight", torch.ones(4)),
                    (
                        "model.layers.0.self_attn.qkv_proj.q_proj.weight",
                        torch.ones(4, 4),
                    ),
                    ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
                    ("model.layers.0.mlp.experts.down_proj", down),
                    ("lm_head.bias", torch.ones(4)),
                ],
                num_native_layers=1,
                num_experts=2,
            )
        )
        self.assertIn("model.final_norm.weight", mapped)
        self.assertIn("model.layers.0.self_attn.qkv.linear_q.weight", mapped)
        self.assertIn(
            "model.layers.1.zaya_block.experts.local_experts.0.linear_fc1.weight",
            mapped,
        )
        self.assertTrue(
            torch.equal(
                mapped[
                    "model.layers.1.zaya_block.experts.local_experts.0.linear_fc1.weight"
                ],
                gate_up[0],
            )
        )
        self.assertTrue(
            torch.equal(
                mapped[
                    "model.layers.1.zaya_block.experts.local_experts.1.linear_fc2.weight"
                ],
                down[1],
            )
        )
        self.assertIn("lm_head.bias", mapped)

    def test_lm_head_bias_and_parallelism(self):
        class _NoopModule(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        ctx_ov = get_context().override_server_args(tp_size=1)
        ctx_ov.install()
        try:
            with (
                patch.object(zaya_mod, "get_moe_impl_class", return_value=_NoopModule),
                patch.object(zaya_mod, "get_rope", return_value=_NoopModule()),
            ):
                cfg = ZayaConfig(
                    hidden_size=16,
                    moe_intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    vocab_size=32,
                    num_experts=2,
                    num_experts_per_tok=1,
                    router_hidden_size=8,
                    layer_types=["hybrid"],
                    lm_head_bias=True,
                    tie_word_embeddings=False,
                )
                model = ZayaForCausalLM(cfg)
            self.assertTrue(
                model.is_unused_checkpoint_weight("diffusion_markov_head.w1")
            )
            self.assertFalse(
                model.is_unused_checkpoint_weight("model.embed_tokens.weight")
            )
            self.assertIsNotNone(model.lm_head.bias)
            model.lm_head.weight.data.zero_()
            model.lm_head.bias.data.fill_(2.5)
            logits = model.logits_processor._compute_lm_head(
                torch.zeros(2, 16), model.lm_head
            )
            self.assertTrue(torch.allclose(logits, torch.full_like(logits, 2.5)))
            out_buf = torch.empty_like(logits)
            out_res = model.logits_processor._compute_lm_head(
                torch.zeros(2, 16), model.lm_head, out=out_buf
            )
            self.assertIs(out_res, out_buf)
            self.assertTrue(torch.allclose(out_buf, torch.full_like(out_buf, 2.5)))
            args = ServerArgs(model_path="dummy", pp_size=1)
            with override_platform(is_sm100=False):
                self.assertEqual(_zaya_overrides(args, cfg), {})
            with override_platform(is_sm100=True):
                self.assertEqual(
                    _zaya_overrides(args, cfg), {"attention_backend": "triton"}
                )
                args.attention_backend = "fa4"
                with self.assertRaisesRegex(ValueError, "page size 1"):
                    _zaya_overrides(args, cfg)
            with self.assertRaises(ValueError):
                _zaya_overrides(ServerArgs(model_path="dummy", pp_size=2), cfg)
        finally:
            ctx_ov.restore()

    def test_disk_install_and_filtered_rollback(self):
        class _TwoParamModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.tensor([2.0]))
                self.b = torch.nn.Parameter(torch.tensor([3.0, 3.0]))

            def load_weights(self, weights):
                for name, value in weights:
                    target = self.get_parameter(name)
                    if value.shape != target.shape:
                        raise ValueError("unexpected weight shape " + name)
                    target.data.copy_(value)

        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_dir = os.path.join(tmp_dir, "orig_st")
            bad_dir = os.path.join(tmp_dir, "bad_pt")
            for d in (orig_dir, bad_dir):
                os.makedirs(d)
            save_file(
                {"a": torch.tensor([2.0]), "b": torch.tensor([3.0, 3.0])},
                os.path.join(orig_dir, "model.safetensors"),
            )
            torch.save(
                {"a": torch.tensor([7.0]), "b": torch.tensor([8.0])},
                os.path.join(bad_dir, "weights.pt"),
            )

            runner = SimpleNamespace(load_config=LoadConfig(load_format="dummy"))

            def update_model_fields(model, *, load_config, **kwargs):
                runner.load_config = load_config

            dummy_model = _TwoParamModel()
            dummy_model.a.data.fill_(1.0)
            dummy_model.b.data.fill_(1.0)
            dummy_cfg = SimpleNamespace(
                model_path=orig_dir,
                revision=None,
                dtype=torch.float32,
                hf_config=SimpleNamespace(),
                quantization=None,
                is_lm_only=False,
            )
            dummy_runner = SimpleNamespace(
                get_model=lambda: dummy_model,
                _assert_weight_cache_inactive=lambda _op: None,
                weight_scope=contextlib.nullcontext,
                model_config=dummy_cfg,
                device="cpu",
                gpu_id=0,
                get_model_runner=lambda: runner,
                update_model_fields=update_model_fields,
            )
            update = WeightUpdater.update_weights_from_disk
            ok, message = update(dummy_runner, bad_dir, "pt")
            self.assertFalse(ok)
            self.assertIn("no disk rollback image", message)
            self.assertTrue(dummy_model._weights_invalid_error)

            ok, message = update(dummy_runner, orig_dir, "safetensors")
            self.assertTrue(ok, message)
            self.assertIsNone(dummy_model._weights_invalid_error)
            self.assertEqual(dummy_model.a.tolist(), [2.0])
            self.assertEqual(dummy_model.b.tolist(), [3.0, 3.0])
            # The bad .pt file overwrites a before failing on b. The old
            # safetensors loader must be used to undo the partial write.
            for previous_error in (None, "earlier failure"):
                dummy_model._weights_invalid_error = previous_error
                ok, message = update(
                    dummy_runner,
                    bad_dir,
                    "pt",
                    weight_name_filter=lambda name: name in {"a", "b"},
                )
                self.assertFalse(ok)
                self.assertIn("Rolled back", message)
                self.assertEqual(dummy_cfg.model_path, orig_dir)
                self.assertEqual(dummy_model.a.tolist(), [2.0])
                self.assertEqual(dummy_model.b.tolist(), [3.0, 3.0])
                self.assertEqual(dummy_model._weights_invalid_error, previous_error)

    def test_full_disk_reload_rejects_missing_dense_param_and_rolls_back(self):
        """Ensure failed full reloads do not mix old and new weights or retain stale router biases."""

        class _NoopModule(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        rev_top = {v: k for k, v in zaya_mod._NATIVE_TOP_LEVEL_KEYS.items()}
        rev_attn = {v: k for k, v in zaya_mod._NATIVE_ATTN_SUFFIXES.items()}
        rev_moe = {v: k for k, v in zaya_mod._NATIVE_MOE_SUFFIXES.items()}

        def _to_native_key(name: str) -> str:
            if name in rev_top:
                return rev_top[name]
            if name.startswith("model.res_scale."):
                return "model.layers.1.post_mlp_residual_scale." + name.split(".")[-1]
            match = zaya_mod._NATIVE_LAYER_RE.match(name)
            if match is not None:
                idx, suffix = int(match.group(1)), match.group(2)
                k = idx // 2
                if suffix.startswith("res_scale."):
                    field = suffix.split(".")[-1]
                    if idx % 2 == 1:
                        return f"model.layers.{k}.post_attention_residual_scale.{field}"
                    return f"model.layers.{k - 1}.post_mlp_residual_scale.{field}"
                if idx % 2 == 0 and suffix in rev_attn:
                    return f"model.layers.{k}.{rev_attn[suffix]}"
                if idx % 2 == 1 and suffix in rev_moe:
                    return f"model.layers.{k}.{rev_moe[suffix]}"
            return name

        fp8_scale_suffixes = (
            ".attn.k_scale",
            ".attn.v_scale",
            ".w13_weight_scale",
            ".w2_weight_scale",
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model_dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        bias_v1 = torch.tensor([5.0, -5.0, -5.0], dtype=torch.float32, device=dev)
        bias_v2 = torch.tensor([-5.0, 5.0, -5.0], dtype=torch.float32, device=dev)
        router_in = torch.zeros(1, 16, dtype=model_dtype, device=dev)

        ctx_ov = get_context().override_server_args(tp_size=1)
        ctx_ov.install()
        try:
            for tie_embeddings, lm_head_bias, omit_key, quant_config in (
                (True, False, "model.norm.weight", None),
                (False, True, "lm_head.bias", None),
                (False, True, "model.input_hidden_states_scale", None),
                (
                    False,
                    True,
                    "model.input_hidden_states_scale",
                    Fp8Config(is_checkpoint_fp8_serialized=False),
                ),
                (False, True, "model.layers.1.mlp.gate.router_states_scale", None),
                (False, True, "model.layers.0.mlp.gate.balancing_biases", None),
            ):
                prev_dtype = torch.get_default_dtype()
                torch.set_default_dtype(model_dtype)
                try:
                    with patch.object(zaya_mod, "get_rope", return_value=_NoopModule()):
                        cfg = ZayaConfig(
                            hidden_size=16,
                            moe_intermediate_size=16,
                            num_hidden_layers=2,
                            num_attention_heads=2,
                            num_key_value_heads=1,
                            head_dim=8,
                            vocab_size=64,
                            num_experts=2,
                            num_experts_per_tok=1,
                            router_hidden_size=8,
                            layer_types=["hybrid", "hybrid"],
                            lm_head_bias=lm_head_bias,
                            tie_word_embeddings=tie_embeddings,
                            architectures=["ZayaForCausalLM"],
                        )
                        model = ZayaForCausalLM(cfg, quant_config=quant_config).to(dev)
                finally:
                    torch.set_default_dtype(prev_dtype)

                def _native_state(
                    fill_val: float, router_bias: torch.Tensor
                ) -> dict[str, torch.Tensor]:
                    out = {}
                    for name, param in model.named_parameters():
                        if (
                            name
                            == "model.layers.1.zaya_block.router.router_states_scale"
                        ):
                            continue
                        if quant_config is not None and name.endswith(
                            fp8_scale_suffixes
                        ):
                            continue
                        if name.endswith(".zaya_block.experts.w13_weight"):
                            k = int(name.split(".")[2]) // 2
                            out[f"model.layers.{k}.mlp.experts.gate_up_proj"] = (
                                torch.full(param.shape, fill_val, dtype=torch.float32)
                            )
                            continue
                        if name.endswith(".zaya_block.experts.w2_weight"):
                            k = int(name.split(".")[2]) // 2
                            out[f"model.layers.{k}.mlp.experts.down_proj"] = torch.full(
                                param.shape, fill_val, dtype=torch.float32
                            )
                            continue
                        out[_to_native_key(name)] = torch.full(
                            param.shape, fill_val, dtype=torch.float32
                        )
                    for name, _ in model.named_buffers():
                        if name.endswith(".zaya_block.router.balancing_biases"):
                            out[_to_native_key(name)] = (
                                router_bias.detach().cpu().clone()
                            )
                    return out

                with tempfile.TemporaryDirectory() as tmp_dir:
                    v1_dir = os.path.join(tmp_dir, "v1")
                    v2_bad_dir = os.path.join(tmp_dir, "v2_bad")
                    v2_good_dir = os.path.join(tmp_dir, "v2_good")
                    for d in (v1_dir, v2_bad_dir, v2_good_dir):
                        os.makedirs(d)
                    v2_good = _native_state(3.0, bias_v2)
                    v2_bad = dict(v2_good)
                    del v2_bad[omit_key]
                    save_file(
                        _native_state(1.0, bias_v1),
                        os.path.join(v1_dir, "model.safetensors"),
                    )
                    save_file(v2_bad, os.path.join(v2_bad_dir, "model.safetensors"))
                    save_file(v2_good, os.path.join(v2_good_dir, "model.safetensors"))

                    runner = SimpleNamespace(
                        load_config=LoadConfig(load_format="safetensors")
                    )

                    def update_model_fields(m, *, load_config, **kwargs):
                        runner.load_config = load_config

                    mcfg = SimpleNamespace(
                        model_path=v1_dir,
                        revision=None,
                        dtype=model_dtype,
                        hf_config=cfg,
                        quantization=None,
                        is_lm_only=False,
                    )
                    w_runner = SimpleNamespace(
                        get_model=lambda: model,
                        weight_scope=contextlib.nullcontext,
                        model_config=mcfg,
                        device=dev,
                        gpu_id=0,
                        get_model_runner=lambda: runner,
                        update_model_fields=update_model_fields,
                    )
                    router0 = model.model.layers[1].zaya_block.router
                    router1 = model.model.layers[3].zaya_block.router
                    ok, msg = WeightUpdater.update_weights_from_disk(
                        w_runner, v1_dir, "safetensors"
                    )
                    self.assertTrue(ok, msg)
                    self.assertEqual(router0(router_in)[1].item(), 0)
                    self.assertEqual(router1(router_in)[1].item(), 0)

                    ok, msg = WeightUpdater.update_weights_from_disk(
                        w_runner, v2_bad_dir, "safetensors"
                    )
                    self.assertFalse(ok, f"expected failure omitting {omit_key}: {msg}")
                    self.assertIn("Rolled back", msg)
                    self.assertIsNone(model._loaded_params)
                    self.assertTrue(
                        torch.allclose(
                            model.model.embed_tokens.weight,
                            torch.ones_like(model.model.embed_tokens.weight),
                        )
                    )
                    self.assertTrue(torch.allclose(router0.balancing_biases, bias_v1))
                    self.assertTrue(torch.allclose(router1.balancing_biases, bias_v1))
                    self.assertEqual(router0(router_in)[1].item(), 0)
                    self.assertEqual(router1(router_in)[1].item(), 0)
                    if omit_key == "model.norm.weight":
                        target = model.model.final_norm.weight
                    elif omit_key == "lm_head.bias":
                        target = model.lm_head.bias
                    elif omit_key == "model.layers.1.mlp.gate.router_states_scale":
                        target = model.model.layers[
                            3
                        ].zaya_block.router.router_states_scale
                    elif omit_key == "model.layers.0.mlp.gate.balancing_biases":
                        target = router0.balancing_biases
                    else:
                        target = model.model.layers[0].res_scale.hidden_states_scale
                    expected_v1 = (
                        bias_v1
                        if omit_key == "model.layers.0.mlp.gate.balancing_biases"
                        else torch.ones_like(target)
                    )
                    self.assertTrue(torch.allclose(target, expected_v1))

                    ok, msg = WeightUpdater.update_weights_from_disk(
                        w_runner,
                        v2_bad_dir,
                        "safetensors",
                        weight_name_filter=lambda n: n == "model.embed_tokens.weight",
                    )
                    self.assertTrue(ok, msg)
                    self.assertIsNone(model._loaded_params)
                    self.assertTrue(
                        torch.allclose(
                            model.model.embed_tokens.weight,
                            torch.full_like(model.model.embed_tokens.weight, 3.0),
                        )
                    )

                    ok, msg = WeightUpdater.update_weights_from_disk(
                        w_runner, v2_good_dir, "safetensors"
                    )
                    self.assertTrue(ok, msg)
                    self.assertIsNone(model._loaded_params)
                    expected_v2 = (
                        bias_v2
                        if omit_key == "model.layers.0.mlp.gate.balancing_biases"
                        else torch.full_like(target, 3.0)
                    )
                    self.assertTrue(torch.allclose(target, expected_v2))
                    self.assertEqual(router0(router_in)[1].item(), 1)

            # Mid-load failure must disarm completeness tracking even if rollback is absent.
            bad_stack = _native_state(4.0, bias_v2)
            bad_stack["model.layers.0.mlp.experts.gate_up_proj"] = torch.ones(
                (2, 16), dtype=model_dtype
            )
            model.begin_full_weight_load()
            with self.assertRaises(ValueError):
                model.load_weights(list(bad_stack.items()))
            self.assertIsNone(model._loaded_params)
            self.assertIsNone(model._seen_ckpt_keys)
            model.load_weights(
                [
                    (
                        "model.embed_tokens.weight",
                        torch.full(
                            (cfg.vocab_size, cfg.hidden_size),
                            5.0,
                            dtype=model_dtype,
                        ),
                    )
                ]
            )
            self.assertIsNone(model._loaded_params)

            # Under PP=2 with EDA disabled, stage 0 and stage 1 must own disjoint
            # layers and agree on missing dense, bias, remote expert, and TiDAR keys.
            import sglang.srt.layers.utils.layer_list as layer_list_mod
            from sglang.srt.model_loader.loader import DefaultModelLoader

            pp_common = dict(
                hidden_size=16,
                moe_intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=64,
                num_experts=2,
                num_experts_per_tok=1,
                router_hidden_size=8,
                layer_types=["hybrid", "hybrid"],
                lm_head_bias=True,
                tie_word_embeddings=False,
                zaya_use_eda=False,
                architectures=["ZayaForCausalLM"],
            )
            pp_cfg = ZayaConfig(**pp_common)
            pp_tidar_cfg = ZayaConfig(
                **pp_common,
                tidar={
                    "block_size": 4,
                    "draft_head_type": "dspark_markov",
                    "markov_rank": 4,
                    "mask_token_id": 0,
                },
            )
            prev_dt = torch.get_default_dtype()
            torch.set_default_dtype(model_dtype)
            try:
                with patch.object(zaya_mod, "get_rope", return_value=_NoopModule()):
                    pp_ref_model = ZayaForCausalLM(pp_cfg)
            finally:
                torch.set_default_dtype(prev_dt)
            pp_full: dict[str, torch.Tensor] = {}
            for name, param in pp_ref_model.named_parameters():
                if name.endswith(".zaya_block.experts.w13_weight"):
                    k = int(name.split(".")[2]) // 2
                    pp_full[f"model.layers.{k}.mlp.experts.gate_up_proj"] = torch.full(
                        param.shape, 1.0, dtype=torch.float32
                    )
                elif name.endswith(".zaya_block.experts.w2_weight"):
                    k = int(name.split(".")[2]) // 2
                    pp_full[f"model.layers.{k}.mlp.experts.down_proj"] = torch.full(
                        param.shape, 1.0, dtype=torch.float32
                    )
                else:
                    pp_full[_to_native_key(name)] = torch.full(
                        param.shape, 1.0, dtype=torch.float32
                    )
            for name, _ in pp_ref_model.named_buffers():
                if name.endswith(".zaya_block.router.balancing_biases"):
                    pp_full[_to_native_key(name)] = bias_v1.detach().cpu().clone()

            def _pp_stage(rank: int, stage_cfg: ZayaConfig) -> ZayaForCausalLM:
                pp_g = SimpleNamespace(
                    world_size=2,
                    rank_in_group=rank,
                    is_first_rank=(rank == 0),
                    is_last_rank=(rank == 1),
                )
                par = SimpleNamespace(
                    tp_size=1,
                    tp_rank=0,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    pp_group=pp_g,
                    pp_rank=rank,
                    pp_size=2,
                    enable_dp_lm_head=False,
                    moe_ep_size=1,
                    moe_ep_rank=0,
                    moe_tp_size=1,
                    moe_tp_rank=0,
                    dp_size=1,
                    dp_rank=0,
                )
                orig_get_par = zaya_mod.get_parallel
                orig_ll_par = layer_list_mod.get_parallel
                zaya_mod.get_parallel = lambda: par
                layer_list_mod.get_parallel = lambda: par
                try:
                    prev_dt = torch.get_default_dtype()
                    torch.set_default_dtype(model_dtype)
                    try:
                        with patch.object(
                            zaya_mod, "get_rope", return_value=_NoopModule()
                        ):
                            m = ZayaForCausalLM(stage_cfg)
                    finally:
                        torch.set_default_dtype(prev_dt)
                    m = m.to(dev)
                    for mod in m.modules():
                        if isinstance(mod, zaya_mod.ZayaRouter):
                            mod.balancing_biases = mod.balancing_biases.to(
                                dtype=torch.float32
                            )
                    return m
                finally:
                    zaya_mod.get_parallel = orig_get_par
                    layer_list_mod.get_parallel = orig_ll_par

            stage0 = _pp_stage(0, pp_cfg)
            stage1 = _pp_stage(1, pp_cfg)
            self.assertEqual((stage0.model.start_layer, stage0.model.end_layer), (0, 2))
            self.assertEqual((stage1.model.start_layer, stage1.model.end_layer), (2, 4))
            for st in (stage0, stage1):
                st.begin_full_weight_load()
                st.load_weights(pp_full.items())
                st.validate_loaded_weights()
                self.assertIsNone(st._loaded_params)
            for omit_pp in (
                "model.norm.weight",
                "model.embed_tokens.weight",
                "model.layers.1.mlp.gate.balancing_biases",
                "model.layers.1.mlp.experts.down_proj",
            ):
                partial = {k: v for k, v in pp_full.items() if k != omit_pp}
                for rank, st in ((0, stage0), (1, stage1)):
                    st.begin_full_weight_load()
                    st.load_weights(partial.items())
                    with self.assertRaises(
                        ValueError, msg=f"rank={rank} omit={omit_pp}"
                    ):
                        st.validate_loaded_weights()
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)

            t_stage0 = _pp_stage(0, pp_tidar_cfg)
            t_stage1 = _pp_stage(1, pp_tidar_cfg)
            self.assertTrue(
                t_stage0.is_unused_checkpoint_weight("diffusion_markov_head.w2")
            )
            self.assertFalse(
                t_stage1.is_unused_checkpoint_weight("diffusion_markov_head.w2")
            )
            self.assertTrue(
                stage0.is_unused_checkpoint_weight("diffusion_markov_head.w2")
            )
            tidar_heads = {
                "diffusion_output_layer.weight": torch.ones(
                    (pp_tidar_cfg.vocab_size, pp_tidar_cfg.hidden_size),
                    dtype=model_dtype,
                ),
                "diffusion_markov_head.w1": torch.ones(
                    (pp_tidar_cfg.vocab_size, 4), dtype=model_dtype
                ),
                "diffusion_markov_head.w2": torch.ones(
                    (4, pp_tidar_cfg.vocab_size), dtype=model_dtype
                ),
            }
            pp_tidar_full = {**pp_full, **tidar_heads}
            for st in (t_stage0, t_stage1):
                st.begin_full_weight_load()
                st.load_weights(pp_tidar_full.items())
                st.validate_loaded_weights()
                self.assertIsNone(st._loaded_params)
                self.assertIsNone(st._seen_ckpt_keys)
            tidar_partial = {
                k: v
                for k, v in pp_tidar_full.items()
                if k != "diffusion_markov_head.w2"
            }
            for rank, st in ((0, t_stage0), (1, t_stage1)):
                st.begin_full_weight_load()
                st.load_weights(tidar_partial.items())
                with self.assertRaises(ValueError, msg=f"tidar rank={rank} missing w2"):
                    st.validate_loaded_weights()
                self.assertIsNone(st._loaded_params)
                self.assertIsNone(st._seen_ckpt_keys)

            # Dedicated draft-head shard must be skipped on non-owner PP rank 0
            # while header-verified keys still enforce missing-key agreement.
            with tempfile.TemporaryDirectory() as shard_dir:
                ok_dir = os.path.join(shard_dir, "ok")
                bad_dir = os.path.join(shard_dir, "bad")
                os.makedirs(ok_dir)
                os.makedirs(bad_dir)
                save_file(pp_full, os.path.join(ok_dir, "model.safetensors"))
                save_file(tidar_heads, os.path.join(ok_dir, "draft-heads.safetensors"))
                save_file(pp_full, os.path.join(bad_dir, "model.safetensors"))
                save_file(
                    {
                        k: v
                        for k, v in tidar_heads.items()
                        if k != "diffusion_markov_head.w2"
                    },
                    os.path.join(bad_dir, "draft-heads.safetensors"),
                )
                loader = DefaultModelLoader(
                    LoadConfig(
                        model_loader_extra_config={"enable_multithread_load": False}
                    )
                )
                ok_mc = SimpleNamespace(
                    model_path=ok_dir,
                    revision=None,
                    hf_config=pp_tidar_cfg,
                    dtype=model_dtype,
                )
                bad_mc = SimpleNamespace(
                    model_path=bad_dir,
                    revision=None,
                    hf_config=pp_tidar_cfg,
                    dtype=model_dtype,
                )
                target_dev = torch.device(dev)
                res0 = loader.resolve_model_weights(ok_mc, t_stage0)
                res1 = loader.resolve_model_weights(ok_mc, t_stage1)
                self.assertEqual(len(res0[0].weight_files), 1)
                self.assertEqual(len(res1[0].weight_files), 2)
                for st, res in ((t_stage0, res0), (t_stage1, res1)):
                    loader.commit_model_weights(
                        model=st,
                        model_config=ok_mc,
                        resolved_sources=res,
                        target_device=target_dev,
                        startup_prefetch_active=False,
                    )
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                    loader.load_weights_and_postprocess(
                        st, loader._get_all_weights(ok_mc, st), target_dev
                    )
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                for rank, st in ((0, t_stage0), (1, t_stage1)):
                    bad_res = loader.resolve_model_weights(bad_mc, st)
                    with self.assertRaises(
                        ValueError, msg=f"resolved shard rank={rank} missing w2"
                    ):
                        loader.commit_model_weights(
                            model=st,
                            model_config=bad_mc,
                            resolved_sources=bad_res,
                            target_device=target_dev,
                            startup_prefetch_active=False,
                        )
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                    with self.assertRaises(
                        ValueError, msg=f"shard rank={rank} missing w2"
                    ):
                        loader.load_weights_and_postprocess(
                            st, loader._get_all_weights(bad_mc, st), target_dev
                        )
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                    pp_runner = SimpleNamespace(
                        load_config=LoadConfig(
                            load_format="safetensors",
                            model_loader_extra_config={
                                "enable_multithread_load": False
                            },
                        )
                    )
                    pp_mcfg = SimpleNamespace(
                        model_path=ok_dir,
                        revision=None,
                        dtype=model_dtype,
                        hf_config=pp_tidar_cfg,
                        quantization=None,
                        is_lm_only=False,
                    )
                    pp_w = SimpleNamespace(
                        get_model=lambda m=st: m,
                        weight_scope=contextlib.nullcontext,
                        model_config=pp_mcfg,
                        device=dev,
                        gpu_id=0,
                        get_model_runner=lambda r=pp_runner: r,
                        update_model_fields=lambda m, *, load_config, r=pp_runner, **kw: (
                            setattr(r, "load_config", load_config)
                        ),
                    )
                    ok_upd, msg_upd = WeightUpdater.update_weights_from_disk(
                        pp_w, ok_dir, "safetensors"
                    )
                    self.assertTrue(ok_upd, f"rank={rank} disk reload: {msg_upd}")
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                    ok_bad, msg_bad = WeightUpdater.update_weights_from_disk(
                        pp_w, bad_dir, "safetensors"
                    )
                    self.assertFalse(
                        ok_bad, f"rank={rank} should reject missing w2: {msg_bad}"
                    )
                    self.assertIn("Rolled back", msg_bad)
                    self.assertIsNone(st._loaded_params)
                    self.assertIsNone(st._seen_ckpt_keys)
                no_hook = SimpleNamespace(
                    is_unused_checkpoint_weight=t_stage0.is_unused_checkpoint_weight
                )
                self.assertEqual(
                    loader.resolve_model_weights(ok_mc, no_hook)[
                        0
                    ].skipped_weight_names,
                    (),
                )
                self.assertFalse(model.tracks_skipped_checkpoint_weights)
                self.assertTrue(t_stage0.tracks_skipped_checkpoint_weights)
                self.assertFalse(t_stage1.tracks_skipped_checkpoint_weights)
                # Full PP seen-key set must exclude expanded expert names already counted separately.
                t_stage0.begin_full_weight_load()
                t_stage0.load_weights(pp_tidar_full.items())
                self.assertIsNotNone(t_stage0._seen_ckpt_keys)
                self.assertFalse(
                    any(".local_experts." in k for k in t_stage0._seen_ckpt_keys)
                )
                t_stage0.validate_loaded_weights()

                import subprocess
                import sys

                # Measure the absent-sink allocation invariant in an isolated child process
                # so active interpreter tracing (-X tracemalloc=1) is never disturbed.
                probe_script = (
                    "import glob, inspect, os, sys, tracemalloc\n"
                    "from sglang.srt.model_loader.weight_utils import (\n"
                    "    filter_safetensors_files_by_weight_name,\n"
                    ")\n"
                    "draft_keys = {\n"
                    "    'diffusion_output_layer.weight',\n"
                    "    'diffusion_markov_head.w1',\n"
                    "    'diffusion_markov_head.w2',\n"
                    "}\n"
                    "shards = sorted(glob.glob(os.path.join(sys.argv[1], '*.safetensors')))\n"
                    "assert len(shards) == 2, len(shards)\n"
                    "src_lines, start_no = inspect.getsourcelines(\n"
                    "    filter_safetensors_files_by_weight_name\n"
                    ")\n"
                    "target_lines = {\n"
                    "    start_no + idx\n"
                    "    for idx, line in enumerate(src_lines)\n"
                    "    if 'set()' in line or 'skipped_candidates' in line\n"
                    "}\n"
                    "filter_safetensors_files_by_weight_name(shards, lambda _: False)\n"
                    "def measure(sink):\n"
                    "    probe = [None]\n"
                    "    def is_unused(name):\n"
                    "        if probe[0] is None:\n"
                    "            probe[0] = tracemalloc.take_snapshot()\n"
                    "        return name in draft_keys\n"
                    "    tracemalloc.start()\n"
                    "    try:\n"
                    "        snap0 = tracemalloc.take_snapshot()\n"
                    "        kept = filter_safetensors_files_by_weight_name(\n"
                    "            shards, is_unused, skipped_weight_names=sink\n"
                    "        )\n"
                    "    finally:\n"
                    "        tracemalloc.stop()\n"
                    "    assert len(kept) == 1, len(kept)\n"
                    "    return sum(\n"
                    "        d.size_diff for d in probe[0].compare_to(snap0, 'lineno')\n"
                    "        if d.traceback[0].filename.endswith('weight_utils.py')\n"
                    "        and d.traceback[0].lineno in target_lines\n"
                    "        and d.size_diff > 0\n"
                    "    )\n"
                    "b0 = measure(None)\n"
                    "sink = set()\n"
                    "b1 = measure(sink)\n"
                    "assert len(sink) > 0\n"
                    "assert b0 == 0 and b1 > 0, (b0, b1)\n"
                )
                child_env = {
                    k: v for k, v in os.environ.items() if k != "PYTHONTRACEMALLOC"
                }
                proc = subprocess.run(
                    [sys.executable, "-c", probe_script, ok_dir],
                    capture_output=True,
                    text=True,
                    env=child_env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        finally:
            ctx_ov.restore()


if __name__ == "__main__":
    unittest.main()
