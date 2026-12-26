import asyncio
import copy
import inspect
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.configs.glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    expand_glm_loop_config,
    glm_loop_window_slots,
    is_glm_loop_config,
    resolve_glm_loop_layout,
)
from sglang.srt.configs.model_config import get_hybrid_layer_ids, is_hybrid_swa_model
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_loop import (
    PaddedQueryBuffer,
    build_window_slots,
    window_offsets,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.models import deepseek_nextn
from sglang.srt.models.glm5_next import swiglu_clamped
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.glm_loop import (
    GlmLoopForConditionalGeneration,
    GlmLoopSharedSlots,
    GlmLoopState,
    alias_module_parameters,
    blend_cycle_output,
    damp_beta,
    expand_glm_loop_quantization,
    glm_loop_damp_gate_cycles,
    iter_glm_loop_nextn_weights,
    iter_glm_loop_weights,
    remap_glm_loop_weight_name,
)
from sglang.srt.models.glm_loop_nextn import (
    GlmLoopForConditionalGenerationNextN,
    _GlmLoopModelNextN,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PRELUDE, LOOP, CYCLES, CODA = 3, 4, 2, 2
PHYSICAL = PRELUDE + LOOP + CODA
EFFECTIVE = PRELUDE + CYCLES * LOOP + CODA


def _text_kwargs(**overrides):
    kw = dict(architectures=["GlmLoopForConditionalGeneration"], hidden_size=16)
    kw.update(num_hidden_layers=PHYSICAL, intermediate_size=32, num_attention_heads=4)
    kw.update(moe_intermediate_size=16, n_routed_experts=4, q_lora_rank=8)
    kw.update(kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8)
    kw.update(index_topk=2048, index_head_dim=128, index_n_heads=32)
    kw.update(loop_prelude_layers=PRELUDE, loop_layers=LOOP, loop_cycles=CYCLES)
    kw.update(loop_coda_layers=CODA, loop_swa_window=128)
    kw.update(layer_types=["indexed_attention"] * PHYSICAL)
    kw.update(mlp_layer_types=["dense"] * 2 + ["sparse"] * (PHYSICAL - 2))
    kw.update(
        indexer_types=["full" if i % 2 == 0 else "shared" for i in range(PHYSICAL)]
    )
    rope = {"rope_type": "default", "mrope_section": [1, 1, 2], "rope_theta": 1000000}
    kw.update(rope_parameters=rope)
    kw.update(overrides)
    return kw


def make_config(**overrides):
    return GlmLoopTextConfig(**_text_kwargs(**overrides))


class _Block(nn.Module):
    def __init__(self, layer_id: int):
        super().__init__()
        self.inner, self.self_attn = nn.Linear(4, 4, bias=True), nn.Module()
        self.self_attn.kv_b_proj = nn.Linear(4, 4, bias=False)
        for attr in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
            setattr(self.self_attn, attr, None)
        self.self_attn.use_deep_gemm_bmm = False
        self.mlp, self.mlp.gate, self.mlp.topk = nn.Module(), nn.Module(), nn.Module()
        bias = nn.Parameter(torch.zeros(4))
        self.mlp.gate.e_score_correction_bias = bias
        self.mlp.topk.topk_config = NS(correction_bias=bias)
        self.mlp.correction_bias, self.layer_id = bias.data, layer_id


class TestGlmLoopConfigAndQuantExclusions(CustomTestCase):
    def test_layout_window_slots_and_language_model_only_inheritance(self):
        tkw = {k: v for k, v in _text_kwargs().items() if k != "architectures"}
        wrapper = GlmLoopConfig(
            architectures=["GlmLoopForConditionalGeneration"],
            language_model_only=True,
            text_config=tkw,
            vision_config={},
        )
        self.assertTrue(is_glm_loop_config(wrapper))
        self.assertTrue(wrapper.text_config.language_model_only)
        layout = resolve_glm_loop_layout(wrapper)
        self.assertEqual(
            (layout.physical_layers, layout.effective_layers), (PHYSICAL, EFFECTIVE)
        )
        self.assertEqual(
            layout.effective_to_physical, (0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8)
        )
        self.assertEqual(layout.alias_pairs, ((7, 3), (8, 4), (9, 5), (10, 6)))

        later = tuple(range(PRELUDE + LOOP, PRELUDE + CYCLES * LOOP))
        self.assertEqual(glm_loop_window_slots(wrapper), later)
        self.assertTrue(
            is_hybrid_swa_model(["GlmLoopForConditionalGeneration"], wrapper)
        )
        swa, full = get_hybrid_layer_ids(["GlmLoopForConditionalGeneration"], wrapper)
        self.assertEqual(swa, list(later))
        self.assertEqual(full, [s for s in range(EFFECTIVE) if s not in later])
        self.assertFalse(
            is_hybrid_swa_model(["GlmLoopForConditionalGenerationNextN"], wrapper)
        )
        with self.assertRaises(ValueError):
            make_config(loop_swa_window=None)

    def test_exclusions_modelopt_quark_and_nextn_ignore_resolution(self):
        raw_items = [
            "model.language_model.layers.3.mlp.gate",
            "model.language_model.layers.7.self_attn.q_a_layernorm",
            f"model.language_model.layers.{PHYSICAL}.mlp.gate",
            "model.visual.blocks.0.attn.qkv",
        ]
        for field in ("modules_to_not_convert", "exclude", "fp8_channelwise_layers"):
            cfg = make_config(
                quantization_config={"quant_method": "fp8", field: raw_items}
            )
            ex = cfg.quantization_config[field]
            for want in (
                "model.layers.3.mlp.gate",
                "model.layers.7.mlp.gate",
                "model.layers.11.self_attn.q_a_layernorm",
                f"model.layers.{EFFECTIVE}.mlp.gate",
                "visual.blocks.0.attn.qkv",
            ):
                self.assertIn(want, ex)
            self.assertNotIn("model.layers.7.self_attn.q_a_layernorm", ex)
            self.assertNotIn(f"model.layers.{PHYSICAL}.mlp.gate", ex)

        layout = resolve_glm_loop_layout(make_config())
        loop_l, coda_l = PRELUDE + 1, PRELUDE + LOOP
        mxfp4 = {"dtype": "fp4", "qscheme": "per_group", "group_size": 32}
        q_excl = [
            f"model.language_model.layers.{p}.mlp.shared_experts.{proj}"
            for p in (loop_l, coda_l, PHYSICAL)
            for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        q_raw = dict(
            quant_method="quark",
            export={"kv_cache_group": [], "pack_method": "reorder"},
        )
        q_raw.update(
            global_quant_config={
                "weight": {**mxfp4, "is_dynamic": False, "scale_format": "e8m0"},
                "input_tensors": {**mxfp4, "is_dynamic": True, "scale_format": "e8m0"},
                "output_tensors": None,
                "bias": None,
            },
            layer_quant_config={},
            layer_type_quant_config={},
            exclude=q_excl,
        )
        q_cfg = make_config(quantization_config=q_raw)

        def _build_quark(mapper):
            pm = dict(GlmLoopForConditionalGeneration.packed_modules_mapping)
            qc = QuarkConfig.from_config(
                {
                    **copy.deepcopy(q_cfg.quantization_config),
                    "packed_modules_mapping": pm,
                }
            )
            qc.apply_weight_name_mapper(mapper)
            return qc

        t_quark = _build_quark(GlmLoopForConditionalGeneration.hf_to_sglang_mapper)
        unq = [
            s
            for s in range(layout.effective_layers)
            if t_quark.is_linear_unquantized(
                f"model.layers.{s}.mlp.shared_experts.gate_up_proj"
            )
        ]
        self.assertEqual(unq, [loop_l, loop_l + LOOP, coda_l + LOOP])
        d_quark = _build_quark(
            GlmLoopForConditionalGenerationNextN.get_hf_to_sglang_mapper(q_cfg)
        )
        self.assertTrue(
            d_quark.is_linear_unquantized(
                "model.decoder.mlp.shared_experts.gate_up_proj"
            )
        )

        algos = {p: "NVFP4" if p % 2 else "FP8_PB_WO" for p in range(PHYSICAL)}
        ql = {
            f"model.language_model.layers.{p}.self_attn.o_proj": {
                "quant_algo": a,
                "group_size": 16 if a == "NVFP4" else 128,
            }
            for p, a in algos.items()
        }
        mo_raw = {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "quantized_layers": ql,
                "exclude_modules": [f"model.language_model.layers.{PHYSICAL}"],
            }
        }
        mo = ModelOptMixedPrecisionConfig.from_config(mo_raw)
        mo.apply_weight_name_mapper(GlmLoopForConditionalGeneration.hf_to_sglang_mapper)
        mo = expand_glm_loop_quantization(mo, layout)
        self.assertEqual(
            [
                mo.resolve_quant_algo(f"model.layers.{s}.self_attn.o_proj")
                for s in range(EFFECTIVE)
            ],
            [algos[p] for p in layout.effective_to_physical],
        )
        for ig in (
            f"model.layers.{PHYSICAL}.*",
            f"model.language_model.layers.{PHYSICAL}.*",
            f"model.layers.{EFFECTIVE}.*",
        ):
            scfg = NS(
                num_hidden_layers=EFFECTIVE,
                loop_physical_num_hidden_layers=PHYSICAL,
                quantization_config={"quantized_layers": {"x": {}}, "ignore": [ig]},
            )
            got_q = Glm5NextForConditionalGenerationNextN._resolve_nextn_quant_config(
                NS(), scfg, NS(get_name=lambda: "fp8")
            )
            self.assertIsNone(got_q)


class TestGlmLoopAliasingBlendAndWindow(CustomTestCase):
    def test_parameter_aliasing_rebind_blend_remap_and_state_reset(self):
        layout = resolve_glm_loop_layout(make_config())
        layers = nn.ModuleList([_Block(s) for s in range(EFFECTIVE)])
        for dst, src in layout.alias_pairs:
            layers[src].self_attn.indexer = nn.Linear(4, 4, bias=False)
            layers[dst].self_attn.indexer = None
            alias_module_parameters(layers[dst], layers[src])
        shared = GlmLoopSharedSlots(layers, layout)
        shared.snapshot_sources()

        src_s, dst_s = layout.first_cycle_start, layout.cycle_starts[1]
        repacked = nn.Parameter(torch.full((4, 4), 3.0))
        layers[src_s].inner.weight = repacked
        layers[src_s].self_attn.w_kc = torch.full((2, 2), 5.0)
        layers[src_s].self_attn.use_deep_gemm_bmm = True
        with torch.no_grad():
            layers[src_s].mlp.gate.e_score_correction_bias.fill_(2.0)
        shared.rebind()

        self.assertIs(layers[dst_s].inner.weight, repacked)
        self.assertIs(layers[dst_s].self_attn.w_kc, layers[src_s].self_attn.w_kc)
        self.assertIsNone(layers[dst_s].self_attn.indexer)
        self.assertEqual(
            layers[dst_s].mlp.correction_bias.data_ptr(),
            layers[src_s].mlp.gate.e_score_correction_bias.data.data_ptr(),
        )

        torch.testing.assert_close(
            blend_cycle_output(
                torch.tensor([[3.0, 3.0]]),
                torch.tensor([[1.0, 1.0]]),
                torch.tensor([[0.5]]),
            ),
            torch.tensor([[2.0, 2.0]]),
        )
        gate, x = nn.Linear(4, 1, bias=True), torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        torch.testing.assert_close(damp_beta(gate, x), damp_beta(gate, x * 8.0))
        torch.testing.assert_close(
            swiglu_clamped.__wrapped__(torch.tensor([[20.0, 2.0]]), 10.0),
            torch.nn.functional.silu(torch.tensor([[10.0]])) * torch.tensor([[2.0]]),
        )

        self.assertEqual(
            remap_glm_loop_weight_name(
                "model.language_model.layers.7.mlp.gate.weight", layout
            ),
            "model.layers.11.mlp.gate.weight",
        )
        mtp = f"model.language_model.layers.{PHYSICAL}.enorm.weight"
        self.assertEqual(list(iter_glm_loop_weights([(mtp, None)], layout)), [])
        self.assertEqual(
            list(iter_glm_loop_nextn_weights([(mtp, None)], layout)),
            [(f"model.layers.{EFFECTIVE}.enorm.weight", None)],
        )
        self.assertEqual(
            glm_loop_damp_gate_cycles(
                ["model.loop_damp_gates.0.weight", "model.loop_damp_gates.0.bias"]
            ),
            {0},
        )

        state = GlmLoopState(layout)
        state.query_buffer.take(
            num_rows=2, num_heads=4, head_dim=16, dtype=torch.bfloat16, device="cpu"
        )
        state.reset()
        self.assertIsNone(state.query_buffer.query)

    def test_window_slots_and_static_swa_capture_and_live_row_slice(self):
        req_to_token = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.tensor([0, 1, 1], dtype=torch.int64),
            positions=torch.tensor([1, 2, 2], dtype=torch.int64),
            valid_rows=torch.tensor([True, True, False]),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
        )
        torch.testing.assert_close(
            slots, torch.tensor([[11, 10], [22, 21], [0, 0]], dtype=slots.dtype)
        )
        asc = build_window_slots(
            req_to_token=req_to_token[:1],
            rows=torch.zeros(2, dtype=torch.int64),
            positions=torch.tensor([0, 2], dtype=torch.int64),
            valid_rows=torch.ones(2, dtype=torch.bool),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=False),
        )
        torch.testing.assert_close(
            asc, torch.tensor([[-1, 10], [11, 12]], dtype=asc.dtype)
        )

        calls = 0

        def _translate(idx):
            nonlocal calls
            calls += 1
            return idx * 10

        class _WinBackend(DeepseekSparseAttnBackend):
            def __init__(self):
                self._is_multistep_draft, self.runner_ids = False, None
                self.token_to_kv_pool = NS(
                    WINDOW_SUB_POOL="window_128",
                    translate_loc_from_full_to_swa=_translate,
                )
                self.forward_metadata = NS(window_locs=None, window_locs_src=None)

            def _has_static_swa_window_pool(self):
                return True

        wb, loc = _WinBackend(), torch.tensor([1, 2])
        with (
            patch.object(
                DeepseekSparseAttnBackend, "kv_layers", new=NS(plays=lambda *_: True)
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            wb.init_forward_metadata_in_graph(NS(out_cache_loc=loc))
            r1 = dsa_loop.kv_write_loc(wb, layer=NS(layer_id=8), loc=KVWriteLoc(loc))
            r2 = dsa_loop.kv_write_loc(wb, layer=NS(layer_id=8), loc=KVWriteLoc(loc))
            self.assertEqual(calls, 1)
            self.assertIs(r1.window_locs["window_128"], r2.window_locs["window_128"])

            ub = NS(
                _is_multistep_draft=False,
                kv_layers=NS(plays=lambda *_: True),
                runner_ids=NS(window_sub_pools=("sliding_window",)),
                forward_metadata=NS(window_locs={"sliding_window": torch.arange(128)}),
            )
            sliced = dsa_loop.kv_write_loc(
                ub, layer=NS(layer_id=8), loc=KVWriteLoc(torch.arange(100))
            )
            self.assertEqual(sliced.window_locs["sliding_window"].shape[0], 100)


class TestGlmLoopNextNAndLanguageModelOnly(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        pp = NS(is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1)
        get_parallel().override_permanently(pp_group=pp)

    def test_nextn_query_buffer_mrope_cp_and_lm_only_rejection(self):
        params = list(inspect.signature(_GlmLoopModelNextN.forward).parameters)
        self.assertEqual(
            params, ["self", "input_ids", "positions", "forward_batch", "input_embeds"]
        )
        qbuf = PaddedQueryBuffer()

        def _fail(*_a, **_k):
            qbuf.take(
                num_rows=4, num_heads=4, head_dim=16, dtype=torch.bfloat16, device="cpu"
            )
            raise RuntimeError("boom")

        with (
            patch.object(
                deepseek_nextn.DeepseekModelNextN,
                "__init__",
                lambda s, *a, **k: nn.Module.__init__(s),
            ),
            patch.object(deepseek_nextn.DeepseekModelNextN, "forward", _fail),
            patch.object(deepseek_nextn.DeepseekModelNextN, "forward_kv_only", _fail),
        ):
            inner = _GlmLoopModelNextN(NS(), query_buffer=qbuf)
            z = torch.zeros(4, dtype=torch.long)
            with self.assertRaisesRegex(RuntimeError, "boom"):
                inner.forward(z, z, NS(), input_embeds=torch.zeros(4, 8))
            self.assertIsNone(qbuf.query)
            with self.assertRaisesRegex(RuntimeError, "boom"):
                inner.forward_kv_only(z, positions=z, forward_batch=NS())
            self.assertIsNone(qbuf.query)

        def _body(*_a, **_k):
            m = nn.Module()
            m.embed_input_ids = lambda ids, _fb: torch.zeros(ids.shape[0], 16)
            return m

        tcfg = NS(
            rope_scaling={"mrope_section": [8, 12, 12]},
            vocab_size=32,
            hidden_size=16,
            tie_word_embeddings=False,
            q_lora_rank=None,
            mhc=False,
            n_routed_experts=2,
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
        )
        for lm_only in (False, True):
            hf = NS(
                architectures=["Glm5NextForConditionalGeneration"],
                language_model_only=lm_only,
                language_only=False,
                encoder_only=False,
                vision_config=None if lm_only else NS(hidden_size=32, num_heads=4),
                text_config=tcfg,
            )
            with (
                patch.object(deepseek_nextn, "DeepseekModelNextN", _body),
                patch.object(
                    deepseek_nextn, "ParallelLMHead", return_value=nn.Identity()
                ),
                patch.object(
                    deepseek_nextn, "LogitsProcessor", return_value=nn.Identity()
                ),
            ):
                draft = Glm5NextForConditionalGenerationNextN(hf)
            self.assertEqual(draft.is_mrope_enabled, not lm_only)
            ids, pos_1d = torch.arange(3), torch.arange(3)
            pos_3d = pos_1d.unsqueeze(0).expand(3, -1).clone()
            fmode = NS(is_decode=lambda: False, is_target_verify=lambda: False)
            fb = NS(
                input_ids=ids,
                positions=pos_1d,
                mrope_positions=None if lm_only else pos_3d,
                input_embeds=None,
                spec_info=None,
                forward_mode=fmode,
            )
            self.assertIs(draft.prepare_cp_inputs(fb)[1], pos_1d if lm_only else pos_3d)

        class _TMStub:
            _tokenize_one_request = TokenizerManager._tokenize_one_request
            model_config = NS(
                is_lm_only=True,
                hf_config=NS(architectures=["GlmLoopForConditionalGeneration"]),
            )
            mm_processor = None

        req = GenerateReqInput(rid="r0", input_ids=[1, 2], image_data=["img.png"])
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=NS(language_model_only=False),
        ):
            with self.assertRaisesRegex(ValueError, "language-model-only checkpoint"):
                asyncio.run(_TMStub()._tokenize_one_request(req))


class TestGlmLoopExpertLocation(CustomTestCase):
    def test_every_later_cycle_slot_shares_its_cycle_zero_placement(self):
        """Expert placement is per effective slot, but a later-cycle slot routes
        through its cycle-0 slot's expert weights; an unlisted pair would let a
        recorded placement send its tokens to the wrong experts."""
        config = make_config()
        expand_glm_loop_config(config)
        layout = resolve_glm_loop_layout(config)
        expert_config = (
            GlmLoopForConditionalGeneration.get_model_config_for_expert_location(config)
        )
        later_cycle_slots = [
            slot
            for slot in range(layout.first_cycle_start, layout.first_coda_slot)
            if layout.cycle_index(slot) > 0
        ]
        self.assertEqual(
            sorted(expert_config.shared_layers),
            [
                (slot, layout.first_cycle_start + layout.loop_offset(slot))
                for slot in later_cycle_slots
            ],
        )
        self.assertEqual(expert_config.num_layers, layout.effective_layers)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
