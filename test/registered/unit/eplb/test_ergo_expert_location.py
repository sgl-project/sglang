"""Unit tests for Ergo EPLB / non-contiguous & redundant expert placement (#56060)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import random
import types
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    _compute_logical_to_all_physical_map,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.layers.moe.token_dispatcher import base as _td
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4OnlineMoEMethod
from sglang.srt.models import ergo as ergo_mod
from sglang.srt.models.ergo import (
    ErgoForCausalLM,
    ErgoModel,
    ErgoMoEFeedForward,
)
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase

# EP 2, 4 logical experts + 2 redundant: rank 0 holds [0, 1, 2], rank 1 holds [3, 3, 0].
SAME_RANK_REPLICAS = [[0, 1, 2, 3, 3, 0]] * 2


def _make_metadata(layout, *, ep_size, nnodes, moe_ep_rank):
    physical_to_logical_map = torch.tensor(layout, dtype=torch.int64)
    num_logical_experts = int(physical_to_logical_map.max().item()) + 1
    with get_context().override_server_args(
        ep_size=ep_size,
        nnodes=nnodes,
        moe_a2a_backend="none",
        ep_dispatch_algorithm="dynamic",
    ):
        logical_to_all_physical_map = _compute_logical_to_all_physical_map(
            physical_to_logical_map=physical_to_logical_map,
            num_logical_experts=num_logical_experts,
            ep_size=ep_size,
            moe_ep_rank=moe_ep_rank,
        )
        return ExpertLocationMetadata._init_raw(
            ep_size=ep_size,
            physical_to_logical_map=physical_to_logical_map,
            logical_to_all_physical_map=logical_to_all_physical_map,
            moe_ep_rank=moe_ep_rank,
        )


@contextlib.contextmanager
def _published(metadata):
    previous = get_global_expert_location_metadata()
    set_global_expert_location_metadata(metadata, allow_overwrite=True)
    try:
        yield
    finally:
        set_global_expert_location_metadata(previous, allow_overwrite=True)


@contextlib.contextmanager
def _moe_dependencies(ep_size, ep_rank, *, redundant=0, shared_tp=None):
    parallel = types.SimpleNamespace(
        moe_tp_size=1,
        moe_ep_size=ep_size,
        moe_ep_rank=ep_rank,
        attn_tp_size=ep_size,
        attn_tp_rank=ep_rank,
        shared_experts_tp_size=shared_tp,
        enable_dp_lm_head=False,
    )
    moe = types.SimpleNamespace(ep_num_redundant_experts=redundant)
    with (
        patch.object(ergo_mod, "get_parallel", return_value=parallel),
        patch.object(ergo_mod, "get_exec", return_value=types.SimpleNamespace(moe=moe)),
        patch.object(ergo_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE),
        patch.object(ergo_mod, "use_ergo_mega_moe", return_value=False),
        patch.object(
            ergo_mod, "get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        ),
        patch.object(ergo_mod, "TopK"),
        patch.object(ergo_mod, "FusedMoE") as experts,
        patch.object(ergo_mod._lin, "ColumnParallelLinear") as up,
        patch.object(ergo_mod._lin, "RowParallelLinear") as down,
    ):
        experts.return_value.dispatcher = types.SimpleNamespace()
        experts.return_value.use_flashinfer_mxfp4_moe = False
        yield experts, up, down


def _stand_in_ergo_model(
    *,
    layer_id: int,
    n_loc: int,
    ep_rank: int,
    ep_size: int = 2,
    h: int = 8,
    mi: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    quant_method=None,
    quantize_experts_on_load: bool = False,
):
    """Lightweight ErgoForCausalLM + ErgoMoEFeedForward stand-in for CPU loading tests."""
    ex = nn.Module()
    ex.dispatcher = types.SimpleNamespace()
    ex.use_flashinfer_mxfp4_moe = False
    ex.num_local_experts = n_loc
    ex.quant_method = quant_method
    ex.params_dtype = torch.bfloat16
    if quantize_experts_on_load:
        ex.w13_weight = nn.Parameter(
            torch.zeros((n_loc, mi, h), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        ex.w2_weight = nn.Parameter(
            torch.zeros((n_loc, h, mi), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        ex.w13_weight_scale_inv = nn.Parameter(
            torch.zeros((n_loc, mi, 1), dtype=torch.uint8), requires_grad=False
        )
        ex.w2_weight_scale_inv = nn.Parameter(
            torch.zeros((n_loc, h, 1), dtype=torch.uint8), requires_grad=False
        )
    elif isinstance(quant_method, Mxfp4OnlineMoEMethod):
        ex.w13_weight = nn.Parameter(
            torch.zeros((n_loc, mi, h // 2), dtype=torch.uint8), requires_grad=False
        )
        ex.w2_weight = nn.Parameter(
            torch.zeros((n_loc, h, mi // 2), dtype=torch.uint8), requires_grad=False
        )
    elif isinstance(quant_method, Fp8MoEMethod):
        ex.w13_weight = nn.Parameter(
            torch.zeros((n_loc, mi, h), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        ex.w2_weight = nn.Parameter(
            torch.zeros((n_loc, h, mi), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        ex.w13_weight_scale_inv = nn.Parameter(
            torch.zeros((n_loc, 1, 1), dtype=torch.float32), requires_grad=False
        )
        ex.w2_weight_scale_inv = nn.Parameter(
            torch.zeros((n_loc, 1, 1), dtype=torch.float32), requires_grad=False
        )
    elif isinstance(quant_method, Mxfp4MoEMethod):
        ex.w13_weight = nn.Parameter(
            torch.zeros((n_loc, mi, h // 2), dtype=torch.uint8), requires_grad=False
        )
        ex.w2_weight = nn.Parameter(
            torch.zeros((n_loc, h, mi // 2), dtype=torch.uint8), requires_grad=False
        )
        ex.w13_weight_scale = nn.Parameter(
            torch.zeros((n_loc, mi, 1), dtype=torch.uint8), requires_grad=False
        )
        ex.w2_weight_scale = nn.Parameter(
            torch.zeros((n_loc, h, 1), dtype=torch.uint8), requires_grad=False
        )
    else:
        ex.w13_weight = nn.Parameter(
            torch.full((n_loc, mi, h), -1.0, dtype=dtype), requires_grad=False
        )
        ex.w2_weight = nn.Parameter(
            torch.full((n_loc, h, mi), -1.0, dtype=dtype), requires_grad=False
        )

    config = _ergo_config(num_experts=n_loc * ep_size)
    config.hidden_size = h
    config.moe_intermediate_size = mi
    backbone = nn.Module()
    backbone.layers = nn.ModuleList([nn.Module() for _ in range(layer_id + 1)])
    with (
        _moe_dependencies(ep_size, ep_rank) as (experts, _, _),
        patch.object(ergo_mod, "ErgoModel", return_value=backbone),
        patch.object(ergo_mod._vpe, "ParallelLMHead", return_value=nn.Identity()),
        patch.object(ergo_mod, "LogitsProcessor", return_value=nn.Identity()),
    ):
        experts.return_value = ex
        em = ErgoForCausalLM(config)
        ff = ErgoMoEFeedForward(config, layer_id, None, "ff")
    backbone.layers[layer_id].feed_forward = ff
    # These fixtures supply only the expert weights and per-expert scales.
    ff.gate_kernel = ff.router_bias = None
    ff.shared_expert_output_norm = nn.Identity()
    ff.quantize_experts_on_load = quantize_experts_on_load
    ff.expert_output_norm.scale.data.fill_(-1.0)
    return em, ff


def _ergo_config(num_experts: int) -> ErgoConfig:
    return ErgoConfig(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        global_attention_every_n_layers=2,
        local_attention_window=32,
        intermediate_size=256,
        num_experts=num_experts,
        num_experts_per_tok=2 if num_experts else 0,
        num_dense_blocks=1,
        first_dense_intermediate_size=256,
        moe_intermediate_size=64,
        shared_intermediate_size=64,
    )


class TestErgoExpertLocation(CustomTestCase):
    def test_routed_norm_slots_independent_of_shared_expert_tp(self):
        config = _ergo_config(num_experts=4)
        for size, group in ((None, "replicated"), (1, "replicated"), (2, "attn_tp")):
            with (
                self.subTest(shared_tp=size),
                _moe_dependencies(2, 1, redundant=2, shared_tp=size) as mocks,
            ):
                experts, up, down = mocks
                ff = ErgoMoEFeedForward(config, lid=1, qcfg=None, prefix="ff")
                self.assertEqual(experts.call_args.kwargs["num_experts"], 6)
                self.assertEqual(
                    ff.expert_output_norm.scale.shape, (3, config.hidden_size)
                )
                self.assertEqual(ff.first_local_expert_id, 3)
                self.assertEqual(ff.end_local_expert_id, 6)
                self.assertEqual(up.call_args.kwargs["parallel_group"], group)
                self.assertEqual(down.call_args.kwargs["parallel_group"], group)
                self.assertEqual(
                    down.call_args.kwargs["use_dp_attention_reduce"], group == "attn_tp"
                )

    def test_get_model_config_for_expert_location(self):
        moe_cfg = _ergo_config(num_experts=64)
        self.assertEqual(
            ErgoForCausalLM.get_model_config_for_expert_location(moe_cfg),
            ModelConfigForExpertLocation(
                num_layers=4,
                num_logical_experts=64,
                num_groups=None,
            ),
        )
        dense_cfg = _ergo_config(num_experts=0)
        self.assertIsNone(
            ErgoForCausalLM.get_model_config_for_expert_location(dense_cfg)
        )

    def test_load_weights_noncontiguous_and_redundant_slots(self):
        rng = random.Random(7)
        random_ep4 = []
        for _ in range(2):
            row = list(range(8)) + [rng.randrange(8) for _ in range(4)]
            rng.shuffle(row)
            random_ep4.append(row)

        cases = [
            ("permuted_ep2", [[3, 1, 2, 0], [2, 0, 3, 1]], 2, 1, 4),
            ("same_rank_replicas_ep2", SAME_RANK_REPLICAS, 2, 1, 4),
            ("random_redundant_ep4_2nodes", random_ep4, 4, 2, 8),
        ]
        h, mi = 8, 4
        for name, layout, ep_size, nnodes, num_logical in cases:
            n_loc = len(layout[0]) // ep_size
            up = torch.arange(num_logical * h * mi, dtype=torch.bfloat16).reshape(
                num_logical, h, mi
            )
            down = (
                torch.arange(num_logical * mi * h, dtype=torch.bfloat16).reshape(
                    num_logical, mi, h
                )
                + 1000
            )
            norm_s = torch.arange(num_logical * h, dtype=torch.float32).reshape(
                num_logical, h
            )

            for sharded in (False, True):
                for ep_rank in range(ep_size):
                    with self.subTest(name=name, sharded=sharded, ep_rank=ep_rank):
                        meta = _make_metadata(
                            layout, ep_size=ep_size, nnodes=nnodes, moe_ep_rank=ep_rank
                        )
                        em, ff = _stand_in_ergo_model(
                            layer_id=1,
                            n_loc=n_loc,
                            ep_rank=ep_rank,
                            ep_size=ep_size,
                            h=h,
                            mi=mi,
                        )
                        pfx = "layers.1.feed_forward"
                        if not sharded:
                            items = [
                                (f"{pfx}.up_proj", up),
                                (f"{pfx}.down_proj", down),
                                (f"{pfx}.expert_output_norm.scale", norm_s),
                            ]
                        else:
                            step = max(1, num_logical // 4)
                            items = []
                            for s in range(0, num_logical, step):
                                e = min(num_logical, s + step)
                                items.append((f"{pfx}.up_proj[{s}:{e}]", up[s:e]))
                                items.append((f"{pfx}.down_proj[{s}:{e}]", down[s:e]))
                                items.append(
                                    (
                                        f"{pfx}.expert_output_norm.scale[{s}:{e}]",
                                        norm_s[s:e],
                                    )
                                )

                        with (
                            _published(meta),
                            patch.object(
                                ergo_mod,
                                "get_parallel",
                                return_value=types.SimpleNamespace(
                                    tp_rank=ep_rank, moe_ep_rank=ep_rank
                                ),
                            ),
                        ):
                            em.load_weights(items)

                        expected_logical = layout[1][
                            ep_rank * n_loc : (ep_rank + 1) * n_loc
                        ]
                        for slot, lid in enumerate(expected_logical):
                            self.assertTrue(
                                torch.equal(ff.experts.w13_weight[slot], up[lid].t())
                            )
                            self.assertTrue(
                                torch.equal(ff.experts.w2_weight[slot], down[lid].t())
                            )
                            self.assertTrue(
                                torch.equal(
                                    ff.expert_output_norm.scale[slot], norm_s[lid]
                                )
                            )

    def test_noncontiguous_slots_write_host_backed_stack(self):
        """Host-backed experts must not write into the device parameter placeholder."""
        _, ff = _stand_in_ergo_model(layer_id=0, n_loc=3, ep_rank=0)
        param = ff.experts.w13_weight
        host = torch.full_like(param, -2.0)
        ff.host_expert_weights = {"up_proj": host}
        weights = torch.arange(64, dtype=param.dtype).reshape(2, 8, 4)
        slots = ergo_mod._load_experts(
            ff, "up_proj", param, weights, 0, matches=[(0, 1), (2, 0)]
        )
        self.assertEqual(slots, [0, 2])
        self.assertTrue(torch.equal(host[0], weights[1].t()))
        self.assertTrue(torch.equal(host[2], weights[0].t()))
        self.assertTrue((host[1] == -2).all())
        self.assertTrue((param == -1).all())

    def test_load_weights_quantized_and_online_paths(self):
        # Rank 1 holds logical experts [3, 3, 0] (non-contiguous + same-rank replica).
        meta = _make_metadata(SAME_RANK_REPLICAS, ep_size=2, nnodes=1, moe_ep_rank=1)
        pfx = "layers.1.feed_forward"
        h, mi = 8, 4
        expected_logical = [3, 3, 0]

        # 1. Pre-quantized FP8 (1-byte weights are NOT transposed).
        em, ff = _stand_in_ergo_model(
            layer_id=1,
            n_loc=3,
            ep_rank=1,
            h=h,
            mi=mi,
            quant_method=Mock(spec=Fp8MoEMethod),
        )
        up_fp8 = (
            torch.arange(4 * mi * h, dtype=torch.float32)
            .reshape(4, mi, h)
            .to(torch.float8_e4m3fn)
        )
        down_fp8 = (
            (torch.arange(4 * h * mi, dtype=torch.float32) + 1)
            .reshape(4, h, mi)
            .to(torch.float8_e4m3fn)
        )
        up_sc = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1, 1)
        down_sc = torch.arange(11, 15, dtype=torch.float32).reshape(4, 1, 1)
        norm_s = torch.arange(4 * h, dtype=torch.float32).reshape(4, h)
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=1, moe_ep_rank=1),
            ),
        ):
            em.load_weights(
                [
                    (f"{pfx}.up_proj", up_fp8),
                    (f"{pfx}.down_proj", down_fp8),
                    (f"{pfx}.up_proj_scale", up_sc),
                    (f"{pfx}.down_proj_scale", down_sc),
                    (f"{pfx}.expert_output_norm.scale", norm_s),
                ]
            )
        for slot, lid in enumerate(expected_logical):
            self.assertTrue(
                torch.equal(
                    ff.experts.w13_weight[slot].view(torch.uint8),
                    up_fp8[lid].view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(ff.experts.w13_weight_scale_inv[slot], up_sc[lid])
            )
            self.assertTrue(
                torch.equal(ff.experts.w2_weight_scale_inv[slot], down_sc[lid])
            )

        # 2. Pre-quantized MXFP4.
        em, ff = _stand_in_ergo_model(
            layer_id=1,
            n_loc=3,
            ep_rank=1,
            h=h,
            mi=mi,
            quant_method=Mock(spec=Mxfp4MoEMethod),
        )
        up_p4 = torch.arange(4 * mi * (h // 2), dtype=torch.uint8).reshape(
            4, mi, h // 2
        )
        down_p4 = torch.arange(4 * h * (mi // 2), dtype=torch.uint8).reshape(
            4, h, mi // 2
        )
        up_s4 = torch.arange(4 * mi, dtype=torch.uint8).reshape(4, mi, 1)
        down_s4 = torch.arange(4 * h, dtype=torch.uint8).reshape(4, h, 1)
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=1, moe_ep_rank=1),
            ),
        ):
            em.load_weights(
                [
                    (f"{pfx}.up_proj", up_p4),
                    (f"{pfx}.down_proj", down_p4),
                    (f"{pfx}.up_proj_scale", up_s4),
                    (f"{pfx}.down_proj_scale", down_s4),
                    (f"{pfx}.expert_output_norm.scale", norm_s),
                ]
            )
        for slot, lid in enumerate(expected_logical):
            self.assertTrue(torch.equal(ff.experts.w13_weight[slot], up_p4[lid]))
            self.assertTrue(torch.equal(ff.experts.w13_weight_scale[slot], up_s4[lid]))

        # 3. Online MXFP4 (both contiguous and non-contiguous slices into load_online_slab).
        recorded = []
        qm_online = Mock(spec=Mxfp4OnlineMoEMethod)

        def _fake_load_online_slab(layer, param_name, sl, slab):
            recorded.append((param_name, sl, slab.clone()))

        qm_online.load_online_slab = _fake_load_online_slab
        em, ff = _stand_in_ergo_model(
            layer_id=1, n_loc=3, ep_rank=1, h=h, mi=mi, quant_method=qm_online
        )
        up_bf16 = torch.arange(4 * h * mi, dtype=torch.bfloat16).reshape(4, h, mi)
        down_bf16 = torch.arange(4 * mi * h, dtype=torch.bfloat16).reshape(4, mi, h)
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=1, moe_ep_rank=1),
            ),
        ):
            # Sharded load: [0:2] matches only slot 2 (logical 0); [2:4] matches slots 0, 1 (logical 3, 3).
            em.load_weights(
                [
                    (f"{pfx}.up_proj[0:2]", up_bf16[0:2]),
                    (f"{pfx}.up_proj[2:4]", up_bf16[2:4]),
                    (f"{pfx}.down_proj", down_bf16),
                    (f"{pfx}.expert_output_norm.scale", norm_s),
                ]
            )
        up_by_slot = {}
        for pname, sl, slab in recorded:
            if pname == "w13_weight":
                for idx, slot in enumerate(range(sl.start, sl.stop)):
                    up_by_slot[slot] = slab[idx]
        for slot, lid in enumerate(expected_logical):
            self.assertTrue(torch.equal(up_by_slot[slot], up_bf16[lid].t()))

        # 4. Online MXFP8 (quantize_experts_on_load=True) with mocked quantizer on CPU.
        em, ff = _stand_in_ergo_model(
            layer_id=1, n_loc=3, ep_rank=1, h=h, mi=mi, quantize_experts_on_load=True
        )

        def _fake_mxfp8_quant(t):
            qw = t.to(torch.float8_e4m3fn)
            su8 = (t[:, 0].abs().to(torch.int64) % 251).to(torch.uint8).unsqueeze(-1)
            return qw, su8

        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=1, moe_ep_rank=1),
            ),
            patch.object(
                ergo_mod, "mxfp8_group_quantize", side_effect=_fake_mxfp8_quant
            ),
        ):
            em.load_weights(
                [
                    (f"{pfx}.up_proj[0:2]", up_bf16[0:2]),
                    (f"{pfx}.up_proj[2:4]", up_bf16[2:4]),
                    (f"{pfx}.down_proj", down_bf16),
                    (f"{pfx}.expert_output_norm.scale", norm_s),
                ]
            )
        for slot, lid in enumerate(expected_logical):
            want_qw, want_sc = _fake_mxfp8_quant(up_bf16[lid].t().contiguous())
            self.assertTrue(
                torch.equal(
                    ff.experts.w13_weight[slot].view(torch.uint8),
                    want_qw.view(torch.uint8),
                )
            )
            self.assertTrue(torch.equal(ff.experts.w13_weight_scale_inv[slot], want_sc))

    def test_load_weights_duplicate_missing_and_reload(self):
        meta = _make_metadata(
            [[2, 0, 3, 1], [2, 0, 3, 1]], ep_size=2, nnodes=1, moe_ep_rank=0
        )
        pfx = "layers.1.feed_forward"
        h, mi = 8, 4
        up = torch.arange(4 * h * mi, dtype=torch.bfloat16).reshape(4, h, mi)
        down = torch.arange(4 * mi * h, dtype=torch.bfloat16).reshape(4, mi, h)
        norm_s = torch.arange(4 * h, dtype=torch.float32).reshape(4, h)

        # Duplicate shard for expert_output_norm.scale raises on initial load.
        em, _ = _stand_in_ergo_model(layer_id=1, n_loc=2, ep_rank=0, h=h, mi=mi)
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=0, moe_ep_rank=0),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "Duplicate Ergo experts"):
                em.load_weights(
                    [
                        (f"{pfx}.expert_output_norm.scale[0:3]", norm_s[0:3]),
                        (f"{pfx}.expert_output_norm.scale[2:4]", norm_s[2:4]),
                    ]
                )

        # Missing local logical expert (rank 0 needs logical 2 and 0; omit [2:4]) raises.
        em, _ = _stand_in_ergo_model(layer_id=1, n_loc=2, ep_rank=0, h=h, mi=mi)
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=0, moe_ep_rank=0),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "1/2"):
                em.load_weights(
                    [
                        (f"{pfx}.up_proj[0:2]", up[0:2]),
                        (f"{pfx}.down_proj", down),
                        (f"{pfx}.expert_output_norm.scale", norm_s),
                    ]
                )

        # Initial load + reload after metadata placement change succeeds cleanly.
        em, ff = _stand_in_ergo_model(layer_id=1, n_loc=2, ep_rank=0, h=h, mi=mi)
        items = [
            (f"{pfx}.up_proj", up),
            (f"{pfx}.down_proj", down),
            (f"{pfx}.expert_output_norm.scale", norm_s),
        ]
        with (
            _published(meta),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=0, moe_ep_rank=0),
            ),
        ):
            em.load_weights(items)
        self.assertTrue(em._weights_loaded)
        self.assertTrue(torch.equal(ff.expert_output_norm.scale[0], norm_s[2]))

        meta_new = _make_metadata(
            [[1, 3, 0, 2], [1, 3, 0, 2]], ep_size=2, nnodes=1, moe_ep_rank=0
        )
        with (
            _published(meta_new),
            patch.object(
                ergo_mod,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_rank=0, moe_ep_rank=0),
            ),
        ):
            em.load_weights(items)
        self.assertTrue(torch.equal(ff.experts.w13_weight[0], up[1].t()))
        self.assertTrue(torch.equal(ff.experts.w13_weight[1], up[3].t()))
        self.assertTrue(torch.equal(ff.expert_output_norm.scale[0], norm_s[1]))
        self.assertTrue(torch.equal(ff.expert_output_norm.scale[1], norm_s[3]))

    def test_routed_experts_weights_of_layer_includes_norm_scale(self):
        em, ff = _stand_in_ergo_model(
            layer_id=1,
            n_loc=3,
            ep_rank=0,
            quant_method=Mock(spec=Fp8MoEMethod),
        )
        # Add a non-local global parameter and correction_bias; both must be excluded.
        global_param = nn.Parameter(torch.zeros((6, 1)), requires_grad=False)
        global_param._sglang_require_global_experts = True
        ff.experts.w13_input_scale = global_param
        ff.experts.correction_bias = nn.Parameter(
            torch.zeros((3,)), requires_grad=False
        )
        # Layer 0 is dense (not ErgoMoEFeedForward).
        em.model.layers[0].feed_forward = nn.Linear(8, 8)
        weights_map = em.routed_experts_weights_of_layer
        self.assertEqual(list(weights_map.keys()), [1])
        ptrs = {t.data_ptr() for t in weights_map[1]}
        self.assertIn(ff.experts.w13_weight.data.data_ptr(), ptrs)
        self.assertIn(ff.experts.w2_weight.data.data_ptr(), ptrs)
        self.assertIn(ff.experts.w13_weight_scale_inv.data.data_ptr(), ptrs)
        self.assertIn(ff.experts.w2_weight_scale_inv.data.data_ptr(), ptrs)
        self.assertIn(ff.expert_output_norm.scale.data.data_ptr(), ptrs)
        self.assertNotIn(global_param.data.data_ptr(), ptrs)
        self.assertNotIn(ff.experts.correction_bias.data.data_ptr(), ptrs)
        for t in weights_map[1]:
            self.assertEqual(t.shape[0], 3)

    def test_ergo_model_forward_sets_current_layer_for_recorder(self):
        seen_layers = []

        class _FakeRecorder:
            @contextlib.contextmanager
            def with_current_layer(self, lid):
                seen_layers.append(("enter", lid))
                try:
                    yield
                finally:
                    seen_layers.append(("exit", lid))

        class _FakeLayer(nn.Module):
            def __init__(self, lid):
                super().__init__()
                self.lid = lid
                self.attention_norm = lambda x: x

            def forward(
                self, res, hidden, next_norm, positions, forward_batch, *, seq_shard
            ):
                seen_layers.append(("run", self.lid))
                return res, hidden

        config = _ergo_config(num_experts=4)
        config.num_hidden_layers = 3
        config.hidden_size = 8
        with (
            patch.object(ergo_mod, "is_dp_attention_enabled", return_value=False),
            patch.object(ergo_mod._vpe, "VocabParallelEmbedding"),
            patch.object(ergo_mod, "use_ergo_mega_moe", return_value=False),
            patch.object(
                ergo_mod, "ErgoBlock", side_effect=[_FakeLayer(i) for i in range(3)]
            ),
        ):
            model = ErgoModel(config)
        embeds = torch.ones((2, 8), dtype=torch.bfloat16)
        with patch.object(
            ergo_mod,
            "get_global_expert_distribution_recorder",
            return_value=_FakeRecorder(),
        ):
            model.forward(
                input_ids=None,
                positions=None,
                forward_batch=types.SimpleNamespace(
                    forward_mode=ergo_mod.ForwardMode.DECODE
                ),
                input_embeds=embeds,
            )

        self.assertEqual(
            seen_layers,
            [
                ("enter", 0),
                ("run", 0),
                ("exit", 0),
                ("enter", 1),
                ("run", 1),
                ("exit", 1),
                ("enter", 2),
                ("run", 2),
                ("exit", 2),
            ],
        )

    @unittest.skipUnless(
        torch.cuda.is_available(), "requires CUDA for Triton norm kernels"
    )
    def test_finalize_routes_uses_physical_slot_norm_scale(self):
        h, n_loc, eps = 64, 3, 1e-6
        _, ff = _stand_in_ergo_model(layer_id=1, n_loc=n_loc, ep_rank=1, h=h)
        ff.expert_output_norm.cuda()
        # Distinct per-physical-slot scales simulating non-contiguous/replicated placement.
        scales = (
            torch.tensor([0.5, 2.0, 3.5], dtype=torch.float32, device="cuda")[:, None]
            .expand(n_loc, h)
            .contiguous()
        )
        ff.expert_output_norm.scale.data.copy_(scales)

        # 1. StandardCombineInput (local slot IDs including -1 remote drop sentinel).
        hs = torch.randn((4, 2, h), dtype=torch.bfloat16, device="cuda")
        ids = torch.tensor(
            [[2, -1], [0, 1], [-1, -1], [1, 2]], dtype=torch.int32, device="cuda"
        )
        rw = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.25, 0.75]],
            dtype=torch.float32,
            device="cuda",
        )
        ref = torch.zeros((4, h), dtype=torch.float32, device="cuda")
        for t in range(4):
            for k in range(2):
                slot = int(ids[t, k].item())
                if 0 <= slot < n_loc:
                    v = hs[t, k].float()
                    n = (v * torch.rsqrt((v * v).mean() + eps) * scales[slot]).to(
                        torch.bfloat16
                    )
                    ref[t] += n.float() * rw[t, k]

        d_out = StandardDispatchOutput(
            hidden_states=hs,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=rw, topk_ids=ids, router_logits=None
            ),
        )
        res = ff._finalize_routes(d_out, StandardCombineInput(hs.clone()))
        torch.testing.assert_close(res.hidden_states.float(), ref, atol=2e-2, rtol=2e-2)

        # DeepGEMM returns compact rows and indices into those rows.
        valid = ids >= 0
        indices = torch.full_like(ids, -1)
        rows = hs[valid]
        indices[valid] = torch.arange(rows.shape[0], device="cuda", dtype=torch.int32)
        indexed = ff._finalize_routes(
            d_out, StandardCombineInput(rows, route_index=indices)
        )
        torch.testing.assert_close(
            indexed.hidden_states.float(), ref, atol=2e-2, rtol=2e-2
        )

        # 2. DeepEPv2CombineInput EXPANDED layout (expert_rmsnorm_masked_inplace).
        alignment = 4
        hs_exp = torch.randn((12, h), dtype=torch.bfloat16, device="cuda")
        ends = torch.tensor([2, 6, 11], dtype=torch.int32, device="cuda")
        rw_exp = torch.rand((12,), dtype=torch.float32, device="cuda")
        ref_exp = hs_exp.clone()
        starts = [0, 4, 8]
        for slot in range(n_loc):
            for row in range(starts[slot], int(ends[slot].item())):
                v = hs_exp[row].float()
                n = (v * torch.rsqrt((v * v).mean() + eps) * scales[slot]).to(
                    torch.bfloat16
                )
                ref_exp[row] = (n.float() * rw_exp[row]).to(torch.bfloat16)

        d_exp = types.SimpleNamespace(
            expected_m=12,
            psum_num_recv_tokens_per_expert=ends,
            expert_alignment=alignment,
        )
        c_exp = DeepEPv2CombineInput(
            hs_exp.clone(), rw_exp, routewise_layout=_td.RoutewiseLayout.EXPANDED
        )
        res_exp = ff._finalize_routes(d_exp, c_exp)
        torch.testing.assert_close(res_exp.hidden_states, ref_exp, atol=2e-2, rtol=2e-2)

        # 3. DeepEPv2CombineInput TOKEN_TOPK layout.
        d_tt = types.SimpleNamespace(topk_ids=ids)
        c_tt = DeepEPv2CombineInput(
            hs.clone(), rw, routewise_layout=_td.RoutewiseLayout.TOKEN_TOPK
        )
        res_tt = ff._finalize_routes(d_tt, c_tt)
        torch.testing.assert_close(
            res_tt.hidden_states.float(), ref, atol=2e-2, rtol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
