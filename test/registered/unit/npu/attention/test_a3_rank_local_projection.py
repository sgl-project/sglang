"""CPU checks for rank-local DSA projections on A3 and A5."""

import ast
import hashlib
import logging
import operator
import unittest
from enum import Enum
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[5]
ATTENTION = (
    "python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py"
)
MODEL = "python/sglang/srt/models/deepseek_v2.py"


def load_source(relative_path, names, namespace, owner=None):
    """Compile only the named definitions out of a module that needs an NPU.

    The functions under test are the shipped source; only their imports are
    replaced by ``namespace``.
    """
    body = ast.parse((REPO / relative_path).read_text()).body
    if owner is not None:
        body = next(node for node in body if getattr(node, "name", None) == owner).body
    chosen = [
        node
        for node in body
        if getattr(node, "name", None) in names
        or (
            isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) in names for target in node.targets)
        )
    ]
    found = {
        node.name
        for node in chosen
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    found |= {
        target.id
        for node in chosen
        if isinstance(node, ast.Assign)
        for target in node.targets
    }
    assert found == set(names), f"{relative_path}: missing {set(names) - found}"
    module = ast.Module(chosen, type_ignores=[])
    exec(compile(module, str(REPO / relative_path), "exec"), namespace)
    return namespace


class _MoE:
    """Stands in for DeepseekV2MoE in the eligibility source."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


class _BatchVariant(Enum):
    ORDINARY = "ordinary"
    SEQUENCE_PARALLEL = "sequence_parallel"


class _TokenAxis:
    ATTN_TP = "attn_tp"


class TestRankLocalProjectionEquivalence(CustomTestCase):
    def test_local_v_and_o_match_restored_tp_projection(self):
        """Projecting V and O on this rank's rows must equal the boundary path.

        Reference: every receiving rank j keeps its own heads for the full
        token batch (the inverse redistribution), applies its local o_proj,
        and the partials sum across ranks. The local path projects the
        rank-major full-head V output through the replicated O weight.
        """
        torch.manual_seed(11)
        for ranks, tokens, heads, d_latent, d_v, hidden in product(
            (2, 4, 8), (5, 13), (2, 3), (16,), (8,), (32,)
        ):
            rows = -(-tokens // ranks)  # ceil: the padded per-rank row count
            # Per-rank latent rows carrying every rank's head block, and the
            # per-rank local V and o_proj weights.
            latent = [torch.randn(rows, heads * ranks, d_latent) for _ in range(ranks)]
            w_vc = [torch.randn(heads, d_latent, d_v) for _ in range(ranks)]
            o_weight = [
                torch.randn(hidden, heads * d_v) for _ in range(ranks)
            ]  # o_proj.weight is (out, in_local)

            # Reference: rank j owns head block j; it receives every rank's
            # rows for that block and reorders them into token order.
            ref = torch.zeros(tokens, hidden)
            for j in range(ranks):
                partial = torch.zeros(tokens, heads * d_v)
                for r in range(ranks):
                    start = r * rows
                    count = min(rows, tokens - start)
                    if count <= 0:
                        continue
                    block = latent[r][:, j * heads : (j + 1) * heads, :]
                    values = torch.einsum("rhd,hdv->rhv", block, w_vc[j])
                    partial[start : start + count] = values[:count].reshape(count, -1)
                ref += partial @ o_weight[j].t()

            # Local path on rank 0's rows: replicated V then replicated O.
            w_vc_full = torch.cat(w_vc, dim=0)
            o_full = torch.cat([w.t().contiguous() for w in o_weight], dim=0)
            values = torch.einsum("rhD,hDv->rhv", latent[0], w_vc_full)
            local = values.reshape(rows, -1) @ o_full

            valid = min(rows, tokens)
            torch.testing.assert_close(local[:valid], ref[:valid], atol=1e-4, rtol=1e-4)


class TestRankLocalEligibility(CustomTestCase):
    """Only a layer the rank-local path was designed for may skip the boundary."""

    def setUp(self):
        self.state = SimpleNamespace(
            agreed=True,
            lora=False,
            variant=_BatchVariant.ORDINARY,
            sharded={_TokenAxis.ATTN_TP},
            plan=SimpleNamespace(rows=10, num_tokens_pad=12),
            pending=None,
            residual_rows=12,
        )
        state = self.state
        self.ns = load_source(
            MODEL,
            ("_a3_rank_local_layer_supported", "_a3_local_projection_plan"),
            {
                "torch": torch,
                "DeepseekV2MoE": _MoE,
                "BatchVariant": _BatchVariant,
                "TokenAxis": _TokenAxis,
                "get_lora": lambda: SimpleNamespace(enable_lora=state.lora),
                "get_dsa_token_shard_plan": lambda forward_batch: state.plan,
                "residual_batch": SimpleNamespace(
                    stream_of=lambda forward_batch: SimpleNamespace(
                        pending=state.pending,
                        residual=torch.zeros(state.residual_rows, 4),
                    )
                ),
                "a3_rank_local_agreed": lambda: state.agreed,
            },
            owner="DeepseekV2DecoderLayer",
        )

    def plan(self, **overrides):
        layer = SimpleNamespace(
            config=SimpleNamespace(model_type="glm_moe_dsa"),
            self_attn=SimpleNamespace(use_dsa=True),
            is_nextn=False,
            mlp=_MoE(
                is_hash=False,
                topk=SimpleNamespace(
                    topk_config=SimpleNamespace(scoring_func="sigmoid")
                ),
                _shared_expert_tp1=True,
                num_fused_shared_experts=0,
            ),
            ffn_boundary=SimpleNamespace(
                plan=SimpleNamespace(
                    path_for=lambda forward_batch: SimpleNamespace(
                        entry=SimpleNamespace(
                            input_rows=SimpleNamespace(sharded=self.state.sharded)
                        )
                    ),
                    variant_for=lambda forward_batch: self.state.variant,
                ),
                fusions=None,
            ),
        )
        supported = self.ns["_a3_rank_local_layer_supported"]
        layer._a3_rank_local_layer_supported = lambda: supported(layer)
        for path, value in overrides.items():
            holder, _, attribute = path.rpartition(".")
            target = operator.attrgetter(holder)(layer) if holder else layer
            setattr(target, attribute, value)
        return self.ns["_a3_local_projection_plan"](layer, None)

    def test_supported_layer_keeps_its_rows_local(self):
        self.assertIs(self.plan(), self.state.plan)

    def test_unsupported_layers_keep_the_ordinary_boundary(self):
        cases = {
            "another model": {"config.model_type": "deepseek_v3"},
            "non-DSA attention": {"self_attn.use_dsa": False},
            "MTP draft layer": {"is_nextn": True},
            "dense MLP": {"mlp": object()},
            "hash routing": {"mlp.is_hash": True},
            "softmax scoring": {"mlp.topk.topk_config.scoring_func": "softmax"},
            "TP-sharded shared expert": {"mlp._shared_expert_tp1": False},
            "fused shared experts": {"mlp.num_fused_shared_experts": 1},
            "fused boundary kernels": {"ffn_boundary.fusions": object()},
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                self.assertIsNone(self.plan(**overrides))

    def test_lora_and_non_ordinary_batches_keep_the_ordinary_boundary(self):
        self.assertIs(self.plan(), self.state.plan)
        self.state.lora = True
        self.assertIsNone(self.plan())
        self.state.lora = False
        self.state.variant = _BatchVariant.SEQUENCE_PARALLEL
        self.assertIsNone(self.plan())

    def test_the_path_needs_the_rank_agreement(self):
        self.state.agreed = False
        self.assertIsNone(self.plan())

    def test_batch_dependent_conditions(self):
        self.assertIs(self.plan(), self.state.plan)
        # An FFN entry that expects the gathered batch cannot take local rows.
        self.state.sharded = set()
        self.assertIsNone(self.plan())
        self.state.sharded = {_TokenAxis.ATTN_TP}
        self.state.plan = None
        self.assertIsNone(self.plan())
        self.state.plan = SimpleNamespace(rows=10, num_tokens_pad=12)
        self.state.pending = object()
        self.assertIsNone(self.plan())
        self.state.pending = None
        # Already-local rows, or the padded full batch this rank slices itself.
        for rows in (10, 12):
            self.state.residual_rows = rows
            self.assertIs(self.plan(), self.state.plan)
        self.state.residual_rows = 11
        self.assertIsNone(self.plan())


class TestRankAgreement(CustomTestCase):
    """The local path stays off until every attention-TP rank agrees."""

    def setUp(self):
        self.group = SimpleNamespace(world_size=0, codes=[], submitted=[])
        self.group.all_gather_into_tensor = self._gather
        self.ns = load_source(
            ATTENTION,
            (
                "_A3_RANK_LOCAL_AGREED",
                "_RANK_LOCAL_DEVICE",
                "a3_rank_local_agreed",
                "a3_rank_local_layer_facts",
                "a3_rank_local_signature",
                "agree_a3_rank_local_eligibility",
            ),
            {
                "hashlib": hashlib,
                "torch": torch,
                "logger": logging.getLogger("rank-agreement-test"),
                "get_parallel": lambda: SimpleNamespace(
                    attn_tp_group=self.group, pp_size=1
                ),
                "a3_local_output_weight": lambda attention: attention.weight,
            },
        )
        self.ns["_RANK_LOCAL_DEVICE"] = "cpu"
        self.agree = self.ns["agree_a3_rank_local_eligibility"]
        self.agreed = self.ns["a3_rank_local_agreed"]
        self.facts = self.ns["a3_rank_local_layer_facts"]
        self.signature = self.ns["a3_rank_local_signature"]

    def _gather(self, output, mine):
        self.group.submitted.append(int(mine.item()))
        output.copy_(torch.tensor(self.group.codes, dtype=torch.int64))

    @staticmethod
    def model(weight=True):
        def decoder():
            attention = SimpleNamespace(
                weight=object() if weight else None,
                attn_mqa_for_dsa_token_shard=object(),
                w_kc_full=object(),
                w_vc_full=object(),
            )
            return SimpleNamespace(
                self_attn=attention,
                ffn_boundary=SimpleNamespace(fusions=None),
                _a3_rank_local_layer_supported=lambda: True,
            )

        return SimpleNamespace(layers=[decoder(), decoder()])

    def digest_of(self, model):
        return self.signature([self.facts(decoder) for decoder in model.layers])

    def test_the_path_is_off_until_the_ranks_have_agreed(self):
        self.assertFalse(self.agreed())

    def test_identical_ranks_agree_on_the_layer_set(self):
        model = self.model()
        digest = self.digest_of(model)
        self.group.world_size = 4
        self.group.codes = [digest] * 4
        self.assertTrue(self.agree(model))
        self.assertTrue(self.agreed())
        self.assertEqual(self.group.submitted, [digest])

    def test_one_differing_rank_disables_the_path_on_every_rank(self):
        model = self.model()
        digest = self.digest_of(model)
        self.group.world_size = 4
        self.group.codes = [digest, digest, digest + 1, digest]
        # Every rank gathers the same list, so every rank decides the same.
        self.assertEqual([self.agree(model) for _ in range(4)], [False] * 4)
        self.assertFalse(self.agreed())

    def test_a_layer_only_one_rank_can_project_changes_the_digest(self):
        digest = self.digest_of(self.model())
        self.assertNotEqual(digest, self.digest_of(self.model(weight=False)))
        self.assertEqual(digest, self.digest_of(self.model()))
        self.assertTrue(0 <= digest < 2**63)

    def test_a_model_without_layers_never_collects(self):
        self.group.world_size = 4
        self.assertFalse(self.agree(SimpleNamespace()))
        self.assertEqual(self.group.submitted, [])
        self.assertFalse(self.agreed())


class TestLocalProjectionChecks(CustomTestCase):
    """The shipped projection refuses a geometry it cannot account for."""

    def setUp(self):
        self.group = SimpleNamespace(world_size=4)
        self.group.all_gather_into_tensor = lambda output, mine: output.copy_(
            mine.repeat(4, 1)
        )
        self.ns = load_source(
            ATTENTION,
            ("RankLocalDsaOutput", "_a3_alloc_o", "_project_local_dsa_rows"),
            {
                "torch": torch,
                "NamedTuple": NamedTuple,
                "get_parallel": lambda: SimpleNamespace(attn_tp_group=self.group),
                "a3_local_output_weight": lambda m: m.o_proj.weight,
                "print_info_once": lambda *args, **kwargs: None,
            },
        )
        torch.manual_seed(23)
        self.m = SimpleNamespace(
            o_proj=SimpleNamespace(
                output_size=32, weight=torch.randn(32, 16, dtype=torch.bfloat16)
            ),
            num_local_heads=2,
            v_head_dim=8,
        )
        self.plan = SimpleNamespace(rows=5, local_start=0, local_end=3)
        self.project = self.ns["_project_local_dsa_rows"]

    def test_local_rows_project_through_every_ranks_heads(self):
        # Every rank's two heads for five rows, already narrowed to v_head_dim.
        values = torch.randn(5, 2 * 4, 8, dtype=torch.bfloat16)
        output = self.project(self.m, values, self.plan).hidden_states
        self.assertEqual(tuple(output.shape), (5, 32))
        o_weight = self.m.o_proj.weight.t().repeat(4, 1)
        expected = values.reshape(5, 64).clone()
        expected[3:].zero_()
        torch.testing.assert_close(output, expected @ o_weight)
        self.assertTrue(torch.all(output[3:] == 0))

    def test_unexpected_width_is_an_error_not_a_wrong_result(self):
        values = torch.randn(5, 3 * 16, dtype=torch.bfloat16)  # three ranks' blocks
        with self.assertRaisesRegex(RuntimeError, "expected width 64"):
            self.project(self.m, values, self.plan)

    def test_other_dtypes_fall_back_to_the_ordinary_boundary(self):
        values = torch.randn(5, 8, 16, dtype=torch.float16)
        self.assertIsNone(self.project(self.m, values, self.plan))


class TestA5Mxfp8OutputGather(CustomTestCase):
    def test_gathers_payload_and_scale_pairs_in_attention_rank_order(self):
        namespace = load_source(
            ATTENTION,
            ("MXFP8OutputWeight", "_gather_a5_output_weight"),
            {"NamedTuple": NamedTuple, "torch": torch},
        )
        pack = namespace["MXFP8OutputWeight"]
        gather = namespace["_gather_a5_output_weight"]
        weights = [
            torch.arange(start, start + 128, dtype=torch.uint8).reshape(64, 2)
            for start in (0, 128)
        ]
        scales = [
            torch.tensor(values, dtype=torch.uint8).reshape(1, 2, 2)
            for values in ([1, 3, 5, 7], [2, 4, 6, 8])
        ]
        package = pack(weights[0].view(torch.float8_e4m3fn), scales[0])
        peer_payloads = iter(
            [
                torch.cat([w.transpose(0, 1) for w in weights]),
                torch.cat([sf.transpose(0, 1) for sf in scales]),
            ]
        )

        def all_gather(dst, src):
            payload = next(peer_payloads)
            torch.testing.assert_close(src, payload[: src.shape[0]])
            dst.copy_(payload)

        group = SimpleNamespace(world_size=2, all_gather_into_tensor=all_gather)
        out = gather(package, group)
        torch.testing.assert_close(out.weight.view(torch.uint8), torch.cat(weights))
        torch.testing.assert_close(out.scale, torch.cat(scales))
        self.assertTrue(out.weight.t().is_contiguous())
        self.assertTrue(out.scale.transpose(0, 1).is_contiguous())


class TestA5OStreamSlots(CustomTestCase):
    """Streamed O weights reuse parity slots and count the real gathers.

    The slot scheme is ported from PR #51854's streamed O-proj; these tests
    exercise the reuse pattern, the prefetch bookkeeping and the counters on
    CPU, where the side stream is unavailable and takes fill inline.
    """

    def setUp(self):
        self.sends = []
        group = SimpleNamespace(world_size=4)

        def all_gather(dst, src):
            self.sends.append(src.clone())
            dst.copy_(torch.cat([src] * 4, dim=0))

        group.all_gather_into_tensor = all_gather
        self.group = group
        self.ns = load_source(
            ATTENTION,
            (
                "MXFP8OutputWeight",
                "_gather_a5_output_weight",
                "_A5_O_STREAM",
                "_A5OStream",
                "_a5_o_stream",
            ),
            {
                "NamedTuple": NamedTuple,
                "torch": torch,
                "envs": SimpleNamespace(
                    SGLANG_NPU_A5_MEGAMOE_O_STREAM_BUFFERS=SimpleNamespace(
                        get=lambda: 2
                    )
                ),
            },
        )
        self.stream_cls = self.ns["_A5OStream"]
        torch.manual_seed(29)

    def take(self, stream, layer_id, weight):
        module = SimpleNamespace(layer_id=layer_id, _a5_resident_o=None)
        return stream.take(module, weight, self.group)

    def bf16_weight(self):
        return torch.randn(32, 16, dtype=torch.bfloat16)  # (out, local_in)

    def mxfp8_weight(self):
        pack = self.ns["MXFP8OutputWeight"]
        return pack(
            torch.randn(64, 2, dtype=torch.bfloat16).to(torch.float8_e4m3fn),
            torch.randint(0, 255, (2, 2, 2), dtype=torch.uint8),
        )

    def test_double_buffering_reuses_slots_in_layer_order(self):
        stream = self.stream_cls(2)
        weight = self.bf16_weight()
        packages = [self.take(stream, layer, weight) for layer in range(4)]
        # Layers 0 and 2 share slot 0, layers 1 and 3 share slot 1.
        self.assertIs(packages[2], packages[0])
        self.assertIs(packages[3], packages[1])
        self.assertIsNot(packages[1], packages[0])
        # The reused slot still holds the rank-major full weight.
        torch.testing.assert_close(packages[3], weight.t().repeat(4, 1))
        self.assertEqual(
            stream.stats,
            {
                "eligible_layers": 0,
                "resident_layers": 0,
                "resident_uses": 0,
                "prefetch_hits": 0,
                "prefetch_misses": 4,
                "all_gathers": 4,
            },
        )
        self.assertEqual(len(self.sends), 4)

    def test_triple_buffering_keeps_three_addresses(self):
        stream = self.stream_cls(3)
        weight = self.bf16_weight()
        packages = [self.take(stream, layer, weight) for layer in range(4)]
        self.assertIs(packages[3], packages[0])
        self.assertIsNot(packages[3], packages[1])
        self.assertIsNot(packages[3], packages[2])
        self.assertEqual(stream.stats["prefetch_misses"], 4)

    def test_mxfp8_slots_reuse_payload_scale_and_package(self):
        stream = self.stream_cls(2)
        weight = self.mxfp8_weight()
        first = self.take(stream, 0, weight)
        second = self.take(stream, 1, weight)
        third = self.take(stream, 2, weight)
        self.assertIs(third, first)
        self.assertIs(third.weight, first.weight)
        self.assertIs(third.scale, first.scale)
        self.assertIsNot(second.weight, first.weight)
        torch.testing.assert_close(
            third.weight.view(torch.uint8),
            weight.weight.view(torch.uint8).repeat(4, 1),
        )
        torch.testing.assert_close(third.scale, weight.scale.repeat(4, 1, 1))
        self.assertEqual(stream.stats["all_gathers"], 6)  # payload + scale each

    def test_prefetch_hit_consumes_the_pending_slot(self):
        stream = self.stream_cls(2)
        weight = self.bf16_weight()
        prefilled = stream._fill(1, weight, self.group)
        # event=None stands in for a completed side-stream gather.
        stream.pending = (5, 1, None)
        got = self.take(stream, 5, weight)
        self.assertIs(got, prefilled)
        self.assertIsNone(stream.pending)
        self.assertEqual(
            (stream.stats["prefetch_hits"], stream.stats["prefetch_misses"]), (1, 0)
        )
        # No gather ran for this layer: the slot was prefetched.
        self.assertEqual(stream.stats["all_gathers"], 1)

    def test_a_stale_prefetch_is_settled_not_trusted(self):
        stream = self.stream_cls(2)
        weight = self.bf16_weight()
        stream.pending = (5, 1, None)
        got = self.take(stream, 6, weight)
        self.assertIsNone(stream.pending)
        self.assertEqual(stream.stats["prefetch_misses"], 1)
        torch.testing.assert_close(got, weight.t().repeat(4, 1))

    def test_resident_weights_take_no_slot_and_no_gather(self):
        stream = self.stream_cls(2)
        resident = object()
        module = SimpleNamespace(layer_id=3, _a5_resident_o=resident)
        self.assertIs(stream.take(module, self.bf16_weight(), self.group), resident)
        self.assertEqual(
            (stream.stats["resident_uses"], stream.stats["all_gathers"]), (1, 0)
        )
        self.assertEqual(len(self.sends), 0)

    def test_zero_depth_keeps_the_legacy_per_forward_buffers(self):
        stream = self.stream_cls(0)
        weight = self.bf16_weight()
        first = self.take(stream, 0, weight)
        second = self.take(stream, 2, weight)
        self.assertIsNot(first, second)
        torch.testing.assert_close(first, second)
        self.assertEqual(stream.stats["prefetch_misses"], 2)

    def test_after_without_a_side_stream_issues_no_prefetch(self):
        stream = self.stream_cls(2)
        for weight in (self.bf16_weight(), self.mxfp8_weight()):
            peer = SimpleNamespace(_a5_resident_o=None, _a5_local_o_proj=weight)
            module = SimpleNamespace(_a5_o_stream_peer=lambda: peer)
            stream.after(module)
            self.assertIsNone(stream.pending)
            peer._a5_resident_o = object()
            stream.after(module)
        stream.after(SimpleNamespace(_a5_o_stream_peer=None))
        self.assertEqual(len(self.sends), 0)

    def test_invalid_buffer_depth_is_rejected(self):
        for depth in (1, 4, -1):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(ValueError, "O_STREAM_BUFFERS"):
                    self.stream_cls(depth)


if __name__ == "__main__":
    unittest.main()
