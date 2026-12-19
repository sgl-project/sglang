"""CPU unit tests for PPLX protocol-v4 isolated serving, layout, config, and args."""

import asyncio
import json
import math
import os
import re
import string
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import LlamaConfig, Qwen3_5Config

from sglang.kernels.ops.attention.pplx_shared_kv import QUERY_TILE
from sglang.srt.arg_groups.model_hook import handle_model_specific_adjustments
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import (
    DECISION_CONTEXT_SEPARATOR,
    DECISION_READOUT_MARKER,
    ModelConfig,
    load_decision_config,
)
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.entrypoints.systemone.isolated import pack_questions, probabilities
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest
from sglang.srt.entrypoints.systemone.serving import SystemOneServing
from sglang.srt.layers.attention.pplx_isolated import (
    build_layout,
    native_gated_rms_norm,
)
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.managers.tokenizer_manager_score_mixin import TokenizerManagerScoreMixin
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import publish, restore_context, snapshot_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _FakeTokenizer:
    """Byte-level tokenizer with dedicated protocol-v4 separator and marker tokens."""

    _SPECIAL = {
        DECISION_CONTEXT_SEPARATOR: 1000,
        DECISION_READOUT_MARKER: 1001,
        "<|im_start|>": 1002,
        "<|im_end|>": 1003,
    }
    _PATTERN = re.compile(
        "|".join(re.escape(token) for token in sorted(_SPECIAL, key=len, reverse=True))
    )
    _ID_TO_TOKEN = {token_id: token for token, token_id in _SPECIAL.items()}

    def __init__(self):
        self.all_special_tokens = list(self._SPECIAL)
        self.vocab_size = 1024

    def __len__(self):
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = []
        pos = 0
        for match in self._PATTERN.finditer(text):
            if match.start() > pos:
                ids.extend(text[pos : match.start()].encode("utf-8"))
            ids.append(self._SPECIAL[match.group(0)])
            pos = match.end()
        if pos < len(text):
            ids.extend(text[pos:].encode("utf-8"))
        return ids

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self._ID_TO_TOKEN.get(token_id, chr(token_id))

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> str:
        parts = [
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        ]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class _FakeDecisionManager(TokenizerManagerScoreMixin):
    """Minimal TokenizerManager double exercising real score-extraction validation."""

    def __init__(
        self,
        tokenizer: _FakeTokenizer,
        decision_config: dict,
        *,
        max_req_input_len: int = 4096,
        disable_radix_cache: bool = True,
        chunked_prefill_size: int = -1,
        allow_auto_truncate: bool = False,
        anchor_logprobs=None,
    ):
        self.server_args = ServerArgs(
            model_path="dummy",
            disable_radix_cache=disable_radix_cache,
            chunked_prefill_size=chunked_prefill_size,
            allow_auto_truncate=allow_auto_truncate,
        )
        publish(self.server_args, role="test")
        self.tokenizer = tokenizer
        self.allow_auto_truncate = self.server_args.allow_auto_truncate
        self.is_generation = True
        self.max_req_input_len = max_req_input_len
        self.num_reserved_tokens = 0
        self.request_logger = SimpleNamespace(log_requests=False)
        self.served_model_name = "perplexity-ai/pplx-decider-v1.3"
        self.mm_processor = None
        self.model_config = SimpleNamespace(
            is_multimodal=False,
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"],
                model_type="qwen3_5",
            ),
            token_id_vocab_size=len(tokenizer),
            decision_config=decision_config,
            joint_head_config=None,
            pointer_head=None,
        )
        self.anchor_logprobs = anchor_logprobs or []
        self.requests = []

    def config_value(self, name):
        return None

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        if request.token_indices_to_pool is not None:
            ids = request.input_ids[0]
            anchors = request.token_indices_to_pool[0]
            labels = request.token_ids_logprob[0]
            rows = []
            for idx in range(len(anchors)):
                scores = self.anchor_logprobs[idx]
                rows.append([(scores[token], token, None) for token in labels])
            yield [
                {
                    "meta_info": {
                        "prompt_tokens": len(ids),
                        "input_token_ids_logprobs": rows,
                    }
                }
            ]
            return
        request.normalize_batch_and_arguments()
        results = []
        for idx, (ids, labels) in enumerate(
            zip(request.input_ids, request.token_ids_logprob)
        ):
            scores = self.anchor_logprobs[idx]
            row = [(scores[token], token, None) for token in labels]
            results.append(
                {
                    "meta_info": {
                        "prompt_tokens": len(ids),
                        "output_token_ids_logprobs": [row],
                    }
                }
            )
        yield results


def _make_serving(manager: _FakeDecisionManager) -> SystemOneServing:
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format="string",
        reasoning_config=None,
        suggested_reasoning_parser=None,
    )
    chat_serving = SimpleNamespace(
        tokenizer_manager=manager,
        template_manager=template_manager,
        default_chat_template_kwargs={},
        chat_encoding_spec=None,
        _prompt_text_round_trip_is_lossy=False,
        reasoning_parser=None,
    )
    return SystemOneServing(chat_serving)


def _answer_codes(count: int = 255):
    letters = string.ascii_uppercase
    pairs = [a + b for a in letters for b in letters]
    return (list(letters) + pairs)[:count]


def _write_protocol_v4_checkpoint(directory: str, **decision_updates):
    Qwen3_5Config(architectures=["Qwen3_5Model"]).save_pretrained(directory)
    decision = {
        "format_version": 2,
        "attention_mode": "noncausal_full_attention",
        "codes": _answer_codes(255),
        "token_ids": list(range(32, 32 + 255)),
        "temperature": 1.0,
        **decision_updates,
    }
    with open(os.path.join(directory, "decision_config.json"), "w") as f:
        json.dump(decision, f)
    if decision["format_version"] == 2:
        protocol = {
            "version": 4,
            "template": "joint-chunked-readout-v1",
            "marker": DECISION_READOUT_MARKER,
            "separator": DECISION_CONTEXT_SEPARATOR,
            "readout_offset": 0,
            "max_questions": None,
            "max_length": None,
            "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
        }
        with open(os.path.join(directory, "joint_config.json"), "w") as f:
            json.dump(protocol, f)


class TestPplxIsolatedProtocolAndServing(CustomTestCase):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    def test_pack_questions_shares_context_and_preserves_markers(self):
        packed, anchors, labels = pack_questions(
            [([1, 9, 2, 8], [11, 12], []), ([3, 4, 8], [12, 11], [])],
            9,
            8,
            7,
        )
        self.assertEqual(packed, [1, 9, 2, 8, 3, 4, 8])
        self.assertEqual(anchors, [3, 6])
        self.assertEqual(labels, [[11, 12], [12, 11]])

    def test_pack_questions_rejects_malformed_chunks_images_and_over_limit(self):
        with self.assertRaisesRegex(ValueError, "at least one question"):
            pack_questions([], 9, 8, 10)
        with self.assertRaisesRegex(ValueError, "distinct tokens"):
            pack_questions([([1, 9], [11], [])], 9, 9, 10)
        with self.assertRaisesRegex(ValueError, "text-only"):
            pack_questions([([1, 9, 8], [11], ["img"])], 9, 8, 10)
        with self.assertRaisesRegex(ValueError, "question chunk"):
            pack_questions([([1, 9, 8], [11], []), ([2, 9, 8], [11], [])], 9, 8, 10)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            pack_questions([([1, 9, 8], [11], [])], 9, 8, 2)

    def test_probabilities_order_temperature_offset_and_error_checks(self):
        # Common full-vocabulary log-softmax offsets cancel even far below -1000.
        rows = probabilities(
            [[(-1000.0, 11, None), (-1002.0, 12, None)]],
            [[12, 11]],
            2.0,
        )
        self.assertAlmostEqual(rows[0][0], 1.0 / (1.0 + math.e), places=9)
        self.assertAlmostEqual(rows[0][1], math.e / (1.0 + math.e), places=9)
        for args, pattern in (
            (([], [[11]], 1.0), "incomplete"),
            (([[(-1.0, 11, None)]], [[11]], 0.0), "invalid temperature"),
            (([[(-1.0, 11, None)]], [[11]], float("nan")), "invalid temperature"),
            (([[(-1.0, 11, None)]], [[11, 12]], 1.0), "missing or nonfinite"),
            (([[(float("inf"), 11, None)]], [[11]], 1.0), "missing or nonfinite"),
        ):
            with self.subTest(args=args), self.assertRaisesRegex(RuntimeError, pattern):
                probabilities(*args)

    def test_serving_isolated_packs_prefill_and_echoes_mode(self):
        tokenizer = _FakeTokenizer()
        codes = ["A", "B", "C"]
        code_ids = [ord(c) for c in codes]
        decision_config = {
            "format_version": 2,
            "inference_mode": "isolated",
            "codes": codes,
            "token_ids": code_ids,
            "temperature": 2.0,
        }
        anchor_logprobs = [
            {ord("A"): -3.0, ord("B"): -1.0, ord("C"): -5.0},
            {ord("A"): -1.0, ord("B"): -3.0, ord("C"): -5.0},
        ]
        manager = _FakeDecisionManager(
            tokenizer, decision_config, anchor_logprobs=anchor_logprobs
        )
        request = SystemOneRequest(
            model="perplexity-ai/pplx-decider-v1.3",
            mode="isolated",
            state="Shared context state.",
            questions={
                "urgent": {"type": "noul", "instructions": "Is it urgent?"},
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "Charges", "support": "Errors"},
                },
            },
        )
        response = asyncio.run(_make_serving(manager).handle_request(request, None))
        self.assertEqual(response.status_code, 200, response.body)
        body = json.loads(response.body)
        self.assertEqual(body["mode"], "isolated")
        self.assertEqual(len(manager.requests), 1)
        internal = manager.requests[0]
        packed_ids = internal.input_ids[0]
        anchors = internal.token_indices_to_pool[0]
        self.assertEqual(
            packed_ids.count(tokenizer._SPECIAL[DECISION_CONTEXT_SEPARATOR]), 1
        )
        self.assertEqual(len(anchors), 2)
        self.assertEqual(
            [packed_ids[i] for i in anchors],
            [tokenizer._SPECIAL[DECISION_READOUT_MARKER]] * 2,
        )
        # Noul maps yes to code B (-1.0) and no to code A (-3.0) with temperature 2.0.
        expected_yes = math.e / (1.0 + math.e)
        self.assertAlmostEqual(
            body["answers"]["urgent"]["noul"], expected_yes, places=9
        )
        self.assertEqual(body["answers"]["team"]["choice"], "billing")
        self.assertNotIn("x_label_mass", body["answers"]["urgent"])

    def test_serving_isolated_over_limit_packed_prompt_returns_400(self):
        """A packed multi-question prompt exceeding max_req_input_len must return HTTP 400."""
        tokenizer = _FakeTokenizer()
        codes = ["A", "B"]
        decision_config = {
            "format_version": 2,
            "inference_mode": "isolated",
            "codes": codes,
            "token_ids": [ord(c) for c in codes],
            "temperature": 1.0,
        }
        request = SystemOneRequest(
            model="perplexity-ai/pplx-decider-v1.3",
            mode="isolated",
            state="Shared state.",
            questions={
                "q1": {"type": "noul", "instructions": "Question one " + "x" * 20},
                "q2": {"type": "noul", "instructions": "Question two " + "y" * 20},
            },
        )
        # Measure single-question length vs packed length so each question fits
        # individually while the packed multi-question prompt exceeds the limit.
        probe_manager = _FakeDecisionManager(
            tokenizer,
            decision_config,
            anchor_logprobs=[
                {ord("A"): -1.0, ord("B"): -2.0},
                {ord("A"): -1.0, ord("B"): -2.0},
            ],
        )
        probe_resp = asyncio.run(
            _make_serving(probe_manager).handle_request(request, None)
        )
        self.assertEqual(probe_resp.status_code, 200, probe_resp.body)
        packed_len = len(probe_manager.requests[0].input_ids[0])
        first_anchor = probe_manager.requests[0].token_indices_to_pool[0][0]
        tight_limit = packed_len - 1
        self.assertGreater(tight_limit, first_anchor)

        tight_manager = _FakeDecisionManager(
            tokenizer, decision_config, max_req_input_len=tight_limit
        )
        response = asyncio.run(
            _make_serving(tight_manager).handle_request(request, None)
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("no truncation", json.loads(response.body)["message"])
        self.assertEqual(tight_manager.requests, [])

    def test_serving_mode_mismatch_images_and_separate_echo(self):
        tokenizer = _FakeTokenizer()
        codes = ["A", "B"]
        base_config = {
            "format_version": 2,
            "codes": codes,
            "token_ids": [ord(c) for c in codes],
            "temperature": 1.0,
        }
        isolated_config = {**base_config, "inference_mode": "isolated"}

        # Mode mismatch on isolated server -> 400.
        isolated_manager = _FakeDecisionManager(tokenizer, isolated_config)
        mismatch_req = SystemOneRequest(
            model="perplexity-ai/pplx-decider-v1.3",
            mode="separate",
            state="s",
            questions={"q": {"type": "noul", "instructions": "x"}},
        )
        resp = asyncio.run(
            _make_serving(isolated_manager).handle_request(mismatch_req, None)
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "differs from checkpoint inference_mode", json.loads(resp.body)["message"]
        )

        # Mode mismatch on separate server -> 400.
        separate_manager = _FakeDecisionManager(
            tokenizer,
            base_config,
            anchor_logprobs=[{ord("A"): -2.0, ord("B"): -1.0}],
        )
        isolated_req = mismatch_req.model_copy(update={"mode": "isolated"})
        resp = asyncio.run(
            _make_serving(separate_manager).handle_request(isolated_req, None)
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "differs from checkpoint inference_mode", json.loads(resp.body)["message"]
        )

        # Images rejected in isolated mode -> 400.
        img_req = SystemOneRequest(
            model="perplexity-ai/pplx-decider-v1.3",
            mode="isolated",
            state="s",
            images=[{"url": "https://example.com/a.png"}],
            questions={"q": {"type": "noul", "instructions": "x"}},
        )
        resp = asyncio.run(
            _make_serving(isolated_manager).handle_request(img_req, None)
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("text-only", json.loads(resp.body)["message"])

        # Auto-truncate rejected by _validate_score_extraction in isolated mode -> 400.
        trunc_manager = _FakeDecisionManager(
            tokenizer, isolated_config, allow_auto_truncate=True
        )
        resp = asyncio.run(
            _make_serving(trunc_manager).handle_request(isolated_req, None)
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("allow-auto-truncate", json.loads(resp.body)["message"])

        # Separate protocol-v4 decision checkpoint echoes mode="separate".
        separate_req = mismatch_req.model_copy(update={"mode": None})
        resp = asyncio.run(
            _make_serving(separate_manager).handle_request(separate_req, None)
        )
        self.assertEqual(resp.status_code, 200, resp.body)
        self.assertEqual(json.loads(resp.body)["mode"], "separate")

        # Non-protocol-v4 checkpoints omit "mode" from responses and reject request.mode.
        v1_manager = _FakeDecisionManager(
            tokenizer,
            {**base_config, "format_version": 1},
            anchor_logprobs=[{ord("A"): -2.0, ord("B"): -1.0}],
        )
        resp = asyncio.run(_make_serving(v1_manager).handle_request(separate_req, None))
        self.assertEqual(resp.status_code, 200, resp.body)
        self.assertNotIn("mode", json.loads(resp.body))
        resp = asyncio.run(_make_serving(v1_manager).handle_request(mismatch_req, None))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("protocol-v4", json.loads(resp.body)["message"])

    def test_tokenizer_manager_admits_health_probe_and_rejects_raw_generation(self):
        tokenizer = _FakeTokenizer()
        sep_id = tokenizer._SPECIAL[DECISION_CONTEXT_SEPARATOR]
        mark_id = tokenizer._SPECIAL[DECISION_READOUT_MARKER]
        stub = SimpleNamespace(
            tokenizer=tokenizer,
            model_config=SimpleNamespace(
                decision_config={"format_version": 2, "inference_mode": "isolated"},
                hf_text_config=SimpleNamespace(
                    pplx_isolated_token_ids=(sep_id, mark_id)
                ),
            ),
        )
        probe_ids = [0]
        probe = GenerateReqInput(
            rid=f"{HEALTH_CHECK_RID_PREFIX}_probe",
            input_ids=probe_ids,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        )
        TokenizerManager._validate_pplx_isolated_request(
            stub, probe, probe_ids, is_multimodal=False
        )
        self.assertEqual(probe_ids, [sep_id, mark_id])
        layout = build_layout(probe_ids, [len(probe_ids)], sep_id, mark_id, 4, "cpu")
        self.assertEqual(layout.positions.tolist(), [0, 1])

        bad_gen = GenerateReqInput(
            rid="user-req",
            input_ids=[0],
            sampling_params={"max_new_tokens": 1},
        )
        with self.assertRaisesRegex(ValueError, "/v1/systemone"):
            TokenizerManager._validate_pplx_isolated_request(
                stub, bad_gen, [0], is_multimodal=False
            )
        bad_embed = EmbeddingReqInput(rid="embed-req", input_ids=[sep_id, mark_id])
        with self.assertRaisesRegex(ValueError, "/v1/systemone"):
            TokenizerManager._validate_pplx_isolated_request(
                stub, bad_embed, [sep_id, mark_id], is_multimodal=False
            )

        mismatched = SimpleNamespace(
            tokenizer=tokenizer,
            model_config=SimpleNamespace(
                decision_config={"format_version": 2, "inference_mode": "isolated"},
                hf_text_config=SimpleNamespace(
                    pplx_isolated_token_ids=(sep_id + 99, mark_id)
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "does not match model delimiter ID"):
            TokenizerManager._validate_pplx_isolated_request(
                mismatched, probe, [sep_id, mark_id], is_multimodal=False
            )


class TestPplxIsolatedLayoutAndNorm(CustomTestCase):
    def test_build_layout_positions_prev_and_shared_kv_plan(self):
        # Request 0: 67 context tokens + 1-token q0 + 71-token q1 (spans 2 QUERY_TILEs).
        # Request 1: 1 context token + 1-token q0 + 2-token q1.
        first = [1] * 66 + [9, 8] + [2] * 70 + [8]
        second = [9, 8, 3, 8]
        ids = first + second
        layout = build_layout(ids, [len(first), len(second)], 9, 8, 4, "cpu")

        # Positions reset to context length for each question in both requests.
        self.assertEqual(layout.positions[:67].tolist(), list(range(67)))
        self.assertEqual(layout.positions[67].item(), 67)
        self.assertEqual(
            layout.positions[68 : len(first)].tolist(), list(range(67, 138))
        )
        self.assertEqual(layout.positions[len(first) :].tolist(), [0, 1, 1, 2])

        # Context / block index partitioning.
        self.assertEqual(layout.state_idx.tolist(), list(range(67)) + [len(first)])
        self.assertEqual(
            layout.block_idx.tolist(),
            list(range(67, len(first)))
            + [len(first) + 1, len(first) + 2, len(first) + 3],
        )
        self.assertEqual(layout.block_unit.tolist(), [0, 0, 1, 1])
        self.assertEqual(layout.cu_state.tolist(), [0, 67, 68])
        self.assertEqual(layout.cu_block.tolist(), [0, 1, 72, 73, 75])

        # Convolution history: questions branch from context tail and never cross questions.
        self.assertEqual(layout.prev[:, 0].tolist(), [-1, -1, -1])
        self.assertEqual(layout.prev[:, 67].tolist(), [66, 65, 64])
        # Start of q1 (index 68) reaches back into context tail (66, 65, 64), skipping q0 (67).
        self.assertEqual(layout.prev[:, 68].tolist(), [66, 65, 64])
        self.assertEqual(layout.prev[:, 69].tolist(), [68, 66, 65])
        self.assertEqual(layout.prev[:, 71].tolist(), [70, 69, 68])
        # Second request starts cleanly at index len(first) with zero-padded history.
        r1 = len(first)
        self.assertEqual(layout.prev[:, r1].tolist(), [-1, -1, -1])
        self.assertEqual(layout.prev[:, r1 + 1].tolist(), [r1, -1, -1])
        self.assertEqual(layout.prev[:, r1 + 2].tolist(), [r1, -1, -1])
        self.assertEqual(layout.prev[:, r1 + 3].tolist(), [r1 + 2, r1, -1])

        # SharedKVPlan covers every question block token via QUERY_TILE slices.
        plan = layout.shared_kv
        self.assertEqual(plan.tokens, len(ids))
        self.assertEqual(plan.context_tokens, 68)
        covered = []
        for _, _, begin, size, offset in plan.tiles.tolist():
            covered.extend(
                range(begin + offset, begin + min(offset + QUERY_TILE, size))
            )
        self.assertEqual(covered, layout.block_idx.tolist())

    def test_build_layout_rejects_malformed_prefill(self):
        for ids, lengths, taps in (
            ([1, 2], [2], 4),
            ([8, 9, 8], [3], 4),
            ([1, 9, 8], [2], 4),
            ([9, 9, 8], [3], 4),
            ([1, 9, 8], [0, 3], 4),
            ([1, 9, 8], [3], 0),
        ):
            with (
                self.subTest(ids=ids, lengths=lengths, taps=taps),
                self.assertRaises(ValueError),
            ):
                build_layout(ids, lengths, 9, 8, taps, "cpu")

    def test_native_gated_rms_norm_matches_transformers_bit_exact(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                generator = torch.Generator().manual_seed(123)
                x = torch.randn(64, 128, generator=generator).to(dtype)
                z = torch.randn(64, 128, generator=generator).to(dtype)
                norm = Qwen3_5RMSNormGated(128).to(dtype)
                with torch.no_grad():
                    norm.weight.copy_(
                        (1 + 0.15 * torch.randn(128, generator=generator)).to(dtype)
                    )
                    expected = norm(x, z)
                    actual = native_gated_rms_norm(
                        x, z, norm.weight, norm.variance_epsilon
                    )
                self.assertTrue(torch.equal(actual, expected))


class TestPplxIsolatedArgsAndConfig(CustomTestCase):
    def _resolve_model(self, **fields):
        args = ServerArgs(
            model_path="local-decision-fixture",
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE)
            ),
            **fields,
        )
        args._model_config = SimpleNamespace(
            hf_config=LlamaConfig(architectures=["LlamaForCausalLM"]),
            decision_config={
                "inference_mode": "isolated",
                "attention_mode": "noncausal_full_attention",
            },
        )
        handle_model_specific_adjustments(args)
        return resolving_view(args)

    def test_eager_tp_disables_graphs_prefix_cache_and_warmup(self):
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                cfg = self._resolve_model(tp_size=tp_size)
                self.assertTrue(cfg.disable_radix_cache)
                self.assertEqual(cfg.chunked_prefill_size, -1)
                self.assertTrue(cfg.disable_cuda_graph)
                self.assertTrue(cfg.skip_server_warmup)
                self.assertTrue(cfg.disable_flashinfer_autotune)
                self.assertEqual(
                    cfg.cuda_graph_config.prefill.backend, Backend.DISABLED
                )
                self.assertEqual(cfg.cuda_graph_config.decode.backend, Backend.DISABLED)

    def test_unsupported_execution_modes_rejected(self):
        for fields in (
            {"tp_size": 2, "attn_dp_size": 2},
            {"ep_join_mode": "scale"},
            {"enable_torch_compile": True},
            {"speculative_algorithm": "EAGLE"},
        ):
            with (
                self.subTest(**fields),
                self.assertRaisesRegex(
                    ValueError, "PPLX isolated currently requires eager TP"
                ),
            ):
                self._resolve_model(**fields)

    def test_decision_inference_mode_override_does_not_mutate_cache(self):
        """Override via --json-model-override-args must leave load_decision_config's cache untouched."""
        tokenizer = _FakeTokenizer()
        with (
            TemporaryDirectory() as checkpoint,
            mock.patch(
                "sglang.srt.hf_transformers.get_tokenizer", return_value=tokenizer
            ),
        ):
            _write_protocol_v4_checkpoint(checkpoint)
            isolated_cfg = ModelConfig(
                model_path=checkpoint,
                model_override_args=json.dumps({"decision_inference_mode": "isolated"}),
            )
            self.assertEqual(isolated_cfg.decision_config["inference_mode"], "isolated")
            self.assertEqual(
                isolated_cfg.hf_text_config.pplx_isolated_token_ids,
                (
                    tokenizer._SPECIAL[DECISION_CONTEXT_SEPARATOR],
                    tokenizer._SPECIAL[DECISION_READOUT_MARKER],
                ),
            )
            # The @lru_cache entry and a subsequent default ModelConfig stay "separate".
            cached = load_decision_config(checkpoint, None)
            self.assertEqual(cached.get("inference_mode", "separate"), "separate")
            default_cfg = ModelConfig(model_path=checkpoint)
            self.assertEqual(
                default_cfg.decision_config.get("inference_mode", "separate"),
                "separate",
            )
            self.assertIsNone(default_cfg.hf_text_config.pplx_isolated_token_ids)

            with self.assertRaisesRegex(ValueError, "separate or isolated"):
                ModelConfig(
                    model_path=checkpoint,
                    model_override_args=json.dumps(
                        {"decision_inference_mode": "unknown"}
                    ),
                )

        with TemporaryDirectory() as v1_checkpoint:
            _write_protocol_v4_checkpoint(
                v1_checkpoint,
                format_version=1,
                attention_mode="causal",
                codes=["A"],
                token_ids=[32],
            )
            with self.assertRaisesRegex(ValueError, "protocol-v4"):
                ModelConfig(
                    model_path=v1_checkpoint,
                    model_override_args=json.dumps(
                        {"decision_inference_mode": "isolated"}
                    ),
                )


if __name__ == "__main__":
    unittest.main()
