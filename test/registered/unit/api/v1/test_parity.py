"""Parity of the `/generate` and HiCache API vocabularies: the hand-written Python
request structs (`io_struct.GenerateReqInput`, `SamplingParams`), the
generated Python types (`sglang.api.v1.api_types`), and the generated Rust
types (`rust/sglang-api-types`).

The cross-language half runs through `rust/sglang-api-types/testdata/
json_parity.json`: both generators must turn each fixture input into the same
canonical bytes (`tests/json_parity.rs` checks the Rust side). The Python half
pins the field sets against the hand-written structs, checks HiCache request
validation, and proves a generation request still normalizes through the
dataclass the Python server runs.
"""

import dataclasses
import enum
import json
import unittest
from pathlib import Path

from pydantic import TypeAdapter

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.api.v1 import api_types
from sglang.api.v1.api_types import (
    GenerateMetaInfo,
    GenerateRequest,
    GenerateResponse,
    SamplingParams,
)
from sglang.srt.managers.io_struct import (
    AttachHiCacheStorageReqInput,
    BaseReq,
    GenerateReqInput,
    ProfileReq,
    ProfileReqType,
)
from sglang.srt.sampling.sampling_params import SamplingParams as PySamplingParams

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[5]
FIXTURES = REPO_ROOT / "rust" / "sglang-api-types" / "testdata" / "json_parity.json"


class RustServer(enum.Enum):
    """What the Rust server does with a request field the schema lacks. Its
    decoder drops unknown keys, so a field it neither reads nor refuses is
    ignored, and each must say whether that is by design or a known gap."""

    # Read from the raw body before decoding.
    SUPPORTED = "supported"
    # A 400 when set (refused).
    REFUSED = "refused"
    # Dropped, and no valid value changes what the client gets.
    IGNORED_BY_DESIGN = "ignored by design"
    # Dropped, though Python acts on it.
    KNOWN_GAP = "known gap"


_NO_RUST_PIPELINE = (
    "processor of a multimodal model with no Rust pipeline, which "
    "Rust-server mode refuses at startup"
)
_NOTHING_READS = "Python never forwards it to the scheduler, and nothing else reads it."
_FLAT_TOP_LOGPROBS = "Read from the raw body by the native /generate handler."
_FLAT_SAMPLING_MASK = (
    "Only reshapes the mask `return_sampling_mask` returns, and Rust refuses "
    "that flag. Known difference: Python 400s it with `stream`, and the b64 "
    "flag alone; Rust accepts both."
)

# `GenerateReqInput` fields with no schema counterpart, with what the Rust
# server does with each and why. A new dataclass field must be added to the
# proto or classified here, so a client-facing field cannot slip into the
# Python server without the Rust server and the contract seeing it. (The Rust
# server classifies the schema fields it drops in `into_requests`.)
PYTHON_ONLY_REQUEST_FIELDS: dict[str, tuple[RustServer, str]] = {
    "background": (
        RustServer.IGNORED_BY_DESIGN,
        "Set by the Responses API, which the Rust server does not serve, to keep "
        "a request running after its client disconnects.",
    ),
    "bidir_prefix_len": (
        RustServer.REFUSED,
        "Python runs the prompt up to it with block-bidirectional attention; "
        "the native /generate handler refuses it on the raw body, reading a "
        "top-level `null` or `-1` as unset.",
    ),
    "conversation_id": (RustServer.IGNORED_BY_DESIGN, _NOTHING_READS),
    "decision_layout": (
        RustServer.REFUSED,
        "Python uses it to set the attention mask for packed Decision reads.",
    ),
    "encoder_urls": (
        RustServer.IGNORED_BY_DESIGN,
        "Encoder-dispatch state the tokenizer sets; --language-only is refused "
        "at startup.",
    ),
    "external_trace_header": (
        RustServer.IGNORED_BY_DESIGN,
        "Engine-API trace context; --enable-trace is refused at startup.",
    ),
    "http_worker_ipc": (
        RustServer.IGNORED_BY_DESIGN,
        "Set by the multi-tokenizer router to route outputs back to its worker.",
    ),
    "image_max_dynamic_patch": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the InternVL {_NO_RUST_PIPELINE}.",
    ),
    "input_embeds": (
        RustServer.REFUSED,
        "A body carrying only embeddings fails the text-or-input_ids check.",
    ),
    "log_metrics": (
        RustServer.IGNORED_BY_DESIGN,
        "Turns off Python's per-request metrics; the output is the same.",
    ),
    "lora_id": (
        RustServer.IGNORED_BY_DESIGN,
        "Set at admission from `lora_path`; without one, a client's id only "
        "namespaces Python's prefix cache. Python applies an adapter by id only "
        "under --enable-lora, refused at startup.",
    ),
    "max_dynamic_patch": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the InternVL {_NO_RUST_PIPELINE}.",
    ),
    "min_dynamic_patch": (
        RustServer.IGNORED_BY_DESIGN,
        "No Python processor reads it from a request.",
    ),
    "mm_content_hashes": (
        RustServer.IGNORED_BY_DESIGN,
        "Python only verifies the media against them, so no valid value changes "
        "the answer. Known difference: Python 400s a mismatch; Rust skips the "
        "check.",
    ),
    "mm_processor_kwargs": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the MiniCPM-V and Unlimited-OCR {_NO_RUST_PIPELINE}.",
    ),
    "mm_routing_labels": (
        RustServer.KNOWN_GAP,
        "Python reports them as `mm_routing_spans` in dynamo-format KV events; "
        "Rust's events carry no spans, so a label-aware router reads those "
        "tokens as unmapped. Not refused, as the response does not depend on "
        "them. Known difference: Python 400s labels that do not match the "
        "media inputs; Rust accepts them.",
    ),
    "multi_item_delimiter_indices": (
        RustServer.IGNORED_BY_DESIGN,
        "Read only under --enable-mis, refused at startup.",
    ),
    "need_wait_for_mm_inputs": (
        RustServer.IGNORED_BY_DESIGN,
        "Encoder-dispatch state the tokenizer sets; --language-only is refused "
        "at startup.",
    ),
    "no_logs": (RustServer.IGNORED_BY_DESIGN, _NOTHING_READS),
    "num_items_assigned": (
        RustServer.IGNORED_BY_DESIGN,
        "Encoder-dispatch state the tokenizer sets; --language-only is refused "
        "at startup.",
    ),
    "positional_embed_overrides": (
        RustServer.IGNORED_BY_DESIGN,
        "Engine-API tensors, which JSON cannot carry; Python fails on a JSON value.",
    ),
    "received_time": (
        RustServer.IGNORED_BY_DESIGN,
        "Set by the OpenAI and Anthropic entrypoints from the server's "
        "monotonic clock, which no client can read; a client's value moves "
        "only timing fields such as `meta_info.e2e_latency`.",
    ),
    "return_bytes": (RustServer.IGNORED_BY_DESIGN, _NOTHING_READS),
    "return_entropy": (RustServer.IGNORED_BY_DESIGN, _NOTHING_READS),
    "return_flat_raw_output_top_logprobs": (RustServer.SUPPORTED, _FLAT_TOP_LOGPROBS),
    "return_flat_raw_sampling_mask": (
        RustServer.IGNORED_BY_DESIGN,
        _FLAT_SAMPLING_MASK,
    ),
    "return_flat_raw_sampling_mask_b64": (
        RustServer.IGNORED_BY_DESIGN,
        _FLAT_SAMPLING_MASK,
    ),
    "return_flat_raw_top_logprobs": (RustServer.SUPPORTED, _FLAT_TOP_LOGPROBS),
    "return_flat_raw_top_logprobs_b64": (RustServer.SUPPORTED, _FLAT_TOP_LOGPROBS),
    "return_indexer_topk": (
        RustServer.IGNORED_BY_DESIGN,
        "Returns `meta_info.indexer_topk` only under "
        "--enable-return-indexer-topk, refused at startup.",
    ),
    "return_routed_experts": (
        RustServer.IGNORED_BY_DESIGN,
        "Returns experts only under --enable-return-routed-experts, refused at "
        "startup. Known difference: Python still 400s a "
        "`routed_experts_start_len` outside the prompt; Rust accepts it.",
    ),
    "sampling_logprobs_mode": (
        RustServer.REFUSED,
        "Python 400s it without `return_sampling_mask`, which Rust refuses.",
    ),
    "token_ids_logprob_rows": (
        RustServer.REFUSED,
        "Python returns the logprobs of a list of token ids per scored prompt "
        "position.",
    ),
    "token_indices_to_pool": (
        RustServer.REFUSED,
        "Picks the positions whose label-token logprobs a prefill-only "
        "/generate request returns.",
    ),
    "use_audio_in_video": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the Nemotron Nano VL {_NO_RUST_PIPELINE}.",
    ),
    "video_config": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the DotsNoteOmni {_NO_RUST_PIPELINE}.",
    ),
    "video_max_dynamic_patch": (
        RustServer.IGNORED_BY_DESIGN,
        f"Read only by the InternVL {_NO_RUST_PIPELINE}.",
    ),
    "watermark": (
        RustServer.REFUSED,
        "Python moves a top-level watermark into `sampling_params` and, with "
        "--enable-watermark refused at startup, 400s one that is enabled or "
        "malformed; Rust reads it only in `sampling_params`.",
    ),
}

# `SamplingParams` members that `normalize()` derives; never on the wire.
DERIVED_SAMPLING_FIELDS = frozenset(
    {
        "stop_strs",
        "stop_regex_strs",
        "stop_str_max_len",
        "stop_regex_max_len",
        "is_normalized",
        "ebnf_full_assistant",
    }
)


def compact(value) -> str:
    """serde_json::to_string parity: no whitespace."""
    return json.dumps(value, separators=(",", ":"))


def load_fixtures():
    with open(FIXTURES) as f:
        return json.load(f)["cases"]


def codec(type_name):
    """The (decode, encode) pair of a generated type: methods on a struct
    class, module functions for a union alias (tagged, untagged, list)."""
    generated = getattr(api_types, type_name)
    if hasattr(generated, "from_json_value"):
        return generated.from_json_value, lambda value: value.to_json_value()
    return (
        getattr(api_types, f"decode_{type_name}"),
        getattr(api_types, f"encode_{type_name}"),
    )


# Schema-only sampling inputs the Rust server lowers before the scheduler
# (choice -> regex, use_remaining_context -> no max_new_tokens); Python's
# SamplingParams never receives them.
SCHEMA_ONLY_SAMPLING_FIELDS = frozenset({"choice", "use_remaining_context"})


class TestCrossLanguageFixtures(CustomTestCase):
    def test_fixtures_decode_to_their_canonical_bytes(self):
        """The Python emitter agrees with the Rust emitter on every fixture:
        same keys, same order, same presence and null rules, and the
        canonical form is a fixed point."""
        cases = load_fixtures()
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case=f"{case['type']}: {case['name']}"):
                decode, encode = codec(case["type"])
                decoded = decode(case["input"])
                self.assertEqual(compact(encode(decoded)), case["canonical"])
                again = decode(json.loads(case["canonical"]))
                self.assertEqual(compact(encode(again)), case["canonical"])

    def test_every_fixture_type_is_a_generated_struct(self):
        """A fixture naming a type the Python module lacks would be skipped
        silently by a lookup-by-name; make it a failure."""
        for case in load_fixtures():
            self.assertTrue(hasattr(api_types, case["type"]), case["type"])


class TestProfileRequestValidation(CustomTestCase):
    def test_stage_profiling_requires_positive_steps(self):
        """Invalid stage profiles are rejected before request handling."""
        adapter = TypeAdapter(ProfileReq)
        for payload in (
            {"profile_by_stage": True},
            {"profile_by_stage": True, "num_steps": 0},
            {"profile_by_stage": True, "num_steps": -1},
            {"profile_by_stage": True, "req_type": 2},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    adapter.validate_json(json.dumps(payload))
        self.assertEqual(
            adapter.validate_json(
                '{"profile_by_stage": true, "num_steps": 3}'
            ).num_steps,
            3,
        )
        self.assertIsNone(adapter.validate_json("{}").num_steps)
        with self.assertRaises(ValueError):
            ProfileReq(profile_by_stage=True)
        self.assertEqual(
            ProfileReq(req_type=ProfileReqType.STOP_PROFILE).req_type,
            ProfileReqType.STOP_PROFILE,
        )


class TestHiCacheRequestParity(CustomTestCase):
    def test_attach_fields_match_python(self):
        """Only scheduler transport fields are excluded from the public request."""
        self.assertEqual(
            set(api_types.AttachHiCacheStorageRequest.__struct_fields__),
            set(AttachHiCacheStorageReqInput.__struct_fields__)
            - set(BaseReq.__struct_fields__),
        )

    def test_attach_fixtures_match_python_validation_and_defaults(self):
        """Decode using the same Pydantic adapter as the Python HTTP endpoint."""
        adapter = TypeAdapter(AttachHiCacheStorageReqInput)
        for case in load_fixtures():
            if case["type"] != "AttachHiCacheStorageRequest":
                continue
            with self.subTest(case=case["name"]):
                python = adapter.validate_python(case["input"])
                generated = api_types.AttachHiCacheStorageRequest.from_json_value(
                    case["input"]
                )
                self.assertIsNotNone(generated.hicache_storage_backend)
                for name in generated.__struct_fields__:
                    self.assertEqual(getattr(generated, name), getattr(python, name))


class TestRequestFieldParity(CustomTestCase):
    def test_schema_request_fields_are_a_subset_of_the_dataclass(self):
        """Every schema field is a `GenerateReqInput` field, so a schema body
        constructs the dataclass as-is, and the dataclass-only fields are
        exactly the classified ones."""
        schema = set(GenerateRequest.__struct_fields__)
        dataclass_fields = {f.name for f in dataclasses.fields(GenerateReqInput)}
        self.assertEqual(schema - dataclass_fields, set())
        self.assertEqual(
            dataclass_fields - schema,
            set(PYTHON_ONLY_REQUEST_FIELDS),
            "Add each new GenerateReqInput field to the proto, or classify it in "
            "PYTHON_ONLY_REQUEST_FIELDS with what the Rust server does with it; "
            "drop the entry of a field that is gone or now in the proto.",
        )
        unclassified = [
            name
            for name, (rust, why) in PYTHON_ONLY_REQUEST_FIELDS.items()
            if not isinstance(rust, RustServer) or not why.strip()
        ]
        self.assertEqual(unclassified, [], "Give each a RustServer class and why.")

    def test_schema_sampling_fields_match_the_python_api(self):
        """The schema's SamplingParams is the Python struct minus the fields
        `normalize()` derives, in the same order."""
        python_api = [
            name
            for name in PySamplingParams.__struct_fields__
            if name not in DERIVED_SAMPLING_FIELDS
        ]
        self.assertEqual(
            set(python_api),
            set(SamplingParams.__struct_fields__) - SCHEMA_ONLY_SAMPLING_FIELDS,
        )
        self.assertEqual(
            set(PySamplingParams.__struct_fields__) - set(python_api),
            DERIVED_SAMPLING_FIELDS,
        )

    def test_request_fixtures_normalize_through_the_dataclass(self):
        """A schema-decoded body, re-encoded, is a valid `GenerateReqInput`
        and survives `normalize_batch_and_arguments` with its prompt, batch
        shape, stream flag, and sampling values intact."""
        for case in load_fixtures():
            if case["type"] != "GenerateRequest":
                continue
            with self.subTest(case=case["name"]):
                req = GenerateRequest.from_json_value(case["input"])
                wire = req.to_json_value()
                dataclass_req = GenerateReqInput(**wire)
                dataclass_req.normalize_batch_and_arguments()
                self.assertEqual(dataclass_req.stream, wire["stream"])
                if "text" in wire:
                    self.assertEqual(dataclass_req.text, wire["text"])
                    batch = isinstance(wire["text"], list)
                else:
                    self.assertEqual(dataclass_req.input_ids, wire["input_ids"])
                    batch = isinstance(wire["input_ids"][0], list)
                self.assertEqual(dataclass_req.is_single, not batch)
                if "sampling_params" in wire:
                    sent = wire["sampling_params"]
                    got = dataclass_req.sampling_params
                    if isinstance(sent, list):
                        self.assertEqual(len(got), len(sent))
                        for sent_item, got_item in zip(sent, got):
                            self.assertEqual({**got_item, **sent_item}, got_item)
                    else:
                        self.assertEqual({**got, **sent}, got)
                if "rid" in wire:
                    self.assertEqual(dataclass_req.rid, wire["rid"])


class TestResponseParity(CustomTestCase):
    def test_python_server_meta_info_decodes_to_the_schema_subset(self):
        """The Python server's `meta_info` carries keys the schema does not
        model (num_retractions, spec stats, ...). The
        generated types ignore them and re-emit the schema subset, so a
        Rust-server client and a Python-server client see one shape."""
        python_frame = {
            "text": "ok",
            "meta_info": {
                "id": "rid",
                "finish_reason": {"type": "stop", "matched": 2},
                "prompt_tokens": 3,
                "weight_version": "default",
                "num_retractions": 0,
                "completion_tokens": 2,
                "cached_tokens": 1,
                "spec_accept_rate": 0.5,
                "cached_tokens_details": {"device": 1, "host": 0},
                "e2e_latency": 0.25,
                "dp_rank": None,
            },
        }
        frame = GenerateResponse.from_json_value(python_frame)
        back = frame.to_json_value()
        self.assertEqual(
            list(back["meta_info"]),
            [
                "id",
                "prompt_tokens",
                "completion_tokens",
                "finish_reason",
                "e2e_latency",
                "cached_tokens",
                "reasoning_tokens",
                "weight_version",
                "cached_tokens_details",
                "dp_rank",
            ],
        )
        self.assertEqual(
            back["meta_info"]["finish_reason"], {"type": "stop", "matched": 2}
        )
        self.assertEqual(
            back["meta_info"]["cached_tokens_details"], {"device": 1, "host": 0}
        )
        self.assertNotIn("output_ids", back)

    def test_response_key_order_is_the_proto_field_order(self):
        """The Rust HTTP server's memoized cumulative frame writes these keys
        by hand in this order (`Accumulated::frame_json`); the generated
        serializers must keep matching it."""
        self.assertEqual(
            list(GenerateResponse.__struct_fields__),
            ["text", "meta_info", "output_ids", "index", "prompt_token_ids"],
        )
        self.assertEqual(
            list(GenerateMetaInfo.__struct_fields__),
            [
                "id",
                "prompt_tokens",
                "completion_tokens",
                "finish_reason",
                "output_token_logprobs",
                "input_token_logprobs",
                "output_top_logprobs",
                "input_top_logprobs",
                "output_token_ids_logprobs",
                "input_token_ids_logprobs",
                "hidden_states",
                "e2e_latency",
                "cached_tokens",
                "reasoning_tokens",
                "output_token_logprobs_length",
                "weight_version",
                "weight_versions",
                "image_tokens",
                "audio_tokens",
                "video_tokens",
                "cached_tokens_details",
                "dp_rank",
            ],
        )


if __name__ == "__main__":
    unittest.main()
