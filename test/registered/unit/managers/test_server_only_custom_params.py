import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from pydantic import TypeAdapter

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import (
    REQUEST_REASONING_GATED_EBNF_KEY,
    SERVER_ONLY_CUSTOM_PARAMS,
    SamplingParams,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

KEY = REQUEST_REASONING_GATED_EBNF_KEY


class TestServerOnlyCustomParams(CustomTestCase):
    """The post-reasoning grammar variant reaches the scheduler only from the
    serving layer: a client's copy of its custom_params key is dropped."""

    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.model_config = SimpleNamespace(
            vocab_size=32, token_id_vocab_size=32, joint_head_config=None
        )
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.tokenizer = None
        manager.fake_bootstrap_room_counter = 0
        self.manager = manager

    def _forward(self, req):
        req.normalize_batch_and_arguments()
        if req.is_single:
            reqs = [req]
        else:
            reqs = [req[i] for i in range(req.batch_size)]
        self.manager.rid_to_state = {
            sub.rid: SimpleNamespace(time_stats=APIServerReqTimeStats()) for sub in reqs
        }
        return [
            self.manager._create_tokenized_object(
                sub, "", sub.input_ids
            ).sampling_params.custom_params
            for sub in reqs
        ]

    def test_client_copy_is_dropped(self):
        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"custom_params": {KEY: 'root ::= "x"', "a": 1}},
        )
        self.assertEqual(self._forward(req), [{"a": 1}])

    def test_server_value_replaces_the_client_copy(self):
        for custom_params, expected in (
            (None, {KEY: 'root ::= "y"'}),
            ({KEY: 'root ::= "x"', "a": 1}, {KEY: 'root ::= "y"', "a": 1}),
        ):
            with self.subTest(custom_params=custom_params):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={"custom_params": custom_params},
                )
                req.reasoning_gated_ebnf = 'root ::= "y"'
                self.assertEqual(self._forward(req), [expected])

    def test_batch_split_keeps_the_server_value_only(self):
        client = {"custom_params": {KEY: 'root ::= "x"'}}
        for server, expected in ((None, {}), ('root ::= "y"', {KEY: 'root ::= "y"'})):
            with self.subTest(server=server):
                req = GenerateReqInput(
                    input_ids=[[1, 2, 3], [4, 5]],
                    sampling_params=[dict(client), dict(client)],
                )
                req.reasoning_gated_ebnf = server
                self.assertEqual(self._forward(req), [expected, expected])

    def test_server_field_is_not_a_request_field(self):
        with self.assertRaises(TypeError):
            GenerateReqInput(input_ids=[1], reasoning_gated_ebnf='root ::= "x"')
        # The /generate body is validated against the dataclass.
        req = TypeAdapter(GenerateReqInput).validate_python(
            {"input_ids": [1], "reasoning_gated_ebnf": 'root ::= "x"'}
        )
        self.assertIsNone(req.reasoning_gated_ebnf)


_RUST_SAMPLING = (
    Path(__file__).resolve().parents[4]
    / "rust"
    / "sglang-server"
    / "src"
    / "message"
    / "sampling.rs"
)


def rust_server_only_custom_params(source: str) -> list[str]:
    match = re.search(
        r"const SERVER_ONLY_CUSTOM_PARAMS: &\[&str\] = &\[(.*?)\];",
        source,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError("SERVER_ONLY_CUSTOM_PARAMS not found in sampling.rs")
    return re.findall(r'"([^"]*)"', match.group(1))


class TestServerOnlyCustomParamsParity(unittest.TestCase):
    """The Rust /generate strips the same server-only keys as Python."""

    def test_rust_list_matches_python(self):
        if not _RUST_SAMPLING.is_file():
            self.skipTest(f"{_RUST_SAMPLING} is not in this checkout")
        rust = rust_server_only_custom_params(_RUST_SAMPLING.read_text())
        self.assertEqual(sorted(rust), sorted(SERVER_ONLY_CUSTOM_PARAMS))
        self.assertEqual(len(rust), len(set(rust)))


if __name__ == "__main__":
    unittest.main()
