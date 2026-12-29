import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNemotronDecisionAdmission(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(max_prefill_tokens=64)
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.is_single_token_read = True
        self.manager.single_read_max_input_tokens = 128
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None,
            pointer_head=None,
            sensenova_decision_config=None,
        )
        self.manager.max_req_len = 128
        self.manager.max_req_input_len = 128
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = True
        self.manager.validate_total_tokens = False
        self.manager.is_generation = True
        self.manager._validate_token_ids_logprob = Mock()

    def validate(self, length, max_new_tokens):
        req = GenerateReqInput(
            input_ids=[1] * length, sampling_params={"max_new_tokens": max_new_tokens}
        )
        self.manager._validate_one_request(req, req.input_ids)
        return req

    def test_single_read_limit_does_not_truncate_or_generate_an_invalid_second_token(
        self,
    ):
        self.validate(64, 0)
        self.validate(64, 1)
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            self.validate(65, 0)
        for limit in (None, 2):
            with (
                self.subTest(limit=limit),
                self.assertRaisesRegex(ValueError, "single-token"),
            ):
                self.validate(20, limit)
        self.manager.max_req_input_len = 33
        self.validate(33, 0)
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            self.validate(34, 0)
        self.manager.max_req_input_len = 128
        self.manager.single_read_max_input_tokens = 12
        self.validate(12, 0)
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            self.validate(13, 0)
        embed_req = GenerateReqInput(
            input_embeds=[[0.1, 0.2]] * 12, sampling_params={"max_new_tokens": 0}
        )
        self.manager._validate_one_request(embed_req, None)
        over_embed_req = GenerateReqInput(
            input_embeds=[[0.1, 0.2]] * 13, sampling_params={"max_new_tokens": 0}
        )
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            self.manager._validate_one_request(over_embed_req, None)
        self.manager.is_single_token_read = False
        self.validate(65, 128)

    def test_input_embeds_and_session_params_enforce_single_read_contract(self):
        embeds_ok = GenerateReqInput(
            input_embeds=[[0.0, 0.0]] * 10,
            sampling_params={"max_new_tokens": 1},
            session_id="stateless-session",
        )
        self.manager._validate_one_request(embeds_ok, None)
        embeds_long = GenerateReqInput(
            input_embeds=[[0.0, 0.0]] * 65,
            sampling_params={"max_new_tokens": 1},
        )
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            self.manager._validate_one_request(embeds_long, None)
        stateful = GenerateReqInput(
            input_ids=[1] * 10,
            sampling_params={"max_new_tokens": 1},
            session_params={"id": "stateful-session"},
        )
        with self.assertRaisesRegex(ValueError, "session_params"):
            self.manager._validate_one_request(stateful, stateful.input_ids)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
