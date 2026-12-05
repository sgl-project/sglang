# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import functools
import unittest
from http import HTTPStatus
from unittest.mock import MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPlatformRequestValidation(CustomTestCase):
    def setUp(self):
        self.req = MagicMock(
            rid="request",
            to_finish=None,
            origin_input_ids=[1],
            return_sampling_mask=False,
            return_logprob=False,
            is_prefill_only=False,
        )
        self.recv = MagicMock(
            session_params=None,
            session_id=None,
            input_embeds=None,
            mm_inputs=None,
            bootstrap_port=1,
            pp_prefetch_ticketed=False,
            return_logprob=False,
            logprob_start_len=-1,
            token_ids_logprob_rows=None,
            return_routed_experts=False,
        )
        self.scheduler = MagicMock()
        self.scheduler.enable_session_radix_cache = False
        self.scheduler.disaggregation_mode = DisaggregationMode.NULL
        self.scheduler.dllm_config = None
        self.scheduler.validate_dllm_request.return_value = None
        self.scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        self.scheduler.uocr_runtime = None
        self.scheduler._lacks_decode_peer.return_value = False
        self.scheduler._create_generation_req.return_value = self.req
        self.scheduler.grammar_manager.process_req_with_grammar.return_value = False
        self.scheduler._handle_generate_request = functools.partial(
            scheduler_module.Scheduler._handle_generate_request, self.scheduler
        )
        self.platform = Mock(validate_request=Mock(return_value=None))
        self.enterContext(
            patch.object(scheduler_module, "current_platform", self.platform)
        )
        self.enterContext(
            patch.object(
                scheduler_module.BeamCoordinator, "request_beam_width", return_value=1
            )
        )
        self.enterContext(
            patch.object(scheduler_module, "validate_input_length", return_value=None)
        )
        get_device = self.enterContext(patch.object(scheduler_module, "get_device"))
        get_device.return_value.mlx_enable_sampling = False
        get_serving = self.enterContext(patch.object(scheduler_module, "get_serving"))
        get_serving.return_value.allow_auto_truncate = False

    def handle(self):
        scheduler_module.Scheduler.handle_generate_request(self.scheduler, self.recv)

    def assert_not_admitted(self):
        self.scheduler._add_request_to_queue.assert_not_called()
        self.scheduler.grammar_manager.process_req_with_grammar.assert_not_called()

    def test_default_admits_request(self):
        self.platform.validate_request.side_effect = SRTPlatform().validate_request
        self.handle()
        self.scheduler._reject_bad_request.assert_not_called()
        self.scheduler._add_request_to_queue.assert_called_once_with(self.req)

    def test_platform_message_rejects_request(self):
        self.platform.validate_request.return_value = "sampling is unsupported"
        self.handle()
        self.platform.validate_request.assert_called_once_with(self.req, self.scheduler)
        self.scheduler._reject_bad_request.assert_called_once_with(
            self.req, "sampling is unsupported"
        )
        self.assert_not_admitted()

    def test_none_admits_request(self):
        self.handle()
        self.platform.validate_request.assert_called_once_with(self.req, self.scheduler)
        self.scheduler._reject_bad_request.assert_not_called()
        self.scheduler._add_request_to_queue.assert_called_once_with(self.req)

    def test_rejection_uses_http_400(self):
        self.scheduler._reject_bad_request = functools.partial(
            scheduler_module.Scheduler._reject_bad_request, self.scheduler
        )
        self.platform.validate_request.return_value = "sampling is unsupported"
        with patch.object(scheduler_module, "prepare_abort") as prepare_abort:
            self.handle()
        prepare_abort.assert_called_once_with(
            self.req, "sampling is unsupported", status_code=HTTPStatus.BAD_REQUEST
        )
        self.scheduler.request_retirer.retire_unadmitted.assert_called_once_with(
            self.req
        )
        self.assert_not_admitted()


if __name__ == "__main__":
    unittest.main()
