from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerFutureMapAdoption(CustomTestCase):
    def test_platform_adopts_map_and_default_preserves_it(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        for replace in (True, False):
            with self.subTest(replace=replace):
                adopted = Mock()
                platform = Mock(spec=SRTPlatform)
                platform.adopt_future_map.side_effect = lambda future_map, **kw: (
                    adopted
                    if replace
                    else SRTPlatform().adopt_future_map(future_map, **kw)
                )
                scheduler = SimpleNamespace(
                    device="cpu",
                    draft_worker=None,
                    schedule_stream=object(),
                    tp_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(attn_backend=None)
                    ),
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    req_to_token_pool=ReqToTokenPool(
                        size=3, row_width=8, device="cpu", enable_memory_saver=False
                    ),
                )
                with (
                    patch.object(scheduler_module, "current_platform", platform),
                    patch.object(scheduler_module, "use_mlx", return_value=True),
                ):
                    scheduler_module.Scheduler.init_overlap(scheduler)
                built = platform.adopt_future_map.call_args.args[0]
                self.assertIsInstance(built, FutureMap)
                platform.adopt_future_map.assert_called_once_with(
                    built,
                    draft_worker=None,
                    schedule_stream=scheduler.schedule_stream,
                )
                self.assertIs(scheduler.future_map, adopted if replace else built)
                if not replace:
                    scheduler.future_map.stash(
                        torch.tensor([1]), RelayPayload(bonus_tokens=torch.tensor([7]))
                    )
                    self.assertEqual(
                        scheduler.future_map.output_tokens_buf[1].item(), 7
                    )


if __name__ == "__main__":
    import unittest

    unittest.main()
