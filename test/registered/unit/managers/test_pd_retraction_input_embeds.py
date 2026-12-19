import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.mem_cache.common import RetractionBackup, restore_kv_cache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestRetractionInputEmbeds(unittest.TestCase):
    def _retract(self, *, mode, backend, sent, offload=True):
        req = Req(
            "embeds",
            "",
            array("q", [1, 1, 1, 1]),
            SamplingParams(max_new_tokens=20),
            input_embeds=[[0.0, 0.0]] * 4,
        )
        req.output_ids.extend([11, 12, 13])
        req.send_token_offset = sent
        req.kv.req_pool_idx = 0
        pool = SimpleNamespace(
            req_to_token=torch.arange(16).view(1, -1), holds_state_slots=False
        )
        slots = []

        def load_cpu_copy(saved, indices, **kwargs):
            slots.append((len(saved), len(indices)))

        allocator = SimpleNamespace(
            state=None,
            cpu_copy_carries_mamba=False,
            get_kvcache=lambda: SimpleNamespace(prepare_backup=Mock()),
            get_cpu_copy=lambda indices, **kwargs: indices.clone(),
            load_cpu_copy=load_cpu_copy,
        )

        def restore_host_copy(restored_req, backup):
            slots.append((len(backup.host_indices), restored_req.seqlen - 1))

        tree = SimpleNamespace(
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            backup_kv_cache=lambda r: RetractionBackup(
                host_indices=torch.arange(r.seqlen - 1)
            ),
            restore_kv_cache=restore_host_copy,
        )
        retirer = request_retirer.RequestRetirer(
            tree_cache=tree,
            beam_coordinator=Mock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=Mock(),
            send_abort_output=Mock(),
            stream_output=Mock(),
        )
        with patch.multiple(
            request_retirer,
            get_disagg=lambda: SimpleNamespace(
                disaggregation_mode=mode,
                disaggregation_decode_retraction_backup=backend,
            ),
            release_kv_cache=lambda r, *args, **kwargs: setattr(
                r.kv, "req_pool_idx", None
            ),
            evict_from_tree_cache=Mock(),
        ):
            resumed = retirer.retract(req, evict_for_req_count=0, offload_kv=offload)
        if req.kv.retraction_backup is not None:
            req.kv.req_pool_idx = 0
            restore_kv_cache(req, tree, pool, allocator, backend)
        return req, resumed, slots

    def test_snapshot_retains_output_history_and_resume_length(self):
        for backend in ("cpu_tensor", "host_pool"):
            with self.subTest(backend=backend):
                req, resumed, slots = self._retract(
                    mode="decode", backend=backend, sent=2
                )
                self.assertTrue(resumed)
                self.assertEqual(slots, [(6, 6)])
                self.assertEqual(list(req.output_ids), [11, 12, 13])
                self.assertEqual(req.send_token_offset, 2)
                self.assertIsNone(req.kv.retraction_backup)

    def test_recompute_still_drops_history_or_refuses_resume(self):
        for mode, sent, offload, expected in (
            ("null", 0, True, True),
            ("null", 2, True, False),
            ("decode", 2, False, False),
        ):
            with self.subTest(mode=mode, sent=sent, offload=offload):
                req, resumed, slots = self._retract(
                    mode=mode, backend="cpu_tensor", sent=sent, offload=offload
                )
                self.assertEqual(resumed, expected)
                self.assertFalse(req.output_ids)
                self.assertEqual(slots, [])


if __name__ == "__main__":
    unittest.main()
