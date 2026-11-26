"""Only eligible gfx942 prefills after idle should bypass overlap automatically."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import device
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


def _batch(
    *,
    requests=1,
    tokens=128,
    prefix=0,
    mode=ForwardMode.EXTEND,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    **kwargs,
):
    return ScheduleBatch(
        reqs=[SimpleNamespace() for _ in range(requests)],
        model_config=SimpleNamespace(
            is_generation=True,
            dtype=torch.bfloat16,
            quantization=None,
            is_encoder_decoder=False,
        ),
        forward_mode=mode,
        after_idle_gap=True,
        extend_num_tokens=tokens,
        prefix_lens=[prefix] * requests,
        spec_algorithm=spec_algorithm,
        **kwargs,
    )


class TestIdlePrefillOverlap(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.scheduler = SimpleNamespace(
            require_mlp_sync=False,
            is_mixed_chunk=False,
            tp_worker=SimpleNamespace(gpu_id=2),
        )
        self.prefill = PhaseConfig(backend=Backend.DISABLED)
        self.enterContext(
            get_context().override_server_args(
                cuda_graph_config=CudaGraphConfig(prefill=self.prefill),
                disable_mamba_decode_tracking=True,
            )
        )
        self.enterContext(envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False))
        self.enterContext(patch.object(scheduler_module, "_is_hip", True))
        self.enterContext(patch.object(device, "is_hip", return_value=True))
        device.is_gfx942_supported.cache_clear()
        self.addCleanup(device.is_gfx942_supported.cache_clear)
        self.enterContext(
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect={
                    0: SimpleNamespace(gcnArchName="gfx942"),
                    1: SimpleNamespace(gcnArchName="gfx950"),
                    2: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
                }.__getitem__,
            )
        )

    def _select(self, batch):
        return scheduler_module.Scheduler.should_process_last_batch_early(
            self.scheduler, batch
        )

    def test_only_first_prefill_after_idle_is_early(self):
        batch = _batch(tokens=4096)
        self.assertTrue(self._select(batch))
        batch.after_idle_gap = False
        # A non-idle step must not read the worker's GPU ID.
        with patch.object(self.scheduler, "tp_worker", None):
            self.assertFalse(self._select(batch))

    def test_batch_eligibility(self):
        for tokens in (None, 0, 1, 2048, 2049, 4096, 4097):
            with self.subTest(tokens=tokens):
                self.assertEqual(
                    self._select(_batch(tokens=tokens)), tokens in (1, 2048, 2049, 4096)
                )
        for kwargs in (
            {"requests": 2},
            {"prefix": 64},
            {"contains_last_prefill_chunk": False},
            {"spec_algorithm": SpeculativeAlgorithm.EAGLE},
            {"spec_algorithm": SpeculativeAlgorithm.NGRAM},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(self._select(_batch(**kwargs)))
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.IDLE,
            ForwardMode.DLLM_EXTEND,
            ForwardMode.MIXED,
        ):
            with self.subTest(mode=mode):
                self.assertFalse(self._select(_batch(mode=mode)))

    def test_model_and_backend_eligibility(self):
        batch = _batch()
        config = batch.model_config
        for obj, field, value in (
            (config, "dtype", torch.float16),
            (config, "dtype", torch.float32),
            (config, "quantization", "fp8"),
            (config, "is_generation", False),
            (self.prefill, "backend", Backend.BREAKABLE),
            (self.prefill, "backend", Backend.FULL),
        ):
            with (
                self.subTest(field=field, value=value),
                patch.object(obj, field, value),
            ):
                self.assertFalse(self._select(batch))

    def test_worker_device_selects_architecture(self):
        with patch.object(self.scheduler.tp_worker, "gpu_id", 1):
            self.assertFalse(self._select(_batch()))
        self.assertTrue(self._select(_batch()))
        self.assertFalse(self._select(_batch(device="cpu")))

    def test_mlp_sync_excludes_rank_local_idle_state(self):
        self.scheduler.require_mlp_sync = True
        self.assertFalse(self._select(_batch()))

    def test_encoder_decoder_shapes_after_stripping_encoder_tokens(self):
        for encoder, prefix, new_tokens in ((4096, 0, 4104), (1024, 1024, 8)):
            with self.subTest(encoder=encoder, prefix=prefix):
                batch = _batch(tokens=new_tokens, prefix=prefix)
                batch.model_config.is_encoder_decoder = True
                req = batch.reqs[0]
                req.multimodal_inputs = SimpleNamespace(num_image_tokens=encoder)
                req.prefix_len, req.extend_len, req.logprob_start_len = (
                    prefix,
                    new_tokens,
                    -1,
                )
                batch.extend_lens = [new_tokens]
                batch.out_cache_loc = torch.arange(new_tokens)
                with patch.object(batch, "device", "cpu"):
                    batch.prepare_encoder_info_extend(
                        [array("q", range(new_tokens))], [prefix + new_tokens]
                    )
                self.assertEqual((batch.prefix_lens, batch.extend_num_tokens), ([0], 8))
                self.assertFalse(self._select(batch))


if __name__ == "__main__":
    unittest.main()
