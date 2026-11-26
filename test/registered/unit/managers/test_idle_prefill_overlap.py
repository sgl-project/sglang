"""CPU regression tests for automatic early idle-prefill results on gfx942."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import device

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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
        self.model_config = SimpleNamespace(
            dtype=torch.bfloat16, quantization=None, is_encoder_decoder=False
        )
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
        self.prefill_backend = Backend.DISABLED
        self.enterContext(
            patch.object(
                scheduler_module,
                "check_cuda_graph_backend",
                side_effect=lambda phase, backend: (
                    phase == Phase.PREFILL and backend == self.prefill_backend
                ),
            )
        )

    def _select(
        self,
        batch,
        *,
        gpu_id=2,
        device="cuda",
        is_generation=True,
        require_mlp_sync=False,
    ):
        return scheduler_module._should_process_idle_prefill_early(
            batch,
            require_mlp_sync=require_mlp_sync,
            device=device,
            tp_worker=SimpleNamespace(gpu_id=gpu_id),
            is_generation=is_generation,
            model_config=self.model_config,
        )

    def test_only_first_prefill_after_idle_is_early(self):
        batch = _batch()
        self.assertTrue(self._select(batch))
        batch.after_idle_gap = False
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
        config = self.model_config
        for obj, field, value in (
            (config, "dtype", torch.float16),
            (config, "dtype", torch.float32),
            (config, "quantization", "fp8"),
            (self, "prefill_backend", Backend.BREAKABLE),
            (self, "prefill_backend", Backend.FULL),
        ):
            with (
                self.subTest(field=field, value=value),
                patch.object(obj, field, value),
            ):
                self.assertFalse(self._select(_batch()))

        self.assertFalse(self._select(_batch(), is_generation=False))

    def test_worker_device_selects_architecture(self):
        self.assertFalse(self._select(_batch(), gpu_id=1))
        self.assertTrue(self._select(_batch(), gpu_id=2))
        self.assertFalse(self._select(_batch(), device="cpu"))

    def test_mlp_sync_excludes_rank_local_idle_state(self):
        self.assertFalse(self._select(_batch(), require_mlp_sync=True))

    def test_encoder_decoder_shapes_after_stripping_encoder_tokens(self):
        self.model_config.is_encoder_decoder = True
        for encoder, prefix, new_tokens in ((4096, 0, 4104), (1024, 1024, 8)):
            with self.subTest(encoder=encoder, prefix=prefix):
                batch = _batch(tokens=new_tokens, prefix=prefix, device="cpu")
                req = batch.reqs[0]
                req.multimodal_inputs = SimpleNamespace(num_image_tokens=encoder)
                req.prefix_len, req.extend_len, req.logprob_start_len = (
                    prefix,
                    new_tokens,
                    -1,
                )
                batch.extend_lens = [new_tokens]
                batch.out_cache_loc = torch.arange(new_tokens)
                batch.prepare_encoder_info_extend(
                    [array("q", range(new_tokens))], [prefix + new_tokens]
                )
                self.assertEqual((batch.prefix_lens, batch.extend_num_tokens), ([0], 8))
                self.assertFalse(self._select(batch))


if __name__ == "__main__":
    unittest.main()
