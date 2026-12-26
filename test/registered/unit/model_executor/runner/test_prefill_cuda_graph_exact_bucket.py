"""
Unit tests for exact-bucket prefill CUDA graph admission.

A model whose captured kernels depend on M (NemotronH) replays only batches
whose token count equals a capture size; every other batch runs eager.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace as NS

from torch import nn

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    BaseCudaGraphRunner,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    _model_requires_exact_prefill_bucket,
)
from sglang.srt.models.nemotron_h import NemotronHModel
from sglang.test.test_utils import CustomTestCase


class _Decoder(nn.Module):
    def __init__(self, exact=None):
        super().__init__()
        self.layers = nn.ModuleList()
        if exact is not None:
            self.requires_exact_prefill_graph_bucket = exact


class _CausalLM(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.model = decoder


def _runner(require_exact_bucket):
    return NS(
        enable_cp_bcg_capture=False,
        _qwen_bcg_hc_sidechannel=False,
        _qwen_bcg_mtp_draft=False,
        _is_full_backend=False,
        _captured_attn_metadata_max_bs=None,
        prefill_backend_name=Backend.BREAKABLE,
        has_mha_companion_layers=False,
        _has_uncapturable_chunked_prefix=lambda prefix_lens: False,
        capture_hidden_mode=None,
        max_context_size=None,
        max_seq_len=None,
        capture_num_tokens=[256, 512, 1024],
        max_num_tokens=1024,
        _pad_to_bucket=BaseCudaGraphRunner._pad_to_bucket,
        require_exact_bucket=require_exact_bucket,
    )


def _admits(runner, num_tokens):
    return PrefillCudaGraphRunner.can_replay_locally(
        runner,
        batch_size=1,
        num_tokens=num_tokens,
        input_embeds=None,
        replace_embeds=None,
        prefix_lens=[0],
        is_target_verify=False,
        capture_hidden_mode=None,
        return_logprob=False,
    )


class TestExactPrefillBucket(CustomTestCase):
    def test_model_flag_is_read_from_the_decoder(self):
        self.assertTrue(_model_requires_exact_prefill_bucket(_CausalLM(_Decoder(True))))
        self.assertFalse(_model_requires_exact_prefill_bucket(_CausalLM(_Decoder())))
        self.assertFalse(_model_requires_exact_prefill_bucket(nn.Linear(2, 2)))

    def test_exact_bucket_admission(self):
        runner = _runner(require_exact_bucket=True)
        for num_tokens in (256, 512, 1024):
            self.assertTrue(_admits(runner, num_tokens), num_tokens)
        # Below the smallest capture size and between buckets both run eager.
        for num_tokens in (14, 255, 257, 513, 1023):
            self.assertFalse(_admits(runner, num_tokens), num_tokens)

    def test_default_admission_still_pads(self):
        runner = _runner(require_exact_bucket=False)
        for num_tokens in (14, 255, 256, 257, 513, 1023):
            self.assertTrue(_admits(runner, num_tokens), num_tokens)
        self.assertFalse(_admits(runner, 1025))

    def test_nemotron_h_requires_exact_bucket(self):
        prop = NemotronHModel.requires_exact_prefill_graph_bucket
        self.assertTrue(prop.fget(NS()))


if __name__ == "__main__":
    unittest.main()
