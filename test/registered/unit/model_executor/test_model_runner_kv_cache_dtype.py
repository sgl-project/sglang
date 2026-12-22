"""A runner resolves its KV cache dtype label together with its torch dtype.

Attention backends gate FP8 casts and descales on the label
(``kv_cache_dtype_str``), and the pool is allocated in the torch dtype
(``kv_cache_dtype``); the two must describe the same cache. A pool in the
compute dtype is labelled ``"auto"``.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_FP8_KV = SimpleNamespace(kv_cache_quant_algo="FP8")


def _resolve(
    *,
    flag,
    draft_flag=None,
    quant_config=None,
    is_draft_worker=False,
    algorithm="EAGLE",
    draft_backend="fa3",
    head_dim=None,
    attention_arch=None,
    arch=None,
):
    """The (label, dtype) a runner stamps from the given flags."""
    runner = ModelRunner.__new__(ModelRunner)
    if arch is not None:
        runner.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch], index_topk=2048)
        )
    runner.model = SimpleNamespace(quant_config=quant_config)
    runner.model_config = SimpleNamespace(hf_config=None)
    runner.dtype = torch.bfloat16
    runner.is_draft_worker = is_draft_worker
    runner.spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
    runner.draft_attention_backend = draft_backend
    if head_dim is not None:
        runner.model_config = getattr(runner, "model_config", SimpleNamespace())
        runner.model_config.head_dim = head_dim
        runner.model_config.attention_arch = attention_arch or AttentionArch.MHA
    with (
        patch.object(
            model_runner_module,
            "get_model",
            return_value=SimpleNamespace(kv_cache_dtype=flag),
        ),
        patch.object(
            model_runner_module,
            "get_spec",
            return_value=SimpleNamespace(speculative_draft_kv_cache_dtype=draft_flag),
        ),
    ):
        runner.configure_kv_cache_dtype()
    return runner.kv_cache_dtype_str, runner.kv_cache_dtype


class TestRunnerKvCacheDtypeLabel(CustomTestCase):
    def test_the_target_label_follows_its_flag_and_quant_config(self):
        for flag, quant_config, expected in (
            ("auto", None, ("auto", torch.bfloat16)),
            ("auto", _FP8_KV, ("fp8_e4m3", torch.float8_e4m3fn)),
            ("bf16", _FP8_KV, ("bf16", torch.bfloat16)),
        ):
            with self.subTest(flag=flag, quant_config=quant_config):
                # A target ignores the draft's flag.
                for draft_flag in (None, "auto", "bf16"):
                    self.assertEqual(
                        _resolve(
                            flag=flag, draft_flag=draft_flag, quant_config=quant_config
                        ),
                        expected,
                    )

    def test_the_draft_label_follows_the_flag_it_resolves(self):
        for flag, draft_flag, quant_config, expected in (
            # No draft flag: the target's flag, resolved against the draft model.
            ("auto", None, _FP8_KV, ("fp8_e4m3", torch.float8_e4m3fn)),
            # The draft's own explicit flag.
            ("fp8_e4m3", "bf16", None, ("bf16", torch.bfloat16)),
            # The draft's own `auto` resolving to FP8.
            ("bf16", "auto", _FP8_KV, ("fp8_e4m3", torch.float8_e4m3fn)),
            # BUG REGRESSION: the draft's own `auto` resolving to the compute
            # dtype under an explicit FP8 target was labelled with the target's
            # flag, so the backend descaled a BF16 cache.
            ("fp8_e4m3", "auto", None, ("auto", torch.bfloat16)),
        ):
            with self.subTest(flag=flag, draft_flag=draft_flag, quant=quant_config):
                label, dtype = _resolve(
                    flag=flag,
                    draft_flag=draft_flag,
                    quant_config=quant_config,
                    is_draft_worker=True,
                )
                self.assertEqual((label, dtype), expected)

    def test_a_dflash_fa4_draft_keeps_fp8_where_fa4_casts_it_in_kernel(self):
        from sglang.srt.mem_cache import kv_cache_dtype as kv_cache_dtype_module

        fp8, bf16 = ("fp8_e4m3", torch.float8_e4m3fn), ("auto", torch.bfloat16)
        mha, mla = AttentionArch.MHA, AttentionArch.MLA
        for capability, head_dim, arch, expected in (
            # SM90 FA4 casts an fp8 e4m3 cache in-kernel at head_dim 256 and 512.
            ((9, 0), 256, mha, fp8),
            ((9, 0), 512, mha, fp8),
            # Other head dims and other archs still need a compute-dtype cache.
            ((9, 0), 128, mha, bf16),
            ((10, 0), 256, mha, bf16),
            # Absorbed MLA (an MLA DFLASH draft's head_dim is 256) passes qv,
            # which the cast-in-kernel path does not take.
            ((9, 0), 256, mla, bf16),
        ):
            with (
                self.subTest(capability=capability, head_dim=head_dim, arch=arch),
                patch.object(kv_cache_dtype_module, "_is_hip", False),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
            ):
                self.assertEqual(
                    _resolve(
                        flag="fp8_e4m3",
                        is_draft_worker=True,
                        algorithm="DFLASH",
                        draft_backend="fa4",
                        head_dim=head_dim,
                        attention_arch=arch,
                    ),
                    expected,
                )

    def test_a_dflash_fa4_draft_reads_the_workers_gpu_not_gpu_0(self):
        """With --base-gpu-id 1, the worker runs on GPU 1 (SM90) while GPU 0 is
        another architecture: the draft must keep the fp8 cache FA4 casts on GPU 1."""
        from sglang.srt.mem_cache import kv_cache_dtype as kv_cache_dtype_module

        capabilities = {0: (10, 0), 1: (9, 0)}
        with (
            patch.object(kv_cache_dtype_module, "_is_hip", False),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=1),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=lambda device=None: capabilities[device],
            ),
        ):
            self.assertEqual(
                _resolve(
                    flag="fp8_e4m3",
                    is_draft_worker=True,
                    algorithm="DFLASH",
                    draft_backend="fa4",
                    head_dim=256,
                ),
                ("fp8_e4m3", torch.float8_e4m3fn),
            )

    def test_fa4_casts_only_a_plain_fp8_e4m3_mha_cache_on_sm90(self):
        from sglang.srt.mem_cache.kv_cache_dtype import fa4_casts_fp8_kv

        e4m3 = torch.float8_e4m3fn
        for kwargs, expected in (
            (dict(kv_cache_dtype=e4m3, kv_cache_dtype_str="fp8_e4m3"), True),
            # MXFP8 also stores e4m3, but runs FA4's block-scaled path.
            (dict(kv_cache_dtype=e4m3, kv_cache_dtype_str="mxfp8"), False),
            (
                dict(kv_cache_dtype=torch.float8_e5m2, kv_cache_dtype_str="fp8_e5m2"),
                False,
            ),
            (
                dict(kv_cache_dtype=e4m3, kv_cache_dtype_str="fp8_e4m3", use_mla=True),
                False,
            ),
            (
                dict(
                    kv_cache_dtype=e4m3,
                    kv_cache_dtype_str="fp8_e4m3",
                    device_capability=(10, 0),
                ),
                False,
            ),
        ):
            args = dict(use_mla=False, device_capability=(9, 0)) | kwargs
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                self.assertEqual(fa4_casts_fp8_kv(**args), expected)


if __name__ == "__main__":
    unittest.main()
