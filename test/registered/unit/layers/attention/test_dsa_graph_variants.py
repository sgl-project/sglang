import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.configs.model_config  # noqa: F401 - bind real is_hip before patching
from sglang.srt.environ import envs
from sglang.srt.layers.attention import graph_variants

# Import before any is_hip patch so dcp.comm captures the real platform flag.
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=4, stage="base-b", runner_config="1-gpu-small-amd")


class _ForbiddenDeviceSeqLens:
    def numel(self) -> int:
        return 1

    def max(self):
        raise AssertionError("DsaGraphVariants.select must not sync on device seq_lens")


_DSA_GRAPH_VARIANT_CASES = (
    (True, "DeepseekV32ForCausalLM", False, 1, ForwardMode.DECODE, Backend.FULL, True),
    (True, "DeepseekV32ForCausalLM", False, 1, ForwardMode.IDLE, Backend.FULL, True),
    (
        True,
        "DeepseekV32ForCausalLM",
        False,
        1,
        ForwardMode.DECODE,
        Backend.BREAKABLE,
        False,
    ),
    (
        True,
        "DeepseekV32ForCausalLM",
        False,
        1,
        ForwardMode.TARGET_VERIFY,
        Backend.FULL,
        False,
    ),
    (True, "DeepseekV32ForCausalLM", False, 1, ForwardMode.EXTEND, Backend.FULL, False),
    (True, "DeepseekV32ForCausalLM", True, 1, ForwardMode.DECODE, Backend.FULL, False),
    (True, "DeepseekV32ForCausalLM", False, 2, ForwardMode.DECODE, Backend.FULL, False),
    (
        False,
        "DeepseekV32ForCausalLM",
        False,
        1,
        ForwardMode.DECODE,
        Backend.FULL,
        False,
    ),
    (True, "LlamaForCausalLM", False, 1, ForwardMode.DECODE, Backend.FULL, False),
)


class TestDsaGraphVariants(CustomTestCase):
    def test_select_uses_host_mirror_and_never_syncs_device_seq_lens(self):
        """Dispatch selects dense only from a CPU seq_lens mirror, never syncing device seq_lens."""
        variants = graph_variants.DsaGraphVariants(index_topk=2048)

        dense_fb = SimpleNamespace(
            seq_lens_cpu=torch.tensor([128, 2048], dtype=torch.int64),
            seq_lens=_ForbiddenDeviceSeqLens(),
        )
        self.assertEqual(variants.select(dense_fb), graph_variants.DSA_DENSE)

        sparse_fb = SimpleNamespace(
            seq_lens_cpu=torch.tensor([128, 2049], dtype=torch.int64),
            seq_lens=_ForbiddenDeviceSeqLens(),
        )
        self.assertEqual(variants.select(sparse_fb), graph_variants.DSA_SPARSE)

        missing_host_fb = SimpleNamespace(
            seq_lens_cpu=None,
            seq_lens=_ForbiddenDeviceSeqLens(),
        )
        self.assertEqual(variants.select(missing_host_fb), graph_variants.DSA_SPARSE)

        empty_host_fb = SimpleNamespace(
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            seq_lens=_ForbiddenDeviceSeqLens(),
        )
        self.assertEqual(variants.select(empty_host_fb), graph_variants.DSA_SPARSE)

        non_cpu_host_fb = SimpleNamespace(
            seq_lens_cpu=torch.empty(2, dtype=torch.int64, device="meta"),
            seq_lens=_ForbiddenDeviceSeqLens(),
        )
        self.assertEqual(variants.select(non_cpu_host_fb), graph_variants.DSA_SPARSE)

    def test_create_attention_graph_variants_gates_mode_sharding_and_kpool(self):
        """Dual DSA graphs require ROCm decode/idle, full-graph capture, unsharded index_k, and kpool=1."""
        for (
            hip,
            arch,
            sharded,
            kpool,
            mode,
            backend,
            expected,
        ) in _DSA_GRAPH_VARIANT_CASES:
            hf_config = SimpleNamespace(
                architectures=[arch],
                index_topk=2048,
                index_kpool=kpool,
            )
            with (
                self.subTest(
                    hip=hip,
                    arch=arch,
                    sharded=sharded,
                    kpool=kpool,
                    mode=mode,
                    backend=backend,
                ),
                patch("sglang.srt.utils.is_hip", return_value=hip),
                patch("sglang.srt.utils.is_sail", return_value=False),
                patch.object(dcp_layout, "dsa_shards_index_k", return_value=sharded),
            ):
                result = graph_variants.create_attention_graph_variants(
                    hf_config,
                    capture_forward_mode=mode,
                    decode_graph_backend=backend,
                )
                if expected:
                    self.assertEqual(
                        result, graph_variants.DsaGraphVariants(index_topk=2048)
                    )
                else:
                    self.assertIsNone(result)

    def test_sail_dsa_graph_variants(self):
        """SAIL shares the decode capture gates and excludes its BF16 indexer."""
        for mode, backend, sharded, kpool, bf16, expected in (
            (ForwardMode.DECODE, Backend.FULL, False, 1, False, True),
            (ForwardMode.IDLE, Backend.FULL, False, 1, False, True),
            (ForwardMode.EXTEND, Backend.FULL, False, 1, False, False),
            (ForwardMode.TARGET_VERIFY, Backend.FULL, False, 1, False, False),
            (ForwardMode.DECODE, Backend.BREAKABLE, False, 1, False, False),
            (ForwardMode.DECODE, Backend.FULL, True, 1, False, False),
            (ForwardMode.DECODE, Backend.FULL, False, 2, False, False),
            (ForwardMode.DECODE, Backend.FULL, False, 1, True, False),
        ):
            hf_config = SimpleNamespace(
                architectures=["DeepseekV32ForCausalLM"],
                index_topk=2048,
                index_kpool=kpool,
            )
            with (
                self.subTest(
                    mode=mode, backend=backend, sharded=sharded, kpool=kpool, bf16=bf16
                ),
                patch("sglang.srt.utils.is_hip", return_value=False),
                patch("sglang.srt.utils.is_sail", return_value=True),
                patch.object(dcp_layout, "dsa_shards_index_k", return_value=sharded),
                envs.SGLANG_SAIL_BF16_INDEXER.override(bf16),
            ):
                result = graph_variants.create_attention_graph_variants(
                    hf_config,
                    capture_forward_mode=mode,
                    decode_graph_backend=backend,
                )
                self.assertEqual(
                    result,
                    graph_variants.DsaGraphVariants(index_topk=2048)
                    if expected
                    else None,
                )


if __name__ == "__main__":
    unittest.main()
