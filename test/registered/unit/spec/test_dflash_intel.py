"""DFLASH on Intel Xeon (intel_amx) and Intel XPU with a fractional_q4 draft and target.

Checkpoints: meta-models/Muse-Glimmer-1.5-30B-INT4 + Muse-Glimmer-1.5-30B-INT4-assistant.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import Qwen3Config

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _resolve_dflash_draft_attention_backend,
    handle_speculative_decoding,
)
from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
from sglang.srt.layers.quantization import fractional_q4
from sglang.srt.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    dequantize_fractional_q4,
)
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.draft_worker_common import (
    resolve_draft_worker_attention_backend,
    select_draft_worker_attention_backend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
DRAFT_COMMON_MODULE = "sglang.srt.speculative.draft_worker_common"
GROUP_SIZE = 256


class _DequantKernel:
    """Reference fractional_q4 kernel, so the layers build without AMX or an XPU."""

    def __init__(self, group_size: int):
        self.group_size = group_size

    def process_weights_after_loading(self, layer):
        return

    def apply(self, layer, x, bias=None):
        weight = dequantize_fractional_q4(
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            self.group_size,
            x.dtype,
        )
        return x @ weight.T


def _packed_parts(n: int, k: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    groups = k // GROUP_SIZE
    return {
        "weight_packed": torch.randint(0, 256, (n, k // 2), generator=gen).to(
            torch.uint8
        ),
        "weight_scale": (torch.rand(n, groups, generator=gen) * 0.01).half(),
        "weight_offset": (-torch.rand(n, groups, generator=gen) * 15).half(),
    }


class TestDFlashCpuArgs(CustomTestCase):
    def _resolve(
        self, *, target_backend, has_amx: bool = True, is_cpu_platform: bool = True
    ):
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=16,
        )
        platform = mock.Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = False
        config = SimpleNamespace(num_hidden_layers=1, dflash_config={})
        with (
            mock.patch(f"{HOOK_MODULE}.current_platform", platform),
            mock.patch(
                f"{HOOK_MODULE}.get_platform",
                return_value=SimpleNamespace(
                    is_xpu=False, is_hip=False, is_gfx95=False, is_sm100=False
                ),
            ),
            mock.patch(f"{HOOK_MODULE}.is_cpu", return_value=is_cpu_platform),
            mock.patch(f"{HOOK_MODULE}.cpu_has_amx_support", return_value=has_amx),
            mock.patch(
                f"{HOOK_MODULE}.attention_backends_of",
                return_value=(target_backend, target_backend),
            ),
            mock.patch("sglang.srt.hf_transformers.get_config", return_value=config),
        ):
            _resolve_dflash_draft_attention_backend(args)
        return resolution_result(args, "speculative_draft_attention_backend")

    def test_handle_dflash_cpu_aligned_on_is_cpu(self):
        """--device cpu requires CpuSRTPlatform (is_cpu() / SGLANG_USE_CPU_ENGINE=1)."""
        config = SimpleNamespace(num_hidden_layers=1, dflash_config={})
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=16,
        )
        with (
            mock.patch(f"{HOOK_MODULE}.current_platform", CpuSRTPlatform()),
            mock.patch(
                f"{HOOK_MODULE}.get_platform",
                return_value=SimpleNamespace(
                    is_xpu=False, is_hip=False, is_gfx95=False, is_sm100=False
                ),
            ),
            mock.patch(f"{HOOK_MODULE}.is_cpu", return_value=True),
            mock.patch(f"{HOOK_MODULE}.cpu_has_amx_support", return_value=True),
            mock.patch(
                f"{HOOK_MODULE}.attention_backends_of", return_value=(None, None)
            ),
            mock.patch("sglang.srt.hf_transformers.get_config", return_value=config),
        ):
            handle_speculative_decoding(args)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 1)
        self.assertEqual(
            resolution_result(args, "speculative_draft_attention_backend"), "intel_amx"
        )

        args_no_cpu_engine = ServerArgs(
            model_path="dummy",
            device="cpu",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            speculative_num_draft_tokens=16,
        )
        with (
            mock.patch(f"{HOOK_MODULE}.current_platform", SRTPlatform()),
            mock.patch(f"{HOOK_MODULE}.is_cpu", return_value=False),
            mock.patch("sglang.srt.hf_transformers.get_config", return_value=config),
        ):
            with self.assertRaisesRegex(ValueError, "DFLASH.*not supported"):
                handle_speculative_decoding(args_no_cpu_engine)

    def test_cpu_draft_runs_on_intel_amx(self):
        """The draft must not fall back to a CUDA-only backend on --device cpu."""
        for target_backend in ("intel_amx", None, "torch_native"):
            with self.subTest(target_backend=target_backend):
                self.assertEqual(
                    self._resolve(target_backend=target_backend, has_amx=True),
                    "intel_amx",
                )

    def test_cpu_draft_requires_is_cpu_for_intel_amx_fallback(self):
        """Without is_cpu(), fallback matches draft_worker_common and skips intel_amx."""
        self.assertEqual(
            self._resolve(target_backend=None, has_amx=True, is_cpu_platform=False),
            "flashinfer",
        )

    def test_cpu_draft_requires_amx_support(self):
        """Without AMX support, CPU must not select intel_amx."""
        for target_backend in ("intel_amx", None, "torch_native"):
            with self.subTest(target_backend=target_backend):
                with self.assertRaisesRegex(ValueError, "Intel AMX"):
                    self._resolve(target_backend=target_backend, has_amx=False)

    def test_draft_worker_common_checks_amx_support(self):
        """resolve_draft_worker_attention_backend gates intel_amx on AMX support."""
        for draft_backend in (None, "intel_amx", "torch_native"):
            with (
                self.subTest(has_amx=True, draft_backend=draft_backend),
                published_topology(
                    speculative_draft_attention_backend=draft_backend,
                    attention_backend=None,
                ),
                mock.patch(f"{DRAFT_COMMON_MODULE}.is_cpu", return_value=True),
                mock.patch(
                    f"{DRAFT_COMMON_MODULE}.cpu_has_amx_support", return_value=True
                ),
            ):
                self.assertEqual(
                    resolve_draft_worker_attention_backend(algo_label="DFLASH"),
                    "intel_amx",
                )

        for draft_backend in (None, "intel_amx", "torch_native"):
            with (
                self.subTest(has_amx=False, draft_backend=draft_backend),
                published_topology(
                    speculative_draft_attention_backend=draft_backend,
                    attention_backend=None,
                ),
                mock.patch(f"{DRAFT_COMMON_MODULE}.is_cpu", return_value=True),
                mock.patch(
                    f"{DRAFT_COMMON_MODULE}.cpu_has_amx_support", return_value=False
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Intel AMX"):
                    resolve_draft_worker_attention_backend(algo_label="DFLASH")

    def test_select_draft_worker_attention_backend_compat_and_cpu_amx(self):
        """select_draft_worker_attention_backend preserves the 5-arg API and CPU/AMX rules."""
        self.assertEqual(
            select_draft_worker_attention_backend(
                draft_backend=None,
                fallback_backend=None,
                algo_label=None,
                is_xpu=False,
                is_hip=True,
            ),
            "triton",
        )
        self.assertEqual(
            select_draft_worker_attention_backend(
                draft_backend="intel_amx",
                fallback_backend=None,
                algo_label="DFLASH",
                is_xpu=False,
                is_hip=True,
            ),
            "triton",
        )
        self.assertEqual(
            select_draft_worker_attention_backend(
                draft_backend=None,
                fallback_backend="torch_native",
                algo_label="DFLASH",
                is_xpu=False,
                is_hip=False,
                is_cpu=True,
                has_amx=True,
            ),
            "intel_amx",
        )
        with self.assertRaisesRegex(ValueError, "Intel AMX"):
            select_draft_worker_attention_backend(
                draft_backend="intel_amx",
                fallback_backend=None,
                algo_label="DFLASH",
                is_xpu=False,
                is_hip=False,
                is_cpu=True,
                has_amx=False,
            )


class TestIntelAMXDFlashVerify(CustomTestCase):
    def test_verify_metadata_covers_the_whole_block(self):
        """intel_amx reads `tree_topk` off every TARGET_VERIFY spec input; a DFLASH
        block (draft and verify) is a causal chain, so it must take no tree mask."""
        block_size, seq_lens = 16, torch.tensor([5, 9])
        spec_info = DFlashVerifyInput(
            draft_token=torch.zeros(2 * block_size, dtype=torch.long),
            positions=torch.zeros(2 * block_size, dtype=torch.long),
            draft_token_num=block_size,
            custom_mask=torch.ones(64, dtype=torch.bool),
        )
        forward_batch = SimpleNamespace(
            batch_size=2,
            seq_lens=seq_lens,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec_info,
        )
        lens, extend_lens, extend_start, tree_mask = (
            IntelAMXAttnBackend._build_extend_metadata(
                SimpleNamespace(device="cpu"), forward_batch
            )
        )
        torch.testing.assert_close(lens, seq_lens + block_size)
        self.assertEqual(extend_lens.tolist(), [block_size, block_size])
        self.assertEqual(extend_start.tolist(), [0, block_size])
        self.assertIsNone(tree_mask)


class TestFractionalQ4SelectorDraft(CustomTestCase):
    HIDDEN = 768
    NUM_CONTEXT_FEATURES = 5

    def _make_draft(self):
        from sglang.srt.models.dflash import DFlash2DraftModel

        config = Qwen3Config(
            hidden_size=self.HIDDEN,
            intermediate_size=1024,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            vocab_size=64,
            is_causal=False,
            use_sliding_window=True,
            sliding_window=8,
            max_window_layers=1,
            layer_types=["sliding_attention"],
            dflash_config={
                "block_size": 4,
                "mask_token_id": 3,
                "target_layer_ids": list(range(self.NUM_CONTEXT_FEATURES)),
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 8,
                "selector_top_k": 4,
            },
        )
        return DFlash2DraftModel(config, quant_config=FractionalQ4Config(GROUP_SIZE))

    def test_packed_fc_loads_whole_at_tp4(self):
        """The packed `fc.*` tensors must load instead of being dropped (leaving a
        random fc); fc must keep its whole input, since the INT4 assistant's
        5 x 6656 columns split four ways are not a multiple of group_size.
        The selector and convolution projections ship in BF16 and stay dense."""
        fc_input = self.NUM_CONTEXT_FEATURES * self.HIDDEN
        # 15 groups: a 4-way split of the input would cut a group.
        self.assertNotEqual((fc_input // 4) % GROUP_SIZE, 0)
        with (
            published_topology(tp_size=4),
            mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            mock.patch.object(fractional_q4, "_create_linear_kernel", _DequantKernel),
        ):
            draft = self._make_draft()
            fc_parts = _packed_parts(self.HIDDEN, fc_input, seed=0)
            hidden_projection = torch.randn(8, self.HIDDEN)
            kernel_projection = torch.randn(2 * 2 * self.HIDDEN // 16, self.HIDDEN)
            draft.load_weights(
                [(f"fc.{leaf}", t) for leaf, t in fc_parts.items()]
                + [
                    ("candidate_selector.hidden_projection.weight", hidden_projection),
                    (
                        "layers.0.attention_conv.kernel_projection.weight",
                        kernel_projection,
                    ),
                ]
            )
        for leaf, tensor in fc_parts.items():
            torch.testing.assert_close(getattr(draft.fc, leaf).data, tensor)
        self.assertEqual(draft.target_hidden_width, fc_input)
        torch.testing.assert_close(
            draft.candidate_selector.hidden_projection.weight.data, hidden_projection
        )
        torch.testing.assert_close(
            draft.layers[0].attention_conv.kernel_projection.weight.data,
            kernel_projection,
        )

    def test_candidates_come_from_the_packed_target_head(self):
        """A fractional_q4 target head has no dense `weight`; the selector's top-k
        must still run it through its quant method rather than reject it."""
        vocab, hidden_size, top_k = 64, 2 * GROUP_SIZE, 4
        with (
            published_topology(),
            mock.patch.object(fractional_q4, "_create_linear_kernel", _DequantKernel),
        ):
            head = ParallelLMHead(
                vocab, hidden_size, quant_config=FractionalQ4Config(GROUP_SIZE)
            )
            for leaf, tensor in _packed_parts(vocab, hidden_size, seed=1).items():
                getattr(head, leaf).data.copy_(tensor)
            hidden = torch.randn(3, hidden_size)
            ids, vals, _ = candidate_topk(hidden, head, top_k)
        dense = dequantize_fractional_q4(
            head.weight_packed,
            head.weight_scale,
            head.weight_offset,
            GROUP_SIZE,
            torch.float32,
        )
        expected_vals, expected_ids = torch.topk(hidden @ dense.T, top_k)
        self.assertEqual(ids.tolist(), expected_ids.tolist())
        torch.testing.assert_close(vals, expected_vals)


if __name__ == "__main__":
    unittest.main()
