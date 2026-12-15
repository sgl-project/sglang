"""CPU unit tests for Ascend NGRAM configuration and graph metadata."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import DeepseekV2Config, Qwen3Config

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    ForwardMetadata,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpecInputType, SpeculativeAlgorithm


class TestNpuNgramMetadata(unittest.TestCase):
    def test_resolved_npu_configuration(self):
        model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mha_path = model_dir / "mha"
        mla_path = model_dir / "mla"
        Qwen3Config(architectures=["Qwen3ForCausalLM"]).save_pretrained(mha_path)
        DeepseekV2Config(architectures=["DeepseekV2ForCausalLM"]).save_pretrained(
            mla_path
        )
        options = dict(
            model_path=str(mha_path),
            device="npu",
            attention_backend="ascend",
            speculative_algorithm="NGRAM",
            speculative_ngram_capacity=1000,
        )
        for module in ("utils.device", "hardware_backend.npu.utils"):
            self.enterContext(
                patch(
                    f"sglang.srt.{module}.get_npu_memory_capacity",
                    return_value=64 * 1024,
                )
            )

        def resolve(**overrides):
            args = ServerArgs(**(options | overrides))
            args.resolve_once()
            return resolved_view(args)

        for path in (mha_path, mla_path):
            with self.subTest(model=path.name):
                args = resolve(model_path=str(path))
                self.assertFalse(args.disable_cuda_graph)
                self.assertTrue(args.disable_overlap_schedule)
                self.assertEqual(args.cuda_graph_config.decode.backend, Backend.FULL)
                self.assertEqual(
                    args.cuda_graph_config.prefill.backend, Backend.DISABLED
                )
                self.assertEqual(args.speculative_num_draft_tokens, 12)
                self.assertEqual(args.speculative_num_steps, 1)

        narrow = resolve(speculative_num_draft_tokens=4)
        self.assertEqual(narrow.speculative_num_steps, 0)

        disabled = resolve(disable_cuda_graph=True)
        self.assertTrue(disabled.disable_cuda_graph)
        self.assertEqual(disabled.cuda_graph_config.decode.backend, Backend.DISABLED)
        for invalid in (
            dict(speculative_ngram_max_bfs_breadth=0),
            dict(speculative_ngram_external_corpus_path="corpus.jsonl"),
            dict(
                speculative_ngram_external_corpus_path="corpus.jsonl",
                speculative_ngram_external_sam_budget=12,
            ),
            dict(
                speculative_ngram_external_corpus_path="corpus.jsonl",
                speculative_ngram_external_sam_budget=4,
                speculative_ngram_external_corpus_max_tokens=0,
            ),
            dict(speculative_use_rejection_sampling=True),
            dict(tp_size=2, dcp_size=2),
        ):
            with self.subTest(options=invalid), self.assertRaises(ValueError):
                resolve(**invalid)

    def test_quantized_kv_cannot_apply_tree_mask(self):
        for layout in ("gqa_mxfp8", "mla_fp8"):
            runner = SimpleNamespace(
                spec_algorithm=SpeculativeAlgorithm.NGRAM,
                kv_cache_configurator=SimpleNamespace(
                    modelslim_cache_layout=SimpleNamespace(layout=layout)
                ),
            )
            with (
                self.subTest(layout=layout),
                self.assertRaisesRegex(ValueError, "ModelSlim quantized KV"),
            ):
                AscendAttnBackend(runner)

    def test_graph_replay_reuses_mask_and_blocks_padding(self):
        bs, width, page = 2, 4, 128
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = "cpu"
        backend.page_size = page
        backend.speculative_num_draft_tokens = width
        backend.use_sliding_window_kv_pool = False
        backend.is_hybrid_swa = False
        backend.dense_mla_dcp_target = backend.dsa_dcp_target = False
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.use_quant_flash_attn = False
        backend.req_to_token = torch.arange(bs * 2 * page).view(bs, -1)
        metadata = ForwardMetadata(
            block_tables=torch.zeros(bs, 2, dtype=torch.int32),
            seq_lens=torch.empty(bs, dtype=torch.int64),
        )
        backend.graph_metadata = {bs: metadata}
        prefixes = torch.tensor([125, 130])

        def write_live_rows(_tree, _prefixes, _width, _kv_len, *, out):
            return out.zero_()

        captured_mask = None
        with patch(
            "sgl_kernel_npu.operators.attention.build_ngram_attention_mask",
            side_effect=write_live_rows,
        ) as build_mask:
            for live_bs in (2, 1, 0):
                with self.subTest(live_bs=live_bs):
                    build_mask.reset_mock()
                    metadata.seq_lens.copy_(prefixes)
                    tree = torch.ones(live_bs * width * width, dtype=torch.bool)
                    backend._apply_cuda_graph_metadata(
                        bs=bs,
                        req_pool_indices=torch.arange(bs),
                        seq_lens=metadata.seq_lens,
                        seq_lens_cpu=prefixes,
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        spec_info=SimpleNamespace(
                            spec_input_type=SpecInputType.NGRAM_VERIFY,
                            draft_token_num=width,
                            custom_mask=tree,
                        ),
                    )
                    mask = metadata.ngram_attn_mask
                    if captured_mask is None:
                        captured_mask = mask
                    self.assertIs(mask, captured_mask)
                    if live_bs:
                        build_mask.assert_called_once()
                        out = build_mask.call_args.kwargs["out"]
                        self.assertEqual(out.shape, (live_bs, 1, width, 2 * page))
                        self.assertEqual(out.data_ptr(), mask.data_ptr())
                    else:
                        build_mask.assert_not_called()
                    self.assertFalse(mask[:live_bs].any())
                    self.assertTrue(mask[live_bs:].all())
                    self.assertEqual(metadata.seq_lens_cpu_list, [129, 134])
                    torch.testing.assert_close(metadata.seq_lens, prefixes + width)


if __name__ == "__main__":
    unittest.main()
