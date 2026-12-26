"""Contract tests for gfx11 128-byte unquantized weight row-stride padding.

Guards that 2 KiB-aligned BF16/FP16 linear and LM head weights keep ``stride(1) == 1``
with ``stride(0) == K + 64``, match unpadded ``F.linear``/``F.embedding`` outputs,
skip ineligible/degenerate shapes, and preserve storage pointers across reloads.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


def _inputs(k, dtype):
    x = torch.zeros(2, k, dtype=dtype)
    x[0, ::64] = 1
    x[1, 63::64] = -1
    return x


def _assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "requires an AMD GPU")
class TestGfx11WeightPadding(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.quantization import unquant

        super().setUp()
        self.enterContext(torch.device("cuda"))
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if arch.startswith(("gfx110", "gfx115")):
            self.assertTrue(unquant._is_gfx11)
        else:
            self.assertFalse(unquant._is_gfx11)
            probe = torch.empty((32, 1024), dtype=torch.bfloat16)
            self.assertIs(unquant.maybe_pad_weight_for_gfx11(probe), probe)
            self.enterContext(patch.multiple(unquant, _is_gfx11=True, _use_aiter=False))

    def test_linear_padding_outputs_and_reload(self):
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.unquant import maybe_pad_weight_for_gfx11

        # 1024 bf16 elems == 2048 B distinguishes byte alignment from K % 2048.
        for dtype, k in ((torch.bfloat16, 1024), (torch.float16, 4096)):
            n = 32
            with self.subTest(dtype=dtype, k=k):
                x = _inputs(k, dtype)
                weight = torch.randint(-2, 3, (n, k), dtype=dtype)
                layer = ReplicatedLinear(k, n, bias=False, params_dtype=dtype)
                method = layer.quant_method
                layer.weight.weight_loader(layer.weight, weight)
                method.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.shape, (n, k))
                self.assertEqual(layer.weight.stride(), (k + 64, 1))
                _assert_exact(layer.weight, weight)

                expected = F.linear(x, weight)
                _assert_exact(method.apply(layer, x), expected)
                out = torch.empty_like(expected)
                self.assertIs(method.apply_into(layer, x, out), out)
                _assert_exact(out, expected)

                bias = torch.arange(1, n + 1, dtype=dtype)
                _assert_exact(method.apply(layer, x, bias), F.linear(x, weight, bias))

                ptr = layer.weight.data_ptr()
                reloaded = weight + 1
                layer.weight.weight_loader(layer.weight, reloaded)
                method.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.data_ptr(), ptr)
                self.assertEqual(layer.weight.stride(), (k + 64, 1))
                _assert_exact(layer.weight, reloaded)

        for shape, dtype in (
            ((32, 3584), torch.bfloat16),
            ((32, 4096), torch.float32),
            ((1, 4096), torch.bfloat16),
            ((32, 0), torch.bfloat16),
            ((0, 1024), torch.bfloat16),
        ):
            with self.subTest(skipped_shape=shape, dtype=dtype):
                weight = torch.empty(shape, dtype=dtype)
                self.assertIs(maybe_pad_weight_for_gfx11(weight), weight)

    def test_lm_head_postprocessing(self):
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
        from sglang.srt.model_loader.loader import DefaultModelLoader

        k, dtype = 4096, torch.bfloat16
        kwargs = dict(
            num_embeddings=64, embedding_dim=k, params_dtype=dtype, enable_tp=False
        )
        x = _inputs(k, dtype)
        ids = torch.tensor([0, 17, 63])
        for tying in ("untied", "weight", "module"):
            with self.subTest(tying=tying):
                embed = VocabParallelEmbedding(**kwargs)
                head = embed if tying == "module" else ParallelLMHead(**kwargs)
                if tying == "weight":
                    head.tie_weights(embed)
                # Non-lm_head name on untied exercises ParallelLMHead type discovery.
                head_name = "output_head" if tying == "untied" else "lm_head"
                model = torch.nn.ModuleDict({"embed_tokens": embed, head_name: head})
                for weight in model.parameters():
                    weight.random_(-2, 3)
                embed_ref = embed.weight.clone()
                head_ref = head.weight.clone()

                DefaultModelLoader.postprocess_weights(model, x.device)
                self.assertEqual(head.weight.shape, (64, k))
                self.assertEqual(head.weight.stride(), (k + 64, 1))
                ptr = head.weight.data_ptr()
                DefaultModelLoader.postprocess_weights(model, x.device)
                self.assertEqual(head.weight.data_ptr(), ptr)
                self.assertEqual(head.weight.stride(), (k + 64, 1))
                if tying == "untied":
                    self.assertTrue(embed.weight.is_contiguous())
                else:
                    self.assertIs(head.weight, embed.weight)
                    self.assertEqual(embed.weight.data_ptr(), ptr)
                _assert_exact(head.quant_method.apply(head, x), F.linear(x, head_ref))
                _assert_exact(
                    embed.quant_method.embedding(embed, ids),
                    F.embedding(ids, embed_ref),
                )


if __name__ == "__main__":
    unittest.main()
