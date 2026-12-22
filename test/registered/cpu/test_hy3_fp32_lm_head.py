import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.srt.layers import vocab_parallel_embedding
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import hunyuan_v3
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="stage-a-test-cpu-intel")


class _StubHYV3ModelWithEmbed(torch.nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )


class TestHy3FP32LMHead(unittest.TestCase):
    def test_real_head_loading_and_logits_on_every_tp_rank(self):
        torch.manual_seed(2263)
        config = SimpleNamespace(
            vocab_size=256,
            hidden_size=64,
            num_experts=1,
            tie_word_embeddings=False,
        )
        checkpoint_weight = torch.randn(256, 64).bfloat16()
        hidden = torch.randn(3, 64).bfloat16()
        for config_fp32, server_fp32 in (
            (True, False),
            (False, True),
            (True, True),
            (False, False),
        ):
            config.enable_lm_head_fp32 = config_fp32
            fp32 = config_fp32 or server_fp32
            for tp_size in (1, 6):
                for rank in range(tp_size):
                    with (
                        self.subTest(
                            config_fp32=config_fp32,
                            server_fp32=server_fp32,
                            tp_size=tp_size,
                            rank=rank,
                        ),
                        patch.object(
                            hunyuan_v3, "HYV3Model", return_value=torch.nn.Identity()
                        ),
                        patch.object(
                            hunyuan_v3,
                            "LogitsProcessor",
                            return_value=torch.nn.Identity(),
                        ),
                        patch.object(
                            vocab_parallel_embedding,
                            "_resolve_linear_group",
                            return_value=None,
                        ),
                        get_context().parallel.override(
                            tp_rank=rank,
                            tp_size=tp_size,
                            pp_group=None,
                        ),
                        patch.object(
                            hunyuan_v3,
                            "get_exec",
                            return_value=SimpleNamespace(
                                features=SimpleNamespace(
                                    enable_fp32_lm_head=server_fp32
                                )
                            ),
                            create=True,
                        ),
                        set_default_torch_dtype(torch.bfloat16),
                        torch.device("cpu"),
                    ):
                        model = hunyuan_v3.HYV3ForCausalLM(config)
                        head = model.lm_head
                        model.load_weights([("lm_head.weight", checkpoint_weight)])
                        head.quant_method.process_weights_after_loading(head)
                        start = head.shard_indices.org_vocab_start_index
                        end = head.shard_indices.org_vocab_end_index
                        expected_weight = checkpoint_weight[start:end]
                        if fp32:
                            self.assertEqual(head.weight.dtype, torch.float32)
                            self.assertFalse(
                                getattr(head, "use_intel_amx_backend", False)
                            )
                            torch.testing.assert_close(
                                head.weight[: end - start],
                                expected_weight.float(),
                                rtol=0,
                                atol=0,
                            )
                        else:
                            self.assertEqual(head.weight.dtype, torch.bfloat16)
                            self.assertIsInstance(head.quant_method, PackWeightMethod)
                        processor = SimpleNamespace(
                            use_fp32_lm_head=fp32,
                            use_fp32_lm_head_output=False,
                            rl_on_policy_target=None,
                        )
                        actual = LogitsProcessor._compute_lm_head(
                            processor, hidden, head
                        )
                        expected = F.linear(
                            hidden.float() if fp32 else hidden,
                            expected_weight.float() if fp32 else expected_weight,
                        )
                        torch.testing.assert_close(actual[:, : end - start], expected)
                        self.assertEqual(
                            torch.count_nonzero(actual[:, end - start :]).item(), 0
                        )

    def test_tied_embeddings_preserves_fp32_head_and_bf16_embeddings(self):
        torch.manual_seed(2264)
        config = SimpleNamespace(
            vocab_size=256,
            hidden_size=64,
            num_experts=1,
            tie_word_embeddings=True,
        )
        embed_weight = torch.randn(256, 64).bfloat16()
        ignored_lm_head_weight = torch.randn(256, 64).bfloat16()
        hidden = torch.randn(3, 64).bfloat16()
        for config_fp32, server_fp32 in (
            (True, False),
            (False, True),
            (True, True),
            (False, False),
        ):
            config.enable_lm_head_fp32 = config_fp32
            fp32 = config_fp32 or server_fp32
            for tp_size in (1, 6):
                for rank in range(tp_size):
                    with (
                        self.subTest(
                            config_fp32=config_fp32,
                            server_fp32=server_fp32,
                            tp_size=tp_size,
                            rank=rank,
                        ),
                        patch.object(
                            hunyuan_v3, "HYV3Model", _StubHYV3ModelWithEmbed
                        ),
                        patch.object(
                            hunyuan_v3,
                            "LogitsProcessor",
                            return_value=torch.nn.Identity(),
                        ),
                        patch.object(
                            vocab_parallel_embedding,
                            "_resolve_linear_group",
                            return_value=None,
                        ),
                        get_context().parallel.override(
                            tp_rank=rank,
                            tp_size=tp_size,
                            pp_group=None,
                        ),
                        patch.object(
                            hunyuan_v3,
                            "get_exec",
                            return_value=SimpleNamespace(
                                features=SimpleNamespace(
                                    enable_fp32_lm_head=server_fp32
                                )
                            ),
                            create=True,
                        ),
                        set_default_torch_dtype(torch.bfloat16),
                        torch.device("cpu"),
                    ):
                        model = hunyuan_v3.HYV3ForCausalLM(config)
                        embed = model.model.embed_tokens
                        head = model.lm_head
                        if fp32:
                            self.assertIsNot(head.weight, embed.weight)
                        else:
                            self.assertIs(head.weight, embed.weight)
                        model.load_weights(
                            [
                                ("model.embed_tokens.weight", embed_weight),
                                ("lm_head.weight", ignored_lm_head_weight),
                            ]
                        )
                        embed.quant_method.process_weights_after_loading(embed)
                        head.quant_method.process_weights_after_loading(head)
                        start = head.shard_indices.org_vocab_start_index
                        end = head.shard_indices.org_vocab_end_index
                        expected_weight = embed_weight[start:end]
                        self.assertEqual(embed.weight.dtype, torch.bfloat16)
                        torch.testing.assert_close(
                            embed.weight[: end - start],
                            expected_weight,
                            rtol=0,
                            atol=0,
                        )
                        if fp32:
                            self.assertEqual(head.weight.dtype, torch.float32)
                            self.assertFalse(
                                getattr(head, "use_intel_amx_backend", False)
                            )
                            torch.testing.assert_close(
                                head.weight[: end - start],
                                expected_weight.float(),
                                rtol=0,
                                atol=0,
                            )
                            self.assertEqual(
                                torch.count_nonzero(head.weight[end - start :]).item(),
                                0,
                            )
                        else:
                            self.assertEqual(head.weight.dtype, torch.bfloat16)
                            self.assertIsInstance(head.quant_method, PackWeightMethod)
                        processor = SimpleNamespace(
                            use_fp32_lm_head=fp32,
                            use_fp32_lm_head_output=False,
                            rl_on_policy_target=None,
                        )
                        actual = LogitsProcessor._compute_lm_head(
                            processor, hidden, head
                        )
                        expected = F.linear(
                            hidden.float() if fp32 else hidden,
                            expected_weight.float() if fp32 else expected_weight,
                        )
                        torch.testing.assert_close(actual[:, : end - start], expected)
                        self.assertEqual(
                            torch.count_nonzero(actual[:, end - start :]).item(), 0
                        )

        config.enable_lm_head_fp32 = True
        with (
            patch.object(hunyuan_v3, "is_cpu", return_value=False),
            patch.object(hunyuan_v3, "HYV3Model", _StubHYV3ModelWithEmbed),
            patch.object(
                hunyuan_v3,
                "LogitsProcessor",
                return_value=torch.nn.Identity(),
            ),
            patch.object(
                vocab_parallel_embedding,
                "_resolve_linear_group",
                return_value=None,
            ),
            get_context().parallel.override(
                tp_rank=0,
                tp_size=1,
                pp_group=None,
            ),
            patch.object(
                hunyuan_v3,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_fp32_lm_head=False)
                ),
                create=True,
            ),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cpu"),
        ):
            gpu_model = hunyuan_v3.HYV3ForCausalLM(config)
            self.assertIs(
                gpu_model.lm_head.weight, gpu_model.model.embed_tokens.weight
            )
            self.assertEqual(gpu_model.lm_head.weight.dtype, torch.bfloat16)

    def test_checkpoint_head_precision_and_cpu_layout(self):
        torch.manual_seed(42)
        checkpoint_weight = torch.randn(32, 64).bfloat16()
        hidden = torch.randn(3, 64).bfloat16()
        for cpu in (True, False):
            for fp32 in (True, False):
                with self.subTest(cpu=cpu, fp32=fp32):
                    config = SimpleNamespace(
                        vocab_size=32,
                        hidden_size=64,
                        enable_lm_head_fp32=fp32,
                        tie_word_embeddings=False,
                    )

                    def make_head(vocab, width, params_dtype=None, **kwargs):
                        head = torch.nn.Linear(
                            width,
                            vocab,
                            bias=False,
                            dtype=params_dtype or torch.bfloat16,
                        )
                        with torch.no_grad():
                            head.weight.copy_(checkpoint_weight)
                        head.quant_method = UnquantizedEmbeddingMethod()
                        if cpu and head.weight.dtype == torch.bfloat16:
                            head.quant_method = PackWeightMethod(
                                weight_names=["weight"]
                            )
                        head.quant_method.process_weights_after_loading(head)
                        return head

                    with (
                        patch.object(
                            hunyuan_v3, "is_cpu", return_value=cpu, create=True
                        ),
                        patch.object(
                            hunyuan_v3,
                            "get_exec",
                            return_value=SimpleNamespace(
                                features=SimpleNamespace(enable_fp32_lm_head=False)
                            ),
                            create=True,
                        ),
                        patch.object(
                            hunyuan_v3, "HYV3Model", return_value=torch.nn.Identity()
                        ),
                        patch.object(
                            hunyuan_v3,
                            "LogitsProcessor",
                            return_value=torch.nn.Identity(),
                        ),
                        patch.object(
                            hunyuan_v3, "ParallelLMHead", side_effect=make_head
                        ),
                    ):
                        model = hunyuan_v3.HYV3ForCausalLM(config)
                    processor = SimpleNamespace(
                        use_fp32_lm_head=fp32,
                        use_fp32_lm_head_output=False,
                        rl_on_policy_target=None,
                    )
                    actual = LogitsProcessor._compute_lm_head(
                        processor, hidden, model.lm_head
                    )
                    expected = F.linear(
                        hidden.float() if fp32 else hidden,
                        checkpoint_weight.float() if fp32 else checkpoint_weight,
                    )
                    torch.testing.assert_close(actual, expected)
                    expected_dtype = torch.float32 if cpu and fp32 else torch.bfloat16
                    self.assertEqual(model.lm_head.weight.dtype, expected_dtype)
                    if cpu and fp32:
                        self.assertFalse(
                            getattr(model.lm_head, "use_intel_amx_backend", False)
                        )

    def test_packed_weight_is_not_an_fp32_matrix(self):
        torch.manual_seed(43)
        weight = torch.randn(32, 64).bfloat16()
        hidden = torch.randn(3, 64).bfloat16()
        packed = torch.ops.sgl_kernel.convert_weight_packed(weight)
        wrong = F.linear(hidden.float(), packed.float())
        expected = F.linear(hidden.float(), weight.float())
        self.assertGreater((wrong - expected).abs().max().item(), 1.0)


if __name__ == "__main__":
    unittest.main()
