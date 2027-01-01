"""NomicBERT packed CUDA embeddings compared with individual requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import nomic_bert
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small")


def _batch(lengths):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(lengths),
        extend_is_final_cpu=[True] * len(lengths),
        extend_seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        dimensions=None,
    )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() >= (8, 0)
    and nomic_bert.varlen_attn is not None
    and torch.backends.cuda.is_flash_attention_available(),
    "Requires CUDA SM80+ and PyTorch varlen attention",
)
class TestNomicBertVarlen(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", tp_size=1), role="test")

    def test_embeddings(self):
        config = SimpleNamespace(
            vocab_size=256,
            type_vocab_size=2,
            n_embd=128,
            n_head=2,
            n_layer=2,
            n_inner=2048,
            mlp_fc1_bias=False,
            mlp_fc2_bias=False,
            qkv_proj_bias=True,
            max_position_embeddings=2048,
            rotary_emb_base=10000,
            layer_norm_epsilon=1e-5,
        )
        with (
            torch.random.fork_rng(),
            set_default_torch_dtype(torch.float16),
            torch.device("cuda"),
        ):
            torch.manual_seed(49)
            model = nomic_bert.NomicBertModel(config=config).eval()
            emb = model.embeddings
            torch.nn.init.normal_(emb.word_embeddings.weight, std=0.02)
            torch.nn.init.normal_(emb.token_type_embeddings.weight, std=0.02)

        lengths = [1, 511, 512, 513]
        ids = torch.arange(sum(lengths), device="cuda") % 256
        pos = torch.cat([torch.arange(n, device="cuda") for n in lengths])

        def encode(tokens, positions, lens):
            return model(tokens, positions, _batch(lens), get_embedding=True).embeddings

        ref = torch.cat(
            [
                encode(x, p, [len(x)])
                for x, p in zip(ids.split(lengths), pos.split(lengths))
            ]
        )
        with patch.object(model, "_encode_one", side_effect=AssertionError):
            got = encode(ids, pos, lengths)
            ids[-lengths[-1] :] = (ids[-lengths[-1] :] + 1) % config.vocab_size
            changed = encode(ids, pos, lengths)
        torch.testing.assert_close(got, ref, atol=0.005, rtol=0)
        self.assertTrue(torch.equal(got[:-1], changed[:-1]))
        self.assertFalse(torch.equal(got[-1], changed[-1]))

    def test_incomplete_requests(self):
        batch = _batch([32, 32])
        x = torch.empty(64, 128, device="cuda", dtype=torch.float16)
        self.assertTrue(nomic_bert._can_use_varlen(x, 64, batch))
        batch.extend_is_final_cpu[1] = False
        self.assertFalse(nomic_bert._can_use_varlen(x, 64, batch))
        batch.extend_is_final_cpu[1] = True
        batch.extend_prefix_lens_cpu[1] = 64
        self.assertFalse(nomic_bert._can_use_varlen(x, 64, batch))


if __name__ == "__main__":
    unittest.main()
