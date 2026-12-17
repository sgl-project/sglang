"""Run a synthetic packed Qwen3 through eager Torch prefill and cached decode."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM as HfQwen3

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_mps_ci
from sglang.test.test_utils import published_topology

register_mps_ci(est_time=5, suite="extra-unit-test-mps")


def _packed_checkpoint(reference):
    """Pack independent 4-bit codes into words and set HF's dense reference weights."""
    rng = torch.Generator().manual_seed(65)
    weights = {}
    for name, param in reference.named_parameters():
        if param.ndim == 1:
            weights[name] = param.detach()
            continue
        rows, width = param.shape
        codes = torch.randint(16, (rows, width), generator=rng)
        scales = torch.rand(rows, width // 64, generator=rng).bfloat16() / 64
        biases = -torch.rand(scales.shape, generator=rng).bfloat16() / 12
        param.copy_(
            (
                codes.reshape(rows, -1, 64) * scales.float()[:, :, None]
                + biases.float()[:, :, None]
            ).reshape_as(param)
        )
        prefix = name.removesuffix(".weight")
        words = (codes.reshape(rows, -1, 8) << (4 * torch.arange(8))).sum(-1)
        weights[name] = words.to(torch.uint32)
        weights[prefix + ".scales"] = scales
        weights[prefix + ".biases"] = biases
    return weights


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or importlib.util.find_spec("mlx") is None,
    reason="requires Torch MPS and MLX",
)
@torch.inference_mode()
def test_tied_affine_qwen3_prefill_and_decode(tmp_path):
    config = Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=67,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    reference = HfQwen3(config).bfloat16().eval()
    weights = _packed_checkpoint(reference)
    config.quantization_config = config.quantization = {"bits": 4, "group_size": 64}
    config.save_pretrained(tmp_path)
    save_file(weights, tmp_path / "model.safetensors")
    ids = torch.tensor([66, 3, 7, 18, 66, 9])
    expected = reference(ids[None]).logits[0].float()
    pp = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    with (
        published_topology(),
        get_parallel().override(pp_group=pp, tp_group=None, attn_tp_group=None),
    ):
        model = DefaultModelLoader(LoadConfig()).load_model(
            model_config=ModelConfig(str(tmp_path), dtype="bfloat16"),
            device_config=DeviceConfig("mps"),
        )
        assert model.lm_head is model.model.embed_tokens
        assert model.lm_head.weight.dtype == torch.uint32

        ids = ids.to("mps")
        slots = torch.arange(1, ids.numel() + 1, device="mps")
        runner = SimpleNamespace(
            device="mps",
            runner_ids=None,
            req_to_token_pool=SimpleNamespace(req_to_token=slots[None]),
            token_to_kv_pool=MHATokenToKVPool(
                size=ids.numel(),
                page_size=1,
                dtype=torch.bfloat16,
                head_num=config.num_key_value_heads,
                head_dim=config.head_dim,
                layer_num=config.num_hidden_layers,
                device="mps",
                enable_memory_saver=False,
            ),
        )
        backend = TorchNativeAttnBackend(runner)
        # Resume an existing prefix, then take two successive decode steps.
        for start, end in ((0, 2), (2, 4), (4, 5), (5, 6)):
            positions = slots[start:end] - 1
            batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE
                if end - start == 1
                else ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                batch_size=1,
                input_ids=ids[start:end],
                positions=positions,
                req_pool_indices=torch.tensor([0], device="mps"),
                seq_lens=torch.tensor([end], device="mps"),
                seq_lens_sum=end,
                out_cache_loc=slots[start:end],
                extend_seq_lens=torch.tensor([end - start], device="mps"),
                extend_prefix_lens=torch.tensor([start], device="mps"),
                extend_seq_lens_cpu=[end - start],
            )
            backend.init_forward_metadata(batch)
            with forward_context(ForwardContext(backend), forward_batch=batch):
                logits = model(batch.input_ids, positions, batch).next_token_logits
            torch.testing.assert_close(
                logits.cpu(), expected[end - 1 : end], atol=0.02, rtol=0.02
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
