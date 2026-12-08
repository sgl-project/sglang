import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends.amx_attn import (
    AMXATTNImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    _cached_get_attn_backend,
    get_attn_backend,
)
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    _split_unquantized_merged_linear,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

_SELECTOR = "sglang.multimodal_gen.runtime.layers.attention.selector"


class TestCpuAttentionBackendSelection(CustomTestCase):
    """The selector asks the platform once per candidate backend. The CPU
    platform used to answer amx_attn to every question, so a layer whose
    supported set lacks amx_attn failed at startup, an explicit torch_sdpa
    still ran amx_attn, and fp32 layers reached a kernel that only dispatches
    bf16/fp16."""

    def setUp(self) -> None:
        _cached_get_attn_backend.cache_clear()

    def _resolve(
        self,
        *,
        supported: set[AttentionBackendEnum],
        dtype: torch.dtype = torch.bfloat16,
        selected: AttentionBackendEnum | None = None,
    ) -> AttentionBackendEnum:
        with (
            patch(f"{_SELECTOR}.get_global_forced_attn_backend", return_value=None),
            patch(f"{_SELECTOR}.get_component_forced_attn_backend", return_value=None),
            patch(
                f"{_SELECTOR}.get_global_server_args",
                return_value=SimpleNamespace(attention_backend=None),
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform", CpuPlatform
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.cpu.cpu_has_amx_support",
                return_value=True,
            ),
        ):
            backend_cls = get_attn_backend(
                128,
                dtype,
                supported_attention_backends=supported,
                selected_attention_backend=selected,
            )
        return backend_cls.get_enum()

    def test_layer_without_amx_attn_falls_back_to_sdpa(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_explicit_sdpa_is_honored(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN},
            selected=AttentionBackendEnum.TORCH_SDPA,
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_fp32_layer_uses_sdpa(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN},
            dtype=torch.float32,
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_bf16_layer_that_allows_amx_attn_gets_it(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN}
        )
        self.assertEqual(backend, AttentionBackendEnum.AMX_ATTN)


class TestAMXAttentionBatch(CustomTestCase):
    def test_every_batch_is_attended(self):
        """forward used to attend only query[0], so a batch of two came back
        as a batch of one."""
        torch.manual_seed(0)
        batch, seqlen, heads, head_size = 2, 64, 4, 64
        query, key, value = (
            torch.randn(batch, seqlen, heads, head_size, dtype=torch.bfloat16)
            for _ in range(3)
        )
        impl = AMXATTNImpl(
            num_heads=heads,
            head_size=head_size,
            causal=False,
            softmax_scale=head_size**-0.5,
        )

        out = impl.forward(query, key, value, attn_metadata=None)

        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
        tolerance = precision[torch.bfloat16]
        torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)

    def test_compiled_dynamic_seqlen_reuses_single_graph(self):
        """AMX attention under torch.compile(dynamic=True) must not specialize
        on max_seqlen_q / max_seqlen_k when sequence lengths vary."""
        from torch._dynamo.testing import CompileCounterWithBackend

        impl = AMXATTNImpl(
            num_heads=4,
            head_size=64,
            causal=False,
            softmax_scale=64**-0.5,
        )
        cnt = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            lambda q, k, v: impl.forward(q, k, v, attn_metadata=None),
            backend=cnt,
            dynamic=True,
            fullgraph=True,
        )

        tolerance = precision[torch.bfloat16]
        for seqlen_q, seqlen_k in ((32, 64), (128, 64), (256, 512)):
            q = torch.randn(1, seqlen_q, 4, 64, dtype=torch.bfloat16)
            k = torch.randn(1, seqlen_k, 4, 64, dtype=torch.bfloat16)
            v = torch.randn(1, seqlen_k, 4, 64, dtype=torch.bfloat16)
            torch._dynamo.maybe_mark_dynamic(q, 1)
            torch._dynamo.maybe_mark_dynamic(k, 1)
            torch._dynamo.maybe_mark_dynamic(v, 1)
            out = compiled(q, k, v)
            expected = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
            torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)

        self.assertEqual(cnt.frame_count, 1)


class TestWanAMXUnfusedQKV(CustomTestCase):
    def test_wan_fuse_qkv_skips_amx_packed_weights(self):
        """WanTransformerBlock.fuse_qkv_weights must not fuse VNNI-packed AMX
        weights onto the plain F.linear lossless path."""
        from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
            WanTransformerBlock,
        )
        from sglang.multimodal_gen.runtime.server_args.server_args import (
            set_global_server_args,
        )
        from sglang.multimodal_gen.runtime.utils.quantization_utils import (
            process_model_weights_after_loading,
        )

        set_global_server_args(
            SimpleNamespace(
                attention_backend=None,
                sp_attention_mode=None,
                kv_gather_degree=1,
                ulysses_degree=1,
                ring_degree=1,
            )
        )
        single_group = SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            ulysses_world_size=1,
            ring_world_size=1,
            all_reduce=lambda x, *a, **kw: x,
            all_gather=lambda x, *a, **kw: x,
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform",
                CpuPlatform(),
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state._TP",
                single_group,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state._SP",
                single_group,
            ),
        ):
            torch.manual_seed(0)
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                block = WanTransformerBlock(
                    dim=256,
                    ffn_dim=512,
                    num_heads=4,
                    qk_norm="rms_norm_across_heads",
                    cross_attn_norm=True,
                    eps=1e-6,
                    added_kv_proj_dim=None,
                    supported_attention_backends={
                        AttentionBackendEnum.TORCH_SDPA,
                        AttentionBackendEnum.AMX_ATTN,
                    },
                )
            finally:
                torch.set_default_dtype(prev_dtype)

            with torch.no_grad():
                for layer in (block.to_q, block.to_k, block.to_v):
                    assert isinstance(layer, ColumnParallelLinear)
                    layer.weight.normal_(0.0, 0.02)
                    layer.bias.normal_(0.0, 0.02)
                raw_q_w, raw_q_b = (
                    block.to_q.weight.float().clone(),
                    block.to_q.bias.float().clone(),
                )
                raw_k_w, raw_k_b = (
                    block.to_k.weight.float().clone(),
                    block.to_k.bias.float().clone(),
                )
                raw_v_w, raw_v_b = (
                    block.to_v.weight.float().clone(),
                    block.to_v.bias.float().clone(),
                )

            process_model_weights_after_loading(block)
            block.fuse_qkv_weights()
            self.assertFalse(block.qkv_fusable)

            x = torch.randn(1, 16, 256, dtype=torch.bfloat16)
            req = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
            with (
                torch.no_grad(),
                torch.autocast("cpu", dtype=torch.bfloat16),
                set_forward_context(
                    current_timestep=0,
                    attn_metadata=None,
                    forward_batch=req,
                    quality="lossless",
                ),
            ):
                q, k, v = block._project_qkv(x)

            tolerance = precision[torch.bfloat16]
            torch.testing.assert_close(
                q.float(),
                F.linear(x.float(), raw_q_w, raw_q_b),
                atol=tolerance,
                rtol=tolerance,
            )
            torch.testing.assert_close(
                k.float(),
                F.linear(x.float(), raw_k_w, raw_k_b),
                atol=tolerance,
                rtol=tolerance,
            )
            torch.testing.assert_close(
                v.float(),
                F.linear(x.float(), raw_v_w, raw_v_b),
                atol=tolerance,
                rtol=tolerance,
            )


class TestQwenImagePackedAddedQKV(CustomTestCase):
    def test_split_reads_packed_weight(self):
        """Qwen-Image's lossless path used to slice to_added_qkv.weight by rows
        and run a plain linear per shard. Once AMX packing has run, the weight
        is VNNI-laid-out under an unchanged [N, K] shape and the bias is fp32,
        so that path failed or returned wrong values."""
        torch.manual_seed(0)
        shard_size, in_features = 128, 256
        weight = torch.randn(3 * shard_size, in_features, dtype=torch.bfloat16) * 0.02
        bias = torch.randn(3 * shard_size, dtype=torch.float32) * 0.02
        x = torch.randn(2, 16, in_features, dtype=torch.bfloat16)
        packed_linear = SimpleNamespace(
            weight=torch.ops.sgl_kernel.convert_weight_packed(weight),
            bias=bias,
            output_partition_sizes=[shard_size] * 3,
            use_intel_amx_backend=True,
        )

        shards = _split_unquantized_merged_linear(packed_linear, x)

        expected = F.linear(x.float(), weight.float(), bias).split(shard_size, dim=-1)
        tolerance = precision[torch.bfloat16]
        for shard, expected_shard in zip(shards, expected):
            torch.testing.assert_close(
                shard.float(), expected_shard, atol=tolerance, rtol=tolerance
            )


if __name__ == "__main__":
    unittest.main()
