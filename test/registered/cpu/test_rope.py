import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.rotary_embedding import (
    MRotaryEmbedding,
    RotaryEmbedding,
    get_rope_wrapper,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
    Gemma4RotaryEmbedding,
    Phi3LongRoPEScaledRotaryEmbedding,
)
from sglang.srt.layers.rotary_embedding.utils import (
    apply_rotary_pos_emb_cpu,
    apply_rotary_pos_emb_native,
    apply_rotary_pos_emb_native_eager,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=33, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")

torch.manual_seed(1234)


class TestROPE(CustomTestCase):
    def test_mrope(self):
        torch.manual_seed(100)
        head_size = 128
        seq_len = 512
        num_heads = 16
        num_kv_heads = 1
        rotary_dim = 128
        max_pos = 262144
        base = 5000000
        is_neox_style = True
        dtype = torch.bfloat16
        mrope_section = [24, 20, 20]
        mrope_interleaved = True
        positions_mrope = torch.randint(0, max_pos, (3, seq_len))
        positions_text = torch.randint(0, max_pos, (seq_len,))
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        test_config = [
            # (dtype, is_neox_stype, mrope_interleaved, positions, mrope_section)
            (torch.bfloat16, False, True, positions_mrope, mrope_section),
            (torch.bfloat16, False, False, positions_mrope, mrope_section),
            (torch.bfloat16, False, False, positions_text, None),
            (torch.bfloat16, True, True, positions_mrope, mrope_section),
            (torch.bfloat16, True, False, positions_mrope, mrope_section),
            (torch.bfloat16, True, False, positions_text, None),
        ]
        for (
            dtype,
            is_neox_style,
            mrope_interleaved,
            positions,
            mrope_section,
        ) in test_config:
            rope = MRotaryEmbedding(
                head_size,
                rotary_dim,
                max_pos,
                base,
                is_neox_style,
                dtype,
                mrope_section,
                mrope_interleaved,
            )
            enable_autocast = True

            with torch.no_grad(), torch.amp.autocast("cpu", enabled=enable_autocast):
                q = torch.randn(seq_len, num_heads * head_size, dtype=dtype)
                q_sgl = q.clone()
                k = torch.randn(seq_len, num_kv_heads * head_size, dtype=dtype)
                k_sgl = k.clone()

                # ref kernel
                q_ref, k_ref = rope.forward_native(
                    query=q,
                    key=k,
                    positions=positions,
                )
                # fused rope kernel
                torch.ops.sgl_kernel.multimodal_rotary_embedding_cpu(
                    positions,
                    q_sgl,
                    k_sgl,
                    rope.head_size,
                    rope.cos_sin_cache,
                    rope.mrope_section,
                    rope.mrope_interleaved,
                    is_neox_style,
                )
                atol = rtol = precision[q_ref.dtype]
                torch.testing.assert_close(q_ref, q_sgl, atol=atol, rtol=rtol)
                torch.testing.assert_close(k_ref, k_sgl, atol=atol, rtol=rtol)

    def test_deepseek_v2_rope(self):
        num_head = 16
        seq_len = 1024
        q_head_dim = 192
        qk_nope_head_dim = 128
        qk_rope_head_dim = 64
        max_pos = 256
        k_dim = 576
        rotary_dim = 64
        is_neox_style = False
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        # Create cos_sin_cache
        freqs = torch.rand(max_pos, qk_rope_head_dim // 2)
        cos = freqs.cos() * 0.7
        sin = freqs.sin() * 0.7
        cos_sin_cache = torch.cat((cos, sin), dim=-1).to(torch.bfloat16)
        positions = torch.randint(0, max_pos, (seq_len,))

        rope = DeepseekScalingRotaryEmbedding(
            qk_rope_head_dim,
            rotary_dim,
            max_pos,
            16,  # not used since cos_sin_cache is provided
            is_neox_style,
            1.0,
            torch.bfloat16,
            device="cpu",
        )
        rope.register_buffer("cos_sin_cache", cos_sin_cache)

        for dtype in [torch.bfloat16]:
            enable_autocast = True

            with torch.no_grad(), torch.amp.autocast("cpu", enabled=enable_autocast):
                q = torch.randn(seq_len, num_head, q_head_dim, dtype=dtype)
                q_clone = q.clone()
                k = torch.randn(seq_len, 1, k_dim, dtype=dtype)
                k_clone = k.clone()
                _, q_pe = q.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)
                _, q_pe_clone = q_clone.split(
                    [qk_nope_head_dim, qk_rope_head_dim], dim=-1
                )
                k_pe = k[:, :, k_dim - qk_rope_head_dim :]
                k_pe_clone = k_clone[:, :, k_dim - qk_rope_head_dim :]

                # ref kernel
                q_pe, k_pe = rope.forward_native(
                    query=q_pe,
                    key=k_pe,
                    positions=positions,
                )

                # fused rope kernel
                torch.ops.sgl_kernel.rotary_embedding_cpu(
                    positions,
                    q_pe_clone,
                    k_pe_clone,
                    rope.head_size,
                    cos_sin_cache,
                    False,
                )

                atol = rtol = precision[q_pe.dtype]
                torch.testing.assert_close(q_pe, q_pe_clone, atol=atol, rtol=rtol)
                torch.testing.assert_close(k_pe, k_pe_clone, atol=atol, rtol=rtol)

    def test_mla_rope_without_scaling(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        rope = get_rope_wrapper(
            64,
            rotary_dim=64,
            max_position=1024,
            base=10000,
            is_neox_style=False,
            rope_scaling=None,
            dtype=torch.bfloat16,
            device="cpu",
        )
        positions = torch.randint(0, 1024, (128,))
        q = torch.randn(128, 16, 64, dtype=torch.bfloat16)
        k = torch.randn(128, 1, 64, dtype=torch.bfloat16)
        expected = rope.forward_native(positions, q, k)
        actual = rope(positions, q, k)
        atol = rtol = precision[torch.bfloat16]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_origin_rope(self):
        def single_test(
            head_size: int,
            rotary_dim: int,
            max_position_embeddings: int,
            base: int,
            dims: int,
            is_neox_style: bool,
            dtype: torch.dtype,
            device: str,
            batch_size: int,
            seq_len: int,
            num_q_heads: int,
            num_kv_heads: int,
        ):
            set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
            torch.manual_seed(1234)
            rope_ref = RotaryEmbedding(
                head_size,
                rotary_dim,
                max_position_embeddings,
                base,
                is_neox_style,
                dtype,
            ).to(device)
            pos_ids = torch.arange(seq_len, device=device).repeat(batch_size)
            query = torch.randn(
                batch_size * seq_len,
                num_q_heads * head_size,
                dtype=dtype,
                device=device,
            )
            key = torch.randn(
                batch_size * seq_len,
                num_kv_heads * head_size,
                dtype=dtype,
                device=device,
            )
            if dims == 4:
                query = query.view(batch_size, seq_len, num_q_heads, head_size)
                key = key.view(batch_size, seq_len, num_kv_heads, head_size)
            query_ref, key_ref = query.clone(), key.clone()
            query_cpu, key_cpu = query.clone(), key.clone()

            query_ref_out, key_ref_out = rope_ref.forward_native(
                pos_ids, query_ref, key_ref
            )
            torch.ops.sgl_kernel.rotary_embedding_cpu(
                pos_ids,
                query_cpu,
                key_cpu,
                rope_ref.head_size,
                rope_ref.cos_sin_cache.to(query.dtype),
                rope_ref.is_neox_style,
            )
            torch.testing.assert_close(query_ref_out, query_cpu, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(key_ref_out, key_cpu, atol=1e-2, rtol=1e-2)

        test_config = [
            (64, 64, 32, 8000, True, torch.bfloat16, "cpu", 32, 32, 1, 1),
            (256, 128, 4096, 10000, True, torch.bfloat16, "cpu", 2, 512, 32, 8),
            (512, 128, 311, 10000, True, torch.bfloat16, "cpu", 3, 39, 4, 2),
            (128, 128, 2048, 10000, False, torch.bfloat16, "cpu", 2, 512, 32, 8),
            (128, 128, 2048, 10000, False, torch.bfloat16, "cpu", 2, 512, 16, 4),
            (512, 128, 311, 10000, False, torch.bfloat16, "cpu", 3, 39, 4, 2),
        ]

        for (
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            device,
            batch_size,
            seq_len,
            num_q_heads,
            num_kv_heads,
        ) in test_config:
            for dim in [2, 4]:
                single_test(
                    head_size,
                    rotary_dim,
                    max_position_embeddings,
                    base,
                    dim,
                    is_neox_style,
                    dtype,
                    device,
                    batch_size,
                    seq_len,
                    num_q_heads,
                    num_kv_heads,
                )

    def test_gemma4_scaling_factor(self):
        """A factor of 2 halves the rotation angle and preserves the unrotated pair."""
        rope = Gemma4RotaryEmbedding(
            head_size=4,
            rotary_dim=2,
            max_position_embeddings=2,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
            scaling_factor=2.0,
        )
        angles = torch.tensor([0.5, 0.0])
        expected = torch.cat((angles.cos(), angles.sin()))
        torch.testing.assert_close(rope.cos_sin_cache[1], expected)

    def test_phi3_longrope(self):
        torch.manual_seed(1234)
        head_size, rotary_dim = 128, 96
        num_q_heads, num_kv_heads = 24, 8
        orig_max, max_pos = 4096, 131072
        rope = Phi3LongRoPEScaledRotaryEmbedding(
            head_size,
            rotary_dim,
            max_pos,
            orig_max,
            10000,
            True,
            torch.bfloat16,
            [1.0 + 0.1 * i for i in range(rotary_dim // 2)],
            [2.0 + 0.1 * i for i in range(rotary_dim // 2)],
        )
        for positions in [
            torch.arange(64),
            torch.arange(orig_max - 32, orig_max + 32),
        ]:
            n = positions.numel()
            qkv = torch.randn(
                n, (num_q_heads + 2 * num_kv_heads) * head_size, dtype=torch.bfloat16
            )
            q, k, _ = qkv.split(
                [
                    num_q_heads * head_size,
                    num_kv_heads * head_size,
                    num_kv_heads * head_size,
                ],
                dim=-1,
            )
            # float32 inputs take the native path, bf16 inputs take the CPU kernel
            q_ref, k_ref = rope(positions, q.float(), k.float())
            q_out, k_out = rope(positions, q.clone(), k.clone())
            torch.testing.assert_close(q_out.float(), q_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_out.float(), k_ref, atol=2e-2, rtol=2e-2)

    def test_apply_rotary_pos_emb(self):
        torch.manual_seed(1234)

        def split_qk(lead_shape, num_heads, num_kv_heads, head_size, dtype):
            # non-contiguous q/k views sliced out of a fused qkv projection
            q_size = num_heads * head_size
            kv_size = num_kv_heads * head_size
            qkv = torch.randn(*lead_shape, q_size + 2 * kv_size).to(dtype)
            query, key, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
            return (
                query.view(*lead_shape, num_heads, head_size),
                key.view(*lead_shape, num_kv_heads, head_size),
            )

        def single_test(
            query, key, cos_shape, unsqueeze_dim, sincos_dtype, strided_cache=False
        ):
            cos_width = cos_shape[-1] * (2 if strided_cache else 1)
            sin_width = cos_shape[-1] * (3 if strided_cache else 1)
            cos = torch.rand(*cos_shape[:-1], cos_width).to(sincos_dtype)
            sin = torch.rand(*cos_shape[:-1], sin_width).to(sincos_dtype)
            if strided_cache:
                cos = cos[..., ::2]
                sin = sin[..., ::3]
            q_out_ref, k_out_ref = apply_rotary_pos_emb_native(
                query, key, cos, sin, unsqueeze_dim
            )
            q_out_eager, k_out_eager = apply_rotary_pos_emb_native_eager(
                query, key, cos, sin, unsqueeze_dim
            )
            q_out_sgl, k_out_sgl = apply_rotary_pos_emb_cpu(
                query, key, cos, sin, unsqueeze_dim
            )
            torch.testing.assert_close(q_out_ref, q_out_eager)
            torch.testing.assert_close(k_out_ref, k_out_eager)
            torch.testing.assert_close(q_out_ref, q_out_sgl, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(k_out_ref, k_out_sgl, atol=1e-2, rtol=1e-2)

        num_tokens = 1024
        num_heads = 8
        num_kv_heads = 2
        head_size = 72
        batch_size = 4
        seq_len = 64
        for dtype in [torch.bfloat16, torch.float32]:
            for sincos_dtype in [torch.float32, torch.bfloat16]:
                # 3D: [num_tokens, num_heads, head_size], unsqueeze_dim=1
                single_test(
                    torch.randn(num_tokens, num_heads, head_size).to(dtype),
                    torch.randn(num_tokens, num_heads, head_size).to(dtype),
                    (num_tokens, head_size),
                    1,
                    sincos_dtype,
                )
                # 3D with GQA, q/k split from qkv (non-contiguous)
                single_test(
                    *split_qk((num_tokens,), num_heads, num_kv_heads, head_size, dtype),
                    (num_tokens, head_size),
                    1,
                    sincos_dtype,
                )
                # 4D: [batch, num_heads, seq_len, head_size], unsqueeze_dim=1
                single_test(
                    torch.randn(batch_size, num_heads, seq_len, head_size).to(dtype),
                    torch.randn(batch_size, num_kv_heads, seq_len, head_size).to(dtype),
                    (batch_size, seq_len, head_size),
                    1,
                    sincos_dtype,
                )
                # 4D: split from qkv, transposed to [batch, num_heads, seq_len, head]
                query, key = split_qk(
                    (batch_size, seq_len), num_heads, num_kv_heads, head_size, dtype
                )
                single_test(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    (batch_size, seq_len, head_size),
                    1,
                    sincos_dtype,
                )
                # 4D: [batch, seq_len, num_heads, head_size], unsqueeze_dim=2
                single_test(
                    torch.randn(batch_size, seq_len, num_heads, head_size).to(dtype),
                    torch.randn(batch_size, seq_len, num_kv_heads, head_size).to(dtype),
                    (batch_size, seq_len, head_size),
                    2,
                    sincos_dtype,
                )
                # 4D: [batch, seq_len, num_heads, head_size], negative unsqueeze_dim=-2
                single_test(
                    torch.randn(batch_size, seq_len, num_heads, head_size).to(dtype),
                    torch.randn(batch_size, seq_len, num_kv_heads, head_size).to(dtype),
                    (batch_size, seq_len, head_size),
                    -2,
                    sincos_dtype,
                )
                # q/k and cos/sin all have a non-unit stride in the feature dimension
                single_test(
                    torch.randn(batch_size, seq_len, num_heads, 2 * head_size).to(
                        dtype
                    )[..., ::2],
                    torch.randn(batch_size, seq_len, num_kv_heads, 2 * head_size).to(
                        dtype
                    )[..., ::2],
                    (batch_size, seq_len, head_size),
                    2,
                    sincos_dtype,
                    strided_cache=True,
                )
                single_test(
                    torch.randn(batch_size, seq_len, num_heads, head_size).to(dtype),
                    torch.randn(batch_size, seq_len, num_kv_heads, 2 * head_size).to(
                        dtype
                    )[..., ::2],
                    (batch_size, seq_len, head_size),
                    2,
                    sincos_dtype,
                    strided_cache=True,
                )
                single_test(
                    torch.randn(num_heads, seq_len, head_size).to(dtype),
                    torch.randn(num_kv_heads, seq_len, head_size).to(dtype),
                    (seq_len, head_size),
                    0,
                    sincos_dtype,
                )
                single_test(
                    torch.randn(2, 3, num_heads, 5, head_size)
                    .to(dtype)
                    .transpose(0, 1),
                    torch.randn(2, 3, num_kv_heads, 5, head_size)
                    .to(dtype)
                    .transpose(0, 1),
                    (3, 2, 5, head_size),
                    2,
                    sincos_dtype,
                    strided_cache=True,
                )

    def test_apply_multidimensional_rope(self):
        """Test apply_multidimensional_rope_cpu against the native Python reference."""

        def _rotate_half(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        def _apply_rotary(x, cos, sin):
            return (x * cos) + (_rotate_half(x) * sin)

        def _apply_multidimensional_rope_ref(x, cos, sin):
            ndim = 2
            chunk_size = x.shape[-1] // ndim
            cos_3d = cos.unsqueeze(1)
            sin_3d = sin.unsqueeze(1)
            x_parts = x.split(chunk_size, dim=-1)
            cos_parts = cos_3d.split(chunk_size, dim=-1)
            sin_parts = sin_3d.split(chunk_size, dim=-1)
            y_parts = [
                _apply_rotary(x_parts[k], cos_parts[k], sin_parts[k])
                for k in range(ndim)
            ]
            return torch.cat(y_parts, dim=-1)

        test_configs = [
            # (num_tokens, num_heads, head_dim, dtype, sincos_dtype)
            (4, 8, 64, torch.bfloat16, torch.bfloat16),
            (32, 16, 128, torch.bfloat16, torch.bfloat16),
            (128, 4, 256, torch.bfloat16, torch.bfloat16),
            (1, 1, 32, torch.bfloat16, torch.float32),
            (32, 16, 128, torch.bfloat16, torch.float32),
            (2520, 12, 64, torch.bfloat16, torch.bfloat16),
            (2520, 12, 64, torch.bfloat16, torch.float32),
            # head_dim 160 -> 40 elements per rotary half, so the 32-wide
            # vector loop runs once and leaves an 8-element scalar tail
            (17, 3, 160, torch.bfloat16, torch.bfloat16),
            (17, 3, 160, torch.float16, torch.float32),
            (32, 16, 128, torch.float16, torch.float16),
        ]

        for num_tokens, num_heads, head_dim, dtype, sincos_dtype in test_configs:
            with self.subTest(
                num_tokens=num_tokens,
                num_heads=num_heads,
                head_dim=head_dim,
                dtype=dtype,
                sincos_dtype=sincos_dtype,
            ):
                torch.manual_seed(42)
                query = torch.randn(
                    num_tokens, num_heads, head_dim, dtype=dtype, device="cpu"
                )
                key = torch.randn(
                    num_tokens, num_heads, head_dim, dtype=dtype, device="cpu"
                )
                cos = torch.randn(
                    num_tokens, head_dim, dtype=sincos_dtype, device="cpu"
                )
                sin = torch.randn(
                    num_tokens, head_dim, dtype=sincos_dtype, device="cpu"
                )

                q_expected = _apply_multidimensional_rope_ref(
                    query.float(), cos.float(), sin.float()
                ).to(dtype)
                k_expected = _apply_multidimensional_rope_ref(
                    key.float(), cos.float(), sin.float()
                ).to(dtype)

                torch.ops.sgl_kernel.apply_multidimensional_rope_cpu(
                    query, key, cos, sin
                )
                atol = rtol = precision[dtype]
                torch.testing.assert_close(query, q_expected, atol=atol, rtol=rtol)
                torch.testing.assert_close(key, k_expected, atol=atol, rtol=rtol)

    def test_apply_rotary_emb_cpu(self):
        def _ref(x, freqs_real, positions, inverse):
            rope_dim = x.shape[-1]
            f = freqs_real[positions.long()].view(x.shape[0], rope_dim // 2, 2)
            if x.ndim == 3:
                f = f.unsqueeze(1)
            c, s = f[..., 0], (-f[..., 1] if inverse else f[..., 1])
            x_pair = x.float().view(*x.shape[:-1], rope_dim // 2, 2)
            o0 = x_pair[..., 0] * c - x_pair[..., 1] * s
            o1 = x_pair[..., 1] * c + x_pair[..., 0] * s
            return torch.stack([o0, o1], dim=-1).flatten(-2).to(x.dtype)

        test_config = [
            (5, 4, 2, 64, 64, torch.bfloat16, torch.int32, False, False),
            (5, 4, 2, 64, 64, torch.bfloat16, torch.int64, True, False),
            (5, 4, 2, 64, 64, torch.float16, torch.int32, False, False),
            (5, 4, 2, 64, 64, torch.float16, torch.int64, True, False),
            # DSV4.1 main path: k=None and non-contiguous trailing slice [..., -64:]
            (32, 16, 0, 64, 256, torch.bfloat16, torch.int32, False, True),
            (32, 16, 0, 64, 256, torch.bfloat16, torch.int64, True, True),
            # Scalar tail coverage (40 = 32 SIMD + 8 scalar)
            (17, 3, 2, 40, 128, torch.bfloat16, torch.int32, False, False),
            (17, 3, 2, 40, 128, torch.float16, torch.int64, True, False),
            (16, None, 1, 64, 128, torch.bfloat16, torch.int32, False, False),
            (16, None, 0, 64, 128, torch.bfloat16, torch.int64, True, False),
        ]

        for (
            batch_size,
            num_q_heads,
            num_kv_heads,
            rope_dim,
            max_seq,
            dtype,
            pos_dtype,
            inverse,
            non_contiguous,
        ) in test_config:
            with self.subTest(
                batch_size=batch_size,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                rope_dim=rope_dim,
                dtype=dtype,
                pos_dtype=pos_dtype,
                inverse=inverse,
                non_contiguous=non_contiguous,
            ):
                torch.manual_seed(42)
                angles = torch.randn(max_seq, rope_dim // 2, dtype=torch.float32)
                freqs_real = (
                    torch.stack([angles.cos(), angles.sin()], dim=-1)
                    .flatten(-2)
                    .contiguous()
                )
                positions = torch.randint(0, max_seq, (batch_size,), dtype=pos_dtype)

                if num_q_heads is None:
                    q = torch.randn(batch_size, rope_dim, dtype=dtype)
                    k = (
                        torch.randn(batch_size, rope_dim, dtype=dtype)
                        if num_kv_heads
                        else None
                    )
                elif non_contiguous:
                    q_full = torch.randn(
                        batch_size, num_q_heads, rope_dim + 448, dtype=dtype
                    )
                    q = q_full[..., -rope_dim:]
                    k = (
                        torch.randn(
                            batch_size, num_kv_heads, rope_dim + 448, dtype=dtype
                        )[..., -rope_dim:]
                        if num_kv_heads
                        else None
                    )
                else:
                    q = torch.randn(batch_size, num_q_heads, rope_dim, dtype=dtype)
                    k = (
                        torch.randn(batch_size, num_kv_heads, rope_dim, dtype=dtype)
                        if num_kv_heads
                        else None
                    )

                q_ref = _ref(q, freqs_real, positions, inverse)
                k_ref = (
                    _ref(k, freqs_real, positions, inverse) if k is not None else None
                )
                torch.ops.sgl_kernel.apply_rotary_emb_cpu(
                    q, k, freqs_real, positions, inverse
                )
                atol = rtol = precision[dtype]
                torch.testing.assert_close(q, q_ref, atol=atol, rtol=rtol)
                if k is not None:
                    torch.testing.assert_close(k, k_ref, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
