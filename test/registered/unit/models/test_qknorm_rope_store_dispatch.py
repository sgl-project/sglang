"""CPU-runnable dispatch and torch.compile/FakeTensor tests for fused QKNorm+RoPE+KV store."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.kernels.ops.attention import qknorm_rope_store as qrs
from sglang.srt.layers import radix_attention as ra_mod
from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.srt.layers.rotary_embedding import base as rope_base_mod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _make_fake_pool(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    *,
    use_hnd: bool = False,
    kv_cache_layout: str = "nhd",
):
    layer_kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
    router = SimpleNamespace(
        sub_pool=lambda _name: None,
        read=lambda _layer_id: layer_kv,
    )
    return SimpleNamespace(
        dtype=k_buf.dtype,
        use_hnd=use_hnd,
        kv_cache_layout=kv_cache_layout,
        layer_router=router,
    )


def _run_bf16_dispatch_case(
    *,
    q_dtype: torch.dtype,
    kv_shape: tuple[int, ...],
    kv_dtype: torch.dtype,
    use_hnd: bool = False,
    kv_cache_layout: str = "nhd",
    force_enable_gate: bool = False,
):
    T, nq, nk, D = 8, 8, 4, 128
    recorded_save_kv = []
    with FakeTensorMode(), patch.object(rope_base_mod, "_is_cuda", True):
        with torch.device("cuda"):
            rope = RotaryEmbedding(D, D, 1024, 1000000, True, torch.float32)
            qn = RMSNorm(D, eps=1e-6)
            kn = RMSNorm(D, eps=1e-6)
        qn.weight = torch.nn.Parameter(torch.empty(D, device="cuda", dtype=q_dtype))
        kn.weight = torch.nn.Parameter(torch.empty(D, device="cuda", dtype=q_dtype))
        attn = RadixAttention(
            nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
        )
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=q_dtype)
        q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        pos = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        k_buf = torch.empty(kv_shape, device="cuda", dtype=kv_dtype)
        v_buf = torch.empty(kv_shape, device="cuda", dtype=kv_dtype)

        pool = _make_fake_pool(
            k_buf, v_buf, use_hnd=use_hnd, kv_cache_layout=kv_cache_layout
        )

        class DummyBackend:
            def __init__(self, kv_pool):
                self.token_to_kv_pool = kv_pool

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                recorded_save_kv.append(save_kv_cache)
                return torch.empty(T, nq * D, device=q_in.device, dtype=q_in.dtype)

        backend = DummyBackend(pool)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, out_cache_loc=loc)

        enable_patch = (
            patch.object(fskb, "enable_fused_set_kv_buffer", return_value=True)
            if force_enable_gate
            else patch.object(fskb, "_is_cuda", True)
        )
        with (
            enable_patch,
            patch.object(fskb, "_is_hip", False),
            patch.object(
                fskb,
                "get_parallel",
                return_value=SimpleNamespace(dcp_enabled=False),
            ),
            patch.object(fskb, "is_cp_active", return_value=False),
            patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
            patch.object(fskb, "get_kv_layers", return_value=pool.layer_router),
            patch.object(ra_mod, "get_attn_backend", return_value=backend),
            patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
            patch.object(
                qrs, "apply_qknorm_rope_inplace_with_kvcache", return_value=None
            ) as m_fused,
            patch.object(
                qrs, "apply_qknorm_rope_inplace", return_value=None
            ) as m_nostore,
        ):
            attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    return m_fused.call_count, m_nostore.call_count, recorded_save_kv


def test_bf16_hnd_4d_kv_falls_back_to_two_in_one():
    """4D HND BF16 KV cache must not enter 3-in-1 store and must keep save_kv_cache=True."""
    # Realistic HND pool with use_hnd=True and kv_cache_layout="hnd".
    fused_cnt, nostore_cnt, save_flags = _run_bf16_dispatch_case(
        q_dtype=torch.bfloat16,
        kv_shape=(20, 4, 64, 128),
        kv_dtype=torch.bfloat16,
        use_hnd=True,
        kv_cache_layout="hnd",
    )
    assert (fused_cnt, nostore_cnt, save_flags) == (0, 1, [True])

    # Even if enable_fused_set_kv_buffer is bypassed or pool omits HND flags (including page_size=1),
    # raw 4D buffer validation must still reject before flattening.
    for kv_shape in ((20, 4, 64, 128), (20, 4, 1, 128)):
        fused_cnt, nostore_cnt, save_flags = _run_bf16_dispatch_case(
            q_dtype=torch.bfloat16,
            kv_shape=kv_shape,
            kv_dtype=torch.bfloat16,
            use_hnd=False,
            kv_cache_layout="nhd",
            force_enable_gate=True,
        )
        assert (fused_cnt, nostore_cnt, save_flags) == (0, 1, [True])


def test_fp16_qkv_with_bf16_kv_falls_back_to_two_in_one():
    """FP16 Q/K/V with a BF16 NHD KV pool must fall back to 2-in-1 with save_kv_cache=True."""
    fused_cnt, nostore_cnt, save_flags = _run_bf16_dispatch_case(
        q_dtype=torch.float16,
        kv_shape=(64, 4, 128),
        kv_dtype=torch.bfloat16,
        use_hnd=False,
        kv_cache_layout="nhd",
    )
    assert (fused_cnt, nostore_cnt, save_flags) == (0, 1, [True])


def test_standard_bf16_nhd_3d_kv_uses_three_in_one():
    """Standard 3D NHD BF16 KV cache must take 3-in-1 fused store and clear save_kv_cache."""
    fused_cnt, nostore_cnt, save_flags = _run_bf16_dispatch_case(
        q_dtype=torch.bfloat16,
        kv_shape=(64, 4, 128),
        kv_dtype=torch.bfloat16,
        use_hnd=False,
        kv_cache_layout="nhd",
    )
    assert (fused_cnt, nostore_cnt, save_flags) == (1, 0, [False])


@pytest.mark.parametrize("quantize_q", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_op_fake_tensor_and_torch_compile(quantize_q: bool, dtype: torch.dtype):
    """apply_qknorm_rope_with_fp8_kvcache must return a valid Tensor under FakeTensorMode and torch.compile."""
    T, nq, nk, D = 8, 8, 2, 128

    def fn(q, k, v, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs):
        out = qrs.apply_qknorm_rope_with_fp8_kvcache(
            q,
            k,
            v,
            qw,
            kw,
            kc,
            vc,
            cos_sin,
            pos,
            loc,
            ks,
            vs,
            eps=1e-6,
            is_neox=True,
            head_dim=D,
            quantize_q=quantize_q,
        )
        return out.view(T, nq, D)

    expected_dtype = torch.float8_e4m3fn if quantize_q else dtype

    with FakeTensorMode():
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=dtype)
        q2d, k2d, v2d = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        q = q2d.view(T, nq, D)
        k = k2d.view(T, nk, D)
        qw = torch.empty(D, device="cuda", dtype=dtype)
        kw = torch.empty(D, device="cuda", dtype=dtype)
        kc = torch.empty(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn)
        vc = torch.empty_like(kc)
        cos_sin = torch.empty(1024, D, device="cuda", dtype=torch.float32)
        pos = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        ks = torch.empty(1, device="cuda", dtype=torch.float32)
        vs = torch.empty(1, device="cuda", dtype=torch.float32)

        # Direct FakeTensorMode call
        out_fake = fn(q, k, v2d, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs)
        assert isinstance(out_fake, torch.Tensor)
        assert out_fake.shape == (T, nq, D)
        assert out_fake.dtype == expected_dtype
        assert out_fake.device == q.device

        # Fullgraph torch.compile trace + eager execution under FakeTensorMode
        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        out_compiled = compiled(q, k, v2d, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs)
        assert isinstance(out_compiled, torch.Tensor)
        assert out_compiled.shape == (T, nq, D)
        assert out_compiled.dtype == expected_dtype
        assert out_compiled.device == q.device


@pytest.mark.parametrize("quantize_q", [True, False])
def test_radix_attention_fp8_path_under_fake_tensor_mode(quantize_q: bool):
    """End-to-end RadixAttention FP8 path must receive a non-None Tensor under FakeTensorMode."""
    from sglang.srt.layers.attention.trtllm_mha_backend import FusedKVWriteTarget

    T, nq, nk, D = 8, 8, 2, 128
    recorded = []
    with (
        FakeTensorMode(),
        torch.no_grad(),
        patch.object(rope_base_mod, "_is_cuda", True),
    ):
        with torch.device("cuda"):
            rope = RotaryEmbedding(D, D, 1024, 1000000, True, torch.float32)
            qn = RMSNorm(D, eps=1e-6)
            kn = RMSNorm(D, eps=1e-6)
        qn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        kn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        attn = RadixAttention(
            nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
        )
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
        q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        pos = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        kc = torch.empty(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn)
        vc = torch.empty_like(kc)
        ks = torch.empty(1, device="cuda", dtype=torch.float32)
        vs = torch.empty(1, device="cuda", dtype=torch.float32)

        class DummyFP8Backend:
            def fused_kv_write_target(
                self, layer, forward_batch, *, allow_extend=False
            ):
                return FusedKVWriteTarget(
                    k_cache=kc,
                    v_cache=vc,
                    cache_loc=loc,
                    k_scale=ks,
                    v_scale=vs,
                    quantize_q=quantize_q,
                )

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                assert isinstance(q_in, torch.Tensor)
                recorded.append((save_kv_cache, q_in.shape, q_in.dtype))
                return torch.empty(T, nq * D, device=q_in.device, dtype=torch.bfloat16)

        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, out_cache_loc=loc)
        with (
            patch.object(fskb, "enable_fused_set_kv_buffer", return_value=False),
            patch.object(ra_mod, "get_attn_backend", return_value=DummyFP8Backend()),
            patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
        ):
            out = attn(q, k, v, fb, save_kv_cache=True, positions=pos)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (T, nq * D)

    expected_dtype = torch.float8_e4m3fn if quantize_q else torch.bfloat16
    assert recorded == [(False, (T, nq * D), expected_dtype)]


def test_hooks_backend_deterministic_and_layout_guards_bypass_fusion():
    """Module/global hooks, custom fused_op backend, deterministic/batch-invariant
    modes, broadcast/unaligned Q/K, and non-contiguous positions must fall back cleanly."""
    from sglang.kernels import KernelBackend, select_kernel
    from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
    from sglang.srt.layers import qk_norm as qk_norm_mod
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
    from sglang.srt.runtime_context import get_context

    # 1. Kernel registry entries must all resolve cleanly.
    for fn_name in (
        "apply_qknorm_rope_inplace",
        "apply_qknorm_rope_inplace_with_kvcache",
        "apply_qknorm_rope_with_fp8_kvcache",
    ):
        spec = select_kernel(f"attention.{fn_name}", backend=KernelBackend.JIT)
        assert spec.load() is getattr(qrs, fn_name)

    T, nq, nk, D = 4, 8, 4, 128
    cg_cfg = CudaGraphConfig()
    with (
        get_context().override_server_args(cuda_graph_config=cg_cfg),
        FakeTensorMode(),
        patch.object(rope_base_mod, "_is_cuda", True),
    ):
        with torch.device("cuda"):
            rope = RotaryEmbedding(D, D, 1024, 1000000, True, torch.float32)
            qn = RMSNorm(D, eps=1e-6)
            kn = RMSNorm(D, eps=1e-6)
        qn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16)
        )
        kn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16)
        )
        attn = RadixAttention(
            nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
        )
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
        q_base, k_base, v_base = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        pos_base = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        k_buf = torch.empty((64, nk, D), device="cuda", dtype=torch.bfloat16)
        v_buf = torch.empty((64, nk, D), device="cuda", dtype=torch.bfloat16)
        pool = _make_fake_pool(k_buf, v_buf)

        class DummyBackend:
            def __init__(self):
                self.token_to_kv_pool = pool

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                return torch.empty(T, nq * D, device=q_in.device, dtype=q_in.dtype)

        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, out_cache_loc=loc)

        def _invoke(q_in=None, k_in=None, v_in=None, pos_in=None):
            q_arg = q_base if q_in is None else q_in
            k_arg = k_base if k_in is None else k_in
            v_arg = v_base if v_in is None else v_in
            p_arg = pos_base if pos_in is None else pos_in
            qn.forward_cuda = lambda x, *a, **kw: x
            kn.forward_cuda = lambda x, *a, **kw: x
            qn._forward_method = qn.forward_cuda
            kn._forward_method = kn.forward_cuda
            with (
                patch.object(fskb, "_is_cuda", True),
                patch.object(fskb, "_is_hip", False),
                patch.object(
                    fskb,
                    "get_parallel",
                    return_value=SimpleNamespace(dcp_enabled=False),
                ),
                patch.object(fskb, "is_cp_active", return_value=False),
                patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
                patch.object(fskb, "get_kv_layers", return_value=pool.layer_router),
                patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
                patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
                patch.object(
                    rope,
                    "forward_cuda",
                    side_effect=lambda positions, query, key, **kw: (query, key),
                ) as m_rope,
                # A host without CUDA resolves the op to forward_native, which rejects
                # the fused KV-store argument: pin dispatch to the stubbed CUDA path.
                patch.object(rope, "_forward_method", m_rope),
                patch.object(
                    qrs, "apply_qknorm_rope_inplace_with_kvcache", return_value=None
                ) as m_fused,
                patch.object(
                    qrs, "apply_qknorm_rope_inplace", return_value=None
                ) as m_nostore,
                patch.object(
                    qk_norm_mod,
                    "fused_inplace_qknorm",
                    return_value=None,
                ),
                patch.object(
                    qk_norm_mod,
                    "apply_qk_norm",
                    wraps=qk_norm_mod.apply_qk_norm,
                ) as m_fallback_norm,
            ):
                attn(q_arg, k_arg, v_arg, fb, save_kv_cache=True, positions=p_arg)
            return (
                m_fused.call_count,
                m_nostore.call_count,
                m_fallback_norm.call_count,
            )

        # Baseline fuses into 3-in-1.
        assert _invoke() == (1, 0, 0)

        # 2. Module-local forward/pre-hooks on q_norm, k_norm, and rotary_emb must bypass fusion and fire.
        for target_mod in (qn, kn, rope):
            hits = {"pre": 0, "post": 0}
            h1 = target_mod.register_forward_pre_hook(
                lambda _m, inp: hits.__setitem__("pre", hits["pre"] + 1) or inp
            )
            h2 = target_mod.register_forward_hook(
                lambda _m, _inp, out: hits.__setitem__("post", hits["post"] + 1) or out
            )
            try:
                assert _invoke() == (0, 0, 1)
                assert hits == {"pre": 1, "post": 1}
            finally:
                h1.remove()
                h2.remove()
            assert _invoke() == (1, 0, 0)

        # 3. Global PyTorch forward hook must also bypass fusion and fire on all 3 modules.
        ghits = []
        gh = torch.nn.modules.module.register_module_forward_hook(
            lambda m, _i, o: (
                ghits.append(m) if m in (qn, kn, rope) else None,
                o,
            )[1]
        )
        try:
            assert _invoke() == (0, 0, 1)
            assert ghits == [qn, kn, rope]
        finally:
            gh.remove()
        assert _invoke() == (1, 0, 0)

        # 4. Custom fused_op backend and batch-invariant mode must bypass fusion.
        old_backend = get_fused_op_backend()
        try:
            set_fused_op_backend(KernelBackend.TORCH)
            assert _invoke() == (0, 0, 1)
        finally:
            set_fused_op_backend(old_backend)

        with patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            assert _invoke() == (0, 0, 1)

        with get_context().override_server_args(
            cuda_graph_config=cg_cfg, enable_deterministic_inference=True
        ):
            assert _invoke() == (0, 0, 1)

        with get_context().override_server_args(
            cuda_graph_config=cg_cfg, rl_on_policy_target="fsdp"
        ):
            assert _invoke() == (0, 0, 1)

        # 5. Broadcast/overlapping Q, unaligned Q slice, and strided positions must fall back cleanly.
        q_bcast = torch.empty(1, nq * D, device="cuda", dtype=torch.bfloat16).expand(
            T, -1
        )
        assert _invoke(q_in=q_bcast) == (0, 0, 1)

        raw_unaligned = torch.empty(
            T * nq * D + 1, device="cuda", dtype=torch.bfloat16
        )[1:].view(T, nq * D)
        assert _invoke(q_in=raw_unaligned) == (0, 0, 1)

        pos_strided = torch.empty(T * 2, device="cuda", dtype=torch.int64)[::2]
        assert _invoke(pos_in=pos_strided) == (0, 0, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
