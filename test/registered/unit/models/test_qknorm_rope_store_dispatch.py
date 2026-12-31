"""Invariants for fused QKNorm+RoPE+KV store: FakeTensor/torch.compile return contract,
BF16 HND/mixed-dtype fallback, and runtime hook/deterministic guards."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.kernels import KernelBackend, select_kernel
from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.ops.attention import qknorm_rope_store as qrs
from sglang.srt.layers import radix_attention as ra_mod
from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
from sglang.srt.layers.attention.trtllm_mha_backend import FusedKVWriteTarget
from sglang.srt.layers.cp import utils as cp_utils
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.srt.layers.rotary_embedding import base as rope_base_mod
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("quantize_q", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_op_fake_tensor_and_torch_compile(quantize_q: bool, dtype: torch.dtype):
    """apply_qknorm_rope_with_fp8_kvcache must return a valid Tensor under FakeTensorMode and torch.compile."""
    T, nq, nk, D = 8, 8, 2, 128

    def fn(q, k, v, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs):
        return qrs.apply_qknorm_rope_with_fp8_kvcache(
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
        ).view(T, nq, D)

    expected_dtype = torch.float8_e4m3fn if quantize_q else dtype
    with FakeTensorMode():
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=dtype)
        q2d, k2d, v2d = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        args = (
            q2d.view(T, nq, D),
            k2d.view(T, nk, D),
            v2d,
            torch.empty(D, device="cuda", dtype=dtype),
            torch.empty(D, device="cuda", dtype=dtype),
            torch.empty(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty(1024, D, device="cuda", dtype=torch.float32),
            torch.empty(T, device="cuda", dtype=torch.int64),
            torch.empty(T, device="cuda", dtype=torch.int64),
            torch.empty(1, device="cuda", dtype=torch.float32),
            torch.empty(1, device="cuda", dtype=torch.float32),
        )
        for out in (
            fn(*args),
            torch.compile(fn, fullgraph=True, backend="eager")(*args),
        ):
            assert isinstance(out, torch.Tensor)
            assert out.shape == (T, nq, D) and out.dtype == expected_dtype


@pytest.mark.parametrize("quantize_q", [True, False])
def test_radix_attention_fp8_path_under_fake_tensor_mode(quantize_q: bool):
    """End-to-end RadixAttention FP8 path returns a non-None Tensor and clears save_kv_cache."""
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
            token_to_kv_pool = SimpleNamespace(dtype=torch.float8_e4m3fn)

            def fused_kv_write_target(
                self, layer, forward_batch, *, allow_extend=False, cp_active=None
            ):
                return FusedKVWriteTarget(kc, vc, loc, ks, vs, quantize_q=quantize_q)

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                recorded.append((save_kv_cache, q_in.shape, q_in.dtype))
                return torch.empty(T, nq * D, device=q_in.device, dtype=torch.bfloat16)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, out_cache_loc=loc, dcp_kv_mask=None
        )
        with (
            patch.object(fskb, "enable_fused_set_kv_buffer", return_value=False),
            patch.object(ra_mod, "get_attn_backend", return_value=DummyFP8Backend()),
            patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
        ):
            out = attn(q, k, v, fb, save_kv_cache=True, positions=pos)
        assert isinstance(out, torch.Tensor) and out.shape == (T, nq * D)

    expected_dtype = torch.float8_e4m3fn if quantize_q else torch.bfloat16
    assert recorded == [(False, (T, nq * D), expected_dtype)]


@pytest.mark.parametrize(
    "q_dtype, kv_shape, use_hnd, kv_cache_layout, expect_save_kv",
    [
        (torch.bfloat16, (20, 4, 64, 128), True, "hnd", True),
        (torch.float16, (64, 4, 128), False, "nhd", True),
        (torch.bfloat16, (64, 4, 128), False, "nhd", False),
    ],
)
def test_bf16_hnd_and_mixed_dtype_fallback(
    q_dtype: torch.dtype,
    kv_shape: tuple[int, ...],
    use_hnd: bool,
    kv_cache_layout: str,
    expect_save_kv: bool,
):
    """4D HND and mixed FP16/BF16 pools keep save_kv_cache=True; 3D NHD BF16 clears it."""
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
        k_buf = torch.empty(kv_shape, device="cuda", dtype=torch.bfloat16)
        v_buf = torch.empty_like(k_buf)
        layer_kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
        router = SimpleNamespace(
            sub_pool=lambda _name: None, read=lambda _layer_id: layer_kv
        )
        pool = SimpleNamespace(
            dtype=torch.bfloat16,
            use_hnd=use_hnd,
            kv_cache_layout=kv_cache_layout,
            layer_router=router,
        )

        class DummyBackend:
            token_to_kv_pool = pool

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                recorded_save_kv.append(save_kv_cache)
                return torch.empty(T, nq * D, device=q_in.device, dtype=q_in.dtype)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, out_cache_loc=loc, dcp_kv_mask=None
        )
        with (
            patch.object(fskb, "_is_cuda", True),
            patch.object(fskb, "_is_hip", False),
            patch.object(
                fskb, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(fskb, "is_cp_active", return_value=False),
            patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
            patch.object(fskb, "get_kv_layers", return_value=router),
            patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
            patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
            patch.object(
                qrs, "apply_qknorm_rope_inplace_with_kvcache", return_value=None
            ),
            patch.object(qrs, "apply_qknorm_rope_inplace", return_value=None),
        ):
            attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    assert recorded_save_kv == [expect_save_kv]


@pytest.mark.parametrize(
    "fa_skip, sharded, cp_active, pool_dtype, has_fp8_writer",
    [
        (True, False, False, torch.bfloat16, True),
        (False, True, False, torch.bfloat16, True),
        (False, False, True, torch.bfloat16, True),
        (False, False, False, torch.float8_e4m3fn, False),
    ],
)
def test_fa_skip_kv_shard_and_cp_skip_fused_store(
    fa_skip: bool,
    sharded: bool,
    cp_active: bool,
    pool_dtype: torch.dtype,
    has_fp8_writer: bool,
):
    """fa_skip_kv_cache, _kv_shard_pool, active CP, and non-BF16 FA3 pools skip fused store cleanly."""
    T, nq, nk, D = 8, 8, 4, 128
    recorded_save_kv = []
    store_calls = 0
    no_store_calls = 0
    cp_calls = 0
    fp8_probe_calls = 0
    pad_probe_calls = 0

    def _cp_probe(_fb):
        nonlocal cp_calls
        cp_calls += 1
        return cp_active

    def _pad_probe(*_args, **_kwargs):
        nonlocal pad_probe_calls
        pad_probe_calls += 1
        return None

    def _fused_store(*_args, **_kwargs):
        nonlocal store_calls
        store_calls += 1

    def _no_store(*_args, **_kwargs):
        nonlocal no_store_calls
        no_store_calls += 1

    with FakeTensorMode(), patch.object(rope_base_mod, "_is_cuda", True):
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
        q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        pos = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        k_buf = torch.empty((64, nk, D), device="cuda", dtype=pool_dtype)
        v_buf = torch.empty_like(k_buf)
        layer_kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
        router = SimpleNamespace(
            sub_pool=lambda _name: None, read=lambda _layer_id: layer_kv
        )
        pool = SimpleNamespace(
            dtype=pool_dtype,
            use_hnd=False,
            kv_cache_layout="nhd",
            layer_router=router,
        )

        class DummyBackend:
            token_to_kv_pool = pool
            fa_skip_kv_cache = fa_skip
            _kv_shard_pool = object() if sharded else None

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                recorded_save_kv.append(save_kv_cache)
                return torch.empty(T, nq * D, device=q_in.device, dtype=q_in.dtype)

        if has_fp8_writer:

            def _fp8_target(self, *_args, **_kwargs):
                nonlocal fp8_probe_calls
                fp8_probe_calls += 1
                return None

            DummyBackend.fused_kv_write_target = _fp8_target

        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, out_cache_loc=loc, dcp_kv_mask=None
        )
        with (
            patch.object(fskb, "_is_cuda", True),
            patch.object(fskb, "_is_hip", False),
            patch.object(
                fskb, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(cp_utils, "is_cp_active", side_effect=_cp_probe),
            patch.object(fskb, "is_cp_active", side_effect=_cp_probe),
            patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
            patch.object(fskb, "get_kv_layers", return_value=router),
            patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
            patch.object(ra_mod, "padded_extend_real_tokens", side_effect=_pad_probe),
            patch.object(
                qrs, "apply_qknorm_rope_inplace_with_kvcache", side_effect=_fused_store
            ),
            patch.object(qrs, "apply_qknorm_rope_inplace", side_effect=_no_store),
        ):
            attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    assert recorded_save_kv == [True]
    assert store_calls == 0
    assert no_store_calls == 1
    assert fp8_probe_calls == 0
    if not has_fp8_writer:
        assert cp_calls == 0
    else:
        assert cp_calls <= 1
    if cp_active:
        # Eager attention runs one padding check below; the FP8 probe adds none.
        assert pad_probe_calls == 1


def test_torch_compile_and_deterministic_eager_fallbacks():
    """torch.compile leaves KV write to backend; deterministic eager keeps CUDA RoPE's fused BF16 KV store."""
    T, nq, nk, D = 4, 4, 2, 64
    cg_cfg = CudaGraphConfig()
    recorded_save_kv = []
    rope_fused_args = []

    with (
        FakeTensorMode(),
        torch.no_grad(),
        get_context().override_server_args(cuda_graph_config=cg_cfg),
        patch.object(rope_base_mod, "_is_cuda", True),
    ):
        with torch.device("cuda"):
            rope = RotaryEmbedding(D, D, 128, 1000000, True, torch.float32)
            qn = RMSNorm(D, eps=1e-6)
            kn = RMSNorm(D, eps=1e-6)
        qn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        kn.weight = torch.nn.Parameter(
            torch.empty(D, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        qn._forward_method = qn.forward_native
        kn._forward_method = kn.forward_native
        rope._forward_method = rope.forward_cuda
        assert rope.can_fuse_kv_store(D)

        attn = RadixAttention(
            nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
        )
        qkv = torch.empty(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
        q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
        pos = torch.empty(T, device="cuda", dtype=torch.int64)
        loc = torch.empty(T, device="cuda", dtype=torch.int64)
        k_buf = torch.empty((32, nk, D), device="cuda", dtype=torch.bfloat16)
        v_buf = torch.empty_like(k_buf)
        layer_kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
        router = SimpleNamespace(
            sub_pool=lambda _name: None, read=lambda _layer_id: layer_kv
        )
        pool = SimpleNamespace(
            dtype=torch.bfloat16,
            use_hnd=False,
            kv_cache_layout="nhd",
            layer_router=router,
        )

        class DummyBackend:
            token_to_kv_pool = pool

            def forward(
                self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw
            ):
                recorded_save_kv.append((save_kv_cache, q_in.shape, k_in.shape))
                return torch.empty(T, nq * D, device=q_in.device, dtype=q_in.dtype)

        def _fake_rope_inplace(
            *, positions, q, k, cos_sin_cache, is_neox, fused_args=None, q_out=None
        ):
            rope_fused_args.append(fused_args)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=loc,
            dcp_kv_mask=None,
        )
        with (
            patch.object(fskb, "_is_cuda", True),
            patch.object(fskb, "_is_hip", False),
            patch.object(
                fskb, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
            ),
            patch.object(fskb, "is_cp_active", return_value=False),
            patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
            patch.object(fskb, "get_kv_layers", return_value=router),
            patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
            patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
            patch.object(
                rope_base_mod,
                "apply_rope_with_cos_sin_cache_inplace",
                side_effect=_fake_rope_inplace,
                create=True,
            ),
        ):
            # 1) Deterministic eager mode on CUDA: keeps CUDA RoPE's fused BF16 KV store (save_kv_cache=False),
            # unless index dtypes differ (int32 cache_loc vs int64 positions) or RoPE has an output hook.
            with get_context().override_server_args(
                cuda_graph_config=cg_cfg, enable_deterministic_inference=True
            ):
                out_det = attn(q, k, v, fb, save_kv_cache=True, positions=pos)

                fb_i32 = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    out_cache_loc=torch.empty(T, device="cuda", dtype=torch.int32),
                    dcp_kv_mask=None,
                )
                attn(q, k, v, fb_i32, save_kv_cache=True, positions=pos)

                h = rope.register_forward_hook(lambda _m, _i, o: o)
                try:
                    attn(q, k, v, fb, save_kv_cache=True, positions=pos)
                finally:
                    h.remove()

            # Verify enter_torch_compile immediately flips can_fuse_kv_store off even on CUDA tensors.
            rope.enter_torch_compile(num_tokens=T)
            assert rope._forward_method == rope.forward_native
            assert not rope.can_fuse_kv_store(D)

    assert out_det.shape == (T, nq * D)
    assert [a is not None for a in rope_fused_args] == [True, False, False]

    # 2) torch.compile mode end-to-end: forward_native runs without fused_set_kv_buffer_arg (save_kv_cache=True).
    with patch.object(rope_base_mod, "_is_cuda", True):
        rope_tc = RotaryEmbedding(D, D, 128, 1000000, True, torch.bfloat16)
    qn_tc = RMSNorm(D, eps=1e-6).to(torch.bfloat16)
    kn_tc = RMSNorm(D, eps=1e-6).to(torch.bfloat16)
    rope_tc.enter_torch_compile(num_tokens=T)
    qn_tc.enter_torch_compile(num_tokens=T)
    kn_tc.enter_torch_compile(num_tokens=T)
    attn_tc = RadixAttention(
        nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope_tc, q_norm=qn_tc, k_norm=kn_tc
    )
    q_c, k_c, v_c = torch.randn(T, (nq + 2 * nk) * D, dtype=torch.bfloat16).split(
        [nq * D, nk * D, nk * D], dim=-1
    )
    pos_c = torch.arange(T, dtype=torch.int64)
    fb_c = SimpleNamespace(
        forward_mode=ForwardMode.DECODE, out_cache_loc=pos_c, dcp_kv_mask=None
    )
    with (
        patch.object(fskb, "enable_fused_set_kv_buffer", return_value=True),
        patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
        patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
    ):
        out_tc = attn_tc(q_c, k_c, v_c, fb_c, save_kv_cache=True, positions=pos_c)

    assert out_tc.shape == (T, nq * D)
    assert recorded_save_kv == [
        (False, (T, nq * D), (T, nk, D)),
        (True, (T, nq * D), (T, nk, D)),
        (True, (T, nq * D), (T, nk, D)),
        (True, (T, nq * D), (T, nk, D)),
    ]


def test_runtime_guards_and_kernel_registry():
    """Verify kernel registry resolution and hook/backend/deterministic runtime guards."""
    for fn_name in (
        "apply_qknorm_rope_inplace",
        "apply_qknorm_rope_inplace_with_kvcache",
        "apply_qknorm_rope_with_fp8_kvcache",
    ):
        spec = select_kernel(f"attention.{fn_name}", backend=KernelBackend.JIT)
        assert spec.load() is getattr(qrs, fn_name)

    cg_cfg = CudaGraphConfig()
    with (
        get_context().override_server_args(cuda_graph_config=cg_cfg),
        patch.object(rope_base_mod, "_is_cuda", True),
    ):
        rope = RotaryEmbedding(128, 128, 1024, 1000000, True, torch.float32)
        qn = RMSNorm(128, eps=1e-6)
        kn = RMSNorm(128, eps=1e-6)
        assert qrs.fused_qknorm_rope_runtime_allowed(qn, kn, rope)

        for mod in (qn, kn, rope):
            h = mod.register_forward_hook(lambda _m, _i, o: o)
            try:
                assert not qrs.fused_qknorm_rope_runtime_allowed(qn, kn, rope)
            finally:
                h.remove()

        gh = torch.nn.modules.module.register_module_forward_hook(lambda _m, _i, o: o)
        try:
            assert not qrs.fused_qknorm_rope_runtime_allowed(qn, kn, rope)
        finally:
            gh.remove()

        old_backend = get_fused_op_backend()
        try:
            set_fused_op_backend(KernelBackend.TORCH)
            assert not qrs.fused_qknorm_rope_runtime_allowed(qn, kn, rope)
        finally:
            set_fused_op_backend(old_backend)

        with get_context().override_server_args(
            cuda_graph_config=cg_cfg, enable_deterministic_inference=True
        ):
            assert not qrs.fused_qknorm_rope_runtime_allowed(qn, kn, rope)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
