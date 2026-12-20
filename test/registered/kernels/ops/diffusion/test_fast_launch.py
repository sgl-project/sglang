"""``replay_launches``: a Triton wrapper replays its recorded launches per signature.

A replayed call must equal the wrapper's own result bit-for-bit without running the
wrapper. A signature whose wrapper does more than launch into fresh outputs must stay
on the normal path. Replay must work inside CUDA graph capture and stay out of
torch.compile tracing.
"""

import sys

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime.jit import JITFunction

from sglang.kernels.kda_kernels.layernorm_modulate_triton import (
    fused_layernorm_modulate_raw,
)
from sglang.kernels.ops.diffusion.activation.sana_conv_post_triton import (
    fused_bias_glu,
    fused_bias_silu,
)
from sglang.kernels.ops.diffusion.activation.silu_mul_bitexact import (
    fused_packed_silu_mul_bitexact,
    fused_silu_mul_bitexact,
)
from sglang.kernels.ops.diffusion.attention.umt5_relative_bias import (
    masked_relative_bias,
)
from sglang.kernels.ops.diffusion.common import fast_launch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.layout.ulysses_qkv_triton import (
    pack_qkv_destination_major,
)
from sglang.kernels.ops.diffusion.modulate.head_gate_triton import head_gate_mul
from sglang.kernels.ops.diffusion.modulate.residual_gate_fp32 import _residual_gate_fp32
from sglang.kernels.ops.diffusion.modulate.wan_temb_table_slices_triton import (
    fused_temb_table_slices,
)
from sglang.kernels.ops.diffusion.norm.native_bf16_rmsnorm_triton import (
    rmsnorm_scale,
    rmsnorm_tanh_residual,
)
from sglang.kernels.ops.diffusion.norm.qkv_head_rmsnorm_bitexact import (
    qkv_head_rmsnorm_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rms_norm_scale_bitexact import (
    rms_norm_scale_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    apply_rms_weight_bf16,
    rmsnorm_cast_before_weight_bitexact,
    rmsnorm_cast_before_weight_modulate_bitexact,
    rmsnorm_cast_before_weight_rope_bitexact,
    rmsnorm_cast_before_weight_scale_bitexact,
    rmsnorm_mean_square_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_indexed_scale_bitexact import (
    rmsnorm_indexed_scale_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_onepass_triton import (
    _is_packed_head_view,
    triton_one_pass_rms_norm,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_bitexact import (
    fused_rmsnorm_scale_shift_bitexact,
    fused_scale_residual_rmsnorm_scale_shift_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import (
    rmsnorm_indexed_scale_shift,
    rmsnorm_scale_shift_per_token,
)
from sglang.kernels.ops.diffusion.norm.zimage_qk_rmsnorm_triton import (
    zimage_qk_rmsnorm_native,
)
from sglang.kernels.ops.diffusion.rope import flux3_video_qknorm_rope_triton
from sglang.kernels.ops.diffusion.rope.flux2_qknorm_rope_triton import (
    flux2_strided_qknorm_rope,
)
from sglang.kernels.ops.diffusion.rope.ltx2_rotary_triton import (
    apply_ltx2_split_rotary_emb,
)
from sglang.kernels.ops.diffusion.rope.matrix_rope import apply_matrix_rope
from sglang.kernels.ops.diffusion.rope.rope_rotate_half_bitexact import (
    fused_rope_rotate_half_bitexact,
)
from sglang.kernels.ops.diffusion.rope.rope_rotate_half_fp32 import (
    fused_rope_rotate_half_fp32,
    prepare_rmsnorm_rope_rotate_half_fp32,
)
from sglang.kernels.ops.diffusion.routing.group_limited_topk_triton import (
    _group_limited_topk_cuda,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

EPS = 1e-6


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    torch.manual_seed(0)


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _fp16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.float16)


def _fp32(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.float32)


def _qkv_slices(tokens, heads, dtype=torch.bfloat16):
    """q and k of a fused qkv projection: strided tokens, packed heads."""
    qkv = torch.randn(1, tokens, 3 * heads * 128, device="cuda", dtype=dtype)
    q = qkv[..., : heads * 128].unflatten(-1, (heads, 128))
    k = qkv[..., heads * 128 : 2 * heads * 128].unflatten(-1, (heads, 128))
    return q, k


def _rmsnorm_rope_rotate_half_fp32(q, k, wq, wk, cos, sin, eps):
    launch = prepare_rmsnorm_rope_rotate_half_fp32(q, k, wq, wk, cos, sin, eps)
    assert launch is not None
    return launch()


WRAPPERS = {
    "ltx2_split_rope": lambda: (
        apply_ltx2_split_rotary_emb,
        (_bf16(1, 1530, 4096), _bf16(1, 32, 1530, 64), _bf16(1, 32, 1530, 64)),
    ),
    "head_gate_audio": lambda: (
        head_gate_mul,
        (_bf16(1, 126, 32, 64), _bf16(1, 126, 32)),
    ),
    "head_gate_video": lambda: (
        head_gate_mul,
        (_bf16(2, 1536, 4096), _bf16(2, 1536, 32)),
    ),
    "rmsnorm_modulate_audio": lambda: (
        fused_rmsnorm_scale_shift_bitexact,
        (_bf16(1, 126, 2048), _bf16(2048), _bf16(1, 1, 2048), _bf16(1, 1, 2048), EPS),
    ),
    "rmsnorm_modulate_video": lambda: (
        fused_rmsnorm_scale_shift_bitexact,
        (_bf16(2, 1536, 4096), _bf16(4096), _bf16(2, 1, 4096), _bf16(2, 1, 4096), EPS),
    ),
    "rmsnorm_scale": lambda: (
        rmsnorm_scale,
        (_bf16(1, 1088, 3840), _bf16(3840), _bf16(1, 1, 3840), EPS),
    ),
    "rmsnorm_tanh_residual": lambda: (
        rmsnorm_tanh_residual,
        (_bf16(2, 77, 2560), _bf16(2, 1, 2560), _bf16(2, 77, 2560), _bf16(2560), EPS),
    ),
    "zimage_qk_rmsnorm": lambda: (
        zimage_qk_rmsnorm_native,
        (_qkv_slices(1088, 30)[0], _bf16(128), EPS),
    ),
    "layernorm_modulate": lambda: (
        fused_layernorm_modulate_raw,
        (_bf16(2, 256, 3072), _bf16(2, 3072), _bf16(2, 3072), EPS),
    ),
    "layernorm_modulate_scale_only": lambda: (
        fused_layernorm_modulate_raw,
        (_bf16(1, 256, 3072), _bf16(1, 3072), None, EPS),
    ),
    "silu_mul": lambda: (
        fused_silu_mul_bitexact,
        (_bf16(2, 256, 1024), _bf16(2, 256, 1024)),
    ),
    "packed_silu_mul": lambda: (fused_packed_silu_mul_bitexact, (_bf16(2, 256, 2048),)),
    "flux2_qknorm_rope": lambda: (
        flux2_strided_qknorm_rope,
        (
            *_qkv_slices(256, 24),
            _bf16(128),
            _bf16(128),
            torch.randn(256, 128, device="cuda"),
            EPS,
        ),
    ),
    "rope_rotate_half": lambda: (
        fused_rope_rotate_half_bitexact,
        (_bf16(2, 64, 8, 128), _bf16(128, 64), _bf16(128, 64)),
    ),
    "residual_gate_fp32": lambda: (
        _residual_gate_fp32,
        (_bf16(2, 64, 3072), _bf16(2, 64, 3072), _bf16(1, 1, 3072)),
    ),
    "wan_temb_table_slices": lambda: (
        fused_temb_table_slices,
        (_fp32(1, 6, 3072), _bf16(2, 64, 6, 3072)),
    ),
    "matrix_rope": lambda: (
        apply_matrix_rope,
        (_bf16(2, 64, 8, 64), _fp32(2, 64, 1, 32, 2, 2), None),
    ),
    "group_limited_topk": lambda: (
        _group_limited_topk_cuda,
        (_fp32(128, 64), 8, 4, 8),
    ),
    "bias_silu": lambda: (fused_bias_silu, (_bf16(2, 64, 8, 8), _bf16(64))),
    "bias_glu": lambda: (fused_bias_glu, (_bf16(2, 64, 8, 8), None)),
    "masked_relative_bias": lambda: (
        masked_relative_bias,
        (
            _bf16(32, 64),
            torch.randint(32, (255,), device="cuda"),
            torch.randint(2, (2, 128), device="cuda"),
        ),
    ),
    "pack_qkv_destination_major": lambda: (
        pack_qkv_destination_major,
        (_bf16(256, 16, 128), _bf16(256, 16, 128), _bf16(256, 16, 128), 2),
    ),
    "qkv_head_rmsnorm_bitexact": lambda: (
        qkv_head_rmsnorm_bitexact,
        (_bf16(1, 1024, 3, 128), _bf16(128), _bf16(128)),
    ),
    "rms_norm_scale_bitexact": lambda: (
        rms_norm_scale_bitexact,
        (_bf16(1, 256, 4096), _bf16(4096), _bf16(1, 256, 4096)),
    ),
    "rmsnorm_mean_square_bitexact": lambda: (
        rmsnorm_mean_square_bitexact,
        (_qkv_slices(256, 24)[0],),
    ),
    "apply_rms_weight_bf16": lambda: (
        apply_rms_weight_bf16,
        (_fp32(1, 128, 3072), _fp32(1, 128, 1), _bf16(3072)),
    ),
    "rmsnorm_cast_before_weight_bitexact": lambda: (
        rmsnorm_cast_before_weight_bitexact,
        (_bf16(1, 256, 3840), _bf16(3840), EPS),
    ),
    "rmsnorm_cast_before_weight_modulate_bitexact": lambda: (
        rmsnorm_cast_before_weight_modulate_bitexact,
        (_bf16(1, 256, 3072), _bf16(3072), _bf16(1, 3072), _bf16(1, 3072)),
    ),
    "rmsnorm_cast_before_weight_rope_bitexact": lambda: (
        rmsnorm_cast_before_weight_rope_bitexact,
        (_qkv_slices(256, 24)[0], _bf16(128), _bf16(256, 128), _bf16(256, 128)),
    ),
    "rmsnorm_cast_before_weight_scale_bitexact": lambda: (
        rmsnorm_cast_before_weight_scale_bitexact,
        (_bf16(1, 256, 3840), _bf16(3840), _bf16(1, 1, 3840)),
    ),
    "rmsnorm_indexed_scale_bitexact": lambda: (
        rmsnorm_indexed_scale_bitexact,
        (
            _bf16(1, 256, 4096),
            _fp32(2, 4096),
            torch.randint(2, (256,), device="cuda", dtype=torch.bool),
        ),
    ),
    "fused_scale_residual_rmsnorm_scale_shift_bitexact": lambda: (
        fused_scale_residual_rmsnorm_scale_shift_bitexact,
        (
            _bf16(1, 126, 2048),
            _bf16(1, 126, 2048),
            _bf16(1, 1, 2048),
            _bf16(2048),
            _bf16(1, 1, 2048),
            _bf16(1, 1, 2048),
            EPS,
        ),
    ),
    "rmsnorm_scale_shift_per_token": lambda: (
        rmsnorm_scale_shift_per_token,
        (
            _bf16(1, 256, 3072),
            _bf16(3072),
            _bf16(1, 256, 3072),
            _bf16(1, 256, 3072),
            EPS,
        ),
    ),
    "rmsnorm_indexed_scale_shift": lambda: (
        rmsnorm_indexed_scale_shift,
        (
            _bf16(256, 3072),
            _bf16(3072),
            _fp32(2, 3072),
            _fp32(2, 3072),
            torch.randint(2, (256,), device="cuda"),
            EPS,
        ),
    ),
    "fused_rope_rotate_half_fp32": lambda: (
        fused_rope_rotate_half_fp32,
        (
            _bf16(1, 128, 16, 128),
            _bf16(1, 128, 16, 128),
            _fp32(128, 128),
            _fp32(128, 128),
        ),
    ),
    "rmsnorm_rope_rotate_half_fp32": lambda: (
        _rmsnorm_rope_rotate_half_fp32,
        (
            _bf16(1, 128, 16, 128),
            _bf16(1, 128, 16, 128),
            _bf16(128),
            _bf16(128),
            _fp32(128, 128),
            _fp32(128, 128),
            EPS,
        ),
    ),
    "triton_one_pass_rms_norm_dense": lambda: (
        triton_one_pass_rms_norm,
        (_bf16(1, 64, 16, 128), _bf16(128), EPS),
    ),
    "triton_one_pass_rms_norm_packed_bf16": lambda: (
        triton_one_pass_rms_norm,
        (_qkv_slices(64, 32)[0], _bf16(128), EPS),
    ),
    "triton_one_pass_rms_norm_packed_fp16": lambda: (
        triton_one_pass_rms_norm,
        (_qkv_slices(64, 32, dtype=torch.float16)[0], _fp16(128), EPS),
    ),
    "flux3_video_qknorm_rope": lambda: (
        flux3_video_qknorm_rope_triton.flux3_video_qknorm_rope,
        (
            _bf16(1, 2, 8, 8, 3, 16, 64),
            _bf16(1, 2, 8, 8, 1, 64),
            _bf16(1, 2, 8, 8, 1, 64),
        ),
    ),
}


def test_inference_plan_does_not_skip_grad_check():
    fn, args = WRAPPERS["fused_rope_rotate_half_fp32"]()
    with torch.no_grad():
        fn(*args)
    args[0].requires_grad_()
    with torch.enable_grad(), pytest.raises(ValueError):
        fn(*args)

    _, fused_args = WRAPPERS["rmsnorm_rope_rotate_half_fp32"]()
    with torch.no_grad():
        assert prepare_rmsnorm_rope_rotate_half_fp32(*fused_args)() is not None
    with torch.enable_grad():
        assert prepare_rmsnorm_rope_rotate_half_fp32(*fused_args) is None


@torch.no_grad()
@pytest.mark.parametrize(
    "case",
    ["packed_fp16_q", "packed_fp16_k", "batch_padded_bf16"],
)
def test_one_pass_rmsnorm_noncontiguous_replays_after_contiguous(monkeypatch, case):
    def make_inputs():
        if case == "packed_fp16_q":
            qkv = torch.randn(1, 64, 48 * 128, device="cuda", dtype=torch.float16)
            x = qkv[..., : 32 * 128].reshape(1, 64, 32, 128)
        elif case == "packed_fp16_k":
            qkv = torch.randn(1, 64, 48 * 128, device="cuda", dtype=torch.float16)
            x = qkv[..., 32 * 128 : 40 * 128].reshape(1, 64, 8, 128)
        else:
            qkv = torch.randn(2, 35, 48, 128, device="cuda", dtype=torch.bfloat16)
            x = qkv[:, 1:34, 32:40]
        assert not x.is_contiguous() and not _is_packed_head_view(x)
        w = torch.randn(128, device="cuda", dtype=x.dtype)
        return qkv, x, w

    _, x0, w0 = make_inputs()
    triton_one_pass_rms_norm(x0, w0, EPS)  # records contiguous launch plan

    qkv, x, w = make_inputs()
    expected = _normal_path(monkeypatch, triton_one_pass_rms_norm, (x, w, EPS))
    contiguous_ref = triton_one_pass_rms_norm(x.contiguous(), w, EPS)
    assert torch.equal(expected, contiguous_ref)

    # Subsequent strided calls must replay without entering Triton JIT dispatch.
    monkeypatch.setattr(JITFunction, "run", _no_jit)
    actual = triton_one_pass_rms_norm(x, w, EPS)
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)

    # CUDA graph capture and replay must see updated values in the strided buffer.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = triton_one_pass_rms_norm(x, w, EPS)
    qkv.copy_(torch.randn_like(qkv))
    w.copy_(torch.randn_like(w))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, triton_one_pass_rms_norm(x.contiguous(), w, EPS))


def _no_jit(self, *args, **kwargs):
    raise AssertionError("JIT launch")


def _equal(a, b):
    if isinstance(a, tuple):
        return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    return torch.equal(a, b)


def _normal_path(monkeypatch, fn, args):
    monkeypatch.setattr(fast_launch, "_ENABLED", False)
    out = fn(*args)
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    return out


MODES = {"no_grad": torch.no_grad, "inference_mode": torch.inference_mode}


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("name", sorted(WRAPPERS))
def test_replay_matches_wrapper_without_running_it(monkeypatch, name, mode):
    with MODES[mode]():
        fn, args = WRAPPERS[name]()
        fn(*args)  # records this signature
        fresh = WRAPPERS[name]()[1]
        expected = _normal_path(monkeypatch, fn, fresh)

        monkeypatch.setattr(JITFunction, "run", _no_jit)
        assert _equal(fn(*fresh), expected)


@triton.jit
def _copy_kernel(dst, src, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


def _copy(dst, src):
    _copy_kernel[(triton.cdiv(src.numel(), 1024),)](dst, src, src.numel(), BLOCK=1024)


class _Counted:
    """A decorated toy wrapper that counts how often its body runs."""

    def __init__(self, body):
        self.calls = 0

        def fn(*args):
            self.calls += 1
            return body(*args)

        self.fn = replay_launches(fn)


def _copy_out(x):
    out = torch.empty_like(x)
    _copy(out, x)
    return out


def _float(n=4096, offset=0):
    return torch.randn(n + offset, device="cuda")[offset:]


@torch.no_grad()
@pytest.mark.parametrize("has_launch_hooks", [True, False])
def test_toy_wrapper_replays(monkeypatch, has_launch_hooks):
    if not has_launch_hooks:
        monkeypatch.setattr(fast_launch, "knobs", None)
    toy = _Counted(_copy_out)
    for _ in range(3):
        x = _float()
        assert torch.equal(toy.fn(x), x)
    assert toy.calls == 1


@torch.no_grad()
def test_launch_hooks_see_replayed_launches():
    toy = _Counted(_copy_out)
    toy.fn(_float())  # records
    seen = []

    def hook(metadata):
        seen.append(metadata.get()["name"])

    knobs.runtime.launch_enter_hook.add(hook)
    try:
        x = _float()
        assert torch.equal(toy.fn(x), x)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook)
    assert seen == ["_copy_kernel"] and toy.calls == 1


def _copy_out_through_view(x):
    out = torch.empty_like(x)
    _copy(out.reshape(-1), x.reshape(-1))
    return out


@pytest.mark.parametrize("mode", sorted(MODES))
def test_views_replay(mode):
    # Inference tensors skip the autograd decomposition: reshape reaches the
    # recording guard as aten.reshape rather than aten.view.
    toy = _Counted(_copy_out_through_view)
    with MODES[mode]():
        for _ in range(3):
            x = _float().view(64, 64)
            assert torch.equal(toy.fn(x), x)
    assert toy.calls == 1


@torch.no_grad()
def test_misaligned_operand_records_its_own_launch():
    toy = _Counted(_copy_out)
    toy.fn(_float())
    x = _float(offset=1)
    assert x.data_ptr() % 16 != 0
    assert torch.equal(toy.fn(x), x)
    assert toy.calls == 2


def _zeros_out(x):
    out = torch.zeros_like(x)
    _copy(out, x)
    return out


def _via_temporary(x):
    tmp = torch.empty_like(x)
    _copy(tmp, x)
    return _copy_out(tmp)


def _reads_value(x, s):
    out = torch.empty_like(x)
    if s.item() > 0:
        _copy(out, x)
    return out


@torch.no_grad()
@pytest.mark.parametrize(
    "body,extra",
    [
        (_zeros_out, tuple),
        (_via_temporary, tuple),
        (_reads_value, lambda: (torch.ones((), device="cuda"),)),
        (lambda x, sizes: _copy_out(x), lambda: ([1, 2],)),
    ],
    ids=["aten-compute", "temporary", "value-read", "list-argument"],
)
def test_more_than_launches_stays_on_normal_path(body, extra):
    toy = _Counted(body)
    for _ in range(3):
        x = _float()
        assert torch.equal(toy.fn(x, *extra()), x)
    assert toy.calls == 3


@torch.no_grad()
def test_none_and_in_place_results():
    unsupported = _Counted(lambda x: None)
    for _ in range(2):
        assert unsupported.fn(_float()) is None
    assert unsupported.calls == 1

    def copy_into(dst, src):
        _copy(dst, src)
        return dst

    in_place = _Counted(copy_into)
    for _ in range(2):
        dst, src = _float(), _float()
        assert in_place.fn(dst, src) is dst and torch.equal(dst, src)
    assert in_place.calls == 1

    def copy_only(dst, src):
        _copy(dst, src)

    no_result = _Counted(copy_only)
    for _ in range(2):
        dst, src = _float(), _float()
        assert no_result.fn(dst, src) is None and torch.equal(dst, src)
    assert no_result.calls == 1


@torch.no_grad()
def test_scalars_key_by_type():
    toy = _Counted(lambda x, flag: _copy_out(x))
    for flag in (True, 1, 1.0, True):
        toy.fn(_float(), flag)
    assert toy.calls == 3


@torch.no_grad()
def test_nested_wrappers_replay_as_one():
    inner = _Counted(_copy_out)

    def chain(x):
        a = inner.fn(x)
        return a, inner.fn(a)

    outer = _Counted(chain)
    for _ in range(3):
        x = _float()
        a, b = outer.fn(x)
        assert torch.equal(a, x) and torch.equal(b, x)
    assert outer.calls == 1 and inner.calls == 2


@torch.no_grad()
def test_capture_replays_and_records():
    toy = _Counted(_copy_out)
    seen, unseen = _float(), _float(2048)
    toy.fn(seen)
    _copy_out(unseen)  # compile the kernel for this signature outside the capture

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_seen = toy.fn(seen)
        out_unseen = toy.fn(unseen)  # recorded inside the capture
    for t in (seen, unseen):
        t.copy_(torch.randn_like(t))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_seen, seen) and torch.equal(out_unseen, unseen)

    calls = toy.calls
    assert torch.equal(toy.fn(unseen), unseen)
    assert toy.calls == calls


@torch.no_grad()
@pytest.mark.parametrize(
    "name", ["rmsnorm_scale", "head_gate_audio", "rmsnorm_modulate_audio"]
)
@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compile_traces_the_wrapper(monkeypatch, name, backend):
    fn, args = WRAPPERS[name]()
    expected = _normal_path(monkeypatch, fn, args)
    fn(*args)  # recorded; tracing must still run the wrapper
    compiled = torch.compile(fn, fullgraph=True, backend=backend)
    assert torch.equal(compiled(*args), expected)


@torch.no_grad()
@pytest.mark.parametrize(
    "name",
    [
        "head_gate_audio",
        "head_gate_video",
        "rmsnorm_modulate_audio",
        "rmsnorm_modulate_video",
    ],
)
def test_production_wrapper_capture_uses_updated_inputs(monkeypatch, name):
    fn, args = WRAPPERS[name]()
    fn(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fn(*args)
    for arg in args:
        if isinstance(arg, torch.Tensor):
            arg.copy_(torch.randn_like(arg))
    expected = _normal_path(monkeypatch, fn, args)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_disabled_runs_the_wrapper(monkeypatch):
    toy = _Counted(_copy_out)
    monkeypatch.setattr(fast_launch, "_ENABLED", False)
    for _ in range(2):
        toy.fn(_float())
    assert toy.calls == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
