"""QSA backend wiring of the SM90 tile-union prefill: the gate admits only the verified
configuration, the backend runs Qwen4 extends through the kernel when it admits them, and a
call outside the kernel's contract keeps the Triton prefill."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend_module
from sglang.srt.layers.attention.qsa import sm90_prefill
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.qsa_tile_union import HKV, HQ, D
from sglang.test.kernels.qsa_tile_union import qsa_batch as _batch
from sglang.test.kernels.qsa_tile_union import tile_union_plan, tile_union_run

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")

SCALE = 0.0625
MAX_TOKENS = 8192
MAX_CONTEXT = 262144

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the kernels are SM90-only",
)


@pytest.fixture(scope="module")
def prefill():
    return sm90_prefill.QsaSm90Prefill(
        max_tokens=MAX_TOKENS,
        max_requests=128,
        max_context_tokens=MAX_CONTEXT,
        device=torch.device("cuda"),
    )


def _run(prefill, b):
    plan = tile_union_plan(b, prefill.scratch, prefill.cute_ready)
    return tile_union_run(b, prefill.scratch, plan, SCALE)


# ---------------------------------------------------------------- gate


_VERIFIED = dict(
    is_hip=False, device_capability=(9, 0), kv_dtype=torch.bfloat16, kv_quantized=False,
    kv_head_num=2, kv_head_dim=256, compress_ratio=4, block_topk=512, kv_sharded=False, two_batch_overlap=False,
    deterministic=False, pd_decode_worker=False,
)  # fmt: skip


@pytest.mark.parametrize(
    "change, reason",
    [
        ({}, ""),
        ({"is_hip": True}, "cuda_sm90"),
        ({"device_capability": (10, 0)}, "cuda_sm90"),
        ({"kv_dtype": torch.float8_e4m3fn}, "kv_cache_bf16"),
        ({"kv_quantized": True}, "kv_cache_bf16"),
        ({"kv_head_num": 1}, "kv_heads_2_dim_256"),
        ({"kv_head_dim": 128}, "kv_heads_2_dim_256"),
        ({"block_topk": 256}, "compress_ratio_4_topk_512"),
        ({"kv_sharded": True}, "no_kv_sharding"),
        ({"two_batch_overlap": True}, "no_two_batch_overlap"),
        ({"deterministic": True}, "not_deterministic"),
        ({"pd_decode_worker": True}, "not_pd_decode_worker"),
    ],
)
def test_gate_admits_only_the_verified_configuration(change, reason):
    gate = sm90_prefill.resolve_qsa_sm90_prefill(**{**_VERIFIED, **change})
    assert (gate.enabled, gate.reason) == (not reason, reason)


# ---------------------------------------------------------------- backend dispatch


def _fake_backend(monkeypatch, prefill):
    monkeypatch.setattr(
        QwenSparseAttnBackend,
        "_full_kv_storage",
        staticmethod(
            lambda pool: SimpleNamespace(
                dtype=torch.bfloat16,
                is_quantized_kv_cache=False,
                head_num=2,
                head_dim=256,
            )
        ),
    )
    monkeypatch.setattr(
        backend_module,
        "get_exec",
        lambda: SimpleNamespace(
            overlap=SimpleNamespace(enable_two_batch_overlap=False),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        ),
    )
    monkeypatch.setattr(
        backend_module,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="null"),
    )
    monkeypatch.setattr(backend_module, "max_prefill_buffer_tokens", lambda: MAX_TOKENS)
    monkeypatch.setattr(backend_module, "get_qsa_sm90_prefill", lambda **kw: prefill)
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.token_to_kv_pool = object()
    backend.qsa_profile = SimpleNamespace(block_topk=512)
    backend.compress_ratio = 4
    backend._kv_shard_pool = None
    backend.device = torch.device("cuda")
    return backend


def test_scratch_that_does_not_fit_keeps_the_triton_prefill(monkeypatch):
    """Out of memory for the scratch (allocated after the KV pool) turns the path off
    instead of aborting startup; a large request table does not grow the scratch."""
    asked = {}

    def out_of_memory(**kwargs):
        asked.update(kwargs)
        raise torch.OutOfMemoryError("CUDA out of memory")

    backend = _fake_backend(monkeypatch, None)
    monkeypatch.setattr(backend_module, "get_qsa_sm90_prefill", out_of_memory)
    for name, fn in [("get_device_capability", lambda: (9, 0)), ("is_available", lambda: True), ("empty_cache", lambda: None)]:  # fmt: skip
        monkeypatch.setattr(backend_module.torch.cuda, name, fn)
    backend.req_to_token_pool = ReqToTokenPool.__new__(ReqToTokenPool)
    backend.req_to_token_pool.size = 8192
    backend.req_to_token_pool.req_to_token = torch.zeros((1, 16), dtype=torch.int32)
    assert backend._init_sm90_prefill() is None
    assert asked["max_requests"] == QwenSparseAttnBackend._SM90_PREFILL_MAX_REQUESTS


def _metadata(b):
    return SimpleNamespace(
        indexer_metadata=SimpleNamespace(prefill_tp_layout=None),
        sequence_lengths=b.kv_lens_t,
    )


def _extend_batch(b):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(b.q_lens, dtype=torch.int32, device="cuda"),
        extend_seq_lens_cpu=b.q_lens,
        seq_lens_cpu=b.kv_lens,
        seq_lens=b.kv_lens_t.long(),
        req_pool_indices=(
            b.req if b.slots else torch.ones(1, dtype=torch.int64, device="cuda")
        ),
        attn_cp_metadata=None,
    )


@requires_sm90
def test_backend_runs_qwen4_extends_through_the_tile_union(monkeypatch, prefill):
    """The backend takes the tile-union path for both extend kinds once the gate admits it,
    with K / V in the model's layout (a fresh prompt's strided V used to fall back)."""
    backend = _fake_backend(monkeypatch, prefill)
    backend.req_to_token_pool = ReqToTokenPool.__new__(ReqToTokenPool)
    backend.req_to_token_pool.size = 8
    backend.req_to_token_pool.req_to_token = torch.zeros(
        (8, 65536), dtype=torch.int32, device="cuda"
    )
    backend.compress_ratio = 8
    assert backend._init_sm90_prefill() is None
    backend.compress_ratio = 4
    backend._sm90_prefill = backend._init_sm90_prefill()
    assert backend._sm90_prefill is prefill

    def triton_called(*args, **kwargs):
        raise AssertionError("the Triton prefill ran")

    monkeypatch.setattr(
        backend_module, "sparse_gqa_fwd_interface_triton", triton_called
    )
    monkeypatch.setattr(backend_module, "pack_qsa_prefill_kv", triton_called)
    for b in (_batch(50, [(4096, 4096)], slots=False), _batch(51, [(2112, 9000)])):
        pool = (
            b.k
            if b.slots
            else torch.zeros((b.T + 64, HKV, D), dtype=torch.bfloat16, device="cuda")
        )
        vpool = b.v if b.slots else pool
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id, k=pool, v=vpool: SimpleNamespace(
                    key=lambda: k, value=lambda: v
                )
            )
        )
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=b.r2t
            if b.slots
            else torch.zeros((2, 4096), dtype=torch.int32, device="cuda")
        )
        layer = SimpleNamespace(tp_q_head_num=HQ, head_dim=D, layer_id=3, scaling=SCALE)
        backend.forward_metadata = _metadata(b)
        # K / V as the model passes them: column slices of the qkv projection output
        qkv = torch.empty(
            (b.T, 2 * HQ * D + 2 * HKV * D), dtype=torch.bfloat16, device="cuda"
        )
        _, k, v = qkv.split([2 * HQ * D, HKV * D, HKV * D], dim=-1)
        k.copy_(b.k[: b.T].view(b.T, -1))
        v.copy_(b.v[: b.T].view(b.T, -1))
        out = backend.forward_extend(
            b.q.view(b.T, -1),
            k,
            v,
            layer,
            _extend_batch(b),
            save_kv_cache=False,
            topk_indices=b.idx,
        )
        assert torch.equal(out.view(b.T, HQ, D), _run(prefill, b))


@requires_sm90
def test_backend_keeps_the_triton_prefill_for_calls_outside_the_contract(
    monkeypatch, prefill
):
    backend = _fake_backend(monkeypatch, prefill)
    backend._sm90_prefill = prefill
    b = _batch(52, [(4096, 4096)], slots=False)
    backend.forward_metadata = _metadata(b)
    pool = torch.zeros((b.T + 64, HKV, D), dtype=torch.bfloat16, device="cuda")
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(key=lambda: pool, value=lambda: pool)
        )
    )
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros((2, 4096), dtype=torch.int32, device="cuda")
    )
    returned = []
    forward = prefill.forward
    monkeypatch.setattr(
        prefill, "forward", lambda **kw: returned.append(forward(**kw)) or returned[-1]
    )
    sentinel = torch.full((b.T, HQ, D), 7.0, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        backend_module, "sparse_gqa_fwd_interface_triton", lambda *a, **kw: sentinel
    )
    layer = SimpleNamespace(tp_q_head_num=HQ, head_dim=D, layer_id=3, scaling=SCALE)
    out = backend.forward_extend(
        b.q.view(b.T, -1), b.k.view(b.T, -1), b.v.view(b.T, -1), layer, _extend_batch(b),
        save_kv_cache=False, topk_indices=b.idx[:, :2048].contiguous(),
    )  # fmt: skip
    assert returned == [None]
    assert torch.equal(out.view(b.T, HQ, D), sentinel)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
