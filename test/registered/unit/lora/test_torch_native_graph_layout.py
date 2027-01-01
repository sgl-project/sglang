"""Layout and eviction parity tests for TorchNativeLoRABackend."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.lora.backend.torch_backend import (
    TorchNativeLoRABackend,
    TorchNativeLoRABatchInfo,
)
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_pool(
    *,
    max_loras: int,
    max_lora_rank: int,
    hidden_size: int,
    vocab_size: int,
    target_modules: set[str],
    device: torch.device,
    dtype: torch.dtype,
) -> LoRAMemoryPool:
    pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
    pool.max_loras_per_batch = max_loras
    pool.max_lora_rank = max_lora_rank
    pool.num_layer = 1
    pool.tp_size = pool.attn_tp_size = pool.moe_tp_size = pool.moe_ep_size = 1
    pool.tp_rank = pool.moe_tp_rank = pool.moe_ep_rank = 0
    pool.moe_use_local_expert_ids = False
    pool.experts_shared_outer_loras = False
    pool.target_modules = target_modules
    pool.strict_loading = True
    pool.pin_memory_available = False
    pool.enable_lora_overlap_loading = False
    pool.max_rank_spaced_layout = (
        TorchNativeLoRABackend.uses_max_rank_spaced_lora_layout
    )
    pool.base_model = SimpleNamespace()
    pool.base_hf_config = SimpleNamespace(vocab_size=vocab_size)

    def _zeros(*shape: int) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    pool.A_buffer = {
        "qkv_proj": [_zeros(max_loras, 3 * max_lora_rank, hidden_size)],
        "gate_up_proj": [_zeros(max_loras, 2 * max_lora_rank, hidden_size)],
    }
    pool.B_buffer = {
        "qkv_proj": [_zeros(max_loras, 3 * hidden_size, max_lora_rank)],
        "gate_up_proj": [_zeros(max_loras, 2 * hidden_size, max_lora_rank)],
    }
    pool.embedding_A_buffer = {
        "embed_tokens": _zeros(max_loras, max_lora_rank, vocab_size)
    }
    pool.embedding_B_buffer = {
        "embed_tokens": _zeros(max_loras, hidden_size, max_lora_rank)
    }
    pool.lm_head_A_buffer = {}
    pool.lm_head_B_buffer = {}
    pool.new_embeddings_buffer = {}
    return pool


def _load_stacked_adapter(
    pool: LoRAMemoryPool,
    *,
    uid: str,
    buffer_id: int,
    module_name: str,
    rank: int,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    embed_a: torch.Tensor | None = None,
    embed_b: torch.Tensor | None = None,
) -> None:
    prefix = f"model.layers.0.proj.{module_name}"
    layer_weights: dict[str, torch.Tensor] = {
        f"{prefix}.lora_A.weight": lora_a,
        f"{prefix}.lora_B.weight": lora_b,
    }
    embedding_layers: dict[str, torch.Tensor] = {}
    if embed_a is not None:
        embedding_layers["model.embed_tokens.lora_embedding_A"] = embed_a
    if embed_b is not None:
        embedding_layers["model.embed_tokens.lora_embedding_B"] = embed_b

    adapter = SimpleNamespace(
        config=SimpleNamespace(r=rank, lora_added_tokens_size=0),
        scaling=1.0,
        layers=[SimpleNamespace(weights=layer_weights, pinned_weights={})],
        embedding_layers=embedding_layers,
        pinned_embedding_layers={},
        pinned_added_tokens_embeddings={},
        added_tokens_embeddings={},
    )
    identity_module = SimpleNamespace(
        slice_lora_a_weights=torch.as_tensor,
        slice_lora_b_weights=torch.as_tensor,
    )
    pool.load_lora_weight_to_buffer(
        uid=uid,
        buffer_id=buffer_id,
        lora_adapter=adapter,
        lora_modules=[{prefix: identity_module}],
        lora_embed_tokens_module=identity_module if embedding_layers else None,
        lora_lm_head_module=None,
    )


def _make_batch_info(
    weight_indices: list[int],
    lora_ranks: list[int],
    scalings: list[float],
    *,
    use_cuda_graph: bool,
    device: torch.device,
) -> TorchNativeLoRABatchInfo:
    bs = len(weight_indices)
    seg_lens_cpu = torch.ones((bs,), dtype=torch.int32)
    seg_indptr_cpu = torch.arange(bs + 1, dtype=torch.int32)
    weight_indices_cpu = torch.tensor(weight_indices, dtype=torch.int32)
    lora_ranks_cpu = torch.tensor(lora_ranks, dtype=torch.int32)
    scalings_cpu = torch.tensor(scalings, dtype=torch.float32)
    return TorchNativeLoRABatchInfo(
        use_cuda_graph=use_cuda_graph,
        bs=bs,
        num_segments=bs,
        max_len=1,
        seg_lens=seg_lens_cpu.to(device),
        seg_indptr=seg_indptr_cpu.to(device),
        weight_indices=weight_indices_cpu.to(device),
        lora_ranks=lora_ranks_cpu.to(device),
        scalings=scalings_cpu.to(device),
        permutation=None,
        lora_ranks_cpu=lora_ranks_cpu,
        seg_indptr_cpu=seg_indptr_cpu,
        seg_lens_cpu=seg_lens_cpu,
        weight_indices_cpu=weight_indices_cpu,
        scalings_cpu=scalings_cpu,
    )


def _reference_stacked_lora(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor | None],
    lora_b_list: list[torch.Tensor | None],
    weight_indices: list[int],
    scalings: list[float],
    num_slices: int,
    slice_dim: int,
) -> torch.Tensor:
    out = torch.zeros(
        (x.shape[0], num_slices * slice_dim), dtype=x.dtype, device=x.device
    )
    for token_idx, slot in enumerate(weight_indices):
        w_a = lora_a_list[slot]
        w_b = lora_b_list[slot]
        if w_a is None or w_b is None:
            continue
        rank = w_b.shape[1]
        x_tok = x[token_idx : token_idx + 1]
        for s in range(num_slices):
            a_slice = w_a[s * rank : (s + 1) * rank]
            b_slice = w_b[s * slice_dim : (s + 1) * slice_dim]
            mid = scalings[slot] * torch.mm(x_tok, a_slice.t())
            out[token_idx : token_idx + 1, s * slice_dim : (s + 1) * slice_dim] = (
                torch.mm(mid, b_slice.t())
            )
    return out


def _run_eager_and_graph(
    *,
    backend: TorchNativeLoRABackend,
    x: torch.Tensor,
    a_buf: torch.Tensor,
    b_buf: torch.Tensor,
    weight_indices: list[int],
    lora_ranks: list[int],
    scalings: list[float],
    num_slices: int,
    slice_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.tensor(
        [i * slice_dim for i in range(num_slices + 1)], dtype=torch.int32
    )

    def _dispatch() -> torch.Tensor:
        if num_slices == 3:
            return backend.run_qkv_lora(x, a_buf, b_buf, None, offsets, slice_dim)
        return backend.run_gate_up_lora(x, a_buf, b_buf, offsets)

    backend.batch_info = _make_batch_info(
        weight_indices,
        lora_ranks,
        scalings,
        use_cuda_graph=False,
        device=x.device,
    )
    out_eager = _dispatch()

    backend.batch_info = _make_batch_info(
        weight_indices,
        lora_ranks,
        scalings,
        use_cuda_graph=True,
        device=x.device,
    )
    out_graph = _dispatch()
    return out_eager, out_graph


@pytest.mark.parametrize(
    ("module_name", "num_slices", "rank"),
    [("qkv_proj", 3, 16), ("gate_up_proj", 2, 8)],
)
def test_stacked_heterogeneous_rank_matches_reference(
    module_name: str, num_slices: int, rank: int
) -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    dtype = torch.float32
    max_r, hidden_size = 64, 32

    pool = _make_pool(
        max_loras=1,
        max_lora_rank=max_r,
        hidden_size=hidden_size,
        vocab_size=64,
        target_modules={module_name},
        device=device,
        dtype=dtype,
    )
    w_a = torch.randn(num_slices * rank, hidden_size, dtype=dtype, device=device) * 0.1
    w_b = torch.randn(num_slices * hidden_size, rank, dtype=dtype, device=device) * 0.1
    _load_stacked_adapter(
        pool,
        uid="small",
        buffer_id=0,
        module_name=module_name,
        rank=rank,
        lora_a=w_a,
        lora_b=w_b,
    )

    x = torch.randn(2, hidden_size, dtype=dtype, device=device)
    backend = TorchNativeLoRABackend(max_loras_per_batch=1, device=device)
    out_eager, out_graph = _run_eager_and_graph(
        backend=backend,
        x=x,
        a_buf=pool.A_buffer[module_name][0],
        b_buf=pool.B_buffer[module_name][0],
        weight_indices=[0, 0],
        lora_ranks=[rank],
        scalings=[0.5],
        num_slices=num_slices,
        slice_dim=hidden_size,
    )
    expected = _reference_stacked_lora(
        x, [w_a], [w_b], [0, 0], [0.5], num_slices, hidden_size
    )

    assert torch.allclose(out_eager, expected, rtol=1e-4, atol=1e-5) and torch.allclose(
        out_graph, expected, rtol=1e-4, atol=1e-5
    )


def test_evicted_high_rank_slot_reused_by_low_rank_has_no_tail_leak() -> None:
    torch.manual_seed(1)
    device = torch.device("cpu")
    dtype = torch.float32
    max_r, small_r, hidden_size, vocab_size = 64, 16, 32, 64

    pool = _make_pool(
        max_loras=1,
        max_lora_rank=max_r,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        target_modules={"qkv_proj", "embed_tokens"},
        device=device,
        dtype=dtype,
    )
    _load_stacked_adapter(
        pool,
        uid="large",
        buffer_id=0,
        module_name="qkv_proj",
        rank=max_r,
        lora_a=torch.full((3 * max_r, hidden_size), 0.5, dtype=dtype, device=device),
        lora_b=torch.full((3 * hidden_size, max_r), 0.5, dtype=dtype, device=device),
        embed_a=torch.full((max_r, vocab_size), 0.5, dtype=dtype, device=device),
        embed_b=torch.full((hidden_size, max_r), 0.5, dtype=dtype, device=device),
    )

    w_a = torch.randn(3 * small_r, hidden_size, dtype=dtype, device=device) * 0.1
    w_b = torch.randn(3 * hidden_size, small_r, dtype=dtype, device=device) * 0.1
    emb_a = torch.randn(small_r, vocab_size, dtype=dtype, device=device) * 0.1
    emb_b = torch.randn(hidden_size, small_r, dtype=dtype, device=device) * 0.1
    _load_stacked_adapter(
        pool,
        uid="small",
        buffer_id=0,
        module_name="qkv_proj",
        rank=small_r,
        lora_a=w_a,
        lora_b=w_b,
        embed_a=emb_a,
        embed_b=emb_b,
    )

    x = torch.randn(2, hidden_size, dtype=dtype, device=device)
    token_ids = torch.tensor([3, 17], dtype=torch.long, device=device)
    backend = TorchNativeLoRABackend(max_loras_per_batch=1, device=device)
    out_eager, out_graph = _run_eager_and_graph(
        backend=backend,
        x=x,
        a_buf=pool.A_buffer["qkv_proj"][0],
        b_buf=pool.B_buffer["qkv_proj"][0],
        weight_indices=[0, 0],
        lora_ranks=[small_r],
        scalings=[1.0],
        num_slices=3,
        slice_dim=hidden_size,
    )
    emb_graph = backend.run_lora_a_embedding(
        token_ids, pool.embedding_A_buffer["embed_tokens"], vocab_size
    )
    emb_expected = torch.zeros((2, max_r), dtype=dtype, device=device)
    emb_expected[:, :small_r] = emb_a[:, token_ids].t()

    assert torch.allclose(
        out_graph, out_eager, rtol=1e-4, atol=1e-5
    ) and torch.allclose(emb_graph, emb_expected, rtol=1e-4, atol=1e-5)


def test_mixed_base_and_heterogeneous_rank_batch_matches_reference() -> None:
    torch.manual_seed(2)
    device = torch.device("cpu")
    dtype = torch.float32
    max_r, small_r, hidden_size = 32, 8, 24

    pool = _make_pool(
        max_loras=3,
        max_lora_rank=max_r,
        hidden_size=hidden_size,
        vocab_size=64,
        target_modules={"qkv_proj"},
        device=device,
        dtype=dtype,
    )
    w_a_small = torch.randn(3 * small_r, hidden_size, dtype=dtype, device=device) * 0.1
    w_b_small = torch.randn(3 * hidden_size, small_r, dtype=dtype, device=device) * 0.1
    w_a_full = torch.randn(3 * max_r, hidden_size, dtype=dtype, device=device) * 0.1
    w_b_full = torch.randn(3 * hidden_size, max_r, dtype=dtype, device=device) * 0.1

    pool.load_lora_weight_to_buffer(None, 0, None, [], None, None)
    _load_stacked_adapter(
        pool,
        uid="small",
        buffer_id=1,
        module_name="qkv_proj",
        rank=small_r,
        lora_a=w_a_small,
        lora_b=w_b_small,
    )
    _load_stacked_adapter(
        pool,
        uid="full",
        buffer_id=2,
        module_name="qkv_proj",
        rank=max_r,
        lora_a=w_a_full,
        lora_b=w_b_full,
    )

    x = torch.randn(3, hidden_size, dtype=dtype, device=device)
    backend = TorchNativeLoRABackend(max_loras_per_batch=3, device=device)
    out_eager, out_graph = _run_eager_and_graph(
        backend=backend,
        x=x,
        a_buf=pool.A_buffer["qkv_proj"][0],
        b_buf=pool.B_buffer["qkv_proj"][0],
        weight_indices=[0, 1, 2],
        lora_ranks=[0, small_r, max_r],
        scalings=[0.0, 0.75, 0.25],
        num_slices=3,
        slice_dim=hidden_size,
    )
    expected = _reference_stacked_lora(
        x,
        [None, w_a_small, w_a_full],
        [None, w_b_small, w_b_full],
        [0, 1, 2],
        [0.0, 0.75, 0.25],
        3,
        hidden_size,
    )

    assert torch.allclose(out_eager, expected, rtol=1e-4, atol=1e-5) and torch.allclose(
        out_graph, expected, rtol=1e-4, atol=1e-5
    )


def _capture_and_replay_qkv(
    backend: TorchNativeLoRABackend,
    x_static: torch.Tensor,
    a_buf: torch.Tensor,
    b_buf: torch.Tensor,
    offsets: torch.Tensor,
    hidden_size: int,
) -> torch.Tensor:
    # Warmup before capture so cuBLAS handles initialize outside the graph.
    backend.run_qkv_lora(x_static, a_buf, b_buf, None, offsets, hidden_size)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_captured = backend.run_qkv_lora(
            x_static, a_buf, b_buf, None, offsets, hidden_size
        )
    graph.replay()
    torch.cuda.synchronize()
    return out_captured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_capture_and_replay_after_eviction() -> None:
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    max_r, small_r, hidden_size = 64, 16, 128

    pool = _make_pool(
        max_loras=2,
        max_lora_rank=max_r,
        hidden_size=hidden_size,
        vocab_size=64,
        target_modules={"qkv_proj"},
        device=device,
        dtype=dtype,
    )
    _load_stacked_adapter(
        pool,
        uid="large",
        buffer_id=0,
        module_name="qkv_proj",
        rank=max_r,
        lora_a=torch.full((3 * max_r, hidden_size), 0.5, dtype=dtype, device=device),
        lora_b=torch.full((3 * hidden_size, max_r), 0.5, dtype=dtype, device=device),
    )
    _load_stacked_adapter(
        pool,
        uid="small",
        buffer_id=0,
        module_name="qkv_proj",
        rank=small_r,
        lora_a=torch.randn(3 * small_r, hidden_size, dtype=dtype, device=device) * 0.1,
        lora_b=torch.randn(3 * hidden_size, small_r, dtype=dtype, device=device) * 0.1,
    )

    x_static = torch.randn(2, hidden_size, dtype=dtype, device=device)
    offsets = torch.tensor(
        [0, hidden_size, 2 * hidden_size, 3 * hidden_size], dtype=torch.int32
    )
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=2,
        input_ids=torch.zeros((2,), dtype=torch.int32, device=device),
        req_pool_indices=None,
        seq_lens=torch.ones((2,), dtype=torch.int32, device=device),
        out_cache_loc=None,
        seq_lens_sum=2,
    )
    backend = TorchNativeLoRABackend(max_loras_per_batch=2, device=device)
    a_buf, b_buf = pool.A_buffer["qkv_proj"][0], pool.B_buffer["qkv_proj"][0]

    backend.prepare_lora_batch(
        forward_batch, [0, 0], [small_r, 0], [1.0, 0.0], use_cuda_graph=False
    )
    out_eager = backend.run_qkv_lora(x_static, a_buf, b_buf, None, offsets, hidden_size)

    backend.init_decode_cuda_graph_batch_info(
        max_bs_in_cuda_graph=2, num_tokens_per_req=1
    )
    backend.prepare_lora_batch(
        forward_batch, [0, 0], [small_r, 0], [1.0, 0.0], use_cuda_graph=True
    )
    out_captured = _capture_and_replay_qkv(
        backend, x_static, a_buf, b_buf, offsets, hidden_size
    )

    assert torch.allclose(out_captured, out_eager, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
