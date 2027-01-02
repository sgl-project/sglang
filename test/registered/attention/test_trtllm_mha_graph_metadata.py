"""Correctness tests for the fused TRTLLM-MHA cuda-graph metadata kernel.

Validates the single-launch triton kernel against a pure-aten reference that
mirrors the exact semantics of the triton port: cache_seqlens / cu_seqlens_k /
cu_seqlens_q (all 3 q-modes) / page_table / swa_page_table / swa_out_cache_loc,
with the SWA -1 sentinel guard.
"""

import contextlib
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

import sglang.srt.layers.attention.trtllm_mha_backend as trtllm_mha_backend
from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import (
    Q_MODE_CUMSUM,
    Q_MODE_NONE,
    Q_MODE_STRIDED,
    update_draft_step_seqlens,
    update_trtllm_mha_graph_metadata,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.trtllm_mha_backend import (
    VERIFY_PER_POSITION_WINDOW,
    VERIFY_SHARED_WINDOW,
    TRTLLMHAAttnBackend,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

# trtllm_mha kernels are sm100-only; run this kernel-unit test on Blackwell.
register_cuda_ci(est_time=24, stage="base-b", runner_config="4-gpu-b200")

DEVICE = "cuda"
PAGE_SIZE = 128


def _routed(pool):
    """A stand-in pool whose layers its own plain router hands out."""
    pool.start_layer, pool.layer_transfer_counter = 0, None
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


@pytest.fixture
def make_xqa_backend(monkeypatch):
    def parent_init(self, model_runner, *args, **kwargs):
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = model_runner.req_to_token_pool.row_width
        self.kv_cache_quant_method = SimpleNamespace(
            resolve_attention_access=lambda *args: SimpleNamespace(
                kind=trtllm_mha_backend.KVCacheAttentionAccessKind.PLAIN
            )
        )
        self.runner_ids = SimpleNamespace(is_fused_draft=False)

    monkeypatch.setattr(
        trtllm_mha_backend.FlashInferAttnBackend, "__init__", parent_init
    )
    monkeypatch.setattr(
        trtllm_mha_backend, "resolve_window_kv_pool", lambda *args: None
    )
    monkeypatch.setattr(
        trtllm_mha_backend,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1, attn_dcp_size=1, attn_dcp_rank=0),
    )
    monkeypatch.setattr(trtllm_mha_backend, "DEFAULT_WORKSPACE_SIZE_MB", 1)
    monkeypatch.setattr(
        trtllm_mha_backend, "get_buffer", lambda name, factory: factory()
    )
    monkeypatch.setattr(
        trtllm_mha_backend,
        "make_persistent_multi_ctas_kv_counter_buffer",
        lambda *a, **k: None,
    )

    def make(draft_len, is_xqa=True, modules=()):
        monkeypatch.setattr(
            trtllm_mha_backend,
            "get_spec",
            lambda: SimpleNamespace(
                speculative_eagle_topk=1, speculative_num_draft_tokens=draft_len
            ),
        )
        monkeypatch.setattr(
            trtllm_mha_backend,
            "get_platform",
            lambda: SimpleNamespace(is_sm90=is_xqa, is_sm120=False),
        )
        runner = SimpleNamespace(
            prefill_attention_backend_str="trtllm_mha",
            decode_attention_backend_str="trtllm_mha",
            model_config=SimpleNamespace(
                context_len=128, hidden_size=8, num_attention_heads=2, head_dim=4
            ),
            kv_cache_dtype=torch.bfloat16,
            dtype=torch.bfloat16,
            page_size=32,
            req_to_token_pool=SimpleNamespace(size=4, row_width=128, req_to_token=None),
            device="cpu",
            max_running_requests=4,
            model=SimpleNamespace(modules=lambda: list(modules)),
            is_draft_worker=False,
            server_args=SimpleNamespace(enable_megakernel=False),
        )
        return TRTLLMHAAttnBackend(runner)

    return make


@pytest.mark.parametrize("draft_len", [1, 8, 16, 17, 31, 32, 33, 63, 64, 65])
def test_xqa_causal_mask_packing(make_xqa_backend, draft_len):
    mask = make_xqa_backend(draft_len)._xqa_spec_dec_mask
    assert mask.dtype == torch.uint16
    assert mask.shape == (5, draft_len, (draft_len + 31) // 32 * 2)
    assert mask.is_contiguous()
    positions = torch.arange(mask.shape[2] * 16)
    unpacked = (mask.to(torch.int64)[..., positions // 16] >> (positions % 16)) & 1
    expected = positions[None, :] <= torch.arange(draft_len)[:, None]
    torch.testing.assert_close(unpacked.bool(), expected.expand(mask.shape[0], -1, -1))


@pytest.mark.parametrize("draft_len,is_xqa", [(None, True), (8, False)])
def test_xqa_mask_not_allocated_when_unused(make_xqa_backend, draft_len, is_xqa):
    assert make_xqa_backend(draft_len, is_xqa)._xqa_spec_dec_mask is None


def _run_decode_mode_extend(
    backend,
    monkeypatch,
    *,
    mode,
    width,
    decode,
    shares_verify_window=False,
    **layer_overrides,
):
    bs = 5
    seq_lens = torch.tensor([30, 10, 50, 20, 40], dtype=torch.int32)
    page_table = torch.arange(bs, dtype=torch.int32)[:, None]
    backend.forward_metadata = SimpleNamespace(
        is_ragged_verify=False,
        max_seq_len_q=width,
        cache_seqlens_int32=seq_lens,
        shares_verify_window=shares_verify_window,
    )
    backend.token_to_kv_pool = _routed(
        SimpleNamespace(get_kv_buffer=lambda _: (None, None))
    )
    backend._should_use_fused_fp8_path = lambda *a: False
    backend._reshape_paged_kv_cache = lambda *a: (None, None)
    backend._get_bmm_scales = lambda *a: (1.0, 1.0)
    backend._get_layer_page_table = lambda *a: page_table
    monkeypatch.setattr(trtllm_mha_backend, "is_cp_active", lambda _: False)
    monkeypatch.setattr(
        trtllm_mha_backend,
        "flashinfer",
        SimpleNamespace(
            decode=SimpleNamespace(trtllm_batch_decode_with_kv_cache=decode)
        ),
        raising=False,
    )
    q = (
        torch.arange(bs * width * 8, dtype=torch.float32)
        .to(torch.bfloat16)
        .view(-1, 2, 4)
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        head_dim=4,
        sliding_window_size=-1,
        attn_type=trtllm_mha_backend.AttentionType.DECODER,
    )
    vars(layer).update(layer_overrides)
    fb = SimpleNamespace(out_cache_loc=None, forward_mode=mode, batch_size=bs)
    out = backend.forward_extend(q, None, None, layer, fb, save_kv_cache=False)
    return q, out


@pytest.mark.parametrize("splits", [1, 2, 8])
@pytest.mark.parametrize(
    "is_xqa,mode,width,masked",
    [
        (True, ForwardMode.TARGET_VERIFY, 8, True),
        (False, ForwardMode.TARGET_VERIFY, 8, False),
        (True, ForwardMode.TARGET_VERIFY, 1, False),
        (True, ForwardMode.DRAFT_EXTEND_V2, 1, False),
        (True, ForwardMode.DRAFT_EXTEND_V2, 8, True),
    ],
)
def test_xqa_verify_mask_forwarding(
    make_xqa_backend, monkeypatch, splits, is_xqa, mode, width, masked
):
    """XQA needs the draft-block mask whenever q_len > 1, draft extend included."""
    backend = make_xqa_backend(width, is_xqa)
    backend.decode_seq_len_splits = splits
    calls = []

    def decode(**kwargs):
        calls.append(kwargs)
        group_bs = kwargs["seq_lens"].numel()
        mask = kwargs.get("mask")
        if masked:
            assert mask.shape == (group_bs, width, 2)
            assert mask.data_ptr() == backend._xqa_spec_dec_mask.data_ptr()
        else:
            assert mask is None
        return kwargs["query"] + 1

    q, out = _run_decode_mode_extend(
        backend, monkeypatch, mode=mode, width=width, decode=decode
    )
    torch.testing.assert_close(out, (q + 1).view(-1, 8))
    assert len(calls) == min(splits, q.shape[0] // width)


@pytest.mark.parametrize(
    "is_xqa,mode,expected_q_dtype",
    [
        (True, ForwardMode.TARGET_VERIFY, torch.bfloat16),
        (True, ForwardMode.DRAFT_EXTEND_V2, torch.bfloat16),
        (False, ForwardMode.DRAFT_EXTEND_V2, torch.float8_e4m3fn),
    ],
)
def test_decode_mode_query_dtype_with_fp8_kv(
    make_xqa_backend, monkeypatch, is_xqa, mode, expected_q_dtype
):
    """With FP8 KV, XQA verify and draft extend keep Q bf16; trtllm-gen casts to FP8."""
    width = 8
    backend = make_xqa_backend(width, is_xqa)
    backend.data_type = torch.float8_e4m3fn
    backend.decode_seq_len_splits = 1
    query_dtypes = []

    def decode(**kwargs):
        query_dtypes.append(kwargs["query"].dtype)
        return torch.zeros(kwargs["query"].shape, dtype=kwargs["out_dtype"])

    _run_decode_mode_extend(backend, monkeypatch, mode=mode, width=width, decode=decode)
    assert query_dtypes == [expected_q_dtype]


def _encoder_only_layer(window):
    return SimpleNamespace(
        attn_type=trtllm_mha_backend.AttentionType.ENCODER_ONLY,
        sliding_window_size=window,
    )


def test_bidirectional_window_verify_layers_set_the_expansion_policy(make_xqa_backend):
    all_sliding = make_xqa_backend(
        8, modules=[_encoder_only_layer(255), _encoder_only_layer(127)]
    )
    assert all_sliding.expand_encoder_only_verify
    assert all_sliding._per_position_verify_window == 127
    assert not all_sliding._expands_every_encoder_only_verify

    # A full-attention ENCODER_ONLY layer reads the expanded rows on every verify.
    mixed = make_xqa_backend(
        8, modules=[_encoder_only_layer(255), _encoder_only_layer(-1)]
    )
    assert mixed._per_position_verify_window == 255
    assert mixed._expands_every_encoder_only_verify

    causal = make_xqa_backend(8)
    assert causal._per_position_verify_window is None
    assert causal.get_decode_graph_variants(ForwardMode.TARGET_VERIFY, 8) is None


@pytest.mark.parametrize("shares_verify_window", [True, False])
def test_bidirectional_window_verify_shares_a_window_only_when_told(
    make_xqa_backend, monkeypatch, shares_verify_window
):
    """One shared-window call while every KV fits the window, else one call
    per block position with that position's window."""
    width, window = 8, 15
    backend = make_xqa_backend(width, is_xqa=False)
    windows = []

    def decode(**kwargs):
        windows.append(kwargs["window_left"])
        return kwargs["query"] + 1

    q, out = _run_decode_mode_extend(
        backend,
        monkeypatch,
        mode=ForwardMode.TARGET_VERIFY,
        width=width,
        decode=decode,
        shares_verify_window=shares_verify_window,
        attn_type=trtllm_mha_backend.AttentionType.ENCODER_ONLY,
        sliding_window_size=window,
        tp_k_head_num=1,
    )
    torch.testing.assert_close(out, (q + 1).view(-1, 8))
    assert windows == (
        [window]
        if shares_verify_window
        else [window + width - 1 - i for i in range(width)]
    )


@pytest.mark.parametrize(
    "explicit_bytes", [None, 8 * 1024 * 1024], ids=["default", "explicit_8MiB"]
)
def test_fmha_v2_prefill_workspace_skips_xqa_semaphores(
    make_xqa_backend, monkeypatch, explicit_bytes
):
    # XQA decode keeps its multi-block semaphores in the first 8 MiB of the
    # workspace and needs them zero at launch; fmha_v2 prefill, sharing the
    # buffer, leaves its tile counters at the base of what it is handed.
    monkeypatch.setattr(trtllm_mha_backend, "DEFAULT_WORKSPACE_SIZE_MB", 16)
    configured = explicit_bytes or 16 * 1024 * 1024
    with (
        envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.override(explicit_bytes)
        if explicit_bytes is not None
        else contextlib.nullcontext()
    ):
        backend = make_xqa_backend(None)
    heads, head_dim, bs = 2, 4, 2
    seq_lens = torch.tensor([30, 10], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 30, 40], dtype=torch.int32)
    backend.forward_metadata = trtllm_mha_backend.TRTLLMMHAMetadata(
        cache_seqlens_int32=seq_lens,
        max_seq_len_q=30,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        page_table=torch.arange(bs, dtype=torch.int32)[:, None],
    )
    kv = torch.zeros(bs * backend.page_size, heads, head_dim, dtype=torch.bfloat16)
    backend.token_to_kv_pool = _routed(
        SimpleNamespace(get_kv_buffer=lambda _: (kv, kv))
    )
    monkeypatch.setattr(trtllm_mha_backend, "is_cp_active", lambda _: False)
    workspaces = {}

    def decode(**kwargs):
        workspaces["xqa"] = kwargs["workspace_buffer"]
        return torch.zeros_like(kwargs["query"])

    def prefill(qkv, **kwargs):
        workspaces["fmha_v2"] = kwargs["workspace_buffer"]
        return torch.zeros_like(qkv[0])

    monkeypatch.setattr(
        trtllm_mha_backend,
        "flashinfer",
        SimpleNamespace(
            decode=SimpleNamespace(trtllm_batch_decode_with_kv_cache=decode),
            prefill=SimpleNamespace(trtllm_fmha_v2_prefill=prefill),
        ),
        raising=False,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        tp_k_head_num=heads,
        tp_v_head_num=heads,
        head_dim=head_dim,
        scaling=1.0,
        sliding_window_size=-1,
        attn_type=trtllm_mha_backend.AttentionType.DECODER,
    )
    q = torch.zeros(40, heads * head_dim, dtype=torch.bfloat16)
    extend = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, batch_size=bs, _attn_output=None
    )
    backend.forward_extend(q, None, None, layer, extend, save_kv_cache=False)
    decode_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=bs)
    backend.forward_decode(q[:bs], None, None, layer, decode_batch, save_kv_cache=False)

    semaphores = workspaces["xqa"].data_ptr()
    fmha_v2 = workspaces["fmha_v2"]
    start = fmha_v2.data_ptr()
    end = start + fmha_v2.numel() * fmha_v2.element_size()
    # The semaphores come on top of the configured size, so fmha_v2 keeps all of it.
    assert end - start == configured
    assert end <= semaphores or start >= semaphores + 8 * 1024 * 1024, (
        f"fmha_v2 workspace [{start - semaphores}, {end - semaphores}) overlaps "
        "XQA's semaphores [0, 8 MiB)"
    )


@pytest.mark.parametrize(
    "host_lens_live,pool_pages,copied_pages",
    [
        # The rows' own 3 + 1 pages, not the pool.
        (True, 64, 4),
        # No live host lens (seq_lens_sum is None): the whole pool.
        (False, 64, 64),
        # The batch's pages are no fewer than the pool's: the whole pool.
        (True, 4, 4),
    ],
)
def test_fmha_v2_prefill_copies_only_the_batch_pages(
    make_xqa_backend, monkeypatch, host_lens_live, pool_pages, copied_pages
):
    backend = make_xqa_backend(None)
    page_size, heads, head_dim = backend.page_size, 2, 4
    seq_lens = torch.tensor([70, 20], dtype=torch.int32)
    row_pages = [[3, 1, 0], [2]]
    # Past each row's last page the table is unwritten.
    page_table = torch.full((2, 4), 1 << 20, dtype=torch.int32)
    for row, pages in enumerate(row_pages):
        page_table[row, : len(pages)] = torch.tensor(pages)
    # V before K in one buffer: never the fused-halves layout fmha_v2 reads
    # without a copy, so the prefill takes the copy path.
    v, k = torch.randn(2, pool_pages * page_size, heads, head_dim).to(torch.bfloat16)
    backend.token_to_kv_pool = _routed(SimpleNamespace(get_kv_buffer=lambda _: (k, v)))

    backend.runner_ids = SimpleNamespace(
        read_table=lambda plan, rows: SimpleNamespace(
            ids=page_table, is_translated=True
        ),
        space=lambda kind: None,
    )
    backend.use_sliding_window_kv_pool = False
    monkeypatch.setattr(trtllm_mha_backend, "is_cp_active", lambda _: False)
    calls = []

    def prefill(qkv, **kwargs):
        calls.append((qkv[1], kwargs["block_tables"]))
        return torch.zeros_like(qkv[0])

    monkeypatch.setattr(
        trtllm_mha_backend,
        "flashinfer",
        SimpleNamespace(prefill=SimpleNamespace(trtllm_fmha_v2_prefill=prefill)),
        raising=False,
    )
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        spec_info=None,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.long(),
        seq_lens_sum=int(seq_lens.sum()) if host_lens_live else None,
        extend_seq_lens_cpu=seq_lens.tolist(),
        extend_prefix_lens_cpu=[0, 0],
        req_pool_indices=torch.arange(2),
        iteration_ids=None,
        _attn_output=None,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        tp_k_head_num=heads,
        tp_v_head_num=heads,
        head_dim=head_dim,
        scaling=1.0,
        sliding_window_size=-1,
        attn_type=trtllm_mha_backend.AttentionType.DECODER,
    )
    backend.init_forward_metadata(fb)
    q = torch.zeros(int(seq_lens.sum()), heads * head_dim, dtype=torch.bfloat16)
    backend.forward_extend(q, None, None, layer, fb, save_kv_cache=False)

    assert len(calls) == 1
    paged_kv, block_tables = calls[0]
    assert paged_kv.shape == (copied_pages, 2, page_size, heads, head_dim)
    if copied_pages < pool_pages:
        # A compact copy's table addresses the copy, past a row's last page too.
        assert int(block_tables.max()) < copied_pages
    k_pages = k.view(pool_pages, page_size, heads, head_dim)
    v_pages = v.view(pool_pages, page_size, heads, head_dim)
    for row, pages in enumerate(row_pages):
        for col, page in enumerate(pages):
            block = block_tables[row, col]
            assert torch.equal(paged_kv[block, 0], k_pages[page])
            assert torch.equal(paged_kv[block, 1], v_pages[page])


class _LiveBytes(TorchDispatchMode):
    """Peak bytes held by the tensors the dispatched ops allocate."""

    def __init__(self):
        super().__init__()
        self.live = self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        given = {
            t.untyped_storage().data_ptr()
            for t in pytree.tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        out = func(*args, **kwargs)
        for t in pytree.tree_leaves(out):
            if (
                isinstance(t, torch.Tensor)
                and t.untyped_storage().data_ptr() not in given
            ):
                nbytes = t.untyped_storage().nbytes()
                self.live += nbytes
                self.peak = max(self.peak, self.live)
                weakref.finalize(t, self._release, nbytes)
        return out

    def _release(self, nbytes):
        self.live -= nbytes


@pytest.mark.parametrize("strided", [False, True], ids=["packed_pool", "strided_pool"])
@pytest.mark.parametrize("pool_fraction", [0.5, 0.75, 0.97])
def test_fmha_v2_prefill_copy_peaks_at_its_own_size(
    make_xqa_backend, strided, pool_fraction
):
    """Bug regression: gathering K and V apart and then stacking them held the
    batch's pages twice, more than the whole-pool copy once they pass half of it."""
    backend = make_xqa_backend(None)
    page_size, heads, head_dim, pool_pages = backend.page_size, 2, 16, 64
    batch_pages = int(pool_pages * pool_fraction)
    row_lens = [batch_pages // 2, batch_pages - batch_pages // 2]
    perm = torch.randperm(pool_pages)
    row_pages = [perm[: row_lens[0]], perm[row_lens[0] : batch_pages]]
    page_table = torch.full((2, max(row_lens)), 1 << 20, dtype=torch.int32)
    for row, pages in enumerate(row_pages):
        page_table[row, : len(pages)] = pages.to(torch.int32)
    shape = (pool_pages, page_size, heads, head_dim)
    if strided:
        kv = torch.randn(pool_pages, 2, *shape[1:]).to(torch.bfloat16)
        k, v = kv[:, 0], kv[:, 1]
    else:
        k = torch.randn(shape).to(torch.bfloat16)
        v = torch.randn_like(k)
    # A partial last page still counts whole.
    seq_lens = torch.tensor([n * page_size - 3 for n in row_lens], dtype=torch.int32)
    metadata = trtllm_mha_backend.TRTLLMMHAMetadata(cache_seqlens_int32=seq_lens)
    backend._init_fmha_v2_batch_pages(
        metadata,
        SimpleNamespace(seq_lens_cpu=seq_lens.long(), seq_lens_sum=int(seq_lens.sum())),
    )
    backend.forward_metadata = metadata

    with _LiveBytes() as live:
        paged_kv, block_table = backend._fmha_v2_paged_kv(k, v, page_table)

    copy_bytes = paged_kv.numel() * paged_kv.element_size()
    page_bytes = copy_bytes // (2 * batch_pages)
    assert paged_kv.shape[0] == batch_pages
    assert live.peak < copy_bytes + page_bytes
    assert live.peak < 2 * k.numel() * k.element_size()
    for row, pages in enumerate(row_pages):
        blocks = block_table[row, : len(pages)].long()
        assert torch.equal(paged_kv[blocks, 0], k[pages])
        assert torch.equal(paged_kv[blocks, 1], v[pages])


@pytest.mark.parametrize(
    "max_running_requests,max_draft_tokens,max_cuda_graph_bs,expected",
    [
        (32, None, None, 32),
        (32, 0, 16, 32),
        (32, 4, 64, 256),
        (7, 16, 4, 112),
    ],
)
def test_native_nvfp4_output_capacity_includes_verify_width(
    max_running_requests, max_draft_tokens, max_cuda_graph_bs, expected
):
    assert (
        trtllm_mha_backend._native_fp4_decode_output_capacity(
            max_running_requests, max_draft_tokens, max_cuda_graph_bs
        )
        == expected
    )


@pytest.mark.parametrize(
    "max_context_len,max_prefill_tokens,chunked_prefill_limit,expected",
    [
        (4096, 8192, 0, 8192),
        (8192, 4096, 0, 8192),
        (8192, 16384, 2048, 2048),
    ],
)
def test_native_nvfp4_output_capacity_includes_unchunked_batch(
    max_context_len, max_prefill_tokens, chunked_prefill_limit, expected
):
    assert (
        trtllm_mha_backend._native_fp4_prefill_output_capacity(
            max_context_len, max_prefill_tokens, chunked_prefill_limit
        )
        == expected
    )


def _make_backend_for_hook_test(speculative_num_draft_tokens=None):
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.device = torch.device("cpu")
    backend.max_kv_len = 1024
    backend.page_size = PAGE_SIZE
    backend.max_num_pages = 8
    backend.req_to_token = torch.zeros(4, 1024, dtype=torch.int32)
    backend.use_sliding_window_kv_pool = False
    backend.use_fmha_v2 = False
    backend._swa_kv_pool = None
    backend._swa_full_to_swa_mapping = None
    backend.dcp_size = 1
    backend.dcp_rank = 0
    backend.speculative_step_id = 0
    backend.speculative_num_draft_tokens = speculative_num_draft_tokens
    backend.expand_encoder_only_verify = False
    backend.decode_cuda_graph_metadata = {}
    backend.target_verify_metadata = {}
    backend.draft_extend_metadata = {}
    # Passthrough source (static pool): every unified-arm branch stays off,
    # matching the real __init__'s parent binding.
    backend.runner_ids = RunnerIds(
        req_to_token=backend.req_to_token,
        token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        ),
        page_size=PAGE_SIZE,
        device="cpu",
    )
    backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
    return backend


@pytest.mark.parametrize(
    "uses_genmha,prefill_native,decode_native,forward_mode,expected",
    [
        (True, True, True, ForwardMode.EXTEND, True),
        (True, True, True, ForwardMode.TARGET_VERIFY, True),
        # Hybrid mode=decode routes target verification into the decode child.
        (True, False, True, ForwardMode.TARGET_VERIFY, True),
        (True, False, True, ForwardMode.EXTEND, False),
        # SM120 XQA has native access metadata but not the physical GenMHA layout.
        (False, False, True, ForwardMode.TARGET_VERIFY, False),
    ],
)
def test_extend_selects_native_nvfp4_layout_per_call(
    uses_genmha, prefill_native, decode_native, forward_mode, expected
):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.uses_trtllm_gen_native_fp4 = uses_genmha
    backend.prefill_uses_native_fp4 = prefill_native
    backend.decode_uses_native_fp4 = decode_native

    forward_batch = SimpleNamespace(forward_mode=forward_mode)
    assert backend._forward_extend_uses_native_fp4(forward_batch) is expected


def test_cuda_graph_metadata_launch_runs_in_graph_hook(monkeypatch):
    calls = []

    def fake_update(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(
        trtllm_mha_backend, "update_trtllm_mha_graph_metadata", fake_update
    )
    backend = _make_backend_for_hook_test()
    fb = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.arange(2, dtype=torch.int64),
        seq_lens=torch.ones(2, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        ragged_verify_layout=None,
        spec_info=None,
        positions=torch.arange(2, dtype=torch.int64),
        out_cache_loc=torch.arange(2, dtype=torch.int64),
    )

    backend.init_forward_metadata_out_graph(fb, in_capture=True)
    assert calls == []
    assert backend.forward_metadata is backend.decode_cuda_graph_metadata[2]

    backend.init_forward_metadata_in_graph(fb)
    assert len(calls) == 1
    assert calls[0]["out_cache_loc"] is fb.out_cache_loc

    calls.clear()
    backend.init_forward_metadata_out_graph(fb)
    assert calls == []
    assert backend.forward_metadata is backend.decode_cuda_graph_metadata[2]


def test_draft_extend_in_graph_uses_captured_static_q_stride(monkeypatch):
    calls = []

    def fake_update(**kwargs):
        calls.append(kwargs)

    class ExplodingAcceptTokens:
        def __getitem__(self, key):
            raise AssertionError("in-graph metadata must not inspect accept tokens")

    monkeypatch.setattr(
        trtllm_mha_backend, "update_trtllm_mha_graph_metadata", fake_update
    )
    backend = _make_backend_for_hook_test(speculative_num_draft_tokens=4)
    fb = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.arange(2, dtype=torch.int64),
        seq_lens=torch.ones(2, dtype=torch.int32),
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        ragged_verify_layout=None,
        spec_info=SimpleNamespace(
            num_tokens_per_req=4,
            num_accept_tokens=ExplodingAcceptTokens(),
        ),
        positions=torch.arange(8, dtype=torch.int64),
        out_cache_loc=torch.arange(8, dtype=torch.int64),
    )

    backend.init_forward_metadata_out_graph(fb, in_capture=True)
    # The in-graph body must use the captured static stride, not replay-time state.
    fb.spec_info.num_tokens_per_req = 0
    backend.init_forward_metadata_in_graph(fb)

    assert len(calls) == 1
    assert calls[0]["q_mode"] == Q_MODE_STRIDED
    assert calls[0]["q_stride"] == 4


def test_dcp_decode_returns_lse_and_merges_base2(make_xqa_backend, monkeypatch):
    monkeypatch.setattr(
        trtllm_mha_backend,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_tp_size=1,
            attn_dcp_size=4,
            attn_dcp_rank=1,
            dcp_group=SimpleNamespace(world_size=4),
        ),
    )
    backend = make_xqa_backend(None, is_xqa=False)
    backend.decode_seq_len_splits = 8
    kernel_calls = []
    merge_calls = []
    events = []

    def fake_decode(**kwargs):
        kernel_calls.append(kwargs)
        query = kwargs["query"]
        return (
            torch.zeros_like(query),
            torch.zeros(query.shape[:2], dtype=torch.float32),
        )

    def fake_fixup(out, lse, kv_lens, cum_seq_lens, max_q_len):
        events.append(("fixup", out, lse, kv_lens, cum_seq_lens, max_q_len))

    def fake_merge(out, lse, group, **kwargs):
        events.append(("merge", out, lse))
        merge_calls.append((lse, group, kwargs))
        return out[:, : out.shape[1] // group.world_size]

    monkeypatch.setattr(
        trtllm_mha_backend,
        "flashinfer",
        SimpleNamespace(
            decode=SimpleNamespace(trtllm_batch_decode_with_kv_cache=fake_decode)
        ),
        raising=False,
    )
    monkeypatch.setattr(trtllm_mha_backend, "cp_lse_ag_out_rs_mha", fake_merge)
    monkeypatch.setattr(trtllm_mha_backend, "fixup_zero_kv_rows", fake_fixup)

    batch_size, num_heads, head_dim = 2, 16, 256
    # Rank 1 owns no key of a one-token request: its rows must be neutralised
    # before the cross-rank merge.
    local_lens = torch.tensor([0, 513], dtype=torch.int32)
    backend.forward_metadata = SimpleNamespace(
        cu_seqlens_q=torch.arange(batch_size + 1, dtype=torch.int32)
    )
    query = torch.zeros(batch_size, num_heads, head_dim, dtype=torch.bfloat16)
    output = backend._run_fixed_q_len_decode(
        query,
        (torch.empty(0), torch.empty(0)),
        torch.zeros(batch_size, 1, dtype=torch.int32),
        local_lens,
        bmm1_scale=0.125,
        bmm2_scale=1.0,
        window_left=-1,
        sinks=None,
    )

    assert output.shape == (batch_size, num_heads // 4, head_dim)
    assert len(kernel_calls) == 1
    call = kernel_calls[0]
    assert "cp_world" not in call and "causal_seqlens_kv_global" not in call
    assert call["max_seq_len"] == backend.dcp_max_context_len
    assert call["return_lse"] is True
    assert len(merge_calls) == 1
    assert merge_calls[0][2] == {"is_lse_base_on_e": False}
    (fixup, merge) = events
    assert fixup[0] == "fixup" and merge[0] == "merge"
    assert fixup[1] is merge[1] and fixup[2] is merge[2]
    assert fixup[3] is local_lens and fixup[5] == 1
    assert fixup[4] is backend.forward_metadata.cu_seqlens_q


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_dcp_hands_no_fused_kv_write_target(dcp_size):
    backend = _make_backend_for_hook_test()
    backend.dcp_size = dcp_size
    backend.data_type = torch.float8_e4m3fn
    backend.is_xqa_impl = False
    backend._default_kv_scale = torch.ones(1)
    cache = torch.zeros(64, 2, 4, dtype=torch.float8_e4m3fn)
    backend.token_to_kv_pool = _routed(
        SimpleNamespace(get_kv_buffer=lambda _: (cache, cache))
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_k_head_num=2,
        tp_v_head_num=2,
        head_dim=4,
        v_head_dim=4,
        k_scale=None,
        v_scale=None,
    )
    fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, out_cache_loc=torch.arange(4))
    target = backend.fused_kv_write_target(layer, fb)
    assert (target is None) == (dcp_size > 1)


@pytest.mark.parametrize("num_rows, capturing", [(4, False), (6, False), (6, True)])
def test_dcp_decode_uses_graph_out_buffers_only_when_rows_fit(
    make_xqa_backend, monkeypatch, num_rows, capturing
):
    monkeypatch.setattr(
        trtllm_mha_backend,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_tp_size=1,
            attn_dcp_size=4,
            attn_dcp_rank=1,
            dcp_group=SimpleNamespace(world_size=4),
        ),
    )
    monkeypatch.setattr(
        trtllm_mha_backend, "is_device_stream_capturing", lambda _device: capturing
    )
    backend = make_xqa_backend(None, is_xqa=False)
    num_heads, head_dim, graph_rows = 16, 256, 4
    backend.dcp_cuda_graph_out_buffer = torch.empty(
        graph_rows, num_heads, head_dim, dtype=torch.bfloat16
    )
    backend.dcp_cuda_graph_lse_buffer = torch.empty(graph_rows, num_heads)
    kernel_calls = []

    def fake_decode(**kwargs):
        kernel_calls.append(kwargs)
        query, out = kwargs["query"], kwargs["out"]
        assert out is None or out.shape == query.shape
        return (
            torch.zeros_like(query) if out is None else out,
            torch.zeros(query.shape[:2], dtype=torch.float32),
        )

    monkeypatch.setattr(
        trtllm_mha_backend,
        "flashinfer",
        SimpleNamespace(
            decode=SimpleNamespace(trtllm_batch_decode_with_kv_cache=fake_decode)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        trtllm_mha_backend,
        "cp_lse_ag_out_rs_mha",
        lambda out, lse, group, **kwargs: out[:, : out.shape[1] // group.world_size],
    )
    monkeypatch.setattr(trtllm_mha_backend, "fixup_zero_kv_rows", lambda *args: None)
    backend.forward_metadata = SimpleNamespace(cu_seqlens_q=None)

    def decode():
        return backend._run_fixed_q_len_decode(
            torch.zeros(num_rows, num_heads, head_dim, dtype=torch.bfloat16),
            (torch.empty(0), torch.empty(0)),
            torch.zeros(num_rows, 1, dtype=torch.int32),
            torch.full((num_rows,), 257, dtype=torch.int32),
            bmm1_scale=0.125,
            bmm2_scale=1.0,
            window_left=-1,
            sinks=None,
        )

    if capturing:
        with pytest.raises(RuntimeError, match="CUDA Graph buffer"):
            decode()
        return
    assert decode().shape == (num_rows, num_heads // 4, head_dim)
    (call,) = kernel_calls
    if num_rows <= graph_rows:
        assert call["out"].data_ptr() == backend.dcp_cuda_graph_out_buffer.data_ptr()
        assert call["lse"].data_ptr() == backend.dcp_cuda_graph_lse_buffer.data_ptr()
    else:
        assert call["out"] is None and "lse" not in call
        assert call["out_dtype"] == torch.bfloat16


def _translate_through_a_moving_page_map(backend):
    """Give the backend a translating pool whose virtual->physical page map the
    test rewrites before every replay, so a page-table column the refill missed
    still holds an earlier replay's page."""
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

    rows, width = backend.req_to_token.shape
    # Row r holds virtual pages r * width / PAGE_SIZE + 1, ...; page 0 is the sink.
    backend.req_to_token.copy_(
        torch.arange(rows * width, dtype=torch.int32).view(rows, width) + PAGE_SIZE
    )
    v2p = torch.zeros(rows * width // PAGE_SIZE + 1, dtype=torch.int64)
    runner_ids = RunnerIds.__new__(RunnerIds)
    runner_ids.req_to_token = backend.req_to_token
    runner_ids.page_size = PAGE_SIZE
    runner_ids.device = "cpu"
    runner_ids.is_translating = True
    runner_ids.defer_read_translate = False
    runner_ids._capture_page_size = PAGE_SIZE
    runner_ids._full_v2p_table = v2p
    runner_ids._spaces = {
        IdSpaceKind.FULL: IdSpace(
            key=(IdSpaceKind.FULL, "test"), write=lambda ids: ids, read_v2p=v2p
        )
    }
    runner_ids._role_sub_pools = {}
    runner_ids._rows = torch.arange(rows, dtype=torch.int64)
    backend.runner_ids = runner_ids
    return v2p


def _move_every_page(v2p, replay):
    v2p[1:] = torch.arange(1, v2p.numel()) + 1000 * replay


def _assert_reads_only_current_pages(backend, v2p, bs=2, page_table=None):
    metadata = backend.forward_metadata
    if page_table is None:
        page_table = metadata.page_table
    for row, length in enumerate(metadata.cache_seqlens_int32[:bs].tolist()):
        pages = -(-length // PAGE_SIZE)
        first_tokens = backend.req_to_token[row, : pages * PAGE_SIZE : PAGE_SIZE]
        expected = v2p[first_tokens.long() // PAGE_SIZE].to(torch.int32)
        stale = (page_table[row, :pages] != expected).nonzero().flatten()
        assert stale.numel() == 0, (
            f"row {row} reads {length} tokens ({pages} pages), but page-table "
            f"columns {stale.tolist()} hold another replay's pages"
        )


def _graph_batch(
    seq_lens, forward_mode, spec_info, tokens_per_req, ragged_verify_layout=None
):
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    bs = seq_lens.numel()
    return SimpleNamespace(
        batch_size=bs,
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone(),
        forward_mode=forward_mode,
        spec_info=spec_info,
        ragged_verify_layout=ragged_verify_layout,
        positions=torch.arange(bs * tokens_per_req, dtype=torch.int64),
        # The window it writes; the reads under test do not depend on its ids.
        out_cache_loc=torch.zeros(bs * tokens_per_req, dtype=torch.int64),
    )


def _replay_and_check_every_read(
    monkeypatch,
    backend,
    batch,
    bind_plan,
    replays=([5, 9], [300, 3], [129, 700]),
):
    # The recorded kernel writes cache_seqlens = seq_lens + offset only when the
    # graph runs, which is after replay-prep has refilled the page table.
    def recorded_kernel(**kwargs):
        bs = kwargs["bs"]
        kwargs["cache_seqlens"][:bs].copy_(
            kwargs["seq_lens"][:bs] + kwargs["seqlen_offset"]
        )

    monkeypatch.setattr(
        trtllm_mha_backend, "update_trtllm_mha_graph_metadata", recorded_kernel
    )
    v2p = _translate_through_a_moving_page_map(backend)
    capture = batch([1, 1])
    bind_plan(backend.runner_ids, capture)
    backend.init_forward_metadata_out_graph(capture, in_capture=True)
    backend.init_forward_metadata_in_graph(capture)
    # Rows grow across page boundaries and trade lengths between replays.
    for n, seq_lens in enumerate(replays, start=1):
        _move_every_page(v2p, n)
        replay = batch(seq_lens)
        bind_plan(backend.runner_ids, replay)
        backend.init_forward_metadata_out_graph(replay)
        backend.init_forward_metadata_in_graph(replay)
        _assert_reads_only_current_pages(backend, v2p)


def test_unified_decode_replay_reads_only_this_replays_pages(monkeypatch):
    """A decode replay's page table is the plan of its own batch: the replay
    reads no page an earlier replay refilled."""

    def batch(seq_lens):
        return _graph_batch(seq_lens, ForwardMode.DECODE, None, 1)

    _replay_and_check_every_read(
        monkeypatch,
        _make_backend_for_hook_test(),
        batch,
        lambda runner_ids, fb: runner_ids.bind_own_plan(fb),
    )


def _ring_backend(monkeypatch):
    from sglang.srt.speculative.dflash_draft_ring import (
        DFlashDraftKVRing,
        draft_kv_ring_paged_rows_per_req,
    )

    def recorded_kernel(**kwargs):
        assert kwargs["page_table"] is None and kwargs["skip_page_table"]
        bs = kwargs["bs"]
        kwargs["cache_seqlens"][:bs].copy_(
            kwargs["seq_lens"][:bs] + kwargs["seqlen_offset"]
        )

    monkeypatch.setattr(
        trtllm_mha_backend, "update_trtllm_mha_graph_metadata", recorded_kernel
    )
    backend = _make_backend_for_hook_test(speculative_num_draft_tokens=8)
    backend.expand_encoder_only_verify = True
    backend.init_cuda_graph_state(max_bs=4, max_num_tokens=32)
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=255, block_size=8, page_size=PAGE_SIZE
        ),
        dcp_size=1,
        req_to_token_rows=4,
        device="cpu",
        window_left=255,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=PAGE_SIZE,
    )
    ring.min_pos.copy_(torch.tensor([0, 300, 5, 0], dtype=torch.int32))
    backend.set_draft_kv_ring(ring)
    return backend, ring


def _assert_reads_the_ring(backend, ring, req_pool_indices, seq_lens, block):
    metadata = backend.forward_metadata
    bs = len(seq_lens)
    floors = ring.min_pos[req_pool_indices].tolist()
    expected_lens = [n - f + block for n, f in zip(seq_lens, floors)]
    assert metadata.cache_seqlens_int32[:bs].tolist() == expected_lens
    cols = torch.arange(backend.max_num_pages) % ring.pages_per_req
    for row, req in enumerate(req_pool_indices.tolist()):
        expected = (1 + req * ring.pages_per_req + cols).to(torch.int32)
        assert torch.equal(metadata.page_table[row], expected)
    rows = bs * block
    assert torch.equal(
        metadata.encoder_page_table[:rows],
        metadata.page_table[:bs].repeat_interleave(block, dim=0),
    )
    assert metadata.encoder_cache_seqlens[:rows].tolist() == [
        n for n in expected_lens for _ in range(block)
    ]


def test_draft_kv_ring_graph_verify_reads_the_ring(monkeypatch):
    backend, ring = _ring_backend(monkeypatch)
    capture = _graph_batch([1, 1], ForwardMode.TARGET_VERIFY, None, 8)
    backend.init_forward_metadata_out_graph(capture, in_capture=True)
    backend.init_forward_metadata_in_graph(capture)
    for seq_lens, reqs in (([700, 310], [3, 1]), ([9, 900], [2, 0])):
        replay = _graph_batch(seq_lens, ForwardMode.TARGET_VERIFY, None, 8)
        replay.req_pool_indices = torch.tensor(reqs, dtype=torch.int64)
        backend.init_forward_metadata_out_graph(replay)
        backend.init_forward_metadata_in_graph(replay)
        _assert_reads_the_ring(backend, ring, replay.req_pool_indices, seq_lens, 8)


def test_draft_kv_ring_eager_verify_reads_the_ring(monkeypatch):
    backend, ring = _ring_backend(monkeypatch)
    seq_lens = [310, 700]
    forward_batch = _eager_batch(seq_lens, ForwardMode.TARGET_VERIFY, tokens_per_req=8)
    forward_batch.req_pool_indices = torch.tensor([1, 3], dtype=torch.int64)
    backend.runner_ids.bind_own_plan(forward_batch)
    backend.init_forward_metadata(forward_batch)
    _assert_reads_the_ring(backend, ring, forward_batch.req_pool_indices, seq_lens, 8)


def test_draft_kv_ring_other_modes_stay_inside_the_ring(monkeypatch):
    backend, ring = _ring_backend(monkeypatch)
    forward_batch = _eager_batch([1000, 20], ForwardMode.DECODE)
    backend.runner_ids.bind_own_plan(forward_batch)
    backend.init_forward_metadata(forward_batch)
    table = backend.forward_metadata.page_table
    assert backend.forward_metadata.cache_seqlens_int32.tolist() == [1000, 20]
    assert int(table.max()) < 1 + 4 * ring.pages_per_req and int(table.min()) >= 1


def _windowed_ring_backend(monkeypatch):
    """An XQA ring draft whose ENCODER_ONLY layers all slide a 255-key window."""
    backend, ring = _ring_backend(monkeypatch)
    backend._per_position_verify_window = 255
    backend._expands_every_encoder_only_verify = False
    return backend, ring


def test_bidirectional_window_verify_graph_variants(monkeypatch):
    backend, _ = _windowed_ring_backend(monkeypatch)
    variants = backend.get_decode_graph_variants(ForwardMode.TARGET_VERIFY, 8)
    assert variants.capture_labels == (VERIFY_SHARED_WINDOW, VERIFY_PER_POSITION_WINDOW)
    # Eager verify asks every step, so the policy is built once.
    assert backend.get_decode_graph_variants(ForwardMode.TARGET_VERIFY, 8) is variants

    def select(seq_lens):
        return variants.select(
            _graph_batch(seq_lens, ForwardMode.TARGET_VERIFY, None, 8)
        )

    # The window holds 256 keys and the block takes 8 of them.
    assert select([248, 3]) == VERIFY_SHARED_WINDOW
    assert select([249, 3]) == VERIFY_PER_POSITION_WINDOW
    no_host_lens = _graph_batch([3, 3], ForwardMode.TARGET_VERIFY, None, 8)
    no_host_lens.seq_lens_cpu = None
    assert variants.select(no_host_lens) == VERIFY_PER_POSITION_WINDOW
    # A DSpark draft batch carries only the scheduler's bound on its KV lengths.
    no_host_lens.max_seq_len_host = 248
    assert variants.select(no_host_lens) == VERIFY_SHARED_WINDOW
    no_host_lens.max_seq_len_host = 249
    assert variants.select(no_host_lens) == VERIFY_PER_POSITION_WINDOW

    assert backend.get_decode_graph_variants(ForwardMode.DECODE, 1) is None
    assert backend.get_decode_graph_variants(ForwardMode.TARGET_VERIFY, 1) is None
    # A window the block alone overflows never fits.
    assert backend.get_decode_graph_variants(ForwardMode.TARGET_VERIFY, 256) is None


@pytest.mark.parametrize(
    "variant,expands",
    [
        (VERIFY_SHARED_WINDOW, True),
        (VERIFY_PER_POSITION_WINDOW, False),
        (None, False),
    ],
)
def test_windowed_draft_graph_expands_rows_only_for_a_shared_window(
    monkeypatch, variant, expands
):
    backend, ring = _windowed_ring_backend(monkeypatch)
    monkeypatch.setattr(
        trtllm_mha_backend, "get_capture_attention_variant", lambda: variant
    )
    capture = _graph_batch([1, 1], ForwardMode.TARGET_VERIFY, None, 8)
    backend.init_forward_metadata_out_graph(capture, in_capture=True)
    backend.init_forward_metadata_in_graph(capture)
    assert backend.forward_metadata.shares_verify_window == expands

    seq_lens = [240, 12]
    replay = _graph_batch(seq_lens, ForwardMode.TARGET_VERIFY, None, 8)
    replay.req_pool_indices = torch.tensor([3, 0], dtype=torch.int64)
    backend.init_forward_metadata_out_graph(replay)
    backend.init_forward_metadata_in_graph(replay)
    if expands:
        _assert_reads_the_ring(backend, ring, replay.req_pool_indices, seq_lens, 8)
    else:
        assert backend.forward_metadata.encoder_page_table is None
        assert backend.forward_metadata.encoder_cache_seqlens is None


@pytest.mark.parametrize("seq_lens,shares", [([240, 12], True), ([310, 12], False)])
def test_windowed_draft_eager_verify_shares_a_window_only_when_every_kv_fits(
    monkeypatch, seq_lens, shares
):
    backend, ring = _windowed_ring_backend(monkeypatch)
    forward_batch = _eager_batch(seq_lens, ForwardMode.TARGET_VERIFY, tokens_per_req=8)
    forward_batch.req_pool_indices = torch.tensor([3, 0], dtype=torch.int64)
    backend.runner_ids.bind_own_plan(forward_batch)
    backend.init_forward_metadata(forward_batch)
    assert backend.forward_metadata.shares_verify_window == shares
    if shares:
        _assert_reads_the_ring(
            backend, ring, forward_batch.req_pool_indices, seq_lens, 8
        )
    else:
        assert backend.forward_metadata.encoder_page_table is None


@pytest.mark.parametrize("floor_recorded", [True, False])
def test_windowed_ring_draft_shares_a_window_above_the_floors_it_recorded(
    monkeypatch, floor_recorded
):
    backend, ring = _windowed_ring_backend(monkeypatch)
    # Slot 1 had a 300-token prefix hit, so its draft reads 240 keys.
    seq_lens = [540, 12]
    slots = torch.tensor([1, 0], dtype=torch.int64)
    generation = torch.ones(4, dtype=torch.int64)
    if floor_recorded:
        reqs = [SimpleNamespace(kv=SimpleNamespace(req_pool_idx=int(s))) for s in slots]
        ring.record_floors(reqs, [300, 0], generation)
    forward_batch = _eager_batch(seq_lens, ForwardMode.TARGET_VERIFY, tokens_per_req=8)
    forward_batch.req_pool_indices = slots
    # As the DFlash worker passes it; its host lengths count the block.
    forward_batch.max_seq_len_host = ring.max_relative_seq_len_host(
        slots, forward_batch.seq_lens_cpu + 8, generation
    )
    assert forward_batch.max_seq_len_host == (248 if floor_recorded else 548)
    backend.runner_ids.bind_own_plan(forward_batch)
    backend.init_forward_metadata(forward_batch)
    # A floor only the device holds, as on PD decode, keeps the per-position calls.
    assert backend.forward_metadata.shares_verify_window == floor_recorded
    if floor_recorded:
        _assert_reads_the_ring(
            backend, ring, forward_batch.req_pool_indices, seq_lens, 8
        )


def _eager_batch(seq_lens, forward_mode, spec_info=None, tokens_per_req=1):
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    bs = seq_lens.numel()
    return SimpleNamespace(
        batch_size=bs,
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone(),
        forward_mode=forward_mode,
        spec_info=spec_info,
        ragged_verify_layout=None,
        input_ids=torch.zeros(bs * tokens_per_req, dtype=torch.int64),
        out_cache_loc=torch.zeros(bs * tokens_per_req, dtype=torch.int64),
        extend_seq_lens=seq_lens,
        extend_seq_lens_cpu=seq_lens.tolist(),
        extend_prefix_lens_cpu=[0] * bs,
    )


@pytest.mark.parametrize("kind", [IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW])
def test_unified_eager_packs_a_table_a_graph_reader_built(kind):
    """XQA and fmha_v2 index a page table as packed rows (row length = width,
    strides ignored). A captured reader that built the plan's table first built
    it in place, as a view into its own wider buffer; a graphs-off reader of the
    same plan gets that table packed, or it would misread every row after the
    first."""
    backend = _make_backend_for_hook_test()
    v2p = _translate_through_a_moving_page_map(backend)
    _move_every_page(v2p, 1)
    window_v2p = v2p + 5000
    runner_ids = backend.runner_ids
    runner_ids._spaces[IdSpaceKind.SLIDING_WINDOW] = IdSpace(
        key=(IdSpaceKind.SLIDING_WINDOW, "test"), read_v2p=window_v2p
    )

    forward_batch = _eager_batch([127, 300], ForwardMode.DECODE)
    runner_ids.bind_own_plan(forward_batch)
    captured = torch.zeros((8, backend.max_num_pages), dtype=torch.int32)
    runner_ids.copy_page_table(forward_batch.iteration_ids, out=captured[:2], kind=kind)
    backend.init_forward_metadata(forward_batch)

    metadata = backend.forward_metadata
    for table, table_v2p in (
        (metadata.page_table, v2p),
        (metadata.swa_page_table, window_v2p),
    ):
        assert table.is_contiguous()
        _assert_reads_only_current_pages(backend, table_v2p, page_table=table)
    built = metadata.page_table if kind == IdSpaceKind.FULL else metadata.swa_page_table
    assert torch.equal(built, captured[:2, : built.shape[1]])


def _bind_iteration_plan(runner_ids, forward_batch, window=4):
    """The plan a speculative worker builds once per iteration: its reads reach
    the whole draft window past the committed lengths."""
    runner_ids.plan(
        req_pool_indices=forward_batch.req_pool_indices,
        seq_lens=forward_batch.seq_lens,
        seq_lens_cpu=forward_batch.seq_lens_cpu,
        write_virtual=forward_batch.out_cache_loc,
        read_extent=window,
    ).bind(forward_batch, runner_ids)


@pytest.mark.parametrize(
    "forward_mode,spec_info,step_id,tokens_per_req",
    [
        (ForwardMode.DECODE, SimpleNamespace(), 1, 1),
        (ForwardMode.TARGET_VERIFY, SimpleNamespace(), 0, 4),
        (ForwardMode.DRAFT_EXTEND_V2, SimpleNamespace(num_tokens_per_req=4), 0, 4),
    ],
    ids=["draft_decode", "target_verify", "draft_extend"],
)
def test_unified_spec_replay_reads_only_this_replays_pages(
    monkeypatch, forward_mode, spec_info, step_id, tokens_per_req
):
    """A speculative replay reads past seq_lens: a draft step reads back its
    earlier steps, a verify the drafts it scores."""
    backend = _make_backend_for_hook_test(speculative_num_draft_tokens=4)
    backend.speculative_step_id = step_id

    def batch(seq_lens):
        return _graph_batch(seq_lens, forward_mode, spec_info, tokens_per_req)

    # 127 committed tokens plus the drafts reach a page the prefix does not.
    _replay_and_check_every_read(
        monkeypatch,
        backend,
        batch,
        _bind_iteration_plan,
        replays=([5, 9], [127, 300], [129, 700]),
    )


def test_unified_ragged_verify_reads_only_this_replays_pages(monkeypatch):
    # Ragged verify writes per-row lengths before the refill; its geometry needs
    # GPU kernels, so this stand-in writes the same lengths the real one does.
    verify_lens = torch.tensor([1, 7], dtype=torch.int32)

    def write_ragged(metadata, forward_batch, ragged_layout, bs, in_capture=False):
        metadata.cache_seqlens_int32[:bs].copy_(
            forward_batch.seq_lens[:bs] + verify_lens
        )

    backend = _make_backend_for_hook_test(speculative_num_draft_tokens=4)
    backend.is_xqa_impl = False
    monkeypatch.setattr(backend, "_write_ragged_verify_graph_metadata", write_ragged)
    spec_info = SimpleNamespace()

    def batch(seq_lens):
        return _graph_batch(
            seq_lens,
            ForwardMode.TARGET_VERIFY,
            spec_info,
            8,
            ragged_verify_layout=object(),
        )

    # 123 + 7 crosses a page boundary that 123 plus the uniform draft width does not.
    _replay_and_check_every_read(
        monkeypatch,
        backend,
        batch,
        lambda runner_ids, fb: _bind_iteration_plan(runner_ids, fb, window=8),
        replays=([5, 123], [300, 3]),
    )


@pytest.mark.parametrize(
    "forward_mode,spec_info,step_id,tokens_per_req",
    [
        (ForwardMode.DECODE, SimpleNamespace(), 1, 1),
        (ForwardMode.TARGET_VERIFY, SimpleNamespace(), 0, 4),
    ],
    ids=["draft_decode", "target_verify"],
)
def test_unified_eager_spec_table_covers_every_page_read(
    forward_mode, spec_info, step_id, tokens_per_req
):
    backend = _make_backend_for_hook_test(speculative_num_draft_tokens=4)
    backend.speculative_step_id = step_id
    v2p = _translate_through_a_moving_page_map(backend)
    _move_every_page(v2p, 1)
    # 127 committed tokens plus the drafts reach a page the prefix does not.
    forward_batch = _eager_batch([127, 3], forward_mode, spec_info, tokens_per_req)
    _bind_iteration_plan(backend.runner_ids, forward_batch)
    backend.init_forward_metadata(forward_batch)
    _assert_reads_only_current_pages(backend, v2p)


def test_hybrid_wrappers_forward_in_graph_hook():
    # The hybrid backend reads the mode from the published configuration.
    from sglang.srt.runtime_context import get_context

    override = get_context().override_server_args(speculative_attention_mode="decode")
    override.install()
    try:
        """Hybrid wrappers must forward init_forward_metadata_in_graph to the
        wrapped backend(s) — the inherited no-op would leave the fused metadata
        rebuild out of the captured graph (stale page table on every replay)."""
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        def make_fake(name, calls):
            return SimpleNamespace(
                token_to_kv_pool=None,
                req_to_token_pool=None,
                needs_cpu_seq_lens=False,
                runner_ids=None,
                init_forward_metadata_in_graph=lambda fb: calls.append(name),
            )

        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        calls = []
        hybrid = HybridAttnBackend(
            SimpleNamespace(
                kv_cache_dtype=torch.bfloat16,
                token_to_kv_pool=None,
                req_to_token_pool=SimpleNamespace(row_width=2048),
                runner_ids=None,
                server_args=SimpleNamespace(speculative_attention_mode="decode"),
            ),
            prefill_backend=make_fake("prefill", calls),
            decode_backend=make_fake("decode", calls),
        )
        hybrid.init_forward_metadata_in_graph(fb)
        assert calls == ["decode"]

        calls = []
        hybrid_linear = HybridLinearAttnBackend(
            full_attn_backend=make_fake("full", calls),
            linear_attn_backend=make_fake("linear", calls),
            full_attn_layers=[0],
        )
        hybrid_linear.init_forward_metadata_in_graph(fb)
        assert calls == ["full", "linear"]
    finally:
        override.restore()


def test_metadata_update_records_inside_cuda_graph():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    backend = _make_backend_for_hook_test()
    backend.device = torch.device(DEVICE)
    backend.page_size = 2
    backend.max_num_pages = 4
    backend.req_to_token = torch.arange(32, dtype=torch.int32, device=DEVICE).reshape(
        4, 8
    )
    backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)

    fb = SimpleNamespace(
        batch_size=2,
        req_pool_indices=torch.arange(2, dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([3, 4], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        ragged_verify_layout=None,
        spec_info=None,
        positions=torch.arange(2, dtype=torch.int64, device=DEVICE),
        out_cache_loc=torch.arange(2, dtype=torch.int64, device=DEVICE),
    )

    backend.init_forward_metadata_out_graph(fb, in_capture=True)
    backend.init_forward_metadata_in_graph(fb)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.init_forward_metadata_in_graph(fb)

    fb.seq_lens.copy_(torch.tensor([5, 6], dtype=torch.int32, device=DEVICE))
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        backend.forward_metadata.cache_seqlens_int32,
        torch.tensor([5, 6], dtype=torch.int32, device=DEVICE),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("window", [False, True])
def test_decode_graph_rereads_virtual_pages_and_sinks_padding(window):
    backend = _make_backend_for_hook_test()
    backend.device = torch.device(DEVICE)
    backend.page_size = 2
    backend.max_num_pages = 2
    backend.req_to_token = torch.tensor(
        [[0, 0, 0, 0], [2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.int32, device=DEVICE
    )
    full = torch.tensor([0, 9, 7, 5, 3], device=DEVICE)
    swa = torch.tensor([0, -1, 4, 6, 8], device=DEVICE)
    ids = backend.runner_ids
    ids.is_translating = True
    ids._spaces = {IdSpaceKind.FULL: IdSpace(key="full", read_v2p=full)}
    if window:
        backend._swa_kv_pool = object()
        ids._spaces[IdSpaceKind.SLIDING_WINDOW] = IdSpace(key="swa", read_v2p=swa)
    backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)
    fb = _graph_batch([1, 4], ForwardMode.DECODE, None, 1)
    fb.req_pool_indices = torch.tensor([1, 2], device=DEVICE)
    fb.seq_lens = fb.seq_lens.cuda()
    backend.init_forward_metadata_out_graph(fb, in_capture=True)
    backend.init_forward_metadata_in_graph(fb)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.init_forward_metadata_in_graph(fb)

    fb.iteration_ids = SimpleNamespace(req_pool_indices=fb.req_pool_indices[:1])
    fb.seq_lens.copy_(torch.tensor([4, 1], device=DEVICE))
    backend.init_forward_metadata_out_graph(fb)
    # Rebind the live pages after replay prep, without changing the map pointers.
    full[1:3].copy_(torch.tensor([11, 13], device=DEVICE))
    swa[2] = 17
    graph.replay()
    md = backend.forward_metadata
    assert md.page_table[0].tolist() == [11, 13]
    assert md.page_table[1, 0].item() == 0
    assert md.cu_seqlens_k.tolist() == [0, 4, 5]
    if window:
        assert md.swa_page_table[0].tolist() == [0, 17]
        assert md.swa_page_table[1, 0].item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_translated_decode_long_rows_preserve_inactive_columns():
    # Rows span different numbers of tiles, including a final partial tile.
    width = 1537
    table = torch.arange(1, 3 * width + 1, device=DEVICE, dtype=torch.int32).view(
        3, width
    )
    mapping = torch.arange(table.numel() + 1, device=DEVICE) * 3
    rows = torch.tensor([2, 0, 1], device=DEVICE)
    lengths = torch.tensor([513, 1, width], device=DEVICE, dtype=torch.int32)
    pages = torch.full_like(table, -1)
    cache = torch.empty_like(lengths)
    cu = torch.zeros(4, device=DEVICE, dtype=torch.int32)
    update_trtllm_mha_graph_metadata(
        req_pool_indices=rows,
        seq_lens=lengths,
        req_to_token=table,
        cache_seqlens=cache,
        cu_seqlens_k=cu,
        page_table=pages,
        bs=3,
        seqlen_offset=0,
        max_seq_pages=width,
        page_size=1,
        full_v2p=mapping,
    )
    live = torch.arange(width, device=DEVICE) < lengths[:, None]
    torch.testing.assert_close(pages, torch.where(live, table[rows] * 3, -1))
    torch.testing.assert_close(cache, lengths)
    assert cu.tolist() == [0, 513, 514, 514 + width]


def test_graph_read_done_event_fences_slot_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    backend = _make_backend_for_hook_test()
    backend.device = torch.device(DEVICE)
    backend.page_size = 2
    backend.max_num_pages = 2
    backend.use_sliding_window_kv_pool = True
    backend._swa_kv_pool = object()
    backend.req_to_token = torch.tensor(
        [[0, 1, 2, 3], [8, 9, 10, 11]], dtype=torch.int32, device=DEVICE
    )
    backend._swa_full_to_swa_mapping = (
        torch.arange(32, dtype=torch.int64, device=DEVICE) * 2
    )
    backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
    forward_batch = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        seq_lens=torch.tensor([4], dtype=torch.int32, device=DEVICE),
        forward_mode=ForwardMode.DECODE,
        ragged_verify_layout=None,
        spec_info=None,
        positions=torch.tensor([0], dtype=torch.int64, device=DEVICE),
        out_cache_loc=torch.tensor([3], dtype=torch.int64, device=DEVICE),
    )

    backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
    backend.init_forward_metadata_in_graph(forward_batch)
    torch.cuda.synchronize()

    read_done = torch.cuda.Event(external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.init_forward_metadata_in_graph(forward_batch)
        read_done.record()

    fence_stream = torch.cuda.Stream()
    mutation_done = torch.cuda.Event()
    graph.replay()
    with torch.cuda.stream(fence_stream):
        fence_stream.wait_event(read_done)
        backend.req_to_token.copy_(
            torch.tensor(
                [[8, 9, 10, 11], [0, 1, 2, 3]],
                dtype=torch.int32,
                device=DEVICE,
            )
        )
        backend._swa_full_to_swa_mapping.add_(64)
        mutation_done.record()
    torch.cuda.current_stream().wait_event(mutation_done)
    torch.cuda.synchronize()

    torch.testing.assert_close(
        backend.forward_metadata.page_table,
        torch.tensor([[0, 1]], dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(
        backend.forward_metadata.swa_page_table,
        torch.tensor([[0, 2]], dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(
        backend.forward_metadata.swa_out_cache_loc,
        torch.tensor([6], dtype=torch.int64, device=DEVICE),
    )

    graph.replay()
    with torch.cuda.stream(fence_stream):
        fence_stream.wait_event(read_done)
        backend.req_to_token.copy_(
            torch.tensor(
                [[0, 1, 2, 3], [8, 9, 10, 11]],
                dtype=torch.int32,
                device=DEVICE,
            )
        )
        backend._swa_full_to_swa_mapping.sub_(64)
        mutation_done.record()
    torch.cuda.current_stream().wait_event(mutation_done)
    torch.cuda.synchronize()

    torch.testing.assert_close(
        backend.forward_metadata.page_table,
        torch.tensor([[4, 5]], dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(
        backend.forward_metadata.swa_page_table,
        torch.tensor([[40, 42]], dtype=torch.int32, device=DEVICE),
    )
    torch.testing.assert_close(
        backend.forward_metadata.swa_out_cache_loc,
        torch.tensor([70], dtype=torch.int64, device=DEVICE),
    )


def test_swa_cache_write_uses_metadata_slot_snapshot():
    snapshot = torch.tensor([6], dtype=torch.int64)

    def translate_live_mapping(_):
        raise AssertionError("cache writes must not read the live SWA mapping")

    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    swa_pool = SimpleNamespace(translate_loc_from_full_to_swa=translate_live_mapping)
    swa_pool.layer_router = KVLayerRouter.from_layer_maps(
        swa_pool, [(IdSpaceKind.SLIDING_WINDOW, None, {1: 0})]
    )
    backend._swa_kv_pool = swa_pool
    backend.forward_metadata = SimpleNamespace(swa_out_cache_loc=snapshot)
    forward_batch = SimpleNamespace(out_cache_loc=torch.tensor([3], dtype=torch.int64))

    cache_loc = backend._get_layer_cache_loc(SimpleNamespace(layer_id=1), forward_batch)

    torch.testing.assert_close(cache_loc, snapshot, rtol=0, atol=0)


def _build_inputs(bs, pool_size, max_num_pages, max_seq_pages, seq_max, seed):
    """Build random pool / indices / seq_lens consistent with backend buffers."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    req_to_token_stride = max_num_pages * PAGE_SIZE
    # int32 token ids in [0, pool_token_cap); -1 allowed in unused tails.
    pool_token_cap = pool_size * req_to_token_stride
    req_to_token = torch.randint(
        0,
        pool_token_cap,
        (pool_size, req_to_token_stride),
        generator=g,
        dtype=torch.int32,
    ).to(DEVICE)
    req_pool_indices = torch.randperm(pool_size, generator=g)[:bs].to(
        DEVICE, dtype=torch.int64
    )
    seq_lens = torch.randint(1, seq_max + 1, (bs,), generator=g, dtype=torch.int32).to(
        DEVICE
    )
    return req_to_token, req_pool_indices, seq_lens, req_to_token_stride, pool_token_cap


def _ref_cache_seqlens(seq_lens, seqlen_offset):
    return (seq_lens.to(torch.int32) + seqlen_offset).to(torch.int32)


def _ref_page_table(req_to_token, req_pool_indices, max_seq_pages):
    strided = torch.arange(0, max_seq_pages * PAGE_SIZE, PAGE_SIZE, device=DEVICE)
    gathered = req_to_token[req_pool_indices[:, None], strided[None, :]]
    return gathered // PAGE_SIZE, gathered


def _ref_swa_page_table(gathered_tokens, swa_mapping):
    # mimic mapping[-1]=-1 sentinel: token<0 -> -1, else mapping[token]//page
    tok = gathered_tokens.to(torch.int64)
    safe = torch.where(tok >= 0, tok, torch.zeros_like(tok))
    swa_token = swa_mapping[safe]
    swa_token = torch.where(tok >= 0, swa_token, torch.full_like(swa_token, -1))
    swa_page = torch.where(
        swa_token < 0,
        torch.full_like(swa_token, -1),
        swa_token // PAGE_SIZE,
    )
    return swa_page.to(torch.int32)


def _make_swa_mapping(pool_token_cap, seed):
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    # Random non-negative SWA pool ids, with a -1 sentinel appended (index -1).
    mapping = torch.randint(
        0, pool_token_cap, (pool_token_cap + PAGE_SIZE + 1,), generator=g
    ).to(DEVICE, dtype=torch.int64)
    mapping[-1] = -1  # sentinel for wrapped -1 index
    return mapping


@pytest.mark.parametrize("bs", [1, 3, 8, 17])
@pytest.mark.parametrize("seqlen_offset", [0, 1, 4])
@pytest.mark.parametrize("q_mode", [Q_MODE_NONE, Q_MODE_CUMSUM, Q_MODE_STRIDED])
@pytest.mark.parametrize("with_swa", [False, True])
# static_width=True exercises the production path: the backend passes the STATIC
# max_num_pages upper bound, not a per-batch dynamic width. The kernel self-guards
# on the device-side seqlen, so the checks compare only the live prefix per row.
@pytest.mark.parametrize("static_width", [False, True])
def test_metadata_correctness(bs, seqlen_offset, q_mode, with_swa, static_width):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    seed = (
        1234
        + bs * 31
        + seqlen_offset * 7
        + q_mode * 3
        + int(with_swa)
        + 1000 * int(static_width)
    )
    pool_size = 64
    max_num_pages = 16
    seq_max = (max_num_pages - 2) * PAGE_SIZE  # leave headroom for seqlen_offset
    seq_max = min(seq_max, 1500)

    (
        req_to_token,
        req_pool_indices,
        seq_lens,
        req_to_token_stride,
        pool_token_cap,
    ) = _build_inputs(bs, pool_size, max_num_pages, None, seq_max, seed)

    cache_seqlens_ref = _ref_cache_seqlens(seq_lens, seqlen_offset)
    max_seq_len_k = int(cache_seqlens_ref.max().item())
    if static_width:
        # Production passes the static upper bound (self.max_num_pages), not a
        # dynamic per-batch width — write the whole table every replay.
        max_seq_pages = max_num_pages
    else:
        max_seq_pages = (max_seq_len_k + PAGE_SIZE - 1) // PAGE_SIZE

    # Pre-allocated output buffers (mirror init_cuda_graph_state).
    cache_seqlens = torch.zeros(bs, dtype=torch.int32, device=DEVICE)
    cu_seqlens_k = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
    page_table = torch.zeros(bs, max_num_pages, dtype=torch.int32, device=DEVICE)

    cu_seqlens_q = None
    qlens = None
    q_stride = 0
    if q_mode == Q_MODE_CUMSUM:
        cu_seqlens_q = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
        g = torch.Generator(device="cpu").manual_seed(seed + 99)
        qlens = torch.randint(1, 6, (bs,), generator=g, dtype=torch.int32).to(DEVICE)
    elif q_mode == Q_MODE_STRIDED:
        cu_seqlens_q = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
        q_stride = 4

    swa_mapping = None
    swa_page_table = None
    swa_out_cache_loc = None
    out_cache_loc = None
    if with_swa:
        swa_mapping = _make_swa_mapping(pool_token_cap, seed)
        swa_page_table = torch.zeros(
            bs, max_num_pages, dtype=torch.int32, device=DEVICE
        )
        num_out = bs  # one written token per request (decode-like)
        swa_out_len = num_out + 5  # extra padding tail to validate zero-fill
        swa_out_cache_loc = torch.full(
            (swa_out_len,), 123, dtype=torch.int64, device=DEVICE
        )
        g = torch.Generator(device="cpu").manual_seed(seed + 555)
        out_cache_loc = torch.randint(
            0, pool_token_cap, (num_out,), generator=g, dtype=torch.int64
        ).to(DEVICE)
        # inject a -1 entry to exercise the sentinel path
        out_cache_loc[0] = -1

    update_trtllm_mha_graph_metadata(
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        req_to_token=req_to_token,
        cache_seqlens=cache_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        page_table=page_table,
        bs=bs,
        seqlen_offset=seqlen_offset,
        max_seq_pages=max_seq_pages,
        page_size=PAGE_SIZE,
        swa_mapping=swa_mapping,
        swa_page_table=swa_page_table,
        out_cache_loc=out_cache_loc,
        swa_out_cache_loc=swa_out_cache_loc,
        cu_seqlens_q=cu_seqlens_q,
        qlens=qlens,
        q_stride=q_stride,
        q_mode=q_mode,
    )
    torch.cuda.synchronize()

    # ---- cache_seqlens ----
    torch.testing.assert_close(cache_seqlens, cache_seqlens_ref, rtol=0, atol=0)

    # ---- cu_seqlens_k ----
    cu_k_ref = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
    cu_k_ref[1:] = torch.cumsum(cache_seqlens_ref, dim=0, dtype=torch.int32)
    torch.testing.assert_close(cu_seqlens_k, cu_k_ref, rtol=0, atol=0)

    # ---- page_table (live [:pages(cache_seqlen)] prefix per row) ----
    pt_ref, gathered = _ref_page_table(req_to_token, req_pool_indices, max_seq_pages)
    live_pages = torch.clamp(
        (cache_seqlens_ref.to(torch.int64) + PAGE_SIZE - 1) // PAGE_SIZE,
        max=max_seq_pages,
    )
    live_mask = torch.arange(max_seq_pages, device=DEVICE).view(
        1, -1
    ) < live_pages.view(-1, 1)
    torch.testing.assert_close(
        page_table[:, :max_seq_pages][live_mask], pt_ref[live_mask], rtol=0, atol=0
    )

    # ---- cu_seqlens_q ----
    if q_mode == Q_MODE_CUMSUM:
        cu_q_ref = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
        cu_q_ref[1:] = torch.cumsum(qlens, dim=0, dtype=torch.int32)
        torch.testing.assert_close(cu_seqlens_q, cu_q_ref, rtol=0, atol=0)
    elif q_mode == Q_MODE_STRIDED:
        cu_q_ref = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
        cu_q_ref[1:] = (
            torch.arange(1, bs + 1, device=DEVICE, dtype=torch.int32) * q_stride
        )
        torch.testing.assert_close(cu_seqlens_q, cu_q_ref, rtol=0, atol=0)

    # ---- swa_page_table / swa_out_cache_loc ----
    if with_swa:
        swa_pt_ref = _ref_swa_page_table(gathered, swa_mapping)
        torch.testing.assert_close(
            swa_page_table[:, :max_seq_pages][live_mask],
            swa_pt_ref[live_mask],
            rtol=0,
            atol=0,
        )

        # swa_out_cache_loc reference: translate real prefix, zero-fill tail.
        num_out = out_cache_loc.shape[0]
        swa_out_len = swa_out_cache_loc.shape[0]
        num_real = min(num_out, swa_out_len)
        out_ref = torch.zeros(swa_out_len, dtype=torch.int64, device=DEVICE)
        loc = out_cache_loc[:num_real].to(torch.int64)
        safe = torch.where(loc >= 0, loc, torch.zeros_like(loc))
        translated = swa_mapping[safe]
        translated = torch.where(loc >= 0, translated, torch.full_like(translated, -1))
        out_ref[:num_real] = translated
        torch.testing.assert_close(swa_out_cache_loc, out_ref, rtol=0, atol=0)


@pytest.mark.parametrize("pass_tables", [False, True])
def test_skip_page_table_updates_seqlens_only(pass_tables):
    """The unified-memory arm: skip_page_table=True must still rebuild the
    seqlen metadata in-graph but leave every page-table byte alone -- the bound
    tables are capture-stable read tables the `RunnerIds` refreshes
    out-of-graph, and an in-graph write would clobber them with virtual-derived
    pages. Covers both call shapes: page_table=None (what the backend passes)
    and a real sentinel-filled table (pins that the writes are compiled out,
    not just unpassed)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    bs, seqlen_offset, seed = 5, 1, 4242
    pool_size, max_num_pages = 64, 16
    seq_max = (max_num_pages - 2) * PAGE_SIZE
    (
        req_to_token,
        req_pool_indices,
        seq_lens,
        _stride,
        _cap,
    ) = _build_inputs(bs, pool_size, max_num_pages, None, seq_max, seed)

    cache_seqlens = torch.zeros(bs, dtype=torch.int32, device=DEVICE)
    cu_seqlens_k = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
    sentinel_pt = None
    sentinel_swa = None
    if pass_tables:
        sentinel_pt = torch.full(
            (bs, max_num_pages), 777, dtype=torch.int32, device=DEVICE
        )
        sentinel_swa = torch.full(
            (bs, max_num_pages), 888, dtype=torch.int32, device=DEVICE
        )

    update_trtllm_mha_graph_metadata(
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        req_to_token=req_to_token,
        cache_seqlens=cache_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        page_table=sentinel_pt,
        bs=bs,
        seqlen_offset=seqlen_offset,
        max_seq_pages=max_num_pages,
        page_size=PAGE_SIZE,
        swa_page_table=sentinel_swa,
        skip_page_table=True,
    )
    torch.cuda.synchronize()

    cache_seqlens_ref = _ref_cache_seqlens(seq_lens, seqlen_offset)
    torch.testing.assert_close(cache_seqlens, cache_seqlens_ref, rtol=0, atol=0)
    cu_k_ref = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
    cu_k_ref[1:] = torch.cumsum(cache_seqlens_ref, dim=0, dtype=torch.int32)
    torch.testing.assert_close(cu_seqlens_k, cu_k_ref, rtol=0, atol=0)
    if pass_tables:
        assert bool((sentinel_pt == 777).all()), "page_table written despite skip"
        assert bool((sentinel_swa == 888).all()), "swa_page_table written despite skip"


def test_bs_zero_noop():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # bs == 0 should be a no-op (early return).
    cache_seqlens = torch.zeros(0, dtype=torch.int32, device=DEVICE)
    cu_seqlens_k = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    page_table = torch.zeros(0, 4, dtype=torch.int32, device=DEVICE)
    update_trtllm_mha_graph_metadata(
        req_pool_indices=torch.zeros(0, dtype=torch.int64, device=DEVICE),
        seq_lens=torch.zeros(0, dtype=torch.int32, device=DEVICE),
        req_to_token=torch.zeros(4, 4 * PAGE_SIZE, dtype=torch.int32, device=DEVICE),
        cache_seqlens=cache_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        page_table=page_table,
        bs=0,
        seqlen_offset=0,
        max_seq_pages=0,
        page_size=PAGE_SIZE,
    )


def test_dcp_metadata_uses_local_lens_and_page_table():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    bs = 3
    dcp_size = 4
    dcp_rank = 2
    global_lens = torch.tensor([1, 257, 1027], dtype=torch.int32, device=DEVICE)
    max_local_len = (int(global_lens.max().item()) + dcp_size - 1) // dcp_size
    max_seq_pages = (max_local_len + PAGE_SIZE - 1) // PAGE_SIZE
    req_to_token = torch.arange(bs * 2048, dtype=torch.int32, device=DEVICE).reshape(
        bs, 2048
    )
    req_pool_indices = torch.arange(bs, dtype=torch.int64, device=DEVICE)
    cache_seqlens = torch.zeros(bs, dtype=torch.int32, device=DEVICE)
    cu_seqlens_k = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
    page_table = torch.full((bs, max_seq_pages), -1, dtype=torch.int32, device=DEVICE)

    update_trtllm_mha_graph_metadata(
        req_pool_indices=req_pool_indices,
        seq_lens=global_lens,
        req_to_token=req_to_token,
        cache_seqlens=cache_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        page_table=page_table,
        bs=bs,
        seqlen_offset=0,
        max_seq_pages=max_seq_pages,
        page_size=PAGE_SIZE,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
    torch.cuda.synchronize()

    local_lens = (global_lens // dcp_size + (dcp_rank < global_lens % dcp_size)).to(
        torch.int32
    )
    torch.testing.assert_close(cache_seqlens, local_lens, rtol=0, atol=0)
    torch.testing.assert_close(
        cu_seqlens_k[1:],
        torch.cumsum(local_lens, dim=0, dtype=torch.int32),
        rtol=0,
        atol=0,
    )
    for req_idx in range(bs):
        num_pages = (int(local_lens[req_idx].item()) + PAGE_SIZE - 1) // PAGE_SIZE
        global_positions = (
            torch.arange(num_pages, device=DEVICE, dtype=torch.int64)
            * PAGE_SIZE
            * dcp_size
            + dcp_rank
        )
        expected = (req_to_token[req_idx, global_positions] // dcp_size) // PAGE_SIZE
        torch.testing.assert_close(
            page_table[req_idx, :num_pages], expected, rtol=0, atol=0
        )


@pytest.mark.parametrize("bs", [1, 3, 16, 128])
def test_shared_draft_metadata_reads_what_each_step_writes(bs):
    """A shared last-step table and one lengths launch reproduce every step's metadata."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    steps, pool_size, max_num_pages = 5, 160, 16
    req_to_token, req_pool_indices, seq_lens, _, _ = _build_inputs(
        bs, pool_size, max_num_pages, None, (max_num_pages - 2) * PAGE_SIZE, 4321 + bs
    )
    seq_lens[0] = PAGE_SIZE - 2  # the later steps cross into the next page
    common = dict(
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        req_to_token=req_to_token,
        bs=bs,
        max_seq_pages=max_num_pages,
        page_size=PAGE_SIZE,
    )
    want = []
    for step in range(steps):
        lens = torch.zeros(bs, dtype=torch.int32, device=DEVICE)
        cu_lens = torch.zeros(bs + 1, dtype=torch.int32, device=DEVICE)
        table = torch.zeros(bs, max_num_pages, dtype=torch.int32, device=DEVICE)
        update_trtllm_mha_graph_metadata(
            cache_seqlens=lens,
            cu_seqlens_k=cu_lens,
            page_table=table,
            seqlen_offset=step + 1,
            **common,
        )
        want.append((lens, cu_lens, table))

    lens = torch.zeros(steps, bs, dtype=torch.int32, device=DEVICE)
    cu_lens = torch.zeros(steps, bs + 1, dtype=torch.int32, device=DEVICE)
    table = torch.zeros(bs, max_num_pages, dtype=torch.int32, device=DEVICE)
    update_trtllm_mha_graph_metadata(
        cache_seqlens=lens[-1],
        cu_seqlens_k=cu_lens[-1],
        page_table=table,
        seqlen_offset=steps,
        **common,
    )
    update_draft_step_seqlens(
        seq_lens=seq_lens,
        cache_seqlens=lens,
        cu_seqlens_k=cu_lens,
        bs=bs,
        steps=steps - 1,
        first_offset=1,
    )
    torch.cuda.synchronize()
    for step, (want_lens, want_cu, want_table) in enumerate(want):
        assert torch.equal(lens[step], want_lens)
        assert torch.equal(cu_lens[step], want_cu)
        for row in range(bs):
            live = -(-int(want_lens[row]) // PAGE_SIZE)
            assert torch.equal(table[row, :live], want_table[row, :live])


@pytest.mark.parametrize(
    "runtime_optimization,steps,swa,translating,expected",
    [
        (False, 3, False, False, False),
        (True, 1, False, False, False),
        (True, 3, True, False, False),
        (True, 3, False, True, False),
        (True, 3, False, False, True),
    ],
)
def test_shared_draft_metadata_policy_is_runtime_only_and_safe(
    monkeypatch, runtime_optimization, steps, swa, translating, expected
):
    """The generic runtime switch, never plugin presence, owns metadata sharing."""
    from sglang.srt.layers.attention.trtllm_mha_backend import (
        TRTLLMHAAttnMultiStepDraftBackend,
    )

    backends = [
        SimpleNamespace(
            use_sliding_window_kv_pool=swa,
            runner_ids=SimpleNamespace(is_translating=translating),
        )
        for _ in range(max(steps, 1))
    ]
    with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(runtime_optimization):
        assert (
            TRTLLMHAAttnMultiStepDraftBackend._can_share_draft_metadata(backends, steps)
            is expected
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
