"""Custom metadata must stay fresh without adding work to default DSA replay."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

DSA = dsa_backend.DeepseekSparseAttnBackend


@pytest.mark.parametrize("multistep", [False, True])
def test_custom_metadata_is_never_frozen_in_glue_graph(multistep):
    from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

    class CustomDSA(DSA):
        def init_kernel_metadata(self, batch):
            self.observed.append(list(batch.requests))

        def init_forward_metadata_out_graph(self, batch):
            self.init_kernel_metadata(batch)

    child = CustomDSA.__new__(CustomDSA)
    child.observed = []
    backend = (
        SimpleNamespace(
            requires_eager_metadata=False,
            requires_eager_metadata_for=lambda mode: False,
            attn_backend_list=[child],
            init_forward_metadata_out_graph=child.init_forward_metadata_out_graph,
        )
        if multistep
        else child
    )
    glue = MetadataGlueGraph("cpu")
    for requests in ([2, 0], [1, 3], [3, 2], [0, 1]):
        glue.run(backend, SimpleNamespace(requests=requests, forward_mode=None), (2,))
    assert child.observed == [[2, 0], [1, 3], [3, 2], [0, 1]]
    assert glue.disabled
    assert not glue.is_captured((2,))
    assert not DSA.__new__(DSA).requires_eager_metadata


MULTI = dsa_backend.DeepseekSparseAttnMultiStepBackend


class _Step:
    """A draft step's attention backend, as the multi-step backend drives it."""

    draft_decode_len = 0
    experimental_kpool_metadata_fusion = False
    requires_eager_metadata = False

    def __init__(self, model_runner, speculative_step_id, **kwargs):
        self.decode_cuda_graph_metadata = {}
        self.forward_metadata = None
        self.calls = []

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append("capture")
        self.decode_cuda_graph_metadata[fb.batch_size] = object()
        self.forward_metadata = self.decode_cuda_graph_metadata[fb.batch_size]

    def _precompute_replay_metadata(self, **kwargs):
        return "precomputed"

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self, *, bs, precomputed, forward_mode
    ):
        self.calls.append(("replay", bs, precomputed))
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def _apply_cuda_graph_metadata(
        self, bs, req_pool_indices, seq_lens, seq_lens_cpu, forward_mode, spec_info
    ):
        self.calls.append(("apply", bs, seq_lens_cpu))

    def set_dsa_prefill_impl(self, forward_batch):
        pass


def _multi_step_backend(monkeypatch):
    """Three draft steps, built through the multi-step backend's constructor."""
    monkeypatch.setattr(dsa_backend, "DeepseekSparseAttnBackend", _Step)
    return MULTI(SimpleNamespace(runner_ids=None), topk=1, speculative_num_steps=4)


def test_shared_step_metadata_is_built_and_filled_once(monkeypatch):
    """Outside a chain draft, capture builds one metadata object that every draft step
    reads, and replay fills only that object (no per-step copy)."""
    from sglang.srt.model_executor import forward_batch_info

    backend = _multi_step_backend(monkeypatch)
    assert backend._shares_step_metadata
    monkeypatch.setattr(
        forward_batch_info, "build_inner_fb_view", lambda fb, **kwargs: fb
    )
    batch = SimpleNamespace(batch_size=2, req_pool_indices=None, seq_lens=None)
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    steps = backend.attn_backends
    built = steps[0].decode_cuda_graph_metadata[2]
    assert [s.calls for s in steps] == [["capture"], [], []]
    assert all(s.decode_cuda_graph_metadata[2] is built for s in steps)
    assert all(s.forward_metadata is built for s in steps)

    backend._init_forward_metadata_replay(batch)
    assert steps[0].calls[1:] == [("replay", 2, "precomputed")]
    assert steps[1].calls == [] and steps[2].calls == []
    assert all(s.forward_metadata is built for s in steps)


@pytest.mark.parametrize(
    "chain, kpool, eager, shares",
    [
        (0, False, False, True),
        (1, False, False, False),
        (0, True, False, False),
        (0, False, True, False),
    ],
)
def test_shared_step_metadata_needs_identical_steps(
    monkeypatch, chain, kpool, eager, shares
):
    """Chain draft steps attend to different lengths, KPool fusion copies its own fields
    per step and a step with eager metadata (a custom init_kernel_metadata hook) may keep
    per-step state: each keeps per-step metadata."""
    monkeypatch.setattr(_Step, "draft_decode_len", chain)
    monkeypatch.setattr(_Step, "experimental_kpool_metadata_fusion", kpool)
    monkeypatch.setattr(_Step, "requires_eager_metadata", eager)
    backend = _multi_step_backend(monkeypatch)
    assert backend._shares_step_metadata is shares
    if chain:
        fb = SimpleNamespace(
            batch_size=2, req_pool_indices="r", seq_lens="s", seq_lens_cpu="sc"
        )
        backend._init_forward_metadata_replay(fb)
        assert [s.calls for s in backend.attn_backends] == [[("apply", 2, "sc")]] * 3


def test_forward_trtllm_guards_pack_kv_signature(monkeypatch):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    seen, gathered, stored = [], [], []
    q_ret = lambda q, k, kr, d: (
        torch.zeros(q.shape[0], 1, d, dtype=torch.float8_e4m3fn),
        k.to(torch.float8_e4m3fn),
        kr.to(torch.float8_e4m3fn),
    )
    leg = lambda q, qr, k, kr, pos, cs, nx, lr, rd: (
        seen.append("legacy") or q_ret(q, k, kr, lr + rd)
    )
    pkd = lambda q, qr, k, kr, pos, cs, nx, lr, rd, *, pack_kv=False: (
        seen.append(("pack_kv", pack_kv)) or q_ret(q, k, kr, lr + rd)
    )
    kvl = SimpleNamespace(store_mla=lambda _l, _c, k, kr: stored.append(k.shape))
    kvr = SimpleNamespace(
        key=lambda: torch.zeros((4, 1, 24), dtype=torch.float8_e4m3fn)
    )
    meta = SimpleNamespace(cache_seqlens_int32=torch.tensor([2, 2], dtype=torch.int32))
    sd = dict(forward_metadata=meta, dsa_shards_index_k=False, attn_dcp_size=1)
    sd.update(_trtllm_fused_q=False, kv_cache_dtype=torch.float8_e4m3fn)
    sd.update(
        kv_lora_rank=16, qk_rope_head_dim=8, kv_cache_dim=24, physical_page_size=1
    )
    sd.update(use_fused_topk=True, _get_fused_topk_page_table=lambda t: t)
    sd.update(_pad_topk_indices=lambda t, n: t[:n], _forward_prims_ts=lambda **_: "ok")
    sd.update(_pad_trtllm_sparse_page_table=lambda pt: (pt, pt.shape[1]))
    kvr_ns = SimpleNamespace(
        layer=lambda _: kvl, read=lambda _: kvr, plays=lambda *_: False
    )
    self_ns = SimpleNamespace(kv_layers=kvr_ns, **sd)
    LCls = type("_L", (SimpleNamespace,), {"__getattr__": lambda s, _: None})
    layer = LCls(
        layer_id=0,
        tp_q_head_num=1,
        head_dim=24,
        v_head_dim=16,
        scaling=1.0,
        k_scale_float=1.0,
    )
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        positions=torch.arange(2, dtype=torch.int64),
        out_cache_loc=torch.arange(2, dtype=torch.int64),
        out_cache_loc_is_physical=True,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsa_backend, "dsa_draft_shards_under_dcp", lambda *_: False)
    monkeypatch.setattr(dsa_backend, "cp_local_rope_positions", lambda _f, p, _k: p)
    monkeypatch.setattr(dsa_backend, "cp_live_store_rows", lambda _f, n, _w: n)
    ag = lambda _f, k, kr: gathered.append(k.shape) or (k, kr)
    monkeypatch.setattr(
        dsa_backend,
        "get_cp_strategy",
        lambda: SimpleNamespace(all_gather_dsa_trtllm_fp8_kv=ag),
    )
    q, qr = (
        torch.zeros(2, 1, 16, dtype=torch.bfloat16),
        torch.zeros(2, 1, 8, dtype=torch.bfloat16),
    )
    fkw = dict(
        q=q, k=q, v=q, layer=layer, forward_batch=fb, seq_lens=meta.cache_seqlens_int32
    )
    fkw.update(
        save_kv_cache=True,
        q_rope=qr,
        k_rope=qr,
        topk_indices=torch.zeros(2, 4, dtype=torch.int32),
    )
    fkw.update(
        cos_sin_cache=torch.zeros(4, 8),
        is_neox=True,
        is_prefill=True,
        use_prims_ts=True,
    )
    for in_cp, fn in [(False, leg), (True, leg), (True, pkd)]:
        monkeypatch.setattr(dsa_backend, "dsa_use_prefill_cp", lambda _f, v=in_cp: v)
        monkeypatch.setattr(dsa_backend, "mla_quantize_and_rope_for_fp8", fn)
        assert DSA._forward_trtllm(self_ns, **fkw) == "ok"
    assert (
        seen == ["legacy", "legacy", ("pack_kv", True)]
        and len(gathered) == 2
        and len(stored) == 3
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
