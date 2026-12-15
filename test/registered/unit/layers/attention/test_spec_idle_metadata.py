import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from sglang.srt.layers.attention import triton_backend, wave_backend
from sglang.srt.layers.attention.flashinfer_mla_backend import (
    FlashInferMLAIndicesUpdaterDecode,
)
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.wave_backend import WaveAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
    EagleVerifyInput,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput
from sglang.srt.speculative.uno_info import UnoDraftInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _StubRunnerIds:
    window_sub_pools = ()
    window_storage = IdSpaceKind.FULL
    is_translating = False
    reads_are_translated = False
    needs_read_translate = False

    def pack_read_stream(
        self,
        plan,
        *,
        req_pool_indices,
        seq_lens,
        indptr,
        out,
        kv_start_idx=None,
        kind=IdSpaceKind.FULL,
        num_token_blocks=1,
    ):
        total = int(indptr[-1].item())
        if total > 0:
            out[:total].zero_()
        return False


def _cpu_runner(device, max_bs=8, max_kv_len=32):
    runner = Mock(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        runner_ids=_StubRunnerIds(),
        page_size=1,
        sliding_window_size=None,
        is_draft_worker=False,
    )
    runner.req_to_token_pool = SimpleNamespace(
        size=max_bs,
        row_width=max_kv_len,
        req_to_token=torch.zeros(
            (max_bs, max_kv_len), dtype=torch.int32, device=device
        ),
    )
    runner.model_config = Mock(
        num_attention_heads=4,
        head_dim=64,
        v_head_dim=64,
        qk_rope_head_dim=32,
        qk_nope_head_dim=64,
        kv_lora_rank=64,
        scaling=0.1,
    )
    runner.model_config.get_max_num_attention_heads.return_value = 4
    runner.model_config.get_num_kv_heads.return_value = 4
    runner.token_to_kv_pool.layer_router.sub_pool.return_value = None
    runner.token_to_kv_pool.get_value_buffer.return_value = torch.zeros((1, 4, 64))
    runner.decode_num_tokens_per_req.return_value = 1
    runner.spec_algorithm.is_dspark.return_value = False
    return runner


def _make_triton_backend(device: torch.device, max_bs: int = 8, max_kv_len: int = 32):
    runner = _cpu_runner(device, max_bs, max_kv_len)
    with (
        get_context().override_server_args(triton_attention_num_kv_splits=4),
        get_parallel().override(attn_tp_size=1, attn_dcp_size=1),
        patch.object(triton_backend, "get_device_core_count", return_value=0),
        patch.object(triton_backend, "is_arch_support_pdl", return_value=False),
        patch.object(triton_backend, "cuda_graph_fully_disabled", return_value=True),
        patch.object(triton_backend, "mambaish_config", return_value=None),
    ):
        backend = TritonAttnBackend(runner)
    backend.cuda_graph_kv_indices = torch.zeros(
        max_bs * max_kv_len, dtype=torch.int64, device=device
    )
    backend.cuda_graph_attn_logits = torch.zeros(
        (max_bs, 4, 4, 64), dtype=torch.float32, device=device
    )
    backend.cuda_graph_attn_lse = torch.zeros(
        (max_bs, 4, 4), dtype=torch.float32, device=device
    )
    backend.cuda_graph_num_kv_splits = torch.ones(
        (max_bs,), dtype=torch.int32, device=device
    )
    backend.cuda_graph_extra_attn_logits = {}
    backend.cuda_graph_lean_Mp = None
    backend.cuda_graph_lean_Lp = None
    backend.cuda_graph_lean_Op = None
    backend.cuda_graph_lean_locks = None
    backend.cuda_graph_uneven_batch = None
    backend.cuda_graph_window_out_cache_loc = {}
    backend.get_num_kv_splits = lambda dst, lens, *args, **kwargs: dst.fill_(1)
    return backend


def _make_idle_batch(device: torch.device, spec_info, bs: int = 1):
    seq_lens = torch.ones((bs,), dtype=torch.int64, device=device)
    return SimpleNamespace(
        batch_size=bs,
        input_ids=torch.zeros((bs,), dtype=torch.int64, device=device),
        req_pool_indices=torch.zeros((bs,), dtype=torch.int64, device=device),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.cpu(),
        seq_lens_sum=bs,
        encoder_lens=None,
        spec_info=spec_info,
        forward_mode=ForwardMode.IDLE,
        out_cache_loc=torch.zeros((bs,), dtype=torch.int64, device=device),
        iteration_ids=None,
        bidir_blocks=None,
    )


def _all_idle_spec_inputs(device: torch.device):
    with get_context().override_server_args(speculative_algorithm="EAGLE3"):
        eagle_draft_idle = EagleDraftInput.create_idle_input(
            device=device,
            hidden_size=16,
            dtype=torch.bfloat16,
            topk=1,
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )
    return {
        "EagleVerifyInput": EagleVerifyInput.create_idle_input(
            topk=1, spec_steps=3, num_verify_tokens=4, device=str(device)
        ),
        "EagleDraftExtendInput": EagleDraftExtendInput.create_idle_input(
            device=device, hidden_size=16, dtype=torch.bfloat16
        ),
        "EagleDraftInput": eagle_draft_idle,
        "DFlashVerifyInput": DFlashVerifyInput(
            draft_token=torch.empty((0,), dtype=torch.long, device=device),
            positions=torch.empty((0,), dtype=torch.int64, device=device),
            draft_token_num=4,
        ),
        "NgramVerifyInput": NgramVerifyInput(
            draft_token=torch.empty((0,), dtype=torch.long, device=device),
            custom_mask=torch.empty((0,), dtype=torch.bool, device=device),
            draft_token_num=4,
        ),
        "UnoDraftInput": UnoDraftInput.create_idle_input(
            device=device, forward_width=4
        ),
        "PPSpecRelayInput": PPSpecRelayInput(
            rids=[], tokens=torch.empty((0, 4), dtype=torch.long, device=device)
        ),
    }


def test_spec_input_subclasses_default_kv_csr_to_none():
    device = torch.device("cpu")
    for name, spec in _all_idle_spec_inputs(device).items():
        assert spec.kv_indptr is None, f"{name}.kv_indptr should default to None"
        assert spec.kv_indices is None, f"{name}.kv_indices should default to None"


def test_triton_eager_idle_rebuilds_kv_metadata_for_all_spec_inputs():
    device = torch.device("cpu")
    backend = _make_triton_backend(device)
    for name, spec in _all_idle_spec_inputs(device).items():
        fb = _make_idle_batch(device, spec, bs=2)
        backend.init_forward_metadata(fb)
        md = backend.forward_metadata
        assert md.kv_indptr.tolist() == [0, 1, 2], name
        assert md.kv_indices.numel() == 2, name


def test_triton_eager_active_draft_preserves_prebuilt_kv_csr():
    device = torch.device("cpu")
    backend = _make_triton_backend(device)
    with get_context().override_server_args(speculative_algorithm="EAGLE3"):
        draft = EagleDraftInput.create_idle_input(
            device=device,
            hidden_size=16,
            dtype=torch.bfloat16,
            topk=1,
            capture_hidden_mode=CaptureHiddenMode.LAST,
        )
    draft.kv_indptr = torch.tensor([0, 3, 7], dtype=torch.int32, device=device)
    draft.kv_indices = torch.arange(7, dtype=torch.int64, device=device)
    fb = _make_idle_batch(device, draft, bs=2)
    fb.forward_mode = ForwardMode.DECODE
    backend.init_forward_metadata(fb)
    assert backend.forward_metadata.kv_indptr is draft.kv_indptr
    assert backend.forward_metadata.kv_indices is draft.kv_indices


@pytest.mark.parametrize("in_capture", [True, False])
def test_triton_out_graph_idle_with_verify_spec_info(in_capture: bool):
    device = torch.device("cpu")
    backend = _make_triton_backend(device)
    spec = EagleVerifyInput.create_idle_input(
        topk=1, spec_steps=3, num_verify_tokens=4, device="cpu"
    )
    fb = _make_idle_batch(device, spec, bs=2)
    backend.init_forward_metadata_out_graph(fb, in_capture=in_capture)
    if in_capture:
        assert backend.forward_metadata.kv_indptr.tolist() == [0, 1, 2]
        assert backend.forward_metadata.kv_indices is backend.cuda_graph_kv_indices
    else:
        assert backend.kv_indptr[:3].tolist() == [0, 1, 2]


def test_wave_idle_falls_back_when_spec_kv_indptr_is_none():
    device = torch.device("cpu")
    # Wave kernels and the process-wide compiler cache are ROCm-only dependencies.
    modules = {
        name: MagicMock()
        for name in (
            "wave_lang",
            "wave_lang.kernel",
            "wave_lang.kernel.wave",
            "wave_lang.kernel.wave.cache",
            "sglang.srt.layers.attention.wave_ops.decode_attention",
            "sglang.srt.layers.attention.wave_ops.extend_attention",
        )
    }
    with (
        patch.dict(sys.modules, modules),
        get_context().override_server_args(triton_attention_num_kv_splits=4),
        get_parallel().override(attn_tp_size=1, tp_rank=0),
        patch.object(wave_backend, "get_device_core_count", return_value=0),
    ):
        wave = WaveAttnBackend(_cpu_runner(device))
    wave.cuda_graph_kv_indices = torch.zeros(256, dtype=torch.int32, device=device)
    wave.cuda_graph_attn_logits = torch.zeros((8, 4, 4, 64), device=device)
    wave.cuda_graph_attn_lse = torch.zeros((8, 4, 4), device=device)
    wave.cuda_graph_num_kv_splits = torch.ones((8,), dtype=torch.int32, device=device)
    wave.get_num_kv_splits = lambda dst, lens: dst.fill_(1)

    called = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                called.append(grid)

            return _launch

    with patch(
        "sglang.srt.layers.attention.wave_backend.create_flashinfer_kv_indices_triton",
        new=_FakeKernel(),
    ):
        for name in ("EagleVerifyInput", "EagleDraftExtendInput", "DFlashVerifyInput"):
            spec = _all_idle_spec_inputs(device)[name]
            fb = _make_idle_batch(device, spec, bs=2)
            wave.init_forward_metadata_out_graph(fb, in_capture=True)
            assert wave.forward_metadata.kv_indptr.tolist() == [0, 1, 2], name
            assert wave.forward_metadata.kv_indices is wave.cuda_graph_kv_indices, name
            wave.init_forward_metadata_out_graph(fb, in_capture=False)
            assert wave.kv_indptr[:3].tolist() == [0, 1, 2], name
    assert len(called) == 6


def test_flashinfer_mla_decode_updater_handles_idle_draft_inputs():
    device = torch.device("cpu")
    backend = SimpleNamespace(
        runner_ids=_StubRunnerIds(),
        kv_indptr=torch.zeros(3, dtype=torch.int32, device=device),
        q_indptr_decode=torch.arange(3, dtype=torch.int32, device=device),
    )
    with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
        updater = FlashInferMLAIndicesUpdaterDecode(_cpu_runner(device), backend)

    specs = _all_idle_spec_inputs(device)
    q_indptr = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    paged_lens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    req_pool = torch.tensor([0, 1], dtype=torch.int64, device=device)

    for name in ("EagleVerifyInput", "EagleDraftExtendInput", "EagleDraftInput"):
        planned = {}

        class _Wrapper:
            def plan(self, q, kv_indptr, kv_indices, kv_lens, *args):
                planned["kv_indptr"] = kv_indptr.tolist()
                planned["kv_lens"] = kv_lens.tolist()
                planned["kv_indices_len"] = kv_indices.numel()

        kv_indptr = torch.zeros(3, dtype=torch.int32, device=device)
        with (
            get_parallel().override(dcp_enabled=False),
            patch(
                "sglang.srt.layers.attention.flashinfer_mla_backend.torch.empty",
                side_effect=lambda *args, **kwargs: torch.zeros(
                    *args, dtype=kwargs.get("dtype", torch.int32), device=device
                ),
            ),
        ):
            updater.call_begin_forward(
                wrapper=_Wrapper(),
                paged_kernel_lens=paged_lens,
                paged_kernel_lens_sum=2,
                q_indptr=q_indptr,
                kv_indptr=kv_indptr,
                init_metadata_replay=False,
                spec_info=specs[name],
                plan=None,
                req_pool_indices=req_pool,
            )
        assert planned == {
            "kv_indptr": [0, 1, 2],
            "kv_lens": [1, 1],
            "kv_indices_len": 2,
        }, name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
