"""Unit tests for --speculative-dflash-lm-head-dtype (online NVFP4 Marlin & FP8 draft lm_head)."""

from __future__ import annotations

import contextlib
import sys
from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.runtime_context import override_platform
from sglang.srt.speculative import dflash_lm_head_quant as quant
from sglang.srt.utils.device import (
    get_device_sm,
    is_blackwell_supported,
    is_gfx95_supported,
    is_hip,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def test_resolve_dflash_lm_head_dtype_platform_guards():
    from sglang.srt.arg_groups.speculative_hook import _resolve_dflash_lm_head_dtype

    def run(dtype, device, *, is_hip_flag, is_gfx95, is_blackwell, device_sm):
        cfg = SimpleNamespace(
            speculative_dflash_lm_head_dtype=dtype,
            device=device,
        )
        with (
            mock.patch(
                "sglang.srt.arg_groups.speculative_hook.resolving_view",
                return_value=cfg,
            ),
            override_platform(
                is_hip=is_hip_flag,
                is_gfx95=is_gfx95,
                is_blackwell=is_blackwell,
                device_sm=device_sm,
            ),
        ):
            _resolve_dflash_lm_head_dtype(SimpleNamespace())

    run(None, "cpu", is_hip_flag=False, is_gfx95=False, is_blackwell=False, device_sm=0)
    run(
        "nvfp4",
        "cuda",
        is_hip_flag=False,
        is_gfx95=False,
        is_blackwell=True,
        device_sm=121,
    )
    run(
        "fp8",
        "cuda",
        is_hip_flag=False,
        is_gfx95=False,
        is_blackwell=False,
        device_sm=89,
    )
    run(
        "fp8",
        "cuda",
        is_hip_flag=False,
        is_gfx95=False,
        is_blackwell=False,
        device_sm=90,
    )
    run(
        "fp8",
        "cuda",
        is_hip_flag=True,
        is_gfx95=True,
        is_blackwell=False,
        device_sm=0,
    )

    # nvfp4 requires NVIDIA Blackwell (SM100+) CUDA
    with pytest.raises(ValueError, match="Blackwell"):
        run(
            "nvfp4",
            "cuda",
            is_hip_flag=False,
            is_gfx95=False,
            is_blackwell=False,
            device_sm=90,
        )
    with pytest.raises(ValueError, match="Blackwell"):
        run(
            "nvfp4",
            "cuda",
            is_hip_flag=False,
            is_gfx95=False,
            is_blackwell=False,
            device_sm=80,
        )
    with pytest.raises(ValueError, match="Blackwell"):
        run(
            "nvfp4",
            "cuda",
            is_hip_flag=True,
            is_gfx95=True,
            is_blackwell=False,
            device_sm=0,
        )
    with pytest.raises(ValueError, match="Blackwell"):
        run(
            "nvfp4",
            "npu",
            is_hip_flag=False,
            is_gfx95=False,
            is_blackwell=True,
            device_sm=100,
        )

    # fp8 requires CUDA SM89+ or ROCm gfx95x
    with pytest.raises(ValueError, match="SM89\\+ or ROCm gfx95x"):
        run(
            "fp8",
            "cuda",
            is_hip_flag=False,
            is_gfx95=False,
            is_blackwell=False,
            device_sm=80,
        )
    with pytest.raises(ValueError, match="SM89\\+ or ROCm gfx95x"):
        run(
            "fp8",
            "cuda",
            is_hip_flag=True,
            is_gfx95=False,
            is_blackwell=False,
            device_sm=0,
        )
    with pytest.raises(ValueError, match="SM89\\+ or ROCm gfx95x"):
        run(
            "fp8",
            "cpu",
            is_hip_flag=False,
            is_gfx95=True,
            is_blackwell=False,
            device_sm=0,
        )


def test_prepare_skips_ineligible_and_preserves_target_weight():
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    w = torch.randn(32, 64, dtype=torch.bfloat16)
    head = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    assert quant.prepare_dflash_draft_lm_head(head, None, num_org=32) is None
    assert quant.prepare_dflash_draft_lm_head(head, "nvfp4", num_org=32) is None  # CPU
    assert quant.prepare_dflash_draft_lm_head(head, "fp8", num_org=32) is None  # CPU
    assert _unsupported_derived_weight_cache_error(head) is None
    assert torch.equal(head.weight, w)

    # Already-quantized head never gets re-quantized
    qhead = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        assert (
            quant.prepare_dflash_draft_lm_head(
                qhead, "nvfp4", num_org=32, is_quantized=True
            )
            is None
        )
        assert _unsupported_derived_weight_cache_error(qhead) is None

        # K not divisible by 16 or zero org-vocab skips cleanly
        unaligned = nn.Embedding.from_pretrained(
            torch.randn(32, 24, dtype=torch.bfloat16), freeze=True
        )
        assert quant.prepare_dflash_draft_lm_head(unaligned, "fp8", num_org=32) is None
        assert _unsupported_derived_weight_cache_error(unaligned) is None
        assert quant.prepare_dflash_draft_lm_head(head, "fp8", num_org=0) is None
        assert _unsupported_derived_weight_cache_error(head) is None


def test_prepare_allows_online_weight_updates_and_refreshes_in_place():
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    w = torch.randn(32, 64, dtype=torch.bfloat16)
    head = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    target_model = nn.Sequential(head)
    adapter = object()

    with (
        mock.patch.object(
            torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
        ),
        mock.patch.object(
            quant, "derived_weights_region", return_value=contextlib.nullcontext()
        ) as region_mock,
    ):
        cache = quant.prepare_dflash_draft_lm_head(
            head, "fp8", num_org=24, memory_saver_adapter=adapter
        )
    # The copy is allocated in the memory saver's weights region.
    region_mock.assert_called_once_with(adapter)

    assert isinstance(cache, quant.DFlashDraftLmHeadCache)
    assert cache.mode == "fp8"
    assert (cache.num_org, cache.hidden_size) == (24, 64)
    # Rows padded to a multiple of 16 for torch._scaled_mm.
    assert cache.w_fp8 is not None and cache.w_fp8.shape == (32, 64)
    assert cache.w_scale_t is not None and cache.w_scale_t.shape == (1, 32)
    assert torch.equal(head.weight, w)
    assert _unsupported_derived_weight_cache_error(target_model) is None

    # Online updates write the target head in place; nothing rejects them now.
    new_w = torch.randn(32, 64, dtype=torch.bfloat16) * 3
    head.weight.data.copy_(new_w)

    # The refresh re-quantizes in place: captured graphs keep their pointers.
    ptrs = (cache.w_fp8.data_ptr(), cache.w_scale_t.data_ptr())
    quant.refresh_dflash_draft_lm_head(cache, head)
    assert (cache.w_fp8.data_ptr(), cache.w_scale_t.data_ptr()) == ptrs
    ref_fp8, ref_scale = quant._fp8_quant_rows_padded(new_w[:24])
    assert torch.equal(cache.w_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(cache.w_scale_t, ref_scale.t())

    with pytest.raises(ValueError, match="refresh needs"):
        quant.refresh_dflash_draft_lm_head(
            cache, nn.Embedding.from_pretrained(torch.randn(32, 48), freeze=True)
        )


def test_prepare_nvfp4_uses_the_shared_draft_lm_head_helpers():
    from sglang.srt.speculative import draft_lm_head_nvfp4 as shared

    w = torch.randn(40, 64, dtype=torch.bfloat16)
    head = nn.Embedding.from_pretrained(w.clone(), freeze=True)

    def fake_marlin(weight):
        packed, block_scales, global_scale = shared.quantize_nvfp4(weight)
        layer = nn.Module()
        layer.weight = nn.Parameter(packed, requires_grad=False)
        layer.weight_scale = nn.Parameter(block_scales, requires_grad=False)
        layer.weight_global_scale = nn.Parameter(global_scale, requires_grad=False)
        layer.workspace = torch.empty(1)
        return layer

    with (
        mock.patch.object(
            torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
        ),
        mock.patch.object(quant, "marlin_nvfp4", side_effect=fake_marlin) as m,
    ):
        cache = quant.prepare_dflash_draft_lm_head(head, "nvfp4", num_org=33)
        assert m.call_count == 1 and torch.equal(m.call_args.args[0], w[:33])
        assert cache.mode == "nvfp4" and (cache.num_org, cache.hidden_size) == (33, 64)
        assert cache.marlin_apply is shared.apply_fp4_marlin_linear

        new_w = torch.randn(40, 64, dtype=torch.bfloat16) * 5
        head.weight.data.copy_(new_w)
        ptr = cache.marlin_weight.data_ptr()
        quant.refresh_dflash_draft_lm_head(cache, head)
    assert cache.marlin_weight.data_ptr() == ptr
    packed, block_scales, global_scale = shared.quantize_nvfp4(new_w[:33])
    assert torch.equal(cache.marlin_weight, packed)
    assert torch.equal(
        cache.marlin_weight_scale.view(torch.uint8), block_scales.view(torch.uint8)
    )
    assert torch.equal(cache.marlin_weight_global_scale, global_scale)
    # The added-vocab-only TP rank (local num_org == 0) allocates no copy.
    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        assert quant.prepare_dflash_draft_lm_head(head, "nvfp4", num_org=0) is None


def test_prepare_fp8_pads_unaligned_num_org_and_project_slices_it_back():
    # torch._scaled_mm needs num_org % 16 == 0 (e.g. Llama 4 at TP=8: 25256 rows).
    num_org, k = 4100, 64
    head = nn.Embedding.from_pretrained(
        torch.randn(num_org + 60, k, dtype=torch.bfloat16), freeze=True
    )
    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        cache = quant.prepare_dflash_draft_lm_head(head, "fp8", num_org=num_org)
        assert cache is not None and cache.num_org == num_org
        assert cache.w_fp8.shape == (4112, k)
        assert cache.w_scale_t.shape == (1, 4112)
        assert not cache.w_fp8[num_org:].float().any()

        full = torch.randn(7, 4112, dtype=torch.bfloat16)
        with mock.patch.object(quant, "fp8_per_row_scaled_mm", return_value=full):
            out = quant.project_dflash_draft_lm_head(
                torch.randn(7, k, dtype=torch.bfloat16), cache, num_org=num_org
            )
    assert out.shape == (7, num_org) and out.is_contiguous()
    assert torch.equal(out, full[:, :num_org])


def test_chunked_quantization_matches_one_shot():
    # Chunking bounds the scratch memory; the results must stay byte-identical.
    torch.manual_seed(0)
    w = torch.randn(4100, 64, dtype=torch.bfloat16)
    ref_fp8, ref_scale = quant.fp8_quant_per_row(
        torch.nn.functional.pad(w, (0, 0, 0, -4100 % 16))
    )
    with mock.patch.object(quant, "_FP8_QUANT_CHUNK_ROWS", 7):
        w_fp8, w_scale = quant._fp8_quant_rows_padded(w)
    assert w_fp8.shape == (4112, 64) and w_scale.shape == (4112, 1)
    assert torch.equal(w_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(w_scale, ref_scale)
    # NVFP4's global amax is chunked too: a negative global amax in the first looped
    # chunk, then in the last partial one.
    from sglang.srt.speculative.draft_lm_head_nvfp4 import quantize_nvfp4

    for row in (None, 7, 4099):
        spiked = w.clone()
        if row is not None:
            spiked[row, 5] = -40.0
        one_shot = quantize_nvfp4(spiked, chunk_rows=1 << 20)
        chunked = quantize_nvfp4(spiked, chunk_rows=7)
        assert torch.equal(one_shot[2], (spiked.abs().amax().float() / (448.0 * 6.0)))
        assert torch.equal(one_shot[0], chunked[0])
        assert torch.equal(one_shot[1].float(), chunked[1].float())
        assert torch.equal(one_shot[2], chunked[2])

    aligned = w[:4096]
    one_shot = quant.fp8_quant_per_row(aligned)
    chunked = quant._fp8_quant_rows_padded(aligned)
    assert torch.equal(chunked[0].view(torch.uint8), one_shot[0].view(torch.uint8))
    assert torch.equal(chunked[1], one_shot[1])


def test_prepare_fp8_skips_non_bf16_heads_on_rocm():
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    # hipBLASLt row-wise torch._scaled_mm only returns BF16.
    fp16 = nn.Embedding.from_pretrained(
        torch.randn(32, 64, dtype=torch.float16), freeze=True
    )
    bf16 = nn.Embedding.from_pretrained(
        torch.randn(32, 64, dtype=torch.bfloat16), freeze=True
    )
    with (
        mock.patch.object(
            torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
        ),
        mock.patch.object(torch.version, "hip", "6.3.0"),
    ):
        assert quant.prepare_dflash_draft_lm_head(fp16, "fp8", num_org=32) is None
        assert _unsupported_derived_weight_cache_error(fp16) is None
        assert quant.prepare_dflash_draft_lm_head(bf16, "fp8", num_org=32) is not None


def test_project_dflash_draft_lm_head_dispatches_and_checks_shape():
    sentinel = torch.randn(7, 128, dtype=torch.bfloat16)
    called = {}

    def fake_apply(**kwargs):
        called.update(kwargs)
        return sentinel

    nvfp4_cache = quant.DFlashDraftLmHeadCache(
        mode="nvfp4",
        num_org=128,
        hidden_size=64,
        marlin_weight=torch.empty(1),
        marlin_weight_scale=torch.empty(1),
        marlin_weight_global_scale=torch.empty(1),
        marlin_workspace=torch.empty(1),
        marlin_apply=fake_apply,
    )

    h = torch.randn(7, 64, dtype=torch.bfloat16)
    assert quant.project_dflash_draft_lm_head(h, None, num_org=128) is None
    assert quant.project_dflash_draft_lm_head(h, nvfp4_cache, num_org=128) is None

    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        out = quant.project_dflash_draft_lm_head(h, nvfp4_cache, num_org=128)
        assert out is sentinel
        assert (called["size_n"], called["size_k"], called["bias"]) == (128, 64, None)
        assert quant.project_dflash_draft_lm_head(h, nvfp4_cache, num_org=64) is None
        assert (
            quant.project_dflash_draft_lm_head(
                torch.randn(7, 32, dtype=torch.bfloat16), nvfp4_cache, num_org=128
            )
            is None
        )

        fp8_cache = quant.DFlashDraftLmHeadCache(
            mode="fp8",
            num_org=128,
            hidden_size=64,
            w_fp8=torch.empty((128, 64), dtype=torch.float8_e4m3fn),
            w_scale_t=torch.ones((1, 128), dtype=torch.float32),
        )
        with mock.patch.object(
            quant, "fp8_per_row_scaled_mm", return_value=sentinel
        ) as scaled_mm_mock:
            out_fp8 = quant.project_dflash_draft_lm_head(h, fp8_cache, num_org=128)
        assert out_fp8 is sentinel
        scaled_mm_mock.assert_called_once_with(h, fp8_cache.w_fp8, fp8_cache.w_scale_t)


def test_worker_maybe_build_draft_sampler_wiring():
    from sglang.srt.models.dflash import DFlash2DraftModel
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    w = torch.randn(32, 64, dtype=torch.bfloat16)
    lm_head = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    fake_cache = quant.DFlashDraftLmHeadCache(
        mode="fp8",
        num_org=32,
        hidden_size=64,
        w_fp8=torch.empty((32, 64), dtype=torch.float8_e4m3fn),
        w_scale_t=torch.ones((1, 32), dtype=torch.float32),
    )

    adapter = object()

    def dflash2_draft(hot_head_weight=None):
        # Passes the worker's DFlash2DraftModel type check without building a model.
        draft = mock.NonCallableMock(spec=DFlash2DraftModel)
        draft.lm_head = None
        draft.draft_lm_head_cache = None
        draft.hot_head_weight = hot_head_weight
        return draft

    def make_worker(*, selector=None, lilicorr=None, dtype=None, draft_model=None):
        # Bind the unbound method to a stand-in rather than skip __init__ via __new__.
        worker = SimpleNamespace(
            _selector_sampler_cls=worker_mod.DFlashWorkerV2._selector_sampler_cls,
            _target_tp_rank=0,
            block_size=4,
            device="cpu",
            selector=selector,
            lilicorr=lilicorr,
            corrector=None,
            xpress=None,
            _is_domino=False,
            _megakernel_dflash_runtime=None,
            _selector_sampling_enabled=False,
            _lilicorr_sampling_enabled=False,
            _acceptance_estimator=None,
            _fused_select=None,
            _draft_lm_head_dtype=dtype,
            _lilicorr_lm_head_cache=None,
            _sampling_lm_head=lm_head,
            _draft_lm_head_caches=[],
            draft_model=draft_model or dflash2_draft(),
            draft_model_runner=SimpleNamespace(
                sampling_params_pool=SimpleNamespace(table=object()),
                memory_saver_adapter=adapter,
            ),
            _target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model=SimpleNamespace(
                        lm_head=lm_head,
                        get_input_embeddings=lambda: lm_head,
                    )
                )
            ),
        )
        cls = worker_mod.DFlashWorkerV2
        worker._selector_reads_draft_lm_head_cache = MethodType(
            cls._selector_reads_draft_lm_head_cache, worker
        )
        worker._build_draft_lm_head_cache = MethodType(
            cls._build_draft_lm_head_cache, worker
        )
        # Unwrap @in_draft_model_scope, which needs a real draft model runner.
        worker.refresh_weight_copies = MethodType(
            cls.refresh_weight_copies.__wrapped__, worker
        )
        return worker

    def build(worker):
        return worker_mod.DFlashWorkerV2._maybe_build_draft_sampler(worker)

    fake_exec = SimpleNamespace(
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 2]))
        )
    )
    fake_parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))

    # 1. Greedy _DflashDraftSampler path (both flag unset and flag set).
    for flag, expected_cache in ((None, None), ("fp8", fake_cache)):
        worker = make_worker(dtype=flag)
        with (
            mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
            mock.patch.object(worker_mod, "get_parallel", return_value=fake_parallel),
            mock.patch.object(
                worker_mod,
                "prepare_dflash_draft_lm_head",
                return_value=expected_cache,
            ) as prep_mock,
        ):
            sampler = build(worker)
        assert isinstance(sampler, worker_mod._DflashDraftSampler)
        assert sampler.quant_lm_head is expected_cache
        if flag is None:
            prep_mock.assert_not_called()
        else:
            prep_mock.assert_called_once_with(
                lm_head,
                flag,
                num_org=32,
                is_quantized=False,
                memory_saver_adapter=adapter,
            )

        # Verify __call__ routes through project_dflash_draft_lm_head when cached.
        hidden = torch.randn(4, 64, dtype=torch.bfloat16)
        fake_logits = torch.zeros((3, 32), dtype=torch.bfloat16)
        fake_logits[0, 5] = 10.0
        fake_logits[1, 7] = 10.0
        fake_logits[2, 9] = 10.0
        with mock.patch.object(
            worker_mod,
            "project_dflash_draft_lm_head",
            return_value=fake_logits if expected_cache is not None else None,
        ) as proj_mock:
            sampler(hidden)
        proj_mock.assert_called_once()
        if expected_cache is not None:
            assert sampler.out[:3].tolist() == [5, 7, 9]

    # 2. Selector path wires draft_model.lm_head and draft_model.draft_lm_head_cache.
    selector_worker = make_worker(selector=object(), dtype="nvfp4")
    selector_worker._selector_sampler_cls = mock.Mock(return_value="selector_sampler")
    with (
        mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
    ):
        assert build(selector_worker) == "selector_sampler"
    assert selector_worker.draft_model.lm_head is lm_head
    assert selector_worker.draft_model.draft_lm_head_cache is fake_cache
    prep_mock.assert_called_once_with(
        lm_head, "nvfp4", num_org=32, is_quantized=False, memory_saver_adapter=adapter
    )

    # 2b. Selector with fused_select active skips preparation and logs a warning.
    fused_worker = make_worker(selector=object(), dtype="nvfp4")
    fused_worker._fused_select = object()
    fused_worker._selector_sampler_cls = mock.Mock(
        return_value="fused_selector_sampler"
    )
    with (
        mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
        mock.patch.object(worker_mod.logger, "warning") as warn_mock,
    ):
        assert build(fused_worker) == "fused_selector_sampler"
    assert fused_worker.draft_model.draft_lm_head_cache is None
    prep_mock.assert_not_called()
    warn_mock.assert_called_once()
    assert "fused selection" in warn_mock.call_args.args[-1]

    # 2c. Selector with a bound runtime draft sampler skips preparation and warns.
    runtime_sampler = object()
    runtime_worker = make_worker(selector=object(), dtype="fp8")
    runtime_worker._megakernel_dflash_runtime = SimpleNamespace(
        draft_sampler=mock.Mock(return_value=runtime_sampler)
    )
    with (
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
        mock.patch.object(worker_mod.logger, "warning") as warn_mock,
    ):
        bound = build(runtime_worker)
    assert isinstance(bound, worker_mod._BoundRuntimeDraftSampler)
    assert bound.runtime_sampler is runtime_sampler
    assert runtime_worker.draft_model.draft_lm_head_cache is None
    prep_mock.assert_not_called()
    warn_mock.assert_called_once()
    assert "bound DFLASH runtime" in warn_mock.call_args.args[0]

    # 2d. Drafts that never read the cache get none: a DSpine draft (not a
    # DFlash2DraftModel) and a DFlash2 draft under --speculative-token-map.
    dspine_draft = SimpleNamespace(lm_head=None)
    token_map_draft = dflash2_draft(hot_head_weight=torch.empty(8, 64))
    for draft, reason in (
        (dspine_draft, "does not read it"),
        (token_map_draft, "--speculative-token-map"),
    ):
        skip_worker = make_worker(selector=object(), dtype="fp8", draft_model=draft)
        skip_worker._selector_sampler_cls = mock.Mock(return_value="sampler")
        with (
            mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
            mock.patch.object(
                worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
            ) as prep_mock,
            mock.patch.object(worker_mod.logger, "warning") as warn_mock,
        ):
            assert build(skip_worker) == "sampler"
        prep_mock.assert_not_called()
        assert skip_worker._draft_lm_head_caches == []
        assert draft.lm_head is lm_head
        warn_mock.assert_called_once()
        assert reason in warn_mock.call_args.args[-1]
    assert token_map_draft.draft_lm_head_cache is None
    assert vars(dspine_draft) == {"lm_head": lm_head}

    # 2e. An online weight update re-quantizes every cache the worker built.
    with mock.patch.object(worker_mod, "refresh_dflash_draft_lm_head") as refresh_mock:
        selector_worker.refresh_weight_copies()
    refresh_mock.assert_called_once_with(fake_cache, lm_head)

    # 3. LiLiCorr path passes quant_cache into build_lilicorr_draft_sampler.
    lilicorr_worker = make_worker(lilicorr=object(), dtype="fp8")
    with (
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
        mock.patch.object(
            worker_mod, "build_lilicorr_draft_sampler", return_value="lilicorr_sampler"
        ) as build_mock,
    ):
        assert build(lilicorr_worker) == "lilicorr_sampler"
    prep_mock.assert_called_once_with(
        lm_head, "fp8", num_org=32, is_quantized=False, memory_saver_adapter=adapter
    )
    assert build_mock.call_args.kwargs["quant_cache"] is fake_cache


def test_fp8_quant_per_row_shared_with_dspark_and_accurate():
    from sglang.srt.models import dspark

    assert dspark.fp8_quant_per_row is quant.fp8_quant_per_row
    assert dspark.fp8_per_row_scaled_mm is quant.fp8_per_row_scaled_mm

    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.03
    w_q, w_s = quant.fp8_quant_per_row(w)
    assert w_q.dtype == torch.float8_e4m3fn
    assert w_s.shape == (64, 1)
    deq = w_q.float() * w_s
    cos = torch.nn.functional.cosine_similarity(
        w.float().flatten(), deq.flatten(), dim=0
    ).item()
    assert cos > 0.998


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["fp8", "nvfp4"])
@pytest.mark.parametrize("num_org", [4096, 4100])  # 4100: not a multiple of 16
def test_cuda_draft_lm_head_numerical_accuracy(mode, num_org):
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    if mode == "nvfp4" and not is_blackwell_supported():
        pytest.skip("nvfp4 draft lm_head requires NVIDIA Blackwell (SM100+)")
    if mode == "fp8" and (
        (is_hip() and not is_gfx95_supported())
        or (not is_hip() and get_device_sm() < 89)
    ):
        pytest.skip("fp8 draft lm_head requires NVIDIA CUDA SM89+ or ROCm gfx95x")

    torch.manual_seed(0)
    padded_extra, hidden_size, batch_tokens, topk = 64, 512, 7, 16
    weight = (
        torch.randn(
            num_org + padded_extra, hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.03
    )
    head = nn.Embedding.from_pretrained(weight.clone(), freeze=True)
    hidden = torch.randn(batch_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")

    ref = torch.matmul(hidden, head.weight[:num_org].T)
    cache = quant.prepare_dflash_draft_lm_head(head, mode, num_org=num_org)
    assert isinstance(cache, quant.DFlashDraftLmHeadCache)
    assert torch.equal(head.weight, weight)
    assert _unsupported_derived_weight_cache_error(head) is None

    out = quant.project_dflash_draft_lm_head(hidden, cache, num_org=num_org)
    assert out is not None
    assert out.shape == ref.shape
    assert out.dtype == hidden.dtype

    cos = torch.nn.functional.cosine_similarity(
        ref.float().flatten(), out.float().flatten(), dim=0
    ).item()
    ref_top = torch.topk(ref.float(), topk, dim=-1).indices
    out_top = torch.topk(out.float(), topk, dim=-1).indices
    overlap = (
        sum(
            len(set(ref_top[i].tolist()) & set(out_top[i].tolist())) / topk
            for i in range(batch_tokens)
        )
        / batch_tokens
    )

    min_cos = 0.995 if mode == "fp8" else 0.985
    min_overlap = 0.85 if mode == "fp8" else 0.70
    assert cos > min_cos, f"{mode} cosine similarity {cos:.4f} <= {min_cos}"
    assert overlap > min_overlap, (
        f"{mode} top-{topk} overlap {overlap:.3f} <= {min_overlap}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
