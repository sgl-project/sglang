"""Unit tests for --speculative-dflash-lm-head-dtype (online NVFP4 Marlin & FP8 draft lm_head)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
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


def test_prepare_rejects_online_weight_updates_via_derived_cache_error():
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        WeightUpdater,
        _unsupported_derived_weight_cache_error,
    )

    w = torch.randn(32, 64, dtype=torch.bfloat16)
    head = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    target_model = nn.Sequential(head)

    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        cache = quant.prepare_dflash_draft_lm_head(head, "fp8", num_org=24)

    assert isinstance(cache, quant.DFlashDraftLmHeadCache)
    assert cache.mode == "fp8"
    assert (cache.num_org, cache.hidden_size) == (24, 64)
    # Rows padded to a multiple of 16 for torch._scaled_mm.
    assert cache.w_fp8 is not None and cache.w_fp8.shape == (32, 64)
    assert cache.w_scale_t is not None and cache.w_scale_t.shape == (1, 32)
    assert torch.equal(head.weight, w)

    error = _unsupported_derived_weight_cache_error(target_model)
    assert error is not None and "--speculative-dflash-lm-head-dtype" in error

    updater = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: target_model,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    with mock.patch(
        "sglang.srt.weight_cache.utils.get_model",
        return_value=SimpleNamespace(weight_cache_mode="off"),
    ):
        ok, msg = updater.update_weights_from_tensor(
            [("0.weight", torch.zeros_like(w))], load_format="direct"
        )
    assert not ok
    assert msg == error
    assert torch.equal(head.weight, w)

    # Rank-uniformity: an added-vocab-only TP rank (local num_org == 0, global
    # has_org_vocab=True) allocates no cache but still marks the head for rejection.
    added_only = nn.Embedding.from_pretrained(w.clone(), freeze=True)
    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        assert (
            quant.prepare_dflash_draft_lm_head(
                added_only, "fp8", num_org=0, has_org_vocab=True
            )
            is None
        )
    assert _unsupported_derived_weight_cache_error(added_only) == error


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
        amax = quant._abs_amax_chunked(w)
    assert w_fp8.shape == (4112, 64) and w_scale.shape == (4112, 1)
    assert torch.equal(w_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(w_scale, ref_scale)
    assert amax.dtype == w.dtype and torch.equal(amax, w.abs().amax())
    # A negative global amax in the first looped chunk, then in the last partial one.
    for row in (7, 4099):
        spiked = w.clone()
        spiked[row, 5] = -40.0
        with mock.patch.object(quant, "_FP8_QUANT_CHUNK_ROWS", 7):
            assert torch.equal(quant._abs_amax_chunked(spiked), spiked.abs().amax())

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

    def make_worker(*, selector=None, lilicorr=None, dtype=None):
        worker = object.__new__(worker_mod.DFlashWorkerV2)
        worker._target_tp_rank = 0
        worker.block_size = 4
        worker.device = "cpu"
        worker.selector = selector
        worker.lilicorr = lilicorr
        worker.corrector = None
        worker._is_domino = False
        worker._megakernel_dflash_runtime = None
        worker._selector_sampling_enabled = False
        worker._lilicorr_sampling_enabled = False
        worker._acceptance_estimator = None
        worker._fused_select = None
        worker._draft_lm_head_dtype = dtype
        worker._lilicorr_lm_head_cache = None
        worker._sampling_lm_head = lm_head
        worker.draft_model = SimpleNamespace(lm_head=None, draft_lm_head_cache=None)
        worker.draft_model_runner = SimpleNamespace(
            sampling_params_pool=SimpleNamespace(table=object())
        )
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(
                    lm_head=lm_head,
                    get_input_embeddings=lambda: lm_head,
                )
            )
        )
        return worker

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
            sampler = worker._maybe_build_draft_sampler()
        assert isinstance(sampler, worker_mod._DflashDraftSampler)
        assert sampler.quant_lm_head is expected_cache
        if flag is None:
            prep_mock.assert_not_called()
        else:
            prep_mock.assert_called_once_with(
                lm_head, flag, num_org=32, is_quantized=False, has_org_vocab=True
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
    with (
        mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
        mock.patch.object(
            worker_mod.DFlashWorkerV2,
            "_selector_sampler_cls",
            return_value="selector_sampler",
        ),
    ):
        assert selector_worker._maybe_build_draft_sampler() == "selector_sampler"
    assert selector_worker.draft_model.lm_head is lm_head
    assert selector_worker.draft_model.draft_lm_head_cache is fake_cache
    prep_mock.assert_called_once_with(
        lm_head, "nvfp4", num_org=32, is_quantized=False, has_org_vocab=True
    )

    # 2b. Selector with fused_select active skips preparation and logs a warning.
    fused_worker = make_worker(selector=object(), dtype="nvfp4")
    fused_worker._fused_select = object()
    with (
        mock.patch.object(worker_mod, "get_exec", return_value=fake_exec),
        mock.patch.object(
            worker_mod, "prepare_dflash_draft_lm_head", return_value=fake_cache
        ) as prep_mock,
        mock.patch.object(
            worker_mod.DFlashWorkerV2,
            "_selector_sampler_cls",
            return_value="fused_selector_sampler",
        ),
        mock.patch.object(worker_mod.logger, "warning") as warn_mock,
    ):
        assert fused_worker._maybe_build_draft_sampler() == "fused_selector_sampler"
    assert fused_worker.draft_model.draft_lm_head_cache is None
    prep_mock.assert_not_called()
    warn_mock.assert_called_once()
    assert "fused selection" in warn_mock.call_args.args[0]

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
        bound = runtime_worker._maybe_build_draft_sampler()
    assert isinstance(bound, worker_mod._BoundRuntimeDraftSampler)
    assert bound.runtime_sampler is runtime_sampler
    assert runtime_worker.draft_model.draft_lm_head_cache is None
    prep_mock.assert_not_called()
    warn_mock.assert_called_once()
    assert "bound DFLASH runtime" in warn_mock.call_args.args[0]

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
        assert lilicorr_worker._maybe_build_draft_sampler() == "lilicorr_sampler"
    prep_mock.assert_called_once_with(
        lm_head, "fp8", num_org=32, is_quantized=False, has_org_vocab=True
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
    assert _unsupported_derived_weight_cache_error(head) is not None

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
