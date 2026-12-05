from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.kernels.ops.attention.flashinfer_sm120_prims import (
    INVALID_PRIMS_SCALE,
    probe_sm120_fp8_prims_capabilities,
    resolve_prims_scalar_scale,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterPrefill,
    MultiItemScoringParams,
    PrefillMetadata,
    WrapperDispatch,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_fake_layer(
    *,
    num_qo_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    v_head_dim: int = 256,
    logit_cap: float = 0.0,
    sliding_window_size: int = -1,
    is_cross_attention: bool = False,
    attn_type: AttentionType = AttentionType.DECODER,
    k_scale_float=1.0,
    v_scale_float=1.0,
    q_scale_float=None,
    k_scale=None,
    v_scale=None,
    q_scale=None,
    sinks=None,
    scaling: float | None = None,
):
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_qo_heads,
        tp_k_head_num=num_kv_heads,
        tp_v_head_num=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        logit_cap=logit_cap,
        sliding_window_size=sliding_window_size,
        is_cross_attention=is_cross_attention,
        attn_type=attn_type,
        k_scale_float=k_scale_float,
        v_scale_float=v_scale_float,
        q_scale_float=q_scale_float,
        k_scale=k_scale,
        v_scale=v_scale,
        q_scale=q_scale,
        sinks=sinks,
        scaling=(head_dim**-0.5) if scaling is None else scaling,
    )


def _make_stub_backend(
    *,
    page_size: int = 16,
    use_ragged: bool = True,
    extend_no_prefix: bool = True,
    num_qo_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    o_dtype: torch.dtype = torch.bfloat16,
    prims_paged_available: bool = True,
):
    backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    backend.num_wrappers = 1
    backend.dispatch_reason = None
    backend.skip_prefill = False
    backend.prefill_uses_dequant_workspace = False
    backend.flashinfer_kv_cache_dtype = torch.float8_e4m3fn
    backend.page_size = page_size
    backend.dq_page_table = None
    backend._sm120_prims_enabled = True
    backend._sm120_prims_supported_head_dims = frozenset((32, 64, 128, 256))
    backend._sm120_prims_supported_page_sizes = frozenset((16, 32, 64, 128))
    backend._sm120_prims_num_qo_heads = num_qo_heads
    backend._sm120_prims_num_kv_heads = num_kv_heads
    backend._sm120_prims_head_dim = head_dim
    backend._sm120_prims_o_dtype = o_dtype
    backend._sm120_prims_planned_sm_scale = head_dim**-0.5
    backend.token_to_kv_pool = SimpleNamespace(
        dtype=torch.float8_e4m3fn,
        store_dtype=torch.float8_e4m3fn,
        kv_cache_layout="nhd",
    )
    backend.kv_cache_quant_method = SimpleNamespace(needs_global_scale=lambda: False)
    backend.forward_metadata = PrefillMetadata(
        prefill_wrappers=[Mock()],
        use_ragged=use_ragged,
        extend_no_prefix=extend_no_prefix,
        prims_ragged_wrappers=[Mock()] if use_ragged else [None],
        prims_paged_wrappers=[Mock()] if prims_paged_available else [None],
    )
    return backend


def test_probe_sm120_capabilities_checks_env_and_compute_capability():
    with envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(False):
        assert probe_sm120_fp8_prims_capabilities("cuda:0") == (
            False,
            frozenset(),
            frozenset(),
        )

    with (
        envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        patch("torch.cuda.is_available", return_value=False),
    ):
        assert probe_sm120_fp8_prims_capabilities("cuda:0") == (
            False,
            frozenset(),
            frozenset(),
        )

    for cap in ((8, 9), (9, 0), (10, 0), (12, 1)):
        with (
            envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=cap),
        ):
            assert probe_sm120_fp8_prims_capabilities("cuda:0") == (
                False,
                frozenset(),
                frozenset(),
            )


def test_probe_sm120_capabilities_queries_flashinfer_or_falls_back():
    fake_sm120_fmha = SimpleNamespace(
        _check_cutlass_dsl_version=lambda: None,
        SM120PrimsBatchPrefillBackend=object,
    )
    fake_sm120 = SimpleNamespace(
        SM120FusedMultiHeadAttentionFP8ForwardTMA=SimpleNamespace(
            SUPPORTED_HEAD_TILES=(64, 128, 256),
            SUPPORTED_PAGE_SIZES=(16, 32, 64),
        )
    )
    with (
        envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch.dict(
            "sys.modules",
            {
                "cutlass": SimpleNamespace(experimental=object()),
                "cutlass.experimental": object(),
                "flashinfer.attention.cute_dsl": SimpleNamespace(
                    sm120_fmha=fake_sm120_fmha
                ),
                "flashinfer.attention.cute_dsl.sm120_fmha": fake_sm120_fmha,
                "flashinfer.cute_dsl.attention.fmha.sm120": fake_sm120,
            },
        ),
    ):
        ok, hdims, psizes = probe_sm120_fp8_prims_capabilities("cuda:0")
        assert ok is True
        assert hdims == frozenset((64, 128, 256))
        assert psizes == frozenset((16, 32, 64))

    def _raise():
        raise RuntimeError("cutlass too old")

    fake_bad = SimpleNamespace(
        _check_cutlass_dsl_version=_raise,
        SM120PrimsBatchPrefillBackend=object,
    )
    with (
        envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        patch.dict(
            "sys.modules",
            {
                "cutlass": SimpleNamespace(experimental=object()),
                "cutlass.experimental": object(),
                "flashinfer.attention.cute_dsl": SimpleNamespace(sm120_fmha=fake_bad),
                "flashinfer.attention.cute_dsl.sm120_fmha": fake_bad,
                "flashinfer.cute_dsl.attention.fmha.sm120": fake_sm120,
            },
        ),
    ):
        assert probe_sm120_fp8_prims_capabilities("cuda:0") == (
            False,
            frozenset(),
            frozenset(),
        )


def test_resolve_prims_scalar_scale():
    assert resolve_prims_scalar_scale(0.5, None) == 0.5
    assert resolve_prims_scalar_scale(None, 0.25) == 0.25
    assert resolve_prims_scalar_scale(None, None) == 1.0
    assert resolve_prims_scalar_scale(None, None, allow_none=True) is None
    assert resolve_prims_scalar_scale(0.5, torch.tensor(0.5)) == 0.5
    assert resolve_prims_scalar_scale(None, torch.tensor(0.5)) is INVALID_PRIMS_SCALE
    assert resolve_prims_scalar_scale(torch.tensor(0.5), None) is INVALID_PRIMS_SCALE
    assert resolve_prims_scalar_scale(0.0, None) is INVALID_PRIMS_SCALE
    assert resolve_prims_scalar_scale(-1.0, None) is INVALID_PRIMS_SCALE
    assert resolve_prims_scalar_scale(float("nan"), None) is INVALID_PRIMS_SCALE
    assert resolve_prims_scalar_scale(True, None) is INVALID_PRIMS_SCALE


@pytest.mark.parametrize(
    "kwargs,expect_enabled,expect_paged",
    [
        ({}, True, True),
        ({"page_size": 1}, True, False),
        ({"page_size": 8}, True, False),
        ({"head_dim": 96, "v_head_dim": 96}, False, False),
        ({"head_dim": 128, "v_head_dim": 64}, False, False),
        ({"kv_cache_dtype": torch.bfloat16}, False, False),
        ({"dtype": torch.float32}, False, False),
        ({"skip_prefill": True}, False, False),
        ({"prefill_uses_dequant_workspace": True}, False, False),
        ({"enable_deterministic": True}, False, False),
        ({"enable_mis": True}, False, False),
        ({"is_multimodal": True}, False, False),
        ({"is_dllm_model": True}, False, False),
        ({"dispatch_reason": WrapperDispatch.CROSS_ATTENTION}, False, False),
        ({"dispatch_reason": WrapperDispatch.SLIDING_WINDOW}, True, True),
    ],
)
def test_init_sm120_prims_wrappers_matrix(kwargs, expect_enabled, expect_paged):
    backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    backend.num_wrappers = 2 if kwargs.get("dispatch_reason") is not None else 1
    backend.dispatch_reason = kwargs.get("dispatch_reason")
    backend.skip_prefill = kwargs.get("skip_prefill", False)
    backend.prefill_uses_dequant_workspace = kwargs.get(
        "prefill_uses_dequant_workspace", False
    )
    backend.flashinfer_kv_cache_dtype = kwargs.get(
        "kv_cache_dtype", torch.float8_e4m3fn
    )
    backend.enable_deterministic = kwargs.get("enable_deterministic", False)
    backend.enable_mis = kwargs.get("enable_mis", False)
    backend.is_multimodal = kwargs.get("is_multimodal", False)
    backend.is_dllm_model = kwargs.get("is_dllm_model", False)
    backend.page_size = kwargs.get("page_size", 16)

    head_dim = kwargs.get("head_dim", 256)
    v_head_dim = kwargs.get("v_head_dim", head_dim)
    dtype = kwargs.get("dtype", torch.bfloat16)

    model_runner = SimpleNamespace(
        device="cpu",
        dtype=dtype,
        model_config=SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            get_max_num_attention_heads=lambda: 24,
            get_num_kv_heads=lambda tp, dcp=1: 4,
        ),
    )

    with (
        get_parallel().override(attn_tp_size=1, attn_dcp_size=1),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.probe_sm120_fp8_prims_capabilities",
            return_value=(
                True,
                frozenset((32, 64, 128, 256)),
                frozenset((16, 32, 64, 128)),
            ),
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.BatchPrefillWithRaggedKVCacheWrapper",
            side_effect=lambda *a, **k: SimpleNamespace(
                kind="ragged", backend=k.get("backend")
            ),
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.BatchPrefillWithPagedKVCacheWrapper",
            side_effect=lambda *a, **k: SimpleNamespace(
                kind="paged", backend=k.get("backend")
            ),
        ),
    ):
        backend._init_sm120_prims_prefill(model_runner, init_new_workspace=True)

    assert backend._sm120_prims_enabled is expect_enabled
    if not expect_enabled:
        assert all(w is None for w in backend.prefill_wrappers_ragged_prims)
        assert all(w is None for w in backend.prefill_wrappers_paged_prims)
    elif kwargs.get("dispatch_reason") == WrapperDispatch.SLIDING_WINDOW:
        assert backend.prefill_wrappers_ragged_prims[0] is None
        assert backend.prefill_wrappers_paged_prims[0] is None
        assert backend.prefill_wrappers_ragged_prims[1] is not None
        assert backend.prefill_wrappers_paged_prims[1] is not None
    else:
        assert (backend.prefill_wrappers_ragged_prims[0] is not None) is True
        assert (backend.prefill_wrappers_paged_prims[0] is not None) is expect_paged


def test_resolve_extend_plan_eligibility_and_fallback_gates():
    q = torch.empty(4, 24 * 256, dtype=torch.bfloat16)
    k = torch.empty(4, 4, 256, dtype=torch.bfloat16)
    v = torch.empty(4, 4, 256, dtype=torch.bfloat16)
    kv_cache = (
        torch.empty(16, 4, 256, dtype=torch.float8_e4m3fn),
        torch.empty(16, 4, 256, dtype=torch.float8_e4m3fn),
    )
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        cross_attention_custom_mask=None,
    )

    with (
        envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        patch("torch.cuda.is_available", return_value=False),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.is_in_tc_piecewise_cuda_graph",
            return_value=False,
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.is_in_breakable_cuda_graph",
            return_value=False,
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.is_in_full_prefill_graph",
            return_value=False,
        ),
    ):
        # Eligible cold prefill even with page_size=1
        b_cold_p1 = _make_stub_backend(
            page_size=1,
            use_ragged=True,
            extend_no_prefix=True,
            prims_paged_available=False,
        )
        route = b_cold_p1._resolve_sm120_prims_extend_plan(
            layer=_make_fake_layer(),
            forward_batch=fb,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            wrapper_idx=0,
        )
        assert route is not None and route[0] is not None and route[1] is None

        # Paged prefill (use_ragged=False) with page_size=1 falls back completely to FA2
        b_paged_p1 = _make_stub_backend(
            page_size=1,
            use_ragged=False,
            extend_no_prefix=False,
            prims_paged_available=False,
        )
        assert (
            b_paged_p1._resolve_sm120_prims_extend_plan(
                layer=_make_fake_layer(),
                forward_batch=fb,
                q=q,
                k=k,
                v=v,
                kv_cache=kv_cache,
                wrapper_idx=0,
            )
            is None
        )

        # Paged prefill with page_size=16 routes to prims_paged
        b_paged_p16 = _make_stub_backend(
            page_size=16,
            use_ragged=False,
            extend_no_prefix=False,
            prims_paged_available=True,
        )
        route_p16 = b_paged_p16._resolve_sm120_prims_extend_plan(
            layer=_make_fake_layer(),
            forward_batch=fb,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            wrapper_idx=0,
        )
        assert (
            route_p16 is not None and route_p16[0] is None and route_p16[1] is not None
        )

        # Per-layer fallback conditions
        fallback_layers = [
            _make_fake_layer(logit_cap=50.0),
            _make_fake_layer(sliding_window_size=64),
            _make_fake_layer(sinks=torch.zeros(24)),
            _make_fake_layer(is_cross_attention=True),
            _make_fake_layer(attn_type=AttentionType.ENCODER_ONLY),
            _make_fake_layer(head_dim=128),
            _make_fake_layer(v_head_dim=128),
            _make_fake_layer(num_qo_heads=16),
            _make_fake_layer(num_kv_heads=2),
            _make_fake_layer(scaling=0.125),
            _make_fake_layer(k_scale_float=None, k_scale=torch.tensor(0.5)),
            _make_fake_layer(v_scale_float=None, v_scale=torch.tensor(0.5)),
            _make_fake_layer(q_scale_float=None, q_scale=torch.tensor(0.5)),
        ]
        for layer in fallback_layers:
            assert (
                b_paged_p16._resolve_sm120_prims_extend_plan(
                    layer=layer,
                    forward_batch=fb,
                    q=q,
                    k=k,
                    v=v,
                    kv_cache=kv_cache,
                    wrapper_idx=0,
                )
                is None
            )

        # Env kill-switch forces FA2 fallback dynamically
        with envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(False):
            assert (
                b_paged_p16._resolve_sm120_prims_extend_plan(
                    layer=_make_fake_layer(),
                    forward_batch=fb,
                    q=q,
                    k=k,
                    v=v,
                    kv_cache=kv_cache,
                    wrapper_idx=0,
                )
                is None
            )

        # Empty Q / missing K / non-FP8 KV / non-EXTEND modes fall back
        assert (
            b_cold_p1._resolve_sm120_prims_extend_plan(
                layer=_make_fake_layer(),
                forward_batch=fb,
                q=q[:0],
                k=k[:0],
                v=v[:0],
                kv_cache=kv_cache,
                wrapper_idx=0,
            )
            is None
        )
        assert (
            b_cold_p1._resolve_sm120_prims_extend_plan(
                layer=_make_fake_layer(),
                forward_batch=fb,
                q=q,
                k=None,
                v=None,
                kv_cache=kv_cache,
                wrapper_idx=0,
            )
            is None
        )
        for bad_mode in (
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.DLLM_EXTEND,
            ForwardMode.DECODE,
        ):
            assert (
                b_paged_p16._resolve_sm120_prims_extend_plan(
                    layer=_make_fake_layer(),
                    forward_batch=SimpleNamespace(forward_mode=bad_mode),
                    q=q,
                    k=k,
                    v=v,
                    kv_cache=kv_cache,
                    wrapper_idx=0,
                )
                is None
            )

    # CUDA graph capture/replay always falls back to FA2
    for cg_patch in (
        "is_in_tc_piecewise_cuda_graph",
        "is_in_breakable_cuda_graph",
        "is_in_full_prefill_graph",
    ):
        with (
            envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
            patch(
                f"sglang.srt.layers.attention.flashinfer_backend.{cg_patch}",
                return_value=True,
            ),
        ):
            assert (
                b_paged_p16._resolve_sm120_prims_extend_plan(
                    layer=_make_fake_layer(),
                    forward_batch=fb,
                    q=q,
                    k=k,
                    v=v,
                    kv_cache=kv_cache,
                    wrapper_idx=0,
                )
                is None
            )
            assert not b_paged_p16._can_plan_sm120_prims(fb, MultiItemScoringParams())

    # __new__ test stubs (without __init__) never raise AttributeError
    bare = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    bare.forward_metadata = PrefillMetadata(
        prefill_wrappers=[Mock()], use_ragged=True, extend_no_prefix=True
    )
    assert not bare._can_plan_sm120_prims(fb, MultiItemScoringParams())
    assert (
        bare._resolve_sm120_prims_extend_plan(
            layer=_make_fake_layer(),
            forward_batch=fb,
            q=q,
            k=k,
            v=v,
            kv_cache=kv_cache,
            wrapper_idx=0,
        )
        is None
    )


def test_hnd_pool_resolution_and_plan_run_agreement():
    # Composite/hybrid pool may omit top-level kv_cache_layout while layer_router exposes FULL view.
    backend = _make_stub_backend(page_size=16, use_ragged=False, extend_no_prefix=False)
    full_view_hnd = SimpleNamespace(kv_cache_layout="hnd")
    backend.token_to_kv_pool = SimpleNamespace(
        dtype=torch.float8_e4m3fn,
        store_dtype=torch.float8_e4m3fn,
        layer_router=SimpleNamespace(
            view=lambda kind: full_view_hnd if kind == IdSpaceKind.FULL else None
        ),
    )
    assert backend._resolve_prims_pool_is_hnd() is True

    # Missing FULL key falls back to top-level token_to_kv_pool.kv_cache_layout.
    backend.token_to_kv_pool = SimpleNamespace(
        dtype=torch.float8_e4m3fn,
        store_dtype=torch.float8_e4m3fn,
        kv_cache_layout="nhd",
        layer_router=SimpleNamespace(
            view=lambda kind: (_ for _ in ()).throw(KeyError(kind))
        ),
    )
    assert backend._resolve_prims_pool_is_hnd() is False

    layer = _make_fake_layer(head_dim=256, num_kv_heads=4)
    hnd_k = torch.empty((4, 4, 16, 256), dtype=torch.float8_e4m3fn)
    hnd_v = torch.empty((4, 4, 16, 256), dtype=torch.float8_e4m3fn)

    # Planned as NHD gather (prims_pool_is_hnd=False) -> NEVER return raw HND or squeeze/gather 4D HND.
    nhd_meta = PrefillMetadata(
        prefill_wrappers=[Mock()],
        use_ragged=False,
        extend_no_prefix=False,
        prims_page_tok_start=torch.tensor([0], dtype=torch.int32),
        prims_page_valid_len=torch.tensor([16], dtype=torch.int32),
        prims_kv_indices=torch.arange(16, dtype=torch.int32),
        prims_total_pages=1,
        prims_pool_is_hnd=False,
    )
    assert backend._get_prims_hnd_kv_cache((hnd_k, hnd_v), nhd_meta, layer) is None
    with (
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.is_hnd_paged_kv_pool",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.gather_nhd_kv_to_hnd_pages"
        ) as gather_mock,
    ):
        assert backend._get_prims_hnd_kv_cache((hnd_k, hnd_v), nhd_meta, layer) is None
        gather_mock.assert_not_called()

    # Planned as physical HND (prims_pool_is_hnd=True) -> requires HND pool, never gathers NHD.
    hnd_meta = PrefillMetadata(
        prefill_wrappers=[Mock()],
        use_ragged=False,
        extend_no_prefix=False,
        prims_pool_is_hnd=True,
    )
    with (
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.is_hnd_paged_kv_pool",
            return_value=False,
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.gather_nhd_kv_to_hnd_pages"
        ) as gather_mock,
    ):
        assert backend._get_prims_hnd_kv_cache((hnd_k, hnd_v), hnd_meta, layer) is None
        gather_mock.assert_not_called()

    with patch(
        "sglang.srt.layers.attention.flashinfer_backend.is_hnd_paged_kv_pool",
        return_value=True,
    ):
        got = backend._get_prims_hnd_kv_cache((hnd_k, hnd_v), hnd_meta, layer)
        assert got == (hnd_k, hnd_v)


def test_maybe_plan_hnd_slot_alignment_and_contiguity_guards():
    def _run_plan(kv_indices_vals: list[int], kl: int, *, pool_layout: str = "hnd"):
        backend = _make_stub_backend(
            page_size=16, use_ragged=False, extend_no_prefix=False
        )
        view = SimpleNamespace(kv_cache_layout=pool_layout)
        backend.token_to_kv_pool = SimpleNamespace(
            dtype=torch.float8_e4m3fn,
            store_dtype=torch.float8_e4m3fn,
            layer_router=SimpleNamespace(view=lambda kind: view),
        )
        updater = FlashInferIndicesUpdaterPrefill.__new__(
            FlashInferIndicesUpdaterPrefill
        )
        updater.attn_backend = backend
        updater.num_qo_heads = 24
        updater.num_kv_heads = 4
        updater.head_dim = 256
        updater.q_data_type = torch.bfloat16
        updater.prefill_wrappers_ragged_prims = [None]
        paged_mock = Mock()
        updater.prefill_wrappers_paged_prims = [paged_mock]

        state: dict = {}
        updater._maybe_plan_sm120_prims(
            wrapper_id=0,
            qo_indptr=torch.tensor([0, 4], dtype=torch.int32),
            kv_indptr=torch.tensor([0, kl], dtype=torch.int32),
            kv_indices=torch.tensor(kv_indices_vals, dtype=torch.int32),
            paged_kernel_lens_sum=kl,
            kv_start_idx=None,
            use_ragged=False,
            spec_info=None,
            use_sliding_window_kv_pool=False,
            multi_item_enabled=False,
            use_custom_mask=None,
            window=None,
            prims_plan_state=state,
        )
        return state, paged_mock

    # Valid aligned & contiguous HND full + partial page: slots 16..31 (page 1), 48..50 (page 3).
    valid_slots = list(range(16, 32)) + [48, 49, 50]
    state, paged_mock = _run_plan(valid_slots, kl=19, pool_layout="hnd")
    assert state["pool_is_hnd"] is True
    assert state["paged_wrappers"] == [paged_mock]
    paged_mock.plan.assert_called_once()
    assert paged_mock.plan.call_args.args[2].tolist() == [1, 3]

    # Unaligned start slot (slot 17 % 16 != 0) must fall back cleanly without planning paged prims.
    unaligned_slots = list(range(17, 33)) + [48, 49, 50]
    state, paged_mock = _run_plan(unaligned_slots, kl=19, pool_layout="hnd")
    assert "paged_wrappers" not in state
    paged_mock.plan.assert_not_called()

    # Aligned page start but non-contiguous token inside page must fall back cleanly.
    noncontig_slots = list(range(16, 32)) + [48, 50, 49]
    state, paged_mock = _run_plan(noncontig_slots, kl=19, pool_layout="hnd")
    assert "paged_wrappers" not in state
    paged_mock.plan.assert_not_called()


def test_run_hybrid_fa2_fallback_passes_raw_kv_and_resolved_float_scales():
    backend = _make_stub_backend(
        page_size=1,
        use_ragged=True,
        extend_no_prefix=False,
        prims_paged_available=False,
    )
    q = torch.randn(4, 24 * 256, dtype=torch.bfloat16)
    k = torch.randn(4, 4, 256, dtype=torch.bfloat16)
    v = torch.randn(4, 4, 256, dtype=torch.bfloat16)
    k_fp8 = torch.empty(4, 4, 256, dtype=torch.float8_e4m3fn)
    v_fp8 = torch.empty(4, 4, 256, dtype=torch.float8_e4m3fn)
    kv_cache = (
        torch.empty(64, 4, 256, dtype=torch.float8_e4m3fn),
        torch.empty(64, 4, 256, dtype=torch.float8_e4m3fn),
    )

    prims_ragged = Mock()
    prims_ragged.run_return_lse.return_value = (
        torch.zeros(4, 24, 256, dtype=torch.bfloat16),
        torch.zeros(4, 24, dtype=torch.float32),
    )
    fa2_paged = Mock()
    fa2_paged.forward_return_lse.return_value = (
        torch.zeros(4, 24, 256, dtype=torch.bfloat16),
        torch.zeros(4, 24, dtype=torch.float32),
    )
    layer = _make_fake_layer(
        k_scale_float=None,
        v_scale_float=None,
        k_scale=0.35,
        v_scale=0.65,
    )

    with (
        patch(
            "sglang.srt.layers.attention.flashinfer_backend.quantize_fp8_e4m3_for_prims",
            side_effect=[
                (k_fp8, 0.35),
                (v_fp8, 0.65),
                (torch.empty(4, 24, 256, dtype=torch.float8_e4m3fn), 0.125),
            ],
        ),
        patch(
            "sglang.srt.layers.attention.flashinfer_backend._safe_merge_state",
            return_value=(torch.zeros(4, 24, 256, dtype=torch.bfloat16), None),
        ),
    ):
        out = backend._run_sm120_prims_extend(
            q=q,
            k=k,
            v=v,
            layer=layer,
            forward_batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND),
            kv_cache=kv_cache,
            prefill_wrapper_paged=fa2_paged,
            paged_window_left=-1,
            logits_soft_cap=0.0,
            save_kv_cache=False,
            prims_route=(prims_ragged, None, None, 0.35, 0.65),
        )

    assert out is not None
    fa2_paged.forward_return_lse.assert_called_once()
    call_args = fa2_paged.forward_return_lse.call_args
    assert call_args.args[1] is kv_cache
    assert call_args.kwargs["k_scale"] == pytest.approx(0.35)
    assert call_args.kwargs["v_scale"] == pytest.approx(0.65)
