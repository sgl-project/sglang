"""Unit tests for the DSpark fused draft KV write's pool decision (BF16 or FP8
pool, or the per-layer write) -- no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models import dspark
from sglang.srt.models.dflash import DFlashMLAAttention
from sglang.srt.models.dspark import (
    DSparkDraftMixin,
    _fused_fp8_layer_scales,
    _fused_kv_pool_is_fp8,
    _kv_store_is_mxfp8,
)
from sglang.srt.models.dspark_mla import MLADSparkModel
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase

LAYERS, HEADS, HEAD_DIM, POOL = 3, 2, 64, 8
KV = HEADS * HEAD_DIM


class RotaryEmbedding:
    """Named like the plain RoPE the fused write accepts."""

    position_start = 0
    rotary_dim = HEAD_DIM
    is_neox_style = True
    cos_sin_cache = torch.zeros(4, HEAD_DIM)


def _draft(
    pool_dtype,
    *,
    k_scale=None,
    v_scale=None,
    store_dtype=None,
    view=None,
    use_gemma_norm=False,
    value_multiplier=None,
):
    rotary = RotaryEmbedding()
    buf_dtype = store_dtype or pool_dtype
    bufs = {
        i: (
            torch.zeros(POOL, HEADS, HEAD_DIM, dtype=buf_dtype),
            torch.zeros(POOL, HEADS, HEAD_DIM, dtype=buf_dtype),
        )
        for i in range(LAYERS)
    }
    pool = SimpleNamespace(
        dtype=pool_dtype,
        layer_router=SimpleNamespace(
            layer=lambda layer_id: SimpleNamespace(owner=True),
            read=lambda layer_id: SimpleNamespace(
                view=view,
                key=lambda: bufs[layer_id][0],
                value=lambda: bufs[layer_id][1],
            ),
        ),
    )

    def scale_float(scale):
        if isinstance(scale, torch.Tensor) and scale.ndim == 0:
            return float(scale)
        return None

    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                head_dim=HEAD_DIM,
                kv_size=KV,
                use_gemma_norm=use_gemma_norm,
                # The draft attention's value multiplier (applied in kv_proj_only).
                v_scale=value_multiplier,
                rotary_emb=rotary,
                k_norm=SimpleNamespace(
                    weight=SimpleNamespace(data=torch.ones(HEAD_DIM)),
                    variance_epsilon=1e-6,
                ),
                attn=SimpleNamespace(
                    layer_id=i,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    k_scale_float=scale_float(k_scale),
                    v_scale_float=scale_float(v_scale),
                ),
            )
        )
        for i in range(LAYERS)
    ]
    draft = SimpleNamespace(layers=layers, _fused_kv_write_refusal=None)
    # The generic multipliers, as a DSparkDraftModel draft forms them.
    draft._fused_k_norm_weights = lambda: DSparkDraftMixin._fused_k_norm_weights(draft)
    return draft, pool


def _layout(draft, pool):
    return DSparkDraftMixin._fused_kv_write_layout(draft, pool, project=lambda x: x)


class TestFusedKvPoolIsFp8(CustomTestCase):
    def test_pool_kinds(self):
        bf16 = torch.zeros(1, dtype=torch.bfloat16)
        fp8 = torch.zeros(1, dtype=fp8_dtype)
        raw = torch.zeros(1, dtype=torch.uint8)
        fp8_pool = SimpleNamespace(dtype=fp8_dtype)
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, bf16, bf16), False)
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, fp8, fp8), True)
        # An FP8 pool stored as bytes.
        self.assertIs(_fused_kv_pool_is_fp8(fp8_pool, raw, raw), True)
        # Bytes of some other pool dtype, and mixed K/V dtypes, are not handled.
        other = SimpleNamespace(dtype=torch.float16)
        self.assertIsNone(_fused_kv_pool_is_fp8(other, raw, raw))
        self.assertIsNone(_fused_kv_pool_is_fp8(fp8_pool, fp8, bf16))


class TestFusedFp8LayerScales(CustomTestCase):
    def _attn(self, k_scale, v_scale, k_float=None, v_float=None):
        return SimpleNamespace(
            k_scale=k_scale,
            v_scale=v_scale,
            k_scale_float=k_float,
            v_scale_float=v_float,
        )

    def test_no_scale_is_one(self):
        self.assertEqual(
            _fused_fp8_layer_scales(self._attn(None, None)), (1.0, False, 1.0, False)
        )

    def test_host_numbers_and_cpu_scalars(self):
        self.assertEqual(
            _fused_fp8_layer_scales(self._attn(0.5, torch.tensor(2.0))),
            (0.5, False, 2.0, False),
        )

    def test_unresolvable_scale(self):
        per_head = torch.ones(HEADS)
        self.assertIsNone(_fused_fp8_layer_scales(self._attn(per_head, None)))


class TestFusedKvWriteLayout(CustomTestCase):
    def test_bf16_pool_needs_no_switch(self):
        draft, pool = _draft(torch.bfloat16)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(False):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        self.assertIsNone(bundle.fp8_scales)
        self.assertIsNone(bundle.fp8_pool)

    def test_fp8_pool_is_refused_with_the_switch_off(self):
        draft, pool = _draft(fp8_dtype)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(False):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("SGLANG_DSPARK_FUSED_KV_WRITE_FP8", draft._fused_kv_write_refusal)

    def test_fp8_pool_with_the_switch_on(self):
        draft, pool = _draft(fp8_dtype, k_scale=0.5, v_scale=torch.tensor(2.0))
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.fp8_scales.dtype, torch.float32)
        self.assertEqual(bundle.fp8_scales.tolist(), [[0.5, 2.0]] * LAYERS)
        self.assertEqual(bundle.fp8_pool.dtype, fp8_dtype)
        self.assertFalse(bundle.k_scale_is_tensor)
        self.assertFalse(bundle.v_scale_is_tensor)

    def test_fp8_pool_stored_as_bytes(self):
        draft, pool = _draft(fp8_dtype, store_dtype=torch.uint8)
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            bundle = _layout(draft, pool)
        self.assertIsNotNone(bundle)
        # No layer scale: the kernel stores x itself.
        self.assertEqual(bundle.fp8_scales.tolist(), [[1.0, 1.0]] * LAYERS)
        self.assertEqual(bundle.fp8_pool.dtype, fp8_dtype)

    def test_fp8_pool_without_the_fused_fp8_store(self):
        draft, pool = _draft(fp8_dtype)
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=False
            ),
        ):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("fused FP8 store", draft._fused_kv_write_refusal)

    def test_unresolvable_scale_is_refused(self):
        draft, pool = _draft(fp8_dtype, k_scale=torch.ones(HEADS))
        with (
            envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
            mock.patch.object(
                dspark, "_fp8_fused_prefix_valid_supported", return_value=True
            ),
        ):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("scale", draft._fused_kv_write_refusal)

    def test_other_pool_dtype_is_refused(self):
        draft, pool = _draft(torch.float16)
        with envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True):
            self.assertIsNone(_layout(draft, pool))
        self.assertIn("float16", draft._fused_kv_write_refusal)


def _with_fused_fp8():
    return (
        envs.SGLANG_DSPARK_FUSED_KV_WRITE_FP8.override(True),
        mock.patch.object(
            dspark, "_fp8_fused_prefix_valid_supported", return_value=True
        ),
    )


class TestMxfp8PoolIsRefused(CustomTestCase):
    """An MXFP8 pool's payload is FP8 too, but its per-32 scales are not written
    by the fused kernel: the per-layer write must take it."""

    def test_detects_pool_and_view(self):
        self.assertTrue(_kv_store_is_mxfp8(object.__new__(MHATokenToKVPoolMXFP8)))
        self.assertTrue(_kv_store_is_mxfp8(SimpleNamespace(is_mxfp8=True)))
        self.assertFalse(_kv_store_is_mxfp8(SimpleNamespace(is_mxfp8=False)))
        self.assertFalse(_kv_store_is_mxfp8(SimpleNamespace()))
        self.assertFalse(_kv_store_is_mxfp8(None))

    def test_mxfp8_view_is_refused(self):
        for store_dtype in (None, torch.uint8):
            draft, pool = _draft(
                fp8_dtype,
                store_dtype=store_dtype,
                view=SimpleNamespace(is_mxfp8=True),
            )
            env, supported = _with_fused_fp8()
            with env, supported:
                self.assertIsNone(_layout(draft, pool))
            self.assertIn("MXFP8", draft._fused_kv_write_refusal)

    def test_plain_fp8_view_is_fused(self):
        draft, pool = _draft(fp8_dtype, view=SimpleNamespace(is_mxfp8=False))
        env, supported = _with_fused_fp8()
        with env, supported:
            self.assertIsNotNone(_layout(draft, pool))


class TestDraftAttentionTheFusedWriteSkips(CustomTestCase):
    """A Gemma K norm (1 + w) or a value multiplier is not what the generic
    fused or stacked projection forms; those drafts take the per-layer modules,
    for BF16 and FP8 pools alike."""

    def test_gemma_k_norm_is_refused(self):
        for pool_dtype in (torch.bfloat16, fp8_dtype):
            draft, pool = _draft(pool_dtype, use_gemma_norm=True)
            env, supported = _with_fused_fp8()
            with env, supported:
                self.assertIsNone(_layout(draft, pool))
            self.assertIn("Gemma", draft._fused_kv_write_refusal)

    def test_value_multiplier_is_refused(self):
        draft, pool = _draft(torch.bfloat16, value_multiplier=0.5)
        # Refused before the QKV weights are looked at (the fakes have none).
        self.assertIsNone(DSparkDraftMixin._build_fused_kv_write_bundle(draft, pool))
        self.assertIn("value multiplier", draft._fused_kv_write_refusal)

    def test_unit_value_multiplier_is_none(self):
        self.assertFalse(dspark._has_value_multiplier(SimpleNamespace(v_scale=1.0)))
        self.assertFalse(dspark._has_value_multiplier(SimpleNamespace(v_scale=None)))
        self.assertTrue(dspark._has_value_multiplier(SimpleNamespace(v_scale=0.5)))

    def test_unit_value_multiplier_keeps_the_fused_paths(self):
        draft, pool = _draft(torch.bfloat16, value_multiplier=1.0)
        for layer in draft.layers:
            layer.self_attn.qkv_proj = None
        # Past the multiplier check, the fused bundle reaches the QKV slicing
        # and the stacked projection reaches its weight concatenation.
        with mock.patch.object(
            dspark, "can_dflash_slice_qkv_weight", return_value=(False, None)
        ) as can_slice:
            self.assertIsNone(
                DSparkDraftMixin._build_fused_kv_write_bundle(draft, pool)
            )
            self.assertIsNone(draft._fused_kv_write_refusal)
            with envs.SGLANG_DSPARK_STACKED_CTX_KV.override(True):
                DSparkDraftMixin._stacked_ctx_kv_params(draft)
        self.assertEqual(can_slice.call_count, 2)

    def test_stacked_projection_is_refused(self):
        for kwargs in (dict(use_gemma_norm=True), dict(value_multiplier=0.5)):
            draft, _ = _draft(torch.bfloat16, **kwargs)
            with envs.SGLANG_DSPARK_STACKED_CTX_KV.override(True):
                self.assertIsNone(DSparkDraftMixin._stacked_ctx_kv_params(draft))
            self.assertIsNone(draft._stacked_ctx_kv_cache)


class TestFp8FusedWriteDecision(CustomTestCase):
    """An FP8 bundle is fused for commit writes of a BF16 projected hidden only:
    the kernel forms K and V in BF16 before quantizing, and prompt injection
    (no commit_lens) takes the per-layer plain store."""

    def _write(self, *, fp8, dtype, commit=True):
        bundle = SimpleNamespace(
            project=lambda x: x,
            meta=None,
            k_norm_weights=None,
            cos_sin=None,
            num_layers=LAYERS,
            kv_size=KV,
            head_dim=HEAD_DIM,
            eps=1e-6,
            is_neox_style=True,
            rotary_dim=HEAD_DIM,
            fp8_scales=torch.ones(LAYERS, 2) if fp8 else None,
            fp8_pool=torch.zeros(1, dtype=fp8_dtype) if fp8 else None,
            k_scale_is_tensor=False,
            v_scale_is_tensor=False,
        )
        stacked = mock.Mock(return_value=None)
        model = SimpleNamespace(
            layers=[],
            _fused_kv_write_bundle=lambda pool: bundle,
            _stacked_ctx_kv_params=stacked,
        )
        with mock.patch(
            "sglang.kernels.ops.speculative.dspark.fused_kv_write."
            "fused_kv_norm_rope_write"
        ) as fused:
            DSparkDraftMixin.write_target_hidden_kv(
                model,
                target_hidden=torch.zeros(2, 8, dtype=dtype),
                pool=SimpleNamespace(),
                positions=torch.zeros(2, dtype=torch.int64),
                cache_loc=torch.zeros(2, dtype=torch.int64),
                cache_loc_2d=torch.zeros(1, 2, dtype=torch.int64) if commit else None,
                commit_lens=torch.full((1,), 2, dtype=torch.int32) if commit else None,
                target_hidden_is_projected=True,
            )
        return fused.call_count, stacked.call_count

    def test_fp8_bundle_with_fp16_hidden_takes_the_per_layer_write(self):
        self.assertEqual(self._write(fp8=True, dtype=torch.float16), (0, 1))

    def test_fp8_bundle_with_bf16_hidden_is_fused(self):
        self.assertEqual(self._write(fp8=True, dtype=torch.bfloat16), (1, 0))

    def test_bf16_bundle_is_fused_for_any_hidden(self):
        # A BF16 pool takes the projected dtype as the per-layer store casts it.
        self.assertEqual(self._write(fp8=False, dtype=torch.float16), (1, 0))

    def test_fp8_prompt_injection_takes_the_per_layer_write(self):
        self.assertEqual(
            self._write(fp8=True, dtype=torch.bfloat16, commit=False), (0, 1)
        )

    def test_bf16_prompt_injection_is_fused(self):
        self.assertEqual(
            self._write(fp8=False, dtype=torch.bfloat16, commit=False), (1, 0)
        )


class _Backbone:
    def load_weights(self, weights):
        self.backbone_weights = list(weights)


class _GenericDraft(DSparkDraftMixin, _Backbone):
    def named_parameters(self):
        return iter(())


class TestLoadWeightsClearsFusedCaches(CustomTestCase):
    def test_reload_drops_the_snapshots(self):
        draft = object.__new__(_GenericDraft)
        draft._glm_dspark_quarot_config = None
        draft.confidence_head = None
        draft.is_nemotron_35_draft = False
        draft._fused_kv_write_cache = (1, object())
        draft._stacked_ctx_kv_cache = {"weight": torch.zeros(1)}
        draft.load_weights([])
        self.assertEqual(draft.backbone_weights, [])
        self.assertIsNone(draft._fused_kv_write_cache)
        # False (not None) makes _stacked_ctx_kv_params decide again.
        self.assertIs(draft._stacked_ctx_kv_cache, False)


class _ModuleBackbone(torch.nn.Module):
    is_nemotron_35_draft = False
    block_size = 4

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        self.layers = torch.nn.ModuleList()


class _ModuleDraft(DSparkDraftMixin, _ModuleBackbone):
    pass


def _module_draft():
    dspark_config = SimpleNamespace(
        require_markov=lambda: True, resolve_gamma=lambda default: default
    )
    with mock.patch.multiple(
        dspark,
        parse_dspark_draft_config=lambda **kwargs: dspark_config,
        get_dspark_sample_from_anchor=lambda config: False,
        build_markov_head=lambda config: None,
        build_confidence_head=lambda config: None,
    ):
        return _ModuleDraft(SimpleNamespace(num_hidden_layers=1))


def _cpu_updater(model):
    return WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )


_MODEL_RUNNER_UPDATER = (
    "sglang.srt.model_executor.model_runner_components.weight_updater"
)


def _manager(target, draft):
    """A scheduler weight-update manager over a CPU target and an optional draft,
    with a session open."""
    named_tensors = [("weight", torch.ones(2, 2))]

    def runner(role, model):
        return lambda: [(role, SimpleNamespace(weight_updater=_cpu_updater(model)))]

    with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
        manager = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(device="cpu"),
                weight_update_runners=runner("target", target),
                deserialize_own_rank=lambda payloads: named_tensors,
            ),
            draft_worker=(
                None
                if draft is None
                else SimpleNamespace(weight_update_runners=runner("draft", draft))
            ),
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                record_weight_version_change=lambda new_version: None,
                wait_for_launched_forward=lambda: None,
            ),
        )
    manager._session = _WeightUpdateSession(selector="all")
    return manager


def _direct_tensor_update(manager, selector):
    request = SimpleNamespace(
        serialized_named_tensors=[b""],
        load_format="direct",
        selector=selector,
        weight_version=None,
        flush_cache=False,
        torch_empty_cache=False,
    )
    with (
        get_parallel().override(tp_size=1, pp_size=1, pp_rank=0, tp_rank=0),
        mock.patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
        ),
        mock.patch(f"{_MODEL_RUNNER_UPDATER}.monkey_patch_torch_reductions"),
        mock.patch(
            f"{_MODEL_RUNNER_UPDATER}.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ),
    ):
        return manager.update_weights_from_tensor(request)


class TestDirectWeightUpdate(CustomTestCase):
    def setUp(self):
        patcher = mock.patch(
            f"{_MODEL_RUNNER_UPDATER}.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _direct_update(self, draft):
        original = draft.proj.weight.detach().clone()
        with (
            get_parallel().override(tp_size=1, pp_size=1, pp_rank=0, tp_rank=0),
            mock.patch(f"{_MODEL_RUNNER_UPDATER}.monkey_patch_torch_reductions"),
        ):
            ok, message = _cpu_updater(draft).update_weights_from_tensor(
                [("proj.weight", torch.ones_like(original))], load_format="direct"
            )
        return ok, message, original

    def test_warmed_and_idle_drafts_both_reject_before_copying(self):
        """Attention-DP groups that have and have not committed a prompt (one
        built the snapshots, the other not yet) refuse alike."""
        warmed, idle = _module_draft(), _module_draft()
        warmed._fused_kv_write_cache = (1, object())
        warmed._stacked_ctx_kv_cache = {"weight": torch.zeros(1)}
        for name, draft in (("warmed", warmed), ("idle", idle)):
            with self.subTest(draft=name):
                ok, message, original = self._direct_update(draft)
                self.assertFalse(ok)
                self.assertIn("load_format='direct'", message)
                self.assertIn("default load format", message)
                self.assertTrue(torch.equal(draft.proj.weight, original))

    def test_mla_drafts_keep_direct_updates(self):
        """MLA layers write their latent rows from their own modules."""
        draft = _module_draft()
        layer = torch.nn.Module()
        layer.self_attn = DFlashMLAAttention.__new__(DFlashMLAAttention)
        torch.nn.Module.__init__(layer.self_attn)
        draft.layers.append(layer)
        ok, message, original = self._direct_update(draft)
        self.assertTrue(ok, message)
        self.assertTrue(torch.equal(draft.proj.weight, torch.ones_like(original)))
        # The MLA DSpark draft writes from its attention modules too.
        self.assertIsNone(MLADSparkModel._direct_weight_update_error)

    def test_a_rejecting_draft_leaves_the_target_unchanged(self):
        """With selector "all", every selected runner is checked before any copy."""
        target = torch.nn.Linear(2, 2, bias=False)
        original = target.weight.detach().clone()
        output = _direct_tensor_update(_manager(target, _module_draft()), "all")
        self.assertFalse(output.success)
        self.assertIn("load_format='direct'", output.message)
        self.assertTrue(torch.equal(target.weight, original))


_PP_STAGES = 3


def _pp_stage(rank, rendezvous, results):
    """One pipeline stage; only the last hosts the draft. Each stage handles an
    update only after the previous stage answered it, as an unpaused stage does
    while it waits for the previous stage's next scheduling message: an update
    that waited on another stage would hang here."""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=_PP_STAGES,
    )
    try:
        target = torch.nn.Linear(2, 2, bias=False)
        original = target.weight.detach().clone()
        draft = _module_draft() if rank == _PP_STAGES - 1 else None
        manager = _manager(target, draft)
        manager.gather_pp_direct_update_errors(dist.group.WORLD, _PP_STAGES)
        verdicts = {}
        for selector in ("all", "draft", "target"):
            if rank > 0:
                dist.recv(torch.zeros(1), src=rank - 1)
            output = _direct_tensor_update(manager, selector)
            if rank < _PP_STAGES - 1:
                dist.send(torch.zeros(1), dst=rank + 1)
            verdicts[selector] = (
                output.success,
                not torch.equal(target.weight, original),
            )
            target.weight.data.copy_(original)
        results.put((rank, verdicts))
    finally:
        dist.destroy_process_group()


class TestPipelineDirectWeightUpdate(CustomTestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_every_stage_refuses_before_copying_without_waiting(self):
        context = multiprocessing.get_context("spawn")
        results = context.Queue()
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            processes = [
                context.Process(target=_pp_stage, args=(rank, rendezvous, results))
                for rank in range(_PP_STAGES)
            ]
            try:
                for process in processes:
                    process.start()
                verdicts = dict(results.get(timeout=120) for _ in processes)
                for process in processes:
                    process.join(timeout=60)
                self.assertEqual([p.exitcode for p in processes], [0] * _PP_STAGES)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
        # (accepted, target copied) per selector, the same on every stage: the
        # last stage's draft refuses for "all" and "draft" on every stage, before
        # any target copy; a target-only update still goes through.
        expected = {
            "all": (False, False),
            "draft": (False, False),
            "target": (True, True),
        }
        self.assertEqual(verdicts, {rank: expected for rank in range(_PP_STAGES)})


if __name__ == "__main__":
    unittest.main()
