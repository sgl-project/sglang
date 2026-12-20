"""Mistral 5 GDP snapshot-free MTP verify through the backend: the commit hook
``Mistral5GDPAttnBackend.commit_verify_ssm`` on its own and driven from
``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`` with a real ``MambaPool``
(the hook commits the SSM state, the conv windows keep the snapshot scatter), the
backend's verify + commit against its snapshot path, and the gate that picks the path."""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention import hybrid_linear_attn_backend as hlab
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_server_args, get_spec, reset_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.linear_fixture import (
    MockLinearModelRunner,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)

H, K, V, T = 10, 128, 64, 4  # Mistral 5 Flash GDP per TP4 rank, 4 draft tokens
LAYERS = 2
DEVICE = "cuda"


def _filled_workspace(k, storage, layers, max_batch):
    """Records as a verify leaves them: finite d', decays in (0, 1], bf16 k."""
    ws = k.gdp_verify_replay_workspace(storage, layers, max_batch)
    ws["d"].normal_(0.0, 0.01)
    ws["alpha"].uniform_(0.5, 1.0)
    ws["k"].copy_(torch.randn(ws["k"].shape, device=DEVICE))
    ws["no_track"] = torch.full((max_batch,), -1, device=DEVICE, dtype=torch.int32)
    return ws


def _gdp_backend(ws, temporal):
    return types.SimpleNamespace(
        _verify_replay_ws=ws,
        state_pool=types.SimpleNamespace(
            mamba_cache=types.SimpleNamespace(temporal=temporal)
        ),
    )


@unittest.skipUnless(_SM90, "the snapshot-free GDP verify kernels are SM90 only")
class TestCommitVerifySSM(CustomTestCase):
    """The backend's commit hook: index dtypes, rows without tracking, and the
    snapshot path left to the caller when the kernels do not serve the verify."""

    def test_commit_hook(self):
        from sglang.kernels.ops.attention.linear import gdp_verify_replay_sm90 as k
        from sglang.srt.layers.attention.mistral5_gdp_backend import (
            Mistral5GDPAttnBackend,
        )

        commit = Mistral5GDPAttnBackend.commit_verify_ssm
        torch.manual_seed(0)
        batch = 3
        nbytes = k.gdp_verify_replay_workspace_bytes(LAYERS, 8)
        ws = _filled_workspace(
            k, torch.zeros(nbytes // 4 + 1, device=DEVICE), LAYERS, 8
        )
        pool0 = torch.randn(LAYERS, 10, H, V, K, device=DEVICE) * 0.1
        slots = torch.tensor([3, 7, 1], device=DEVICE)  # int64, as eager metadata
        accept = torch.tensor([2, 0, 3], device=DEVICE)

        pool = pool0.clone()
        self.assertFalse(
            commit(_gdp_backend(None, pool), slots, accept, None, None, None)
        )
        self.assertTrue(torch.equal(pool, pool0))

        self.assertTrue(commit(_gdp_backend(ws, pool), slots, accept, None, None, None))
        ref = pool0.clone()
        k.gdp_commit_replay(
            ws,
            live_pool_all=ref,
            slots=slots.int(),
            accept=accept.int(),
            track_slots=ws["no_track"][:batch],
            track_steps=ws["no_track"][:batch],
        )
        self.assertTrue(torch.equal(pool, ref))
        self.assertFalse(torch.equal(pool[:, [3, 7, 1]], pool0[:, [3, 7, 1]]))
        self.assertTrue(
            torch.equal(pool[:, [0, 2, 4, 5, 6, 8, 9]], pool0[:, [0, 2, 4, 5, 6, 8, 9]])
        )

        # Tracked rows (int64 track slots, as translated) write their track slot.
        pool = pool0.clone()
        track = torch.tensor([9, -1, 5], device=DEVICE)
        steps = torch.tensor([1, -1, 3], device=DEVICE)
        self.assertTrue(
            commit(_gdp_backend(ws, pool), slots, accept, track, steps, None)
        )
        ref = pool0.clone()
        k.gdp_commit_replay(
            ws,
            live_pool_all=ref,
            slots=slots.int(),
            accept=accept.int(),
            track_slots=track.int(),
            track_steps=steps.int(),
        )
        self.assertTrue(torch.equal(pool, ref))
        self.assertFalse(torch.equal(pool[:, [9, 5]], pool0[:, [9, 5]]))


SLOTS = [3, 0, 7, 5, 9]
TRACK_SLOTS = [10, 11, 1, 2, 4]
N = len(SLOTS)


def _pool():
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=H * V,
        n_groups=H,
        num_heads=H,
        head_dim=V,
        state_size=K,
        conv_kernel=4,
    )
    params = Mamba2CacheParams(
        shape=shape,
        layers=list(range(LAYERS)),
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
    )
    return MambaPool(
        size=12,
        spec_state_size=N,
        cache_params=params,
        mamba_layer_ids=list(range(LAYERS)),
        device=DEVICE,
        speculative_num_draft_tokens=T,
        speculative_eagle_topk=1,
        enable_linear_lossless_verify=False,
    )


def _update_after_verify(pool, commit_verify_ssm, last, track_idx, track_steps):
    """Drive the real commit entry point with a minimal stand-in for the backend."""
    slots = torch.tensor(SLOTS, dtype=torch.int64, device=DEVICE)
    state_pool = types.SimpleNamespace(
        get_speculative_mamba2_params_all_layers=lambda: pool.mamba_cache,
        replayssm_is_kda=False,
        replayssm_is_mamba2=False,
        verify_scratch_by_request_unit=False,
    )
    layer_router = types.SimpleNamespace(part_view=lambda part: None)
    linear = types.SimpleNamespace(
        state_pool=state_pool,
        token_to_kv_pool=types.SimpleNamespace(layer_router=layer_router),
        accept_count=None,
        commit_verify_ssm=commit_verify_ssm,
        verify_intermediate_state_indices=torch.arange(
            N + 1, dtype=torch.int32, device=DEVICE
        ),
    )
    backend = types.SimpleNamespace(
        linear_attn_backend=linear, conv_scatter_raw_indices=False
    )
    backend._update_ple_state_after_mtp_verify = lambda *a: (
        hlab.HybridLinearAttnBackend._update_ple_state_after_mtp_verify(backend, *a)
    )
    hlab.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
        backend,
        last_correct_step_indices=last,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_steps,
        model=None,
        req_pool_indices=None,
        state_slots=ForwardStateSlots(slots, track_idx),
    )


@unittest.skipUnless(_SM90, "the snapshot-free GDP verify kernels are SM90 only")
class TestHybridCommitPath(CustomTestCase):
    def test_hook_commits_ssm_and_conv_keeps_scatter(self):
        from sglang.kernels.ops.attention.linear import gdp_verify_replay_sm90 as k
        from sglang.srt.layers.attention.mistral5_gdp_backend import (
            Mistral5GDPAttnBackend,
        )

        torch.manual_seed(0)
        hooked, scattered = _pool(), _pool()
        for p in (hooked, scattered):
            gen = torch.Generator(device=DEVICE).manual_seed(1)
            cache = p.mamba_cache
            cache.temporal.copy_(
                torch.randn(cache.temporal.shape, generator=gen, device=DEVICE) * 0.1
            )
            for conv in cache.conv:
                conv.copy_(torch.randn(conv.shape, generator=gen, device=DEVICE))
            for phys in p._intermediate_conv_window_phys:
                phys.copy_(torch.randn(phys.shape, generator=gen, device=DEVICE))
            cache.intermediate_ssm.copy_(
                torch.randn(cache.intermediate_ssm.shape, generator=gen, device=DEVICE)
            )
        temporal0 = hooked.mamba_cache.temporal.clone()
        conv0 = [c.clone() for c in hooked.mamba_cache.conv]
        # The replay records live in the snapshot scratch, as in the backend.
        ws = _filled_workspace(k, hooked.mamba_cache.intermediate_ssm, LAYERS, N + 1)
        gdp = _gdp_backend(ws, hooked.mamba_cache.temporal)
        calls = []

        def hook(*args):
            calls.append(args)
            return Mistral5GDPAttnBackend.commit_verify_ssm(gdp, *args)

        last = torch.tensor([0, 3, 1, 2, -1], device=DEVICE)
        track_steps = torch.tensor([0, 2, -1, -1, 1], device=DEVICE)
        track_idx = torch.tensor(TRACK_SLOTS, device=DEVICE)
        ref = temporal0.clone()
        k.gdp_commit_replay(
            ws,
            live_pool_all=ref,
            slots=torch.tensor(SLOTS, dtype=torch.int32, device=DEVICE),
            accept=last.int(),
            track_slots=track_idx.int(),
            track_steps=track_steps.int(),
        )
        _update_after_verify(hooked, hook, last, track_idx, track_steps)
        _update_after_verify(scattered, lambda *a: False, last, track_idx, track_steps)
        torch.cuda.synchronize()

        self.assertEqual(len(calls), 1)
        # The hook's state is final: the snapshot scatter skipped the SSM state.
        self.assertTrue(torch.equal(hooked.mamba_cache.temporal, ref))
        self.assertTrue(torch.equal(hooked.mamba_cache.temporal[:, 9], temporal0[:, 9]))
        # The conv windows take the scatter either way.
        for c_hooked, c_scattered, c0 in zip(
            hooked.mamba_cache.conv, scattered.mamba_cache.conv, conv0
        ):
            self.assertTrue(torch.equal(c_hooked, c_scattered))
            self.assertFalse(torch.equal(c_hooked[:, SLOTS[:4]], c0[:, SLOTS[:4]]))


# Mistral 5 Flash GDP per TP4 rank: 3 Householder sub-steps, conv over [V0..V2, K0..K2, Q].
NH = 3
CONV_DIM = NH * H * V + (NH + 1) * H * K
PROJ_DIM = H * V + CONV_DIM + NH * H + H
EPS = 1e-5
# GDP layers sit between attention layers: model layer ids 3 and 4 are state
# pool layers 0 and 1, which ``layer_id % num_layers`` would swap.
GDP_LAYER_IDS = (3, 4)
STATE_SLOTS = 12


class _VerifyCase:
    backend = "triton"
    forward_mode = ForwardMode.TARGET_VERIFY
    page_size = 1
    input_lens = (T,) * N


class _GDPModelConfig:
    def __init__(self, *, dtype):
        self.dtype = dtype
        self.num_key_value_heads = 1
        self.hf_text_config = types.SimpleNamespace(gdp_num_householder=NH)


class _GDPRunner(MockLinearModelRunner):
    """A target-worker runner for N verify rows of T tokens, with GDP state for
    GDP_LAYER_IDS at Mistral 5 Flash's per-rank shape (the head count may differ)."""

    def __init__(self, *, num_heads=H, dtype=torch.bfloat16):
        self._init_linear_runner(
            _VerifyCase(),
            _GDPModelConfig(dtype=dtype),
            dtype=dtype,
            device=DEVICE,
            disable_cuda_graph=True,
            disable_piecewise_cuda_graph=True,
        )
        self._server_args_override.install()
        self.server_args = get_server_args()
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=NH * num_heads * V,
            n_groups=(NH + 1) * num_heads // 2,
            num_heads=num_heads,
            head_dim=V,
            state_size=K,
            conv_kernel=4,
        )
        self._init_linear_pools(
            Mamba2CacheParams(
                shape=shape,
                layers=list(GDP_LAYER_IDS),
                dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
            ),
            pool_batch_size=N,
            mamba_size=STATE_SLOTS,
            mamba_layer_ids=GDP_LAYER_IDS,
            max_context_len=16,
            head_dim=K,
            speculative_num_draft_tokens=T,
        )

    @property
    def mamba_cache(self):
        return self.req_to_token_pool.mamba_pool.mamba_cache


def _backend(runner, *, device_name="NVIDIA H200"):
    """The backend as the target worker builds it; an FP64-reduced Hopper's
    name gives the snapshot verify."""
    from sglang.srt.layers.attention.mistral5_gdp_backend import (
        Mistral5GDPAttnBackend,
    )

    with mock.patch.object(torch.cuda, "get_device_name", return_value=device_name):
        return Mistral5GDPAttnBackend(runner)


def _init_replay(b, runner, *, draft_tokens=T, topk=1):
    with get_spec().override(
        speculative_num_draft_tokens=draft_tokens, speculative_eagle_topk=topk
    ):
        return b._init_verify_replay(runner)


def _patched_init(b, runner, obj, attr, value):
    with mock.patch.object(obj, attr, value):
        return _init_replay(b, runner)


def _layers(seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    return [
        types.SimpleNamespace(
            layer_id=layer_id,
            conv_weights=(torch.randn(CONV_DIM, 4, generator=g, device=DEVICE) * 0.5)
            .bfloat16()
            .contiguous(),
            A_log=torch.empty(H, device=DEVICE).uniform_(0.0, 2.0, generator=g),
            dt_bias=torch.randn(H, generator=g, device=DEVICE) * 0.5 - 2.0,
            num_v_heads=H,
            head_k_dim=K,
            head_v_dim=V,
            norm_weight=(
                1.0 + torch.randn(H * V, generator=g, device=DEVICE) * 0.1
            ).bfloat16(),
        )
        for layer_id in GDP_LAYER_IDS
    ]


def _verify_and_commit(b, layers, projected, slots, accept, track_idx, track_steps):
    """One verify step through the backend for every layer (snapshot path: the
    mixer's gated norm on its output), then the real commit entry point for the
    real rows (padding rows are the batch's tail)."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn

    b.forward_metadata = types.SimpleNamespace(
        mamba_cache_indices=slots, retrieve_parent_token=None
    )
    batch = slots.numel()
    fb = types.SimpleNamespace(
        spec_info=types.SimpleNamespace(draft_token_num=T),
        req_pool_indices=torch.arange(batch, device=DEVICE),
    )
    outs = []
    for layer, proj in zip(layers, projected):
        core, z = b.forward_verify_fused(
            layer, fb, proj, None, norm_weight=layer.norm_weight, norm_eps=EPS
        )
        if z is not None:
            core = layernorm_fn(
                core.reshape(-1, H * V),
                layer.norm_weight,
                None,
                z=z,
                eps=EPS,
                group_size=V,
                norm_before_gate=False,
                is_rms_norm=True,
                activation="swish",
            )
        outs.append(core.clone())
    real = int((slots >= 0).sum())
    backend = types.SimpleNamespace(
        linear_attn_backend=b, conv_scatter_raw_indices=False
    )
    backend._update_ple_state_after_mtp_verify = lambda *a: (
        hlab.HybridLinearAttnBackend._update_ple_state_after_mtp_verify(backend, *a)
    )
    hlab.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
        backend,
        last_correct_step_indices=accept,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_steps,
        model=None,
        req_pool_indices=None,
        state_slots=ForwardStateSlots(slots[:real], track_idx),
    )
    return outs


@unittest.skipUnless(_SM90, "the snapshot-free GDP verify kernels are SM90 only")
class TestMistral5GDPBackendVerifyReplay(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(reset_context)

    def test_replay_matches_snapshot_path(self):
        # Two steps: slots, padding and acceptance change, one tracked row per step.
        steps = [
            dict(
                slots=[3, 0, 7, 5, -1],
                accept=[0, 3, 1, 2],
                track_idx=[10, -1, -1, -1],
                track_steps=[0, -1, -1, -1],
            ),
            dict(
                slots=[7, 3, 9, -1, -1],
                accept=[2, 1, 3],
                track_idx=[-1, 11, -1],
                track_steps=[-1, 1, -1],
            ),
        ]
        snap_runner, replay_runner = _GDPRunner(), _GDPRunner()
        for r in (snap_runner, replay_runner):
            gen = torch.Generator(device=DEVICE).manual_seed(0)
            cache = r.mamba_cache
            cache.temporal.copy_(
                torch.randn(cache.temporal.shape, generator=gen, device=DEVICE) * 0.1
            )
            for conv in cache.conv:
                conv.copy_(torch.randn(conv.shape, generator=gen, device=DEVICE))
        temporal0 = replay_runner.mamba_cache.temporal.clone()
        snap = _backend(snap_runner, device_name="NVIDIA H800")
        replay = _backend(replay_runner)
        self.assertIsNone(snap._verify_replay_ws)
        self.assertIsNotNone(replay._verify_replay_ws)
        layers = _layers(1)
        written = set()
        for i, st in enumerate(steps):
            g = torch.Generator(device=DEVICE).manual_seed(10 + i)
            batch = len(st["slots"])
            projected = [
                torch.randn(batch * T, PROJ_DIM, generator=g, device=DEVICE).bfloat16()
                for _ in layers
            ]
            # int64 slots and acceptance, as eager metadata carries them.
            args = [
                torch.tensor(st[k], device=DEVICE)
                for k in ("slots", "accept", "track_idx", "track_steps")
            ]
            outs_snap = _verify_and_commit(snap, layers, projected, *args)
            outs_replay = _verify_and_commit(replay, layers, projected, *args)
            torch.cuda.synchronize()
            rows = slice(0, T * len(st["accept"]))
            for a, b in zip(outs_snap, outs_replay):
                a, b = a[rows].float(), b[rows].float()
                self.assertLess(((a - b).norm() / a.norm()).item(), 1e-2)
            written |= {s for s in st["slots"] if s >= 0}
            written |= {s for s in st["track_idx"] if s >= 0}
            s_snap = snap_runner.mamba_cache.temporal
            s_replay = replay_runner.mamba_cache.temporal
            for slot in sorted(written):
                rel = (s_replay[:, slot] - s_snap[:, slot]).norm() / s_snap[
                    :, slot
                ].norm()
                self.assertLess(rel.item(), 1e-5, (i, slot))
            for c_snap, c_replay in zip(
                snap_runner.mamba_cache.conv, replay_runner.mamba_cache.conv
            ):
                self.assertTrue(torch.equal(c_snap, c_replay))
        temporal = replay_runner.mamba_cache.temporal
        others = [s for s in range(temporal.shape[1]) if s not in written]
        self.assertTrue(torch.equal(temporal[:, others], temporal0[:, others]))

    def test_gate(self):
        r = _GDPRunner()
        b = _backend(r)
        self.assertIsNotNone(b._verify_replay_ws)
        off = {
            "topk 2": lambda: _init_replay(b, r, topk=2),
            "3 draft tokens": lambda: _init_replay(b, r, draft_tokens=3),
            "8 heads": lambda: _backend(_GDPRunner(num_heads=8))._verify_replay_ws,
        }
        patched = {
            "fp16": (r.model_config, "dtype", torch.float16),
            "request-unit scratch": (
                b.state_pool,
                "verify_scratch_by_request_unit",
                True,
            ),
            "scratch too small": (
                b,
                "verify_intermediate_state_indices",
                torch.arange(64 * (N + 1), dtype=torch.int32, device=DEVICE),
            ),
            "draft worker": (b, "is_draft_worker", True),
        }
        for name, (obj, attr, value) in patched.items():
            off[name] = lambda obj=obj, attr=attr, value=value: _patched_init(
                b, r, obj, attr, value
            )
        for name, init in off.items():
            with self.subTest(name):
                self.assertIsNone(init())
        with self.subTest("PP stable rows"), envs.SGLANG_ENABLE_PP_SPEC.override(True):
            self.assertIsNone(_init_replay(b, r))

    def test_gate_skips_fp64_reduced_hopper(self):
        # H800 and H20 have about 1 TFLOPS of FP64, which the commit's FP64 MMAs need.
        r = _GDPRunner()
        for name, on in (
            ("NVIDIA H800", False),
            ("NVIDIA H800 PCIe", False),
            ("NVIDIA H20", False),
            ("NVIDIA H200", True),
            ("NVIDIA H200 NVL", True),
            ("NVIDIA H100 80GB HBM3", True),
            ("NVIDIA GH200 480GB", True),
        ):
            with self.subTest(name):
                if on:
                    self.assertIsNotNone(
                        _backend(r, device_name=name)._verify_replay_ws
                    )
                else:
                    with self.assertLogs(
                        "sglang.srt.layers.attention.mistral5_gdp_backend", "INFO"
                    ) as logs:
                        b = _backend(r, device_name=name)
                    self.assertIsNone(b._verify_replay_ws)
                    self.assertIn("reduced FP64 throughput", "".join(logs.output))


if __name__ == "__main__":
    unittest.main()
