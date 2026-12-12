"""SM90: SGLANG_USE_QUACK_W4A16 keeps only quack int4awq weights for AWQ int4 linears and serves every M."""

import contextlib
import datetime
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
_GROUP = 128


def _awq_pack(q: torch.Tensor) -> torch.Tensor:
    q = q.to(torch.int32).view(q.shape[0], -1, 8)
    out = torch.zeros(q.shape[0], q.shape[1], dtype=torch.int32, device=q.device)
    for i, j in enumerate(_ORDER):
        out |= q[:, :, j] << (4 * i)
    return out


def _exec(two_batch_overlap: bool) -> MagicMock:
    ctx = MagicMock()
    ctx.overlap.enable_two_batch_overlap = two_batch_overlap
    return ctx


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestAwqQuackW4A16Sm90(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not current_arch().is_sm(9, 0):
            raise unittest.SkipTest("NVIDIA SM90 required")

    def _layer(
        self,
        n,
        k,
        gen,
        enabled=True,
        two_batch_overlap=False,
        scales_dtype=torch.bfloat16,
        group_size=_GROUP,
        qweight_on_cpu=False,
    ):
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            AWQMarlinLinearKernel,
        )
        from sglang.srt.layers.quantization.awq.awq import AWQMarlinConfig

        cfg = AWQMarlinConfig(
            weight_bits=4,
            group_size=group_size,
            zero_point=True,
            lm_head_quantized=False,
            modules_to_not_convert=None,
            full_config={},
        )
        q = torch.randint(0, 16, (k, n), device="cuda", generator=gen)
        z = torch.randint(0, 16, (k // _GROUP, n), device="cuda", generator=gen)
        s = (
            torch.rand(k // _GROUP, n, device="cuda", generator=gen) * 0.02 + 0.005
        ).to(scales_dtype)
        layer = torch.nn.Module()
        layer.qweight = torch.nn.Parameter(_awq_pack(q), requires_grad=False)
        layer.qzeros = torch.nn.Parameter(_awq_pack(z), requires_grad=False)
        layer.scales = torch.nn.Parameter(s, requires_grad=False)
        layer.input_size_per_partition, layer.output_size_per_partition = k, n
        layer.num_groups = k // _GROUP
        awq_bytes = sum(
            t.numel() * t.element_size() for t in (layer.qweight, layer.qzeros, s)
        )
        kernel = AWQMarlinLinearKernel(cfg)
        stage = contextlib.nullcontext()
        if qweight_on_cpu:
            # As --cpu-offload-gb leaves a layer whose budget ran out after qweight.
            from sglang.srt.model_loader.post_load import stage_module_for_post_load

            layer.qweight.data = layer.qweight.data.cpu()
            stage = stage_module_for_post_load(layer, torch.device("cuda"))
        with (
            envs.SGLANG_USE_QUACK_W4A16.override(enabled),
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=_exec(two_batch_overlap),
            ),
            stage,
        ):
            kernel.process_weights_after_loading(layer)
        w = (q - z.repeat_interleave(_GROUP, 0)).float() * s.float().repeat_interleave(
            _GROUP, 0
        )
        return kernel, layer, w, awq_bytes

    def _check_parity(self, kernel, layer, w, n, k, gen, ms):
        for m in ms:
            x = (
                torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
                * 0.5
            )
            out = kernel.apply(layer, x)
            self.assertEqual(out.shape, (m, n))
            if m == 0:
                continue
            ref = x.float() @ w
            err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
            self.assertLess(err, 1e-2, f"N={n} K={k} M={m}")

    def test_one_copy_parity_every_m(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        # (4096, 12288): K spans several repack chunks; split-k > 1 at decode sizes.
        for n, k in ((6144, 4096), (4096, 12288)):
            kernel, layer, w, awq_bytes = self._layer(n, k, gen)
            self.assertTrue(layer.quack_w4)
            for name in ("qzeros", "workspace"):
                self.assertFalse(
                    hasattr(layer, name), name
                )  # no AWQ / Marlin copy left
            # qweight / scales now hold quack's blob and scale strip
            self.assertEqual(layer.qweight.shape[0], n // 64)
            quack_bytes = sum(
                t.numel() * t.element_size() for t in (layer.qweight, layer.scales)
            )
            # quack's int4awq strip holds a scale and a bias per 64-wide k-tile: 1.083x
            self.assertLess(quack_bytes, 1.1 * awq_bytes)
            self._check_parity(
                kernel, layer, w, n, k, gen, (0, 1, 3, 16, 33, 64, 100, 256, 300, 2048)
            )

    def test_repack_tail_matches_one_step(self):
        """N % 1024 != 0: full 1024-row chunks plus a separately repacked tail."""
        from sglang.kernels.ops.quantization.awq_quack_repack import (
            _repack_rows,
            awq_to_quack_w4a16,
        )

        gen = torch.Generator(device="cuda").manual_seed(4)
        k = 512
        for n in (2560, 1216, 640):  # 512-row tail, 192-row tail (padded), < 1024
            q = _awq_pack(torch.randint(0, 16, (k, n), device="cuda", generator=gen))
            z = _awq_pack(
                torch.randint(0, 16, (k // _GROUP, n), device="cuda", generator=gen)
            )
            s = torch.rand(k // _GROUP, n, device="cuda", generator=gen).to(
                torch.bfloat16
            )
            ref_blob, ref_sf = _repack_rows(q, z, s)
            blob, sf = awq_to_quack_w4a16(q, z, s)
            self.assertTrue(torch.equal(blob, ref_blob), f"N={n}")
            self.assertTrue(torch.equal(sf, ref_sf), f"N={n}")
        kernel, layer, w, _ = self._layer(2560, 4096, gen)
        self._check_parity(kernel, layer, w, 2560, 4096, gen, (1, 64, 300))

    def test_cpu_offloaded_qweight_stays_on_host(self):
        """The quack blob keeps qweight's placement through post-load staging."""
        gen = torch.Generator(device="cuda").manual_seed(5)
        kernel, layer, w, _ = self._layer(4096, 4096, gen, qweight_on_cpu=True)
        self.assertTrue(layer.quack_w4)
        self.assertEqual(layer.qweight.device.type, "cpu")
        self.assertEqual(layer.scales.device.type, "cuda")
        # The offloader's forward moves it to the GPU for each call.
        layer.qweight.data = layer.qweight.data.cuda()
        self._check_parity(kernel, layer, w, 4096, 4096, gen, (1, 64))

    def test_online_weight_update_rejected(self):
        """A model with repacked AWQ layers rejects; one without them does not."""
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        gen = torch.Generator(device="cuda").manual_seed(6)
        _, layer, _, _ = self._layer(4096, 4096, gen)
        target = torch.nn.Sequential(layer)
        draft = torch.nn.Sequential(torch.nn.Linear(8, 8))
        with envs.SGLANG_USE_QUACK_W4A16.override(True):
            for model in (target, draft):
                mark_quack_w4a16_model(model=model, groups=(), quantization="awq")
        self.assertIn(
            "SGLANG_USE_QUACK_W4A16", _unsupported_derived_weight_cache_error(target)
        )
        self.assertIsNone(_unsupported_derived_weight_cache_error(draft))

    def test_split_k_off_under_two_batch_overlap(self):
        gen = torch.Generator(device="cuda").manual_seed(2)
        kernel, layer, w, _ = self._layer(4096, 12288, gen, two_batch_overlap=True)
        self.assertFalse(layer.quack_w4_split_k_ok)
        self._check_parity(kernel, layer, w, 4096, 12288, gen, (1, 8, 64))

    def test_unsupported_config_raises(self):
        """With the env set, a layer quack cannot take must fail at load, not fall back to Marlin."""
        gen = torch.Generator(device="cuda").manual_seed(3)
        for kwargs, needle in (
            (dict(scales_dtype=torch.float16), "--dtype bfloat16"),
            (dict(group_size=64), "group size 128"),
        ):
            with self.assertRaisesRegex(ValueError, needle):
                self._layer(4096, 4096, gen, **kwargs)

    def test_off_by_default(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        _, layer, _, _ = self._layer(4096, 4096, gen, enabled=False)
        self.assertFalse(layer.quack_w4)
        self.assertTrue(hasattr(layer, "workspace"))


class TestQuackW4A16UpdateGuardPerRunner(CustomTestCase):
    """The update guard follows the runner that repacked, shared across its PP stages."""

    def _mark(self, model, groups=()):
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )

        with envs.SGLANG_USE_QUACK_W4A16.override(True):
            mark_quack_w4a16_model(model=model, groups=groups, quantization="awq")
        return model

    def _error(self, model):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            return _unsupported_derived_weight_cache_error(model)

    def test_bf16_draft_updatable_next_to_repacked_target(self):
        repacked = torch.nn.Linear(8, 8)
        repacked.quack_w4 = True
        target = self._mark(torch.nn.Sequential(repacked))
        draft = self._mark(torch.nn.Sequential(torch.nn.Linear(8, 8)))
        self.assertIn("SGLANG_USE_QUACK_W4A16", self._error(target))
        self.assertIsNone(self._error(draft))

    def test_auto_round_checkpoint_is_marked(self):
        """AutoRound checkpoints can load through the same AWQ repack."""
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )

        layer = torch.nn.Linear(8, 8)
        layer.quack_w4 = True
        model = torch.nn.Sequential(layer)
        mark_quack_w4a16_model(model=model, groups=(), quantization="auto-round")
        self.assertIn("SGLANG_USE_QUACK_W4A16", self._error(model))

    def test_every_runner_entry_point_rejects_a_repacked_model(self):
        """Each runner-side write path refuses a marked model and leaves its weights untouched."""
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            WeightUpdater,
        )

        repacked = torch.nn.Linear(8, 8)
        repacked.quack_w4 = True
        model = self._mark(torch.nn.Sequential(repacked))
        original = repacked.weight.detach().clone()
        updater = WeightUpdater(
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
        new = [("0.weight", torch.zeros_like(original))]
        with (
            patch(
                "sglang.srt.weight_cache.utils.get_model",
                return_value=SimpleNamespace(weight_cache_mode="off"),
            ),
            patch(
                "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                return_value=False,
            ),
        ):
            # begin_weight_update and plugin_weight_update gate every runner on this
            self.assertIn(
                "SGLANG_USE_QUACK_W4A16", updater.load_rejection("begin_weight_update")
            )
            for name, call in (
                ("disk", lambda: updater.update_weights_from_disk("m", "auto")),
                ("distributed", lambda: updater.load_weights_from_distributed(new)),
                ("tensor", lambda: updater.update_weights_from_tensor(new)),
                ("direct", lambda: updater.update_weights_from_tensor(new, "direct")),
                ("ipc", lambda: updater.update_weights_from_ipc(SimpleNamespace())),
            ):
                with self.subTest(name):
                    success, message = call()
                    self.assertFalse(success)
                    self.assertIn("SGLANG_USE_QUACK_W4A16", message)
        self.assertTrue(torch.equal(repacked.weight, original))

    def test_pp_stage_without_awq_layers_rejects_with_its_peers(self):
        pp_group = SimpleNamespace(world_size=2, cpu_group=None)

        def peer_repacked(flag, op, group):
            flag.fill_(1)

        with patch("torch.distributed.all_reduce", side_effect=peer_repacked) as ar:
            stage = self._mark(torch.nn.Sequential(torch.nn.Linear(8, 8)), (pp_group,))
        ar.assert_called_once()
        self.assertIn("SGLANG_USE_QUACK_W4A16", self._error(stage))

    def test_pp_stages_with_mixed_support_all_reduce(self):
        """Two real PP ranks: one repacked, one that cannot (not SM90, no AWQ layer).
        Both must enter the all-reduce, finish, and reject updates."""
        import tempfile

        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp:
            init_file = os.path.join(tmp, "init")
            results = mp.get_context("spawn").Manager().dict()
            mp.start_processes(
                _pp_mark_worker,
                args=(2, init_file, results),
                nprocs=2,
                join=True,
                start_method="spawn",
            )
        self.assertEqual(dict(results), {0: True, 1: True})

    def test_pp2_tp2_one_repacked_rank_marks_every_rank(self):
        """PP2 x TP2 where only stage 1 TP rank 0 repacked: every rank rejects,
        so no stage 0 TP rank is left in begin_weight_update's TP barrier."""
        import threading

        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )

        # A rank is (pp_rank, tp_rank); a group is named by its kind and fixed index.
        ranks = [(pp, tp) for pp in range(2) for tp in range(2)]
        pending = {}
        lock = threading.Lock()
        barriers = {
            (kind, i): threading.Barrier(2) for kind in ("tp", "pp") for i in range(2)
        }

        def all_reduce(flag, op, group):
            barrier = barriers[group]
            with lock:
                pending.setdefault(group, []).append(int(flag.item()))
            barrier.wait()
            flag.fill_(max(pending[group]))
            if barrier.wait() == 0:
                with lock:
                    del pending[group]

        marked = {}

        def rank_main(pp, tp):
            layer = torch.nn.Linear(8, 8)
            layer.quack_w4 = (pp, tp) == (1, 0)
            model = torch.nn.Sequential(layer)
            tp_group = SimpleNamespace(world_size=2, cpu_group=("tp", pp))
            pp_group = SimpleNamespace(world_size=2, cpu_group=("pp", tp))
            mark_quack_w4a16_model(
                model=model, groups=(tp_group, pp_group), quantization="awq"
            )
            marked[(pp, tp)] = self._error(model) is not None

        with patch("torch.distributed.all_reduce", side_effect=all_reduce):
            threads = [threading.Thread(target=rank_main, args=r) for r in ranks]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
        self.assertEqual(marked, {r: True for r in ranks})

    def test_non_awq_model_skips_the_reduce(self):
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )

        # An unquantized model never enters the PP reduce, flag set or not.
        model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        pp_group = SimpleNamespace(world_size=2, cpu_group=None)
        with (
            envs.SGLANG_USE_QUACK_W4A16.override(True),
            patch("torch.distributed.all_reduce") as ar,
        ):
            mark_quack_w4a16_model(model=model, groups=(pp_group,), quantization=None)
        ar.assert_not_called()
        self.assertIsNone(self._error(model))


def _pp_mark_worker(rank, world_size, init_file, results):
    """One PP rank: rank 0 repacked (flag set, SM90); rank 1 was launched without the
    flag on a non-SM90 GPU and holds no repacked layer. Both must enter the reduce
    (no timeout) and both get the marker."""
    if rank == 0:
        os.environ["SGLANG_USE_QUACK_W4A16"] = "1"
    else:
        os.environ.pop("SGLANG_USE_QUACK_W4A16", None)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        from sglang.srt.hardware_backend.gpu.quantization.awq_kernels import (
            mark_quack_w4a16_model,
        )

        layer = torch.nn.Linear(8, 8)
        layer.quack_w4 = rank == 0
        model = torch.nn.Sequential(layer)
        pp_group = SimpleNamespace(
            world_size=world_size, cpu_group=torch.distributed.group.WORLD
        )
        with patch(
            "sglang.kernels.ops.gemm.quack_w4a16.quack_w4a16_enabled",
            return_value=rank == 0,
        ):
            mark_quack_w4a16_model(model=model, groups=(pp_group,), quantization="awq")
        results[rank] = getattr(model, "_derived_weight_cache_error", None) is not None
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
