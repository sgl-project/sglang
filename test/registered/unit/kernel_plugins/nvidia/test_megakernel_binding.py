"""CPU checks of the megakernel binding: the view is the running forward's attention
backend and KV pool, and a source replaced after capture is caught."""

import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    Range,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.kernel_plugins.nvidia import binding as mb
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class Pool:
    uniform_fp8 = False
    request_window = None

    def __init__(self):
        self.keys = [torch.zeros(4, 8) for _ in range(2)]

    def get_key_buffer(self, layer_id):
        return self.keys[layer_id]

    def get_swa_key_buffer_radix(self, layer_id):
        return self.keys[layer_id]

    def get_extra_key_page_size(self, layer_id):
        return 64 + layer_id

    def set_swa_key_buffer_radix_fused_norm_rope(self, **kw):
        return kw


def backend(pool):
    return SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata=SimpleNamespace(core_attn_metadata="core"),
        trtllm_attn=False,
        forward=lambda *a, **k: "attention",
        store_cache=lambda **k: None,
        get_swa_out_cache_loc=lambda fb: "swa_loc",
        forward_low_ratio_sources=lambda **k: "sources",
        forward_core_compressor=lambda **k: "compressed",
    )


class TestMegakernelBinding(CustomTestCase):
    def test_the_view_is_the_running_forwards_backend_and_pool(self):
        pool = Pool()
        with patch.object(mb, "get_attn_backend", return_value=backend(pool)):
            view = mb.MegakernelBinding(model=torch.nn.Module()).forward_view()
        self.assertEqual(view.metadata.core_attn_metadata, "core")
        self.assertIs(view.kv_pool.pool, pool)
        self.assertIs(view.kv_pool.get_swa_key_buffer_radix(1), pool.keys[1])

    def test_a_replaced_source_fails_assert_live_by_name(self):
        model = torch.nn.Module()
        model.engram_hasher = SimpleNamespace(history=torch.zeros(5, 3))
        binding = mb.MegakernelBinding(model=model)
        attn_backend = backend(Pool())
        with patch.object(mb, "get_attn_backend", return_value=attn_backend):
            binding.forward_view()
            self.assertIs(binding.engram_history(), model.engram_hasher.history)
            binding.assert_live()
            model.engram_hasher.history = torch.zeros(9, 3)
            with self.assertRaisesRegex(RuntimeError, "engram_history"):
                binding.assert_live()
        binding = mb.MegakernelBinding(model=torch.nn.Module())
        with patch.object(mb, "get_attn_backend", return_value=backend(Pool())):
            binding.forward_view()
        with patch.object(mb, "get_attn_backend", return_value=backend(Pool())):
            with self.assertRaisesRegex(RuntimeError, "kv_pool"):
                binding.assert_live()

    def test_mla_cache_is_a_view_of_the_native_pool(self):
        pool = Pool()
        pool.keys[1] = torch.empty((8, 1, 576), dtype=torch.float8_e4m3fn)
        attn_backend = backend(pool)
        attn_backend.use_fused_topk = True
        binding = mb.MegakernelBinding(model=torch.nn.Module())
        with patch.object(mb, "get_attn_backend", return_value=attn_backend):
            view = binding.forward_view()
            cache = view.kv_pool.get_key_buffer(1)
            self.assertIs(cache, pool.keys[1])
            self.assertEqual(cache.dtype, torch.float8_e4m3fn)
            self.assertEqual(cache.stride(), (576, 576, 1))
            self.assertTrue(view.use_fused_topk)
            binding.assert_live()
            self.assertIs(binding.forward_view().kv_pool.get_key_buffer(1), cache)
            pool.keys[1] = torch.empty_like(cache)
            with self.assertRaisesRegex(RuntimeError, r"kv_cache\[1\]"):
                binding.assert_live()
            with self.assertRaisesRegex(RuntimeError, r"kv_cache\[1\]"):
                binding.forward_view().kv_pool.get_key_buffer(1)

    def test_mla_cache_stride_change_is_detected(self):
        pool = Pool()
        storage = torch.empty((8, 1, 576), dtype=torch.float8_e4m3fn)
        pool.keys[1] = storage[::2]
        binding = mb.MegakernelBinding(model=torch.nn.Module())
        with patch.object(mb, "get_attn_backend", return_value=backend(pool)):
            view = binding.forward_view()
            self.assertFalse(view.use_fused_topk)
            view.kv_pool.get_key_buffer(1)
            pool.keys[1] = storage[:4]
            with self.assertRaisesRegex(RuntimeError, r"kv_cache\[1\]"):
                binding.assert_live()


class DsaPool:
    index_page_size = 64

    def __init__(self):
        self.keys = [torch.zeros(4, 1, 8) for _ in range(2)]
        self.index_k = [torch.zeros(4, 12) for _ in range(2)]

    def get_key_buffer(self, layer_id):
        return self.keys[layer_id]

    def get_index_k_with_scale_buffer(self, layer_id):
        return self.index_k[layer_id]

    def set_mla_kv_buffer(self, layer, loc, k, k_rope):
        return layer, loc, k, k_rope


def dsa_backend(pool):
    return SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata="metadata",
        dsa_decode_impl="trtllm",
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        kv_cache_dim=656,
        physical_page_size=64,
        use_mha=False,
        kv_cache_dtype=torch.float8_e4m3fn,
        dsa_kv_cache_store_fp8=True,
        kv_scale_ue8m0=False,
        use_fused_topk=True,
        dsa_topk_backend="topk backend",
        attn_dcp_size=1,
        dsa_index_kpool=1,
        hisparse_coordinator=None,
        workspace_buffer=torch.zeros(16, dtype=torch.uint8),
        _multi_ctas_kv_counter_buffer=torch.zeros(8, dtype=torch.uint8),
        get_indexer_metadata=lambda layer_id, fb: ("indexer", layer_id, fb),
    )


class TestMegakernelBindingDsa(CustomTestCase):
    def test_the_dsa_view_is_the_running_dsa_backend(self):
        backend = dsa_backend(DsaPool())
        with patch.object(mb, "get_attn_backend", return_value=backend):
            dsa = mb.MegakernelBinding(model=torch.nn.Module()).forward_view().dsa
        same = {
            "kv_lora_rank": "kv_lora_rank",
            "qk_nope_head_dim": "qk_nope_head_dim",
            "qk_rope_head_dim": "qk_rope_head_dim",
            "kv_cache_dim": "kv_cache_dim",
            "physical_page_size": "physical_page_size",
            "decode_impl": "dsa_decode_impl",
            "use_mha": "use_mha",
            "kv_cache_dtype": "kv_cache_dtype",
            "use_fused_topk": "use_fused_topk",
            "topk_backend": "dsa_topk_backend",
            "dcp_size": "attn_dcp_size",
            "index_kpool": "dsa_index_kpool",
            "workspace_buffer": "workspace_buffer",
            "multi_ctas_kv_counter_buffer": "_multi_ctas_kv_counter_buffer",
            "indexer_metadata": "get_indexer_metadata",
        }
        for member, attr in same.items():
            self.assertIs(getattr(dsa, member), getattr(backend, attr), member)
        self.assertFalse(dsa.hisparse)
        backend.use_mha = True  # read live: the backend sets it per forward
        self.assertTrue(dsa.use_mha)
        self.assertEqual(dsa.indexer_metadata(3, "fb"), ("indexer", 3, "fb"))

    def test_a_backend_without_dsa_has_no_dsa_view(self):
        backend = SimpleNamespace(token_to_kv_pool=DsaPool(), forward_metadata=None)
        with patch.object(mb, "get_attn_backend", return_value=backend):
            binding = mb.MegakernelBinding(model=torch.nn.Module())
            self.assertIsNone(binding.forward_view().dsa)
            binding.assert_live()

    def test_the_pool_view_offers_the_mla_and_index_k_buffers(self):
        pool = DsaPool()
        view = mb.KvPoolView(pool)
        self.assertIs(view.get_key_buffer(1), pool.keys[1])
        self.assertIs(view.get_index_k_with_scale_buffer(0), pool.index_k[0])
        self.assertEqual(view.index_page_size, 64)
        self.assertEqual(view.set_mla_kv_buffer(1, 2, 3, 4), (1, 2, 3, 4))
        # a pool without index-K pages
        self.assertIsNone(mb.KvPoolView(SimpleNamespace()).index_page_size)

    def test_the_pool_view_offers_the_swa_key_layout(self):
        pool = SimpleNamespace(get_swa_key_layout=lambda: KVLayout.V41_NEW)
        self.assertIs(mb.KvPoolView(pool).get_swa_key_layout(), KVLayout.V41_NEW)

    def test_the_kv_store_layout_is_the_pools_row_format(self):
        """MK's in-kernel KV write checks its compiled row layout against this one."""
        fp8 = torch.float8_e4m3fn
        # fp8_ds_mla: [512 FP8 nope | 4 FP32 scales, one per 128 nope | 64 BF16 rope]
        scaled = mb.kv_store_layout(
            nope=512,
            rope=64,
            row_elements=656,
            dtype=fp8,
            scaled=True,
            scale_ue8m0=True,
        )
        self.assertEqual(
            (scaled.row_bytes, scaled.scale_offset, scaled.scale_count),
            (656, 512, 4),
        )
        self.assertEqual((scaled.scale_group, scaled.rope_offset), (128, 528))
        self.assertEqual(
            (scaled.nope_dtype, scaled.scale_dtype, scaled.rope_dtype),
            (fp8, torch.float32, torch.bfloat16),
        )
        self.assertTrue(scaled.scale_ue8m0)
        self.assertFalse(scaled.raw_fp8)
        # raw FP8 (trtllm / prims_ts): [512 FP8 nope | 64 FP8 rope], no scales
        raw = mb.kv_store_layout(
            nope=512,
            rope=64,
            row_elements=576,
            dtype=fp8,
            scaled=False,
            scale_ue8m0=False,
        )
        self.assertEqual(
            (raw.row_bytes, raw.rope_offset, raw.scale_count), (576, 512, 0)
        )
        self.assertIs(raw.rope_dtype, fp8)
        self.assertTrue(raw.raw_fp8)
        bf16 = mb.kv_store_layout(
            nope=512,
            rope=64,
            row_elements=576,
            dtype=torch.bfloat16,
            scaled=False,
            scale_ue8m0=False,
        )
        self.assertEqual((bf16.row_bytes, bf16.rope_offset), (1152, 1024))
        self.assertFalse(bf16.raw_fp8)
        for row, scaled_row in ((600, True), (656, False)):
            with self.subTest(row=row, scaled=scaled_row):
                with self.assertRaises(ValueError):
                    mb.kv_store_layout(
                        nope=512,
                        rope=64,
                        row_elements=row,
                        dtype=fp8,
                        scaled=scaled_row,
                        scale_ue8m0=False,
                    )

    def test_the_dsa_view_derives_its_row_layout_from_the_backend(self):
        backend = dsa_backend(DsaPool())
        with patch.object(mb, "get_attn_backend", return_value=backend):
            dsa = mb.MegakernelBinding(model=torch.nn.Module()).forward_view().dsa
        self.assertEqual(dsa.kv_store_layout.row_bytes, 656)
        self.assertEqual(dsa.kv_store_layout.scale_count, 4)
        # the raw-FP8 trtllm route reads 576-byte rows without scales
        backend.kv_cache_dim, backend.dsa_kv_cache_store_fp8 = 576, False
        self.assertTrue(dsa.kv_store_layout.raw_fp8)
        self.assertEqual(dsa.kv_store_layout.row_bytes, 576)

    def test_a_replaced_dsa_buffer_fails_assert_live(self):
        for attr, name in (
            ("workspace_buffer", "dsa_workspace"),
            ("_multi_ctas_kv_counter_buffer", "dsa_kv_counter"),
        ):
            with self.subTest(buffer=attr):
                backend = dsa_backend(DsaPool())
                binding = mb.MegakernelBinding(model=torch.nn.Module())
                with patch.object(mb, "get_attn_backend", return_value=backend):
                    binding.forward_view()
                    binding.assert_live()
                    setattr(backend, attr, torch.zeros(32, dtype=torch.uint8))
                    with self.assertRaisesRegex(RuntimeError, name):
                        binding.assert_live()

    def test_each_draft_step_backend_seals_its_own_dsa_buffers(self):
        """An EAGLE draft's per-step DSA backends each own a KV counter: a later step's
        view is not a reallocation, and a counter regrown after its first read fails
        assert_live whichever backend is running."""
        pool, workspace = DsaPool(), torch.zeros(16, dtype=torch.uint8)
        steps = [dsa_backend(pool) for _ in range(3)]
        for backend in steps:
            # the workspace is one named runtime buffer; the counter is per backend
            backend.workspace_buffer = workspace
        binding = mb.MegakernelBinding(model=torch.nn.Module())
        for backend in steps + steps:
            with patch.object(mb, "get_attn_backend", return_value=backend):
                binding.forward_view()
        with patch.object(mb, "get_attn_backend", return_value=steps[0]):
            binding.assert_live()
            steps[2]._multi_ctas_kv_counter_buffer = torch.zeros(16, dtype=torch.uint8)
            with self.assertRaisesRegex(RuntimeError, r"dsa_kv_counter\[2\]"):
                binding.assert_live()


class TestWriteView(CustomTestCase):
    """Where a megakernel writes the forward's KV rows: each fact is a field of the
    running forward's batch, so a renamed batch field breaks here."""

    def test_the_write_view_is_the_forwards_kv_slots(self):
        batch = SimpleNamespace(
            out_cache_loc=torch.arange(3), out_cache_loc_is_physical=True
        )
        with patch.object(mb, "get_attn_backend", return_value=dsa_backend(DsaPool())):
            binding = mb.MegakernelBinding(model=torch.nn.Module())
            view = binding.forward_view(batch)
            eager = binding.prefill_view()
        self.assertIs(view.write.out_cache_loc, batch.out_cache_loc)
        self.assertTrue(view.write.physical)
        # an eager prefill has no forward batch, so no write slots
        self.assertIsNone(eager.write)


class _Projections(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv_a = torch.nn.Linear(8, 6, bias=False)
        self.wk = torch.nn.Linear(8, 3, bias=False)
        self.o_proj = torch.nn.Linear(5, 4, bias=False)

    def forward(self, x, y):
        return self.qkv_a(x), self.wk(x), self.o_proj(y)


class TestWeightRelayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.model_cfg = SimpleNamespace(
            remote_instance_weight_loader_start_seed_via_transfer_engine=False,
            load_format="auto",
        )
        self.spec_cfg = SimpleNamespace(speculative_draft_load_format=None)
        for name, value in (("get_model", self.model_cfg), ("get_spec", self.spec_cfg)):
            scope = patch.object(mb, name, return_value=value)
            scope.start()
            self.addCleanup(scope.stop)

    def test_moved_weights_keep_the_forward_and_land_in_the_returned_storage(self):
        """MK reads the merged rows and the padded row stride from the storages, while
        the model's own forward keeps reading the parameters through views of them."""
        torch.manual_seed(0)
        model = _Projections()
        x, y = torch.randn(3, 8), torch.randn(3, 5)
        before = model(x, y)
        qkv_a, wk = (
            model.qkv_a.weight.detach().clone(),
            model.wk.weight.detach().clone(),
        )
        merged, padded = mb.MegakernelBinding(model=model).relayout_weights(
            [
                mb.WeightRelayout(params=("qkv_a.weight", "wk.weight")),
                mb.WeightRelayout(params=("o_proj.weight",), row_pad=3),
            ]
        )
        for old, new in zip(before, model(x, y)):
            self.assertTrue(torch.equal(old, new))
        self.assertTrue(torch.equal(merged, torch.cat([qkv_a, wk])))
        self.assertEqual(model.qkv_a.weight.data_ptr(), merged.data_ptr())
        self.assertEqual(model.wk.weight.data_ptr(), merged[6:].data_ptr())
        self.assertEqual((padded.shape, model.o_proj.weight.stride()), ((4, 8), (8, 1)))
        self.assertEqual(model.o_proj.weight.data_ptr(), padded.data_ptr())
        self.assertFalse(padded[:, 5:].any())
        self.assertIsInstance(model.wk.weight, torch.nn.Parameter)

    def test_a_weight_that_cannot_move_is_refused_before_any_moves(self):
        def tied():
            model = _Projections()
            model.tied = model.wk
            return model

        def transposed():
            model = _Projections()
            model.square = torch.nn.Linear(4, 4, bias=False)
            model.square.weight.data = model.square.weight.data.t()
            return model

        ok = mb.WeightRelayout(params=("qkv_a.weight",))
        cases = {
            "not a parameter": (_Projections, ("missing.weight",), 0),
            "named more than once": (_Projections, ("wk.weight", "wk.weight"), 0),
            "columns": (_Projections, ("wk.weight", "o_proj.weight"), 0),
            "shares its storage": (tied, ("wk.weight",), 0),
            "not a contiguous": (transposed, ("square.weight",), 0),
            "row_pad < 0": (_Projections, ("wk.weight",), -1),
        }
        for reason, (build, names, row_pad) in cases.items():
            with self.subTest(reason):
                model = build()
                ptr = model.qkv_a.weight.data_ptr()
                bad = mb.WeightRelayout(params=names, row_pad=row_pad)
                with self.assertRaisesRegex(ValueError, reason):
                    mb.MegakernelBinding(model=model).relayout_weights([ok, bad])
                self.assertEqual(model.qkv_a.weight.data_ptr(), ptr)

    def test_remote_instance_weight_transfer_moves_no_weights(self):
        """A transfer-engine seed publishes, and a remote_instance load registers, the
        parameters' addresses before the build; moving a weight would leave them stale."""
        cases = {
            "seed": ("target", True, "auto", None),
            "remote load": ("target", False, "remote_instance", None),
            "draft remote load": ("draft", False, "auto", "remote_instance"),
        }
        for case, (role, seed, load_format, draft_format) in cases.items():
            with self.subTest(case):
                self.model_cfg.remote_instance_weight_loader_start_seed_via_transfer_engine = seed
                self.model_cfg.load_format = load_format
                self.spec_cfg.speculative_draft_load_format = draft_format
                model = _Projections()
                ptr = model.wk.weight.data_ptr()
                with self.assertRaisesRegex(RuntimeError, "remote-instance"):
                    mb.MegakernelBinding(model=model, role=role).relayout_weights(
                        [mb.WeightRelayout(params=("wk.weight",))]
                    )
                self.assertEqual(model.wk.weight.data_ptr(), ptr)

    def test_an_installed_megakernel_moves_no_weights(self):
        model = _Projections()
        model.__dict__["_megakernel"] = object()
        with self.assertRaisesRegex(RuntimeError, "before it is installed"):
            mb.MegakernelBinding(model=model).relayout_weights(
                [mb.WeightRelayout(params=("wk.weight",))]
            )


class TestCustomAllReduceViews(CustomTestCase):
    @staticmethod
    def group(*, disabled=False, lamport=True):
        comm = MagicMock(spec=CustomAllReduceV2)
        comm.disabled = disabled
        comm._lease = object()
        comm._lamport = (
            SimpleNamespace(
                rank=3,
                peer_ptrs=tuple(range(16)),
                slot_bytes=128 * 1024,
                epoch=torch.zeros(2, dtype=torch.int64),
                served=Range(96 * 1024, 2 * 1024 * 1024),
            )
            if lamport
            else None
        )
        return SimpleNamespace(ca_comm=comm)

    def test_the_views_are_the_groups_lamport_buffer_and_lease(self):
        group = self.group()
        comm = group.ca_comm
        view = mb.MegakernelBinding.lamport_two_shot_view(group=group)
        self.assertEqual(view.rank, 3)
        self.assertEqual(view.peer_ptrs, comm._lamport.peer_ptrs)
        self.assertEqual(view.slot_bytes, 128 * 1024)
        # the kernel's own counter, which every launch advances
        self.assertIs(view.epoch_counter, comm._lamport.epoch)
        self.assertEqual((view.min_bytes, view.max_bytes), tuple(comm._lamport.served))
        self.assertIs(
            mb.MegakernelBinding.push_workspace_lease(group=group), comm._lease
        )

    def test_nothing_is_offered_without_a_running_custom_all_reduce_v2(self):
        for group in (
            SimpleNamespace(ca_comm=None),
            SimpleNamespace(ca_comm=object()),  # another custom all-reduce
            self.group(disabled=True),
        ):
            self.assertIsNone(mb.MegakernelBinding.lamport_two_shot_view(group=group))
            self.assertFalse(
                mb.MegakernelBinding.uses_lamport_two_shot(1024 * 1024, group=group)
            )
            self.assertIsNone(mb.MegakernelBinding.push_workspace_lease(group=group))
        group = self.group(lamport=False)
        self.assertIsNone(mb.MegakernelBinding.lamport_two_shot_view(group=group))
        self.assertIs(
            mb.MegakernelBinding.push_workspace_lease(group=group), group.ca_comm._lease
        )

    def test_importing_the_views_does_not_need_tvm_ffi(self):
        """Importing the custom all-reduce views must not import tvm_ffi: XPU has
        none, and model_runner imports the megakernel binding on every platform."""
        script = textwrap.dedent(
            """
            import importlib.abc
            import sys

            class NoTvmFfi(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".")[0] == "tvm_ffi":
                        raise ModuleNotFoundError(fullname)

            sys.meta_path.insert(0, NoTvmFfi())
            import sglang.srt.kernel_plugins.nvidia.collective_binding
            """
        )
        subprocess.run([sys.executable, "-c", script], check=True)


if __name__ == "__main__":
    unittest.main()
