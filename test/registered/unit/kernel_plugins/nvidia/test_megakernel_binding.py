"""CPU checks of the megakernel binding: the view is the running forward's attention
backend and KV pool, and a source replaced after capture is caught."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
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


class TestQwenBinding(CustomTestCase):
    """The Qwen megakernel binding: the plugin reads each member of SGLang's Qwen
    classes by key, so a renamed member fails here, not at a GPU server's first
    covered step."""

    @staticmethod
    def _members(cls) -> set:
        """What instances of ``cls`` have: what it or a base defines, annotates or
        assigns on ``self``."""
        import ast
        import inspect

        names = set()
        for base in cls.__mro__:
            names |= set(vars(base)) | set(getattr(base, "__annotations__", {}))
            if base.__module__.startswith("sglang."):
                tree = ast.parse(inspect.getsource(base))
                names |= {
                    node.attr
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                }
        return names

    def test_every_binding_names_a_member_its_owners_define(self):
        from sglang.srt.kernel_plugins.nvidia import qwen_binding

        missing = []
        for key, attr in qwen_binding.BINDINGS.items():
            owners = qwen_binding.OWNERS[key.split(".", 1)[0]]
            for owner in owners if isinstance(owners, tuple) else (owners,):
                if attr not in self._members(owner):
                    missing.append(f"{key}: {owner.__name__}.{attr}")
        self.assertEqual(missing, [])

    def test_member_reads_and_writes_the_attribute_the_table_names(self):
        from sglang.srt.kernel_plugins.nvidia import qwen_binding

        obj = SimpleNamespace(renamed=1)
        with patch.dict(qwen_binding.BINDINGS, {"gdn.attn": "renamed"}):
            self.assertEqual(qwen_binding.member(obj, "gdn.attn"), 1)
            qwen_binding.set_member(obj, "gdn.attn", 2)
        self.assertEqual(obj.renamed, 2)


if __name__ == "__main__":
    unittest.main()
