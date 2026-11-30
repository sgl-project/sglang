"""The real HIP fused RoPE producer writes arena full/window physical slots."""

import unittest
from itertools import chain, product
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

_HEADS, _KV_HEADS, _DIM, _PAGE = 64, 8, 64, 16
_DTYPE = torch.bfloat16
_ROWS = (3, 1, 2)


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "requires ROCm")
class TestHipUnifiedFusedRope(CustomTestCase):
    def _make_backend(self, window):
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.test import unified_allocator_fixtures as fixtures

        geometry = fixtures.UnifiedGeometry(
            chain="swa" if window else "mamba",
            full_layer_ids=(0,) if window else (0, 2),
            swa_layer_ids=(2,) if window else (),
            state_layer_ids=() if window else (1,),
            head_num=_KV_HEADS,
            head_dim=_DIM,
            swa_head_num=_KV_HEADS,
            swa_head_dim=_DIM,
            kv_cache_dtype=fp8_dtype,
            page_size=_PAGE,
            window=window or 32,
            full_tokens=2048,
            swa_tokens=2048,
            state_slots=64,
            device="cuda",
        )
        bundle = fixtures.build_unified_bundle(geometry)
        self.pool = bundle.token_to_kv_pool
        self.alloc = bundle.token_to_kv_pool_allocator
        self.requests = bundle.req_to_token_pool.req_to_token
        self.ids = RunnerIds(
            req_to_token=self.requests,
            token_to_kv_pool_allocator=self.alloc,
            token_to_kv_pool=self.pool,
            page_size=_PAGE,
            device="cuda",
        )
        self.bands = [self.alloc.full_attn_allocator]
        if self.alloc.has_window_pool:
            self.bands.append(self.alloc.swa_attn_allocator)
        hf_config = SimpleNamespace(architectures=["GptOssForCausalLM"])
        hf_config.get_text_config = lambda: hf_config
        config = SimpleNamespace(
            is_encoder_decoder=False,
            head_dim=_DIM,
            v_head_dim=_DIM,
            swa_v_head_dim=_DIM,
            get_max_num_attention_heads=lambda: _HEADS,
            get_num_kv_heads=lambda tp, dcp=1: _KV_HEADS // tp,
            attention_arch=AttentionArch.MHA,
            hf_config=hf_config,
            linear_attn_registry_result=None,
        )
        runner = SimpleNamespace(
            **vars(bundle),
            model_config=config,
            kv_cache_dtype=fp8_dtype,
            device="cuda",
            gpu_id=0,
            page_size=_PAGE,
            sliding_window_size=window,
            is_draft_worker=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            decode_num_tokens_per_req=lambda: 1,
            runner_ids=self.ids,
        )
        return TritonAttnBackend(runner)

    def _make_producer(self, window, k_scale, v_scale):
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.layers.rotary_embedding import RotaryEmbedding

        self.layers = [
            RadixAttention(_HEADS, _DIM, _DIM**-0.5, _KV_HEADS, i) for i in (0, 2)
        ]
        self.layers[1].sliding_window_size = window or -1
        self.rope = RotaryEmbedding(_DIM, _DIM, 256, 150000, True, _DTYPE).cuda()
        self.assertTrue(self.rope.use_fallback_kernel)
        self.assertEqual(self.rope.cos_sin_cache.dtype, torch.float32)
        self.positions = torch.tensor([11, 23, 31], device="cuda")
        torch.manual_seed(317)

        scales = [torch.tensor(s, device="cuda") for s in (k_scale, v_scale)]
        shapes = [(3, heads * _DIM) for heads in (_HEADS, _KV_HEADS, _KV_HEADS)]
        self.sources = []
        for layer in self.layers:
            layer.k_scale, layer.v_scale = scales
            for cache in self._caches(layer):
                cache.view(torch.uint8).zero_()
            tensors = [torch.randn(s, dtype=_DTYPE, device="cuda") for s in shapes]
            self.sources.append(tensors)

    def _caches(self, layer):
        return self.pool.layer_router.read(layer.layer_id).kv()

    def _batch(self, rows=3):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=rows,
            input_ids=torch.zeros(rows, dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.tensor(_ROWS[:rows], device="cuda"),
            seq_lens=torch.full((rows,), 32, device="cuda"),
            seq_lens_cpu=torch.full((rows,), 32),
            seq_lens_sum=32 * rows,
            out_cache_loc=self.virtual_slots[:rows],
        )
        self.ids.bind_own_plan(fb)
        return fb

    def _physical(self, layer_index, rows=3):
        band = self.bands[min(layer_index, len(self.bands) - 1)]
        slots = self.virtual_slots[:rows]
        return band.ids.virtual_to_physical[slots // _PAGE] * _PAGE + slots % _PAGE

    def _produce(self, fb):
        from sglang.srt.models.utils import create_fused_set_kv_buffer_arg

        outputs = []
        for layer, (q, k, v) in zip(self.layers, self.sources):
            args = create_fused_set_kv_buffer_arg(v, layer, fb)
            q, k = self.rope.forward_cuda(
                self.positions, q.clone(), k.clone(), fused_set_kv_buffer_arg=args
            )
            outputs.append((q, k, args["slot_mapping"]))
        return outputs

    def _check(self, outputs, rows=3):
        cases = zip(self.layers, self.sources, outputs)
        for i, (layer, inputs, (q, k, slots)) in enumerate(cases):
            shape = (2, rows, _PAGE, _KV_HEADS, _DIM)
            key, value = torch.zeros(shape, dtype=self.pool.dtype, device="cuda")
            # The packed reference also exercises a static pool's writable slot 0.
            packed_slots = torch.arange(rows, device="cuda") * _PAGE
            src_q, src_k, v = [x[:rows].clone() for x in inputs]
            args = dict(
                v=v.view(rows, _KV_HEADS, _DIM),
                key_cache=key,
                value_cache=value,
                slot_mapping=packed_slots,
                swa_slot_mapping=None,
                k_scale=layer.k_scale,
                v_scale=layer.v_scale,
            )
            ref_q, ref_k = self.rope.forward_cuda(
                self.positions[:rows], src_q, src_k, fused_set_kv_buffer_arg=args
            )
            self.assertTrue(torch.equal(q[:rows], ref_q))
            self.assertTrue(torch.equal(k[:rows], ref_k))
            physical = self._physical(i, rows)
            self.assertFalse(slots[rows:].any().item())
            for cache, packed in zip(self._caches(layer), (key, value)):
                cache = cache.view(torch.uint8)
                expected = packed.view(torch.uint8)[:, 0]
                self.assertTrue(torch.equal(cache[physical], expected))
                self.assertFalse(cache[0].any().item())

    def _run_replay(self, backend):
        from sglang.srt.models.utils import enable_fused_set_kv_buffer

        groups = [self.alloc.alloc(32) for _ in range(4)]
        self.assertTrue(all(group is not None for group in groups))
        live = [groups[i] for i in (0, 2, 3)]
        for row, slots in zip(_ROWS, live):
            self.requests[row, :32] = slots
        self.virtual_slots = torch.stack([slots[-1] for slots in live])
        fb = self._batch()
        self.assertTrue(enable_fused_set_kv_buffer(fb))
        backend.init_forward_metadata(fb)
        self._check(self._produce(fb))

        backend.init_cuda_graph_state(3, 3)
        stable_slots = fb.out_cache_loc.clone()
        fb.iteration_ids.bind_replay(fb, self.ids, slots=stable_slots)
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        backend.init_forward_metadata_out_graph(fb)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._produce(fb)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = self._produce(fb)

        before = [self._physical(i) for i in range(len(self.layers))]
        torch.cuda.synchronize()
        self.alloc.free(groups[1])
        for band in self.bands:
            self.assertGreater(band.flush_for_allocation(), 0)
        self.assertIsNotNone(self.alloc.alloc(32))
        stale = []
        for i, (layer, old) in enumerate(zip(self.layers, before)):
            old = old[~torch.isin(old, self._physical(i))]
            self.assertGreater(old.numel(), 0)
            stale.append(old)
            for cache in self._caches(layer):
                cache.view(torch.uint8)[old] = 42

        for rows in (3, 1):
            if rows == 1:
                fb.seq_lens_cpu = torch.tensor([32, 1, 1])
                fb.seq_lens.copy_(fb.seq_lens_cpu)
                fb.seq_lens_sum = 34
                fb.req_pool_indices[1:] = 0
            for source in chain.from_iterable(self.sources):
                source[:rows].add_(0.25)
                source[rows:].fill_(torch.nan)  # Padded producers must not write.

            # bind_replay borrows the runner's refreshed full-attention ids.
            fresh = self._batch(rows)
            stable_slots[:rows].copy_(fresh.out_cache_loc)
            stable_slots[rows:].zero_()
            fresh.iteration_ids.bind_replay(fb, self.ids, slots=stable_slots)
            backend.init_forward_metadata_out_graph(fb)
            graph.replay()
            self._check(outputs, rows)
            for layer, old in zip(self.layers, stale):
                for cache in self._caches(layer):
                    self.assertTrue((cache.view(torch.uint8)[old] == 42).all().item())

    def test_relocation_and_padded_decode_replay(self):
        from sglang.srt import runtime_context as ctx
        from sglang.srt.model_executor import forward_context as fc
        from sglang.srt.server_args import ServerArgs

        for window, scales in product((None, 32), ((1.0, 1.0), (0.3, 0.7))):
            with self.subTest(window=window, scales=scales):
                args = ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    page_size=_PAGE,
                    enable_unified_memory=True,
                    attention_backend="triton",
                )
                args._mamba_cache_chunk_size = 64
                with ctx.use_context(ctx.create_context(args, role="test")):
                    backend = self._make_backend(window)
                    self._make_producer(window, *scales)
                    forward = fc.ForwardContext(attn_backend=backend)
                    with fc.forward_context(forward):
                        self._run_replay(backend)


if __name__ == "__main__":
    unittest.main()
