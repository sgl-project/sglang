import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.flashinfer_sm120_prims import (
    probe_sm120_fp8_prims_capabilities,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    MockModelRunner,
    TinyModelConfig,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _sm120_prims_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    ok, _, _ = probe_sm120_fp8_prims_capabilities("cuda:0")
    return ok


def _build_fp8_flashinfer_runner(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    prefix_lens: tuple[int, ...],
    extend_lens: tuple[int, ...],
    use_hnd: bool = False,
    sliding_window_size: int | None = None,
    max_context_len: int = 2048,
):
    max_context_len = ((max_context_len + page_size - 1) // page_size) * page_size
    case = DenseAttentionCase(
        name="sm120_fp8_prims",
        backend="flashinfer",
        forward_mode=ForwardMode.EXTEND,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        sliding_window_size=sliding_window_size,
    )
    model_cfg = TinyModelConfig(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=num_heads * head_dim,
        context_len=max_context_len,
        sliding_window_size=sliding_window_size,
    )
    runner = MockModelRunner(
        case=case,
        model_config=model_cfg,
        dtype=torch.bfloat16,
        device="cuda",
        max_context_len=max_context_len,
        head_dim=head_dim,
    )
    runner.kv_cache_dtype = torch.float8_e4m3fn
    runner.kv_cache_dtype_str = "fp8_e4m3"
    max_token_loc = page_size + case.batch_size * max_context_len
    kv_size = ((max_token_loc + page_size - 1) // page_size) * page_size
    runner.token_to_kv_pool = MHATokenToKVPool(
        size=kv_size,
        page_size=page_size,
        dtype=torch.float8_e4m3fn,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
        enable_alt_stream=False,
        kv_cache_layout="hnd" if use_hnd else "nhd",
    )
    runner.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=page_size,
        get_kvcache=lambda: runner.token_to_kv_pool,
        hands_out_virtual_ids=False,
        state_id_spaces=lambda: {},
        request_id_spaces=lambda: {},
    )
    runner.init_runner_ids()
    backend = FlashInferAttnBackend(runner, init_new_workspace=True)
    runner.attn_backend = backend
    return runner, backend, case


def _torch_fp32_extend_ref(
    q_list: list[torch.Tensor],
    k_list: list[torch.Tensor],
    v_list: list[torch.Tensor],
    sm_scale: float,
    logit_cap: float = 0.0,
    sliding_window: int = -1,
) -> torch.Tensor:
    outs = []
    for q, k, v in zip(q_list, k_list, v_list):
        q_f = q.float().transpose(0, 1)  # [Hq, Q, D]
        k_f = k.float().transpose(0, 1)  # [Hkv, KV, D]
        v_f = v.float().transpose(0, 1)  # [Hkv, KV, D]
        g = q_f.shape[0] // k_f.shape[0]
        if g > 1:
            k_f = k_f.repeat_interleave(g, dim=0)
            v_f = v_f.repeat_interleave(g, dim=0)
        scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * sm_scale
        if logit_cap > 0.0:
            scores = logit_cap * torch.tanh(scores / logit_cap)
        q_len, kv_len = q.shape[0], k.shape[0]
        prefix = kv_len - q_len
        q_idx = torch.arange(q_len, device=q.device)[:, None] + prefix
        k_idx = torch.arange(kv_len, device=q.device)[None, :]
        mask = k_idx <= q_idx
        if sliding_window >= 0:
            mask = mask & (k_idx >= (q_idx - sliding_window))
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_f).transpose(0, 1).contiguous()
        outs.append(out)
    return torch.cat(outs, dim=0)


def _prepare_batch_and_kv(
    runner,
    prefix_lens: tuple[int, ...],
    extend_lens: tuple[int, ...],
    page_size: int,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bs = len(prefix_lens)
    seq_lens = [p + q for p, q in zip(prefix_lens, extend_lens)]

    prefix_k, prefix_v = [], []
    ext_q, ext_k, ext_v = [], [], []
    out_locs = []
    positions = []

    cursor_page = 1
    for r in range(bs):
        p_len, q_len = prefix_lens[r], extend_lens[r]
        tot = p_len + q_len
        req_pages = (tot + page_size - 1) // page_size
        slots = [
            (cursor_page + p) * page_size + off
            for p in range(req_pages)
            for off in range(page_size)
        ][:tot]
        cursor_page += req_pages
        runner.req_to_token_pool.req_to_token[r, :tot] = torch.tensor(
            slots, dtype=torch.int32, device="cuda"
        )
        if p_len > 0:
            pk = torch.randn(
                p_len,
                num_kv_heads,
                head_dim,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            ) * (0.5 * k_scale)
            pv = torch.randn(
                p_len,
                num_kv_heads,
                head_dim,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            ) * (0.5 * v_scale)
            prefix_loc = torch.tensor(slots[:p_len], dtype=torch.int64, device="cuda")
            pk_store = (pk / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            pv_store = (pv / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            runner.token_to_kv_pool.set_kv_buffer(
                SimpleNamespace(layer_id=0),
                prefix_loc,
                pk_store,
                pv_store,
                k_scale=None,
                v_scale=None,
            )
            # Reconstruct exact dequantized FP8 values stored in pool for oracle comparison.
            prefix_k.append(pk_store.bfloat16() * k_scale)
            prefix_v.append(pv_store.bfloat16() * v_scale)
        else:
            prefix_k.append(
                torch.empty(
                    0, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
                )
            )
            prefix_v.append(
                torch.empty(
                    0, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
                )
            )

        q = (
            torch.randn(
                q_len,
                num_heads,
                head_dim,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.5
        )
        k = torch.randn(
            q_len,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        ) * (0.5 * k_scale)
        v = torch.randn(
            q_len,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        ) * (0.5 * v_scale)
        ext_q.append(q)
        ext_k.append(k)
        ext_v.append(v)
        out_locs.extend(slots[p_len:tot])
        positions.extend(range(p_len, tot))

    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        input_ids=torch.arange(sum(extend_lens), dtype=torch.int64, device="cuda"),
        req_pool_indices=torch.arange(bs, dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32, device="cpu"),
        out_cache_loc=torch.tensor(out_locs, dtype=torch.int64, device="cuda"),
        seq_lens_sum=sum(seq_lens),
        positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
    )
    runner.runner_ids.bind_own_plan(batch)
    batch.extend_prefix_lens = torch.tensor(
        prefix_lens, dtype=torch.int32, device="cuda"
    )
    batch.extend_prefix_lens_cpu = list(prefix_lens)
    batch.extend_seq_lens = torch.tensor(extend_lens, dtype=torch.int32, device="cuda")
    batch.extend_seq_lens_cpu = list(extend_lens)
    batch.extend_num_tokens = sum(extend_lens)

    q_all = torch.cat(ext_q, dim=0).view(-1, num_heads * head_dim)
    k_all = torch.cat(ext_k, dim=0)
    v_all = torch.cat(ext_v, dim=0)
    full_k = [torch.cat([pk, ek], dim=0) for pk, ek in zip(prefix_k, ext_k)]
    full_v = [torch.cat([pv, ev], dim=0) for pv, ev in zip(prefix_v, ext_v)]
    return batch, q_all, k_all, v_all, ext_q, full_k, full_v


@unittest.skipUnless(
    _sm120_prims_ready(), "Requires SM120 GPU and FlashInfer cute-dsl-prims"
)
class TestFlashInferSM120FP8PrimsGPU(CustomTestCase):
    def _run_and_compare(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        prefix_lens: tuple[int, ...],
        extend_lens: tuple[int, ...],
        use_paged: bool = False,
        use_hnd: bool = False,
        q_scale_float: float | None = None,
        k_scale_float: float = 1.0,
        v_scale_float: float = 1.0,
        expect_prims_ragged: bool = False,
        expect_prims_paged: bool = False,
    ):
        with (
            envs.SGLANG_FLASHINFER_USE_PAGED.override(use_paged),
            envs.SGLANG_USE_HND_KVCACHE.override(use_hnd),
            envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        ):
            runner, backend, _ = _build_fp8_flashinfer_runner(
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                page_size=page_size,
                prefix_lens=prefix_lens,
                extend_lens=extend_lens,
                use_hnd=use_hnd,
                max_context_len=max(sum(x) for x in zip(prefix_lens, extend_lens)) + 64,
            )
            layer = RadixAttention(
                num_heads=num_heads,
                head_dim=head_dim,
                scaling=head_dim**-0.5,
                num_kv_heads=num_kv_heads,
                layer_id=0,
            )
            layer.k_scale_float = k_scale_float
            layer.v_scale_float = v_scale_float
            layer.q_scale_float = q_scale_float
            layer.k_scale = torch.tensor(
                k_scale_float, dtype=torch.float32, device="cuda"
            )
            layer.v_scale = torch.tensor(
                v_scale_float, dtype=torch.float32, device="cuda"
            )

            batch, q, k, v, q_list, full_k, full_v = _prepare_batch_and_kv(
                runner,
                prefix_lens,
                extend_lens,
                page_size,
                head_dim,
                num_heads,
                num_kv_heads,
                k_scale=k_scale_float,
                v_scale=v_scale_float,
            )

            # Clone KV state so BEFORE ("fa2") and AFTER ("cute-dsl-prims") run on identical pool state.
            k_pool_init = runner.token_to_kv_pool.k_buffer[0].clone()
            v_pool_init = runner.token_to_kv_pool.v_buffer[0].clone()

            # AFTER: cute-dsl-prims enabled
            backend.init_forward_metadata(batch)
            ragged_wrapper = (
                backend.forward_metadata.prims_ragged_wrappers[0]
                if backend.forward_metadata.prims_ragged_wrappers
                else None
            )
            paged_wrapper = (
                backend.forward_metadata.prims_paged_wrappers[0]
                if backend.forward_metadata.prims_paged_wrappers
                else None
            )
            if expect_prims_ragged:
                self.assertIsNotNone(ragged_wrapper)
            else:
                self.assertIsNone(ragged_wrapper)
            if expect_prims_paged:
                self.assertIsNotNone(paged_wrapper)
            else:
                self.assertIsNone(paged_wrapper)

            rag_calls = [0]
            pag_calls = [0]
            orig_rag_run = ragged_wrapper.run if ragged_wrapper else None
            orig_rag_lse = ragged_wrapper.run_return_lse if ragged_wrapper else None
            orig_pag_run = paged_wrapper.run if paged_wrapper else None
            orig_pag_lse = paged_wrapper.run_return_lse if paged_wrapper else None
            with contextlib.ExitStack() as stack:
                if ragged_wrapper is not None:
                    stack.enter_context(
                        patch.object(
                            ragged_wrapper,
                            "run",
                            side_effect=lambda *a, **kw: (
                                rag_calls.__setitem__(0, rag_calls[0] + 1),
                                orig_rag_run(*a, **kw),
                            )[1],
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            ragged_wrapper,
                            "run_return_lse",
                            side_effect=lambda *a, **kw: (
                                rag_calls.__setitem__(0, rag_calls[0] + 1),
                                orig_rag_lse(*a, **kw),
                            )[1],
                        )
                    )
                if paged_wrapper is not None:
                    stack.enter_context(
                        patch.object(
                            paged_wrapper,
                            "run",
                            side_effect=lambda *a, **kw: (
                                pag_calls.__setitem__(0, pag_calls[0] + 1),
                                orig_pag_run(*a, **kw),
                            )[1],
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            paged_wrapper,
                            "run_return_lse",
                            side_effect=lambda *a, **kw: (
                                pag_calls.__setitem__(0, pag_calls[0] + 1),
                                orig_pag_lse(*a, **kw),
                            )[1],
                        )
                    )
                out_prims = backend.forward_extend(
                    q.clone(), k.clone(), v.clone(), layer, batch, save_kv_cache=True
                )

            if expect_prims_ragged:
                self.assertEqual(rag_calls[0], 1)
            if expect_prims_paged:
                self.assertEqual(backend.forward_metadata.prims_pool_is_hnd, use_hnd)
                self.assertEqual(pag_calls[0], 1)

            # BEFORE: env kill-switch -> pure FA2 path on identical initial pool state.
            # Upstream FlashInfer FA2 only reads NHD pools, so for HND tests compare HND prims
            # against both Torch FP32 reference and an identical NHD FA2 run.
            if use_hnd:
                nhd_runner, nhd_backend, _ = _build_fp8_flashinfer_runner(
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    page_size=page_size,
                    prefix_lens=prefix_lens,
                    extend_lens=extend_lens,
                    use_hnd=False,
                    max_context_len=max(sum(x) for x in zip(prefix_lens, extend_lens))
                    + 64,
                )
                nhd_batch, nq, nk, nv, _, _, _ = _prepare_batch_and_kv(
                    nhd_runner,
                    prefix_lens,
                    extend_lens,
                    page_size,
                    head_dim,
                    num_heads,
                    num_kv_heads,
                    k_scale=k_scale_float,
                    v_scale=v_scale_float,
                )
                with envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(False):
                    nhd_backend.init_forward_metadata(nhd_batch)
                    out_fa2 = nhd_backend.forward_extend(
                        nq.clone(),
                        nk.clone(),
                        nv.clone(),
                        layer,
                        nhd_batch,
                        save_kv_cache=True,
                    )
            else:
                runner.token_to_kv_pool.k_buffer[0].copy_(k_pool_init)
                runner.token_to_kv_pool.v_buffer[0].copy_(v_pool_init)
                with envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(False):
                    backend.init_forward_metadata(batch)
                    self.assertIsNone(backend.forward_metadata.prims_ragged_wrappers)
                    self.assertIsNone(backend.forward_metadata.prims_paged_wrappers)
                    out_fa2 = backend.forward_extend(
                        q.clone(),
                        k.clone(),
                        v.clone(),
                        layer,
                        batch,
                        save_kv_cache=True,
                    )

            out_ref = _torch_fp32_extend_ref(
                q_list, full_k, full_v, head_dim**-0.5
            ).view_as(out_prims)
            cos_ref = F.cosine_similarity(
                out_prims.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            cos_fa2 = F.cosine_similarity(
                out_prims.float().flatten(), out_fa2.float().flatten(), dim=0
            ).item()
            max_abs_fa2 = (out_prims.float() - out_fa2.float()).abs().max().item()
            self.assertGreater(cos_ref, 0.997, f"low cos vs FP32 ref: {cos_ref}")
            self.assertGreater(cos_fa2, 0.998, f"low cos vs FA2: {cos_fa2}")
            self.assertLess(max_abs_fa2, 0.15, f"high max_abs vs FA2: {max_abs_fa2}")

    def test_cold_prefill_parity_head_dims_128_and_256(self):
        self._run_and_compare(
            num_heads=24,
            num_kv_heads=4,
            head_dim=128,
            page_size=1,
            prefix_lens=(0, 0, 0),
            extend_lens=(1, 17, 513),
            q_scale_float=0.015,
            expect_prims_ragged=True,
            expect_prims_paged=False,
        )
        self._run_and_compare(
            num_heads=24,
            num_kv_heads=4,
            head_dim=256,
            page_size=1,
            prefix_lens=(0, 0),
            extend_lens=(257, 1024),
            q_scale_float=None,
            k_scale_float=0.45,
            v_scale_float=0.65,
            expect_prims_ragged=True,
            expect_prims_paged=False,
        )

    def test_prefix_extend_page1_fallback_and_page16_64_parity(self):
        # page_size=1: ragged suffix uses prims, paged prefix falls back to FA2 automatically
        self._run_and_compare(
            num_heads=24,
            num_kv_heads=4,
            head_dim=256,
            page_size=1,
            prefix_lens=(512, 0),
            extend_lens=(128, 64),
            k_scale_float=0.5,
            v_scale_float=0.75,
            expect_prims_ragged=True,
            expect_prims_paged=False,
        )
        # Hybrid FA2 fallback when layer.k_scale_float/v_scale_float are None but float scales are set
        with (
            envs.SGLANG_FLASHINFER_USE_PAGED.override(False),
            envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        ):
            runner, backend, _ = _build_fp8_flashinfer_runner(
                num_heads=24,
                num_kv_heads=4,
                head_dim=256,
                page_size=1,
                prefix_lens=(128,),
                extend_lens=(64,),
            )
            batch, q, k, v, q_list, full_k, full_v = _prepare_batch_and_kv(
                runner, (128,), (64,), 1, 256, 24, 4, k_scale=0.5, v_scale=0.75
            )
            backend.init_forward_metadata(batch)
            float_scale_layer = RadixAttention(24, 256, 256**-0.5, 4, 0)
            float_scale_layer.k_scale_float = None
            float_scale_layer.v_scale_float = None
            float_scale_layer.k_scale = 0.5
            float_scale_layer.v_scale = 0.75
            o_hybrid = backend.forward_extend(
                q.clone(),
                k.clone(),
                v.clone(),
                float_scale_layer,
                batch,
                save_kv_cache=False,
            )
            ref_hybrid = _torch_fp32_extend_ref(
                q_list, full_k, full_v, 256**-0.5
            ).view_as(o_hybrid)
            self.assertGreater(
                F.cosine_similarity(
                    o_hybrid.float().flatten(), ref_hybrid.float().flatten(), 0
                ).item(),
                0.997,
            )
        # page_size=16 NHD pool: Triton gather + prims paged
        self._run_and_compare(
            num_heads=24,
            num_kv_heads=4,
            head_dim=256,
            page_size=16,
            prefix_lens=(512, 0, 321),
            extend_lens=(128, 64, 33),
            use_hnd=False,
            k_scale_float=0.5,
            v_scale_float=0.75,
            expect_prims_ragged=True,
            expect_prims_paged=True,
        )
        # page_size=64 HND pool: zero-copy native HND prims paged
        self._run_and_compare(
            num_heads=8,
            num_kv_heads=8,
            head_dim=128,
            page_size=64,
            prefix_lens=(257, 64),
            extend_lens=(129, 32),
            use_hnd=True,
            expect_prims_ragged=True,
            expect_prims_paged=True,
        )

    def test_pure_paged_extend_page1_fallback_and_page16_parity(self):
        # use_ragged=False, page_size=1 -> automatic FA2 fallback
        self._run_and_compare(
            num_heads=24,
            num_kv_heads=4,
            head_dim=256,
            page_size=1,
            prefix_lens=(256,),
            extend_lens=(64,),
            use_paged=True,
            expect_prims_ragged=False,
            expect_prims_paged=False,
        )
        # use_ragged=False, page_size=16 HND & NHD -> prims paged
        for use_hnd in (False, True):
            self._run_and_compare(
                num_heads=24,
                num_kv_heads=4,
                head_dim=256,
                page_size=16,
                prefix_lens=(192, 0),
                extend_lens=(65, 128),
                use_paged=True,
                use_hnd=use_hnd,
                expect_prims_ragged=False,
                expect_prims_paged=True,
            )

    def test_mixed_layer_fallback_and_edge_empty_batch_safety(self):
        with (
            envs.SGLANG_FLASHINFER_USE_PAGED.override(False),
            envs.SGLANG_FLASHINFER_SM120_FP8_PRIMS.override(True),
        ):
            runner, backend, _ = _build_fp8_flashinfer_runner(
                num_heads=24,
                num_kv_heads=4,
                head_dim=128,
                page_size=16,
                prefix_lens=(64,),
                extend_lens=(64,),
            )
            batch, q, k, v, q_list, full_k, full_v = _prepare_batch_and_kv(
                runner, (64,), (64,), 16, 128, 24, 4
            )
            backend.init_forward_metadata(batch)

            eligible_layer = RadixAttention(24, 128, 128**-0.5, 4, 0)
            softcap_layer = RadixAttention(24, 128, 128**-0.5, 4, 0, logit_cap=30.0)
            tensor_scale_layer = RadixAttention(24, 128, 128**-0.5, 4, 0)
            tensor_scale_layer.k_scale = torch.tensor(0.5, device="cuda")

            o_elig = backend.forward_extend(
                q.clone(),
                k.clone(),
                v.clone(),
                eligible_layer,
                batch,
                save_kv_cache=False,
            )
            o_cap = backend.forward_extend(
                q.clone(),
                k.clone(),
                v.clone(),
                softcap_layer,
                batch,
                save_kv_cache=False,
            )
            o_ts = backend.forward_extend(
                q.clone(),
                k.clone(),
                v.clone(),
                tensor_scale_layer,
                batch,
                save_kv_cache=False,
            )

            ref_elig = _torch_fp32_extend_ref(
                q_list, full_k, full_v, 128**-0.5
            ).view_as(o_elig)
            ref_cap = _torch_fp32_extend_ref(
                q_list, full_k, full_v, 128**-0.5, logit_cap=30.0
            ).view_as(o_cap)
            self.assertGreater(
                F.cosine_similarity(
                    o_elig.float().flatten(), ref_elig.float().flatten(), 0
                ).item(),
                0.997,
            )
            self.assertGreater(
                F.cosine_similarity(
                    o_cap.float().flatten(), ref_cap.float().flatten(), 0
                ).item(),
                0.997,
            )
            self.assertTrue(torch.isfinite(o_ts).all())

            # Hybrid SWA model: SWA layer (wrapper 0) falls back to FA2 while full layer (wrapper 1) uses cute-dsl-prims.
            swa_runner, swa_backend, _ = _build_fp8_flashinfer_runner(
                num_heads=24,
                num_kv_heads=4,
                head_dim=128,
                page_size=16,
                prefix_lens=(64,),
                extend_lens=(64,),
                sliding_window_size=32,
            )
            swa_batch, sq, sk, sv, sq_list, s_full_k, s_full_v = _prepare_batch_and_kv(
                swa_runner, (64,), (64,), 16, 128, 24, 4, seed=7
            )
            swa_backend.init_forward_metadata(swa_batch)
            self.assertIsNone(swa_backend.forward_metadata.prims_ragged_wrappers[0])
            self.assertIsNotNone(swa_backend.forward_metadata.prims_ragged_wrappers[1])
            swa_layer = RadixAttention(24, 128, 128**-0.5, 4, 0, sliding_window_size=32)
            full_layer = RadixAttention(
                24, 128, 128**-0.5, 4, 0, sliding_window_size=-1
            )
            o_swa = swa_backend.forward_extend(
                sq.clone(),
                sk.clone(),
                sv.clone(),
                swa_layer,
                swa_batch,
                save_kv_cache=False,
            )
            o_full = swa_backend.forward_extend(
                sq.clone(),
                sk.clone(),
                sv.clone(),
                full_layer,
                swa_batch,
                save_kv_cache=False,
            )
            ref_swa = _torch_fp32_extend_ref(
                sq_list, s_full_k, s_full_v, 128**-0.5, sliding_window=32
            ).view_as(o_swa)
            ref_full = _torch_fp32_extend_ref(
                sq_list, s_full_k, s_full_v, 128**-0.5
            ).view_as(o_full)
            self.assertGreater(
                F.cosine_similarity(
                    o_swa.float().flatten(), ref_swa.float().flatten(), 0
                ).item(),
                0.997,
            )
            self.assertGreater(
                F.cosine_similarity(
                    o_full.float().flatten(), ref_full.float().flatten(), 0
                ).item(),
                0.997,
            )

            # Empty query edge batch must fall back cleanly without .max() crash
            empty_q = q[:0]
            empty_k = k[:0]
            empty_v = v[:0]
            self.assertIsNone(
                backend._resolve_sm120_prims_extend_plan(
                    layer=eligible_layer,
                    forward_batch=batch,
                    q=empty_q,
                    k=empty_k,
                    v=empty_v,
                    kv_cache=backend.kv_layers.read(0).kv(),
                    wrapper_idx=0,
                )
            )
