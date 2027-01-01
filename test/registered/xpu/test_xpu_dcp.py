import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import MethodType, SimpleNamespace

import torch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    CustomTestCase,
)

register_xpu_ci(est_time=120, suite="extra-test-1-gpu-xpu")


class _ThreadGroup:
    def __init__(self, world_size):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size, timeout=300)
        self._slots = [None] * world_size
        self._rank = threading.local()

    @property
    def rank_in_group(self):
        return self._rank.value

    def _exchange(self, tensor):
        self._slots[self.rank_in_group] = tensor
        self._barrier.wait()
        tensors = list(self._slots)
        self._barrier.wait()
        return tensors

    def all_gather(self, tensor, dim):
        return torch.cat(self._exchange(tensor), dim=dim)

    def all_reduce(self, tensor):
        return torch.stack(self._exchange(tensor)).sum(0)

    def all_to_all_single(self, output, input):
        chunks = self._exchange(input)
        output.view(self.world_size, -1).copy_(
            torch.stack(
                [c.view(self.world_size, -1)[self.rank_in_group] for c in chunks]
            )
        )


@unittest.skipIf(not torch.xpu.is_available(), "Intel XPU not available")
class TestDCPMatchesFullAttention(CustomTestCase):
    HEAD_DIM = 128
    PAGE_SIZE = 64
    MAX_TOKENS = 256

    def _reference(self, q, k, v, prefix_len):
        group = q.shape[1] // k.shape[1]
        k = k.float().repeat_interleave(group, dim=1)
        v = v.float().repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k) * self.HEAD_DIM**-0.5
        q_pos = prefix_len + torch.arange(q.shape[0], device=q.device)
        future = torch.arange(k.shape[0], device=q.device)[None] > q_pos[:, None]
        probs = scores.masked_fill(future, -float("inf")).softmax(-1)
        return torch.einsum("hqk,khd->qhd", probs, v)

    def _rank_forward(
        self, rank, group, *, decode, comm_backend, q, k, v, prefix_lens, kv_heads
    ):
        from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        group._rank.value = rank
        device, dcp_size, bs = "xpu", group.world_size, len(q)
        extend_lens = [qb.shape[0] for qb in q]
        seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
        local_heads = q[0].shape[1] // dcp_size
        heads = slice(rank * local_heads, (rank + 1) * local_heads)

        pool = MHATokenToKVPool(
            size=bs * self.MAX_TOKENS // dcp_size + self.PAGE_SIZE,
            page_size=self.PAGE_SIZE,
            dtype=torch.bfloat16,
            head_num=kv_heads,
            head_dim=self.HEAD_DIM,
            layer_num=1,
            device=device,
            enable_memory_saver=False,
        )
        req_to_token = torch.arange(
            bs * self.MAX_TOKENS, dtype=torch.int32, device=device
        ).view(bs, self.MAX_TOKENS)
        key_cache, value_cache = pool.get_kv_buffer(0)
        for b, p in enumerate(prefix_lens):
            rows = b * self.MAX_TOKENS // dcp_size
            rows += torch.arange(len(range(rank, p, dcp_size)), device=device)
            key_cache[rows] = k[b][rank:p:dcp_size]
            value_cache[rows] = v[b][rank:p:dcp_size]

        backend = XPUAttentionBackend.__new__(XPUAttentionBackend)
        backend.use_mla = False
        backend.dcp_size = dcp_size
        backend.dcp_rank = rank
        backend.dcp_group = group
        backend.dcp_comm_backend = comm_backend
        backend.page_size = self.PAGE_SIZE
        backend.num_splits = 0
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        backend.token_to_kv_pool = pool
        spans = list(zip(prefix_lens, seq_lens))
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            batch_size=bs,
            req_pool_indices=torch.arange(bs, device=device),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            extend_prefix_lens=torch.tensor(
                prefix_lens, dtype=torch.int32, device=device
            ),
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32, device=device),
            extend_seq_lens_cpu=extend_lens,
            positions=torch.cat([torch.arange(p, n, device=device) for p, n in spans]),
            out_cache_loc=torch.cat(
                [req_to_token[b, p:n].long() for b, (p, n) in enumerate(spans)]
            ),
            out_cache_loc_is_physical=False,
        )
        backend._init_forward_metadata_dcp(batch)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=local_heads,
            tp_k_head_num=kv_heads,
            tp_v_head_num=kv_heads,
            head_dim=self.HEAD_DIM,
            v_head_dim=self.HEAD_DIM,
            scaling=self.HEAD_DIM**-0.5,
            logit_cap=0.0,
            k_scale=None,
            v_scale=None,
        )
        q_local = torch.cat([qb[:, heads] for qb in q]).flatten(1)
        k_new = torch.cat([kb[p:] for kb, p in zip(k, prefix_lens)])
        v_new = torch.cat([vb[p:] for vb, p in zip(v, prefix_lens)])
        backend._set_kv_buffer_mha(layer, batch, batch.out_cache_loc, k_new, v_new)
        if decode:
            return backend._forward_decode_dcp(q_local, layer, None)
        return backend._forward_extend_dcp(
            q_local, k_new, v_new, layer, batch, True, None
        )

    def _assert_matches(
        self, *, kv_heads, dcp_size, prefix_lens, extend_lens, comm_backend
    ):
        torch.manual_seed(0)
        device, dim, q_heads = "xpu", self.HEAD_DIM, 8 * dcp_size
        seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
        k = [
            torch.randn(n, kv_heads, dim, device=device, dtype=torch.bfloat16)
            for n in seq_lens
        ]
        v = [torch.randn_like(kb) for kb in k]
        q = [
            torch.randn(n, q_heads, dim, device=device, dtype=torch.bfloat16)
            for n in extend_lens
        ]
        expected = torch.cat(
            [self._reference(*args) for args in zip(q, k, v, prefix_lens)]
        )

        group = _ThreadGroup(dcp_size)
        with ThreadPoolExecutor(dcp_size) as pool:
            futures = [
                pool.submit(
                    self._rank_forward,
                    rank,
                    group,
                    decode=self._decode,
                    comm_backend=comm_backend,
                    q=q,
                    k=k,
                    v=v,
                    prefix_lens=prefix_lens,
                    kv_heads=kv_heads,
                )
                for rank in range(dcp_size)
            ]
            outs = [f.result() for f in futures]

        local_heads = q_heads // dcp_size
        for rank, out in enumerate(outs):
            want = expected[:, rank * local_heads : (rank + 1) * local_heads]
            torch.testing.assert_close(
                out.view_as(want).float(),
                want,
                atol=2e-2,
                rtol=2e-2,
                msg=lambda m: f"rank {rank}: {m}",
            )

    def _check_cases(self, cases, decode, comm_backends=("ag_rs",)):
        self._decode = decode
        for comm_backend in comm_backends:
            for kv_heads, dcp_size, prefix_lens, extend_lens in cases:
                with self.subTest(
                    comm_backend=comm_backend,
                    kv_heads=kv_heads,
                    dcp_size=dcp_size,
                    extend_lens=extend_lens,
                ):
                    self._assert_matches(
                        kv_heads=kv_heads,
                        dcp_size=dcp_size,
                        prefix_lens=prefix_lens,
                        extend_lens=extend_lens,
                        comm_backend=comm_backend,
                    )

    def test_decode(self):
        self._check_cases(
            [
                (4, 2, [36, 0, 89], [1, 1, 1]),
                (2, 4, [36, 1, 89], [1, 1, 1]),
                (2, 4, [1, 0], [1, 1]),
            ],
            decode=True,
            comm_backends=("ag_rs", "a2a"),
        )

    def test_extend(self):
        self._check_cases(
            [
                (4, 2, [29, 0, 64], [7, 5, 3]),
                (2, 4, [29, 3, 64], [7, 5, 3]),
                (1, 2, [29, 64], [7, 3]),
                (4, 2, [30, 3], [1, 1]),
            ],
            decode=False,
        )


@unittest.skipIf(not torch.xpu.is_available(), "Intel XPU not available")
class TestMlaDCPMatchesFullAttention(CustomTestCase):
    KV_LORA = 512
    ROPE = 64
    PAGE_SIZE = 64
    MAX_TOKENS = 256
    DIM = KV_LORA + ROPE

    def _reference(self, q, latent, seq_len):
        scores = (q.float() @ latent[:seq_len].float().T) * self.DIM**-0.5
        return scores.softmax(-1) @ latent[:seq_len, : self.KV_LORA].float()

    def _rank_forward(self, rank, group, *, q, latent, seq_lens, heads):
        from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        group._rank.value = rank
        device, dcp_size, bs = "xpu", group.world_size, len(seq_lens)
        rows_per_req = self.MAX_TOKENS // dcp_size
        kv = torch.zeros(
            bs * rows_per_req + self.PAGE_SIZE,
            1,
            self.DIM,
            device=device,
            dtype=torch.bfloat16,
        )
        for b, n in enumerate(seq_lens):
            mine = latent[b][rank:n:dcp_size]
            kv[b * rows_per_req : b * rows_per_req + len(mine), 0] = mine
        req_to_token = torch.arange(
            bs * self.MAX_TOKENS, dtype=torch.int32, device=device
        ).view(bs, self.MAX_TOKENS)

        backend = SimpleNamespace(
            use_mla=True,
            dcp_size=dcp_size,
            dcp_rank=rank,
            dcp_group=group,
            page_size=self.PAGE_SIZE,
            num_local_heads=heads // dcp_size,
            max_kv_len=self.MAX_TOKENS,
            device=device,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            kv_layers=SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: kv)),
            workspace_decode=torch.empty(0, device=device, dtype=torch.uint8),
            workspace_prefill=torch.empty(0, device=device, dtype=torch.uint8),
            _MLA_DECODE_NUM_KV_SPLITS=XPUAttentionBackend._MLA_DECODE_NUM_KV_SPLITS,
        )
        for name in (
            "_mla_workspace_kwargs",
            "_check_mla_workspace_size",
            "_ensure_mla_decode_workspace",
            "_ensure_mla_prefill_workspace",
        ):
            method = getattr(XPUAttentionBackend, name)
            setattr(backend, name, MethodType(method, backend))
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            req_pool_indices=torch.arange(bs, device=device),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            out_cache_loc=None,
        )
        XPUAttentionBackend._init_forward_metadata_dcp(backend, batch)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            v_head_dim=self.KV_LORA,
            head_dim=self.DIM,
            scaling=self.DIM**-0.5,
        )
        return XPUAttentionBackend._forward_decode_dcp_mla(
            backend, q.flatten(1), None, layer
        )

    def _assert_matches(self, *, dcp_size, seq_lens, heads=8):
        torch.manual_seed(0)
        device, bs = "xpu", len(seq_lens)
        latent = [
            torch.randn(n, self.DIM, device=device, dtype=torch.bfloat16) * 0.1
            for n in seq_lens
        ]
        q = torch.randn(bs, heads, self.DIM, device=device, dtype=torch.bfloat16) * 0.1

        group = _ThreadGroup(dcp_size)
        with ThreadPoolExecutor(dcp_size) as pool:
            futures = [
                pool.submit(
                    self._rank_forward,
                    rank,
                    group,
                    q=q,
                    latent=latent,
                    seq_lens=seq_lens,
                    heads=heads,
                )
                for rank in range(dcp_size)
            ]
            parts = [f.result() for f in futures]

        # The model owns this merge; flash_mla_decode returns a base-2 LSE.
        lses = torch.stack([lse.float() for _, lse in parts])
        global_lse = torch.logsumexp(lses * math.log(2), dim=0) / math.log(2)
        merged = torch.zeros(bs, heads, self.KV_LORA, device=device)
        for out, lse in parts:
            weight = torch.exp2(lse.float() - global_lse)
            weight = torch.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0)
            merged += out.float().view(bs, heads, self.KV_LORA) * weight.unsqueeze(-1)

        expected = torch.stack(
            [self._reference(q[b], latent[b], n) for b, n in enumerate(seq_lens)]
        )
        torch.testing.assert_close(merged, expected, atol=2e-2, rtol=2e-2)

    def test_decode(self):
        for dcp_size, seq_lens in (
            (2, [36, 1, 89]),
            (4, [36, 2, 89]),
            # Shorter than dcp_size: the top ranks own nothing and get no page table.
            (4, [2, 3]),
        ):
            with self.subTest(dcp_size=dcp_size, seq_lens=seq_lens):
                self._assert_matches(dcp_size=dcp_size, seq_lens=seq_lens)

    def test_zero_length_prefix_row_is_neutralized(self):
        from sgl_kernel.flash_attn import flash_attn_varlen_func

        from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend

        torch.manual_seed(0)
        device, heads, head_dim, v_dim = "xpu", 8, 192, 128
        q_lens, k_lens = [3, 5], [0, 7]
        q = torch.randn(8, heads, head_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(7, heads, head_dim, device=device, dtype=torch.bfloat16)
        v = torch.randn(7, heads, v_dim, device=device, dtype=torch.bfloat16)
        out, lse, *_ = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.tensor([0, 3, 8], dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor([0, 0, 7], dtype=torch.int32, device=device),
            max_seqlen_q=max(q_lens),
            max_seqlen_k=max(k_lens),
            softmax_scale=head_dim**-0.5,
            causal=False,
            return_softmax_lse=True,
        )
        batch = SimpleNamespace(
            prefix_chunk_has_zero_kv=[True],
            prefix_chunk_seq_lens=torch.tensor(
                [k_lens], dtype=torch.int32, device=device
            ),
            extend_seq_lens=torch.tensor(q_lens, dtype=torch.int32, device=device),
        )
        out, lse = XPUAttentionBackend._neutralize_empty_prefix_rows(
            out, lse.transpose(0, 1).contiguous(), batch, 0
        )

        self.assertTrue(bool((out[:3] == 0).all()))
        self.assertTrue(bool(torch.isneginf(lse[:3]).all()))
        scores = torch.einsum("qhd,khd->hqk", q[3:].float(), k.float())
        probs = (scores * head_dim**-0.5).softmax(-1)
        torch.testing.assert_close(
            out[3:].float(),
            torch.einsum("hqk,khd->qhd", probs, v.float()),
            atol=2e-2,
            rtol=2e-2,
        )


# kv_lora_rank 512 and qk_rope_head_dim 64, the one MLA shape the XPU sparse kernel takes.
DSA_MODEL_PATH = "yujiepan/glm-moe-dsa-tiny-random"


class TestXPUDCPStartupChecks(CustomTestCase):
    @staticmethod
    def _build(model_path=DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST, **kwargs):
        from sglang.srt.server_args import ServerArgs

        kwargs.setdefault("attention_backend", "intel_xpu")
        kwargs.setdefault("tp_size", 2)
        kwargs.setdefault("dcp_size", 2)
        server_args = ServerArgs(
            model_path=model_path,
            device="xpu",
            mem_fraction_static=0.6,
            trust_remote_code=True,
            **kwargs,
        )
        server_args.resolve_once()
        return server_args

    def _assert_rejected(self, needle, **kwargs):
        with self.assertRaises(ValueError) as cm:
            self._build(**kwargs)
        self.assertIn(needle, str(cm.exception))

    def test_supported_config_is_admitted(self):
        self.assertEqual(self._build().dcp_size, 2)

    def test_triton_backend_rejected(self):
        for backend in ("attention_backend", "decode_attention_backend"):
            with self.subTest(backend=backend):
                self._assert_rejected("intel_xpu", **{backend: "triton"})

    def test_dense_mla_model_admitted(self):
        self.assertEqual(
            self._build(model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST).dcp_size, 2
        )

    def test_mla_arch_without_dcp_path_rejected(self):
        self._assert_rejected("MiniCPM3ForCausalLM", model_path="openbmb/MiniCPM3-4B")

    def test_mla_disabled_chunked_prefix_cache_rejected(self):
        self._assert_rejected(
            "chunked prefix cache",
            model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST,
            disable_chunked_prefix_cache=True,
        )

    def test_mla_speculative_decoding_rejected(self):
        self._assert_rejected(
            "speculative decoding",
            model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST,
            speculative_algorithm="EAGLE",
        )

    def test_dsa_model_admitted_on_intel_xpu_dsa_backends(self):
        from sglang.srt.arg_groups.model_override_base import resolved_view

        view = resolved_view(
            self._build(model_path=DSA_MODEL_PATH, attention_backend=None)
        )
        self.assertEqual(view.attention_backend, "dsa")
        self.assertEqual(
            (view.dsa_prefill_backend, view.dsa_decode_backend),
            ("intel_xpu", "intel_xpu"),
        )

    def test_dsa_quantized_kv_cache_rejected(self):
        self._assert_rejected(
            "bfloat16 KV",
            model_path=DSA_MODEL_PATH,
            attention_backend=None,
            kv_cache_dtype="fp8_e4m3",
        )

    def test_dsa_other_split_backend_rejected(self):
        self._assert_rejected(
            "--dsa-decode-backend intel_xpu",
            model_path=DSA_MODEL_PATH,
            attention_backend=None,
            dsa_decode_backend="triton",
        )

    def test_dsa_graph_capture_rejected(self):
        for phase, backend in (
            ("decode", "full"),
            ("prefill", "full"),
            ("prefill", "breakable"),
        ):
            with self.subTest(phase=phase, backend=backend):
                self._assert_rejected(
                    "needs graph capture off",
                    model_path=DSA_MODEL_PATH,
                    attention_backend=None,
                    **{f"cuda_graph_backend_{phase}": backend},
                )

    def test_dsa_architecture_allowlist(self):
        from sglang.srt.arg_groups.attention_hook import (
            XPU_DCP_DSA_ARCHS,
            _check_xpu_dcp_dsa,
        )

        view = SimpleNamespace(
            dsa_prefill_backend="intel_xpu",
            dsa_decode_backend="intel_xpu",
            kv_cache_dtype="auto",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.DISABLED),
                prefill=PhaseConfig(backend=Backend.DISABLED),
            ),
        )

        def check(arch):
            hf_config = SimpleNamespace(architectures=[arch])
            _check_xpu_dcp_dsa(view, SimpleNamespace(hf_config=hf_config))

        for arch in XPU_DCP_DSA_ARCHS:
            with self.subTest(admitted=arch):
                check(arch)
        # Own attention class, own decoder layer, hybrid layers, sharded index-K.
        for arch in (
            "Dots3NoteForCausalLM",
            "Xing4_0ForCausalLM",
            "Glm5NextForConditionalGeneration",
            "LongcatFlashForCausalLM",
            "GigaChat4ForCausalLM",
            "MistralLarge3ForCausalLM",
            "KimiK31ForConditionalGeneration",
        ):
            with self.subTest(rejected=arch):
                with self.assertRaisesRegex(ValueError, arch):
                    check(arch)
        for architectures in (None, []):
            with self.subTest(architectures=architectures):
                with self.assertRaisesRegex(ValueError, "not supported"):
                    _check_xpu_dcp_dsa(
                        view,
                        SimpleNamespace(
                            hf_config=SimpleNamespace(architectures=architectures)
                        ),
                    )

    def test_unshared_kv_heads_rejected(self):
        self._assert_rejected(
            "DCP group's KV heads", model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        )

    def test_dcp_group_smaller_than_the_tp_group_is_admitted(self):
        """tp == dcp is the only shape the rest of this class exercises.

        A DCP group narrower than the TP group is the interesting one: it is
        what makes the all-gathered query head count below tp_size's worth, and
        MLA admits either width because the latent KV head is replicated on
        every rank.
        """
        for tp_size, dcp_size in ((4, 2), (4, 4)):
            with self.subTest(tp_size=tp_size, dcp_size=dcp_size):
                args = self._build(
                    model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST,
                    tp_size=tp_size,
                    dcp_size=dcp_size,
                )
                self.assertEqual(args.dcp_size, dcp_size)

    def test_dcp_size_that_does_not_divide_tp_size_is_rejected(self):
        # Both directions: dcp wider than tp, and a tp no dcp can tile.
        for tp_size, dcp_size in ((2, 4), (3, 2)):
            with self.subTest(tp_size=tp_size, dcp_size=dcp_size):
                self._assert_rejected(
                    "must divide",
                    model_path=DEFAULT_MLA_MODEL_NAME_FOR_TEST,
                    tp_size=tp_size,
                    dcp_size=dcp_size,
                )

    def test_dsa_model_needs_the_dsa_backend_not_intel_xpu(self):
        """A DSA model is the one case where --attention-backend intel_xpu is wrong.

        The dense path demands intel_xpu, so this asymmetry is easy to trip on:
        a DSA model reaches the XPU kernels through --dsa-*-backend instead, and
        naming intel_xpu directly leaves the sparse path unbuilt.
        """
        for backend in ("intel_xpu", "triton"):
            with self.subTest(attention_backend=backend):
                self._assert_rejected(
                    "needs --attention-backend dsa",
                    model_path=DSA_MODEL_PATH,
                    attention_backend=backend,
                )

    def test_mla_all_gathered_query_heads_over_the_kernel_limit_rejected(self):
        """Checked directly: no real config reaches it through ServerArgs.

        The gather yields heads // attn_tp_size * dcp_size, and dcp_size divides
        tp_size, so a served model cannot exceed its own head count -- 128 for
        DeepSeek-V3, exactly the kernel's ceiling. The guard is what keeps a
        wider group or a smaller attn_tp_size from silently overrunning it.
        """
        from sglang.srt.arg_groups.attention_hook import (
            XPU_MLA_DECODE_MAX_HEADS,
            _check_xpu_dcp_mla,
        )

        view = SimpleNamespace(disable_chunked_prefix_cache=False)

        def check(heads, attn_tp_size, dcp_size):
            model_config = SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
                get_max_num_attention_heads=lambda: heads,
            )
            _check_xpu_dcp_mla(view, model_config, attn_tp_size, dcp_size)

        # Exactly at the ceiling is admitted, one head past it is not.
        check(XPU_MLA_DECODE_MAX_HEADS, 1, 1)
        check(XPU_MLA_DECODE_MAX_HEADS, 2, 2)
        with self.assertRaisesRegex(ValueError, "all-gathered query heads"):
            check(XPU_MLA_DECODE_MAX_HEADS + 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "all-gathered query heads"):
            check(XPU_MLA_DECODE_MAX_HEADS, 1, 2)

    def test_mla_missing_architectures_rejected(self):
        from sglang.srt.arg_groups.attention_hook import _check_xpu_dcp_mla

        view = SimpleNamespace(disable_chunked_prefix_cache=False)
        for architectures in (None, []):
            with self.subTest(architectures=architectures):
                model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=architectures)
                )
                with self.assertRaisesRegex(ValueError, "not supported"):
                    _check_xpu_dcp_mla(view, model_config, 1, 2)

    def test_mha_missing_architectures_rejected(self):
        from sglang.srt.arg_groups.attention_hook import _check_xpu_dcp_mha

        for architectures in (None, []):
            with self.subTest(architectures=architectures):
                model_config = SimpleNamespace(
                    v_head_dim=128,
                    head_dim=128,
                    hf_config=SimpleNamespace(architectures=architectures),
                    get_num_kv_heads=lambda tp, dcp=1: 8 // (tp // dcp),
                )
                with self.assertRaisesRegex(ValueError, "needs each rank to hold"):
                    _check_xpu_dcp_mha(SimpleNamespace(), model_config, 4, 2, 4)


class TestXPUMlaWorkspaceSizing(CustomTestCase):
    def test_local_heads_follow_the_attention_tp_width(self):
        from unittest.mock import patch

        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.layers.attention import xpu_backend

        heads = 16
        runner = SimpleNamespace(
            sliding_window_size=None,
            model_config=SimpleNamespace(
                is_encoder_decoder=False,
                hf_text_config=SimpleNamespace(num_attention_heads=heads),
                attention_arch=AttentionArch.MLA,
                has_attention_sinks=False,
            ),
            device="xpu",
            req_to_token_pool=SimpleNamespace(req_to_token=None, row_width=256),
            token_to_kv_pool=SimpleNamespace(
                layer_router=SimpleNamespace(routes_to=lambda _: False)
            ),
            runner_ids=None,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_dtype_str="auto",
            page_size=64,
            is_hybrid_swa=False,
            is_draft_worker=False,
        )
        spec = SimpleNamespace(
            speculative_eagle_topk=None, speculative_num_draft_tokens=None
        )
        exec_config = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            kernel=SimpleNamespace(enable_xpu_monokernel=False),
        )
        for tp_size, attn_tp_size in ((2, 2), (4, 2), (4, 1)):
            parallel = SimpleNamespace(
                tp_size=tp_size,
                attn_tp_size=attn_tp_size,
                attn_dcp_size=1,
                attn_dcp_rank=0,
            )
            with (
                self.subTest(tp_size=tp_size, attn_tp_size=attn_tp_size),
                patch.object(xpu_backend, "get_parallel", return_value=parallel),
                patch.object(xpu_backend, "get_spec", return_value=spec),
                patch.object(xpu_backend, "get_exec", return_value=exec_config),
            ):
                backend = xpu_backend.XPUAttentionBackend(runner)
                self.assertEqual(backend.num_local_heads, heads // attn_tp_size)


class TestXPUDCPBackendGates(CustomTestCase):
    """The two refusals the backend owns rather than ServerArgs.

    Graph capture is refused because the DCP metadata path is eager-only:
    ``init_forward_metadata`` builds it and returns early, so neither
    ``init_forward_metadata_out_graph`` nor ``init_forward_metadata_in_graph``
    ever builds it. Capturing would therefore record a forward with no DCP
    metadata at all rather than fail loudly, which is why the gate -- not the
    collectives -- is what keeps DCP correct. The collectives the DCP merges need
    capture and replay correctly only from oneccl 2022.1.2 on; with the 2022.1.1
    that torch 2.14.0+xpu pins they come back stale, so this gate must not be
    relaxed on the strength of a capture that appeared to work.
    """

    @staticmethod
    def _fake_backend(kv_cache_dtype=torch.bfloat16, has_swa=False):
        return SimpleNamespace(has_swa=has_swa, kv_cache_dtype=kv_cache_dtype)

    @staticmethod
    def _assert_supported(fake, *, graph_disabled):
        from unittest.mock import patch

        from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend

        with patch(
            "sglang.srt.model_executor.cuda_graph_config.cuda_graph_fully_disabled",
            return_value=graph_disabled,
        ):
            XPUAttentionBackend._assert_dcp_supported(fake)

    def test_graph_capture_enabled_is_refused(self):
        with self.assertRaisesRegex(ValueError, "requires CUDA graph disabled"):
            self._assert_supported(self._fake_backend(), graph_disabled=False)

    def test_graph_capture_disabled_is_admitted(self):
        """So the refusal above is the gate, not an unrelated rejection."""
        self._assert_supported(self._fake_backend(), graph_disabled=True)

    def test_quantized_kv_cache_is_refused(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            with self.subTest(kv_cache_dtype=dtype):
                with self.assertRaisesRegex(ValueError, "quantized KV cache"):
                    self._assert_supported(
                        self._fake_backend(kv_cache_dtype=dtype), graph_disabled=True
                    )

    def test_sliding_window_is_refused(self):
        with self.assertRaisesRegex(ValueError, "sliding-window"):
            self._assert_supported(
                self._fake_backend(has_swa=True), graph_disabled=True
            )


if __name__ == "__main__":
    unittest.main()
