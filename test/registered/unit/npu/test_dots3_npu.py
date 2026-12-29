"""NPU unit tests for Dots3-Note (Ascend A3/A2) adaptation.

Covers:
1. Device guard (`_require_cuda` allows Ascend NPU) and backend dispatch (`ascend`).
2. `forward_dense_kvlora_swa_npu` (page_size=128 & 64, s_q=1 & 4,
   including short/boundary/long/empty sequences) against exact FP32 reference.
3. `AscendDotsSWAMLAAttnBackend` NPU expanded SWA prefill via
   `torch_npu.npu_fused_infer_attention_score` (no-prefix and prefix-cached `q_len < k_len`)
   against exact FP32 reference.
4. `SWAKVPool` composed with `NPUMLATokenToKVPool` (split DSA full pool + combined SWA MLA pool):
   `set_kv_buffer`, `set_mla_kv_buffer`, `get_combined_kv_buffer`, `_transfer_full_attention_id`,
   `get_index_k_buffer`, `set_index_k_buffer`.
5. `DotsMoEVitModel` pyramid MoE selects BF16 `MoESwiGLUFFN` on NPU (no DeepGEMM FP8).
6. `OmniAudioModel` (`WhisperAttention`) NPU varlen FIA (`is_decoder=False` and `True`)
   against `_eager_attention`.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.utils.device import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


def _ref_swa_absorbed(
    q: torch.Tensor,
    k_cache_pages: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scaling: float,
    head_dim_v: int,
    window_size: int,
    page_size: int,
) -> torch.Tensor:
    bs, s_q, num_heads, qk_dim = q.shape
    k_flat = k_cache_pages.reshape(-1, qk_dim).float()
    out = torch.zeros(
        (bs, s_q, num_heads, head_dim_v), dtype=torch.float32, device=q.device
    )
    for b in range(bs):
        cache_len = int(cache_seqlens[b].item())
        if cache_len <= 0:
            continue
        tok_ids = [
            int(block_table[b, t // page_size].item()) * page_size + (t % page_size)
            for t in range(cache_len)
        ]
        kv_b = k_flat[torch.tensor(tok_ids, device=q.device, dtype=torch.long)]
        for qi in range(s_q):
            q_pos = cache_len - s_q + qi
            if q_pos < 0:
                continue
            lo = max(0, q_pos - window_size + 1)
            hi = q_pos + 1
            kv_win = kv_b[lo:hi]
            scores = torch.matmul(q[b, qi].float(), kv_win.t()) * scaling
            probs = torch.softmax(scores, dim=-1)
            out[b, qi] = torch.matmul(probs, kv_win[:, :head_dim_v])
    return out


def _ref_swa_expanded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_lens: list[int],
    kv_lens: list[int],
    scaling: float,
    sliding_window_size: int,
) -> torch.Tensor:
    outs = []
    q_off = 0
    k_off = 0
    for ql, kl in zip(q_lens, kv_lens):
        qb = q[q_off : q_off + ql].float()
        kb = k[k_off : k_off + kl].float()
        vb = v[k_off : k_off + kl].float()
        q_off += ql
        k_off += kl
        # Right-aligned causal SWA (prefix length = kl - ql)
        prefix = kl - ql
        q_pos = torch.arange(ql, device=q.device) + prefix
        k_pos = torch.arange(kl, device=q.device)
        mask = (k_pos[None, :] <= q_pos[:, None]) & (
            k_pos[None, :] >= q_pos[:, None] - sliding_window_size
        )
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scaling
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hqk,khd->qhd", probs, vb)
        outs.append(out_b)
    return torch.cat(outs, dim=0)


@unittest.skipUnless(is_npu(), "Requires Ascend NPU")
class TestDots3NPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        cls.device = torch.device("npu:0")

    def test_device_guard_and_backend_helpers(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.hardware_backend.npu.dots3.model_ops import (
            AscendDotsSWAMLAAttnBackend,
            wrap_swa_backend,
        )
        from sglang.srt.layers.attention.dots_hybrid_backend import (
            DotsSWAMLAAttnBackend,
            wrap_dots_attention_backend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.dots3_common.modeling import (
            Dots3AttentionMLA,
            Dots3AttnForwardMethod,
            _require_cuda,
        )
        from sglang.srt.platforms import current_platform

        _require_cuda()
        self.assertIsNotNone(current_platform.get_dots3_model_ops())

        class CustomNpuBackend(AscendAttnBackend):
            def __init__(self):
                self.token_to_kv_pool = None
                self.req_to_token_pool = None
                self.runner_ids = None
                self.forward_metadata = None

        inner = CustomNpuBackend()
        runner = SimpleNamespace(model_config=SimpleNamespace(is_draft_model=False))
        wrapped = wrap_dots_attention_backend(runner, inner)
        self.assertIsInstance(wrapped, AscendDotsSWAMLAAttnBackend)
        self.assertIsInstance(wrapped, DotsSWAMLAAttnBackend)
        self.assertIs(wrapped.full_attn_backend, inner)
        dummy_fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=None,
            spec_info=None,
            attn_cp_metadata=None,
        )
        self.assertFalse(wrapped.uses_flash_attention(dummy_fb))
        self.assertTrue(wrapped.uses_ascend_attention(dummy_fb))

        class _ProbeMLA(Dots3AttentionMLA):
            def __init__(self, use_swa: bool):
                self.use_swa = use_swa
                self.use_nsa = not use_swa
                self.current_attention_backend = None

        with patch(
            "sglang.srt.models.dots3_common.modeling.get_attn_backend",
            return_value=wrapped,
        ):
            mla_swa = _ProbeMLA(use_swa=True)
            self.assertEqual(
                mla_swa.dispatch_attn_forward_method(dummy_fb),
                Dots3AttnForwardMethod.SWA_MHA,
            )
            self.assertEqual(mla_swa.current_attention_backend, "ascend")

        class UnrelatedAscendNamedBackend:
            pass

        unrelated = UnrelatedAscendNamedBackend()
        self.assertIs(wrap_swa_backend(unrelated), unrelated)

    def test_swa_mla_absorbed_decode_npu(self):
        from sglang.srt.hardware_backend.npu.dots3.model_ops import (
            forward_dense_kvlora_swa_npu,
        )

        torch.manual_seed(42)
        for page_size in (128, 64):
            for s_q in (1, 4):
                with self.subTest(page_size=page_size, s_q=s_q):
                    bs, num_heads = 4, 4
                    kv_lora_rank, qk_rope_dim = 1024, 64
                    qk_dim = kv_lora_rank + qk_rope_dim
                    window_size = 514
                    scaling = 256**-0.5

                    num_pages = 64
                    k_cache = (
                        torch.randn(
                            (num_pages, page_size, 1, qk_dim),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        * 0.2
                    )
                    seqlens = torch.tensor(
                        [17, 514, 1030, 0], dtype=torch.int32, device=self.device
                    )
                    max_pages = (int(seqlens.max().item()) + page_size - 1) // page_size
                    perm = torch.randperm(num_pages - 1, device=self.device) + 1
                    block_table = torch.zeros(
                        (bs, max_pages), dtype=torch.int32, device=self.device
                    )
                    off = 0
                    for b in range(bs):
                        n_p = (int(seqlens[b].item()) + page_size - 1) // page_size
                        if n_p > 0:
                            block_table[b, :n_p] = perm[off : off + n_p]
                            off += n_p

                    q = (
                        torch.randn(
                            (bs, s_q, num_heads, qk_dim),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        * 0.2
                    )
                    layer = SimpleNamespace(tp_k_head_num=1, scaling=scaling)
                    out = forward_dense_kvlora_swa_npu(
                        reshape_q=q,
                        k_cache=k_cache,
                        block_table=block_table,
                        cache_seqlens=seqlens,
                        layer=layer,
                        kv_cache_dim=qk_dim,
                        head_dim_v=kv_lora_rank,
                        window_size=window_size,
                        page_size=page_size,
                    )
                    ref = _ref_swa_absorbed(
                        q,
                        k_cache,
                        block_table,
                        seqlens,
                        scaling,
                        kv_lora_rank,
                        window_size,
                        page_size,
                    )
                    self.assertFalse(torch.isnan(out).any())
                    self.assertTrue((out[3] == 0).all())
                    cos = F.cosine_similarity(
                        out[:3].float().reshape(-1), ref[:3].reshape(-1), dim=0
                    ).item()
                    max_abs = (out[:3].float() - ref[:3]).abs().max().item()
                    self.assertGreater(cos, 0.9999)
                    self.assertLess(max_abs, 2e-2)

    def test_swa_mla_expanded_prefill_npu(self):
        from sglang.srt.hardware_backend.npu.dots3.model_ops import (
            AscendDotsSWAMLAAttnBackend,
            AscendDotsSWAMLAPrefillMetadata,
        )

        torch.manual_seed(7)
        num_heads = 4
        head_dim, v_head_dim = 256, 128
        sw = 513
        scaling = head_dim**-0.5

        class DummyAscend:
            token_to_kv_pool = None
            req_to_token_pool = None
            runner_ids = None
            forward_metadata = None

        backend = AscendDotsSWAMLAAttnBackend(DummyAscend())
        layer = SimpleNamespace(
            tp_q_head_num=num_heads,
            tp_k_head_num=num_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            sliding_window_size=sw,
            scaling=scaling,
        )
        for q_lens, kv_lens in (
            ([32, 600], [32, 600]),
            ([16, 120], [16 + 200, 120 + 513]),
        ):
            with self.subTest(q_lens=q_lens, kv_lens=kv_lens):
                q = (
                    torch.randn(
                        (sum(q_lens), num_heads, head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.2
                )
                k = (
                    torch.randn(
                        (sum(kv_lens), num_heads, head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.2
                )
                v = (
                    torch.randn(
                        (sum(kv_lens), num_heads, v_head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.2
                )
                acc_q = [sum(q_lens[: i + 1]) for i in range(len(q_lens))]
                acc_k = [sum(kv_lens[: i + 1]) for i in range(len(kv_lens))]
                backend._prefill_metadata = AscendDotsSWAMLAPrefillMetadata(
                    kv_indices=torch.empty(0, dtype=torch.int32, device=self.device),
                    cu_seqlens_q=torch.tensor(
                        [0, *acc_q], dtype=torch.int32, device=self.device
                    ),
                    cu_seqlens_k=torch.tensor(
                        [0, *acc_k], dtype=torch.int32, device=self.device
                    ),
                    max_seq_len_q=max(q_lens),
                    max_seq_len_k=max(kv_lens),
                    actual_seq_lengths_q=acc_q,
                    actual_seq_lengths_kv=acc_k,
                )
                out = backend.forward_swa_mla_expanded(q, k, v, layer).view(
                    -1, num_heads, v_head_dim
                )
                ref = _ref_swa_expanded(q, k, v, q_lens, kv_lens, scaling, sw)
                cos = F.cosine_similarity(
                    out.float().reshape(-1), ref.reshape(-1), dim=0
                ).item()
                self.assertGreater(cos, 0.9999)

    def test_hybrid_npu_swa_kv_pool(self):
        from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.runtime_context import get_parallel

        with get_parallel().override(
            attn_dcp_size=1, attn_dcp_rank=0, attn_tp_size=1, attn_tp_rank=0
        ):
            pool = SWAKVPool(
                size=256,
                size_swa=256,
                page_size=128,
                dtype=torch.bfloat16,
                head_num=0,
                head_dim=0,
                swa_attention_layer_ids=[2, 3],
                full_attention_layer_ids=[0, 1],
                device="npu",
                full_kv_pool_class=NPUMLATokenToKVPool,
                swa_kv_pool_class=NPUMLATokenToKVPool,
                full_kv_pool_kwargs=dict(
                    page_size=128,
                    device="npu",
                    enable_memory_saver=False,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    index_head_dim=128,
                    index_size=256,
                    use_combined_kv_buffer=False,
                ),
                swa_kv_pool_kwargs=dict(
                    page_size=128,
                    device="npu",
                    enable_memory_saver=False,
                    kv_lora_rank=1024,
                    qk_rope_head_dim=64,
                    index_head_dim=None,
                    use_combined_kv_buffer=True,
                ),
            )
            self.assertTrue(pool.is_mla())
            self.assertEqual(pool.index_head_dim, 128)
            self.assertEqual(pool._transfer_full_attention_id(1), 1)
            loc_full = torch.tensor([1, 2, 3], dtype=torch.int64, device=self.device)
            loc_swa = torch.tensor([5, 6, 7], dtype=torch.int64, device=self.device)
            wloc = KVWriteLoc(
                loc=loc_full, window_locs={SWAKVPool.WINDOW_SUB_POOL: loc_swa}
            )

            latent = torch.randn((3, 1, 1088), dtype=torch.bfloat16, device=self.device)
            pool.set_kv_buffer(SimpleNamespace(layer_id=2), wloc, latent, None)
            self.assertTrue(
                torch.equal(
                    pool.get_combined_kv_buffer(2).view(-1, 1, 1088)[loc_swa], latent
                )
            )

            k_nope = torch.randn((3, 1, 512), dtype=torch.bfloat16, device=self.device)
            k_pe = torch.randn((3, 1, 64), dtype=torch.bfloat16, device=self.device)
            pool.set_mla_kv_buffer(SimpleNamespace(layer_id=1), wloc, k_nope, k_pe)
            kb, vb = pool.get_kv_buffer(1)
            self.assertTrue(torch.equal(kb.view(-1, 1, 512)[loc_full], k_nope))
            self.assertTrue(torch.equal(vb.view(-1, 1, 64)[loc_full], k_pe))

            idx_k = torch.randn((3, 1, 128), dtype=torch.bfloat16, device=self.device)
            pool.set_index_k_buffer(1, loc_full, idx_k)
            self.assertTrue(
                torch.equal(
                    pool.get_index_k_buffer(1).view(-1, 1, 128)[loc_full], idx_k
                )
            )

        from sglang.srt.mem_cache.kv_cache_configurator.configurator import (
            _validate_ascend_hybrid_mla_swa_kv_cache_dtype,
        )

        for ok_dtype, ok_name in (
            (torch.bfloat16, "bf16"),
            (torch.float16, "fp16"),
        ):
            with self.subTest(kv_cache_dtype=ok_name):
                _validate_ascend_hybrid_mla_swa_kv_cache_dtype(ok_dtype, ok_name)

        for bad_dtype, bad_name in (
            (torch.int8, "int8"),
            (torch.float8_e4m3fn, "fp8_e4m3"),
        ):
            with self.subTest(kv_cache_dtype=bad_name):
                with self.assertRaises(ValueError):
                    _validate_ascend_hybrid_mla_swa_kv_cache_dtype(bad_dtype, bad_name)

    def test_vision_bf16_moe_and_audio_varlen_fia(self):
        from sglang.srt.models.dots3_common.dots_omni_audio import WhisperAttention
        from sglang.srt.models.dots3_common.dots_omni_vision import (
            DotsMoEVitConfig,
            MoESwiGLUFFN,
            MoEVisionBlock,
        )

        vit_cfg = DotsMoEVitConfig(
            embed_dim=256,
            num_attention_heads=4,
            intermediate_size=512,
            moe_intermediate_size=128,
            num_hidden_layers=2,
            pyramid_num_routed=[0, 4],
            enable_fp8_moe=True,
        )
        with patch(
            "sglang.srt.models.dots3_common.dots_omni_vision.VisionAttention",
            lambda cfg: torch.nn.Identity(),
        ):
            blk = MoEVisionBlock(vit_cfg, layer_number=1)
        self.assertIsInstance(blk.mlp, MoESwiGLUFFN)
        blk = blk.to(device=self.device, dtype=torch.bfloat16)
        x = torch.randn((16, 256), dtype=torch.bfloat16, device=self.device)
        y = blk.mlp(x)
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(torch.isnan(y).any())

        for is_decoder in (False, True):
            with self.subTest(is_decoder=is_decoder):
                attn = WhisperAttention(
                    embed_dim=1280, num_heads=20, bias=True, is_decoder=is_decoder
                ).to(device=self.device, dtype=torch.bfloat16)
                lens = [37, 85]
                xs = [
                    torch.randn((1, L, 1280), dtype=torch.bfloat16, device=self.device)
                    * 0.2
                    for L in lens
                ]
                ref = torch.cat(
                    [attn.forward_flash_attn(t)[0].squeeze(0) for t in xs], dim=0
                )
                cu = torch.tensor(
                    [0, lens[0], sum(lens)], dtype=torch.int32, device=self.device
                )
                out, _ = attn.forward_flash_attn(
                    torch.cat([t.squeeze(0) for t in xs], dim=0),
                    cu_seqlens_q=cu,
                    cu_seqlens_kv=cu,
                    max_seqlen_q=max(lens),
                    max_seqlen_kv=max(lens),
                )
                cos = F.cosine_similarity(
                    out.float().reshape(-1), ref.float().reshape(-1), dim=0
                ).item()
                self.assertGreater(cos, 0.9999)

    def test_nextn_post_load_weights_draft_wrap_and_moe_sigmoid_topk(self):
        from sglang.srt.configs.dots3 import Dots3Config
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.hardware_backend.npu.dots3.model_ops import (
            AscendDotsSWAMLAAttnBackend,
        )
        from sglang.srt.layers.attention.dots_hybrid_backend import (
            wrap_dots_draft_decode_backend,
        )
        from sglang.srt.models.dots3_common.modeling import (
            Dots3LanguageModelForCausalLM,
            Dots3MoE,
        )
        from sglang.srt.models.dots3_common.nextn import Dots3NoteForCausalLMNextN

        # 1. Dots3NoteForCausalLMNextN must override post_load_weights with is_nextn=True
        class _ProbeNextN(Dots3NoteForCausalLMNextN):
            def __init__(self):
                pass

        calls = []
        with patch.object(
            Dots3LanguageModelForCausalLM,
            "post_load_weights",
            lambda self, is_nextn=False, weight_names=None: calls.append(
                (is_nextn, weight_names)
            ),
        ):
            _ProbeNextN().post_load_weights()
        self.assertEqual(calls, [(True, None)])

        # 2. wrap_dots_draft_decode_backend must propagate speculative_num_steps & topk on NPU
        class _FakeAscendBackend(AscendAttnBackend):
            def __init__(self, step_id):
                self.speculative_step_id = step_id
                self.token_to_kv_pool = None
                self.req_to_token_pool = None
                self.runner_ids = None

        container = SimpleNamespace(
            speculative_num_steps=3,
            topk=1,
            attn_backends=[_FakeAscendBackend(i) for i in range(3)],
        )
        wrapped = wrap_dots_draft_decode_backend(container)
        self.assertEqual(len(wrapped.attn_backends), 3)
        for child in wrapped.attn_backends:
            self.assertIsInstance(child, AscendDotsSWAMLAAttnBackend)
            self.assertEqual(getattr(child.backend, "speculative_num_steps", None), 3)
            self.assertEqual(getattr(child.backend, "topk", None), 1)

        # 3. Dots3MoE.__init__ must propagate scoring_func=config.scoring_func
        #    and NPU sigmoid topk must match the FP32 reference.
        from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu
        from sglang.srt.layers.moe.topk import TopKConfig
        from sglang.srt.runtime_context import get_context, get_parallel

        class _FakeExperts(torch.nn.Module):
            should_fuse_routed_scaling_factor_in_topk = False
            runner_backend = None

            def __init__(self, **kwargs):
                super().__init__()

        moe_cfg = Dots3Config(
            hidden_size=64,
            moe_intermediate_size=128,
            n_routed_experts=16,
            num_experts_per_tok=4,
            n_shared_experts=None,
            scoring_func="sigmoid",
        )
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_size=1),
            patch(
                "sglang.srt.models.dots3_common.modeling.get_moe_impl_class",
                return_value=_FakeExperts,
            ),
        ):
            moe = Dots3MoE(moe_cfg, layer_id=1)
        self.assertEqual(moe.topk.topk_config.scoring_func, "sigmoid")

        torch.manual_seed(42)
        T, E, K = 16, 256, 8
        hidden = torch.randn((T, 64), dtype=torch.bfloat16, device=self.device)
        gating = torch.randn((T, E), dtype=torch.float32, device=self.device) * 0.5
        bias = (
            torch.linspace(24.22, 24.97, E, dtype=torch.float32, device=self.device)
            + torch.randn(E, dtype=torch.float32, device=self.device) * 0.05
        )
        topk_cfg = TopKConfig(
            top_k=K,
            renormalize=True,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            correction_bias=bias,
            scoring_func="sigmoid",
            routed_scaling_factor=1.0,
        )
        npu_out = fused_topk_npu(hidden, gating, topk_cfg)

        # FP32 reference sigmoid + correction_bias + renormalize
        scores = torch.sigmoid(gating.float())
        scores_for_choice = scores + bias.unsqueeze(0)
        _, ref_ids = torch.topk(scores_for_choice, k=K, dim=-1, sorted=True)
        ref_w = scores.gather(1, ref_ids)
        ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)

        id_match = (npu_out.topk_ids.to(torch.int64) == ref_ids).float().mean().item()
        w_cos = F.cosine_similarity(
            npu_out.topk_weights.float().reshape(-1), ref_w.float().reshape(-1), dim=0
        ).item()
        self.assertEqual(id_match, 1.0)
        self.assertGreater(w_cos, 0.9999)


if __name__ == "__main__":
    unittest.main()
