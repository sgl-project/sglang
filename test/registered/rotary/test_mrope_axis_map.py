import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.rotary_embedding.mrope import (
    Ernie4_5_VLRotaryEmbedding,
    MRotaryEmbedding,
    apply_interleaved_rope,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def build_mrope(
    mrope_section: list[int],
    rotary_dim: int,
    interleaved: bool = False,
    glm: bool = False,
) -> MRotaryEmbedding:
    return MRotaryEmbedding(
        head_size=rotary_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=64,
        base=10000,
        is_neox_style=True,
        dtype=torch.float32,
        mrope_section=mrope_section,
        mrope_interleaved=interleaved,
        mrope_interleaved_glm=glm,
    )


def select_by_axis(table: torch.Tensor, axis_map: torch.Tensor) -> torch.Tensor:
    """Take every lane from the axis the map names, the way the kernel does."""
    lanes = torch.arange(table.shape[2])
    return table[axis_map, :, lanes].T


class TestMRopeAxisMap(CustomTestCase):
    def setUp(self):
        cpu_patch = patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        cpu_patch.start()
        self.addCleanup(cpu_patch.stop)
        self.addCleanup(reset_context)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)

    def test_interleaved_matches_apply_interleaved_rope(self):
        # Under [1, 1, 30] the reference places only 10 of the 30 lanes it was asked
        # for, so this pins that the map reproduces that loss.
        for section, rotary_dim in (
            ([24, 20, 20], 128),
            ([11, 11, 10], 64),
            ([1, 1, 30], 64),
        ):
            with self.subTest(section=section):
                rope = build_mrope(section, rotary_dim, interleaved=True)
                table = torch.randn(3, 7, rotary_dim // 2)
                torch.testing.assert_close(
                    select_by_axis(table, rope.axis_map),
                    apply_interleaved_rope(table, section),
                    atol=0,
                    rtol=0,
                )

    def test_contiguous_matches_section_split(self):
        section, rotary_dim = [24, 20, 20], 128
        rope = build_mrope(section, rotary_dim)
        table = torch.randn(3, 7, rotary_dim // 2)
        torch.testing.assert_close(
            select_by_axis(table, rope.axis_map),
            torch.cat(
                [m[i] for i, m in enumerate(table.split(section, dim=-1))], dim=-1
            ),
            atol=0,
            rtol=0,
        )

    def test_glm_native_and_position_cache(self):
        """GLM reassigns exhausted axes only when interleaving is enabled."""
        positions = torch.tensor([[0, 1], [2, 3], [4, 5]])
        q, k = torch.randn(2, 16), torch.randn(2, 8)
        for interleaved, axes in ((True, [0, 1, 2, 1]), (False, [0, 1, 1, 2])):
            with self.subTest(interleaved=interleaved):
                rope = build_mrope([1, 2, 1], 8, interleaved=interleaved, glm=True)
                cos, sin = rope.cos_sin_cache[positions].chunk(2, dim=-1)
                axis_map = torch.tensor(axes)
                cos = select_by_axis(cos, axis_map)
                sin = select_by_axis(sin, axis_map)

                got_q, got_k = rope.forward_native(positions, q, k)
                for x, got in ((q, got_q), (k, got_k)):
                    want = apply_rotary_emb(x.view(2, -1, 8), cos, sin, True)
                    torch.testing.assert_close(got, want.reshape_as(x), atol=0, rtol=0)

                rope.get_cos_sin_with_position(positions)
                for x, got in ((cos, rope.position_cos), (sin, rope.position_sin)):
                    want = x.repeat(1, 2).view(2, 1, 1, 8)
                    torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_cos_sin_rows_selects_each_lane_by_axis(self):
        for s, d, ilv, glm in (
            ([8, 12, 12], 64, True, True),
            ([24, 20, 20], 128, False, False),
        ):
            r, p = build_mrope(s, d, ilv, glm), torch.randint(0, 64, (3, 9))
            c, sn = r.cos_sin_cache[p].chunk(2, dim=-1)
            w = torch.cat(
                (select_by_axis(c, r.axis_map), select_by_axis(sn, r.axis_map)), -1
            )
            torch.testing.assert_close(r.cos_sin_rows(p), w, atol=0, rtol=0)

    def test_ernie_text_positions_match_native(self):
        """Ernie RoPE rotates 1-D (text-only) positions the way forward_native does on
        every platform; the CUDA dispatch must not raise."""
        head_size = 64
        ernie = Ernie4_5_VLRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=64,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[8, 8, 16],
        )
        # The rotation does not need the compiled wrapper.
        ernie._apply_rotary_emb_wrapped = apply_rotary_emb
        positions = torch.arange(5)
        query, key = torch.randn(5, 2 * head_size), torch.randn(5, head_size)
        want_query, want_key = ernie.forward_native(positions, query, key)

        got_query, got_key = ernie(positions, query.clone(), key.clone())

        torch.testing.assert_close(got_query, want_query, atol=0, rtol=0)
        torch.testing.assert_close(got_key, want_key, atol=0, rtol=0)
        self.assertFalse(torch.equal(got_query, query))

    def test_mrope_extend_shift_and_wrapper_gates(self):
        from sglang.srt.layers.attention import cutedsl_mla_backend as cmla
        from sglang.srt.layers.rotary_embedding import mrope as mrope_mod
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.layers.rotary_embedding.mrope import is_mrope_rotary_emb
        from sglang.srt.models import hunyuan_v4_flash_dfly as dfly_mod
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla,
        )
        from sglang.srt.models.hunyuan_v4_flash import _FlashMRotaryEmbedding

        pr = torch.tensor([[0, 1, 1, 1, 2], [0, 7, 8, 9, 10], [0, 3, 4, 5, 6]])
        mm = SimpleNamespace(
            mrope_positions=pr, mrope_position_delta_repeated_cache=None
        )
        batch = SimpleNamespace(
            multimodal_inputs=[mm], extend_lens=[4], prefix_lens=[0]
        )
        batch.dllm_config, batch.reqs = (
            None,
            [SimpleNamespace(session=None, eviction_request=None)],
        )
        ebag = SimpleNamespace(deterministic=SimpleNamespace(rl_on_policy_target=None))
        with patch(
            "sglang.srt.model_executor.forward_batch_info.get_exec", lambda: ebag
        ):
            for sh in (0, 1):
                got = ForwardBatch.extend_mrope_positions_cpu(
                    batch, torch.tensor([4]), token_shift=sh
                )
                self.assertTrue(torch.equal(got, pr[:, sh : sh + 4]))

        plain = RotaryEmbedding(64, 64, 64, 10000, True, torch.bfloat16)
        plain.forward = plain.forward_native
        mrope = build_mrope([8, 12, 12], 64)
        wrapped = _FlashMRotaryEmbedding(plain, mrope)
        self.assertEqual(
            [is_mrope_rotary_emb(x) for x in (plain, mrope, wrapped)],
            [False, True, True],
        )

        SCls = type(
            "_S",
            (forward_mla.DeepseekMLAForwardMixin,),
            {"current_attention_backend": "trtllm_mla"},
        )
        mk_mla = lambda r: (s := SCls(), setattr(s, "rotary_emb", r), s)[2]
        fmode = SimpleNamespace(
            is_decode_or_idle=lambda: True, is_target_verify=lambda: False
        )
        fb = SimpleNamespace(
            forward_mode=fmode,
            out_cache_loc=torch.arange(2),
            out_cache_loc_is_physical=True,
        )
        with patch.object(
            forward_mla,
            "get_attn_backend",
            return_value=SimpleNamespace(data_type=torch.float8_e4m3fn),
        ):
            self.assertTrue(mk_mla(plain)._fuse_rope_for_trtllm_mla(fb))
            self.assertFalse(mk_mla(wrapped)._fuse_rope_for_trtllm_mla(fb))

        seen = {}
        fquant = lambda **kw: (
            seen.update(kw)
            or cmla.CuteDslMLAPrefillBackend._fused_rope_fp8_quantize(**kw)
        )
        bk = SimpleNamespace(
            _fused_rope_fp8_quantize=fquant,
            kv_layers=SimpleNamespace(
                layer=lambda _: SimpleNamespace(store_mla=lambda *_: None)
            ),
        )
        layer = SimpleNamespace(
            kv_b_proj=lambda _: (torch.zeros(2, 64, dtype=torch.bfloat16),),
            num_local_heads=2,
        )
        layer.qk_nope_head_dim, layer.qk_rope_head_dim, layer.v_head_dim = 16, 64, 16
        layer.rotary_emb, layer.attn_mha = wrapped, SimpleNamespace(layer_id=0)
        bf = lambda *sh: torch.randn(*sh, dtype=torch.bfloat16)
        pkw = dict(q=bf(2, 2, 80), q_pe=bf(2, 2, 64), kv_a=bf(2, 32), k_pe=bf(2, 1, 64))
        pkw.update(positions=torch.tensor([1, 2]), layer=layer, forward_batch=fb)
        with (
            patch.object(
                cmla,
                "fp8_quantize",
                side_effect=lambda x, **_: x.to(torch.float8_e4m3fn),
            ),
            patch.object(cmla, "is_arch_support_pdl", return_value=False),
        ):
            cmla.CuteDslMLAPrefillBackend.prepare_prefill_qkv(bk, **pkw)
        self.assertIsNone(seen["cos_sin_cache"])

        q_pe, k_pe = (
            torch.randn(3, 2, 80)[..., 16:],
            torch.randn(3, 96)[..., 32:].unsqueeze(1),
        )
        pos_s, t_seen = torch.arange(18).view(3, 6)[:, ::2], {}
        tfn = lambda qa, ka, _c, pa, *_: t_seen.update(
            s=(qa.shape, ka.shape), st=(qa.stride(-1), ka.stride(-1), pa.stride(-1))
        )
        with patch.object(mrope_mod, "triton_mrope_fused", side_effect=tfn):
            qo, ko = mrope.forward_triton(pos_s, q_pe, k_pe)
            self.assertEqual((qo.shape, ko.shape), (q_pe.shape, k_pe.shape))
            self.assertEqual(t_seen, {"s": ((3, 128), (3, 64)), "st": (1, 1, 1)})
            mrope.forward_triton(torch.tensor([0, 1, 2]), q_pe, k_pe)
            qe = torch.empty(0, 2, 64)
            self.assertEqual(
                mrope.forward_triton(torch.empty(0, dtype=torch.int64), qe, qe)[
                    0
                ].shape,
                qe.shape,
            )
        with self.assertRaises(ValueError):
            mrope.forward_triton(torch.zeros(2, 3, dtype=torch.int64), q_pe, k_pe)

        got_s, sentinel, id_fn = [], object(), lambda *_, **__: torch.nn.Identity()
        afn = lambda *_, rope_store=None, **__: (
            got_s.append(rope_store) or torch.nn.Identity()
        )
        with (
            patch.object(dfly_mod, "HYV4FlashAttention", side_effect=afn),
            patch.object(dfly_mod.HYV4FlashDFlyLayer, "_init_norms", lambda *_: None),
            patch.multiple(
                dfly_mod,
                RMSNorm=id_fn,
                HYV4FlashDFlyFusion=id_fn,
                HYV4FlashDFlyHiddenCorrection=id_fn,
            ),
        ):
            cfg = SimpleNamespace(hidden_size=16, hidden_act="silu", rms_norm_eps=1e-6)
            dfly_mod.HYV4FlashDFly(
                cfg, SimpleNamespace(target_kv_layers=(0, 2)), rope_store=sentinel
            )
        self.assertEqual(got_s, [sentinel, sentinel])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
