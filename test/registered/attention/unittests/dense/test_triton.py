import dataclasses
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import verify_splitkv
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
    make_dense_cases,
    run_dense_attention_case,
    run_dense_pool_layout_case,
)
from sglang.test.kits.attention_unittest.pool_layouts import POOL_LAYOUTS
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_dense_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_extend_runner import (
    run_dense_draft_extend_v2_cuda_graph_case,
    run_dense_eagle_draft_extend_v2_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (
    run_dense_eagle_draft_cuda_graph_runner_case,
    run_dense_frozen_kv_mtp_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_dense_spec_verify_case,
    run_dense_spec_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=37, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=25, suite="base-b-test-1-gpu-large-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTritonDenseAttentionBackendCorrectness(CustomTestCase):
    CASES = make_dense_cases("triton")
    CUDA_GRAPH_CASES = (
        DenseAttentionCase(
            name="runner_cuda_graph_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
        DenseAttentionCase(
            name="runner_cuda_graph_gqa_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
        DenseAttentionCase(
            name="runner_cuda_graph_mqa_decode_bsz1",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=1,
            page_size=16,
            prefix_lens=(7,),
        ),
    )
    SPLIT_OP_CASES = (
        (
            DenseAttentionCase(
                name="runner_split_op_mha_extend_ragged_page_boundary",
                backend="triton",
                forward_mode=ForwardMode.EXTEND,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(0, 8, 16),
                extend_lens=(15, 8, 1),
            ),
            32,
        ),
        (
            DenseAttentionCase(
                name="runner_split_op_gqa_extend_cross_page_boundary",
                backend="triton",
                forward_mode=ForwardMode.EXTEND,
                num_heads=4,
                num_kv_heads=2,
                page_size=16,
                prefix_lens=(15,),
                extend_lens=(2,),
            ),
            4,
        ),
    )
    SPEC_VERIFY_CASES = (
        (
            DenseAttentionCase(
                name="runner_eagle_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "eagle",
        ),
        (
            DenseAttentionCase(
                name="runner_eagle_verify_tree",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(5, 6),
                extend_lens=(3, 3),
            ),
            2,
            "eagle",
        ),
        (
            DenseAttentionCase(
                name="runner_frozen_kv_mtp_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "frozen_kv_mtp",
        ),
        (
            DenseAttentionCase(
                name="runner_dflash_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "dflash",
        ),
        (
            DenseAttentionCase(
                name="runner_ngram_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "ngram",
        ),
    )
    SPEC_VERIFY_CUDA_GRAPH_CASES = (
        (
            DenseAttentionCase(
                name="runner_cuda_graph_eagle_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "eagle",
        ),
        (
            DenseAttentionCase(
                name="runner_cuda_graph_eagle_verify_tree",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            2,
            "eagle",
        ),
        (
            DenseAttentionCase(
                name="runner_cuda_graph_frozen_kv_mtp_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "frozen_kv_mtp",
        ),
        (
            DenseAttentionCase(
                name="runner_cuda_graph_dflash_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "dflash",
        ),
        (
            DenseAttentionCase(
                name="runner_cuda_graph_ngram_verify_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            "ngram",
        ),
    )
    DRAFT_EXTEND_V2_CUDA_GRAPH_CASES = (
        DenseAttentionCase(
            name="runner_cuda_graph_eagle_draft_extend_v2_fixed_tokens",
            backend="triton",
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(4, 7),
            extend_lens=(3, 3),
        ),
    )
    EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES = (
        DenseAttentionCase(
            name="runner_eagle_draft_extend_v2_cuda_graph_runner_fixed_tokens",
            backend="triton",
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(4, 7),
            extend_lens=(3, 3),
        ),
    )
    EAGLE_DRAFT_RUNNER_CASES = (
        (
            DenseAttentionCase(
                name="runner_eagle_draft_decode_cuda_graph_chain",
                backend="triton",
                forward_mode=ForwardMode.DECODE,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
        (
            DenseAttentionCase(
                name="runner_eagle_draft_decode_cuda_graph_tree",
                backend="triton",
                forward_mode=ForwardMode.DECODE,
                num_heads=4,
                num_kv_heads=4,
                page_size=1,
                prefix_lens=(4, 7),
            ),
            2,
            4,
        ),
    )
    FROZEN_KV_MTP_RUNNER_CASES = (
        DenseAttentionCase(
            name="runner_frozen_kv_mtp_decode_cuda_graph",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(4, 7),
        ),
    )

    def test_projected_dense_attention_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_attention_case(self, case)

    # Layout-robustness: re-run a representative extend + decode under
    # non-tidy `(req_to_token, out_cache_loc)` mappings. The fixture's
    # default contiguous layout uses
    # `_token_loc(req_idx, pos) = page_size + req_idx * max_ctx + pos`,
    # which is affine in `pos` — it hides any backend bug that assumes
    # `out_cache_loc` is monotonic within a request, or that a request's
    # pages occupy a contiguous physical range. Production allocators
    # routinely produce non-tidy `out_cache_loc` after fragmentation,
    # so these layouts catch a class of metadata-derivation bugs the
    # default layout doesn't exercise. The reference doesn't change —
    # it computes attention from projected Q/K/V directly without
    # reading the cache.
    LAYOUT_ROBUSTNESS_CASES = (
        DenseAttentionCase(
            name="layout_extend_two_request_ragged",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=12,
            num_kv_heads=12,
            page_size=16,
            prefix_lens=(8, 16),
            extend_lens=(8, 16),
        ),
        DenseAttentionCase(
            name="layout_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=12,
            num_kv_heads=12,
            page_size=16,
            prefix_lens=(15, 16, 17),
        ),
    )

    def test_layout_robustness_cases(self):
        for case in self.LAYOUT_ROBUSTNESS_CASES:
            # shuffled_pages is the default for all tests now, so it's
            # already covered by `test_projected_dense_attention_cases`.
            # The opt-in matrix here exercises the more aggressive
            # interleaved_pages + non_monotonic_extend layouts.
            for layout in (
                "interleaved_pages",
                "non_monotonic_extend",
            ):
                if layout == "non_monotonic_extend" and case.forward_mode.is_decode():
                    # decode has no extend tokens to scatter
                    continue
                with self.subTest(case=case.name, layout=layout):
                    run_dense_attention_case(self, case, loc_layout=layout)

    # The pool-layout axis: K and V rows placed as unified memory places them
    # (`pool_layouts`). Turns red when a Triton read, write or row gather takes
    # the flat accessor of a layout that has none, or misaddresses its pages.
    POOL_LAYOUT_CASES = (
        DenseAttentionCase(
            name="pool_layout_extend_page_size_1",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=1,
            prefix_lens=(2, 4),
            extend_lens=(3, 1),
        ),
        DenseAttentionCase(
            name="pool_layout_extend_ragged_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(0, 8, 16),
            extend_lens=(15, 8, 1),
        ),
        DenseAttentionCase(
            name="pool_layout_extend_page32_cross_boundary",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=1,
            page_size=32,
            prefix_lens=(31,),
            extend_lens=(2,),
        ),
        DenseAttentionCase(
            name="pool_layout_extend_sliding_window",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(3, 4, 5),
            extend_lens=(2, 2, 2),
            sliding_window_size=4,
        ),
        DenseAttentionCase(
            name="pool_layout_deterministic_extend",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(15, 17),
            extend_lens=(2, 16),
            deterministic=True,
        ),
        DenseAttentionCase(
            name="pool_layout_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
        DenseAttentionCase(
            name="pool_layout_gqa_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
    )

    def test_pool_layouts(self):
        for case in self.POOL_LAYOUT_CASES:
            with self.subTest(case=case.name):
                run_dense_pool_layout_case(self, case)

    @unittest.skipIf(is_hip(), "the CUDA fused RoPE store")
    def test_rope_store_on_a_head_major_pool_lands_on_the_token_row(self):
        """Regression: the CUDA fused RoPE store took a static HND pool's
        [pages, heads, page_size, dim] buffer as one row per page, while its
        write ids are token slots."""
        heads, head_dim, page_size = 2, 64, 4
        case = DenseAttentionCase(
            name="hnd_rope_store",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=2 * heads,
            num_kv_heads=heads,
            page_size=page_size,
            prefix_lens=(2,),
            extend_lens=(1,),
            pool_layout="hnd",
        )
        # The fused store serves bf16 pools and the JIT RoPE head sizes only.
        fixture = build_dense_attention_fixture(
            self,
            case,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            loc_layout="contiguous",
        )
        batch = fixture.forward_batch
        # The new token is row 2 of page 1, the page after the padding page.
        self.assertEqual(batch.out_cache_loc.tolist(), [page_size + 2])
        rows = fixture.runner.token_to_kv_pool.layer_router.layer(0).kv_rows()
        # Every (page, head) of K and of V holds its own sentinel, exact in bf16.
        for sign, buffer in zip((1, -1), rows):
            pages = buffer.shape[0]
            sentinels = sign * torch.arange(1, pages * heads + 1, device="cuda")
            buffer.copy_(sentinels.view(pages, 1, heads, 1).expand(buffer.shape))
        expected = [buffer.clone() for buffer in rows]

        rope = RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=head_dim,
            max_position_embeddings=64,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        ).to("cuda")
        layer = RadixAttention(
            num_heads=case.num_heads,
            head_dim=head_dim,
            scaling=head_dim**-0.5,
            num_kv_heads=heads,
            layer_id=0,
            rotary_emb=rope,
        )
        q, k, v = (
            torch.randn(1, n * head_dim, dtype=torch.bfloat16, device="cuda")
            for n in (case.num_heads, heads, heads)
        )
        _, rotated_k = rope(batch.positions, q.clone(), k.clone())
        expected[0][1, 2] = rotated_k.view(heads, head_dim)
        expected[1][1, 2] = v.view(heads, head_dim)
        with (
            torch.no_grad(),
            forward_context(ForwardContext(attn_backend=fixture.backend)),
        ):
            fixture.backend.init_forward_metadata(batch)
            layer(q, k, v, batch, positions=batch.positions)
        for name, got, want in zip("KV", rows, expected):
            self.assertTrue(torch.equal(got, want), name)

    def test_pool_layouts_cuda_graph_decode(self):
        for case in self.CUDA_GRAPH_CASES[:2]:
            for layout in POOL_LAYOUTS[1:]:
                with self.subTest(case=case.name, layout=layout):
                    run_dense_cuda_graph_decode_case(
                        self, dataclasses.replace(case, pool_layout=layout)
                    )

    @unittest.skipIf(
        is_hip(),
        "split-op extend runner exercises the piecewise-CUDA-graph path "
        "(TcPiecewiseForwardContext.num_tokens), which is not wired on ROCm.",
    )
    def test_pool_layouts_split_op_extend(self):
        case, static_num_tokens = self.SPLIT_OP_CASES[0]
        for layout in POOL_LAYOUTS[1:]:
            with self.subTest(case=case.name, layout=layout):
                run_dense_split_op_extend_case(
                    self,
                    dataclasses.replace(case, pool_layout=layout),
                    breakable=False,
                    static_num_tokens=static_num_tokens,
                )

    @unittest.skipUnless(
        torch.version.cuda or is_gfx95_supported(),
        "the backend verifies with split-KV at topk 1 on CUDA and gfx95 only",
    )
    def test_pool_layouts_split_kv_verify(self):
        """A topk-1 target verify reads every layout's prefix rows through the
        split-KV verify kernel, without falling back to the extend kernel."""
        case = DenseAttentionCase(
            name="pool_layout_split_kv_verify",
            backend="triton",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(14, 31),
            extend_lens=(3, 3),
            speculative_eagle_topk=1,
        )
        served = []
        verify = verify_splitkv.verify_splitkv_fwd

        def recording_verify(*args, **kwargs):
            served.append(verify(*args, **kwargs))
            return served[-1]

        outputs = {}
        for layout in POOL_LAYOUTS:
            served.clear()
            # The backend binds the kernel entry when it is constructed.
            with patch.object(verify_splitkv, "verify_splitkv_fwd", recording_verify):
                outputs[layout] = run_dense_spec_verify_case(
                    self, dataclasses.replace(case, pool_layout=layout), topk=1
                )
            self.assertTrue(served and all(served), f"{layout}: {served}")
        for layout in POOL_LAYOUTS[1:]:
            self.assertTrue(
                torch.equal(outputs[layout], outputs["flat"]),
                f"the {layout} pool's verify output differs from the flat pool's",
            )

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_cuda_graph_decode_case(self, case)

    @unittest.skipIf(
        is_hip(),
        "split-op extend runner exercises the piecewise-CUDA-graph path "
        "(TcPiecewiseForwardContext.num_tokens), which is not wired on ROCm.",
    )
    def test_runner_mode_split_op_extend_cases(self):
        for case, static_num_tokens in self.SPLIT_OP_CASES:
            for breakable in (False, True):
                runner = "bcg" if breakable else "pcg"
                with self.subTest(
                    case=case.name,
                    backend=case.backend,
                    runner=runner,
                ):
                    run_dense_split_op_extend_case(
                        self,
                        case,
                        breakable=breakable,
                        static_num_tokens=static_num_tokens,
                    )

    def test_runner_mode_spec_verify_cases(self):
        for case, topk, spec_kind in self.SPEC_VERIFY_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_dense_spec_verify_case(
                    self,
                    case,
                    topk=topk,
                    spec_kind=spec_kind,
                )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        for case, topk, spec_kind in self.SPEC_VERIFY_CUDA_GRAPH_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_dense_spec_verify_cuda_graph_case(
                    self,
                    case,
                    topk=topk,
                    spec_kind=spec_kind,
                )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_cases(self):
        # pad_ratio is expressed as the captured batch size relative to the
        # case's real batch size: 1.0x = no padding, 2.0x = 50% padded, etc.
        for case in self.DRAFT_EXTEND_V2_CUDA_GRAPH_CASES:
            for pad_style in ("small_real", "prod_fill"):
                for capture_bs in (
                    case.batch_size,
                    case.batch_size * 2,
                    case.batch_size * 4,
                ):
                    with self.subTest(
                        case=case.name,
                        backend=case.backend,
                        pad_style=pad_style,
                        capture_bs=capture_bs,
                    ):
                        run_dense_draft_extend_v2_cuda_graph_case(
                            self,
                            case,
                            cuda_graph_capture_batch_size=capture_bs,
                            pad_style=pad_style,
                        )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_runner_cases(self):
        for case in self.EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_eagle_draft_extend_v2_cuda_graph_runner_case(self, case)

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        for case, topk, num_draft_tokens in self.EAGLE_DRAFT_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend, topk=topk):
                run_dense_eagle_draft_cuda_graph_runner_case(
                    self,
                    case,
                    topk=topk,
                    speculative_num_draft_tokens=num_draft_tokens,
                )

    def test_runner_mode_frozen_kv_mtp_cuda_graph_runner_cases(self):
        for case in self.FROZEN_KV_MTP_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_frozen_kv_mtp_cuda_graph_runner_case(self, case)


if __name__ == "__main__":
    unittest.main()
