import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as Algo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def make_manager(
    *,
    cp,
    tp,
    algo=Algo.DSPARK,
    mla=True,
    heads=8,
    draft_tp=None,
    draft_arch=AttentionArch.MHA,
    sharing=False,
    draft_entries=2,
    hosts_draft=True,
):
    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["Qwen3DSparkModel"],
        num_key_value_heads=heads,
    )
    draft = ModelConfig.__new__(ModelConfig)
    draft.hf_config = draft.hf_text_config = hf
    draft.attention_arch = draft_arch
    draft.is_draft_model = True
    worker = None
    if algo.is_dspark() and hosts_draft:
        worker = SimpleNamespace(
            draft_model_runner=SimpleNamespace(model_config=draft),
            draft_parallel_layout=DraftParallelLayout(
                tp_group=None, attn_tp_size=tp if draft_tp is None else draft_tp
            ),
        )

    def pool(entries):
        return SimpleNamespace(
            start_layer=0,
            layer_router=SimpleNamespace(wrapped_view=lambda: None),
            page_size=64,
            head_num=heads,
            get_contiguous_buf_infos=lambda: (
                [1234] * entries, [512] * entries, [64] * entries
            ),
        )

    target_pool = pool(1)
    queue = object.__new__(PrefillBootstrapQueue)
    queue.scheduler = SimpleNamespace(
        server_args=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=SimpleNamespace(
            storage=None,
            state=None,
            get_kvcache=lambda: target_pool,
            window_pool_names=lambda: (),
        ),
        rust_server=None,
        spec_algorithm=algo,
        draft_worker=worker,
        model_config=SimpleNamespace(
            num_hidden_layers=1,
            hf_text_config=hf,
            get_total_num_kv_heads=lambda: heads,
        ),
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(), kv_cache_dtype_str="fp8_e4m3"
            )
        ),
    )
    queue.token_to_kv_pool = target_pool
    queue.draft_kv_pools = ()
    queue.draft_kv_ring = None
    queue.draft_token_to_kv_pool = pool(draft_entries) if hosts_draft else None
    queue.metadata_buffers = Mock()
    queue.metadata_buffers.get_buf_infos.return_value = ([], [], [])
    queue.pp_rank = queue.tp_rank = 0
    queue.is_mla_backend = mla
    queue.transfer_backend = TransferBackend.FAKE
    with published_topology(
        tp_size=tp,
        attn_cp_size=cp,
        enable_prefill_cp=cp > 1,
        enable_cp_tp_group_sharing=sharing,
    ):
        return queue._init_kv_manager()


class TestDSparkPrefillCPTransfer(unittest.TestCase):
    def test_reject_cross_cp_draft_heads_for_any_cp_width(self):
        for cp, tp, heads in ((2, 2, 8), (4, 4, 8), (8, 8, 8), (4, 8, 8), (4, 8, 2)):
            with self.subTest(cp=cp, tp=tp, heads=heads):
                with self.assertRaisesRegex(
                    ValueError, rf"attention TP={tp // cp}/CP={cp}, but draft TP={tp}"
                ):
                    make_manager(cp=cp, tp=tp, heads=heads)

    def test_mtp_and_dflash_still_register_draft_buffers(self):
        for algo in (Algo.EAGLE, Algo.FROZEN_KV_MTP, Algo.DFLASH):
            for cp in (2, 4, 8):
                with self.subTest(algo=algo, cp=cp):
                    mgr = make_manager(cp=cp, tp=cp, algo=algo)
                    self.assertEqual(mgr.kv_args.num_draft_entries, 2)
                    self.assertEqual(len(mgr.kv_args.kv_data_ptrs), 3)

    def test_other_dspark_layouts_continue(self):
        for kwargs in (
            dict(cp=1, tp=4),
            dict(cp=4, tp=4, heads=1),
            dict(cp=4, tp=8, draft_tp=2),
            dict(cp=4, tp=4, draft_arch=AttentionArch.MLA),
            dict(cp=4, tp=4, mla=False),
            dict(cp=4, tp=4, sharing=True),
        ):
            with self.subTest(kwargs=kwargs):
                mgr = make_manager(**kwargs)
                self.assertEqual(mgr.kv_args.num_draft_entries, 2)

    def test_stage_without_draft_buffers(self):
        for kwargs in (dict(hosts_draft=False), dict(draft_entries=0)):
            with self.subTest(kwargs=kwargs):
                mgr = make_manager(cp=4, tp=4, **kwargs)
                self.assertEqual(mgr.kv_args.num_draft_entries, 0)
                self.assertEqual(len(mgr.kv_args.kv_data_ptrs), 1)
