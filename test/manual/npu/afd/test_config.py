"""CPU-only tests of protocols and placement. No torchrun or model needed."""

import json
import unittest
from collections import defaultdict, deque
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.hardware_backend.npu.afd.config import (
    AFDConfig,
    Shape,
    validate_attention,
)
from sglang.srt.hardware_backend.npu.afd.packets import (
    HEADER,
    Packets,
    record_mega,
    record_packets,
)


class TestAFD(unittest.TestCase):
    def setUp(self):
        self.cfg = AFDConfig(8, 8, "127.0.0.1:29555")
        self.model = SimpleNamespace(
            model_type="deepseek_v4",
            hidden_act="silu",
            hidden_size=4096,
            moe_intermediate_size=2048,
            n_routed_experts=256,
            num_experts_per_tok=6,
            num_hidden_layers=43,
            swiglu_limit=10,
        )
        self.shape = Shape.from_model(self.model, self.cfg)

    def test_pd_ranks(self):
        decode = replace(self.cfg, offset=4)
        self.assertEqual([decode.source_rank(i, 4) for i in range(4)], [4, 5, 6, 7])
        self.assertEqual(self.cfg.signature(self.shape), decode.signature(self.shape))
        with self.assertRaises(ValueError):
            decode.source_rank(0, 8)

    def test_contract(self):
        for updated in (
            {"max_tokens": 128},
            {"model_id": "different"},
            {"draft_layers": 3},
        ):
            self.assertNotEqual(
                self.cfg.signature(self.shape),
                replace(self.cfg, **updated).signature(self.shape),
            )
        self.assertEqual(self.shape.layer_key(42), "layers.42")
        self.assertEqual(self.shape.layer_key(45), "mtp.2")
        with self.assertRaises(ValueError):
            Shape.from_model(self.model, replace(self.cfg, ffn=3))

    def test_layered_async_tail(self):
        cfg = replace(self.cfg, ffn=6, executor="layered")
        shape = Shape.from_model(self.model, cfg)
        self.assertEqual(shape.experts, 256)
        self.assertEqual(cfg.experts_per_rank(shape.experts), 43)
        self.assertEqual(replace(cfg, ffn=8).experts_per_rank(shape.experts), 32)
        self.assertEqual(cfg.expert_range(256, 5), range(215, 256))
        with self.assertRaises(ValueError):
            Shape.from_model(self.model, replace(cfg, ffn=200))

    def test_camp2p_balanced_experts(self):
        cfg = replace(self.cfg, transport="camp2p", ffn=6, executor="layered")
        shape = Shape.from_model(self.model, cfg)
        parts = [cfg.expert_range(shape.experts, i) for i in range(cfg.ffn)]
        self.assertEqual([len(p) for p in parts], [42, 43, 43, 42, 43, 43])
        self.assertEqual([e for p in parts for e in p], list(range(256)))
        for invalid in (
            replace(cfg, expert_quant="w4a8"),
            replace(cfg, executor="grouped"),
            replace(cfg, ffn=257),
        ):
            with self.assertRaises(ValueError):
                Shape.from_model(self.model, invalid)

    def test_invalid_modes(self):
        for updated in (
            {"graph": True},
            {"attention": 0},
            {"address": "bad"},
            {"elastic_dir": "/tmp/shared"},
            {"max_tokens": 0},
        ):
            with self.assertRaises(ValueError):
                replace(self.cfg, **updated)

    def test_server(self):
        args = SimpleNamespace(
            afd_config=json.dumps(asdict(self.cfg)),
            device="npu",
            tp_size=4,
            quantization="modelslim",
            moe_a2a_backend="none",
            disable_shared_experts_fusion=True,
            enable_eplb=False,
            pp_size=1,
            attn_cp_size=1,
        )
        validate_attention(args, self.model)
        for option in (
            {"device": "cuda"},
            {"tp_size": 16},
            {"enable_eplb": True},
            {"ep_num_redundant_experts": 1},
            {"dcp_size": 2},
            {"disable_shared_experts_fusion": False},
            {"moe_a2a_backend": "ascend_ops"},
        ):
            with self.assertRaises(ValueError):
                validate_attention(SimpleNamespace(**(vars(args) | option)), self.model)

    def test_packed_experts(self):
        layered = replace(self.cfg, executor="layered")
        packed = replace(layered, expert_quant="w4a8")
        with self.assertRaises(ValueError):
            replace(packed, fused_activation=True)
        with self.assertRaises(TypeError):
            replace(layered, fused_activation="true")
        self.assertNotEqual(packed.signature(self.shape), layered.signature(self.shape))
        for bad in ("w4a8", "w4a16"):
            with self.assertRaises(ValueError):
                replace(self.cfg, expert_quant=bad)

    def test_camp2p(self):
        sync = replace(self.cfg, attention=1, transport="camp2p", executor="layered")
        pool = replace(sync, attention=4, offset=2)
        self.assertEqual(pool.source_rank(0, 1, 1, 2), 3)
        for replica, total in ((2, 2), (0, 3), (-1, 2)):
            with self.assertRaises(ValueError):
                pool.source_rank(0, 1, replica, total)
        for options in (
            {"graph": True, "submit_batch_size": 2},
            {"executor": "mega", "expert_quant": "w4a8"},
            {"elastic_dir": "/tmp/ctrl", "model_id": "test"},
        ):
            with self.assertRaisesRegex(ValueError, "CAMP2P"):
                replace(sync, **options)
        graph = replace(sync, graph=True)
        with self.assertRaisesRegex(ValueError, "layered"):
            replace(graph, executor="grouped")

    def test_v4_ffn_router(self):
        cfg = replace(self.cfg, transport="camp2p", v4_route_on_ffn=True)
        model = vars(self.model) | dict(
            scoring_func="sqrtsoftplus",
            topk_method="noaux_tc",
            norm_topk_prob=True,
            num_hash_layers=3,
            n_group=8,
            topk_group=8,
        )
        shape = Shape.from_model(SimpleNamespace(**model), cfg)
        self.assertEqual(shape.hash_layers, 3)
        self.assertTrue(shape.route_on_ffn)
        self.assertNotEqual(cfg.signature(shape), self.cfg.signature(self.shape))
        for bad in ({"transport": "async"}, {"draft_layers": 3}):
            with self.assertRaisesRegex(ValueError, "V4 FFN"):
                replace(cfg, **bad)
        for bad in (
            {"router_fp32": True},
            {"num_hash_layers": 44},
            {"norm_topk_prob": False},
        ):
            with self.assertRaisesRegex(ValueError, "V4 FFN"):
                Shape.from_model(SimpleNamespace(**(model | bad)), cfg)

    def test_camp2p_queue(self):
        # The store is shared but a separate channel runs in each process.
        queues = defaultdict(deque)
        store = SimpleNamespace(
            queue_push=lambda key, data: queues[key].append(data),
            queue_pop=lambda key: queues[key].popleft(),
        )
        a, b, f, g = [Packets(store, rank, 2, 2) for rank in range(4)]
        with record_packets() as replay:
            b.send(8, 0, True)
            b.send(8, 1, True)
        self.assertFalse(queues)
        with self.assertRaises(RuntimeError):
            b.send(1, 1, True)
        a.send(3, 2, False)
        replay.submit()
        a.send(1, 3, False)
        replay.submit()
        pair = [(1, 8, 0), (1, 8, 1)]
        expected = [(0, 3, 2), *pair, (0, 1, 3), *pair]
        for worker in (f, g):
            self.assertEqual([worker.receive() for _ in expected], expected)
        replay.submit()
        a.send(3, 2, False)
        for worker in (f, g):
            self.assertEqual(
                tuple(HEADER.iter_unpack(worker.receive_packet())), tuple(pair)
            )
            self.assertEqual(HEADER.unpack(worker.receive_packet()), (0, 3, 2))
        self.assertFalse(any(queues.values()))

    def test_cam_shutdown(self):
        from sglang.srt.hardware_backend.npu.afd.cam import CAM

        # Run the store protocol without device groups. A blocked rank can
        # retry its idempotent writes after a peer advances.
        keys = set()

        def wait(required):
            if not keys.issuperset(required):
                raise BlockingIOError

        links = [object.__new__(CAM) for _ in range(3)]
        for rank, link in enumerate(links):
            link.cfg = replace(self.cfg, attention=2, ffn=1)
            link.rank = rank
            link._barrier = SimpleNamespace(
                set=lambda key, value: keys.add(key), wait=wait
            )
        owner, source, shard = links
        for link in (source, shard, owner):
            with self.assertRaises(BlockingIOError):
                link._close_groups()
        source._close_groups()
        with self.assertRaises(BlockingIOError):
            owner._close_groups()
        shard._close_groups()
        owner._close_groups()

    def test_v41_static_experts(self):
        v41 = SimpleNamespace(
            **(
                vars(self.model)
                | dict(
                    model_type="deepseek_v41",
                    n_routed_experts=384,
                    scoring_func="sqrtsoftplus",
                    topk_method="noaux_tc",
                    norm_topk_prob=True,
                )
            )
        )
        cfg = replace(self.cfg, expert_quant="w4a8", executor="layered", graph=True)
        async_shape = Shape.from_model(v41, cfg)
        self.assertEqual(async_shape.experts, 384)
        self.assertFalse(async_shape.route_on_ffn)
        sync = replace(cfg, transport="camp2p", graph=False, ffn=6, attention=4)
        self.assertTrue(Shape.from_model(v41, sync).route_on_ffn)
        args = dict(
            afd_config=json.dumps(asdict(sync)),
            device="npu",
            quantization="modelslim",
            language_model_only=True,
            speculative_algorithm=None,
            enable_two_batch_overlap=False,
            disable_prefill_cuda_graph=True,
            disable_decode_cuda_graph=True,
            moe_a2a_backend="none",
            disable_shared_experts_fusion=True,
            enable_eplb=False,
            pp_size=1,
            attn_cp_size=1,
            tp_size=4,
        )
        validate_attention(SimpleNamespace(**args), v41)
        for bad in (
            {"language_model_only": False},
            {"enable_two_batch_overlap": True},
            {"disable_decode_cuda_graph": False},
            {"speculative_algorithm": "DSPARK"},
        ):
            with self.assertRaisesRegex(ValueError, "V4.1"):
                validate_attention(SimpleNamespace(**(args | bad)), v41)
        for bad in (
            {"num_hash_layers": 1},
            {"router_fp32": True},
            {"norm_topk_prob": False},
        ):
            with self.assertRaisesRegex(ValueError, "V4.1"):
                Shape.from_model(SimpleNamespace(**(vars(v41) | bad)), sync)
        for bad in (
            {"expert_quant": "w8a8"},
            {"draft_layers": 3},
            {"executor": "mega"},
        ):
            with self.assertRaisesRegex(ValueError, "V4.1"):
                Shape.from_model(v41, replace(cfg, **bad))

    def test_v2_tbo_replay(self):
        from sglang.srt.hardware_backend.npu.afd.packets import v2_tbo_lengths

        model = SimpleNamespace(first_k_dense_replace=1, num_hidden_layers=3)
        data = v2_tbo_lengths([22, 38, 11, 0], "len", model)
        self.assertEqual(
            [d["len"] for d in data],
            [[22, 38, 11, 0], [22, 38], [11, 0], [22, 38], [11, 0]],
        )
        with self.assertRaises(ValueError):
            v2_tbo_lengths([3], "len", model)

    def test_bf16_greedy_router(self):
        cfg = replace(self.cfg, transport="camp2p", attention=1, expert_quant="bf16")
        model = SimpleNamespace(
            **(
                vars(self.model)
                | dict(
                    model_type="deepseek_v2",
                    num_hidden_layers=27,
                    first_k_dense_replace=1,
                    moe_layer_freq=1,
                    norm_topk_prob=False,
                    topk_method="greedy",
                    routed_scaling_factor=1.0,
                    scoring_func="softmax",
                    swiglu_limit=None,
                )
            )
        )
        shape = Shape.from_model(model, cfg)
        self.assertEqual((shape.dense, shape.layers), (1, 26))
        with self.assertRaises(ValueError):
            replace(cfg, draft_layers=1)
        with self.assertRaises(ValueError):
            replace(cfg, transport="async")
        model.topk_method = "group_limited_greedy"
        with self.assertRaises(ValueError):
            Shape.from_model(model, cfg)

    def test_bounded_submission(self):
        graph = replace(self.cfg, executor="layered", graph=True, submit_batch_size=8)
        for size in (False, 0, -1, 1.5, 65):
            with self.assertRaises(ValueError):
                replace(graph, submit_batch_size=size)
        elastic = replace(graph, elastic_dir=str(Path.cwd() / "ctrl"), model_id="test")
        self.assertEqual(elastic.submit_batch_size, 8)
        mega = replace(graph, executor="mega", expert_quant="w4a8")
        self.assertEqual(mega.submit_batch_size, 8)
        for cfg in (graph, mega):
            with self.assertRaisesRegex(ValueError, "Batched submission"):
                replace(cfg, graph=False)

    def test_unclipped_w8a8(self):
        cfg = replace(self.cfg, executor="layered", graph=True)
        native = replace(cfg, w8a8_unclipped=True)
        self.assertNotEqual(cfg.signature(self.shape), native.signature(self.shape))
        mega = replace(native, executor="mega", submit_batch_size=8)
        self.assertEqual(Shape.from_model(self.model, mega), self.shape)
        for options in (
            {"expert_quant": "w4a8"},
            {"transport": "camp2p"},
            {"executor": "grouped", "graph": False},
            {"fused_activation": True},
        ):
            with self.assertRaisesRegex(ValueError, "Unclipped W8A8"):
                replace(native, **options)

    def test_mega(self):
        valid = replace(self.cfg, executor="mega", expert_quant="w4a8", graph=True)
        self.assertEqual(Shape.from_model(self.model, valid), self.shape)
        with self.assertRaises(ValueError):
            replace(valid, expert_quant="w8a8")
        with self.assertRaises(ValueError):
            Shape.from_model(self.model, replace(valid, ffn=1))
        with self.assertRaises(ValueError):
            Shape.from_model(self.model, replace(valid, max_tokens=16384))

    def test_mega_graph_error(self):
        def failed():
            raise RuntimeError("device failure")

        link = SimpleNamespace(check_status=failed)
        with record_packets() as replay:
            record_mega(link)
        replay.submit()
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            replay.finish()

    def test_shared_pool_resize(self):
        cfg = replace(
            self.cfg, attention=2, model_id="test", elastic_dir=str(Path.cwd() / "pool")
        )
        decode = replace(cfg, offset=1)
        self.assertEqual(decode.signature(self.shape), cfg.signature(self.shape))
        with self.assertRaises(ValueError):
            replace(decode, elastic_dir="relative")

    def test_overlap_contract(self):
        from sglang.srt.environ import envs

        args = {
            "afd_config": json.dumps(asdict(self.cfg)),
            "device": "npu",
            "tp_size": 1,
            "quantization": "modelslim",
            "moe_a2a_backend": "none",
            "disable_shared_experts_fusion": True,
            "enable_eplb": False,
            "pp_size": 1,
            "attn_cp_size": 1,
            "enable_two_batch_overlap": True,
            "disable_decode_cuda_graph": True,
            "disable_prefill_cuda_graph": True,
            "speculative_algorithm": None,
        }
        validate_attention(SimpleNamespace(**args), self.model)
        for threshold in (
            envs.SGLANG_NPU_AFD_DBO_PREFILL_MIN_TOKENS,
            envs.SGLANG_NPU_AFD_DBO_DECODE_MIN_TOKENS,
        ):
            with (
                threshold.override(1),
                self.assertRaisesRegex(ValueError, threshold.name),
            ):
                validate_attention(SimpleNamespace(**args), self.model)
        validate_attention(
            SimpleNamespace(**(args | {"disable_decode_cuda_graph": False})),
            self.model,
        )
        graph = args | {
            "afd_config": json.dumps(asdict(replace(self.cfg, transport="camp2p"))),
            "enable_two_batch_overlap": False,
            "disable_decode_cuda_graph": False,
            "dp_size": 2,
        }
        validate_attention(SimpleNamespace(**graph), self.model)
        tp = graph | dict(
            tp_size=4,
            disable_decode_cuda_graph=True,
            afd_config=json.dumps(
                asdict(replace(self.cfg, transport="camp2p", v4_route_on_ffn=True))
            ),
        )
        model = SimpleNamespace(
            **vars(self.model),
            scoring_func="sqrtsoftplus",
            topk_method="noaux_tc",
            norm_topk_prob=True,
            num_hash_layers=3,
        )
        validate_attention(SimpleNamespace(**tp), model)
        for bad in (
            {"dp_size": 3},
            {"disable_decode_cuda_graph": False},
            {"disable_prefill_cuda_graph": False},
            {"afd_config": graph["afd_config"]},
        ):
            with self.assertRaises(ValueError):
                validate_attention(SimpleNamespace(**(tp | bad)), model)
        full = graph | dict(
            disable_prefill_cuda_graph=False,
            attention_backend="dsv4",
            afd_config=json.dumps(
                asdict(
                    replace(
                        self.cfg, transport="camp2p", executor="layered", graph=True
                    )
                )
            ),
        )
        validate_attention(SimpleNamespace(**full), self.model)
        for bad in (
            {"attention_backend": "ascend"},
            {"speculative_algorithm": "DSPARK"},
        ):
            with self.assertRaisesRegex(ValueError, "prefill graph"):
                validate_attention(SimpleNamespace(**(full | bad)), self.model)
        sync_dbo = full | {
            "enable_two_batch_overlap": True,
            "disable_prefill_cuda_graph": True,
        }
        validate_attention(SimpleNamespace(**sync_dbo), self.model)
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_attention(
                SimpleNamespace(**(full | {"enable_two_batch_overlap": True})),
                self.model,
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_attention(
                SimpleNamespace(**(graph | {"enable_two_batch_overlap": True})),
                self.model,
            )
        for bad in (
            {"tp_size": 2},
            {"disable_prefill_cuda_graph": False},
            {"dp_size": 9},
        ):
            with self.assertRaises(ValueError):
                validate_attention(SimpleNamespace(**(graph | bad)), self.model)
        for bad in (
            {"tp_size": 2},
            {"speculative_algorithm": "DSPARK"},
            {"disable_prefill_cuda_graph": False},
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate_attention(SimpleNamespace(**(args | bad)), self.model)


if __name__ == "__main__":
    unittest.main()
