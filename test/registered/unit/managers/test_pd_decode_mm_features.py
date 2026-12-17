import asyncio
import copy
import json
import tempfile
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import torch
import zmq
from torch.testing import assert_close

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelConfig, ModelImpl
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct, mm_utils, req, req_types, tokenizer_manager
from sglang.srt.mem_cache import base_prefix_cache, common, radix_cache
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models import glm5_next, glm5_next_nextn, registry
from sglang.srt.multimodal.cache import identity as identity_module
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors import base_processor, hash_executor
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy as Ipc
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
_TM, _MI = tokenizer_manager.TokenizerManager, ModelImpl
_DEC, _EMB = DisaggregationMode.DECODE, MultimodalInputFormat.PRECOMPUTED_EMBEDDING
_TARGET, _DRAFT = "Glm5NextForConditionalGeneration", "LlamaForCausalLM"
_NEXTN, _FP = f"{_TARGET}NextN", "sha256:" + "4a" * 32
_META = "offsets hash pad_value pad_values identity modality format".split()
_OPT = type("MetadataOnly", (), {"supports_pd_decode_metadata_only_mm_inputs": True})
_SUB, _PLAIN = type("Sub", (_OPT,), {}), type("Plain", (), {})
_PROXY, _OUT = type("_PROXY", (), {}), req_types.MultimodalProcessorOutput
_CFG = {"disaggregation_mode": "decode", "disaggregation_transfer_backend": "mooncake"}
_RESOLVE = "resolve_multimodal_item_identity"
_REQ = {"video_data": ["v.mp4"], "sampling_params": {"max_new_tokens": 1}}


def _rand(*shape, dtype=torch.bfloat16, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _grid(*grid):
    return torch.tensor([list(grid)])


def _image(feature, offset, modality=Modality.IMAGE, **metadata):
    Item, offsets = req_types.MultimodalDataItem, [(offset, offset + 3)]
    item = Item(modality=modality, feature=feature, offsets=offsets)
    item.model_specific_data = metadata
    return item


def _production_layouts():
    """Item layouts that the production VLM processors hand to transport."""
    kimi = _image(_rand(64, 588, seed=5), 1, grid_thws=_grid(1, 8, 8))
    # Kimi-K3 hashes before its host copy (precompute_hash_before_cpu_transfer).
    kimi.set_pad_value()
    emb = req_types.MultimodalDataItem(
        modality=Modality.IMAGE, format=_EMB, offsets=[(1, 4)]
    )
    emb.precomputed_embeddings = _rand(4, 64, seed=6)
    emb.model_specific_data = {"image_grid_thw": _grid(1, 4, 4)}
    return {
        "deepseek_v41": [_image(_rand(96, 588, seed=1), 1, n_vit_h=8, n_vit_w=12)],
        "qwen3_vl_qwen35_qwen38": [
            _image(_rand(64, 1536, seed=3), 1, image_grid_thw=_grid(1, 8, 8)),
            _image(
                _rand(128, 1536, seed=2),
                6,
                Modality.VIDEO,
                video_grid_thw=_grid(2, 8, 8),
                second_per_grid_ts=[0.5],
            ),
        ],
        "glm5": [
            _image(
                _rand(64, 1176, dtype=torch.float32, seed=4),
                1,
                image_grid_thw=_grid(1, 8, 8),
            )
        ],
        "minimax_m3": [
            _image(_rand(64, 1536, seed=7), 1, image_grid_thw=_grid(1, 8, 8)),
            _image(_rand(16, 1536, seed=8), 6, image_grid_thw=_grid(1, 4, 4)),
        ],
        "kimi_k3": [kimi],
        "epd_embeddings": [emb],
        "strided_and_numpy": [
            _image(_rand(64, 96, seed=9).t(), 1, image_sizes=[(8, 12)]),
            _image(np.arange(4096, dtype=np.uint8).reshape(64, 64), 6),
        ],
    }


class _Processor(base_processor.BaseMultimodalProcessor):
    def __init__(self):
        self.processor_fingerprint = _FP
        self.hash_executor = hash_executor.MultimodalHashExecutor()

    async def process_mm_data_async(self, **kwargs):
        return next(self._outputs)


class TestPDDecodeMMFeatures(CustomTestCase):
    def setUp(self):
        super().setUp()
        m = {_TARGET: _OPT, _NEXTN: _OPT, _DRAFT: _PLAIN}
        m["MllamaForConditionalGeneration"] = _PLAIN
        m["TransformersMultiModalForCausalLM"] = _PLAIN
        ec, po = self.enterContext, patch.object
        ec(envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(False))
        ec(po(io_struct, "_USE_PICKLE_IPC", True))
        ec(po(mm_utils, "_get_is_default_transport", return_value=False))
        self._a = ec(po(mm_utils, "_wrap_shm_or_inline", side_effect=lambda t, **_: t))
        ec(patch.dict(registry.ModelRegistry.models, m))
        ctx = ec(zmq.Context())
        tx, self._rx = ec(ctx.socket(zmq.PUSH)), ec(ctx.socket(zmq.PULL))
        tx.bind("inproc://pd-mm")
        self._rx.connect("inproc://pd-mm")
        tx.sndtimeo, self._rx.rcvtimeo, tx.linger = 1000, 1000, 0
        mgr = self._mgr = _TM.__new__(_TM)
        mgr.mm_processor, mgr.mm_needs_remote_encoder = _Processor(), False
        self.addCleanup(mgr.mm_processor.hash_executor.shutdown)
        mgr.preferred_sampling_params = mgr.tokenizer = mgr.tokenizer_ipc_name = None
        mgr.sampling_params_class, mgr.send_to_scheduler = SamplingParams, tx
        mgr._validate_one_request = mgr._validate_mm_limits = Mock()
        mgr.encoder_dispatch_ready, am = {}, AsyncMock(return_value=[])
        mgr.cuda_vmm_feature_transport = NS(prepare_for_dispatch_async=am)
        mgr.positional_embeds_transport = NS(prepare_for_dispatch=Mock(return_value=[]))
        mc = NS(quantization=None, context_len=128, token_id_vocab_size=128)
        mgr.model_config, mc.is_multimodal, mc.is_generation = mc, True, True

    def _dispatch(self, out, *, req_kw=None, second=None, **cfg):
        async def send():
            reqs = []
            for rid, o, rm in zip("vu", outs, (room, None)):
                kw = {"rid": rid, "input_ids": o.input_ids, "bootstrap_room": rm}
                r = io_struct.GenerateReqInput(bootstrap_host=host, **kw, **base)
                r.normalize_batch_and_arguments()
                reqs.append(await mgr._tokenize_one_request(r))
            fn = mgr._send_batch_request if second else mgr._send_one_request
            await fn(reqs if second else reqs[0])

        mgr, mc, s = self._mgr, self._mgr.model_config, APIServerReqTimeStats
        mc.hf_config = mc.hf_text_config = NS(architectures=[cfg.pop("arch", _TARGET)])
        mc.model_impl, mgr.fake_bootstrap_room_counter = cfg.pop("impl", _MI.SGLANG), 0
        room, host = cfg.pop("room", 23), cfg.pop("host", "prefill")
        mgr.rid_to_state = {r: NS(time_stats=s(), abort_sent=False) for r in "vu"}
        outs = (out, second) if second is not None else (out,)
        mgr.mm_processor._outputs, base = iter(outs), _REQ | (req_kw or {})
        self._a.reset_mock()
        with get_context().override_server_args(**(_CFG | cfg)) as mgr.server_args:
            with envs.SGLANG_MM_PRECOMPUTE_HASH.override(second is not None):
                mgr.init_pd_decode_mm_feature_support()
                asyncio.run(send())
                recv = io_struct.sock_recv(self._rx)
                for it in recv.batch if second else (recv,):
                    it.unwrap_pickle_fields()
        return recv, self._a.call_count

    def _output(self, pixel=0):
        f, Item, t = torch.zeros((8, 8)), req_types.MultimodalDataItem, torch.tensor
        f[0, 0] = pixel
        v = Item(modality=Modality.VIDEO, feature=f, offsets=[(1, 2)])
        v.model_specific_data = {"video_grid_thw": t([[2, 1, 1]])}
        i = Item(modality=Modality.IMAGE, format=_EMB, offsets=[(3, 3)])
        i.precomputed_embeddings = torch.ones((1, 16))
        i.model_specific_data = {"image_grid_thw": t([[1, 1, 1]])}
        m = {"input_ids": [1, 10, 10, 11, 2], "mrope_position_delta": t([[-2]])}
        m["mrope_positions"] = torch.arange(5).repeat(3, 1)
        return _OUT(mm_items=[v, i], video_token_id=10, im_token_id=11, **m)

    def _meta(self, it):
        return tuple(getattr(it, a) for a in _META)

    def _ref_mm(self, out):
        self._mgr.mm_processor.finalize_cache_identities(out)
        return req_types.MultimodalInputs.from_processor_output(out)

    def _assert_kept(self, recv=None, pixel=0, **kw):
        if recv is None:
            recv, allocs = self._dispatch(self._output(pixel), **kw)
            self.assertEqual(allocs, 2)
        ref_items = self._output(pixel).mm_items
        for it, ref in zip(recv.mm_inputs.mm_items, ref_items, strict=True):
            assert_close(it.feature, ref.feature)
            assert_close(it.precomputed_embeddings, ref.precomputed_embeddings)

    def _assert_stripped(self, **kw):
        recv, allocs = self._dispatch(self._output(), **kw)
        self.assertEqual((allocs, recv.mm_inputs.mm_items[0].feature), (0, None))

    def test_decode_metadata_cache_mrope_and_batch(self):
        def mk_req(ids, mm):
            r = req.Req("v", "", ids, SamplingParams(), disagg_mode=_DEC)
            r.origin_input_ids = mm_utils.pad_mm_tokens(r.origin_input_ids, mm)
            r.extend_image_inputs(mm)
            return r

        self.enterContext(get_parallel().override(tp_rank=0))
        ref_out, rk, exp_ids = self._output(), common._req_radix_key, []
        meta, comp = self._meta, ForwardBatch._compute_mrope_positions_decode
        IP, MP = base_prefix_cache.InsertParams, base_prefix_cache.MatchPrefixParams
        with get_context().override_server_args():
            rr = mk_req(array("q", ref_out.input_ids), ref_mm := self._ref_mm(ref_out))
            cache = radix_cache.RadixCache.create_simulated()
            cache.insert(IP(key=rk(cache, rr, rr.origin_input_ids)))
        for pixel in (0, 1):
            r, allocs = self._dispatch(self._output(pixel))
            self.assertEqual((allocs, mm_utils.has_shm_features([r])), (0, False))
            for x in r.mm_inputs.mm_items:
                self.assertTrue(x.identity is not None and x.pad_value is not None)
                val = (x.processor_fingerprint, x.feature, x.precomputed_embeddings)
                self.assertEqual(val, (_FP, None, None))
            mm = req_types.MultimodalInputs.from_processor_output(r.mm_inputs)
            exp_mm = self._ref_mm(self._output(pixel))
            exp_ids.append([i.identity for i in exp_mm.mm_items])
            for it, exp in zip(mm.mm_items, exp_mm.mm_items, strict=True):
                m0, m1 = it.model_specific_data, exp.model_specific_data
                self.assertTrue(it.is_valid())
                self.assertEqual((meta(it), m0.keys()), (meta(exp), m1.keys()))
                assert_close(m0, m1)
            assert_close(mm.mrope_positions, ref_mm.mrope_positions)
            assert_close(mm.mrope_position_delta, ref_mm.mrope_position_delta)
            with get_context().override_server_args():
                rq = mk_req(r.input_ids, mm)
                match = cache.match_prefix(MP(key=rk(cache, rq, rq.origin_input_ids)))
                got = (rq.resumable_by_rebootstrap, match.device_prefix_len)
                self.assertEqual(got, (False, len(r.input_ids) if pixel == 0 else 0))
                self.assertEqual(rq.cache_salt == rr.cache_salt, pixel == 0)
                self.assertEqual(rq.origin_input_ids == rr.origin_input_ids, pixel == 0)
                sl = torch.tensor([len(r.input_ids) + 1])
                fwd = NS(seq_lens=sl, seq_lens_cpu=sl)
                comp(fwd, NS(device=torch.device("cpu")), NS(multimodal_inputs=[mm]))
                assert_close(fwd.mrope_positions, torch.full((3, 1), 3))
        for use_pickle in (True, False):
            with patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle):
                r, _ = self._dispatch(self._output(), second=self._output(1))
            got_ids = [[i.identity for i in rq.mm_inputs.mm_items] for rq in r.batch]
            self.assertEqual(([x.rid for x in r.batch], got_ids), (["v", "u"], exp_ids))
            for x in r.batch[0].mm_inputs.mm_items:
                self.assertEqual((x.feature, x.precomputed_embeddings), (None, None))
            self._assert_kept(r.batch[1], pixel=1)

    def test_mixed_and_missing_identity_items(self):
        def ipc(t):
            raw = t.contiguous().view(torch.uint8).reshape(-1)
            return Ipc(raw, t, (0, b"h"), 0, 64, 128, 7, 1, True)

        def prep(*items):
            for it in items:
                it.bind_processor_fingerprint(_FP)
                it.set_pad_value()
            return items

        def run_mixed(out, exp_a):
            recv, allocs = self._dispatch(out)
            r0, r1 = recv.mm_inputs.mm_items
            got = (allocs, r1.feature, r1.precomputed_embeddings, self._meta(r1))
            self.assertEqual(got, (exp_a, None, None, self._meta(exp_sib)))
            if exp_a == 1:
                assert_close(r0.feature, ref_f)
            assert_close(r1.model_specific_data, exp_sib.model_specific_data)
            self.assertIsNotNone(out.mm_items[1].precomputed_embeddings)
            return r0

        async def record(*a):
            seen.append(await orig(*a))
            return seen[-1]

        def set_inc(it):
            orig_pad(it)
            if it is drop[0]:
                setattr(it, drop[1], None)

        exp_i0, exp_sib = self._ref_mm(self._output()).mm_items
        ref_f = self._output().mm_items[0].feature
        for pre in (True, False):
            out = self._output()
            prep(*out.mm_items[: 2 if pre else 1])
            out.mm_items[0].feature = ipc(out.mm_items[0].feature)
            r0 = run_mixed(out, 0)
            got = (r0.has_cuda_ipc_proxy(), r0.feature.generation, r0.identity)
            self.assertEqual(got, (True, 7, exp_i0.identity))
        out = self._output()
        prep(out.mm_items[0])[0].model_specific_data["x"] = ipc(torch.ones((2, 2)))
        self.assertIsInstance(run_mixed(out, 1).model_specific_data["x"], Ipc)
        for k, v, a in (("feature", _PROXY(), 0), ("keep_device_embedding", True, 1)):
            out = self._output()
            setattr(out.mm_items[0], k, v)
            self.assertIs(type(getattr(run_mixed(out, a), k)), type(v))
        out = self._output()
        i0, i1 = prep(*out.mm_items)
        i0.feature = ipc(i0.feature)
        i1.precomputed_embeddings = ipc(i1.precomputed_embeddings)
        seen, orig = [], _TM._prepare_mm_features_for_dispatch
        with patch.object(_TM, "_prepare_mm_features_for_dispatch", record):
            recv, allocs = self._dispatch(out)
        r0, r1 = recv.mm_inputs.mm_items
        ok = isinstance(r0.feature, Ipc) and isinstance(r1.precomputed_embeddings, Ipc)
        self.assertEqual((allocs, len(seen), seen[0] is out, ok), (0, 1, True, True))
        orig_pad = req_types.MultimodalDataItem.set_pad_value
        with patch.object(req_types.MultimodalDataItem, "set_pad_value", set_inc):
            for attr in ("identity", "pad_value"):
                drop = ((out := self._output()).mm_items[0], attr)
                self.assertIsNone(getattr(run_mixed(out, 1), attr))

    def test_scheduler_reuses_tokenizer_identity(self):
        """Prefix and embedding-cache keys stay main's, and no rank hashes again.

        The reference run sends no identity, as old payloads do; the receiver hashes.
        """
        resolve = identity_module.resolve_multimodal_item_identity
        hasher = hash_executor.MultimodalHashExecutor
        start = hasher.start_host_identities

        def start_and_finish(executor, mm_inputs):
            # Dispatch only takes finished hashes; make every one finish first.
            # A CI container often has no CPU to spare, which turns the pass off.
            executor._background_threads = executor._background_threads or 4
            start(executor, mm_inputs)
            pending = mm_inputs.__dict__.get(hash_executor._PENDING_IDENTITIES)
            if pending is not None:
                pending.future.result()

        def receive(items, placement):
            out = _OUT(input_ids=list(range(12)), mm_items=copy.deepcopy(items))
            with placement:
                recv, _ = self._dispatch(out, disaggregation_mode="null")
            calls = []

            def counted(**kwargs):
                calls.append(kwargs)
                return resolve(**kwargs)

            with patch.object(identity_module, _RESOLVE, counted):
                mm = req_types.MultimodalInputs.from_processor_output(recv.mm_inputs)
            return mm.mm_items, len(calls)

        for name, items in _production_layouts().items():
            for use_pickle in (True, False):
                receiver_hashes = patch.object(hasher, "start_host_identities", Mock())
                tokenizer_hashes = patch.object(
                    hasher, "start_host_identities", start_and_finish
                )
                with (
                    self.subTest(model=name, pickle_ipc=use_pickle),
                    patch.object(io_struct, "_USE_PICKLE_IPC", use_pickle),
                ):
                    ref, ref_hashes = receive(items, receiver_hashes)
                    got, hashes = receive(items, tokenizer_hashes)
                    unhashed = sum(it.identity is None for it in items)
                    self.assertEqual((ref_hashes, hashes), (unhashed, 0))
                    for it, exp in zip(got, ref, strict=True):
                        self.assertEqual(it.processor_fingerprint, _FP)
                        self.assertEqual(it.identity, exp.identity)
                        self.assertEqual(it.pad_values, exp.pad_values)

    def test_ineligible_opt_in_and_draft_resolution(self):
        opt, po = "supports_pd_decode_metadata_only_mm_inputs", patch.object
        clss = (getattr(glm5_next, _TARGET), getattr(glm5_next_nextn, _NEXTN))
        self.assertTrue(all(vars(c).get(opt) is True for c in clss))
        for k, vs in (("room", (None, 0)), ("host", (None, FAKE_BOOTSTRAP_HOST))):
            for v in vs:
                self._assert_kept(**{k: v})
        for r in ({"session_id": "s1"}, {"session_params": {"id": "s1"}}):
            self._assert_kept(req_kw=r)
        self._assert_kept(req_kw={"need_wait_for_mm_inputs": True})
        ea, fa = {"speculative_algorithm": "EAGLE"}, (ModelConfig, "from_server_args")
        with po(*fa, side_effect=AssertionError):
            for opts in (
                {"disaggregation_mode": "null"},
                {"disaggregation_mode": "prefill"},
                {"disaggregation_transfer_backend": "fake"},
                {"language_only": True, "encoder_transfer_backend": "zmq_to_scheduler"},
                {"enable_pd_role_switch": True},
                {"speculative_algorithm": "STANDALONE"},
                {"arch": "MllamaForConditionalGeneration"},
                {"impl": _MI.TRANSFORMERS},
            ):
                self._assert_kept(**(ea | opts))
            with envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.override("custom_mm_pkg"):
                self._assert_kept(**ea)
            with envs.SGLANG_MM_BUFFER_SIZE_MB.override(64):
                self._assert_kept(**ea)
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        c = dict(model_type="llama", architectures=[_TARGET], hidden_size=128)
        c |= dict(intermediate_size=256, num_attention_heads=4, num_hidden_layers=1)
        c |= dict(kv_lora_rank=16, qk_nope_head_dim=32, qk_rope_head_dim=16)
        (d / "config.json").write_text(json.dumps(c))
        (d / "draft.json").write_text(json.dumps({**c, "architectures": [_DRAFT]}))
        base = dict(model_path=str(d), speculative_draft_model_path=str(d))
        base |= dict(revision="main", speculative_draft_model_revision="main")
        self._assert_stripped(**(base | ea))
        for arch, kw in ((_TARGET, {}), (_NEXTN, base | ea)):
            for cls in (_PLAIN, _SUB):
                with patch.dict(registry.ModelRegistry.models, {arch: cls}):
                    self._assert_kept(**kw)
        c = NS(architectures=[_NEXTN])
        dm = NS(hf_config=c, hf_text_config=c, model_impl=_MI.SGLANG, quantization=None)
        dk = dict(model_path="t", revision="r", speculative_draft_model_path="d")
        dk |= dict(speculative_draft_model_revision="dr", **ea)
        with po(*fa, return_value=dm) as mf:
            self._assert_stripped(**dk)
        keys = ("model_path", "model_revision", "is_draft_model")
        self.assertEqual([mf.call_args.kwargs[k] for k in keys], ["d", "dr", True])
        dec = base | {"decrypted_draft_config_file": "draft.json"}
        for alg in ("EAGLE", "EAGLE3"):
            self._assert_kept(speculative_algorithm=alg, **dec)
            with patch.dict(registry.ModelRegistry.models, {_DRAFT: _OPT}):
                self._assert_stripped(speculative_algorithm=alg, **dec)
        for err in (ImportError, OSError, RuntimeError, ValueError):
            with po(*fa, side_effect=err("x")):
                self._assert_kept(**ea)
        with po(*fa, side_effect=TypeError("b")), self.assertRaises(TypeError):
            self._dispatch(self._output(), **ea)


if __name__ == "__main__":
    unittest.main()
