"""Unit tests for caller multimodal routing labels on KV events.

`mm_routing_labels` gives one opaque label to each media input, matched to the
processed items within each media type. SGLang keeps its own item identity: a
label never changes hashes, pad values or reuse. In the "dynamo" KV event
format, the recorder maps each labeled item's pad values to the first label
seen and reports per-block `[start, length, label]` runs on BlockStored
(`mm_routing_spans`), so an external router can translate those blocks into
its own routing representation. The default format ignores labels.
"""

import functools
import unittest
from array import array
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import BlockStored, EventBatch
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

X = (11_000_000_001, 12_000_000_002, 13_000_000_003, 14_000_000_004)
Y = (21_000_000_001, 22_000_000_002, 23_000_000_003, 24_000_000_004)
LABEL_U = "9e3779b97f4a7c15"
LABEL_V = "0123456789abcdef"


def item_tokens(values, count, offset=0):
    return [values[(offset + index) % len(values)] for index in range(count)]


def stored(block_hash, parent, token_ids, spans=None):
    return BlockStored(
        block_hashes=[block_hash],
        parent_block_hash=parent,
        token_ids=token_ids,
        block_size=len(token_ids),
        lora_id=None,
        mm_routing_spans=spans,
    )


class TestMmRoutingLabels(CustomTestCase):
    def setUp(self):
        self._saved = events.MM_ROUTING_LABELS
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=8)
        self.registry = events.MM_ROUTING_LABELS

    def tearDown(self):
        events.MM_ROUTING_LABELS = self._saved

    def test_spans_mark_labeled_runs_per_block(self):
        self.registry.register(X, LABEL_U)
        self.registry.register(Y, LABEL_V)
        block0 = list(range(100, 110)) + item_tokens(X, 6)
        block1 = item_tokens(X, 10, offset=6) + item_tokens(Y, 6)
        self.assertEqual(
            events.mm_routing_spans(block0 + block1, 16, 2),
            [[(10, 6, LABEL_U)], [(0, 10, LABEL_U), (10, 6, LABEL_V)]],
        )

    def test_skipped_text_blocks_keep_block_alignment(self):
        # Rust tree core events cover several blocks; text blocks skip the
        # scan but still report an empty span list in their position.
        self.registry.register(X, LABEL_U)
        text = list(range(100, 116))
        self.assertEqual(
            events.mm_routing_spans(text + item_tokens(X, 16) + text, 16, 3),
            [[], [(0, 16, LABEL_U)], []],
        )

    def test_processor_output_registers_labels_after_msgpack(self):
        # Processor finalization can change pad values before tokenizer IPC;
        # event labels must use the final identity and survive the transfer.
        labeled = MultimodalDataItem(
            modality=Modality.IMAGE, hash=0xDEADBEEF, routing_label=LABEL_U
        )
        unlabeled = MultimodalDataItem(modality=Modality.IMAGE, hash=0xFEEDFACE)
        labeled.set_pad_value()
        initial_padding = labeled.padding_values()
        fingerprint = "sha256:" + "12" * 32
        labeled.bind_processor_fingerprint(fingerprint)
        final_identity, final_padding = labeled.identity, labeled.padding_values()
        self.assertNotEqual(initial_padding, final_padding)
        req = TokenizedGenerateReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=MultimodalProcessorOutput(mm_items=[labeled, unlabeled]),
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            mm_routing_labels={"image": [LABEL_U, ""]},
        )
        decoded = msgpack_decode(msgpack_encode(req))
        self.assertEqual(decoded.mm_routing_labels, {"image": [LABEL_U, ""]})
        events.enable_mm_routing_labels()
        mm_inputs = MultimodalInputs.from_processor_output(decoded.mm_inputs)
        labeled, unlabeled = mm_inputs.mm_items
        self.assertEqual(labeled.routing_label, LABEL_U)
        self.assertEqual(labeled.processor_fingerprint, fingerprint)
        self.assertEqual(labeled.identity, final_identity)
        self.assertEqual(labeled.padding_values(), final_padding)
        self.assertIsNone(unlabeled.routing_label)
        for value in labeled.padding_values():
            self.assertEqual(self.registry.get(value), LABEL_U)
        for value in initial_padding:
            self.assertIsNone(self.registry.get(value))
        for value in unlabeled.padding_values():
            self.assertIsNone(self.registry.get(value))

    def test_label_does_not_change_item_identity(self):
        labeled = MultimodalDataItem(
            modality=Modality.IMAGE, hash=0xDEADBEEF, routing_label=LABEL_U
        )
        plain = MultimodalDataItem(modality=Modality.IMAGE, hash=0xDEADBEEF)
        for item in (labeled, plain):
            item.bind_processor_fingerprint("sha256:" + "12" * 32)
            item.set_pad_value()
        self.assertEqual(labeled.hash, plain.hash)
        self.assertEqual(labeled.cache_key, plain.cache_key)
        self.assertEqual(labeled.padding_values(), plain.padding_values())

    def test_batched_labels_follow_each_request(self):
        req = GenerateReqInput(
            text=["one", "two"],
            image_data=[["a"], ["b", "c"]],
            mm_routing_labels=["01", ["02", "03"]],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].mm_routing_labels, ["01"])
        self.assertEqual(req[1].mm_routing_labels, ["02", "03"])

    def test_parallel_samples_keep_labels_with_all_media(self):
        req = GenerateReqInput(
            text="Compare these",
            image_data=["a.jpg", "b.jpg"],
            video_data=["a.mp4", "b.mp4"],
            audio_data=["a.wav", "b.wav"],
            mm_routing_labels=["I1", "I2", "V1", "V2", "A1", "A2"],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        for sample in (req[0], req[1]):
            self.assertEqual(sample.image_data, ["a.jpg", "b.jpg"])
            self.assertEqual(sample.video_data, ["a.mp4", "b.mp4"])
            self.assertEqual(sample.audio_data, ["a.wav", "b.wav"])
            self.assertEqual(
                sample.mm_routing_labels_by_modality(),
                {"image": ["I1", "I2"], "video": ["V1", "V2"], "audio": ["A1", "A2"]},
            )

    def test_encoder_items_in_prompt_order_get_their_own_labels(self):
        # Encoder disaggregation builds items in prompt order across types:
        # video, image, video, image. Each still gets its own label.
        image, video, start, end = 7, 8, 5, 6
        processor = SimpleNamespace(
            IM_TOKEN_ID=image,
            VIDEO_TOKEN_ID=video,
            IM_START_TOKEN_ID=start,
            IM_END_TOKEN_ID=end,
            spatial_merge_size=1,
        )
        processor.build_input_ids = functools.partial(
            BaseMultimodalProcessor.build_input_ids, processor
        )
        prompt = [1, start, video, end, 2, start, image, end] * 2
        output = BaseMultimodalProcessor.get_mm_data(
            processor,
            prompt,
            {Modality.IMAGE: torch.zeros(6, 2), Modality.VIDEO: torch.zeros(8, 2)},
            img_grid_thw=torch.tensor([[1, 1, 2], [1, 2, 2]]),
            video_grid_thw=torch.tensor([[1, 2, 2], [1, 1, 4]]),
        )
        self.assertEqual(
            [item.modality for item in output.mm_items],
            [Modality.VIDEO, Modality.IMAGE] * 2,
        )
        events.attach_mm_routing_labels(
            output.mm_items, {"image": ["I1", "I2"], "video": ["V1", "V2"]}
        )
        self.assertEqual(
            [item.routing_label for item in output.mm_items], ["V1", "I1", "V2", "I2"]
        )

    @staticmethod
    def _mk_item(modality, **kw):
        return MultimodalDataItem(modality=modality, **kw)

    @staticmethod
    def _mm_out(ids, items):
        return MultimodalProcessorOutput(
            input_ids=list(ids), mm_items=items, im_token_id=99, video_token_id=99
        )

    @staticmethod
    def _make_req(rid, padded, mm_inputs, bind=False):
        req = Req(rid, "", padded, SamplingParams())
        req.multimodal_inputs = mm_inputs
        if bind:
            req.bind_multimodal_cache_namespace()
        return req

    @staticmethod
    def _sim_cache(page_size):
        cache = RadixCache.create_simulated(
            page_size=page_size,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
        )
        cache.take_events()
        return cache

    def _stored(self, req, padded, cache=None, page_size=8):
        cache = cache or self._sim_cache(page_size)
        cache.insert(InsertParams(key=RadixKey.from_req(req, padded), value=None))
        return [e for e in cache.take_events() if isinstance(e, BlockStored)]

    def test_video_slice_groups_keep_labels_off_cache_keys(self):
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        ids = array("q", [1, 99, 2, 99, 3, 99, 4, 99])
        V, I, mk = Modality.VIDEO, Modality.IMAGE, self._mk_item
        items = [
            mk(m, hash=i + 1, offsets=[(2 * i + 1, 2 * i + 1)], routing_group_index=g)
            for i, (m, g) in enumerate([(V, 0), (V, 0), (I, None), (V, None)])
        ]
        keys = [i.cache_key for i in items]
        events.attach_mm_routing_labels(
            items, {"image": ["image"], "video": [LABEL_U, LABEL_V]}
        )
        lbls = [i.routing_label for i in items]
        self.assertEqual(lbls, [LABEL_U, LABEL_U, "image", LABEL_V])
        for i, item in enumerate(items):
            item.clear_identity()
            item.hash = i + 1
        self.assertEqual([i.cache_key for i in items], keys)
        out = self._mm_out(ids, items)
        wire_kw = dict(
            input_text="",
            input_ids=ids,
            input_embeds=None,
            mm_inputs=out,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        wire = TokenizedGenerateReqInput(**wire_kw)
        dec = msgpack_decode(msgpack_encode(wire)).mm_inputs
        groups = [i.routing_group_index for i in dec.mm_items]
        self.assertEqual(groups, [0, 0, None, None])
        from_out = MultimodalInputs.from_processor_output
        pre, dec_mm = from_out(out), from_out(dec)
        padded = pad_mm_tokens(ids, dec_mm)
        self.assertEqual(pad_mm_tokens(ids, pre), padded)
        self.assertEqual(list(ids), out.input_ids)
        self.assertEqual([i.cache_key for i in dec_mm.mm_items], keys)
        salts = [self._make_req("g", padded, x, True).cache_salt for x in (pre, dec_mm)]
        self.assertEqual(*salts)
        # Split slices stay out of the global pad_value -> label registry.
        pvals = [v for x in dec_mm.mm_items[:2] for v in x.padding_values()]
        self.assertTrue(all(events.MM_ROUTING_LABELS.get(v) is None for v in pvals))
        evts = self._stored(self._make_req("radix", padded, dec_mm), padded)
        got = [s for e in evts for s in (e.mm_routing_spans or [])]
        want = [[(1, 1, LABEL_U), (3, 1, LABEL_U), (5, 1, "image"), (7, 1, LABEL_V)]]
        self.assertEqual(got, want)

    def test_shared_opening_slice_and_single_slice_video_isolation(self):
        from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor

        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        mk, from_out = self._mk_item, MultimodalInputs.from_processor_output

        def build_req(pfx, specs):
            toks, items, labels = [pfx], [], []
            for g, (lbl, hashes) in enumerate(specs):
                labels.append(lbl)
                for h in hashes:
                    s = len(toks)
                    toks.extend([99, 99, 99, 99, 7])
                    it = mk(Modality.VIDEO, hash=h, offsets=[(s, s + 3)])
                    it.routing_group_index = g
                    items.append(it)
            events.attach_mm_routing_labels(items, {"video": labels})
            mm = from_out(self._mm_out(toks, items))
            pad = pad_mm_tokens(array("q", toks), mm)
            return self._make_req(f"occ-{pfx}", pad, mm, True), pad, mm

        ra, pa, mma = build_req(10, [(LABEL_U, [101, 202])])
        rb, pb, mmb = build_req(20, [(LABEL_V, [101, 303])])
        a0, b0 = mma.mm_items[0], mmb.mm_items[0]
        self.assertEqual(a0.cache_key, b0.cache_key)
        self.assertEqual(a0.padding_values(), b0.padding_values())

        cache = self._sim_cache(1)

        def spans_of(req, pad):
            evts = self._stored(req, pad, cache=cache)
            return [
                (i, sp)
                for e in evts
                for i, blk in enumerate(e.mm_routing_spans or [])
                for sp in blk
            ]

        self.assertEqual({s[2] for _, s in spans_of(ra, pa)}, {LABEL_U})
        want_b = [(p, (0, 1, LABEL_V)) for p in (1, 2, 3, 4, 6, 7, 8, 9)]
        self.assertEqual(spans_of(rb, pb), want_b)
        r2, p2, _ = build_req(30, [(LABEL_U, [101, 202]), (LABEL_V, [101, 303])])
        by_pos = {i: s[2] for i, s in spans_of(r2, p2)}
        self.assertEqual((by_pos[1], by_pos[11]), (LABEL_U, LABEL_V))

        # Single-slice (t==1) glm5_next video gets routing_group_index=0 and stays out
        # of the global registry so an unlabeled 2-slice video sharing it emits None.
        proc = object.__new__(Glm4vImageProcessor)
        vc = SimpleNamespace(spatial_merge_size=2, out_hidden_size=1 << 26)
        proc.hf_config = SimpleNamespace(model_type="glm5_next", vision_config=vc)
        proc.processor_fingerprint, proc._pixel_values_dtype = (
            "sha256:" + "12" * 32,
            None,
        )
        px = torch.arange(24, dtype=torch.float32).reshape(8, 3)

        def split(feat, offs, t):
            from sglang.srt.environ import envs

            g = {"video_grid_thw": torch.tensor([[t, 2, 4]])}
            it = mk(Modality.VIDEO, feature=feat, offsets=offs, model_specific_data=g)
            with (
                envs.SGLANG_GLM5_NEXT_VISION_MAX_PATCHES.override(131072),
                envs.SGLANG_VLM_CACHE_SIZE_MB.override(100),
            ):
                return proc._postprocess_mm_items_before_transport([it], images=[])

        (single,) = split(px, [(1, 2)], 1)
        self.assertEqual(single.routing_group_index, 0)
        events.attach_mm_routing_labels([single], {"video": [LABEL_U]})
        s_mm = from_out(self._mm_out([1, 99, 99, 2], [single]))
        p_single = s_mm.mm_items[0].padding_values()
        self.assertTrue(all(events.MM_ROUTING_LABELS.get(v) is None for v in p_single))
        ids2 = [3, 99, 99, 4, 99, 99]
        it2 = split(torch.cat([px, px + 100], dim=0), [(1, 2), (4, 5)], 2)
        mm2 = from_out(self._mm_out(ids2, it2))
        self.assertEqual(mm2.mm_items[0].padding_values(), p_single)
        pad2 = pad_mm_tokens(array("q", ids2), mm2)
        evts2 = self._stored(self._make_req("u2", pad2, mm2), pad2, page_size=2)
        self.assertTrue(all(e.mm_routing_spans is None for e in evts2))

    def test_l3_prefetch_and_buffer_mode_preserve_sliced_mm_routing_spans(self):
        import importlib.util
        import sys
        from types import ModuleType
        from unittest import mock

        from sglang.srt.mem_cache import unified_radix_cache as urc
        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
        from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity

        ns, mk = SimpleNamespace, self._mk_item
        specs = [((4, 11), LABEL_U), ((12, 15), LABEL_V)]
        items = [
            mk(Modality.VIDEO, offsets=[o], routing_label=l, routing_group_index=g)
            for g, (o, l) in enumerate(specs)
        ]
        req = ns(multimodal_inputs=MultimodalInputs(mm_items=items))
        self.assertEqual(events.req_mm_routing_spans(req, 16), ())
        events.enable_mm_routing_labels()
        full = ((4, 12, LABEL_U), (12, 16, LABEL_V))
        self.assertEqual(events.req_mm_routing_spans(req, 16), full)
        self.assertEqual(events.req_mm_routing_spans(req, 10), ((4, 10, LABEL_U),))

        h = CacheRequestHandle(rid="prefetch-trim", attempt_id=0)
        pfx, sfx = list(range(100, 104)), list(range(104, 116))
        sliced = events.slice_mm_routing_spans(full, 4, 16)
        pkey = RadixKey(array("q", sfx), mm_routing_spans=sliced)
        self.assertEqual(pkey.mm_routing_spans, ((0, 8, LABEL_U), (8, 12, LABEL_V)))
        idx, cache = (
            torch.zeros(12, dtype=torch.int64),
            object.__new__(urc.UnifiedRadixCache),
        )
        ctx = {h: (pfx, None, None, MediaPrefixIdentity())}
        cache.tree_core, cache.ongoing_prefetch = ns(page_size=4), {}
        cache.buffer_pipeline = ns(_prefetch_prefix_ctx=ctx)
        cache.cache_controller = ns(trim_prefetch_full_head=lambda op, trim: None)
        op = ns(storage_start=4, sidecar_hash_values=None)
        trimmed, rem, _ = cache._trim_buffer_prefetch_full_head(
            h, urc._OngoingPrefetch(1, pkey, idx, op, None, {}), op, 8, 12
        )
        t_spans = trimmed.prefetch_key.mm_routing_spans
        self.assertEqual((rem, t_spans), (8, ((0, 4, LABEL_U), (4, 8, LABEL_V))))

        pipe = object.__new__(BufferModePipeline)
        pipe._cache = ns(page_size=4, tree_core=ns(is_eagle=False))
        pipe._prefetch_prefix_ctx, pipe._prefetch_routing_spans = {}, {}
        st_info = urc._OngoingPrefetch(1, pkey, idx, ns(id=7), None, {})
        staged = pipe._build_staged_prefetch(
            h, st_info, pfx, 12, ["h0", "h1", "h2"], [], 12, mm_routing_spans=full
        )
        fb = pipe._build_staged_prefetch(h, st_info, pfx, 8, ["h0", "h1"], [], 8)
        self.assertEqual(staged.mm_routing_spans, full)
        self.assertEqual(fb.mm_routing_spans, ((4, 12, LABEL_U),))

        m1 = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
        m1.LMCacheExternalFlow = m1.LMCachePendingStore = ns
        m2 = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
        m2.UnifiedLMCacheMPConnector = object
        with mock.patch.dict(sys.modules, {m1.__name__: m1, m2.__name__: m2}):
            sp = importlib.util.find_spec(
                "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache"
            )
            lm_mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(lm_mod)
        lmc = object.__new__(lm_mod.LMCacheUnifiedRadixCache)
        tc = ns(
            page_size=4, is_eagle=False, prefetch_anchor_info=lambda _: (None, None)
        )
        conn = ns(build_cache_salt=lambda s, _: s, submit_lookup=lambda *a, **k: "tok")
        lmc._external_flows, lmc.tree_core, lmc.lmcache_connector = {}, tc, conn
        lmc.prefetch_from_storage(
            h, 1, sfx, matched_prefix_tokens=pfx, mm_routing_spans=full
        )
        fk = lmc._external_flows[h.rid].key
        self.assertEqual(fk.mm_routing_spans, full)
        self.assertEqual(fk[:12].mm_routing_spans, ((4, 12, LABEL_U),))

    def test_rust_tree_core_occurrence_spans_repeat_evict_and_exception(self):
        import importlib
        import sys
        import types

        from sglang.srt.disaggregation.kv_events import StorageMedium

        ns = SimpleNamespace
        mk_ipb = ns(InsertParamsBinding=lambda **kw: ns(**kw))
        adapter_name = "sglang.srt.mem_cache.rust_tree_core.adapter"
        ext_name = "sglang.srt.mem_cache.rust_tree_core.extension"
        if adapter_name not in sys.modules:
            stub = types.ModuleType(ext_name)
            stub.bindings = mk_ipb
            sys.modules[ext_name] = stub
            self.addCleanup(sys.modules.pop, adapter_name, None)
            self.addCleanup(sys.modules.pop, ext_name, None)
        rust_adapter = importlib.import_module(adapter_name)

        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        s0, s1 = list(X), list(Y)
        s2 = [31_000_000_001, 32_000_000_002, 33_000_000_003, 34_000_000_004]
        text, alt, CPU = [1, 2, 3, 4], [5, 6, 7, 8], StorageMedium.CPU
        u4, v4 = [(0, 4, LABEL_U)], [(0, 4, LABEL_V)]
        q, steps, fail, take_calls = [], [], [False], [0]

        def take():
            take_calls[0] += 1
            out, q[:] = list(q), []
            return out

        def res_ns(**kw):
            base = dict(
                last_device_node=1, mamba_exist=False, host_insert_dropped=False
            )
            return ns(**base, cache_actions=[], **kw)

        def begin(_p=None):
            if fail[0]:
                fail[0] = False
                raise RuntimeError("injected insert failure")
            evts, pfx = steps.pop(0)
            q.extend(evts)
            ex = dict(swa_branch_inserted=False, rotation_tail_declined=False)
            r = (
                None
                if pfx is None
                else res_ns(prefix_len=pfx, adopted_ranges=None, **ex)
            )
            return ns(actions=[], result=r)

        def ins_host(*_a, **_kw):
            evts, pfx, node = steps.pop(0)
            q.extend(evts)
            return res_ns(prefix_len=pfx, total_len=pfx, inserted_host_node=node)

        def st(h, p, t, med=StorageMedium.GPU):
            return ("block_stored", h, p, t, 4, med.value) + (None,) * 4 + (False,)

        def rm(h, med=StorageMedium.GPU):
            return ("block_removed", h, med.value, None)

        binding = ns(take_events=take, begin_insert=begin, resume_insert=begin)
        binding.insert_host = ins_host
        core = object.__new__(rust_adapter.RustUnifiedTreeCore)
        rec = rust_adapter._RustKVCacheEventRecorder(
            binding, True, 4, events.KvEventLoraNames(), dynamo_format=True
        )
        core._binding, core._bindings, core._family_slot_ids = binding, mk_ipb, {}
        core._ids = ns(core=lambda x: x, tree=lambda x: x)
        core._emit_request_cache_salt, core._page_size = False, 4
        core.device, core._active_insert_key, core.kv_events = (
            torch.device("cpu"),
            None,
            rec,
        )

        def rk(toks, spans=()):
            return RadixKey(array("q", toks), mm_routing_spans=spans)

        def run_ins(key, *step_list, take_evts=True):
            steps.extend(step_list)
            core.begin_insert(InsertParams(key=key, value=None))
            for _ in step_list[1:]:
                core.resume_insert()
            return core.take_events() if take_evts else None

        def run_host(key, evts, pfx, node):
            steps.append((evts, pfx, node))
            n = len(key)
            hashes = [f"h{i}" for i in range(n // 4)]
            core.insert_host(1, key, torch.zeros(n, dtype=torch.int64), hashes)
            return core.take_events()

        # (i) Shared opening slice across Video A / B + HiCache backup/reload.
        key_a = rk(text + s0 + s1, ((4, 12, LABEL_U),))
        key_b = rk(alt + s0 + s2, ((4, 12, LABEL_V),))
        sa = ([st([100, 101, 102], None, text + s0 + s1)], 0)
        sb = ([st([200, 201, 202], None, alt + s0 + s2)], 0)
        run_ins(key_a, sa, take_evts=False)
        run_ins(key_b, sb, take_evts=False)
        q.extend([st([201], 200, s0, CPU), rm([201]), st([201], 200, s0)])
        evts = core.take_events()
        got = [evts[i].mm_routing_spans for i in (0, 1, 2, 4)]
        self.assertEqual(got, [[[], u4, u4], [[], v4, v4], [v4], [v4]])

        # (ii) Repeated opening slice S0 at [0,4) and [8,12) + resume & insert_host.
        run_ins(rk(s0 + s1, ((0, 8, LABEL_U),)), ([st([300, 301], None, s0 + s1)], 0))
        rep_key = rk(s0 + s1 + s0 + s2, ((0, 8, LABEL_U), (8, 16, LABEL_V)))
        rep = run_ins(rep_key, ([st([302], 301, s0)], None), ([st([303], 302, s2)], 12))
        self.assertEqual([e.mm_routing_spans for e in rep], [[v4], [v4]])
        hs = [st([302, 303], 301, s0 + s2, CPU)]
        (host_evt,) = run_host(rk(s0 + s2, ((0, 8, LABEL_V),)), hs, 0, 9)
        self.assertEqual(host_evt.mm_routing_spans, [v4, v4])

        # (iii) Live CPU-backed [201] unevicted by unlabeled insert keeps LABEL_V.
        q.append(rm([201]))
        live = run_ins(rk(alt + s0 + s2), ([st([201], 200, s0)], 12))
        self.assertEqual(live[-1].mm_routing_spans, [v4])
        self.assertIn(201, core.kv_events._block_routing_spans)

        # (iv) insert_host with 2 uncoalesced events uses first_stored_idx offset.
        m_key = rk(s0 + s1 + s2, ((4, 8, LABEL_U), (8, 12, LABEL_V)))
        ms = [st([401], 301, s1, CPU), st([402], 401, s2, CPU)]
        self.assertEqual(
            [e.mm_routing_spans for e in run_host(m_key, ms, 4, 11)], [[u4], [v4]]
        )

        # (v) Coalesced [unevict + new_leaf] vs full-match unevict without parent.
        c_key = rk(text + s0 + s1 + s2, ((4, 8, LABEL_U), (8, 16, LABEL_V)))
        (coal_evt,) = run_ins(c_key, ([st([502, 503], 999, s1 + s2)], 12))
        self.assertEqual(coal_evt.mm_routing_spans, [v4, v4])
        (full_match_evt,) = run_ins(c_key, ([st([501], 998, s0)], 16))
        self.assertIsNone(full_match_evt.mm_routing_spans)

        # (vi) Eviction from last resident tier clears stale spans & _block_depth.
        q.append(rm([100, 101, 102]))
        unlbl = [st([100, 101, 102], None, text + s0 + s1)]
        self.assertIsNone(run_ins(rk(text + s0 + s1), (unlbl, 0))[-1].mm_routing_spans)
        q.append(rm([102]))
        core.take_events()
        self.assertNotIn(102, core.kv_events._block_depth)

        # (vii) Exception during begin_insert clears _active_insert_key.
        fail[0] = True
        with self.assertRaisesRegex(RuntimeError, "injected insert failure"):
            core.begin_insert(InsertParams(key=key_a, value=None))
        self.assertIsNone(core._active_insert_key)

        # (viii) Unrelated text insert does not eagerly drain even with labeled blocks resident.
        before_takes = take_calls[0]
        run_ins(rk(text), ([st([600], None, text)], 0), take_evts=False)
        self.assertEqual(take_calls[0], before_takes)
        self.assertEqual(len(core.take_events()), 1)

        # (ix) Text-only / non-MM Dynamo recorder skips _block_depth bookkeeping.
        txt_rec = rust_adapter._RustKVCacheEventRecorder(
            binding,
            True,
            4,
            events.KvEventLoraNames(),
            dynamo_format=True,
            track_mm_routing_spans=False,
        )
        q.append(st([700, 701], None, text + alt))
        self.assertEqual(len(txt_rec.take()), 1)
        self.assertEqual((txt_rec._block_depth, txt_rec._block_depth_mediums), ({}, {}))

    def test_pp_buffer_prefetch_ticket_preserves_gpu_block_stored_spans(self):
        import queue
        import threading

        from sglang.srt.mem_cache import unified_radix_cache as urc
        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        cc = object.__new__(HybridCacheController)
        cc.pp_prefetch_command_group = object()
        cc.storage_config = SimpleNamespace(pp_rank=0)
        cc.pp_prefetch_state_lock = threading.Lock()
        cc.pp_prefetch_states, cc.pp_prefetch_decisions = {}, {}
        cc.pp_prefetch_command_queue = queue.Queue()
        h = CacheRequestHandle(rid="pp-ticket", attempt_id=0)
        pfx, sfx = [1, 2, 3, 4], list(X) + list(Y)
        pkey = RadixKey(
            array("q", sfx), mm_routing_spans=((0, 4, LABEL_U), (4, 8, LABEL_V))
        )
        cc.submit_prefetch(h, pkey, None, None, pfx, None)
        ticket = cc.pp_prefetch_command_queue.get_nowait()
        self.assertEqual(ticket.prefetch_key.mm_routing_spans, pkey.mm_routing_spans)
        pipe = object.__new__(BufferModePipeline)
        pipe._cache = SimpleNamespace(
            page_size=4, tree_core=SimpleNamespace(is_eagle=False)
        )
        info = urc._OngoingPrefetch(
            1,
            ticket.prefetch_key,
            torch.zeros(8, dtype=torch.int64),
            SimpleNamespace(id=1),
            None,
            {},
        )
        staged = pipe._build_staged_prefetch(h, info, pfx, 8, ["h0", "h1"], [], 8)
        cache = self._sim_cache(4)
        cache.insert(
            InsertParams(
                key=RadixKey(
                    staged.key_tokens, mm_routing_spans=staged.mm_routing_spans
                ),
                value=None,
            )
        )
        evts = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        got = [s for e in evts for s in (e.mm_routing_spans or [])]
        self.assertEqual(got, [[], [(0, 4, LABEL_U)], [(0, 4, LABEL_V)]])

    def test_ungrouped_image_keeps_first_label_wins_and_match_only_skips_spans(self):
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        cache = self._sim_cache(4)
        for idx, (pfx, lbl) in enumerate(((10, LABEL_U), (20, LABEL_V))):
            item = self._mk_item(
                Modality.IMAGE, hash=77, offsets=[(1, 2)], routing_label=lbl
            )
            mm = MultimodalInputs.from_processor_output(
                self._mm_out([pfx, 99, 99, 3], [item])
            )
            pad = pad_mm_tokens(array("q", [pfx, 99, 99, 3]), mm)
            req = self._make_req(f"img-{idx}", pad, mm)
            self.assertEqual(RadixKey.from_req(req, pad).mm_routing_spans, ())
            evts = self._stored(req, pad, cache=cache)
            self.assertEqual(evts[0].mm_routing_spans, [[(1, 2, LABEL_U)]])

        # Match-only RadixKey.from_req skips walking grouped video slices.
        g_item = self._mk_item(
            Modality.VIDEO,
            hash=88,
            offsets=[(1, 2)],
            routing_label=LABEL_V,
            routing_group_index=0,
        )
        g_mm = MultimodalInputs.from_processor_output(
            self._mm_out([1, 99, 99, 2], [g_item])
        )
        g_pad = pad_mm_tokens(array("q", [1, 99, 99, 2]), g_mm)
        g_req = self._make_req("vid-match", g_pad, g_mm)
        self.assertEqual(
            RadixKey.from_req(
                g_req, g_pad, include_routing_spans=False
            ).mm_routing_spans,
            (),
        )
        self.assertEqual(
            RadixKey.from_req(g_req, g_pad).mm_routing_spans, ((1, 3, LABEL_V),)
        )

    def test_page_stores_advances_span_cursor_across_pages(self):
        from sglang.srt.disaggregation.kv_events import StorageMedium

        class CountingSpans:
            def __init__(self, data):
                self._data, self.reads = data, 0

            def __len__(self):
                return len(self._data)

            def __bool__(self):
                return bool(self._data)

            def __getitem__(self, idx):
                self.reads += 1
                return self._data[idx]

        spans = CountingSpans(tuple((2 * i, 2 * i + 2, f"lbl-{i}") for i in range(16)))
        toks = array("q", [events.MM_PAD_SHIFT_VALUE + i for i in range(32)])
        node = SimpleNamespace(
            key=RadixKey(toks, mm_routing_spans=spans),
            parent=None,
            hash_value=[f"{i:016x}" for i in range(16)],
        )
        rec = events.KVCacheEventRecorder(enabled=True, page_size=2, dynamo_format=True)
        evts = list(
            rec._page_stores(
                node, medium=StorageMedium.GPU, session_id=None, routing_spans=True
            )
        )
        self.assertEqual(
            [e.mm_routing_spans for e in evts],
            [[[(0, 2, f"lbl-{i}")]] for i in range(16)],
        )
        # Cursor avoids O(P*S) rescanning (62 reads vs 151 without cursor).
        self.assertLessEqual(spans.reads, 64)

    def test_radix_cache_insert_reports_spans_in_the_dynamo_format(self):
        # The real producer path: insert -> record_store -> BlockStored spans.
        # The default format reports none, even for a labeled item.
        self.registry.register(X, LABEL_U)
        tokens = list(range(100, 110)) + item_tokens(X, 22)
        for dynamo_format, expected in (
            (True, [[(10, 6, LABEL_U)], [(0, 16, LABEL_U)]]),
            (False, [[], []]),
        ):
            with self.subTest(dynamo_format=dynamo_format):
                cache = RadixCache.create_simulated(
                    page_size=16,
                    enable_kv_cache_events=True,
                    dynamo_kv_event_format=dynamo_format,
                )
                cache.take_events()
                cache.insert(InsertParams(key=RadixKey(tokens), value=None))
                stored = [e for e in cache.take_events() if isinstance(e, BlockStored)]
                spans = [
                    block_spans
                    for event in stored
                    for block_spans in (
                        event.mm_routing_spans or [[]] * len(event.block_hashes)
                    )
                ]
                self.assertEqual(spans, expected)

    def test_coalescing_long_chains_keeps_spans_aligned(self):
        recorder = events.KVCacheEventRecorder(enabled=True, page_size=1)
        recorder.enqueue(stored(0, None, [X[0]], [[(0, 1, LABEL_U)]]))
        for block in range(1, 1000):
            recorder.enqueue(stored(block, block - 1, [block]))
        recorder.enqueue(stored(1000, 999, [Y[0]], [[(0, 1, LABEL_V)]]))
        (event,) = recorder.take()
        self.assertEqual(len(event.mm_routing_spans), len(event.block_hashes))
        self.assertEqual(event.mm_routing_spans[0], [(0, 1, LABEL_U)])
        self.assertEqual(event.mm_routing_spans[1000], [(0, 1, LABEL_V)])
        self.assertTrue(all(spans == [] for spans in event.mm_routing_spans[1:1000]))

    def test_enqueue_coalescing_keeps_spans_aligned(self):
        recorder = events.KVCacheEventRecorder(enabled=True, page_size=16)
        recorder.enqueue(stored(1, None, list(range(16))))
        recorder.enqueue(stored(2, 1, item_tokens(X, 16), [[(0, 16, LABEL_U)]]))
        recorder.enqueue(stored(3, 2, list(range(16))))
        (event,) = recorder.take()
        self.assertEqual(event.block_hashes, [1, 2, 3])
        self.assertEqual(event.mm_routing_spans, [[], [(0, 16, LABEL_U)], []])

    def test_wire_format_is_an_optional_map_key(self):
        with_spans = stored(2, None, item_tokens(X, 4), [[(0, 4, LABEL_U)]])
        without = stored(3, None, [1, 2, 3, 4])
        batch = EventBatch(ts=0.0, events=[with_spans, without])
        decoded = msgspec.msgpack.decode(msgspec.msgpack.Encoder().encode(batch))
        self.assertEqual(decoded[1][0]["mm_routing_spans"], [[[0, 4, LABEL_U]]])
        self.assertNotIn("mm_routing_spans", decoded[1][1])  # omitted when None


if __name__ == "__main__":
    unittest.main()
