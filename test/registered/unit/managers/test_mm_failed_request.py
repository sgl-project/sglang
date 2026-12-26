"""A request whose media cannot be embedded fails alone, not with its batch."""

import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers import mm_schedule  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    RequestOutputStats,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.mm_utils import (  # noqa: E402
    prepare_mm_inputs,
    take_failed_mm_requests,
)
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.req_types import (  # noqa: E402
    FINISH_ABORT,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.output_streamer import (  # noqa: E402
    SchedulerOutputStreamer,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB = 32
IMAGE_TOKEN_ID = 9
IMAGE_LEN = 4
PLACEHOLDERS = slice(1, 1 + IMAGE_LEN)


class _FakeVLM:
    """Embeds an image as its feature rows, all images of a batch at once."""

    def __init__(self, hidden: int):
        self.embedding = torch.nn.Embedding(VOCAB, hidden)
        self.encoded_batches = []

    def get_input_embeddings(self):
        return self.embedding

    def get_image_feature(self, items):
        self.encoded_batches.append(len(items))
        return torch.cat([item.feature for item in items])


def _image_request(seed: int, *, rows: int = IMAGE_LEN, hidden: int = 8):
    """An image whose encoder output is right for the defaults only."""
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=1000 + seed,
        offsets=[(PLACEHOLDERS.start, PLACEHOLDERS.stop - 1)],
        feature=torch.randn(
            rows, hidden, generator=torch.Generator().manual_seed(seed)
        ),
    )
    item.set_pad_value()
    ids = [1] + [item.pad_value] * IMAGE_LEN + [2]
    return MultimodalInputs(mm_items=[item], im_token_id=IMAGE_TOKEN_ID), ids


def _prepare(vlm: _FakeVLM, requests: dict):
    """Embed `rid -> (mm_inputs, ids)` in one batch; return each row's share."""
    seq_lens = [len(ids) for _, ids in requests.values()]
    forward_batch = SimpleNamespace(
        rids=list(requests),
        mm_inputs=[mm_inputs for mm_inputs, _ in requests.values()],
        extend_prefix_lens_cpu=[0] * len(requests),
        extend_seq_lens_cpu=seq_lens,
        forward_mode=ForwardMode.EXTEND,
        contains_mm_inputs=lambda: True,
        spec_algorithm=None,
        input_embeds=None,
    )
    input_ids = torch.tensor([i for _, ids in requests.values() for i in ids])
    embeds = prepare_mm_inputs(
        input_ids, forward_batch, vlm, kwargs={}, multimodal_model=vlm
    )
    return dict(zip(requests, embeds.split(seq_lens))), dict(
        zip(requests, input_ids.split(seq_lens))
    )


class TestEmbedFailedRequest(CustomTestCase):
    def setUp(self):
        server_args = get_context().override_server_args(tp_size=1)
        server_args.install()
        self.addCleanup(server_args.restore)
        parallel = get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, attn_cp_size=1, tp_size=1, pp_size=1
        )
        enter_scope(self, parallel)
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.addCleanup(take_failed_mm_requests)
        self.vlm = _FakeVLM(hidden=8)

    def _assert_embedded(self, row, mm_inputs):
        self.assertTrue(torch.equal(row[PLACEHOLDERS], mm_inputs.mm_items[0].feature))

    def test_only_the_bad_request_is_reported(self):
        for name, shape in (("rows", dict(rows=3)), ("width", dict(hidden=7))):
            with self.subTest(wrong=name):
                good = {"good-1": _image_request(1), "good-2": _image_request(2)}
                requests = {
                    "good-1": good["good-1"],
                    "bad": _image_request(3, **shape),
                    "text": (None, [3, 4, 5]),
                    "good-2": good["good-2"],
                }
                embeds, ids = _prepare(self.vlm, requests)

                failed = take_failed_mm_requests()
                self.assertEqual(list(failed), ["bad"])
                self.assertIn("Failed to embed the multimodal inputs", failed["bad"])
                self.assertEqual(take_failed_mm_requests(), {})
                for rid, (mm_inputs, _) in good.items():
                    self._assert_embedded(embeds[rid], mm_inputs)
                    self.assertTrue(bool((ids[rid][PLACEHOLDERS] == 9).all()))
                text = self.vlm.embedding(torch.tensor([3, 4, 5]))
                self.assertTrue(torch.equal(embeds["text"], text))
                self.assertTrue(bool(embeds["bad"].isfinite().all()))

    def test_requests_that_only_fail_together_all_succeed(self):
        """An encoder that cannot batch two shapes can still take them in turn."""
        requests = {"a": _image_request(1), "b": _image_request(2)}

        def get_image_feature(items):
            if len(items) > 1:
                raise RuntimeError("Sizes of tensors must match")
            return items[0].feature

        self.vlm.get_image_feature = get_image_feature
        embeds, _ = _prepare(self.vlm, requests)

        self.assertEqual(take_failed_mm_requests(), {})
        for rid, (mm_inputs, _) in requests.items():
            self._assert_embedded(embeds[rid], mm_inputs)

    def test_a_good_batch_is_embedded_once(self):
        _prepare(self.vlm, {"a": _image_request(1), "b": _image_request(2)})

        self.assertEqual(self.vlm.encoded_batches, [2])
        self.assertEqual(take_failed_mm_requests(), {})

    def test_an_error_other_ranks_may_not_see_is_raised(self):
        """Ranks that share a schedule must not disagree on which request failed."""
        out_of_memory = torch.OutOfMemoryError("out of memory")
        two_ranks = dict(attn_tp_size=2, moe_tp_size=2, tp_size=2)
        for error, sizes, contained in (
            (out_of_memory, {}, True),
            (out_of_memory, two_ranks, False),
            (MemoryError(), two_ranks, False),
            (RuntimeError("can't allocate memory"), two_ranks, False),
            (ValueError("bad"), two_ranks, True),
            (ValueError("bad"), dict(pp_size=2), False),
            (torch.AcceleratorError("illegal memory access", 700), {}, False),
        ):

            def get_image_feature(items, error=error):
                raise error

            with self.subTest(error=error, sizes=sizes):
                self.vlm.get_image_feature = get_image_feature
                with get_parallel().override(**sizes):
                    if contained:
                        _prepare(self.vlm, {"bad": _image_request(1)})
                        self.assertEqual(list(take_failed_mm_requests()), ["bad"])
                    else:
                        with self.assertRaises(type(error)):
                            _prepare(self.vlm, {"bad": _image_request(1)})
                        self.assertEqual(take_failed_mm_requests(), {})


class TestDiscardFailedRequest(CustomTestCase):
    def test_output_and_kv_are_dropped_and_the_next_chunk_is_stopped(self):
        good, bad, chunked = (
            FakeReq(rid=rid, skip_radix_cache_insert=False, discard_output_reason=None)
            for rid in ("good", "bad", "chunked")
        )
        for req in (bad, chunked):
            req.request_discard = Req.request_discard.__get__(req)
        scheduler = SimpleNamespace(chunked_req=chunked)
        scheduler._pending_chunked_abort_req = None

        Scheduler._discard_failed_mm_requests(
            scheduler, [good, bad, chunked], {"bad": "e1", "chunked": "e2"}
        )

        self.assertIsNone(good.discard_output_reason)
        self.assertFalse(good.skip_radix_cache_insert)
        for req, message in ((bad, "e1"), (chunked, "e2")):
            reason = req.discard_output_reason
            self.assertEqual(reason.message, message)
            self.assertEqual(reason.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)
            self.assertTrue(req.skip_radix_cache_insert)
        self.assertIs(scheduler._pending_chunked_abort_req, chunked)


class TestSendDiscardedEmbedding(CustomTestCase):
    def test_a_request_without_an_embedding_reaches_the_tokenizer(self):
        req = FakeReq(
            rid="bad",
            http_worker_ipc=None,
            finished=lambda: True,
            finished_reason=FINISH_ABORT("e1", HTTPStatus.INTERNAL_SERVER_ERROR),
            embedding=None,
            pooled_hidden_state=None,
        )
        send_output = Mock()
        streamer = SimpleNamespace(
            build_request_stats=lambda req: RequestOutputStats(
                prompt_tokens=1,
                cached_tokens=0,
                cached_tokens_details=None,
                retraction_count=0,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=None,
            ),
            send_to_detokenizer=SimpleNamespace(send_output=send_output),
        )

        SchedulerOutputStreamer._stream_output_embedding(streamer, [req])

        output = msgpack_decode(msgpack_encode(send_output.call_args.args[0]))
        self.assertEqual(output.embeddings, [[]])
        self.assertEqual(output.finished_reasons[0]["message"], "e1")


if __name__ == "__main__":
    unittest.main()
