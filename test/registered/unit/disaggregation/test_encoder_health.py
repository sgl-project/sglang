import asyncio
import concurrent.futures
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.disaggregation.encoder import http_server, runtime
from sglang.srt.disaggregation.encoder import server as es
from sglang.srt.disaggregation.encoder.gpu_staging_ring import EncoderGpuStagingRing
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _HarnessMMEncoder(es.MMEncoder):
    def __init__(self, **kwargs):
        self.abandoned_req_ids = set()
        self.__dict__.update(kwargs)


class _FakeEncoder:
    def __init__(self):
        self.audio_processor = None
        self.image_processor = object()
        self.embedding_to_send = {}
        self.encode_dispatch_lock = asyncio.Lock()
        self.encode_calls = []

    def has_pending_embeddings(self):
        return bool(self.embedding_to_send)

    def supports_modality(self, modality):
        return modality == Modality.IMAGE

    async def encode(self, **kwargs):
        self.encode_calls.append(kwargs)
        return 1, 1, 1, None, None

    async def release_request(self, _req_id):
        return None


def _install_tp_encoder(monkeypatch, encoder):
    broadcasts = []
    monkeypatch.setattr(http_server, "dp_dispatcher", None)
    monkeypatch.setattr(http_server, "encoder", encoder)
    monkeypatch.setattr(http_server, "send_sockets", [object()])
    monkeypatch.setattr(
        http_server,
        "sock_send",
        lambda socket, payload: broadcasts.append((socket, payload)),
    )
    return broadcasts


def test_health_encode_waits_for_collective_dispatch_lock(monkeypatch):
    async def run_test():
        encoder = _FakeEncoder()
        broadcasts = _install_tp_encoder(monkeypatch, encoder)
        await encoder.encode_dispatch_lock.acquire()

        task = asyncio.create_task(http_server.health_generate())
        await asyncio.sleep(0)
        assert broadcasts == []
        assert encoder.encode_calls == []

        encoder.encode_dispatch_lock.release()
        response = await task
        assert response.status_code == 200
        assert len(broadcasts) == 1
        assert len(encoder.encode_calls) == 1

    asyncio.run(run_test())


def test_health_encode_rechecks_busy_state_after_waiting(monkeypatch):
    async def run_test():
        encoder = _FakeEncoder()
        broadcasts = _install_tp_encoder(monkeypatch, encoder)
        await encoder.encode_dispatch_lock.acquire()

        task = asyncio.create_task(http_server.health_generate())
        await asyncio.sleep(0)
        encoder.embedding_to_send["real-request"] = object()
        encoder.encode_dispatch_lock.release()

        response = await task
        assert response.status_code == 200
        assert broadcasts == []
        assert encoder.encode_calls == []

    asyncio.run(run_test())


def test_has_pending_embeddings_covers_cache_only_reqs_miss_queue_and_l2_puts():
    async def run():
        encoder = _HarnessMMEncoder(
            req_states={},
            _active_cache_only_reqs=0,
            _active_vit_forwards=0,
            _inflight_miss_futs={},
            _vit_miss_queue=asyncio.Queue(),
            _peeked_vit_item=None,
            _l2_put_tasks=set(),
        )

        assert not encoder.has_pending_embeddings()

        encoder.req_states["r1"] = object()
        assert encoder.has_pending_embeddings()
        encoder.req_states.clear()

        encoder._active_cache_only_reqs = 1
        assert encoder.has_pending_embeddings()
        encoder._active_cache_only_reqs = 0

        encoder._active_vit_forwards = 1
        assert encoder.has_pending_embeddings()
        encoder._active_vit_forwards = 0

        encoder._inflight_miss_futs["k1"] = asyncio.get_running_loop().create_future()
        assert encoder.has_pending_embeddings()
        encoder._inflight_miss_futs.clear()

        encoder._vit_miss_queue.put_nowait(("k1",))
        assert encoder.has_pending_embeddings()
        encoder._vit_miss_queue.get_nowait()
        assert not encoder.has_pending_embeddings()

        encoder._peeked_vit_item = ("k1",)
        assert encoder.has_pending_embeddings()
        encoder._peeked_vit_item = None

        put_task = asyncio.create_task(asyncio.sleep(10))
        encoder._l2_put_tasks.add(put_task)
        assert encoder.has_pending_embeddings()
        put_task.cancel()
        await asyncio.gather(put_task, return_exceptions=True)
        encoder._l2_put_tasks.clear()
        assert not encoder.has_pending_embeddings()

    asyncio.run(run())


def test_health_skips_busy_and_serializes_idle_on_vit_thread(monkeypatch):
    async def run():
        blobs: dict[str, int] = {}

        def _noop(*_args, **_kwargs):
            return None

        l2_store = SimpleNamespace(
            register_buffer=_noop,
            unregister_buffer=_noop,
            close=_noop,
            batch_is_exist=lambda keys: [k in blobs for k in keys],
            batch_put=lambda keys, ptrs, sizes, skip_exist_check=False: [
                blobs.__setitem__(k, s) or True for k, s in zip(keys, sizes)
            ],
            batch_put_from_multi_buffers=lambda keys, ptrs, sizes, skip_exist_check=False: [
                blobs.__setitem__(k, sum(s)) or True for k, s in zip(keys, sizes)
            ],
        )
        cache = EncoderGpuStagingRing(
            l2_store, torch.bfloat16, device="cpu", ring_size_mb=1
        )
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        encoder = _HarnessMMEncoder()

        def _image_identity(item, content_hash=None):
            return (f"snap_{item}", {}, [1, 2, 2], abs(hash(str(item))) % 99999 + 1)

        def _preprocess(_snap, _cfg):
            return (
                torch.zeros((4, 16), dtype=torch.bfloat16),
                torch.tensor([[1, 2, 2]]),
            )

        encoder.__dict__.update(
            dict(
                rank=0,
                tp_size=1,
                transfer_backend="mooncake",
                use_mooncake=True,
                device=torch.device("cpu"),
                profiler=None,
                delivery=None,
                req_states={},
                encode_dispatch_lock=asyncio.Lock(),
                _mm_cache_model_id="/m@None",
                embedding_store=l2_store,
                staging_ring=cache,
                mm_global_cache=None,
                _embedding_dtype=torch.bfloat16,
                _element_size=2,
                _embedding_dims={Modality.IMAGE: 16},
                preprocessor=SimpleNamespace(
                    io_executor=executor,
                    preproc_executor=executor,
                    supports_modality=lambda m: m == Modality.IMAGE,
                ),
                identity_processor=SimpleNamespace(
                    epd_image_identity=_image_identity,
                    epd_preprocess_image=_preprocess,
                    spatial_merge_size=2,
                ),
            )
        )
        encoder.update_weight_version("v1")
        monkeypatch.setattr(http_server, "dp_dispatcher", None)
        monkeypatch.setattr(http_server, "encoder", encoder)
        monkeypatch.setattr(http_server, "send_sockets", [])

        entered, release = threading.Event(), threading.Event()
        lock = threading.Lock()
        stats = {"active": 0, "max_active": 0, "tids": [], "names": []}
        hold_first = [True]

        def _forward(_items):
            with lock:
                stats["active"] += 1
                stats["max_active"] = max(stats["max_active"], stats["active"])
                stats["tids"].append(threading.get_ident())
                stats["names"].append(threading.current_thread().name)
            if hold_first[0]:
                hold_first[0] = False
                entered.set()
                release.wait(timeout=3.0)
            else:
                time.sleep(0.03)
            with lock:
                stats["active"] -= 1
            return torch.ones((1, 16), dtype=torch.bfloat16)

        encoder.model = SimpleNamespace(get_image_feature=_forward)

        def _make_req(rid: str, tag: str):
            return {
                "req_id": rid,
                "modality": "image",
                "mm_items": [f"data:image/png;base64,{tag}"],
                "cache_only": True,
            }

        try:
            busy_task = asyncio.create_task(
                encoder.encode_cache_only_pipelined(
                    _make_req("busy_req", "busy"), Modality.IMAGE
                )
            )
            await asyncio.to_thread(entered.wait, 2.0)
            assert encoder.has_pending_embeddings()
            assert (await http_server.health_generate()).status_code == 200
            await runtime._dp_worker_health_encode(encoder)
            assert len(stats["tids"]) == 1
            release.set()
            assert (await busy_task)[3] is None
            assert not encoder.has_pending_embeddings()

            health_resp, encode_res = await asyncio.gather(
                http_server.health_generate(),
                encoder.encode_cache_only_pipelined(
                    _make_req("idle_req", "idle"), Modality.IMAGE
                ),
            )
            assert health_resp.status_code == 200 and encode_res[3] is None
            assert stats["max_active"] == 1
            assert len(set(stats["tids"])) == 1
            assert threading.get_ident() not in stats["tids"]
            assert all(name.startswith("enc-vit-gpu") for name in stats["names"])
        finally:
            release.set()
            encoder.close()
            executor.shutdown(wait=True)
            cache.close()

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
