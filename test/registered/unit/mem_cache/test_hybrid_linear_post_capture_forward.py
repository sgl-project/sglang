import inspect
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache import memory_pool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class _RecordingPool:
    """Stands in for the full-attention child and records its constructor kwargs."""

    seen: dict = {}

    def __init__(self, **kwargs):
        _RecordingPool.seen = dict(kwargs)
        self.post_capture_active = kwargs.get("post_capture_active", False)
        self.layer_num = kwargs.get("layer_num")
        self.size = kwargs.get("size")


class TestHybridLinearPostCaptureForward(CustomTestCase):
    """HybridLinearKVPool forwards post_capture_active to every full-attention layout."""

    def _child_kwargs(self, *, use_mla, use_dsa, post_capture_active):
        params = inspect.signature(memory_pool.HybridLinearKVPool.__init__).parameters
        kwargs = dict(
            size=128,
            dtype=torch.bfloat16,
            page_size=64,
            head_num=1,
            head_dim=8,
            full_attention_layer_ids=[0, 3],
            device="cpu",
            mamba_pool=SimpleNamespace(),
            enable_memory_saver=False,
            full_kv_pool_class=_RecordingPool,
            use_mla=use_mla,
            post_capture_active=post_capture_active,
        )
        if use_mla:
            kwargs.update(kv_lora_rank=4, qk_rope_head_dim=4)
        if use_dsa:
            kwargs.update(use_dsa=True, index_head_dim=128, kv_cache_dim=8)
        _RecordingPool.seen = {}
        try:
            memory_pool.HybridLinearKVPool(
                **{k: v for k, v in kwargs.items() if k in params}
            )
        except Exception:
            # Steps after the child is built need real pools; only the child matters here.
            pass
        return _RecordingPool.seen

    def test_flag_reaches_every_full_attention_layout(self):
        for use_mla, use_dsa in ((False, False), (True, False), (True, True)):
            with self.subTest(use_mla=use_mla, use_dsa=use_dsa):
                on = self._child_kwargs(
                    use_mla=use_mla, use_dsa=use_dsa, post_capture_active=True
                )
                off = self._child_kwargs(
                    use_mla=use_mla, use_dsa=use_dsa, post_capture_active=False
                )
                self.assertIs(on.get("post_capture_active"), True)
                self.assertNotIn("post_capture_active", off)


if __name__ == "__main__":
    unittest.main()
