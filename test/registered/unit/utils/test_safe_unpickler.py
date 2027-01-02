import pickle
import unittest
from collections import OrderedDict, defaultdict, deque
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.multiprocessing import reductions

from sglang.srt.utils.patch_torch import _rebuild_cuda_tensor_modified
from sglang.srt.utils.serialization import (
    MultiprocessingSerializer,
    SafeUnpickler,
    safe_pickle_loads,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _CudaTensorAsSent:
    """Pickles as reduce_tensor writes a CUDA tensor, without a GPU."""

    def __init__(self, rebuild, *, storage_handle, ref_counter_offset):
        self.rebuild = rebuild
        self.storage_handle = storage_handle
        self.ref_counter_offset = ref_counter_offset

    def __reduce__(self):
        return self.rebuild, (
            torch.Tensor,
            torch.Size([2]),
            (1,),
            0,
            torch.storage.TypedStorage,
            torch.float32,
            0,
            self.storage_handle,
            8,
            0,
            False,
            b"/torch_ref_counter",
            self.ref_counter_offset,
            b"",
            False,
        )


class TestSafeUnpickler(CustomTestCase):
    def test_rejects_dangerous_builtin_globals(self):
        for name in ("__import__", "getattr", "eval", "exec", "compile", "open"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    RuntimeError, rf"Blocked unsafe global \(builtins\.{name}\)"
                ),
            ):
                # GLOBAL resolves the callable but does not invoke it. This exercises
                # the deserialization boundary without constructing an exploit chain.
                safe_pickle_loads(f"cbuiltins\n{name}\n.".encode())

    def test_rejects_unlisted_standard_library_globals(self):
        for module, name in (
            ("copyreg", "_reconstructor"),
            ("operator", "attrgetter"),
            ("types", "FunctionType"),
        ):
            with (
                self.subTest(module=module, name=name),
                self.assertRaisesRegex(
                    RuntimeError, rf"Blocked unsafe global \({module}\.{name}\)"
                ),
            ):
                safe_pickle_loads(f"c{module}\n{name}\n.".encode())

    def test_round_trips_safe_standard_library_types(self):
        value = SimpleNamespace(
            values=OrderedDict([("items", deque([1, 2]))]),
            factory=defaultdict(list, {"items": [3]}),
            index=slice(1, 4),
            parser=partial(int, base=10),
        )

        restored = safe_pickle_loads(
            pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        )

        self.assertEqual(restored.values, value.values)
        self.assertEqual(restored.factory, value.factory)
        self.assertEqual(restored.index, value.index)
        self.assertEqual(restored.parser("11"), 11)

    def test_allowlist_covers_torch_dtypes_and_tensor_classes(self):
        # A pickled tensor carries its dtype and tensor class as GLOBAL
        # opcodes, so every dtype the installed torch exposes must be listed
        # or a payload using it is refused.
        torch_globals = {
            ("torch", name)
            for name in dir(torch)
            if isinstance(getattr(torch, name), torch.dtype)
        }
        torch_globals.update(
            (cls.__module__, cls.__name__)
            for cls in (*torch._storage_classes, *torch._tensor_classes)
        )

        missing = sorted(torch_globals - SafeUnpickler.ALLOWED_GLOBALS)

        self.assertEqual(
            missing,
            [],
            f"torch {torch.__version__} globals missing from "
            f"SafeUnpickler.ALLOWED_GLOBALS: {missing}",
        )

    def test_round_trips_tensor_payload(self):
        value = [("weight", torch.arange(6).reshape(2, 3))]

        restored = MultiprocessingSerializer.deserialize(
            MultiprocessingSerializer.serialize(value)
        )

        self.assertEqual(restored[0][0], "weight")
        self.assertTrue(torch.equal(restored[0][1], value[0][1]))

    def test_modality_loads_from_its_current_and_pre_move_paths(self):
        # Senders built before the move pickle Modality under schedule_batch;
        # receivers must accept both paths during a rolling upgrade.
        from sglang.srt.multimodal.modality import Modality

        current = pickle.dumps(Modality.IMAGE, protocol=2)
        current_global = b"csglang.srt.multimodal.modality\nModality\n"
        self.assertIn(current_global, current)
        pre_move = current.replace(
            current_global, b"csglang.srt.managers.schedule_batch\nModality\n"
        )
        for payload in (current, pre_move):
            with self.subTest(payload=payload):
                self.assertIs(safe_pickle_loads(payload), Modality.IMAGE)

    def test_modality_round_trips_under_default_and_highest_protocols(self):
        from enum import Enum
        from unittest.mock import patch

        from sglang.srt.multimodal.modality import Modality

        # Simulate CPython 3.11.0-3.11.4's name-based Enum.__reduce_ex__
        # (reduces to (getattr, (cls, name))) so modern Python CI also catches
        # any regression if Modality.__reduce_ex__ is removed.
        def _cpython_311_0_to_4_reduce_ex(self, proto):
            return getattr, (type(self), self.name)

        with patch.object(Enum, "__reduce_ex__", _cpython_311_0_to_4_reduce_ex):
            for modality in Modality.all():
                for protocol in (2, pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL):
                    with self.subTest(modality=modality, protocol=protocol):
                        payload = pickle.dumps(modality, protocol=protocol)
                        self.assertNotIn(b"getattr", payload)
                        self.assertIs(safe_pickle_loads(payload), modality)


class TestMultiprocessingSerializerRelease(CustomTestCase):
    def test_release_returns_each_cuda_reference_without_opening_the_tensor(self):
        """release gives back the sender's reference to each CUDA tensor unopened;
        an empty storage is sent without one."""
        payload = MultiprocessingSerializer.serialize(
            [
                _CudaTensorAsSent(
                    reductions.rebuild_cuda_tensor,
                    storage_handle=b"handle",
                    ref_counter_offset=1,
                ),
                _CudaTensorAsSent(
                    _rebuild_cuda_tensor_modified,
                    storage_handle=b"handle",
                    ref_counter_offset=2,
                ),
                # an empty storage is sent without a reference
                _CudaTensorAsSent(
                    reductions.rebuild_cuda_tensor,
                    storage_handle=None,
                    ref_counter_offset=3,
                ),
            ]
        )

        with patch.object(torch.UntypedStorage, "_release_ipc_counter_cuda") as release:
            MultiprocessingSerializer.release(payload)

        self.assertEqual(
            [call.args for call in release.call_args_list],
            [(b"/torch_ref_counter", 1), (b"/torch_ref_counter", 2)],
        )

    def test_release_blocks_the_globals_deserialize_blocks(self):
        """release reads untrusted bytes, so it must block what deserialize blocks."""
        with self.assertRaisesRegex(
            RuntimeError, r"Blocked unsafe global \(builtins\.eval\)"
        ):
            MultiprocessingSerializer.release(b"cbuiltins\neval\n.")


if __name__ == "__main__":
    unittest.main()
