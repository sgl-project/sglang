import unittest
from types import SimpleNamespace

from sglang.srt.managers.tokenizer_manager import _reject_unused_audio
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Item:
    def __init__(self, audio: bool):
        self._audio = audio

    def is_audio(self):
        return self._audio


class _Req:
    def __init__(self, audio_data):
        self.audio_data = audio_data


class _MmInputs:
    def __init__(self, mm_items):
        self.mm_items = mm_items


class TestRejectUnusedAudio(CustomTestCase):
    def test_no_audio_data(self):
        _reject_unused_audio(_Req(None), _MmInputs([]))
        _reject_unused_audio(_Req([]), _MmInputs([]))

    def test_mm_inputs_none(self):
        _reject_unused_audio(_Req([b"wav"]), None)

    def test_audio_item_present(self):
        _reject_unused_audio(_Req([b"wav"]), _MmInputs([_Item(audio=True)]))

    def test_audio_dropped_raises(self):
        with self.assertRaisesRegex(
            ValueError, "No audio input was produced for this request"
        ):
            _reject_unused_audio(_Req([b"wav"]), _MmInputs([]))

    def test_only_non_audio_items_raises(self):
        with self.assertRaisesRegex(
            ValueError, "No audio input was produced for this request"
        ):
            _reject_unused_audio(_Req([b"wav"]), _MmInputs([_Item(audio=False)]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
