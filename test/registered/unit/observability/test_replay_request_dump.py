import os
import pickle
import runpy
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.observability.request_dump import (
    DumpedObject,
    generate_body,
    load_request_dump,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@dataclass
class PackageGenerateReqInput(GenerateReqInput):
    """A model package's request class, which the replaying machine may lack."""

    package_field: str = ""


class PackageStats:
    def __init__(self):
        self.fetches = 1


class MakesFolderOnLoad:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


class TestReplayRequestDump(CustomTestCase):
    def _load(self, *requests):
        with tempfile.TemporaryDirectory() as folder:
            dump = Path(folder) / "requests.pkl"
            records = [(request, {}, 0.0, 1.0) for request in requests]
            dump.write_bytes(pickle.dumps({"requests": records}))
            return [record[0] for record in load_request_dump(str(dump))]

    def test_media_replay_with_their_hints(self):
        """Media objects of either frontend's dump become what /generate takes:
        the source alone, or an object when the client gave hints."""
        request = PackageGenerateReqInput(
            text="hi",
            image_data=[ImageData(url="a"), ImageData(url="b", detail="low"), None],
            video_data=[
                VideoData(url="v", preprocess_kwargs={"fps": 2.0}),
                {"url": "w", "fps": None},
            ],
            audio_data="data:audio/wav;base64,AAAA",
            modalities="image",
            package_field="kept",
        )
        request.stats = PackageStats()
        (loaded,) = self._load(request)
        self.assertIsInstance(loaded, DumpedObject)
        body = generate_body(loaded)
        self.assertEqual(body["image_data"], ["a", {"url": "b", "detail": "low"}, None])
        self.assertEqual(
            body["video_data"], [{"url": "v", "preprocess_kwargs": {"fps": 2.0}}, "w"]
        )
        self.assertEqual(body["audio_data"], "data:audio/wav;base64,AAAA")
        self.assertEqual(body["modalities"], ["image"])
        self.assertEqual(body["package_field"], "kept")
        self.assertNotIn("stats", body)

    def test_output_tensors_load(self):
        hidden_states = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with tempfile.TemporaryDirectory() as folder:
            dump = Path(folder) / "requests.pkl"
            out = {"meta_info": {"hidden_states": hidden_states}}
            record = (GenerateReqInput(text="hi"), out, 0.0, 1.0)
            dump.write_bytes(pickle.dumps({"requests": [record]}))
            ((_, loaded, _, _),) = load_request_dump(str(dump))
        self.assertTrue(
            torch.equal(loaded["meta_info"]["hidden_states"], hidden_states)
        )

    def test_loading_runs_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "made")
            with self.assertRaisesRegex(RuntimeError, "Blocked unsafe global"):
                self._load(MakesFolderOnLoad(path))
            self.assertFalse(os.path.exists(path))

    def test_request_selection(self):
        """Index zero and count limits must restrict which requests get sent."""
        script = (
            Path(__file__).resolve().parents[4]
            / "scripts/playground/replay_request_dump.py"
        )
        records = [
            (GenerateReqInput(text=text), {}, time, time)
            for text, time in [("third", 0.003), ("first", 0.001), ("second", 0.002)]
        ]
        with tempfile.TemporaryDirectory() as folder:
            dump = Path(folder) / "requests.pkl"
            dump.write_bytes(pickle.dumps({"requests": records}))
            argv = [str(script), "--input-file", str(dump), "--parallel", "1"]
            for flags, expected in [
                (["--idx", "0"], ["first"]),
                (["--req-start", "1", "--req-number", "1"], ["second"]),
                (["--req-number", "0"], []),
                (["--req-start", "1", "--req-number", "2", "--idx", "1"], ["third"]),
            ]:
                with (
                    self.subTest(flags=flags),
                    patch.object(sys, "argv", argv + flags),
                    patch("sglang.benchmark.utils.set_ulimit"),
                    patch("requests.post") as post,
                ):
                    post.return_value.json.return_value = {
                        "meta_info": {"prompt_tokens": 1, "completion_tokens": 1}
                    }
                    runpy.run_path(str(script), run_name="__main__")
                    sent = [call.kwargs["json"]["text"] for call in post.call_args_list]
                    self.assertEqual(sent, expected)


if __name__ == "__main__":
    unittest.main()
