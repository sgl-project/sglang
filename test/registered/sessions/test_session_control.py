"""
Usage:
python3 -m unittest test_session_control.TestSessionControl.test_session_control
python3 -m unittest test_session_control.TestSessionControl.test_session_control_with_branching
python3 -m unittest test_session_control.TestSessionControlVision.test_session_control
"""

import base64
import io
import json
import time
import unittest
import uuid

import requests
from PIL import Image

from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.utils import is_hip, kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=260, stage="extra-a", runner_config="1-gpu-large")
register_amd_ci(est_time=87, suite="extra-a-test-1-gpu-large-amd")


def remove_prefix(text: str, prefix: str) -> str:
    return text[len(prefix) :] if text.startswith(prefix) else text


class TestSessionControl(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "triton",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--cuda-graph-backend-prefill=disabled",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_session_control(self, gen_len=12):
        chunks = [
            "Let me tell you something about France.",
            "The capital of France is",
            "The population of the city is",
            "A brief history about that city is",
        ]
        tokenizer = get_tokenizer(self.model)
        chunks_ids = [tokenizer.encode(x) for x in chunks]
        for i in range(1, len(chunks_ids)):
            if chunks_ids[i][0] == tokenizer.bos_token_id:
                chunks_ids[i] = chunks_ids[i][1:]

        # 1. using session control
        requests.post(self.base_url + "/flush_cache")
        session_id = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000},
        ).json()
        rid = None

        # open an existing session, should get session_id as None
        ret = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000, "session_id": session_id},
        )
        self.assertNotEqual(ret.status_code, 200)

        first_rid = None
        outputs_from_session = []
        logprobs_from_session = []
        cur_logprob_start_len = 0
        for i, chunk_ids in enumerate(chunks_ids):
            max_new_tokens = gen_len if i > 0 else 1  # prefill only for the first chunk
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": chunk_ids,
                    "session_params": {
                        "id": session_id,
                        "rid": rid,
                        "offset": -1,
                    },
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": max_new_tokens,
                        "no_stop_trim": True,
                        "skip_special_tokens": False,
                    },
                    "return_logprob": True,
                    "logprob_start_len": cur_logprob_start_len - 1,
                },
            ).json()
            rid = response["meta_info"]["id"]
            if i == 0:
                first_rid = rid
            if i > 0:
                outputs_from_session.append(response["text"])
                logprobs_from_session.extend(
                    [
                        round(sublist[0], 2)
                        for sublist in response["meta_info"]["output_token_logprobs"]
                    ]
                )
            cur_logprob_start_len += len(chunk_ids) + max_new_tokens

        # query with a logprob_start_len longer than the request, should see error
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": chunk_ids,
                "session_params": {
                    "id": session_id,
                    "rid": rid,
                    "offset": -1,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
                "logprob_start_len": cur_logprob_start_len + len(chunk_ids),
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        # backtrack to the first request and regenerate
        cur_logprob_start_len = 0
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": chunks_ids[-1],
                "session_params": {
                    "id": session_id,
                    "rid": first_rid,
                    "offset": -1,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
                "logprob_start_len": cur_logprob_start_len,
            },
        ).json()
        outputs_from_session.append(response["text"])
        logprobs_from_session.extend(
            [
                round(sublist[0], 2)
                for sublist in response["meta_info"]["output_token_logprobs"]
            ]
        )

        # query with a non-existing rid, should see abort
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": chunks_ids[-1],
                "session_params": {
                    "id": session_id,
                    "rid": uuid.uuid4().hex,
                    "offset": -1,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        # query with replace, which is not supported, should see abort
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": chunks_ids[-1],
                "session_params": {
                    "id": session_id,
                    "rid": first_rid,
                    "offset": -1,
                    "replace": True,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        ret = requests.post(
            self.base_url + "/close_session",
            json={"session_id": session_id},
        )
        self.assertEqual(ret.status_code, 200)

        # send a request to a closed session, should see abort
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": chunks_ids[-1],
                "session_params": {
                    "id": session_id,
                    "rid": first_rid,
                    "offset": -1,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        # 2. not use session control
        requests.post(self.base_url + "/flush_cache")

        input_ids_first_req = None
        input_ids = []
        outputs_normal = []
        logprobs_normal = []
        for i, chunk_ids in enumerate(chunks_ids):
            input_ids += chunk_ids
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": input_ids,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": (
                            gen_len if i > 0 else 1
                        ),  # prefill only for the first chunk
                        "no_stop_trim": True,
                        "skip_special_tokens": False,
                    },
                    "return_logprob": True,
                },
            ).json()
            if i > 0:
                output_ids = tokenizer.encode(response["text"])
                if output_ids[0] == tokenizer.bos_token_id:
                    output_ids = output_ids[1:]
                input_ids += output_ids[:-1]
                outputs_normal.append(response["text"])
                logprobs_normal.extend(
                    [
                        round(sublist[0], 2)
                        for sublist in response["meta_info"]["output_token_logprobs"]
                    ]
                )
            if i == 0:
                input_ids_first_req = input_ids.copy()

        input_ids_first_req += chunks_ids[-1]
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids_first_req,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
                "return_logprob": True,
            },
        ).json()
        outputs_normal.append(response["text"])
        logprobs_normal.extend(
            [
                round(sublist[0], 2)
                for sublist in response["meta_info"]["output_token_logprobs"]
            ]
        )

        print("outputs from chunked queries with session control:")
        print(outputs_from_session)
        print("outputs from normal queries:")
        print(outputs_normal)
        self.assertEqual(outputs_from_session, outputs_normal)
        print("logprobs from chunked queries with session control:")
        print(logprobs_from_session)
        print("logprobs from normal queries:")
        print(logprobs_normal)
        assert len(logprobs_from_session) == len(logprobs_normal), (
            "logprobs must have equal length"
        )
        for a, b in zip(logprobs_from_session, logprobs_normal):
            assert abs(a - b) <= 0.15, f"logprobs {a} and {b} differ by more than 0.15"

    def run_session_control_with_branching(
        self, root_prompt, chunks_per_step, gen_len=16
    ):
        for x in chunks_per_step:
            assert len(x) == len(chunks_per_step[0])

        # 1. using session control
        requests.post(self.base_url + "/flush_cache")
        session_id = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000},
        ).json()

        outputs_from_session = []
        # send the root prompt
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": root_prompt,
                "session_params": {
                    "id": session_id,
                    "rid": None,
                    "offset": 0,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        ).json()
        rid_per_branch = [response["meta_info"]["id"]] * len(chunks_per_step[0])
        outputs_from_session.append(response["text"])

        # send the prompts in branches
        for chunks_for_branches in chunks_per_step:
            for j, chunk in enumerate(chunks_for_branches):
                response = requests.post(
                    self.base_url + "/generate",
                    json={
                        "text": chunk,
                        "session_params": {
                            "id": session_id,
                            "rid": rid_per_branch[j],
                            "offset": 0,
                        },
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": gen_len,
                            "no_stop_trim": True,
                            "skip_special_tokens": False,
                        },
                    },
                ).json()
                rid = response["meta_info"]["id"]
                rid_per_branch[j] = rid
                outputs_from_session.append(response["text"])

        # close the session
        ret = requests.post(
            self.base_url + "/close_session",
            json={"session_id": session_id},
        )
        assert ret.status_code == 200

        # 2. not use session control
        requests.post(self.base_url + "/flush_cache")

        outputs_normal = []
        input_texts = [root_prompt] * len(chunks_per_step[0])
        # send the root prompt
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": root_prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        ).json()
        outputs_normal.append(response["text"])
        input_texts = [x + response["text"] for x in input_texts]

        # send the prompts in branches
        for chunks_for_branches in chunks_per_step:
            for j, chunk in enumerate(chunks_for_branches):
                input_texts[j] += chunk
                response = requests.post(
                    self.base_url + "/generate",
                    json={
                        "text": input_texts[j],
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": gen_len,
                            "no_stop_trim": True,
                            "skip_special_tokens": False,
                        },
                    },
                ).json()
                outputs_normal.append(response["text"])
                input_texts[j] += response["text"]

        print("====== outputs from chunked queries with session control: =======")
        print(outputs_from_session)
        print("====== outputs from normal queries: =======")
        print(outputs_normal)
        assert outputs_from_session == outputs_normal, (
            f"outputs_from_session: {outputs_from_session}, outputs_normal: {outputs_normal}"
        )

    @unittest.skipIf(
        is_hip(),
        "Session-branching produces a deterministic 1-token divergence from "
        "plain generation on AMD (greedy temperature=0). The other 4 of 5 "
        "branch outputs match exactly; passes on CUDA. Suspected ROCm "
        "numerical-precision difference in the session KV-cache reuse path. "
        "Re-enable when that divergence is fixed.",
    )
    def test_session_control_with_branching(self):
        root_prompt = "First, let me explain in one sentence about AI"
        chunks_per_step = [
            [
                "Then, briefly, the positive side of AI is",
                "But, briefly, AI could be harmful to human",
            ],
            ["For example", "For example"],
        ]
        self.run_session_control_with_branching(
            root_prompt=root_prompt, chunks_per_step=chunks_per_step, gen_len=8
        )

        root_prompt = "I have three apples."
        chunks_per_step = [
            ["I then give one apple to my friend", "My friend give me another apple."],
            ["I still have", "I now have"],
        ]
        self.run_session_control_with_branching(
            root_prompt=root_prompt, chunks_per_step=chunks_per_step, gen_len=8
        )


class TestSessionControlVision(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = "OpenGVLab/InternVL2-2B"
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_session_control(self):
        image_token = "<IMG_CONTEXT>"
        text_chunks = [
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            f"<|im_start|>user\n{image_token}\nDescribe this image in a very short sentence.<|im_end|>\n<|im_start|>assistant\n",
            f"<|im_start|>user\n{image_token}\nIs this image same with one of the previous images?<|im_end|>\n<|im_start|>assistant\n",
            f"<|im_start|>user\n{image_token}\nIs this image same with one of the previous images?<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nDescribe this image in a very short sentence.<|im_end|>\n<|im_start|>assistant\n",
        ]
        image_chunks = [
            "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png",
            "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png",
            "https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png",
        ]

        self.assertEqual(
            len(text_chunks), len(image_chunks) + 2
        )  # the first and the last prompt does not contain images
        gen_len = 32

        # 1. using session control
        requests.post(self.base_url + "/flush_cache")
        session_id = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000},
        ).json()
        rid = None

        # open an existing session, should get session_id as None
        ret = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000, "session_id": session_id},
        )
        self.assertNotEqual(ret.status_code, 200)

        first_rid = None
        outputs_from_session = []
        for i in range(len(text_chunks[:-1])):
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": text_chunks[i],
                    "image_data": image_chunks[i - 1] if i > 0 else None,
                    "modalities": ["multi-images"],
                    "session_params": {
                        "id": session_id,
                        "rid": rid,
                        "offset": 0,
                    },
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": (
                            gen_len if i > 0 else 0
                        ),  # prefill only for the first chunk
                        "no_stop_trim": True,
                        "skip_special_tokens": False,
                    },
                },
            ).json()
            rid = response["meta_info"]["id"]
            if i == 0:
                first_rid = rid
            if i > 0:
                outputs_from_session.append(response["text"])

        # backtrack to the first request and regenerate
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": text_chunks[-1],
                "session_params": {
                    "id": session_id,
                    "rid": first_rid,
                    "offset": 0,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        ).json()
        outputs_from_session.append(response["text"])

        # query with a non-existing rid, should see abort
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "text": text_chunks[-1],
                "session_params": {
                    "id": session_id,
                    "rid": uuid.uuid4().hex,
                    "offset": 0,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        ret = requests.post(
            self.base_url + "/close_session",
            json={"session_id": session_id},
        )
        self.assertEqual(ret.status_code, 200)

        # send a request to a closed session, should see abort
        ret = requests.post(
            self.base_url + "/generate",
            json={
                "text": text_chunks[-1],
                "session_params": {
                    "id": session_id,
                    "rid": first_rid,
                    "offset": 0,
                },
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        )
        self.assertNotEqual(ret.status_code, 200)

        # 2. not use session control
        requests.post(self.base_url + "/flush_cache")

        accumulated_text = ""
        first_req_text = None
        outputs_normal = []
        for i in range(len(text_chunks[:-1])):
            accumulated_text += text_chunks[i]
            image_data = image_chunks[:i] if i > 0 else None
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": accumulated_text,
                    "image_data": image_data,
                    "modalities": ["multi-images"],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": (
                            gen_len if i > 0 else 0
                        ),  # prefill only for the first chunk
                        "no_stop_trim": True,
                        "skip_special_tokens": False,
                    },
                },
            ).json()
            if i > 0:
                accumulated_text += response["text"]
                outputs_normal.append(response["text"])
            if i == 0:
                first_req_text = accumulated_text

        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": first_req_text + text_chunks[-1],
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": gen_len,
                    "no_stop_trim": True,
                    "skip_special_tokens": False,
                },
            },
        ).json()
        outputs_normal.append(response["text"])

        print("outputs from chunked queries with session control:")
        print(outputs_from_session)
        print("outputs from normal queries:")
        print(outputs_normal)
        assert outputs_from_session == outputs_normal, (
            f"outputs_from_session: {outputs_from_session}, outputs_normal: {outputs_normal}"
        )


class TestSessionControlMrope(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--enable-streaming-session",
                "--context-length",
                "4096",
                "--mem-fraction-static",
                "0.5",
                "--max-running-requests",
                "4",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def post(self, path, **payload):
        response = requests.post(self.base_url + path, json=payload, timeout=180)
        response.raise_for_status()
        return response.json() if response.content else None

    @staticmethod
    def _images(size=112):
        images = []
        for color in ("red", "blue"):
            buffer = io.BytesIO()
            Image.new("RGB", (size, size), color).save(buffer, format="PNG")
            images.append(
                "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            )
        return images

    PROMPT = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "What color is this image?<|im_end|>\n<|im_start|>assistant\n"
    )
    SAMPLING = dict(
        temperature=0,
        max_new_tokens=8,
        ignore_eos=True,
        skip_special_tokens=False,
        no_stop_trim=True,
    )

    def test_image_append(self):
        images = self._images()
        prompt = self.PROMPT
        sampling = self.SAMPLING
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                salt = uuid.uuid4().hex
                sid = self.post(
                    "/open_session", capacity_of_str_len=4096, streaming=streaming
                )
                try:
                    first = self.post(
                        "/generate",
                        text=prompt,
                        image_data=images[:1],
                        session_params={"id": sid},
                        cache_salt=salt,
                        sampling_params=sampling,
                    )
                    self.assertEqual(len(first["output_ids"]), 8)
                    suffix = "<|im_end|>\n" + prompt
                    # Regular mode also branches from the first turn after an append.
                    for image in images[1:] + (images[:1] if not streaming else []):
                        # A separate cache namespace prevents the reference from warming the session.
                        reference = self.post(
                            "/generate",
                            text=prompt + first["text"] + suffix,
                            image_data=[images[0], image],
                            cache_salt=uuid.uuid4().hex,
                            sampling_params=sampling,
                        )
                        appended = self.post(
                            "/generate",
                            text=suffix,
                            image_data=[image],
                            session_params={"id": sid, "rid": first["meta_info"]["id"]},
                            cache_salt=salt,
                            sampling_params=sampling,
                        )
                        self.assertEqual(len(appended["output_ids"]), 8)
                        self.assertEqual(
                            appended["output_ids"], reference["output_ids"]
                        )
                        print(
                            "Session replay example: "
                            + json.dumps(
                                {
                                    "streaming": streaming,
                                    "new_image": "red"
                                    if image == images[0]
                                    else "blue",
                                    "first_reply": first["text"],
                                    "session_reply": appended["text"],
                                    "replay_reply": reference["text"],
                                    "session_ids": appended["output_ids"],
                                    "replay_ids": reference["output_ids"],
                                }
                            ),
                            flush=True,
                        )
                finally:
                    self.post("/close_session", session_id=sid)
                self.assertEqual(
                    requests.get(self.base_url + "/health", timeout=10).status_code, 200
                )

    def test_fork_after_an_image_turn(self):
        """A fork of a streaming session that holds images answers as the same
        context sent in full: its M-RoPE positions cover its own tokens, and none
        of a later turn's image. An image the fork brings continues the
        positions of the context it forks from."""
        images = self._images()
        suffix = "<|im_end|>\n<|im_start|>user\nAnd its shape?<|im_end|>\n<|im_start|>assistant\n"
        salt = uuid.uuid4().hex
        sid = self.post("/open_session", capacity_of_str_len=4096, streaming=True)
        try:
            first = self.post(
                "/generate",
                text=self.PROMPT,
                image_data=images[:1],
                session_params={"id": sid},
                cache_salt=salt,
                sampling_params=self.SAMPLING,
            )
            second = self.post(
                "/generate",
                text="<|im_end|>\n" + self.PROMPT,
                image_data=images[1:],
                session_params={"id": sid, "rid": first["meta_info"]["id"]},
                cache_salt=salt,
                sampling_params=self.SAMPLING,
            )
            # Each fork drops its turn's whole output, so it continues the prompt.
            with_image = "<|im_end|>\n" + self.PROMPT
            for label, turn, context, context_images, text, own_images in (
                (
                    "latest turn",
                    second,
                    self.PROMPT + first["text"] + "<|im_end|>\n" + self.PROMPT,
                    images,
                    suffix,
                    None,
                ),
                ("earlier turn", first, self.PROMPT, images[:1], suffix, None),
                (
                    "its own image",
                    first,
                    self.PROMPT,
                    images[:1],
                    with_image,
                    images[1:],
                ),
            ):
                fork = self.post(
                    "/generate",
                    text=text,
                    image_data=own_images,
                    session_params={
                        "id": sid,
                        "rid": turn["meta_info"]["id"],
                        "offset": -len(turn["output_ids"]),
                    },
                    cache_salt=salt,
                    sampling_params=self.SAMPLING,
                )
                reference = self.post(
                    "/generate",
                    text=context + text,
                    image_data=context_images + (own_images or []),
                    cache_salt=uuid.uuid4().hex,
                    sampling_params=self.SAMPLING,
                )
                self.assertEqual(
                    fork["meta_info"]["prompt_tokens"],
                    reference["meta_info"]["prompt_tokens"],
                    label,
                )
                self.assertEqual(fork["output_ids"], reference["output_ids"], label)
        finally:
            self.post("/close_session", session_id=sid)
        self.assertEqual(
            requests.get(self.base_url + "/health", timeout=10).status_code, 200
        )

    def test_share_history_across_a_new_image(self):
        """A new image changes a streaming session's cache namespace. A turn
        publishes only under the namespace its session's prefix is in: its KV
        is that path's too, and a second path over it would own it twice. A
        fork is keyed like its session, so it finds what the session shared."""
        # Turns span several pages even at a page size of 64.
        images = self._images(size=448)
        more = "Describe it in detail. " * 30 + "<|im_end|>\n<|im_start|>assistant\n"
        salt = uuid.uuid4().hex
        sid = self.post("/open_session", capacity_of_str_len=4096, streaming=True)
        try:
            turns, rid = [], None
            for text, turn_images in (
                (self.PROMPT, images[:1]),
                ("<|im_end|>\n<|im_start|>user\n" + more, []),
                ("<|im_end|>\n" + self.PROMPT, images[1:]),
                ("<|im_end|>\n<|im_start|>user\n" + more, []),
            ):
                turn = self.post(
                    "/generate",
                    text=text,
                    image_data=turn_images or None,
                    session_params={"id": sid, "rid": rid, "share_history": True},
                    cache_salt=salt,
                    sampling_params=self.SAMPLING,
                )
                turns.append(turn)
                rid = turn["meta_info"]["id"]
            # The second turn ran under the first image alone, so it shared.
            fork = self.post(
                "/generate",
                text="<|im_end|>\n<|im_start|>user\n" + more,
                session_params={
                    "id": sid,
                    "rid": turns[1]["meta_info"]["id"],
                    "offset": -len(turns[1]["output_ids"]),
                },
                cache_salt=salt,
                sampling_params=self.SAMPLING,
            )
            # Without share_history only the first prompt is in the tree.
            self.assertGreater(
                fork["meta_info"]["cached_tokens"],
                turns[0]["meta_info"]["prompt_tokens"],
            )
        finally:
            self.post("/close_session", session_id=sid)
        # The scheduler checks its pools for double-owned KV once idle.
        time.sleep(2)
        self.assertEqual(
            requests.get(self.base_url + "/health", timeout=10).status_code, 200
        )


if __name__ == "__main__":
    unittest.main()
