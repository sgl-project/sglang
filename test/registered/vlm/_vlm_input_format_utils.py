"""Shared base fixture for VLM multimodal input-format E2E tests."""

import gc
import json
import traceback
from io import BytesIO
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor

from sglang import Engine
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.hf_transformers import _fix_added_tokens_encoding
from sglang.srt.parser.conversation import generate_chat_conv
from sglang.srt.utils.device import is_cuda, is_xpu
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import empty_gpu_cache
from sglang.test.vlm_utils import (
    IMAGE_MAN_IRONING_URL,
    IMAGE_SGL_LOGO_URL,
    get_or_download_file,
)

register_cuda_ci(
    est_time=0,
    stage="extra-a",
    runner_config="1-gpu-small",
    disabled="Shared base fixture for VLM input-format tests",
)

_is_cuda = is_cuda()
_is_xpu = is_xpu()


class VLMInputTestBase:
    model_path = None
    chat_template = None
    mem_fraction_static = 0.8
    processor = None
    visual = None  # Should be a callable for precomputed embeddings
    engine = None

    @classmethod
    def setUpClass(cls):
        assert cls.model_path is not None, "Set model_path in subclass"
        assert cls.chat_template is not None, "Set chat_template in subclass"

        cls.image_urls = [IMAGE_MAN_IRONING_URL, IMAGE_SGL_LOGO_URL]
        if _is_cuda:
            cls.device = torch.device("cuda")
        elif _is_xpu:
            cls.device = torch.device("xpu")
        else:
            cls.device = torch.device("cpu")

        cls.main_image = []
        for image_url in cls.image_urls:
            with open(get_or_download_file(image_url), "rb") as image_file:
                cls.main_image.append(Image.open(BytesIO(image_file.read())))

        cls.processor = AutoProcessor.from_pretrained(
            cls.model_path, trust_remote_code=True
        )
        _fix_added_tokens_encoding(cls.processor.tokenizer)
        cls._init_visual_with_cleanup()
        cls._start_engine()

    @classmethod
    def _init_visual_with_cleanup(cls):
        try:
            cls._init_visual()
        except BaseException as exc:
            # Failed initializers can retain the parent model in their traceback
            # while CustomTestCase runs tearDownClass. Drop those local references
            # including chained errors from model loaders, so teardown can free
            # the modules already moved to the device.
            pending = [exc]
            seen = set()
            while pending:
                error = pending.pop()
                if id(error) in seen:
                    continue
                seen.add(id(error))
                traceback.clear_frames(error.__traceback__)
                pending.extend(
                    cause
                    for cause in (error.__cause__, error.__context__)
                    if cause is not None
                )
            raise

    @classmethod
    def _init_visual(cls):
        """Override in subclass to set up cls.visual as a callable for precomputed embeddings."""
        raise NotImplementedError

    @classmethod
    def _start_engine(cls):
        # One engine per class: every test only reads through it. The tests are
        # sync rather than async because the tokenizer manager pins handle_loop
        # to the loop of the first request, so a per-test loop would strand it.
        cls.engine = Engine(
            model_path=cls.model_path,
            chat_template=cls.chat_template,
            device=cls.device.type,
            mem_fraction_static=cls.mem_fraction_static,
            enable_multimodal=True,
            disable_cuda_graph=True,
            trust_remote_code=True,
        )

    @classmethod
    def tearDownClass(cls):
        # CustomTestCase runs tearDownClass even when setUpClass raised.
        try:
            if cls.engine is not None:
                cls.engine.shutdown()
        finally:
            cls.engine = None
            # These vision modules belong to the test process, independently of
            # the engine. Release them even if engine shutdown fails.
            for name in tuple(vars(cls)):
                if isinstance(getattr(cls, name), torch.nn.Module):
                    setattr(cls, name, None)
            gc.collect()
            empty_gpu_cache()

    def verify_response(self, output):
        # The goal is to check that the model roughly understands:
        #   - image 1: taxi / car scene
        #   - image 2: SGL logo / company
        # We intentionally keep the check keyword-based and loose to avoid
        # overfitting to a specific phrasing.
        out_text = output["text"].lower()

        assert any(w in out_text for w in ("taxi", "cab", "car")), out_text

        has_sg_or_logo_side = any(
            kw in out_text
            for kw in (
                "sg ",
                "sgl",
                " sgl",
                "logo",
                "software guidance",
                "labs",
                "laborator",
                "company",
                " text",
            )
        )
        assert has_sg_or_logo_side, out_text

    def get_completion_request(self) -> ChatCompletionRequest:
        json_structure = {
            "model": self.model_path,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": self.image_urls[0]}},
                        {"type": "image_url", "image_url": {"url": self.image_urls[1]}},
                        {
                            "type": "text",
                            "text": "Describe both the first image and the second image in detail separately.",  # update prompt, ensure kimi-vl understands the images separately.
                        },
                    ],
                }
            ],
        }
        json_str = json.dumps(json_structure)
        return ChatCompletionRequest.model_validate_json(json_str)

    def get_processor_output(self, req: Optional[ChatCompletionRequest] = None):
        if req is None:
            req = self.get_completion_request()
        conv = generate_chat_conv(req, template_name=self.chat_template)
        text = conv.get_prompt()

        # Process inputs using processor
        inputs = self.processor(
            text=[text],
            images=self.main_image,
            return_tensors="pt",
        ).to(self.device)

        return inputs, text

    def test_accepts_image(self):
        req = self.get_completion_request()
        conv = generate_chat_conv(req, template_name=self.chat_template)
        text = conv.get_prompt()
        output = self.engine.generate(
            prompt=text,
            image_data=self.main_image,
            sampling_params=dict(temperature=0.0, max_new_tokens=512),
        )
        self.verify_response(output)

    def test_accepts_precomputed_embeddings(self):
        req = self.get_completion_request()
        processor_output, _ = self.get_processor_output(req=req)

        with torch.inference_mode():
            precomputed_embeddings = self.__class__.visual(processor_output)

        output = self.engine.generate(
            input_ids=processor_output["input_ids"][0].detach().cpu().tolist(),
            image_data=[
                self._precomputed_image_data(processor_output, precomputed_embeddings)
            ],
            sampling_params=dict(temperature=0.0, max_new_tokens=512),
        )
        self.verify_response(output)

    def test_accepts_processor_output(self):
        req = self.get_completion_request()
        processor_output, prompt = self.get_processor_output(req=req)
        output = self.engine.generate(
            input_ids=processor_output["input_ids"][0].detach().cpu().tolist(),
            image_data=[self._processor_output_image_data(processor_output)],
            sampling_params=dict(temperature=0.0, max_new_tokens=512),
        )
        self.verify_response(output)

    def _precomputed_image_data(self, processor_output, precomputed_embeddings):
        """This should not be overridden."""
        return dict(
            processor_output,
            format="precomputed_embedding",
            feature=precomputed_embeddings,
        )

    def _processor_output_image_data(self, processor_output):
        """Override in subclass to pass the correct set of arguments."""
        raise NotImplementedError
