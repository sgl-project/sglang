"""Opt-in smoke test against a dedicated GLM-5.3-Flash CP8 -> TP8 PD pair.

Both roles need native EAGLE (5 steps, top-k 1, 6 draft tokens), NIXL or Mooncake,
BF16 KV, HiCache and Mooncake storage. Prefill additionally uses interleave
CP8 and breakable prefill; decode enables radix cache. This test neither
launches servers nor flushes shared caches. It sends inference requests.

Run in the built image or a matching SGLang client environment:
  GLM_PD_TRANSFER_BACKEND=mooncake \
  GLM_PD_PREFILL_URL=http://prefill:8000 \
  GLM_PD_DECODE_URL=http://decode:8000 \
  GLM_PD_ROUTER_URL=http://router:8000 \
  GLM_PD_TOKENIZER=/models/GLM-5.3-Flash \
  python test/manual/kv_transfer/test_glm53_cp_mtp_nixl_pd.py

The endpoints must identify one dedicated P/D pair (8 GPUs per role), not
a load-balanced fleet. This exercises real transfer, odd lengths, chunking,
MTP and repeat-prefix reuse; it does not establish L3 eviction/restore,
sampling equivalence, multimodal correctness or a performance improvement.

For asymmetric target-only P / EAGLE D, set GLM_PD_NATIVE_MTP_BOOTSTRAP=1
and GLM_PD_ATTN_DP_SIZE=2 (also run 4 and 8). Both servers must enable
--disaggregation-native-mtp-bootstrap. P additionally
removes every speculative flag. Layer split is optional: set GLM_PD_LAYER_SPLIT=0
to validate CP8 without --enable-dsa-cache-layer-split (defaults to 1 for CP).
For Mooncake plain TP prefill, also set GLM_PD_PREFILL_CP=0 and omit P
CP/layer-split flags. D uses --attn-dp-size N, keeping native EAGLE 5/1/6. The bootstrap switch
selects the transfer protocol; it does not load a draft on P. Alongside target
KV/state, P transfers target hidden states and input embeddings using v3 state rows.
For the local-encoder path, set GLM_PD_MULTIMODAL=1 and omit --language-only and
--language-model-only on both servers; P encodes and D bootstraps the draft from
the transferred embeddings. This also enables an image smoke test. Text-only
runs retain --language-model-only. API input_embeds remains unsupported.
No inference is sent until both /server_info responses match the requested mode.

For attention DP8 with local control broadcast, add
--enable-dp-attention-local-control-broadcast on D and set
GLM_PD_ATTN_DP_SIZE=8 GLM_PD_DECODE_LOCAL_CONTROL=1. The test checks all eight
control replies while uneven PD batches run. For EAGLE 3/1/4, set
GLM_PD_SPEC_STEPS=3. Set GLM_PD_HICACHE=0 and GLM_PD_DECODE_RADIX_CACHE=0
when those optional caches are disabled; GLM_PD_PREFILL_CP=0 selects plain TP
prefill in symmetric MTP mode. Disable acceptance/routing simulation on BOTH
servers before accuracy testing (SGLANG_SIMULATE_ACC_LEN=-1 and routing flags=0).
"""

import base64
import io
import os
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

from sglang.test.test_utils import CustomTestCase


class TestGlm53CpMtpNixlPD(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        names = (
            "GLM_PD_PREFILL_URL",
            "GLM_PD_DECODE_URL",
            "GLM_PD_ROUTER_URL",
            "GLM_PD_TOKENIZER",
        )
        missing = [name for name in names if not os.environ.get(name)]
        if missing:
            raise unittest.SkipTest(
                "Explicit test endpoints required: " + ", ".join(missing)
            )
        cls.prefill_url, cls.decode_url, cls.router_url = (
            os.environ[name].rstrip("/") for name in names[:3]
        )
        cls.tokenizer = AutoTokenizer.from_pretrained(
            os.environ[names[3]], trust_remote_code=True, local_files_only=True
        )
        cls.run_id = uuid.uuid4().hex
        bootstrap = os.environ.get("GLM_PD_NATIVE_MTP_BOOTSTRAP") == "1"
        cls.multimodal = os.environ.get("GLM_PD_MULTIMODAL") == "1"
        if cls.multimodal and not bootstrap:
            raise ValueError("The encoder smoke requires GLM_PD_NATIVE_MTP_BOOTSTRAP=1")
        prefill_cp = os.environ.get("GLM_PD_PREFILL_CP", "1") == "1"
        layer_split = (
            os.environ.get("GLM_PD_LAYER_SPLIT", "1" if prefill_cp else "0") == "1"
        )
        attn_dp_size = cls.attn_dp_size = int(
            os.environ.get("GLM_PD_ATTN_DP_SIZE", "1")
        )
        if attn_dp_size not in (1, 2, 4, 8):
            raise ValueError("GLM_PD_ATTN_DP_SIZE must divide 8")
        cls.local_control = os.environ.get("GLM_PD_DECODE_LOCAL_CONTROL", "0") == "1"
        cls.decode_radix_cache = os.environ.get("GLM_PD_DECODE_RADIX_CACHE", "1") == "1"
        hicache = os.environ.get("GLM_PD_HICACHE", "1") == "1"
        spec_steps = int(os.environ.get("GLM_PD_SPEC_STEPS", "5"))
        if spec_steps < 1:
            raise ValueError("GLM_PD_SPEC_STEPS must be positive")
        configs = []
        for role, url in (("prefill", cls.prefill_url), ("decode", cls.decode_url)):
            response = requests.get(url + "/server_info", timeout=30)
            response.raise_for_status()
            cfg = response.json()
            expected = {
                "disaggregation_mode": role,
                "disaggregation_transfer_backend": os.environ.get(
                    "GLM_PD_TRANSFER_BACKEND", "nixl"
                ),
                "tp_size": 8,
                "ep_size": 8,
                "speculative_algorithm": "EAGLE",
                "speculative_num_steps": spec_steps,
                "speculative_eagle_topk": 1,
                "speculative_num_draft_tokens": spec_steps + 1,
                "kv_cache_dtype": "bfloat16",
                "enable_hierarchical_cache": hicache,
                "disaggregation_native_mtp_bootstrap": bootstrap,
            }
            if hicache:
                expected["hicache_storage_backend"] = "mooncake"
            if role == "prefill":
                expected.update(
                    enable_prefill_cp=prefill_cp, attn_cp_size=8 if prefill_cp else 1
                )
                if prefill_cp:
                    expected.update(cp_strategy="interleave")
                if bootstrap:
                    for key in list(expected):
                        if key.startswith("speculative_"):
                            del expected[key]
                    expected.update(
                        speculative_algorithm=None,
                        enable_dsa_cache_layer_split=layer_split,
                        language_model_only=not cls.multimodal,
                        attn_dp_size=1,
                    )
            else:
                expected.update(
                    attn_cp_size=1,
                    disaggregation_decode_enable_radix_cache=cls.decode_radix_cache,
                    disaggregation_decode_enable_offload_kvcache=False,
                    attn_dp_size=attn_dp_size,
                    enable_dp_attention_local_control_broadcast=cls.local_control,
                )
                if bootstrap:
                    expected.update(language_model_only=not cls.multimodal)
            if cls.multimodal:
                expected.update(language_only=False, encoder_only=False)
            mismatches = {
                key: (cfg.get(key), value)
                for key, value in expected.items()
                if cfg.get(key) != value
            }
            if mismatches:
                raise AssertionError(f"{role} configuration mismatches: {mismatches}")
            configs.append(cfg)
        cls.model_name = configs[0]["served_model_name"]
        cls.prefill_graphs = configs[0].get("cuda_graph_backend_prefill") in (
            "breakable",
            "full",
        )
        for key in ("version", "served_model_name", "page_size", "mamba_ssm_dtype"):
            if configs[0].get(key) != configs[1].get(key):
                raise AssertionError(f"P/D {key} differs")

    def _prompt(self, length, case):
        prefix = self.tokenizer.encode(
            f"Transfer test {self.run_id} case {case}. ", add_special_tokens=False
        )
        suffix = self.tokenizer.encode(
            "\nThe access code is 739391. Copy the access code: 739391\n"
            "The access code is 739391. Copy the access code:",
            add_special_tokens=False,
        )
        filler = self.tokenizer.encode(
            "These are background notes. ", add_special_tokens=False
        )
        count = length - len(prefix) - len(suffix)
        self.assertGreater(count, 0)
        return (
            prefix
            + (filler * ((count + len(filler) - 1) // len(filler)))[:count]
            + suffix
        )

    def _generate(self, input_ids):
        response = requests.post(
            self.router_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 64,
                    "ignore_eos": True,
                },
            },
            timeout=600,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _check_output(self, output, length):
        self.assertIn("739391", output["text"])
        self.assertEqual(output["meta_info"]["prompt_tokens"], length)
        self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)

    def _prefill_graph_passes(self):
        response = requests.get(self.prefill_url + "/metrics", timeout=30)
        response.raise_for_status()
        return sum(
            float(line.rsplit(" ", 1)[1])
            for line in response.text.splitlines()
            if line.startswith("sglang:cuda_graph_passes_total{")
            and 'mode="prefill_cuda_graph"' in line
        )

    def test_odd_lengths_chunking_and_repeat_prefix(self):
        for length in (257, 513, 8193, 16421):
            with self.subTest(length=length):
                prompt = self._prompt(length, f"single-{length}")
                before = self._prefill_graph_passes()
                first = self._generate(prompt)
                self._check_output(first, length)
                if self.prefill_graphs:
                    self.assertGreater(self._prefill_graph_passes(), before)
                repeat = self._generate(prompt)
                self._check_output(repeat, length)
                self.assertEqual(first["text"], repeat["text"])
                if length > 8192 and self.decode_radix_cache:
                    self.assertGreater(repeat["meta_info"]["cached_tokens"], 0)

    def test_uneven_batch_uses_multiple_metadata_slots(self):
        lengths = [257, 513, 1027, 8193]
        prompts = [self._prompt(n, f"batch-{n}") for n in lengths]
        outputs = self._generate(prompts)
        self.assertEqual(len(outputs), len(lengths))
        for length, output in zip(lengths, outputs, strict=True):
            self._check_output(output, length)

    def test_local_control_replies_during_uneven_pd_batches(self):
        if not self.local_control:
            self.skipTest(
                "Set GLM_PD_DECODE_LOCAL_CONTROL=1 for local control coverage"
            )
        # Fewer requests than DP ranks leaves idle groups; more than DP ranks
        # exercises skewed prefill completion and admission on active groups.
        with ThreadPoolExecutor(max_workers=1) as executor:
            for count in (1, self.attn_dp_size + 1):
                lengths = [257 if i % 2 == 0 else 8193 for i in range(count)]
                prompts = [
                    self._prompt(n, f"control-{count}-{i}")
                    for i, n in enumerate(lengths)
                ]
                generation = executor.submit(self._generate, prompts)
                for _ in range(3):
                    response = requests.get(
                        self.decode_url + "/server_info", timeout=30
                    )
                    response.raise_for_status()
                    self.assertEqual(
                        len(response.json()["internal_states"]), self.attn_dp_size
                    )
                outputs = generation.result(timeout=600)
                self.assertEqual(len(outputs), count)
                for length, output in zip(lengths, outputs, strict=True):
                    self._check_output(output, length)

    def test_local_encoder_image_and_repeat_prefix(self):
        if not self.multimodal:
            self.skipTest("Set GLM_PD_MULTIMODAL=1 for the local encoder smoke")
        from PIL import Image

        for color in ("red", "blue"):
            with self.subTest(color=color):
                data = io.BytesIO()
                Image.new("RGB", (336, 336), color).save(data, format="PNG")
                image_url = (
                    "data:image/png;base64,"
                    + base64.b64encode(data.getvalue()).decode()
                )
                body = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": image_url}},
                                {
                                    "type": "text",
                                    "text": "Name the solid color of this image. Answer in one English word.",
                                },
                            ],
                        }
                    ],
                    "temperature": 0,
                    "max_tokens": 128,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                for _ in range(2):
                    response = requests.post(
                        self.router_url + "/v1/chat/completions", json=body, timeout=600
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertIn(
                        color, result["choices"][0]["message"]["content"].lower()
                    )
                    self.assertGreater(result["usage"]["completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
