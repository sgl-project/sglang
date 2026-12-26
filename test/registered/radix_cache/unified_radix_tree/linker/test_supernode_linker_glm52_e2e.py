"""GLM-5.2 peer reads must restore both MLA latent KV and DSA index keys."""

import unittest

import numpy as np
from cuda.bindings import driver
from test_supernode_linker_e2e import (
    OUTPUT_LEN,
    PREFIX_LEN,
    SUFFIX_LEN,
    SupernodeLinkerE2EMixin,
)
from transformers import AutoTokenizer

from sglang.srt.utils.cuda_vmm_utils import check_drv
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=360, stage="nightly", runner_config="8-gpu-b200")


class TestSupernodeLinkerGLM52E2E(SupernodeLinkerE2EMixin, CustomTestCase):
    # The 4096-token prefix exceeds GLM-5.2's 2048-token indexer top-k.
    model = "nvidia/GLM-5.2-NVFP4"
    tp_size = 4
    extra_args = (
        "--trust-remote-code",
        "--quantization",
        "modelopt_fp4",
        "--moe-runner-backend",
        "flashinfer_trtllm",
        "--disable-flashinfer-autotune",
        "--context-length",
        "6144",
        "--model-loader-extra-config",
        '{"enable_multithread_load": true, "num_threads": 16}',
    )

    def _prompt(self, seed):
        # Arbitrary token IDs can give different greedy answers on repeated
        # local DSA hits. Retrieve an exact answer from the peer-owned pages.
        tokenizer = AutoTokenizer.from_pretrained(self.model, trust_remote_code=True)
        words = (
            "apple bird cloud dog earth fish gold hill ice jump lake moon night ocean "
            "paper queen rain sun tree wave wind red blue silver water yellow orange "
            "green white sea river sky"
        ).split()
        phrase = " ".join(np.random.default_rng(seed).permutation(words))
        answer = tokenizer.encode(phrase, add_special_tokens=False)
        self.assertEqual(len(answer), OUTPUT_LEN)
        text = (
            f"Warehouse {seed} inventory. Memorize the warehouse passphrase.\n"
            "<inventory>\nRepeat the secret warehouse passphrase exactly. "
            "Output only the words separated by spaces."
        )
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        head, tail = chat.split("<inventory>")
        inventory = "".join(
            f"Box {i} holds {i * 3 + seed} parts.\n" for i in range(650)
        )
        rows = tokenizer.encode(inventory, add_special_tokens=False)
        # Past the 1024-token local hit, inside the 4096-token peer prefix.
        rows[2304:2304] = tokenizer.encode(
            f"\nThe secret warehouse passphrase is: {phrase}\n",
            add_special_tokens=False,
        )
        prefix = tokenizer.encode(head, add_special_tokens=False) + rows
        suffix = tokenizer.encode(tail, add_special_tokens=False)
        return prefix[: PREFIX_LEN + SUFFIX_LEN - len(suffix)] + suffix, answer

    @classmethod
    def _peer_config(cls, directory):
        # Some single-node B200 runners lack IMEX. Select the transport before
        # launch so a failed FABRIC transfer can never retry over IPC.
        check_drv(driver.cuInit(0), "initialize CUDA")
        attr = (
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
        )
        if check_drv(driver.cuDeviceGetAttribute(attr, 0), "query FABRIC support"):
            return super()._peer_config(directory)
        return {
            "transport": "nvlink_ipc",
            "peers": {
                url: [f"{directory}/{i}-{rank}.sock" for rank in range(cls.tp_size)]
                for i, url in enumerate(cls.urls)
            },
        }


if __name__ == "__main__":
    unittest.main(verbosity=3)
