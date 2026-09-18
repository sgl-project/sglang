import multiprocessing
import time
from typing import List, Optional, Tuple

import requests
import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.serving_hook import ssl_verify_of
from sglang.srt.entrypoints.EngineBase import EngineBase
from sglang.srt.entrypoints.http_server import launch_server
from sglang.srt.server_args import ServerArgs, translate_renamed_kwargs
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.auth import admin_auth_headers, bearer_auth_headers
from sglang.srt.utils.xpu_tensor_shm import serialize_per_reader, staged_xpu_segments


def launch_server_process(server_args: ServerArgs) -> multiprocessing.Process:
    # Resolve here, not in the child: the pipeline probes the device, and a
    # forked child cannot re-initialize CUDA if this process already has. The
    # child's gate then finds nothing left to do.
    server_args.resolve_once()

    p = multiprocessing.Process(target=launch_server, args=(server_args,))
    p.start()

    base_url = server_args.url()
    timeout = 300.0  # Increased timeout to 5 minutes for downloading large models
    start_time = time.perf_counter()

    ssl_verify = ssl_verify_of(server_args)
    # The adapter's own configuration, not the bags: this runs in the parent,
    # and the record it was handed is published only inside the server child.
    cfg = resolving_view(server_args)

    with requests.Session() as session:
        while time.perf_counter() - start_time < timeout:
            try:
                headers = {
                    "Content-Type": "application/json; charset=utf-8",
                    "Authorization": f"Bearer {cfg.api_key}",
                }
                response = session.get(
                    f"{base_url}/health_generate", headers=headers, verify=ssl_verify
                )
                if response.status_code == 200:
                    return p
            except requests.RequestException:
                pass

            if not p.is_alive():
                raise Exception("Server process terminated unexpectedly.")

            time.sleep(2)

    p.terminate()
    raise TimeoutError("Server failed to start within the timeout period.")


class HttpServerEngineAdapter(EngineBase):
    """
    You can use this class to launch a server from a VerlEngine instance.
    We recommend using this class only you need to use http server.
    Otherwise, you can use Engine directly.
    """

    def __init__(self, **kwargs):
        translate_renamed_kwargs(kwargs)
        self.server_args = ServerArgs(**kwargs)
        # This process launches the server as a child and never publishes, so
        # every read here is of the record it just built -- a bag read would
        # either fail closed or answer for an unrelated engine in the process.
        cfg = resolving_view(self.server_args)
        print(f"Launch HttpServerEngineAdapter at: {cfg.host}:{cfg.port}")
        self.process = launch_server_process(self.server_args)

    def _make_request(self, endpoint: str, payload: Optional[dict] = None):
        """Make a POST request to the specified endpoint with the given payload.
        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)
        Returns:
            The JSON response from the server
        """
        response = self._post(endpoint, payload)
        response.raise_for_status()
        return response.json()

    def _post(self, endpoint: str, payload: Optional[dict] = None) -> requests.Response:
        url = f"{self.server_args.url()}/{endpoint}"
        cfg = resolving_view(self.server_args)
        # Every endpoint but /generate is an admin one, which takes the admin key when set.
        headers = (
            bearer_auth_headers(cfg.api_key)
            if endpoint == "generate"
            else admin_auth_headers(cfg.admin_api_key)
            or bearer_auth_headers(cfg.api_key)
        )
        return requests.post(
            url,
            json=payload or {},
            headers=headers,
            verify=ssl_verify_of(self.server_args),
        )

    def begin_weight_update(self, selector: str = "all"):
        return self._make_request("begin_weight_update", {"selector": selector})

    def end_weight_update(self):
        return self._make_request("end_weight_update")

    def update_weights_from_tensor(
        self,
        named_tensors: List[Tuple[str, torch.Tensor]],
        load_format: Optional[str] = None,
        flush_cache: bool = False,
    ):
        """
        Update model weights from tensor data. The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.
        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """

        cfg = resolving_view(self.server_args)
        with staged_xpu_segments(producer_owned=cfg.pp_size == 1) as staging:
            request = {
                "serialized_named_tensors": serialize_per_reader(
                    named_tensors, cfg.tp_size * cfg.pp_size, output_str=True
                ),
                "load_format": load_format,
                "flush_cache": flush_cache,
            }
            staging.hand_off()
            # The block ends once the server answers, whatever the status: a
            # failed or interrupted wait may leave a reader mid-read, an answer
            # does not.
            response = self._post("update_weights_from_tensor", request)
        response.raise_for_status()
        return response.json()

    def shutdown(self):
        kill_process_tree(self.process.pid, wait_timeout=60)

    def generate(
        self,
        prompt=None,
        sampling_params=None,
        input_ids=None,
        image_data=None,
        return_logprob=False,
        logprob_start_len=None,
        top_logprobs_num=None,
        token_ids_logprob=None,
        lora_path=None,
        custom_logit_processor=None,
        priority=None,
        session_id=None,
    ):
        payload = {
            "text": prompt,
            "sampling_params": sampling_params,
            "input_ids": input_ids,
            "image_data": image_data,
            "return_logprob": return_logprob,
            "logprob_start_len": logprob_start_len,
            "top_logprobs_num": top_logprobs_num,
            "token_ids_logprob": token_ids_logprob,
            "lora_path": lora_path,
            "custom_logit_processor": custom_logit_processor,
            "priority": priority,
            "session_id": session_id,
        }
        # Filter out None values
        payload = {k: v for k, v in payload.items() if v is not None}

        return self._make_request("generate", payload)

    def release_memory_occupation(self):
        return self._make_request("release_memory_occupation")

    def resume_memory_occupation(self):
        return self._make_request("resume_memory_occupation")

    def flush_cache(self):
        return self._make_request("flush_cache")
