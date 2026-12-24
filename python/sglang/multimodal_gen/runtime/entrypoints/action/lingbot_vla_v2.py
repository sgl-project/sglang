# SPDX-License-Identifier: Apache-2.0
"""RoboTwin's deployment websocket, alongside the standard SGLang action API."""

from time import perf_counter

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from sglang.multimodal_gen.runtime.entrypoints.action import api, openpi
from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
    action_metadata,
    infer_action,
    pack_msgpack,
    unpack_msgpack,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
router = APIRouter()
router.include_router(api.router)
router.include_router(openpi.router)


@router.websocket("/")
async def robotwin_policy(websocket: WebSocket):
    server_args = websocket.app.state.server_args
    await websocket.accept()
    await websocket.send_bytes(pack_msgpack(action_metadata(server_args)))
    previous_ms = None
    try:
        while True:
            observation = unpack_msgpack(await websocket.receive_bytes())
            start = perf_counter()
            if observation.get("reset"):
                if observation.get("robo_name") != "robotwin":
                    raise ValueError("This endpoint is calibrated for robotwin")
                model_path = observation.get("path_to_pi_model")
                if model_path is not None and model_path != server_args.model_path:
                    raise ValueError(
                        "Start a separate server to use another checkpoint"
                    )
                # Full chunks are computed independently for each observation.
                previous_ms = None
                action = None
            else:
                observation["output_format"] = "numpy"
                output = await infer_action(observation, server_args)
                action = output["actions"]
            timing = {"infer_ms": (perf_counter() - start) * 1000}
            if previous_ms is not None:
                timing["prev_total_ms"] = previous_ms
            await websocket.send_bytes(
                pack_msgpack({"action": action, "server_timing": timing})
            )
            previous_ms = (perf_counter() - start) * 1000
    except WebSocketDisconnect:
        pass
    except ValueError as error:
        # The official client treats a text frame as a policy error.
        await websocket.send_text(str(error))
        await websocket.close(code=1008)
    except Exception as error:
        logger.exception("RoboTwin policy request failed")
        await websocket.send_text(str(error))
        await websocket.close(code=1011)
