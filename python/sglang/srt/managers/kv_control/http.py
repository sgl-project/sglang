# SPDX-License-Identifier: Apache-2.0
"""HTTP facade for the same typed scheduler control service used by Engine."""

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute


def create_kv_control_router(get_manager, *, route_class=APIRoute) -> APIRouter:
    router = APIRouter(route_class=route_class)

    async def send(command):
        reply = await get_manager().kv_control(command)
        code = reply.get("error", {}).get("code")
        status = (
            200
            if reply["success"]
            else {
                "unsupported": 503,
                "unavailable": 503,
                "capacity": 429,
                "missing": 404,
                "conflict": 409,
                "stale_epoch": 409,
                "wrong_engine": 409,
                "incompatible_namespace": 409,
                "busy": 409,
            }.get(code, 400)
        )
        return JSONResponse(reply, status_code=status)

    @router.get("/v1/kv/capabilities")
    async def capabilities():
        return await send({"kind": "capabilities"})

    @router.post("/v1/kv/control")
    async def control(command: dict):
        return await send(command)

    return router


def install_kv_control_routes(app, get_manager):
    app.include_router(create_kv_control_router(get_manager))
