"""FastAPI + WebSocket server for the Three.js EmployMe viewer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


class StateHub:
    """Broadcast environment snapshots to connected Three.js clients."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.latest: dict[str, Any] | None = None
        self._lock = asyncio.Lock()
        self.command_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.clients.add(websocket)
            if self.latest is not None:
                await websocket.send_text(json.dumps(self.latest))

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self.clients.discard(websocket)

    async def publish(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message)
        self.latest = message
        async with self._lock:
            dead: list[WebSocket] = []
            for client in self.clients:
                try:
                    await client.send_text(payload)
                except Exception:
                    dead.append(client)
            for client in dead:
                self.clients.discard(client)


def create_app(
    hub: StateHub,
    on_ready: Callable[[], Any] | None = None,
) -> FastAPI:
    app = FastAPI(title="EmployMe Three.js Viewer")
    app.state.hub = hub

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_ROOT / "index.html")

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await hub.connect(websocket)
        if on_ready is not None:
            result = on_ready()
            if asyncio.iscoroutine(result):
                await result
        try:
            while True:
                text = await websocket.receive_text()
                try:
                    message = json.loads(text)
                except Exception:
                    continue

                # Client -> server control messages (pause/auto/next)
                if isinstance(message, dict) and message.get("type") == "control":
                    payload = message.get("payload") or {}
                    if isinstance(payload, dict):
                        await hub.command_queue.put(payload)
        except WebSocketDisconnect:
            await hub.disconnect(websocket)
        except Exception:
            await hub.disconnect(websocket)

    if WEB_ROOT.exists():
        app.mount("/static", StaticFiles(directory=WEB_ROOT / "static"), name="static")

    return app
