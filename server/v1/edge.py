"""Edge registry, JWKS, relay + tunnel (BR-F2/F3/F4, OMI-F11) and capabilities (OMI-F1)."""
import asyncio
import base64
import json
import os
import secrets
import time
import uuid
from datetime import datetime
from typing import Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from server import jwt_keys
from server.auth import decode_token_any, get_current_user, get_db
from server.db import EdgeNode, User

router = APIRouter(tags=["edge"])
tunnel_router = APIRouter(tags=["edge"])
capabilities_router = APIRouter(tags=["edge"])

NODE_TOKEN_TTL_S = 365 * 24 * 3600
HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "upgrade", "cookie"}


class RegisterRequest(BaseModel):
    kind: Literal["edge", "node"]
    name: str = Field(min_length=1, max_length=128)
    hostname: str = Field(max_length=255)

    model_config = {"extra": "forbid"}


def _issue_node_token(node_id: str, kind: str, user_id: int) -> str:
    claims = {"sub": node_id, "kind": kind, "owner": user_id, "scopes": [kind],
              "exp": int(time.time()) + NODE_TOKEN_TTL_S}
    if jwt_keys.enabled():
        return jwt_keys.sign(claims)
    from server.auth import create_access_token
    return create_access_token(claims, domain="device")


@router.get("/auth/jwks.json")
def jwks():
    return jwt_keys.jwks()


@router.post("/edge/register", status_code=201)
def register(req: RegisterRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    node_id = f"{req.kind}-{uuid.uuid4().hex[:12]}"
    db.add(EdgeNode(node_id=node_id, user_id=user.userId, kind=req.kind, name=req.name, hostname=req.hostname))
    db.commit()
    token = _issue_node_token(node_id, req.kind, user.userId)
    return {"node_id": node_id, "token": token, "mqtt": {"username": node_id, "password": token}}


@router.get("/edge/nodes")
def nodes(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(EdgeNode).filter(EdgeNode.user_id == user.userId).order_by(EdgeNode.created_at).all()
    return {"nodes": [{"node_id": r.node_id, "kind": r.kind, "name": r.name, "hostname": r.hostname,
                       "online": r.kind == "edge" and r.user_id in HUB.tunnels,
                       "created_at": r.created_at.isoformat() if r.created_at else None,
                       "last_seen_at": r.last_seen_at.isoformat() if r.last_seen_at else None} for r in rows]}


class Tunnel:
    def __init__(self, ws: WebSocket, version: int):
        self.ws, self.version = ws, version
        self.pending: Dict[str, asyncio.Queue] = {}
        self.lock = asyncio.Lock()

    async def send(self, frame: dict):
        async with self.lock:
            await self.ws.send_text(json.dumps(frame))


class Hub:
    def __init__(self):
        self.tunnels: Dict[int, Tunnel] = {}


HUB = Hub()


def _edge_claims(token: str) -> Optional[dict]:
    try:
        payload, _ = decode_token_any(token)
    except Exception:
        return None
    return payload if payload.get("kind") == "edge" and payload.get("owner") is not None else None


@tunnel_router.websocket("/edge/tunnel")
async def edge_tunnel(ws: WebSocket, token: str = "", v: int = 1):
    claims = _edge_claims(token)
    if not claims:
        await ws.close(code=4401)
        return
    await ws.accept()
    owner = int(claims["owner"])
    tun = Tunnel(ws, 2 if v >= 2 else 1)
    old = HUB.tunnels.get(owner)
    HUB.tunnels[owner] = tun  # newest wins
    if old:
        try:
            await old.ws.close(code=4000)
        except Exception:
            pass
    try:
        while True:
            frame = json.loads(await ws.receive_text())
            key = frame.get("sid") or frame.get("id")
            if frame.get("type") == "ping" or key not in tun.pending:
                continue
            await tun.pending[key].put(frame)
    except Exception:
        pass
    finally:
        if HUB.tunnels.get(owner) is tun:
            HUB.tunnels.pop(owner, None)
        for q in tun.pending.values():
            q.put_nowait({"type": "stream_close", "error": "tunnel closed"})


def _relay_timeout() -> float:
    return float(os.getenv("RELAY_TIMEOUT_S", "30"))


@router.api_route("/relay/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
async def relay(path: str, request: Request, user: User = Depends(get_current_user)):
    tun = HUB.tunnels.get(user.userId)
    if not tun:
        return JSONResponse({"detail": "edge offline"}, status_code=503)
    target = "/" + path + (f"?{request.url.query}" if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    body = await request.body()
    key = uuid.uuid4().hex
    q: asyncio.Queue = asyncio.Queue()
    tun.pending[key] = q
    if tun.version >= 2:
        frame = {"type": "stream_open", "sid": key, "kind": "sse", "path": target, "headers": headers,
                 "method": request.method if request.method in ("GET", "POST") else "POST"}
    else:
        frame = {"id": key, "method": request.method, "path": target, "headers": headers}
    if body:
        frame["body_b64"] = base64.b64encode(body).decode()
    await tun.send(frame)
    try:
        first = await asyncio.wait_for(q.get(), _relay_timeout())
    except asyncio.TimeoutError:
        tun.pending.pop(key, None)
        return JSONResponse({"detail": "edge timeout"}, status_code=504)
    if first.get("type") != "stream_accept":
        tun.pending.pop(key, None)
        if "status" not in first:
            return JSONResponse({"detail": "edge closed"}, status_code=502)
        out = {k: v for k, v in (first.get("headers") or {}).items() if k.lower() not in HOP_HEADERS}
        return Response(base64.b64decode(first.get("body_b64", "")), status_code=first["status"], headers=out)

    async def chunks():
        try:
            while True:
                f = await asyncio.wait_for(q.get(), _relay_timeout())
                if f.get("type") == "stream_data":
                    yield base64.b64decode(f.get("data_b64", ""))
                elif f.get("type") == "stream_close":
                    return
        finally:
            tun.pending.pop(key, None)

    hdrs = first.get("headers") or {}
    return StreamingResponse(chunks(), status_code=first["status"],
                             media_type=hdrs.get("content-type", "application/octet-stream"),
                             headers={k: v for k, v in hdrs.items() if k.lower() not in HOP_HEADERS | {"content-type"}})


@capabilities_router.get("/edge/capabilities")
def capabilities(request: Request, user: User = Depends(get_current_user)):
    return request.app.state.capabilities
