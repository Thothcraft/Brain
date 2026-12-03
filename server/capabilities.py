"""Omi route-family capabilities (D16): derived from mounted routes + the vendored route matrix."""
from pathlib import Path

import yaml
from fastapi import Request
from fastapi.responses import JSONResponse

MATRIX = Path(__file__).parent / "data" / "omi-route-matrix.yaml"
ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]


def _matrix():
    return yaml.safe_load(MATRIX.read_text())


def route_paths(routes, prefix: str = "") -> list:
    """Flatten mounted paths, including FastAPI>=0.16x lazily included routers."""
    out = []
    for r in routes:
        if hasattr(r, "original_router"):
            ctx = getattr(r, "include_context", None)
            out += route_paths(r.original_router.routes, prefix + (getattr(ctx, "prefix", "") or ""))
        elif getattr(r, "path", None) is not None:
            out.append(prefix + r.path)
    return out


def compute(app, profile: str) -> dict:
    paths = route_paths(app.routes)
    fams = {}
    for row in _matrix()["routes"]:
        fam, tier = row["family"], row["tier"]
        mounted = any(p == fam or p.startswith(fam + "/") for p in paths)
        if tier == "not_supported":
            st = {"state": "not_supported", "reason": "not offered on the edge (D16)"}
        elif tier == "cloud":
            st = {"state": "relay_only", "requires_internet": True}
        elif mounted:
            st = {"state": "native"}
        else:
            st = {"state": "not_supported", "reason": "not yet ported"}
        fams[fam] = st
    return {"profile": profile, "matrix_version": _matrix()["version"], "families": fams,
            "providers": {"llm": "ollama", "stt": "faster-whisper", "tts": "piper",
                          "embeddings": "ollama", "cloud_fallback": False}}


def _family_of(path: str, families) -> str:
    return next((f for f in families if path == f or path.startswith(f + "/")), "")


def install(app, profile: str):
    from fastapi.exception_handlers import http_exception_handler
    from starlette.exceptions import HTTPException as StarletteHTTPException

    caps = compute(app, profile)
    app.state.capabilities = caps
    if profile == "cloud":
        return
    unsupported = sorted((f for f, st in caps["families"].items() if st["state"] == "not_supported"),
                         key=len, reverse=True)

    @app.exception_handler(StarletteHTTPException)
    async def _unmatched_family_is_501(request: Request, exc: StarletteHTTPException):
        # Only router-level misses (no handler matched) become 501; handler 404s keep their meaning.
        if exc.status_code in (404, 405) and exc.detail in ("Not Found", "Method Not Allowed") \
                and _family_of(request.url.path, unsupported):
            return JSONResponse({"detail": "not supported on this brain", "code": "not_supported"},
                                status_code=501)
        return await http_exception_handler(request, exc)
