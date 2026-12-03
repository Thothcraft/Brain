"""Router sets per BRAIN_PROFILE (BR-N7, RAILWAY_MINIMIZATION.md)."""
import os

PROFILES = ("cloud", "edge", "full")


def current(profile=None) -> str:
    p = (profile or os.getenv("BRAIN_PROFILE") or "full").lower()
    if p not in PROFILES:
        raise ValueError(f"BRAIN_PROFILE must be one of {PROFILES}, got {p!r}")
    return p


def mount(app, profile: str, api_prefix: str):
    from fastapi import APIRouter
    from server.endpoints import (activity_endpoints, admin_endpoints, ai_endpoints, auth_endpoints,
                                  data_endpoints, dataset_endpoints, device_endpoints, file_endpoints,
                                  folders, labs_endpoints, network_endpoints, sensor_endpoints,
                                  spatial_endpoints, stripe_endpoints, system_endpoints,
                                  validation_endpoints, webhook_endpoints, node_ws)
    from server.v1 import (app_compat, auth_oauth, automation, chat, context, context_builder,
                           context_infer, edge, faces, payments, privacy, subscriptions)
    import importlib
    v1_base = importlib.import_module("server.v1.router")

    both, cloud, edge_only = "ce", "c", "e"
    api = [(system_endpoints, both), (auth_endpoints, both), (device_endpoints, both),
           (ai_endpoints, edge_only), (data_endpoints, edge_only), (file_endpoints, edge_only),
           (webhook_endpoints, cloud), (sensor_endpoints, edge_only), (network_endpoints, edge_only),
           (activity_endpoints, edge_only), (validation_endpoints, edge_only), (folders, edge_only),
           (admin_endpoints, cloud), (labs_endpoints, cloud), (stripe_endpoints, cloud),
           (dataset_endpoints, cloud), (spatial_endpoints, edge_only)]
    v1 = [(v1_base, both), (context, edge_only), (context_infer, edge_only), (chat, edge_only),
          (context_builder, edge_only), (automation, edge_only), (faces, edge_only),
          (subscriptions, cloud), (node_ws, cloud), (payments, cloud), (privacy, both),
          (app_compat, edge_only), (auth_oauth, cloud), (edge, cloud)]
    want = {"cloud": "c", "edge": "e", "full": "ce"}[profile]
    pick = lambda rows: [m.router for m, tag in rows if set(tag) & set(want)]

    api_router = APIRouter()
    for r in pick(api):
        api_router.include_router(r)
    v1_router = APIRouter()
    for r in pick(v1):
        v1_router.include_router(r)
    if profile in ("edge", "full"):
        v1_router.include_router(edge.capabilities_router)
    if profile == "edge":
        v1_router.get("/auth/jwks.json")(edge.jwks)
    app.include_router(api_router, prefix=api_prefix)
    app.include_router(v1_router, prefix="/v1")
    if profile in ("edge", "full"):
        app.include_router(app_compat.root_router)
    if profile in ("cloud", "full"):
        app.include_router(edge.tunnel_router)
