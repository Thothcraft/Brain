"""Brain v1 public API - the versioned contract all clients consume.

Whispy, Thoth, thothHUB, and the Flutter mobile app all speak to
``/v1/...``. Breaking changes require a new version namespace rather
than silently changing behavior (Architecture v3.0 section 2, section 9.2).
"""

from fastapi import APIRouter
from .router import router as base_router
from .context import router as context_router
from .context_infer import router as context_infer_router
from .context_builder import router as context_builder_router
from .chat import router as chat_router
from .automation import router as automation_router
from .faces import router as faces_router
from .subscriptions import router as subscriptions_router
from .payments import router as payments_router
from .privacy import router as privacy_router
from .app_compat import router as app_compat_router, root_router as app_compat_root_router
from .auth_oauth import router as auth_oauth_router
from server.endpoints.node_ws import router as node_ws_router

router = APIRouter()
router.include_router(base_router)
router.include_router(context_router)
router.include_router(context_infer_router)
router.include_router(chat_router)
router.include_router(context_builder_router)
router.include_router(automation_router)
router.include_router(faces_router)
router.include_router(subscriptions_router)
router.include_router(node_ws_router)
router.include_router(payments_router)
router.include_router(privacy_router)
router.include_router(app_compat_router)
router.include_router(auth_oauth_router)

__all__ = ["router"]
