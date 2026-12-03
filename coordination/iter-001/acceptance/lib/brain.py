"""In-process brain under test: real routers + ORM on a temp SQLite DB.

Contract for the implementation (BR-N7): ``server.main.create_app(profile=...)``
builds an app for ``cloud|edge|full`` without import-time globals.
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

from lib.paths import BRAIN

_STATE: dict = {}


def _rsa_pem() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()


def boot() -> dict:
    if _STATE:
        return _STATE
    tmp = Path(tempfile.mkdtemp(prefix="acc-brain-"))
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp / 'brain.db'}"
    os.environ.setdefault("SECRET_KEY", "acceptance-secret-not-real")
    os.environ.setdefault("SESSION_SECRET", "acceptance-session-not-real")
    os.environ.setdefault("JWT_PRIVATE_KEY_PEM", _rsa_pem())
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_ID", "acceptance.apps.googleusercontent.com")
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_SECRET", "acceptance-not-real")
    os.environ.setdefault("EDGE_DATA_DIR", str(tmp / "edge"))
    os.environ.setdefault("RELAY_TIMEOUT_S", "30")
    sys.path.insert(0, str(BRAIN))
    from sqlalchemy import text
    from sqlalchemy import create_engine
    from server import db
    db.engine = create_engine(os.environ["DATABASE_URL"], connect_args={"check_same_thread": False})
    db.SessionLocal.configure(bind=db.engine)
    db.Base.metadata.create_all(db.engine)
    with db.engine.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS app_doc (user_id INTEGER NOT NULL, kind VARCHAR(32) NOT NULL, "
                       "doc_id VARCHAR(64) NOT NULL, body TEXT NOT NULL, "
                       "created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP, "
                       "PRIMARY KEY (user_id, kind, doc_id))"))
    with db.SessionLocal() as s:
        for uid, name in ((1, "acc-user-a"), (2, "acc-user-b")):
            if not s.get(db.User, uid):
                s.add(db.User(userId=uid, username=name, email=f"{name}@example.invalid",
                              hashed_password="unused", role=0, plan="free"))
        s.commit()
    _STATE.update(tmp=tmp)
    return _STATE


def create_app(profile: str):
    boot()
    import server.main as m
    if not hasattr(m, "create_app"):
        pytest.fail("contract: server.main.create_app(profile=...) missing (BR-N7)")
    return m.create_app(profile=profile)


def client(profile: str):
    from fastapi.testclient import TestClient
    return TestClient(create_app(profile))


def user_token(uid: int = 1) -> str:
    boot()
    from server.auth import create_access_token
    return create_access_token({"sub": str(uid)})


def legacy_hs256_token(uid: int = 1) -> str:
    from jose import jwt
    import time
    return jwt.encode({"sub": str(uid), "exp": int(time.time()) + 600}, os.environ["SECRET_KEY"], algorithm="HS256")


def bearer(tok: str) -> dict:
    return {"Authorization": f"Bearer {tok}"}


def register(c, kind: str, name: str, uid: int = 1) -> dict:
    r = c.post("/v1/edge/register", json={"kind": kind, "name": name, "hostname": f"{name}.local"}, headers=bearer(user_token(uid)))
    assert r.status_code in (200, 201), r.text
    return r.json()
