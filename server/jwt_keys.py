"""RS256 signing for Brain-issued JWTs + JWKS publication (D2: dual-verify with legacy HS256)."""
import base64
import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from jose import jwt

ISSUER = "thothcraft-brain"


def _b64(n: int) -> str:
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@lru_cache(maxsize=1)
def _keypair():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    pem = os.getenv("JWT_PRIVATE_KEY_PEM", "").replace("\\n", "\n").strip()
    path = os.getenv("JWT_PRIVATE_KEY_FILE")
    if not pem and path and Path(path).exists():
        pem = Path(path).read_text()
    if not pem:
        return None
    key = serialization.load_pem_private_key(pem.encode(), password=None)
    if not isinstance(key, rsa.RSAPrivateKey):
        raise ValueError("JWT_PRIVATE_KEY_PEM must be an RSA key")
    nums = key.public_key().public_numbers()
    kid = hashlib.sha256(f"{nums.n}:{nums.e}".encode()).hexdigest()[:16]
    return pem, kid, {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid, "n": _b64(nums.n), "e": _b64(nums.e)}


def enabled() -> bool:
    return _keypair() is not None


def jwks() -> dict:
    kp = _keypair()
    return {"keys": [kp[2]] if kp else []}


def sign(claims: dict) -> str:
    pem, kid, _ = _keypair()
    return jwt.encode(dict(claims, iss=ISSUER), pem, algorithm="RS256", headers={"kid": kid})


def is_brain_token(token: str) -> bool:
    try:
        return jwt.get_unverified_header(token).get("alg") == "RS256" and \
            jwt.get_unverified_claims(token).get("iss") == ISSUER
    except Exception:
        return False


def verify(token: str) -> Optional[dict]:
    kp = _keypair()
    if not kp:
        return None
    return jwt.decode(token, jwk_public(kp[2]), algorithms=["RS256"], issuer=ISSUER, options={"verify_aud": False})


def jwk_public(k: dict):
    from jose import jwk
    return jwk.construct(k).to_dict()
