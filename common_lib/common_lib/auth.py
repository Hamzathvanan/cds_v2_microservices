import time, os, jwt
from typing import Dict, Any
from fastapi import HTTPException

# Simple JWT utilities backed by a shared secret
SECRET = os.getenv("JWT_SECRET", "changeme-in-.env")
ALGO = "HS256"

def issue_token(sub: str, scope: str = "user", ttl_seconds: int = 3600) -> str:
    now = int(time.time())
    payload = {
        "sub": sub,
        "scope": scope,
        "iat": now,
        "exp": now + ttl_seconds,
        "iss": "cds-v2-auth"
    }
    return jwt.encode(payload, SECRET, algorithm=ALGO)

def verify_token(token: str) -> Dict[str, Any]:
    try:
        return jwt.decode(token, SECRET, algorithms=[ALGO])
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")
