from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
import os
from common_lib.auth import issue_token, verify_token

app = FastAPI(title="Auth Service", version="0.1.0")

ADMIN_USER = os.getenv("AUTH_USERNAME", "admin")
ADMIN_PASS = os.getenv("AUTH_PASSWORD", "admin123")

class Login(BaseModel):
    username: str
    password: str

@app.get("/health")
def health():
    return {"status": "ok", "service": "auth-service"}

@app.post("/token")
def token(login: Login):
    if login.username == ADMIN_USER and login.password == ADMIN_PASS:
        return {"access_token": issue_token(sub=login.username), "token_type": "bearer"}
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/introspect")
def introspect(authorization: str):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=400, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1]
    payload = verify_token(token)
    return {"active": True, "payload": payload}
