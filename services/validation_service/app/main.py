from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx, os, json

MODEL_URL = os.getenv("MODEL_URL", "http://model_service:8000")
PROMPT_URL = os.getenv("PROMPT_URL", "http://prompt_service:8000")

app = FastAPI(title="Validation Service", version="0.1.0")

class ValidateBody(BaseModel):
    emr: dict
    suggestion: dict

@app.get("/health")
def health():
    return {"status":"ok","service":"validation-service"}

@app.post("/validate")
def validate(body: ValidateBody):
    try:
        with httpx.Client(timeout=60.0) as client:
            vp = client.post(f"{PROMPT_URL}/build_validation", json={"emr": body.emr, "suggestion": body.suggestion}).json()["prompt"]
            out = client.post(f"{MODEL_URL}/validate", json={"prompt": vp}).json()
        # Attempt to parse model output as JSON
        try:
            parsed = json.loads(out["content"])
        except Exception as e:
            parsed = {"is_valid": False, "issues":[f"Non-JSON validation output: {str(e)}"], "confidence": 0.0}
        return parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
