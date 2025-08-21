from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
from openai import OpenAI

app = FastAPI(title="Model Service", version="0.1.0")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gpt-4o")
VALIDATION_MODEL = os.getenv("VALIDATION_MODEL", "gpt-4o-mini")

class GenerateRequest(BaseModel):
    prompt: str
    model: Optional[str] = None
    max_tokens: int = 1500
    temperature: float = 0.1
    top_p: float = 0.95

@app.get("/health")
def health():
    return {"status": "ok", "service": "model-service"}

def run_completion(model: str, prompt: str, max_tokens: int, temperature: float, top_p: float) -> str:
    # Using the Responses API style (chat-completions compatible prompt)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content

@app.post("/generate")
def generate(req: GenerateRequest):
    model = req.model or PRIMARY_MODEL
    try:
        content = run_completion(model, req.prompt, req.max_tokens, req.temperature, req.top_p)
        return {"model": model, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate")
def validate(req: GenerateRequest):
    model = req.model or VALIDATION_MODEL
    try:
        content = run_completion(model, req.prompt, 500, 0.0, 1.0)
        return {"model": model, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
