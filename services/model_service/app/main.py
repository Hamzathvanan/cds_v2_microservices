from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import os, logging, hashlib, re, uuid
from openai import OpenAI

# ----------------- logging config -----------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_PROMPTS_MODE = os.getenv("LOG_PROMPTS_MODE", "preview").lower()    # off|hash|preview|full
LOG_RESPONSES_MODE = os.getenv("LOG_RESPONSES_MODE", "preview").lower()# off|hash|preview|full
LOG_PREVIEW_CHARS = int(os.getenv("LOG_PREVIEW_CHARS", "600"))

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | model_service | %(levelname)s | %(message)s",
)
logger = logging.getLogger("model_service")

# ----------------- PII redaction helpers -----------------
PII_PATTERNS = [
    (re.compile(r"\b\d{9}[VXvx]\b"), "[NIC]"),      # SL NIC old format
    (re.compile(r"\b\d{12}\b"), "[NIC12]"),        # SL NIC new format (naive)
    (re.compile(r"\b(?:\+?94|0)\d{9}\b"), "[PHONE]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
]

def redact_pii(text: str) -> str:
    out = text or ""
    for rx, repl in PII_PATTERNS:
        out = rx.sub(repl, out)
    return out

def hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()

def preview_text(text: str, limit: int) -> str:
    t = redact_pii(text or "")
    return (t[:limit] + "... [truncated]") if len(t) > limit else t

def maybe_log(kind: str, text: str, mode: str, trace_id: str):
    if mode == "off":
        return
    if mode == "hash":
        logger.info("[%s] %s hash=%s", trace_id, kind, hash_text(text))
    elif mode == "preview":
        logger.info("[%s] %s preview=%s", trace_id, kind, preview_text(text, LOG_PREVIEW_CHARS))
    else:  # "full" -> dev only; still redact
        logger.info("[%s] %s full=%s", trace_id, kind, redact_pii(text))

def get_trace_id(x_trace_id: Optional[str]) -> str:
    return (x_trace_id or str(uuid.uuid4())).strip()

# ----------------- app & LLM client -----------------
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
    # OpenAI chat completions
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""

@app.post("/generate")
def generate(req: GenerateRequest, x_trace_id: Optional[str] = Header(default=None)):
    trace = get_trace_id(x_trace_id)
    model = req.model or PRIMARY_MODEL

    # Log outbound prompt
    maybe_log("PROMPT(generate)", req.prompt, LOG_PROMPTS_MODE, trace)

    try:
        content = run_completion(model, req.prompt, req.max_tokens, req.temperature, req.top_p)
        # Log inbound response
        maybe_log("RESPONSE(generate)", content, LOG_RESPONSES_MODE, trace)
        return {"model": model, "content": content}
    except Exception as e:
        logger.exception("[%s] /generate failed: %s", trace, e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate")
def validate(req: GenerateRequest, x_trace_id: Optional[str] = Header(default=None)):
    trace = get_trace_id(x_trace_id)
    model = req.model or VALIDATION_MODEL

    # Log outbound prompt
    maybe_log("PROMPT(validate)", req.prompt, LOG_PROMPTS_MODE, trace)

    try:
        content = run_completion(model, req.prompt, 500, 0.0, 1.0)
        # Log inbound response
        maybe_log("RESPONSE(validate)", content, LOG_RESPONSES_MODE, trace)
        return {"model": model, "content": content}
    except Exception as e:
        logger.exception("[%s] /validate failed: %s", trace, e)
        raise HTTPException(status_code=500, detail=str(e))

# Catch-all error handler (extra safety)
@app.exception_handler(Exception)
async def err_handler(request: Request, exc: Exception):
    trace = request.headers.get("X-Trace-ID") or "NA"
    logger.exception("[%s] model_service unhandled error: %s", trace, exc)
    return JSONResponse(status_code=500, content={"error": "model_service failure"})
