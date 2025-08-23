import re
import os, httpx, hashlib, json, redis

from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, List, Dict

# IMPORTANT: use the correct common_lib import
from common_lib.common_lib.auth import verify_token

FENCE_START = re.compile(r'^\s*```(?:json)?\s*', re.I)
FENCE_END   = re.compile(r'\s*```\s*$', re.I)

def coerce_json(text: str):
    """
    Accept raw JSON or ```json fenced blocks. Returns parsed dict or raises JSONDecodeError.
    """
    t = (text or "").strip()
    # Strip Markdown code fences if present
    t = FENCE_START.sub("", t)
    t = FENCE_END.sub("", t)
    return json.loads(t)


PROMPT_URL = os.getenv("PROMPT_URL", "http://prompt_service:8000")
MODEL_URL  = os.getenv("MODEL_URL",  "http://model_service:8000")
VALID_URL  = os.getenv("VALIDATION_URL", "http://validation_service:8000")
RAG_URL    = os.getenv("RAG_URL", "http://rag_service:8000")
REDIS_URL  = os.getenv("REDIS_URL", "redis://redis:6379/0")

ALLOWED_CATEGORIES = ["Radiology", "Cardiology", "Laboratory", "Surgical", "Medicine", "Physiotherapy"]

r = redis.from_url(REDIS_URL)

app = FastAPI(title="Suggestion API", version="0.1.0")

class SuggestBody(BaseModel):
    emr: dict
    use_rag: bool = False
    rag_terms: Optional[str] = None

class SingleOrderTriageBody(BaseModel):
    orders_text: str              # whole last line
    use_llm_fallback: bool = True
    use_llm_only: bool = False

def auth_dep(authorization: str = Header(...)):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1]
    verify_token(token)
    return True

def cache_key(emr: dict, use_rag: bool, rag_terms: Optional[str]) -> str:
    key = json.dumps({"emr": emr, "use_rag": use_rag, "rag_terms": rag_terms}, sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()

def _split_orders(text: str) -> List[str]:
    # split by comma; keep non-empty
    return [re.sub(r"\s+", " ", part.strip()) for part in text.split(",") if part.strip()]

def _preclassify_one(s: str) -> Optional[str]:
    """Return category string or None if unknown."""
    t = s.lower().strip()

    # Radiology
    if re.search(r"\b(ct(\s*scan)?|x\s*[- ]?ray|mri|ultra\s*sound|ultrasound|u\/s|us\s*scan|dexa|bone\s*density)\b", t):
        return "Radiology"

    # Laboratory
    if re.search(r"\b(blood\s*tests?|cbc|full\s*blood|fbc|lft|kft|lipid|cholesterol|glucose|sugar|hba1c|urine|tsh|t3|t4|electrolyte|vitamin)\b", t):
        return "Laboratory"

    # Cardiology
    if re.search(r"\b(ecg|ekg|echo|echocardiogram|tmt|stress\s*test|holter)\b", t):
        return "Cardiology"

    # Physiotherapy
    if re.search(r"\b(physio|physiotherapy|physical\s*therapy|rehab|rehabilitation|exercise\s*therapy)\b", t):
        return "Physiotherapy"

    # Surgical
    if re.search(r"\b(surgery|operation|biopsy|suturing|suture\s*removal|incision|drainage|dressing\s*change)\b", t):
        return "Surgical"

    # Medicine (catch-all for consult/medications)
    if re.search(r"\b(medicine|medication|prescription|consult|clinic|gp|general\s*physician)\b", t):
        return "Medicine"

    return None

def _score_categories(text: str) -> Dict[str, int]:
    """
    Coarse scoring on the entire line to pick ONE category.
    Combines per-part strong votes + whole-line weak hints.
    """
    t = text.lower()
    scores = {c: 0 for c in ALLOWED_CATEGORIES}

    # strong votes from comma-separated parts
    for part in _split_orders(text):
        cat = _preclassify_one(part)
        if cat:
            scores[cat] += 2

    # weak hints on whole line
    if re.search(r"\b(ct|x\s*[- ]?ray|mri|ultra\s*sound|ultrasound|u\/s|us\s*scan|dexa|bone\s*density)\b", t):
        scores["Radiology"] += 1
    if re.search(r"\b(ecg|ekg|echo|echocardiogram|tmt|stress\s*test|holter)\b", t):
        scores["Cardiology"] += 1
    if re.search(r"\b(blood\s*tests?|cbc|fbc|full\s*blood|lft|kft|lipid|cholesterol|glucose|sugar|hba1c|urine|tsh|t3|t4|electrolyte|vitamin)\b", t):
        scores["Laboratory"] += 1
    if re.search(r"\b(physio|physiotherapy|physical\s*therapy|rehab|rehabilitation|exercise\s*therapy)\b", t):
        scores["Physiotherapy"] += 1
    if re.search(r"\b(surgery|operation|biopsy|suturing|suture\s*removal|incision|drainage|dressing\s*change)\b", t):
        scores["Surgical"] += 1
    if re.search(r"\b(medicine|medication|prescription|consult|clinic|gp|general\s*physician)\b", t):
        scores["Medicine"] += 1

    return scores

def _extension_for(category: str) -> Dict[str, str]:
    return {"valueId": "orderSubCategory", "valueString": category}

@app.get("/health")
def health():
    return {"status": "ok", "service": "suggestion-api"}

@app.post("/v2/suggestions", dependencies=[Depends(auth_dep)])
def suggestions(body: SuggestBody):
    key = cache_key(body.emr, body.use_rag, body.rag_terms)
    cached = r.get(key)
    if cached:
        return json.loads(cached)

    contexts = []
    if body.use_rag:
        q = body.rag_terms or "lab report interpretation Sri Lanka"
        try:
            with httpx.Client(timeout=60.0) as client:
                res = client.post(f"{RAG_URL}/query", json={"query": q, "k": 4}).json()
                contexts = [x["text"] for x in res.get("results", [])]
        except Exception:
            contexts = []  # fail-open

    payload_emr = dict(body.emr)
    if contexts:
        payload_emr["_rag_contexts"] = contexts

    with httpx.Client(timeout=120.0) as client:
        pp  = client.post(f"{PROMPT_URL}/build", json={"emr": payload_emr}).json()["prompt"]
        raw = client.post(f"{MODEL_URL}/generate", json={"prompt": pp}).json()["content"]

        try:
            suggestion = json.loads(raw)
        except Exception as e:
            suggestion = {"error": "Primary model returned non-JSON", "raw": raw, "json_error": str(e)}

        vp  = client.post(f"{PROMPT_URL}/build_validation", json={"emr": payload_emr, "suggestion": suggestion}).json()["prompt"]
        val = client.post(f"{MODEL_URL}/validate", json={"prompt": vp}).json()["content"]
        try:
            vjson = json.loads(val)
        except Exception as e:
            vjson = {"is_valid": False, "issues": [f"Non-JSON validation output: {str(e)}"], "confidence": 0.0}
        suggestion["validation"] = vjson

        if not vjson.get("is_valid", False):
            rp  = client.post(f"{PROMPT_URL}/build_refine", json={
                "emr": payload_emr,
                "original_suggestion": suggestion,
                "validation_issues": vjson.get("issues", [])
            }).json()["prompt"]
            refined_raw = client.post(f"{MODEL_URL}/generate", json={"prompt": rp}).json()["content"]
            try:
                refined = json.loads(refined_raw)
                vp2  = client.post(f"{PROMPT_URL}/build_validation", json={"emr": payload_emr, "suggestion": refined}).json()["prompt"]
                val2 = client.post(f"{MODEL_URL}/validate", json={"prompt": vp2}).json()["content"]
                refined["validation"] = json.loads(val2)
                suggestion = refined
            except Exception as e:
                suggestion = {"error": "Refinement failed", "raw": refined_raw, "original": suggestion, "json_error": str(e)}

    r.setex(key, 60*60*12, json.dumps(suggestion))
    return suggestion

# ------------------ SINGLE: order triage ------------------
@app.post("/v2/order/triage_single", dependencies=[Depends(auth_dep)])
def order_triage_single(body: SingleOrderTriageBody):
    text = (body.orders_text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="orders_text is required")

    # 1) heuristic score
    scores = _score_categories(text)
    top_cat, top_score = max(scores.items(), key=lambda kv: kv[1])
    peers = [c for c, s in scores.items() if s == top_score]
    ambiguous = (top_score == 0) or (len(peers) > 1)

    reason = f"Heuristic scores={scores}"
    confidence = 0.75 if not ambiguous and top_score >= 2 else 0.6 if not ambiguous else 0.0

    # 2) LLM fallback if ambiguous and allowed
    # if ambiguous and body.use_llm_fallback:
    if body.use_llm_fallback:
        top_cat = "Medicine"
        top_score = 0
        ambiguous = True
        reason = "LLM-only mode"
        confidence = 0.0
        try:
            with httpx.Client(timeout=45.0) as client:
                prompt = client.post(
                    f"{PROMPT_URL}/build_order_classifier_single",
                    json={"text": text, "allowed_categories": ALLOWED_CATEGORIES}
                ).json()["prompt"]

                content = client.post(f"{MODEL_URL}/generate", json={"prompt": prompt}).json()["content"]
                model_json = coerce_json(content)
                cat = model_json.get("category")
                conf = float(model_json.get("confidence", 0.6))
                rsn = model_json.get("reason", "model-chosen")

                if cat in ALLOWED_CATEGORIES:
                    top_cat = cat
                    confidence = max(confidence, conf)
                    reason = f"LLM fallback: {rsn}"
                else:
                    top_cat = "Medicine"
                    confidence = max(confidence, 0.5)
                    reason = "LLM returned invalid category; defaulted to Medicine"
        except Exception:
            if top_score == 0:
                top_cat = "Medicine"
                confidence = 0.5
                reason = "LLM failed; defaulted to Medicine"
            else:
                reason = "LLM failed; kept heuristic choice"

    extension = _extension_for(top_cat)
    return {
        "category": top_cat,
        "confidence": confidence,
        "reason": reason,
        "extension": extension
    }
