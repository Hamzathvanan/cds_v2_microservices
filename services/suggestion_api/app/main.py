import re

from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional
import os, httpx, hashlib, json, redis
from common_lib.common_lib.auth import verify_token
from typing import Optional, List, Dict


PROMPT_URL = os.getenv("PROMPT_URL", "http://prompt_service:8000")
MODEL_URL = os.getenv("MODEL_URL", "http://model_service:8000")
VALID_URL = os.getenv("VALIDATION_URL", "http://validation_service:8000")
RAG_URL = os.getenv("RAG_URL", "http://rag_service:8000")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

ALLOWED_CATEGORIES = ["Radiology", "Cardiology", "Laboratory", "Surgical", "Medicine", "Physiotherapy"]

r = redis.from_url(REDIS_URL)

app = FastAPI(title="Suggestion API", version="0.1.0")

class SuggestBody(BaseModel):
    emr: dict
    use_rag: bool = False
    rag_terms: Optional[str] = None  # optional hint for RAG search

# NEW: triage request/response
class OrderTriageBody(BaseModel):
    orders_text: Optional[str] = None        # e.g., "CT, X ray, US Scan, Blood tests"
    orders: Optional[List[str]] = None       # or ["CT", "X ray", ...]
    # if true, skip heuristics and always ask the LLM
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
    # split by comma and remove empty bits
    return [re.sub(r"\s+", " ", part.strip()).strip() for part in text.split(",") if part.strip()]

def _normalize_name(s: str) -> str:
    t = s.lower().strip()
    # common normalizations
    t = re.sub(r"\bx\s*ray\b", "X-ray", t)
    t = re.sub(r"\b(us|u\/s|ultra\s*sound|ultrasound)\b", "Ultrasound", t)
    t = re.sub(r"\bct(\s*scan)?\b", "CT scan", t)
    t = re.sub(r"\bmri(\s*scan)?\b", "MRI", t)
    t = re.sub(r"\bblood\s*tests?\b", "Blood tests", t)
    # Title case final pass except known acronyms
    final = t
    # keep acronyms as uppercase if present
    final = final.replace("ct", "CT").replace("mri", "MRI").replace("ecg", "ECG").replace("ekg", "ECG")
    # reasonable title casing for non-acronym words
    words = []
    for w in final.split():
        if w in ["CT", "MRI", "ECG", "TSH", "T3", "T4", "CBC"]:
            words.append(w)
        elif w == "X-ray":
            words.append("X-ray")
        else:
            words.append(w[:1].upper() + w[1:] if w else w)
    return " ".join(words).strip()

def _preclassify_one(s: str) -> Optional[str]:
    """Return category string or None if unknown."""
    t = s.lower().strip()

    # Radiology
    if re.search(r"\b(ct(\s*scan)?|x\s*[- ]?ray|mri|ultra\s*sound|ultrasound|u\/s|us\s*scan|dexa|bone\s*density)\b", t):
        return "Radiology"

    # Laboratory
    if re.search(r"\b(blood\s*test|blood\s*tests|cbc|full\s*blood|fbc|lft|kft|lipid|cholesterol|glucose|sugar|hba1c|urine|tsh|t3|t4|electrolyte|vitamin)\b", t):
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

def _preclassify(items: List[str]) -> List[Dict]:
    results = []
    for raw in items:
        normalized = _normalize_name(raw)
        cat = _preclassify_one(raw)
        if cat:
            results.append({
                "raw": raw,
                "normalized": normalized,
                "category": cat,
                "confidence": 0.9
            })
        else:
            results.append({
                "raw": raw,
                "normalized": normalized,
                "category": None,
                "confidence": 0.0
            })
    return results

def _extensions_for_item(category: str) -> List[Dict[str, str]]:
    return [{"valueId": "orderSubCategory", "valueString": category}]

@app.get("/health")
def health():
    return {"status":"ok","service":"suggestion-api"}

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
            contexts = []  # fail open

    payload_emr = dict(body.emr)
    if contexts:
        payload_emr["_rag_contexts"] = contexts

    with httpx.Client(timeout=120.0) as client:
        # 1) Build primary prompt
        pp = client.post(f"{PROMPT_URL}/build", json={"emr": payload_emr}).json()["prompt"]
        # 2) Call model
        raw = client.post(f"{MODEL_URL}/generate", json={"prompt": pp}).json()["content"]

        # 3) Try JSON parse
        try:
            suggestion = json.loads(raw)
        except Exception as e:
            suggestion = {"error":"Primary model returned non-JSON","raw": raw, "json_error": str(e)}

        # 4) Validate
        vp = client.post(f"{PROMPT_URL}/build_validation", json={"emr": payload_emr, "suggestion": suggestion}).json()["prompt"]
        val = client.post(f"{MODEL_URL}/validate", json={"prompt": vp}).json()["content"]
        try:
            vjson = json.loads(val)
        except Exception as e:
            vjson = {"is_valid": False, "issues":[f"Non-JSON validation output: {str(e)}"], "confidence": 0.0}

        suggestion["validation"] = vjson

        # 5) If invalid, try refine once
        if not vjson.get("is_valid", False):
            rp = client.post(f"{PROMPT_URL}/build_refine", json={
                "emr": payload_emr,
                "original_suggestion": suggestion,
                "validation_issues": vjson.get("issues", [])
            }).json()["prompt"]
            refined_raw = client.post(f"{MODEL_URL}/generate", json={"prompt": rp}).json()["content"]
            try:
                refined = json.loads(refined_raw)
                # re-validate
                vp2 = client.post(f"{PROMPT_URL}/build_validation", json={"emr": payload_emr, "suggestion": refined}).json()["prompt"]
                val2 = client.post(f"{MODEL_URL}/validate", json={"prompt": vp2}).json()["content"]
                refined["validation"] = json.loads(val2)
                suggestion = refined
            except Exception as e:
                suggestion = {"error":"Refinement failed", "raw": refined_raw, "original": suggestion, "json_error": str(e)}

    r.setex(key, 60*60*12, json.dumps(suggestion))  # 12h TTL
    return suggestion

# ------------------ NEW: order triage endpoint ------------------
@app.post("/v2/order/triage", dependencies=[Depends(auth_dep)])
def order_triage(body: OrderTriageBody):
    # 1) normalize input list
    if body.orders_text and body.orders:
        raise HTTPException(status_code=400, detail="Provide either orders_text or orders, not both.")
    if not body.orders_text and not body.orders:
        raise HTTPException(status_code=400, detail="Provide orders_text or orders.")

    items = body.orders or _split_orders(body.orders_text or "")
    if not items:
        return {"items": [], "message": "No orders detected."}

    # 2) heuristic preclassification (unless user forces LLM-only)
    results = [{"raw": it, "normalized": _normalize_name(it), "category": None, "confidence": 0.0} for it in items]
    if not body.use_llm_only:
        results = _preclassify(items)

    # 3) find unmatched and call LLM just for those (if any)
    unmatched = [r for r in results if not r["category"]]
    if unmatched:
        with httpx.Client(timeout=60.0) as client:
            prompt = client.post(
                f"{PROMPT_URL}/build_order_classifier",
                json={"items": [u["raw"] for u in unmatched], "allowed_categories": ALLOWED_CATEGORIES}
            ).json()["prompt"]

            content = client.post(f"{MODEL_URL}/generate", json={"prompt": prompt}).json()["content"]
            try:
                model_json = json.loads(content)
                by_raw = {i["raw"].strip().lower(): i for i in model_json.get("items", [])}
                for r in results:
                    if r["category"]:
                        continue
                    key = r["raw"].strip().lower()
                    if key in by_raw:
                        mapped = by_raw[key]
                        cat = mapped.get("category")
                        conf = float(mapped.get("confidence", 0.5))
                        if cat in ALLOWED_CATEGORIES:
                            r["category"] = cat
                            r["confidence"] = max(conf, 0.6)  # ensure not too low
                        else:
                            r["category"] = "Medicine"  # safe default
                            r["confidence"] = 0.4
                    else:
                        r["category"] = "Medicine"
                        r["confidence"] = 0.4
            except Exception:
                # if model output was not JSON, fallback
                for r in results:
                    if not r["category"]:
                        r["category"] = "Medicine"
                        r["confidence"] = 0.3

    # 4) build extensions per item
    for r in results:
        r["extensions"] = _extensions_for_item(r["category"])

    # 5) return tidy response
    return {
        "items": results,
        "allowed_categories": ALLOWED_CATEGORIES
    }
