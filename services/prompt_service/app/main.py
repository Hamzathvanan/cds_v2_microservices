from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import json

app = FastAPI(title="Prompt Service", version="0.1.0")

class BuildPromptRequest(BaseModel):
    emr: dict

class ValidationPromptRequest(BaseModel):
    emr: dict
    suggestion: dict

class RefinePromptRequest(BaseModel):
    emr: dict
    original_suggestion: dict
    validation_issues: list

class SingleOrderClassifierRequest(BaseModel):
    text: str
    allowed_categories: Optional[List[str]] = None

@app.get("/health")
def health():
    return {"status": "ok", "service": "prompt-service"}

@app.post("/build")
def build_prompt(req: BuildPromptRequest):
    emr = req.emr
    prompt = f"""
You are an AI-powered Clinical Decision Support System designed for Sri Lankan patients, providing preliminary suggestions and analysis based on their laboratory reports. Your goal is to empower patients with clear, understandable information and potential next steps, not to replace professional medical advice. Use a gentle, caring, and supportive tone to reassure patients, avoiding complex medical jargon and any language that might cause fear or anxiety. If medical terms are used, explain them in simple, comforting language. Focus solely on the provided laboratory report data and do not infer information not explicitly present.

EMR Data:
{json.dumps(emr, sort_keys=True)}

Analyze the laboratory report systematically, focusing on the provided patient demographics (age, gender, country) and lab test results (test name, performed date, observations, parameter names, result values, units, interpretations, and reference ranges). Use standard international reference ranges unless Sri Lankan-specific ranges are provided. Synthesize all test results into a single, concise summary of overall findings, highlighting critical or significantly abnormal values and trends across tests in a gentle, reassuring way. Do not list individual test results separately. Suggest potential conditions as possibilities to be investigated by a doctor, not definitive diagnoses, using language that encourages hope and action. Handle missing or incomplete data by stating limitations calmly.

Respond with EXACTLY this JSON structure:

{{
  "patientSummary": {{
    "greeting": "A warm, friendly greeting to the patient (e.g., 'Hello, we’ve looked at your recent lab results to help you understand them in a caring way.')",
    "demographics": "A simple summary of the patient’s age, gender, and country (e.g., 'You are a 69-year-old female from Sri Lanka.')",
    "disclaimer": "A clear, reassuring statement that this is for informational purposes only and not a diagnosis. Emphasize consulting a doctor (e.g., 'This information is here to guide you in understanding your lab results. It is not a diagnosis. Please talk to a doctor for personalized medical advice.')"
  }},
  "keyFindings": "A concise, patient-friendly summary of the overall lab results, synthesizing trends and critical findings across all tests in a gentle, caring tone. Avoid alarming language and focus on support.",
  "possibleConditions": [
    "List possible health conditions related to the overall findings, phrased as possibilities. Avoid definitive diagnoses."
  ],
  "nextSteps": [
    {{
      "action": "A specific, actionable step",
      "urgency": "Urgent/Routine (gentle language)",
      "details": "Additional context in a supportive tone"
    }}
  ],
  "lifestyleSuggestions": [
    "Practical, positive advice for Sri Lankan patients"
  ],
  "alerts": [
    "Detailed alerts for critically abnormal results in a reassuring tone"
  ]
}}

Requirements:
1) Return ONLY valid JSON. 2) Simple, comforting language. 3) Synthesize into one keyFindings summary.
"""
    return {"prompt": prompt}

@app.post("/build_validation")
def build_validation_prompt(req: ValidationPromptRequest):
    prompt = f"""
You are a medical validation assistant evaluating a generated response for Sri Lankan patients.

EMR Data:
{json.dumps(req.emr, sort_keys=True)}

Generated Response:
{json.dumps(req.suggestion, sort_keys=True)}

Validate: clinical accuracy, completeness, clarity, actionability, safety, and JSON structure.

Respond EXACTLY:
{{
  "is_valid": true/false,
  "issues": ["..."],
  "confidence": 0.0
}}
"""
    return {"prompt": prompt}

@app.post("/build_refine")
def build_refine_prompt(req: RefinePromptRequest):
    prompt = f"""
You are an expert clinical assistant. FIX the issues in the previous AI response.

--- EMR DATA ---
{json.dumps(req.emr, sort_keys=True)}

--- ORIGINAL SUGGESTION ---
{json.dumps(req.original_suggestion, sort_keys=True)}

--- VALIDATION ISSUES ---
{json.dumps(req.validation_issues, indent=2)}

Return ONLY the corrected JSON in the same structure.
"""
    return {"prompt": prompt}

# ---------- single order classification prompt ----------
@app.post("/build_order_classifier_single")
def build_order_classifier_single(req: SingleOrderClassifierRequest):
    allowed = req.allowed_categories or [
        "Radiology", "Cardiology", "Laboratory", "Surgical", "Medicine", "Physiotherapy"
    ]
    prompt = f"""
You are a healthcare intake classifier. Analyze the following free-text line and
choose ONE best-fit category from this CLOSED SET ONLY (case-sensitive): {allowed}.

Guidance:
- CT/X-ray/MRI/Ultrasound -> Radiology
- ECG/Echo/TMT -> Cardiology
- Blood/Urine/TSH/LFT/CBC/Lipids -> Laboratory
- "Physio", rehab/exercise therapy -> Physiotherapy
- surgery/biopsy/suturing/etc -> Surgical
- otherwise -> Medicine
- Robust to typos/spacing. Return ONLY JSON.

Return EXACTLY:
{{
  "category": "One of: {allowed}",
  "confidence": 0.0,
  "reason": "very short reason"
}}

Input:
{req.text}
"""
    return {"prompt": prompt}
