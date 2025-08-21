from fastapi import FastAPI
from pydantic import BaseModel
import json
from typing import List, Optional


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

# classifier prompt models
class OrderClassifierRequest(BaseModel):
    items: List[str]
    allowed_categories: Optional[List[str]] = None  # if None, service will set defaults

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
  "keyFindings": "A concise, patient-friendly summary of the overall lab results, synthesizing trends and critical findings across all tests in a gentle, caring tone. Avoid alarming language and focus on support (e.g., 'Your tests show that your white blood cell count is lower than usual, which means your body might need some extra support to stay healthy.'). Avoid listing individual results.",
  "possibleConditions": [
    "List possible health conditions related to the overall findings, phrased as possibilities in a hopeful tone (e.g., 'A lower white blood cell count could be something a doctor can help investigate to keep you healthy.'). Avoid definitive diagnoses."
  ],
  "nextSteps": [
    {{
      "action": "A specific, actionable step (e.g., 'Please visit a doctor to discuss your white blood cell count and how to support your health.')",
      "urgency": "Indicate urgency (e.g., 'Urgent' for critically abnormal results, 'Routine' for others), using gentle language",
      "details": "Additional context in a supportive tone (e.g., 'A doctor can suggest further tests to understand how to best care for you.')"
    }}
  ],
  "lifestyleSuggestions": [
    "General lifestyle recommendations based on findings, framed positively (e.g., 'Enjoy a balanced diet with colorful fruits and vegetables, like guava and spinach, to help your body stay strong.'). Be practical for Sri Lankan patients, considering common dietary practices."
  ],
  "alerts": [
    "Detailed alerts for critically abnormal results, explaining the issue and its potential implications in a gentle, reassuring tone to avoid scaring the patient. Emphasize the importance of seeing a doctor promptly (e.g., 'Your white blood cell count is lower than usual, which means your body might need extra support to fight infections. Please visit a doctor or hospital soon to get the care you need.')."
  ]
}}

Requirements:
1. Return ONLY valid JSON - no explanations, comments, or additional text.
2. Use simple, clear, and comforting language suitable for an average patient, avoiding any alarming or scary terms.
3. Synthesize all test results into a single keyFindings summary, prioritizing critical trends in a gentle, supportive way.
4. For critical results, provide a detailed alert explaining the issue, why it matters, and the urgency of seeking care, using a caring tone to reassure the patient.
5. Include a strong, reassuring disclaimer in the patientSummary.disclaimer field.
6. If results suggest an emergency (e.g., critically low values), include a detailed alert with urgent advice, framed gently to encourage action without fear.
7. Suggest practical next steps, such as consulting a doctor or further tests, without prescribing treatments.
8. Ensure suggestions are relevant to the Sri Lankan healthcare context (e.g., accessible tests or consultations).
9. If no abnormalities are found, provide a warm, reassuring message and general health advice.
"""
    return {"prompt": prompt}

@app.post("/build_validation")
def build_validation_prompt(req: ValidationPromptRequest):
    prompt = f"""
You are a medical validation assistant tasked with evaluating the clinical accuracy and completeness of a generated response based on EMR data for a patient-facing Clinical Decision Support System. Ensure the response is suitable for Sri Lankan patients, using clear, empathetic language and adhering to standard medical guidelines (e.g., WHO, international lab reference ranges).

EMR Data:
{json.dumps(req.emr, sort_keys=True)}

Generated Response:
{json.dumps(req.suggestion, sort_keys=True)}

Your task is to validate the generated response for:
1. Clinical accuracy: Ensure the keyFindings summary accurately synthesizes all test results and aligns with standard medical guidelines.
2. Completeness: Verify all required JSON fields are populated with relevant, patient-friendly content, and keyFindings is a single summary, not a list of individual results.
3. Clarity: Confirm the response uses simple, non-technical language suitable for patients.
4. Actionability: Ensure next steps are specific, practical, and relevant to the Sri Lankan healthcare context.
5. Safety: Verify the response includes a strong disclaimer, avoids diagnoses, and provides detailed alerts for critical results.
6. check whether response is in this structured JSON format.
{{
  "patientSummary": {{
    "greeting": "A friendly greeting to the patient (e.g., 'Hello, we’ve reviewed your recent lab results to help you understand them better.')",
    "demographics": "A simple summary of the patient’s age, gender, and country (e.g., 'You are a 69-year-old female from Sri Lanka.')",
    "disclaimer": "A clear statement that this is for informational purposes only and not a diagnosis. Emphasize consulting a doctor (e.g., 'This information is to help you understand your lab results. It is not a diagnosis. Please consult a doctor for medical advice.')"
  }},
  "keyFindings": "A concise, patient-friendly summary of the overall lab results, synthesizing trends and critical findings across all tests (e.g., 'Your tests show a consistently low white blood cell count, which may affect your immune system.'). Avoid listing individual results.",
  "possibleConditions": [
    "List possible health conditions related to the overall findings, phrased as possibilities (e.g., 'A low white blood cell count could be related to a condition that needs further checking by a doctor.'). Avoid definitive diagnoses."
  ],
  "nextSteps": [
    {{
      "action": "A specific, actionable step (e.g., 'Visit a general physician to discuss your low white blood cell count.')",
      "urgency": "Indicate urgency (e.g., 'Urgent' for critically abnormal results, 'Routine' for others)",
      "details": "Additional context (e.g., 'A doctor may recommend further tests to understand the cause of this result.')"
    }}
  ],
  "lifestyleSuggestions": [
    "General lifestyle recommendations based on findings (e.g., 'Eat a balanced diet rich in fruits and vegetables to support your immune system.'). Be practical for Sri Lankan patients, considering common dietary practices."
  ],
  "alerts": [
    "Detailed alerts for critically abnormal results, explaining the issue, its potential implications, and the need for immediate action in a reassuring tone (e.g., 'Your white blood cell count is critically low, which means your body may struggle to fight infections. Please visit a hospital urgently to get this checked by a doctor.')."
  ]
}}

Respond with EXACTLY this JSON structure:

{{
  "is_valid": true/false,
  "issues": [
    "List any issues or discrepancies found during validation",
    "Include specific guideline violations, missing fields, unclear language, or failure to synthesize findings"
  ],
  "confidence": float (0.0 to 1.0, indicating confidence in the response's accuracy and suitability)
}}

Requirements:
1. Return ONLY valid JSON - no explanations or additional text.
2. Set is_valid to false if any issues are found, listing specific problems.
3. Provide a confidence score based on the severity of issues (1.0 for no issues, lower for more severe issues).
4. Flag missing disclaimers, inappropriate diagnoses, or inadequate alerts for critical results as severe issues.
"""
    return {"prompt": prompt}

@app.post("/build_refine")
def build_refine_prompt(req: RefinePromptRequest):
    prompt = f"""
You are an expert clinical assistant for a patient-facing Clinical Decision Support System in Sri Lanka. A previous AI-generated response for the following EMR has been reviewed and found to have issues.

--- EMR DATA ---
{json.dumps(req.emr, sort_keys=True)}

--- ORIGINAL SUGGESTION ---
{json.dumps(req.original_suggestion, sort_keys=True)}

--- VALIDATION ISSUES ---
{json.dumps(req.validation_issues, indent=2)}

Your task is to FIX these issues and generate a corrected response in EXACTLY the same JSON structure as the original. Use clear, empathetic, and patient-friendly language. Ensure a strong disclaimer is included, avoid diagnoses, synthesize all test results into a single keyFindings summary, and provide detailed alerts for critical findings.

DO NOT explain your corrections. Return ONLY valid structured JSON.
"""
    return {"prompt": prompt}

# ---------- order classification prompt ----------
@app.post("/build_order_classifier")
def build_order_classifier(req: OrderClassifierRequest):
    allowed = req.allowed_categories or [
        "Radiology", "Cardiology", "Laboratory", "Surgical", "Medicine", "Physiotherapy"
    ]
    prompt = f"""
You are a precise order classifier for a healthcare intake system.
You will receive a list of human-entered order names (free text). For EACH item, map it to EXACTLY ONE category
from this CLOSED SET ONLY (case-sensitive): {allowed}.

Rules:
- Think step-by-step but RETURN ONLY JSON.
- Normalize the order name when obvious (e.g., "x ray" -> "X-ray", "us scan" -> "Ultrasound", "ct" -> "CT scan").
- If multiple categories seem possible, pick the most clinically typical one for the order name.
- If truly unknown, set category to "Medicine" by default and lower confidence.

Return EXACTLY this JSON (and nothing else):
{{
  "items": [
    {{
      "raw": "string (original item)",
      "normalized": "string (cleaned order name)",
      "category": "One of: {allowed}",
      "confidence": 0.0
    }}
  ]
}}
Input items (JSON):
{json.dumps(req.items, ensure_ascii=False)}
"""
    return {"prompt": prompt}
