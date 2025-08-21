from pydantic import BaseModel, Field
from typing import List, Optional, Any, Dict

class EMR(BaseModel):
    patient: Dict[str, Any] = Field(default_factory=dict)
    tests: List[Dict[str, Any]] = Field(default_factory=list)

class NextStep(BaseModel):
    action: str
    urgency: str
    details: str

class ValidationResult(BaseModel):
    is_valid: bool
    issues: List[str] = Field(default_factory=list)
    confidence: float = 0.0

class SuggestionResponse(BaseModel):
    patientSummary: Dict[str, str]
    keyFindings: str
    possibleConditions: List[str]
    nextSteps: List[NextStep]
    lifestyleSuggestions: List[str]
    alerts: List[str]
    validation: Optional[ValidationResult] = None
