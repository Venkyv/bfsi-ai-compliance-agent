from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum


class Severity(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Category(str, Enum):
    FRAUD = "FRAUD"
    COMPLIANCE = "COMPLIANCE"
    VULNERABILITY = "VULNERABILITY"
    AGENT_QUALITY = "AGENT_QUALITY"


class Speaker(str, Enum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


class RAGStatus(str, Enum):
    RED = "RED"
    AMBER = "AMBER"
    GREEN = "GREEN"


class FraudType(str, Enum):
    APP_FRAUD = "APP_FRAUD"
    ACCOUNT_COMPROMISE = "ACCOUNT_COMPROMISE"
    SUSPICIOUS_ACTIVITY = "SUSPICIOUS_ACTIVITY"
    IDENTITY_FRAUD = "IDENTITY_FRAUD"


class VulnerabilityType(str, Enum):
    COGNITIVE = "COGNITIVE"
    FINANCIAL_STRESS = "FINANCIAL_STRESS"
    EMOTIONAL_DISTRESS = "EMOTIONAL_DISTRESS"
    CONSENT_UNCERTAINTY = "CONSENT_UNCERTAINTY"
    ELDERLY_AT_RISK = "ELDERLY_AT_RISK"


# ── Decision contract ─────────────────────────────────────────────────────────
# The single, final verdict for a call. The eval harness (evals/run_evals.py)
# scores exactly these three fields, using exactly these labels.

class PrimaryCategory(str, Enum):
    APP_FRAUD = "APP_FRAUD"
    MIS_SELLING = "MIS_SELLING"
    VULNERABILITY = "VULNERABILITY"
    DATA_PROTECTION = "DATA_PROTECTION"
    OTHER_COMPLIANCE = "OTHER_COMPLIANCE"
    AGENT_CONDUCT = "AGENT_CONDUCT"
    NONE = "NONE"


class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Action(str, Enum):
    IMMEDIATE_INTERVENTION = "IMMEDIATE_INTERVENTION"
    ESCALATE_SAME_DAY = "ESCALATE_SAME_DAY"
    QA_REVIEW = "QA_REVIEW"
    NO_ACTION = "NO_ACTION"


RISK_RANK = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}

ACTION_FOR_RISK = {
    RiskLevel.CRITICAL: Action.IMMEDIATE_INTERVENTION,
    RiskLevel.HIGH: Action.ESCALATE_SAME_DAY,
    RiskLevel.MEDIUM: Action.QA_REVIEW,
    RiskLevel.LOW: Action.NO_ACTION,
}


class PaymentStatus(str, Enum):
    """Where the money is, for fraud calls. Drives CRITICAL vs HIGH."""
    PENDING = "PENDING"        # customer wants to pay / payment not yet sent
    COMPLETED = "COMPLETED"    # money already left the account
    STOPPED = "STOPPED"        # payment cancelled or blocked on this call
    NONE = "NONE"              # no payment discussed
    UNKNOWN = "UNKNOWN"


class ComplianceIssue(str, Enum):
    """The main type of compliance breach, so mis-selling and data protection can be told apart."""
    MIS_SELLING = "MIS_SELLING"
    DATA_PROTECTION = "DATA_PROTECTION"
    OTHER = "OTHER"
    NONE = "NONE"


# ── Normalisers ───────────────────────────────────────────────────────────────
# LLMs do not reliably return exact enum values, and the output style changes
# when the model is swapped. These map free text onto the fixed enums so one
# label never crashes a whole agent. Order matters: the first keyword match wins.

def _clean(value) -> str:
    if isinstance(value, Enum):
        value = value.value
    return str(value or "").strip().upper().replace("-", "_").replace(" ", "_")


_CATEGORY_KEYWORDS = [
    (Category.FRAUD, ("FRAUD", "SCAM", "IMPERSONAT", "MULE")),
    (Category.VULNERABILITY, ("VULNERAB", "ELDERLY", "DISTRESS", "CONSENT", "TCF", "COGNITIVE", "BEREAVE")),
    (Category.AGENT_QUALITY, ("AGENT", "CONDUCT", "QUALITY", "EMPATHY", "ESCALATION", "PROFESSIONAL")),
]

_SEVERITY_MAP = {
    "CRITICAL": Severity.HIGH, "SEVERE": Severity.HIGH, "HIGH": Severity.HIGH,
    "MEDIUM": Severity.MEDIUM, "MED": Severity.MEDIUM, "MODERATE": Severity.MEDIUM,
    "LOW": Severity.LOW, "MINOR": Severity.LOW, "INFO": Severity.LOW,
}

_FRAUD_TYPE_KEYWORDS = [
    (FraudType.APP_FRAUD, ("APP_", "PUSH_PAYMENT", "SAFE_ACCOUNT", "IMPERSONAT", "ROMANCE", "INVESTMENT_SCAM", "INVOICE")),
    (FraudType.ACCOUNT_COMPROMISE, ("TAKEOVER", "COMPROMISE")),
    (FraudType.IDENTITY_FRAUD, ("IDENTITY",)),
]

_VULNERABILITY_KEYWORDS = [
    (VulnerabilityType.CONSENT_UNCERTAINTY, ("CONSENT",)),
    (VulnerabilityType.ELDERLY_AT_RISK, ("ELDERLY", "OLDER", "PENSIONER")),
    (VulnerabilityType.FINANCIAL_STRESS, ("FINANCIAL", "DEBT", "DIFFICULTY", "HARDSHIP")),
    (VulnerabilityType.EMOTIONAL_DISTRESS, ("EMOTION", "DISTRESS", "BEREAVE", "ANXI", "GRIEF")),
    (VulnerabilityType.COGNITIVE, ("COGNITIVE", "DEMENTIA", "CAPACITY", "CONFUS")),
]


def _match(text: str, keyword_map, default):
    for target, keywords in keyword_map:
        if any(k in text for k in keywords):
            return target
    return default


# ── Individual finding ────────────────────────────────────────────────────────

class Finding(BaseModel):
    finding_id: str = Field(description="Unique ID e.g. FRAUD-001, COMP-001")
    category: Category
    severity: Severity
    description: str = Field(description="Plain-English description of the finding")
    evidence_quote: str = Field(description="Exact quote from the transcript supporting this finding")
    speaker: Speaker = Field(description="Who said the flagged content")
    timestamp_approx: str = Field(default="N/A", description="Approximate position in call e.g. '02:15'")
    regulatory_reference: str = Field(description="e.g. 'FCA Consumer Duty — Outcome 4' or 'FCA FG21/1 Section 3.2'")
    recommended_action: str = Field(description="Concrete next step for compliance team")

    @field_validator("category", mode="before")
    @classmethod
    def normalise_category(cls, v):
        text = _clean(v)
        if text in Category.__members__:
            return Category[text]
        # Anything unrecognised is a compliance matter, never dropped
        return _match(text, _CATEGORY_KEYWORDS, Category.COMPLIANCE)

    @field_validator("severity", mode="before")
    @classmethod
    def normalise_severity(cls, v):
        text = _clean(v)
        # Unknown severity defaults to MEDIUM so it is reviewed, not ignored
        return _SEVERITY_MAP.get(text, Severity.MEDIUM)

    @field_validator("speaker", mode="before")
    @classmethod
    def normalise_speaker(cls, v):
        text = _clean(v)
        if "CUSTOMER" in text or "CALLER" in text:
            return Speaker.CUSTOMER
        if "AGENT" in text or "ADVISER" in text or "ADVISOR" in text or "STAFF" in text:
            return Speaker.AGENT
        return Speaker.UNKNOWN


# ── Agent output models ───────────────────────────────────────────────────────

class FraudFindings(BaseModel):
    fraud_detected: bool
    fraud_type: Optional[FraudType] = None
    confidence_score: float = Field(ge=0.0, le=1.0, description="0.0 = no confidence, 1.0 = certain")
    findings: list[Finding] = Field(default_factory=list)
    summary: str = Field(description="One-sentence summary of fraud assessment")
    payment_status: PaymentStatus = Field(
        default=PaymentStatus.UNKNOWN,
        description="PENDING if money has not left yet, COMPLETED if sent, STOPPED if cancelled on this call",
    )

    @field_validator("payment_status", mode="before")
    @classmethod
    def normalise_payment_status(cls, v):
        text = _clean(v)
        if text in PaymentStatus.__members__:
            return PaymentStatus[text]
        if any(k in text for k in ("STOP", "CANCEL", "BLOCK", "PREVENT")):
            return PaymentStatus.STOPPED
        if any(k in text for k in ("NOT_YET", "NOT_SENT", "NOT_MADE", "NOT_PROCESSED", "YET_TO")):
            return PaymentStatus.PENDING
        if any(k in text for k in ("COMPLET", "SENT", "PAID", "PROCESSED", "MADE")):
            return PaymentStatus.COMPLETED
        if any(k in text for k in ("PEND", "REQUEST", "INTEND", "ATTEMPT", "ABOUT")):
            return PaymentStatus.PENDING
        if text in ("", "NULL", "N/A", "NA"):
            return PaymentStatus.UNKNOWN
        return PaymentStatus.UNKNOWN

    @field_validator("fraud_type", mode="before")
    @classmethod
    def normalise_fraud_type(cls, v):
        if v is None or str(v).strip() == "":
            return None
        text = _clean(v)
        if text in FraudType.__members__:
            return FraudType[text]
        # Unknown fraud labels keep the fraud signal rather than erroring
        return _match(text, _FRAUD_TYPE_KEYWORDS, FraudType.SUSPICIOUS_ACTIVITY)

    @field_validator("confidence_score", mode="before")
    @classmethod
    def normalise_confidence(cls, v):
        # Accept 96 or "96%" as well as 0.96
        try:
            score = float(str(v).replace("%", "").strip())
        except ValueError:
            return 0.5
        return score / 100 if score > 1 else score


class ComplianceFindings(BaseModel):
    violations_detected: bool
    findings: list[Finding] = Field(default_factory=list)
    missing_disclosures: list[str] = Field(
        default_factory=list,
        description="List of disclosures that should have been made but weren't"
    )
    summary: str = Field(description="One-sentence summary of compliance assessment")
    primary_issue: ComplianceIssue = Field(
        default=ComplianceIssue.NONE,
        description="Main breach type: MIS_SELLING, DATA_PROTECTION, OTHER or NONE",
    )

    @field_validator("primary_issue", mode="before")
    @classmethod
    def normalise_primary_issue(cls, v):
        text = _clean(v)
        if text in ComplianceIssue.__members__:
            return ComplianceIssue[text]
        if any(k in text for k in ("SELL", "SUITAB", "RISK_FREE", "GUARANTEE", "PRESSURE", "ADVICE", "INVEST")):
            return ComplianceIssue.MIS_SELLING
        if any(k in text for k in ("DATA", "GDPR", "PRIVACY", "DISCLOS", "VERIF", "ID&V", "IDV")):
            return ComplianceIssue.DATA_PROTECTION
        if text in ("", "NULL", "N/A", "NA", "NONE"):
            return ComplianceIssue.NONE
        return ComplianceIssue.OTHER


class VulnerabilityFindings(BaseModel):
    vulnerable_customer_detected: bool
    vulnerability_type: Optional[VulnerabilityType] = None
    findings: list[Finding] = Field(default_factory=list)
    escalation_required: bool = Field(description="True if case needs immediate human review")
    agent_response_adequate: bool = Field(
        default=False,
        description="True if the bank agent recognised the vulnerability and responded appropriately",
    )
    summary: str = Field(description="One-sentence summary of vulnerability assessment")

    @field_validator("vulnerability_type", mode="before")
    @classmethod
    def normalise_vulnerability_type(cls, v):
        if v is None or str(v).strip() == "":
            return None
        text = _clean(v)
        if text in VulnerabilityType.__members__:
            return VulnerabilityType[text]
        return _match(text, _VULNERABILITY_KEYWORDS, None)


class AgentQualityScore(BaseModel):
    overall_score: int = Field(ge=0, le=100, description="Overall agent conduct score 0–100")
    professionalism: int = Field(ge=0, le=100)
    disclosure_compliance: int = Field(ge=0, le=100, description="Did agent deliver required disclosures?")
    empathy: int = Field(ge=0, le=100, description="Did agent respond appropriately to customer emotion?")
    escalation_adherence: int = Field(ge=0, le=100, description="Did agent follow escalation protocols?")
    findings: list[Finding] = Field(default_factory=list)
    notes: str = Field(description="Qualitative notes on agent performance")


# ── Risk scoring ──────────────────────────────────────────────────────────────

class RiskScore(BaseModel):
    composite_score: int = Field(ge=0, le=100, description="Overall risk score — higher = more risk")
    rag_status: RAGStatus = Field(
        description="Weighted: RED ≥70, AMBER 40–69, GREEN <40. Overrides: fraud ≥80 or fraud with "
                    "vulnerable-customer escalation forces RED; any failed agent forces at least AMBER."
    )
    fraud_score: int = Field(ge=0, le=100)
    compliance_score: int = Field(ge=0, le=100)
    vulnerability_score: int = Field(ge=0, le=100)
    agent_quality_score: int = Field(ge=0, le=100, description="Inverted — high agent quality = low risk contribution")
    priority_flags: list[str] = Field(
        default_factory=list,
        description="Short flags for dashboard e.g. ['APP_FRAUD_SUSPECTED', 'VULNERABLE_CUSTOMER']"
    )
    immediate_action_required: bool
    decision: Optional["Decision"] = Field(
        default=None,
        description="Final verdict scored by the eval harness: category, risk level and action",
    )


class Decision(BaseModel):
    primary_category: PrimaryCategory
    risk_level: RiskLevel
    action: Action
    rationale: list[str] = Field(
        default_factory=list,
        description="Rules that fired, in order, so every decision can be traced",
    )
    complete: bool = Field(
        default=True,
        description="False if any analysis agent failed or the transcript was unusable",
    )


RiskScore.model_rebuild()


# ── Final audit report ────────────────────────────────────────────────────────

class AuditReport(BaseModel):
    call_id: str
    scenario_label: str = Field(description="Human-readable scenario name for demo e.g. 'APP Fraud — Urgent Transfer'")
    analysis_timestamp: str
    call_duration_approx: str = Field(description="e.g. '08:42'")
    risk_score: RiskScore
    fraud_findings: Optional[FraudFindings] = None
    compliance_findings: Optional[ComplianceFindings] = None
    vulnerability_findings: Optional[VulnerabilityFindings] = None
    agent_quality: Optional[AgentQualityScore] = None
    executive_summary: str = Field(description="2–3 sentence board-level narrative of the call risk")
    recommended_actions: list[str] = Field(description="Prioritised action list for compliance team")
