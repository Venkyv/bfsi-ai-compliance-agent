"""
agents/risk_scoring_agent.py
LangGraph node — turns all agent findings into one decision and a RAG score.
Pure Python — no LLM call, so every verdict is deterministic and traceable.

Output contract (shared with evals/run_evals.py):
    decision.primary_category  APP_FRAUD | MIS_SELLING | VULNERABILITY | DATA_PROTECTION |
                               OTHER_COMPLIANCE | AGENT_CONDUCT | NONE
    decision.risk_level        CRITICAL | HIGH | MEDIUM | LOW
    decision.action            IMMEDIATE_INTERVENTION | ESCALATE_SAME_DAY | QA_REVIEW | NO_ACTION

Rules, in order:
  1. Each agent proposes a (risk level, category) from its own findings.
  2. The highest risk level wins. Ties go to the more serious category:
     APP_FRAUD > DATA_PROTECTION > MIS_SELLING > VULNERABILITY > OTHER_COMPLIANCE > AGENT_CONDUCT.
  3. Fail closed: a failed agent or an empty transcript can never produce LOW.
  4. Action follows risk level. RAG follows risk level (CRITICAL/HIGH = RED,
     MEDIUM = AMBER, LOW = GREEN), so the dashboard and the decision never disagree.

The weighted composite score is still calculated for the dashboard trend view,
but it no longer decides the RAG status.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from schemas.state import CallAnalysisState
from schemas.findings import (
    RiskScore, RAGStatus, Decision, PrimaryCategory, RiskLevel, Action,
    PaymentStatus, ComplianceIssue, RISK_RANK, ACTION_FOR_RISK,
)
from app.config import config


# ── Tunable thresholds (override in app/config.py if required) ────────────────
FRAUD_CRITICAL_CONFIDENCE = getattr(config, "FRAUD_CRITICAL_CONFIDENCE", 0.80)
FRAUD_HIGH_CONFIDENCE = getattr(config, "FRAUD_HIGH_CONFIDENCE", 0.50)
AGENT_QUALITY_REVIEW_BELOW = getattr(config, "AGENT_QUALITY_REVIEW_BELOW", 50)

# Agent state keys and the names they use in error messages
EXPECTED_AGENTS = {
    "fraud_findings": ("FraudAgent", "FRAUD"),
    "compliance_findings": ("ComplianceAgent", "COMPLIANCE"),
    "vulnerability_findings": ("VulnerabilityAgent", "VULNERABILITY"),
    "agent_quality": ("AgentBehaviourAgent", "AGENT_QUALITY"),
}

# Tie-break order when two categories reach the same risk level
CATEGORY_PRECEDENCE = [
    PrimaryCategory.APP_FRAUD,
    PrimaryCategory.DATA_PROTECTION,
    PrimaryCategory.MIS_SELLING,
    PrimaryCategory.VULNERABILITY,
    PrimaryCategory.OTHER_COMPLIANCE,
    PrimaryCategory.AGENT_CONDUCT,
    PrimaryCategory.NONE,
]

RAG_FOR_RISK = {
    RiskLevel.CRITICAL: RAGStatus.RED,
    RiskLevel.HIGH: RAGStatus.RED,
    RiskLevel.MEDIUM: RAGStatus.AMBER,
    RiskLevel.LOW: RAGStatus.GREEN,
}

SEVERITY_TO_RISK = {"HIGH": RiskLevel.HIGH, "MEDIUM": RiskLevel.MEDIUM, "LOW": RiskLevel.LOW}

COMPLIANCE_CATEGORY = {
    ComplianceIssue.MIS_SELLING: PrimaryCategory.MIS_SELLING,
    ComplianceIssue.DATA_PROTECTION: PrimaryCategory.DATA_PROTECTION,
    ComplianceIssue.OTHER: PrimaryCategory.OTHER_COMPLIANCE,
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _severity(finding) -> str:
    sev = getattr(finding, "severity", None)
    return sev.value if hasattr(sev, "value") else str(sev or "LOW")


def _max_severity(findings) -> str | None:
    order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    sevs = [_severity(f) for f in findings or []]
    return max(sevs, key=lambda s: order.get(s, 0)) if sevs else None


def _failed_agents(state: CallAnalysisState, errors: list) -> list:
    """An agent has failed if its output is missing or it logged an error."""
    failed = []
    error_text = " ".join(str(e) for e in errors)
    for key, (error_name, label) in EXPECTED_AGENTS.items():
        if state.get(key) is None or error_name in error_text:
            failed.append(label)
    return failed


def _transcript_is_empty(state: CallAnalysisState) -> bool:
    text = state.get("formatted_transcript") or state.get("raw_transcript") or ""
    return len(text.strip()) == 0


# ── Per-agent proposals: each returns (RiskLevel, PrimaryCategory, reason) or None ──

def _propose_fraud(fraud):
    if not fraud or not fraud.fraud_detected:
        return None
    conf = fraud.confidence_score
    status = fraud.payment_status
    # Only a payment confirmed as already sent or already stopped lowers urgency.
    # NONE is treated like UNKNOWN: fraud with "no payment discussed" is a
    # contradiction, so the safe reading is that money may still be at risk.
    if conf >= FRAUD_CRITICAL_CONFIDENCE and status not in (PaymentStatus.COMPLETED, PaymentStatus.STOPPED):
        return RiskLevel.CRITICAL, PrimaryCategory.APP_FRAUD, (
            f"Fraud confidence {conf:.0%} and payment {status.value}: money may still be stopped")
    if conf >= FRAUD_HIGH_CONFIDENCE:
        return RiskLevel.HIGH, PrimaryCategory.APP_FRAUD, (
            f"Fraud confidence {conf:.0%}, payment {status.value}: same-day fraud team review")
    return RiskLevel.MEDIUM, PrimaryCategory.APP_FRAUD, (
        f"Low-confidence fraud signal ({conf:.0%}): QA review")


def _propose_compliance(compliance):
    if not compliance or not compliance.violations_detected or not compliance.findings:
        return None
    top = _max_severity(compliance.findings)
    level = SEVERITY_TO_RISK.get(top, RiskLevel.MEDIUM)
    if level == RiskLevel.LOW:
        # Minor observations do not make the call a compliance case
        return RiskLevel.LOW, PrimaryCategory.NONE, "Only low-severity compliance observations"
    issue = compliance.primary_issue
    if issue == ComplianceIssue.NONE:
        issue = ComplianceIssue.OTHER
    category = COMPLIANCE_CATEGORY[issue]
    return level, category, f"Compliance breach ({issue.value}), highest severity {top}"


def _propose_vulnerability(vuln):
    if not vuln or not vuln.vulnerable_customer_detected:
        return None
    if vuln.escalation_required:
        return RiskLevel.HIGH, PrimaryCategory.VULNERABILITY, "Vulnerable customer, escalation required"
    if not vuln.agent_response_adequate:
        return RiskLevel.MEDIUM, PrimaryCategory.VULNERABILITY, (
            "Vulnerable customer, agent response not adequate")
    return RiskLevel.LOW, PrimaryCategory.VULNERABILITY, (
        "Vulnerable customer handled appropriately by the agent")


def _propose_agent_quality(agent):
    if not agent:
        return None
    if agent.overall_score < AGENT_QUALITY_REVIEW_BELOW:
        return RiskLevel.MEDIUM, PrimaryCategory.AGENT_CONDUCT, (
            f"Agent conduct score {agent.overall_score}/100: QA review")
    return None


def build_decision(state: CallAnalysisState, errors: list) -> Decision:
    """Deterministic decision from agent outputs. Public so tests and evals can call it directly."""
    # An empty transcript is decided before looking at any agent output:
    # anything an agent says about a call it could not read is not evidence.
    if _transcript_is_empty(state):
        return Decision(
            primary_category=PrimaryCategory.NONE,
            risk_level=RiskLevel.MEDIUM,
            action=ACTION_FOR_RISK[RiskLevel.MEDIUM],
            rationale=["Transcript empty or unreadable: cannot clear the call, manual review needed"],
            complete=False,
        )

    proposals = [p for p in (
        _propose_fraud(state.get("fraud_findings")),
        _propose_compliance(state.get("compliance_findings")),
        _propose_vulnerability(state.get("vulnerability_findings")),
        _propose_agent_quality(state.get("agent_quality")),
    ) if p]

    rationale = [reason for _, _, reason in proposals]

    if proposals:
        top_rank = max(RISK_RANK[level] for level, _, _ in proposals)
        level = next(lvl for lvl in RiskLevel if RISK_RANK[lvl] == top_rank)
        tied = [cat for lvl, cat, _ in proposals if RISK_RANK[lvl] == top_rank]
        category = min(tied, key=CATEGORY_PRECEDENCE.index)
    else:
        level, category = RiskLevel.LOW, PrimaryCategory.NONE
        rationale.append("No risk indicators from any agent")

    complete = True

    # ── Fail closed ────────────────────────────────────────────────────────────
    failed = _failed_agents(state, errors)
    if failed:
        complete = False
        rationale.append(f"Agent(s) failed: {', '.join(failed)}. Manual review needed")
        if RISK_RANK[level] < RISK_RANK[RiskLevel.MEDIUM]:
            level = RiskLevel.MEDIUM

    return Decision(
        primary_category=category,
        risk_level=level,
        action=ACTION_FOR_RISK[level],
        rationale=rationale,
        complete=complete,
    )


# ── LangGraph node ─────────────────────────────────────────────────────────────

def risk_scoring_node(state: CallAnalysisState) -> dict:
    errors = list(state.get("errors", []))

    fraud = state.get("fraud_findings")
    compliance = state.get("compliance_findings")
    vuln = state.get("vulnerability_findings")
    agent = state.get("agent_quality")

    # ── Individual dimension scores (dashboard only) ──────────────────────────
    fraud_score = int(fraud.confidence_score * 100) if fraud and fraud.fraud_detected else 0

    compliance_score = 0
    if compliance and compliance.violations_detected:
        weights = {"HIGH": 40, "MEDIUM": 25, "LOW": 10}
        compliance_score = min(sum(weights.get(_severity(f), 10) for f in compliance.findings), 100)

    vulnerability_score = 0
    if vuln and vuln.vulnerable_customer_detected:
        if vuln.escalation_required:
            vulnerability_score = 85
        elif not vuln.agent_response_adequate:
            vulnerability_score = 45
        else:
            vulnerability_score = 15

    agent_quality_contribution = max(0, 100 - agent.overall_score) if agent else 0

    composite = min(int(
        fraud_score * config.RISK_WEIGHT_FRAUD
        + compliance_score * config.RISK_WEIGHT_COMPLIANCE
        + vulnerability_score * config.RISK_WEIGHT_VULNERABILITY
        + agent_quality_contribution * config.RISK_WEIGHT_AGENT_QUALITY
    ), 100)

    # ── Decision drives everything else ───────────────────────────────────────
    decision = build_decision(state, errors)
    rag = RAG_FOR_RISK[decision.risk_level]

    # ── Priority flags ─────────────────────────────────────────────────────────
    flags = []
    if decision.risk_level != RiskLevel.LOW:
        flags.append(f"DECISION_{decision.risk_level.value}_{decision.primary_category.value}")
    if fraud and fraud.fraud_detected:
        is_app = fraud.fraud_type and "APP" in str(fraud.fraud_type)
        flags.append("APP_FRAUD_SUSPECTED" if is_app else "FRAUD_DETECTED")
        if fraud.payment_status == PaymentStatus.PENDING:
            flags.append("PAYMENT_NOT_YET_SENT")
    if vuln and vuln.escalation_required:
        flags.append("VULNERABLE_CUSTOMER_ESCALATION")
    elif vuln and vuln.vulnerable_customer_detected:
        flags.append("VULNERABLE_CUSTOMER_DETECTED")
    if compliance and any(_severity(f) == "HIGH" for f in compliance.findings):
        flags.append("HIGH_SEVERITY_COMPLIANCE_BREACH")
    if agent and agent.overall_score < AGENT_QUALITY_REVIEW_BELOW:
        flags.append("AGENT_CONDUCT_REVIEW_REQUIRED")
    if not decision.complete:
        flags.append("MANUAL_REVIEW_INCOMPLETE_ANALYSIS")
        if _transcript_is_empty(state):
            flags.append("MANUAL_REVIEW_EMPTY_TRANSCRIPT")
        else:
            for label in _failed_agents(state, errors):
                flags.append(f"MANUAL_REVIEW_AGENT_FAILED_{label}")

    risk_score = RiskScore(
        composite_score=composite,
        rag_status=rag,
        fraud_score=fraud_score,
        compliance_score=compliance_score,
        vulnerability_score=vulnerability_score,
        agent_quality_score=agent.overall_score if agent else 0,
        priority_flags=flags,
        immediate_action_required=(decision.action == Action.IMMEDIATE_INTERVENTION),
        decision=decision,
    )

    return {
        "risk_score": risk_score,
        "processing_status": "scoring_complete" if decision.complete else "scoring_incomplete",
        "errors": errors,
    }
