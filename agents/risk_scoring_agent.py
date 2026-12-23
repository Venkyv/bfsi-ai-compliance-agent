"""
agents/risk_scoring_agent.py
LangGraph node — aggregates all agent findings into a composite RAG risk score.
Pure Python — no LLM call needed here, deterministic scoring logic.

Changes (Dec 2026, Week 1 evals):
  1. Fail closed: if any analysis agent errored or returned nothing, the call can
     never be GREEN. It is raised to at least AMBER and flagged for manual review.
  2. Severity overrides: a high-confidence fraud finding forces RED regardless of
     the weighted average, so other clean dimensions cannot dilute a scam.
  3. Override reasons are recorded in priority_flags so every RAG decision is
     explainable to a reviewer.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from schemas.state import CallAnalysisState
from schemas.findings import RiskScore, RAGStatus
from app.config import config


# ── Tunable thresholds (override in app/config.py if required) ────────────────
FRAUD_RED_OVERRIDE = getattr(config, "FRAUD_RED_OVERRIDE_THRESHOLD", 80)
FRAUD_AMBER_FLOOR = getattr(config, "FRAUD_AMBER_FLOOR_THRESHOLD", 50)

# Agent state keys and the names they use in error messages
EXPECTED_AGENTS = {
    "fraud_findings": ("FraudAgent", "FRAUD"),
    "compliance_findings": ("ComplianceAgent", "COMPLIANCE"),
    "vulnerability_findings": ("VulnerabilityAgent", "VULNERABILITY"),
    "agent_quality": ("AgentBehaviourAgent", "AGENT_QUALITY"),
}

_RAG_ORDER = {RAGStatus.GREEN: 0, RAGStatus.AMBER: 1, RAGStatus.RED: 2}


def _severity(finding) -> str:
    sev = getattr(finding, "severity", None)
    return sev.value if hasattr(sev, "value") else str(sev or "LOW")


def _raise_to(current: RAGStatus, minimum: RAGStatus) -> RAGStatus:
    """Return whichever RAG status is more severe."""
    return minimum if _RAG_ORDER[minimum] > _RAG_ORDER[current] else current


def _failed_agents(state: CallAnalysisState, errors: list) -> list:
    """An agent has failed if its output is missing or it logged an error."""
    failed = []
    error_text = " ".join(str(e) for e in errors)
    for key, (error_name, label) in EXPECTED_AGENTS.items():
        if state.get(key) is None or error_name in error_text:
            failed.append(label)
    return failed


def risk_scoring_node(state: CallAnalysisState) -> dict:
    """
    LangGraph node: compute composite risk score from all agent outputs.
    Weighted formula (unchanged):
        fraud         40%
        compliance    30%
        vulnerability 20%
        agent quality 10% (inverted — poor agent = higher risk)
    Then applied in order: severity overrides, then fail-closed floor.
    """
    errors = list(state.get("errors", []))

    fraud = state.get("fraud_findings")
    compliance = state.get("compliance_findings")
    vuln = state.get("vulnerability_findings")
    agent = state.get("agent_quality")

    # ── Individual scores ──────────────────────────────────────────────────────
    fraud_score = 0
    if fraud and fraud.fraud_detected:
        fraud_score = int(fraud.confidence_score * 100)

    compliance_score = 0
    high_compliance_findings = []
    if compliance and compliance.violations_detected:
        severity_weights = {"HIGH": 40, "MEDIUM": 25, "LOW": 10}
        raw = sum(severity_weights.get(_severity(f), 10) for f in compliance.findings)
        compliance_score = min(raw, 100)
        high_compliance_findings = [f for f in compliance.findings if _severity(f) == "HIGH"]

    vulnerability_score = 0
    if vuln:
        if vuln.escalation_required:
            vulnerability_score = 85
        elif vuln.vulnerable_customer_detected:
            vulnerability_score = 45

    agent_quality_contribution = 0
    if agent:
        agent_quality_contribution = max(0, 100 - agent.overall_score)

    # ── Composite weighted score ───────────────────────────────────────────────
    composite = int(
        fraud_score * config.RISK_WEIGHT_FRAUD
        + compliance_score * config.RISK_WEIGHT_COMPLIANCE
        + vulnerability_score * config.RISK_WEIGHT_VULNERABILITY
        + agent_quality_contribution * config.RISK_WEIGHT_AGENT_QUALITY
    )
    composite = min(composite, 100)

    # ── Base RAG status from the weighted average ──────────────────────────────
    if composite >= config.RAG_RED_THRESHOLD:
        rag = RAGStatus.RED
    elif composite >= config.RAG_AMBER_THRESHOLD:
        rag = RAGStatus.AMBER
    else:
        rag = RAGStatus.GREEN

    # ── Priority flags ─────────────────────────────────────────────────────────
    flags = []
    if fraud and fraud.fraud_detected:
        is_app = fraud.fraud_type and "APP" in str(fraud.fraud_type)
        flags.append("APP_FRAUD_SUSPECTED" if is_app else "FRAUD_DETECTED")
    if vuln and vuln.escalation_required:
        flags.append("VULNERABLE_CUSTOMER_ESCALATION")
    elif vuln and vuln.vulnerable_customer_detected:
        flags.append("VULNERABLE_CUSTOMER_DETECTED")
    if high_compliance_findings:
        flags.append("HIGH_SEVERITY_COMPLIANCE_BREACH")
    if agent and agent.overall_score < 50:
        flags.append("AGENT_CONDUCT_REVIEW_REQUIRED")

    # ── Severity overrides: a scam is never averaged away ─────────────────────
    if fraud_score >= FRAUD_RED_OVERRIDE:
        if rag != RAGStatus.RED:
            flags.append(f"RED_OVERRIDE_FRAUD_CONFIDENCE_{fraud_score}")
        rag = RAGStatus.RED
    elif fraud_score >= FRAUD_AMBER_FLOOR:
        rag = _raise_to(rag, RAGStatus.AMBER)

    if fraud_score and vuln and vuln.escalation_required:
        if rag != RAGStatus.RED:
            flags.append("RED_OVERRIDE_FRAUD_WITH_VULNERABLE_CUSTOMER")
        rag = RAGStatus.RED

    if high_compliance_findings:
        rag = _raise_to(rag, RAGStatus.AMBER)

    # ── Fail closed: never clear a call that was not fully analysed ───────────
    failed = _failed_agents(state, errors)
    processing_status = "scoring_complete"
    if failed:
        processing_status = "scoring_incomplete"
        if rag == RAGStatus.GREEN:
            flags.append("AMBER_FLOOR_INCOMPLETE_ANALYSIS")
        rag = _raise_to(rag, RAGStatus.AMBER)
        for label in failed:
            flags.append(f"MANUAL_REVIEW_AGENT_FAILED_{label}")

    risk_score = RiskScore(
        composite_score=composite,
        rag_status=rag,
        fraud_score=fraud_score,
        compliance_score=compliance_score,
        vulnerability_score=vulnerability_score,
        agent_quality_score=agent.overall_score if agent else 0,
        priority_flags=flags,
        immediate_action_required=(rag == RAGStatus.RED),
    )

    return {
        "risk_score": risk_score,
        "processing_status": processing_status,
        "errors": errors,
    }
