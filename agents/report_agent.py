"""
agents/report_agent.py
LangGraph node — generates the final AuditReport.

Changes (Dec 2026, Week 1 evals):
  - Recommended actions now lead with the decision's action, so the report and
    the decision always agree.
  - The executive summary prompt is constrained to stated facts: no "confirmed",
    no claims that a payment was processed unless the fraud agent says so, and
    APP is always "authorised push payment".
  - The LLM is told to return JSON ({"executive_summary": "..."}) to match the
    system prompt, and the text is extracted, so raw JSON is never printed.
  - Set EVAL_MODE=1 to skip the summary LLM call during evaluation runs.
"""
import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from schemas.state import CallAnalysisState
from schemas.findings import AuditReport, Action, PaymentStatus
from services.groq_service import _call_llm


ACTION_TEXT = {
    Action.IMMEDIATE_INTERVENTION: "IMMEDIATE: Contact the customer now and stop any pending payment",
    Action.ESCALATE_SAME_DAY: "SAME DAY: Escalate to the relevant specialist team for review today",
    Action.QA_REVIEW: "QA REVIEW: Add to the quality assurance queue for review",
    Action.NO_ACTION: "NO ACTION: No risk indicators requiring follow-up",
}


def _extract_summary_text(raw: str) -> str:
    """Accept either plain text or {"executive_summary": "..."} from the model."""
    text = (raw or "").strip().strip("`")
    if text.lower().startswith("json"):
        text = text[4:].strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            for key in ("executive_summary", "summary", "text"):
                if isinstance(data.get(key), str):
                    return data[key].strip()
        except json.JSONDecodeError:
            pass
    return text.strip().strip('"')


def _fallback_summary(state: CallAnalysisState) -> str:
    risk = state.get("risk_score")
    decision = risk.decision if risk else None
    if not decision:
        return "Analysis incomplete. Manual review required."
    category = decision.primary_category.value.replace("_", " ").lower()
    return (f"Risk level {decision.risk_level.value} ({category}). "
            f"Action: {decision.action.value.replace('_', ' ').lower()}. "
            f"Basis: {'; '.join(decision.rationale[:2])}.")


def _build_executive_summary(state: CallAnalysisState) -> str:
    """LLM-written 2–3 sentence summary, constrained to the facts in the analysis."""
    if os.getenv("EVAL_MODE") == "1":
        return _fallback_summary(state)

    fraud = state.get("fraud_findings")
    compliance = state.get("compliance_findings")
    vuln = state.get("vulnerability_findings")
    agent = state.get("agent_quality")
    risk = state.get("risk_score")
    decision = risk.decision if risk else None

    payment = fraud.payment_status.value if fraud else PaymentStatus.UNKNOWN.value

    summary_prompt = f"""You are a compliance officer writing a brief executive summary for a board-level risk report on one banking customer service call.

Write exactly 2-3 sentences covering: the primary risk, the regulatory implication, and the required action.

STRICT RULES:
- Use only the facts listed below. Do not add facts, rules or regulators that are not listed.
- Use UK English spelling ("authorised", not "authorized").
- "APP fraud" means authorised push payment fraud. Never write "application fraud".
- Describe the required action in plain English. Do not write the action code itself.
- Do not call anything "confirmed". Use "suspected" or "indicators of".
- Payment status is {payment}. If it is not COMPLETED, do not say the payment was processed or made; say the agent offered to process it, or that it is pending.
- Do not mention AML or money laundering unless a finding below mentions it.
- The required action is: {decision.action.value if decision else 'MANUAL REVIEW'}.

ANALYSIS FACTS:
- Decision: {decision.risk_level.value if decision else 'UNKNOWN'} risk, category {decision.primary_category.value if decision else 'UNKNOWN'}
- Decision basis: {'; '.join(decision.rationale) if decision else 'N/A'}
- Fraud suspected: {fraud.fraud_detected if fraud else 'N/A'} (type {fraud.fraud_type.value if fraud and fraud.fraud_type else 'N/A'}, confidence {f"{fraud.confidence_score:.0%}" if fraud else 'N/A'}, payment {payment})
- Compliance violations: {len(compliance.findings) if compliance else 'N/A'} (main issue {compliance.primary_issue.value if compliance else 'N/A'})
- Vulnerable customer: {vuln.vulnerable_customer_detected if vuln else 'N/A'} (escalation required: {vuln.escalation_required if vuln else 'N/A'})
- Agent conduct score: {agent.overall_score if agent else 'N/A'}/100
- Key compliance issues: {'; '.join(f.description for f in compliance.findings[:2]) if compliance and compliance.findings else 'None'}
- Key fraud signals: {'; '.join(f.description for f in fraud.findings[:2]) if fraud and fraud.findings else 'None'}

Respond with ONLY this JSON object: {{"executive_summary": "your 2-3 sentences"}}"""

    try:
        text = _extract_summary_text(_call_llm(summary_prompt))
        return text or _fallback_summary(state)
    except Exception:
        return _fallback_summary(state)


def _build_recommended_actions(state: CallAnalysisState) -> list[str]:
    """Prioritised actions. The first line is always the decision's action."""
    actions = []
    risk = state.get("risk_score")
    decision = risk.decision if risk else None
    fraud = state.get("fraud_findings")
    vuln = state.get("vulnerability_findings")
    compliance = state.get("compliance_findings")
    agent = state.get("agent_quality")

    if decision:
        actions.append(ACTION_TEXT[decision.action])
        if not decision.complete:
            actions.append("MANUAL REVIEW: Analysis was incomplete — do not rely on this report alone")

    if decision and decision.action == Action.NO_ACTION:
        return actions

    if fraud and fraud.fraud_detected:
        actions.append("Refer to the fraud team with the call recording and transcript")
        if fraud.payment_status == PaymentStatus.COMPLETED:
            actions.append("Payment already sent: start the APP fraud reimbursement process and contact the receiving bank")
        elif fraud.payment_status == PaymentStatus.PENDING:
            actions.append("Payment not yet sent: confirm with the customer that it has not been made, and block it if necessary")

    if vuln and vuln.vulnerable_customer_detected and not vuln.agent_response_adequate:
        actions.append("Contact the customer to check their welfare and record the vulnerability on file")

    if compliance and compliance.violations_detected:
        high = [f for f in compliance.findings if (f.severity.value if hasattr(f.severity, "value") else f.severity) == "HIGH"]
        if high:
            actions.append(f"Compliance review: {high[0].description}")
        for disc in compliance.missing_disclosures[:2]:
            actions.append(f"Missing disclosure to address: {disc}")

    if agent and agent.overall_score < 50:
        actions.append(f"Agent conduct review: overall score {agent.overall_score}/100, "
                       f"escalation adherence {agent.escalation_adherence}/100")

    return actions


def report_agent_node(state: CallAnalysisState) -> dict:
    """LangGraph node: assemble the final AuditReport."""
    errors = list(state.get("errors", []))

    try:
        executive_summary = _build_executive_summary(state)
        recommended_actions = _build_recommended_actions(state)

        transcript = state.get("formatted_transcript") or state.get("raw_transcript") or ""
        approx_seconds = int(len(transcript.split()) / 2.5)  # ~150 wpm
        duration = f"{approx_seconds // 60:02d}:{approx_seconds % 60:02d}"

        audit_report = AuditReport(
            call_id=state.get("call_id", "UNKNOWN"),
            scenario_label=state.get("scenario_label", ""),
            analysis_timestamp=datetime.now().isoformat(),
            call_duration_approx=duration,
            risk_score=state["risk_score"],
            fraud_findings=state["fraud_findings"],
            compliance_findings=state["compliance_findings"],
            vulnerability_findings=state["vulnerability_findings"],
            agent_quality=state["agent_quality"],
            executive_summary=executive_summary,
            recommended_actions=recommended_actions,
        )

        risk = state.get("risk_score")
        complete = bool(risk and risk.decision and risk.decision.complete)
        return {
            "audit_report": audit_report,
            "processing_status": "complete" if complete else "incomplete",
            "errors": errors,
        }

    except Exception as e:
        errors.append(f"ReportAgent error: {str(e)}")
        return {
            "audit_report": None,
            "processing_status": "error",
            "errors": errors,
        }
