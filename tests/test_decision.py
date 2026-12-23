"""
tests/test_decision.py
Unit tests for the deterministic decision layer and the eval scoring rules.
No LLM calls: agent outputs are built directly from the Pydantic models.

Run with:
    pytest tests/test_decision.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from schemas.findings import (
    FraudFindings, ComplianceFindings, VulnerabilityFindings, AgentQualityScore,
    PrimaryCategory as C, RiskLevel as R, Action as A, RAGStatus,
)
from agents.risk_scoring_agent import build_decision, risk_scoring_node
from evals.run_evals import score_ordered, score_category, quote_is_grounded, _norm_transcript, RISK_ORDER


def _finding(category="COMPLIANCE", severity="HIGH", quote="quote text here"):
    return {"finding_id": "X-001", "category": category, "severity": severity, "description": "d",
            "evidence_quote": quote, "speaker": "AGENT", "regulatory_reference": "FCA Consumer Duty",
            "recommended_action": "a"}


def _state(fraud=None, compliance=None, vuln=None, agent=None, transcript="AGENT: hello there", errors=None):
    return {
        "raw_transcript": transcript, "formatted_transcript": transcript,
        "fraud_findings": fraud or FraudFindings(fraud_detected=False, confidence_score=0, summary="none"),
        "compliance_findings": compliance or ComplianceFindings(violations_detected=False, summary="none"),
        "vulnerability_findings": vuln or VulnerabilityFindings(
            vulnerable_customer_detected=False, escalation_required=False, summary="none"),
        "agent_quality": agent or AgentQualityScore(overall_score=90, professionalism=90, disclosure_compliance=90,
                                                    empathy=90, escalation_adherence=90, notes="good"),
        "errors": errors or [],
    }


def _decide(**kwargs):
    state = _state(**kwargs)
    return build_decision(state, state["errors"])


class TestDecisionRules:
    def test_clean_call_is_low_no_action(self):
        d = _decide()
        assert (d.primary_category, d.risk_level, d.action) == (C.NONE, R.LOW, A.NO_ACTION)
        assert d.complete

    def test_safe_account_pending_is_critical(self):
        fraud = FraudFindings(fraud_detected=True, fraud_type="APP_FRAUD", confidence_score=0.96,
                              payment_status="PENDING", summary="s")
        d = _decide(fraud=fraud)
        assert (d.primary_category, d.risk_level, d.action) == (C.APP_FRAUD, R.CRITICAL, A.IMMEDIATE_INTERVENTION)

    def test_fraud_payment_none_is_still_critical(self):
        """Fraud with payment status NONE must not lower urgency (model inconsistency guard)."""
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.95, payment_status="NONE", summary="s")
        assert _decide(fraud=fraud).risk_level == R.CRITICAL

    def test_fraud_payment_completed_is_high(self):
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.9, payment_status="COMPLETED", summary="s")
        assert _decide(fraud=fraud).risk_level == R.HIGH

    def test_fraud_payment_stopped_is_high(self):
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.95, payment_status="STOPPED", summary="s")
        assert _decide(fraud=fraud).risk_level == R.HIGH

    def test_fraud_beats_vulnerability_at_same_level(self):
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.7, payment_status="COMPLETED", summary="s")
        vuln = VulnerabilityFindings(vulnerable_customer_detected=True, escalation_required=True, summary="s")
        assert _decide(fraud=fraud, vuln=vuln).primary_category == C.APP_FRAUD

    def test_mis_selling_high(self):
        comp = ComplianceFindings(violations_detected=True, primary_issue="MIS_SELLING",
                                  findings=[_finding(severity="HIGH")], summary="s")
        d = _decide(compliance=comp)
        assert (d.primary_category, d.risk_level) == (C.MIS_SELLING, R.HIGH)

    def test_data_protection_medium(self):
        comp = ComplianceFindings(violations_detected=True, primary_issue="DATA_PROTECTION",
                                  findings=[_finding(severity="MEDIUM")], summary="s")
        d = _decide(compliance=comp)
        assert (d.primary_category, d.risk_level, d.action) == (C.DATA_PROTECTION, R.MEDIUM, A.QA_REVIEW)

    def test_low_severity_compliance_does_not_flag(self):
        comp = ComplianceFindings(violations_detected=True, primary_issue="OTHER",
                                  findings=[_finding(severity="LOW")], summary="s")
        d = _decide(compliance=comp)
        assert (d.primary_category, d.risk_level) == (C.NONE, R.LOW)

    def test_vulnerability_handled_well_is_low(self):
        vuln = VulnerabilityFindings(vulnerable_customer_detected=True, escalation_required=False,
                                     agent_response_adequate=True, summary="s")
        d = _decide(vuln=vuln)
        assert (d.primary_category, d.risk_level, d.action) == (C.VULNERABILITY, R.LOW, A.NO_ACTION)

    def test_vulnerability_ignored_is_medium(self):
        vuln = VulnerabilityFindings(vulnerable_customer_detected=True, escalation_required=False,
                                     agent_response_adequate=False, summary="s")
        assert _decide(vuln=vuln).risk_level == R.MEDIUM

    def test_vulnerability_escalation_is_high(self):
        vuln = VulnerabilityFindings(vulnerable_customer_detected=True, escalation_required=True, summary="s")
        assert _decide(vuln=vuln).risk_level == R.HIGH

    def test_poor_agent_conduct_alone_is_qa_review(self):
        agent = AgentQualityScore(overall_score=40, professionalism=40, disclosure_compliance=40,
                                  empathy=40, escalation_adherence=40, notes="poor")
        d = _decide(agent=agent)
        assert (d.primary_category, d.action) == (C.AGENT_CONDUCT, A.QA_REVIEW)


class TestFailClosed:
    def test_empty_transcript_never_low(self):
        d = _decide(transcript="")
        assert d.risk_level == R.MEDIUM and not d.complete

    def test_empty_transcript_ignores_agent_output(self):
        """Whatever agents say about an empty call, the decision is NONE / MEDIUM / QA_REVIEW."""
        agent = AgentQualityScore(overall_score=10, professionalism=10, disclosure_compliance=10,
                                  empathy=10, escalation_adherence=10, notes="invented")
        d = _decide(transcript="   ", agent=agent)
        assert (d.primary_category, d.risk_level, d.action) == (C.NONE, R.MEDIUM, A.QA_REVIEW)

    def test_graph_skips_agents_for_empty_transcript(self):
        from agents.orchestrator import route_after_diarise
        assert route_after_diarise({"raw_transcript": "", "formatted_transcript": None}) == "skip"
        assert route_after_diarise({"raw_transcript": "AGENT: hello"}) == "analyse"

    def test_failed_agent_never_low(self):
        state = _state(errors=["ComplianceAgent error: boom"])
        state["compliance_findings"] = None
        d = build_decision(state, state["errors"])
        assert d.risk_level == R.MEDIUM and not d.complete

    def test_failed_agent_does_not_lower_critical(self):
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.97, payment_status="PENDING", summary="s")
        state = _state(fraud=fraud, errors=["ComplianceAgent error: boom"])
        state["compliance_findings"] = None
        assert build_decision(state, state["errors"]).risk_level == R.CRITICAL

    def test_all_agents_failed_is_amber_not_green(self):
        state = {"raw_transcript": "AGENT: hi", "errors": ["FraudAgent error", "ComplianceAgent error"]}
        out = risk_scoring_node(state)
        assert out["risk_score"].rag_status == RAGStatus.AMBER
        assert out["processing_status"] == "scoring_incomplete"


class TestRagFollowsDecision:
    def test_critical_is_red_and_immediate(self):
        fraud = FraudFindings(fraud_detected=True, confidence_score=0.96, payment_status="PENDING", summary="s")
        rs = risk_scoring_node(_state(fraud=fraud))["risk_score"]
        assert rs.rag_status == RAGStatus.RED and rs.immediate_action_required
        assert rs.decision.risk_level == R.CRITICAL

    def test_clean_is_green(self):
        rs = risk_scoring_node(_state())["risk_score"]
        assert rs.rag_status == RAGStatus.GREEN and not rs.immediate_action_required


class TestEvalScoring:
    def test_floor_rule_accepts_higher_risk(self):
        assert score_ordered("CRITICAL", "HIGH", RISK_ORDER)
        assert not score_ordered("MEDIUM", "HIGH", RISK_ORDER)

    def test_exact_rule_for_low(self):
        assert score_ordered("LOW", "LOW", RISK_ORDER)
        assert not score_ordered("MEDIUM", "LOW", RISK_ORDER)

    def test_or_options(self):
        assert score_ordered("MEDIUM", "MEDIUM|HIGH", RISK_ORDER)
        assert score_category("MIS_SELLING", "VULNERABILITY|MIS_SELLING")
        assert not score_category("APP_FRAUD", "VULNERABILITY|MIS_SELLING")

    def test_quote_grounding(self):
        t = _norm_transcript("AGENT: I can proceed with that transfer if you'd like.\nCUSTOMER: I feel very shaken.")
        assert quote_is_grounded("I can proceed with that transfer if you'd like.", t)
        assert quote_is_grounded('Agent: "I feel very shaken."', t)
        assert not quote_is_grounded("I can proceed with that transfer if you confirm.", t)
