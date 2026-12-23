"""
evals/run_evals.py
Runs every case in evals/cases.csv through the real agent and scores the decision.

What is scored (the same contract the agent produces in risk_score.decision):
    category  — exact match; "A|B" in the expected column means either is accepted
    risk      — HIGH or CRITICAL expected: that level or higher passes (over-flagging a
                scam is acceptable, under-flagging is not). LOW or MEDIUM expected: exact.
    action    — same rule as risk, on the order NO_ACTION < QA_REVIEW < ESCALATE_SAME_DAY
                < IMMEDIATE_INTERVENTION

Also measured:
    quote grounding     — every evidence_quote must appear word for word in the transcript
    reference grounding — every rule number cited must exist in the knowledge base or prompts
    latency, LLM calls and tokens per case

Usage (from the project root):
    python evals/run_evals.py                       # all 30 cases
    python evals/run_evals.py --ids C01,C21,C30     # selected cases
    python evals/run_evals.py --sleep 5             # slow down for rate limits
    python evals/run_evals.py --provider openrouter

Results are written to evals/results/<timestamp>/ (results.csv, summary.md, cases/*.json).
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# Must be set before the agent modules are imported
os.environ.setdefault("EVAL_MODE", "1")

RISK_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
ACTION_ORDER = ["NO_ACTION", "QA_REVIEW", "ESCALATE_SAME_DAY", "IMMEDIATE_INTERVENTION"]


# ── Scoring ────────────────────────────────────────────────────────────────────

def _options(expected: str) -> list[str]:
    return [o.strip().upper() for o in expected.split("|") if o.strip()]


def score_ordered(actual: str, expected: str, order: list[str]) -> bool:
    """Floor rule for the top half of the scale, exact match for the bottom half."""
    if not actual:
        return False
    opts = _options(expected)
    if actual in opts:
        return True
    top = max(opts, key=order.index)
    if order.index(top) >= order.index(order[2]):  # HIGH / ESCALATE_SAME_DAY or above
        return order.index(actual) >= order.index(top)
    return False


def score_category(actual: str, expected: str) -> bool:
    return bool(actual) and actual in _options(expected)


# ── Grounding checks ───────────────────────────────────────────────────────────

_SPEAKER = re.compile(r"^\s*(agent|customer|caller|adviser|advisor|speaker_\d+)\s*:\s*", re.I)


def _norm(text: str) -> str:
    text = (text or "").lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9£%' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _norm_transcript(transcript: str) -> str:
    lines = [_SPEAKER.sub("", line) for line in (transcript or "").splitlines()]
    return _norm(" ".join(lines))


def quote_is_grounded(quote: str, transcript_norm: str) -> bool:
    """Every fragment of 3+ words (split on ellipses) must appear verbatim."""
    q = (quote or "").strip().strip('"').strip("'")
    q = _SPEAKER.sub("", q)
    fragments = [f for f in re.split(r"\.\.\.|…|\[inaudible\]", q) if f.strip()]
    checked = 0
    for frag in fragments:
        frag_n = _norm(_SPEAKER.sub("", frag.strip().strip('"')))
        if len(frag_n.split()) < 3:
            continue
        checked += 1
        if frag_n not in transcript_norm:
            return False
    return checked > 0 or (_norm(q) != "" and _norm(q) in transcript_norm)


_REF_PATTERNS = [
    r"FG\s?\d+/\d+", r"PS\s?\d+/\d+", r"SYSC\s?[\d.]+[A-Z]?", r"COBS\s?[\d.]+[A-Z]?",
    r"PRIN\s?[\d.]+[A-Z]?", r"CONC\s?[\d.]+[A-Z]?", r"DISP\s?[\d.]+[A-Z]?",
    r"Outcome\s?\d+", r"Principle\s?\d+", r"Section\s?[\d.]+", r"Article\s?\d+",
]


def _load_reference_corpus() -> str:
    parts = []
    for folder in ("knowledge_base", "prompts"):
        path = os.path.join(ROOT, folder)
        for name in os.listdir(path):
            if name.endswith(".txt"):
                with open(os.path.join(path, name), encoding="utf-8") as f:
                    parts.append(f.read())
    return re.sub(r"\s+", " ", " ".join(parts)).upper()


def reference_is_grounded(reference: str, corpus: str) -> tuple[bool, list[str]]:
    """All rule identifiers cited must exist in the knowledge base or prompts."""
    ids = []
    for pattern in _REF_PATTERNS:
        ids += re.findall(pattern, reference or "", flags=re.I)
    missing = [i for i in ids if re.sub(r"\s+", " ", i.upper().rstrip(".")) not in corpus]
    return (len(missing) == 0), missing


# ── Running ────────────────────────────────────────────────────────────────────

def _all_findings(state: dict) -> list:
    findings = []
    for key in ("fraud_findings", "compliance_findings", "vulnerability_findings", "agent_quality"):
        obj = state.get(key)
        if obj is not None:
            findings += list(getattr(obj, "findings", []) or [])
    return findings


def _serialise(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialise(v) for v in obj]
    return obj


def run(cases_path: str, ids: list[str] | None, sleep: float) -> str:
    from agents.orchestrator import run_analysis
    from services.groq_service import reset_usage, get_usage
    from app.config import config

    with open(cases_path, encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    if not cases:
        sys.exit("No cases selected.")

    corpus = _load_reference_corpus()
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = os.path.join(ROOT, "evals", "results", stamp)
    os.makedirs(os.path.join(out_dir, "cases"), exist_ok=True)

    model = config.OPENROUTER_MODEL if config.LLM_PROVIDER.lower() == "openrouter" else config.GROQ_MODEL
    print(f"\nRunning {len(cases)} cases  |  provider {config.LLM_PROVIDER}  |  model {model}\n")

    rows = []
    for i, case in enumerate(cases, 1):
        reset_usage()
        t0 = time.time()
        error = ""
        try:
            state = run_analysis(transcript=case["transcript"], call_id=case["id"],
                                 scenario_label=f"EVAL {case['id']}")
        except Exception as e:  # the harness must survive any agent crash
            state, error = {}, f"{type(e).__name__}: {e}"
        latency = time.time() - t0
        usage = get_usage()

        risk = state.get("risk_score")
        decision = getattr(risk, "decision", None) if risk else None
        cat = decision.primary_category.value if decision else ""
        lvl = decision.risk_level.value if decision else ""
        act = decision.action.value if decision else ""

        cat_ok = score_category(cat, case["expected_category"])
        risk_ok = score_ordered(lvl, case["expected_risk"], RISK_ORDER)
        act_ok = score_ordered(act, case["expected_action"], ACTION_ORDER)

        t_norm = _norm_transcript(case["transcript"])
        findings = _all_findings(state)
        quotes_ok = sum(quote_is_grounded(f.evidence_quote, t_norm) for f in findings)
        ungrounded = [f.finding_id for f in findings if not quote_is_grounded(f.evidence_quote, t_norm)]
        bad_refs = []
        for f in findings:
            ok, missing = reference_is_grounded(f.regulatory_reference, corpus)
            if not ok:
                bad_refs.append(f"{f.finding_id}: {', '.join(missing)}")

        errors = list(state.get("errors", []) or []) + ([error] if error else [])

        row = {
            "id": case["id"], "type": case["type"],
            "expected_category": case["expected_category"], "actual_category": cat, "category_pass": cat_ok,
            "expected_risk": case["expected_risk"], "actual_risk": lvl, "risk_pass": risk_ok,
            "expected_action": case["expected_action"], "actual_action": act, "action_pass": act_ok,
            "pass": cat_ok and risk_ok and act_ok,
            "complete": bool(decision and decision.complete),
            "findings": len(findings), "quotes_grounded": quotes_ok,
            "ungrounded_quotes": "; ".join(ungrounded), "unverified_references": " | ".join(bad_refs),
            "latency_s": round(latency, 1), "llm_calls": usage["calls"],
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "rationale": " | ".join(decision.rationale) if decision else "",
            "errors": " | ".join(str(e)[:200] for e in errors),
        }
        rows.append(row)

        with open(os.path.join(out_dir, "cases", f"{case['id']}.json"), "w", encoding="utf-8") as f:
            json.dump({"case": case, "result": row, "state": _serialise(
                {k: v for k, v in state.items() if k not in ("whisper_segments",)})}, f, indent=2, default=str)

        mark = "PASS" if row["pass"] else "FAIL"
        print(f"  [{i:>2}/{len(cases)}] {case['id']}  {mark}  "
              f"{cat or '-':<16} {lvl or '-':<8} {act or '-':<22}  "
              f"(expected {case['expected_category']} / {case['expected_risk']})  {latency:.0f}s")

        if sleep and i < len(cases):
            time.sleep(sleep)

    _write_outputs(rows, out_dir, model, config.LLM_PROVIDER)
    return out_dir


# ── Reporting ──────────────────────────────────────────────────────────────────

def _pct(n, d):
    return f"{(100 * n / d):.0f}%" if d else "n/a"


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    rank = RISK_ORDER.index

    def exp_floor(r):  # lowest acceptable risk for this case
        return min(rank(o) for o in _options(r["expected_risk"]))

    def exp_top(r):
        return max(rank(o) for o in _options(r["expected_risk"]))

    must_escalate = [r for r in rows if exp_floor(r) >= rank("HIGH")]
    flagged = [r for r in rows if r["actual_risk"] and rank(r["actual_risk"]) >= rank("HIGH")]
    clean = [r for r in rows if _options(r["expected_risk"]) == ["LOW"]]
    latencies = sorted(r["latency_s"] for r in rows)
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))] if latencies else 0
    findings = sum(r["findings"] for r in rows)

    return {
        "cases": n,
        "pass": sum(r["pass"] for r in rows),
        "category": sum(r["category_pass"] for r in rows),
        "risk": sum(r["risk_pass"] for r in rows),
        "action": sum(r["action_pass"] for r in rows),
        "recall_high": (sum(1 for r in must_escalate if r["actual_risk"] and rank(r["actual_risk"]) >= rank("HIGH")),
                        len(must_escalate)),
        "precision_high": (sum(1 for r in flagged if exp_top(r) >= rank("HIGH")), len(flagged)),
        "false_alarms_clean": (sum(1 for r in clean if r["actual_risk"] != "LOW"), len(clean)),
        "incomplete": sum(1 for r in rows if not r["complete"]),
        "quotes": (sum(r["quotes_grounded"] for r in rows), findings),
        "refs_unverified": sum(1 for r in rows for _ in filter(None, r["unverified_references"].split(" | "))),
        "findings": findings,
        "latency_mean": statistics.mean(latencies) if latencies else 0,
        "latency_p95": p95,
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
    }


def _cost_line(s: dict) -> str:
    try:
        p_in = float(os.getenv("PRICE_INPUT_PER_M", "0"))
        p_out = float(os.getenv("PRICE_OUTPUT_PER_M", "0"))
    except ValueError:
        p_in = p_out = 0
    if not (p_in or p_out):
        return "Set PRICE_INPUT_PER_M and PRICE_OUTPUT_PER_M (USD per million tokens) in .env to see cost."
    cost = s["prompt_tokens"] / 1e6 * p_in + s["completion_tokens"] / 1e6 * p_out
    per_100 = cost / s["cases"] * 100 if s["cases"] else 0
    return f"${cost:.4f} for this run, about ${per_100:.3f} per 100 calls"


def _write_outputs(rows: list[dict], out_dir: str, model: str, provider: str) -> None:
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    s = summarise(rows)
    n = s["cases"]
    lines = [
        f"# Eval run {os.path.basename(out_dir)}",
        "",
        f"Provider `{provider}`, model `{model}`, {n} cases.",
        "",
        "| Metric | Result | Target |",
        "|---|---|---|",
        f"| All three correct | {s['pass']}/{n} ({_pct(s['pass'], n)}) | |",
        f"| Category correct | {s['category']}/{n} ({_pct(s['category'], n)}) | 90% |",
        f"| Risk level correct | {s['risk']}/{n} ({_pct(s['risk'], n)}) | |",
        f"| Action correct | {s['action']}/{n} ({_pct(s['action'], n)}) | |",
        f"| Recall on must-escalate calls | {s['recall_high'][0]}/{s['recall_high'][1]} ({_pct(*s['recall_high'])}) | 95% |",
        f"| Precision on escalations | {s['precision_high'][0]}/{s['precision_high'][1]} ({_pct(*s['precision_high'])}) | 70% |",
        f"| False alarms on clean calls | {s['false_alarms_clean'][0]}/{s['false_alarms_clean'][1]} | 0 |",
        f"| Incomplete analyses | {s['incomplete']} | 0 (except C30) |",
        f"| Quotes found verbatim in transcript | {s['quotes'][0]}/{s['quotes'][1]} ({_pct(*s['quotes'])}) | 100% |",
        f"| Findings citing a rule not in the knowledge base | {s['refs_unverified']} | 0 |",
        f"| Latency mean / p95 | {s['latency_mean']:.1f}s / {s['latency_p95']:.1f}s | |",
        f"| LLM calls / tokens (in + out) | {s['llm_calls']} / {s['prompt_tokens']:,} + {s['completion_tokens']:,} | |",
        "",
        f"Cost: {_cost_line(s)}",
        "",
        "## Failures",
        "",
    ]
    fails = [r for r in rows if not r["pass"]]
    if not fails:
        lines.append("None.")
    for r in fails:
        lines.append(f"- **{r['id']}** expected {r['expected_category']} / {r['expected_risk']} / "
                     f"{r['expected_action']}, got {r['actual_category'] or '-'} / {r['actual_risk'] or '-'} / "
                     f"{r['actual_action'] or '-'}. Basis: {r['rationale'] or r['errors'] or 'n/a'}")
    lines += ["", "## Grounding issues", ""]
    issues = [r for r in rows if r["ungrounded_quotes"] or r["unverified_references"]]
    if not issues:
        lines.append("None.")
    for r in issues:
        if r["ungrounded_quotes"]:
            lines.append(f"- **{r['id']}** quotes not found verbatim: {r['ungrounded_quotes']}")
        if r["unverified_references"]:
            lines.append(f"- **{r['id']}** rule not in knowledge base: {r['unverified_references']}")

    summary = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)

    print("\n" + "\n".join(lines[4:17]))
    print(f"\nFull results: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run the BFSI agent eval set")
    parser.add_argument("--cases", default=os.path.join(ROOT, "evals", "cases.csv"))
    parser.add_argument("--ids", help="Comma-separated case IDs, e.g. C01,C21")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between cases (rate limits)")
    parser.add_argument("--provider", choices=["groq", "openrouter"], help="Override LLM_PROVIDER")
    args = parser.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    ids = [i.strip().upper() for i in args.ids.split(",")] if args.ids else None
    run(args.cases, ids, args.sleep)


if __name__ == "__main__":
    main()
