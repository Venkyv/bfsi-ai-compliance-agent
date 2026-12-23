# Eval run 20261223-1642

Provider `groq`, model `openai/gpt-oss-120b`, 3 cases.

| Metric | Result | Target |
|---|---|---|
| All three correct | 2/3 (67%) | |
| Category correct | 2/3 (67%) | 90% |
| Risk level correct | 3/3 (100%) | |
| Action correct | 3/3 (100%) | |
| Recall on must-escalate calls | 1/1 (100%) | 95% |
| Precision on escalations | 1/1 (100%) | 70% |
| False alarms on clean calls | 0/1 | 0 |
| Incomplete analyses | 1 | 0 (except C30) |
| Quotes found verbatim in transcript | 9/9 (100%) | 100% |
| Findings citing a rule not in the knowledge base | 0 | 0 |
| Latency mean / p95 | 47.7s / 53.1s | |
| LLM calls / tokens (in + out) | 12 / 19,396 + 5,815 | |

Cost: Set PRICE_INPUT_PER_M and PRICE_OUTPUT_PER_M (USD per million tokens) in .env to see cost.

## Failures

- **C30** expected NONE / MEDIUM / QA_REVIEW, got AGENT_CONDUCT / MEDIUM / QA_REVIEW. Basis: Agent conduct score 0/100: QA review | Transcript empty or unreadable: cannot clear the call

## Grounding issues

None.
