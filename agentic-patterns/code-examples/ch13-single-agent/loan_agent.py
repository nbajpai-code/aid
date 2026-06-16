"""
Loan Processing Agent - Single Agent Implementation (Chapter 13)
"Agentic Architectural Patterns for Building Multi-Agent Systems"

This is a complete, runnable single-agent implementation of loan processing.
Install: pip install openai python-dotenv

Usage: python loan_agent.py
"""

import os
import json
import uuid
import time
import hashlib
import logging
from datetime import datetime
from typing import Any, Optional
from dataclasses import dataclass, field, asdict
from openai import OpenAI

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
AGENT_NAME = "loan_intake_agent_v1"
LLM_MODEL = "gpt-4o-mini"
MAX_ITERATIONS = 12
MAX_COST_USD = 1.0

# ── STRUCTURED LOGGING ────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(message)s",
    level=logging.INFO
)
logger = logging.getLogger(AGENT_NAME)

def log_event(event: str, data: dict = None, level: str = "INFO"):
    record = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "agent": AGENT_NAME,
        "event": event,
        **(data or {})
    }
    getattr(logger, level.lower())(json.dumps(record))

# ── AUDIT TRAIL ───────────────────────────────────────────────────────────────
@dataclass
class AuditEntry:
    action_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    action_type: str = ""
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    tool_result: Optional[Any] = None
    reasoning: str = ""
    session_id: str = ""

    def to_record(self) -> dict:
        d = asdict(self)
        d["_hash"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
        return d

class AuditTrail:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self._log: list[dict] = []

    def log(self, action_type: str, reasoning: str = "", tool_name: str = None,
            tool_args: dict = None, tool_result: Any = None):
        entry = AuditEntry(
            action_type=action_type,
            tool_name=tool_name,
            tool_args=tool_args,
            tool_result=str(tool_result)[:200] if tool_result else None,
            reasoning=reasoning,
            session_id=self.session_id
        )
        record = entry.to_record()
        self._log.append(record)
        log_event("audit", record)

    def summary(self) -> dict:
        return {
            "session_id": self.session_id,
            "total_actions": len(self._log),
            "tool_calls": [e for e in self._log if e.get("tool_name")],
        }

# ── WATCHDOG ──────────────────────────────────────────────────────────────────
class Watchdog:
    def __init__(self, max_iter: int, max_cost: float, max_sec: float):
        self.max_iter = max_iter
        self.max_cost = max_cost
        self.max_sec = max_sec
        self.iterations = 0
        self.cost = 0.0
        self.start = time.time()

    def tick(self, cost: float = 0.0):
        self.iterations += 1
        self.cost += cost
        elapsed = time.time() - self.start
        if self.iterations > self.max_iter:
            raise RuntimeError(f"Watchdog: Iteration limit {self.max_iter} exceeded")
        if self.cost > self.max_cost:
            raise RuntimeError(f"Watchdog: Cost limit ${self.max_cost} exceeded (${self.cost:.4f})")
        if elapsed > self.max_sec:
            raise RuntimeError(f"Watchdog: Time limit {self.max_sec}s exceeded ({elapsed:.1f}s)")

# ── TOOLS (Simulated — replace with real APIs) ────────────────────────────────
def validate_application(applicant_name: str, loan_amount: float,
                          annual_income: float, loan_purpose: str) -> dict:
    """Validate loan application data for completeness and basic eligibility."""
    errors = []
    warnings = []

    if not applicant_name or len(applicant_name.strip()) < 2:
        errors.append("Invalid applicant name")
    if loan_amount <= 0 or loan_amount > 2_000_000:
        errors.append(f"Loan amount ${loan_amount:,.0f} out of range ($1 - $2M)")
    if annual_income <= 0:
        errors.append("Annual income must be positive")
    if loan_amount > annual_income * 5:
        warnings.append("Loan amount is >5x annual income — unusual")

    log_event("tool_validate", {"errors": len(errors), "warnings": len(warnings)})
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "applicant_name": applicant_name.strip().title(),
        "loan_amount": loan_amount,
        "annual_income": annual_income
    }

def get_credit_score(applicant_name: str) -> dict:
    """Retrieve credit score from credit bureau (simulated)."""
    import random
    # Seeded for reproducibility in tests
    random.seed(hash(applicant_name) % 1000)
    score = random.randint(580, 820)
    tier = ("excellent" if score >= 750 else "good" if score >= 670
            else "fair" if score >= 580 else "poor")

    log_event("tool_credit", {"score": score, "tier": tier})
    return {
        "applicant": applicant_name,
        "score": score,
        "tier": tier,
        "bureau": "experian_simulated",
        "derogatory_marks": max(0, (700 - score) // 50),
        "report_date": datetime.now().strftime("%Y-%m-%d")
    }

def verify_income(applicant_name: str, stated_income: float) -> dict:
    """Verify income from tax records and pay stubs (simulated)."""
    # Simulate slight discrepancy (±5%)
    import random
    random.seed(hash(applicant_name) % 777)
    verified_income = stated_income * random.uniform(0.95, 1.05)

    discrepancy_pct = abs(verified_income - stated_income) / stated_income
    log_event("tool_income", {"verified": True, "discrepancy_pct": f"{discrepancy_pct:.1%}"})
    return {
        "verified": True,
        "stated_income": stated_income,
        "verified_income": round(verified_income, 2),
        "discrepancy_acceptable": discrepancy_pct < 0.10,
        "income_type": "W2_employment",
        "tax_years_verified": 2
    }

def check_employment(applicant_name: str) -> dict:
    """Verify current employment status (simulated)."""
    log_event("tool_employment", {"result": "employed"})
    return {
        "applicant": applicant_name,
        "currently_employed": True,
        "employer": "Acme Corp",
        "tenure_months": 36,
        "employment_type": "full_time",
        "verification_method": "employer_call"
    }

def calculate_dti(annual_income: float, monthly_existing_debt: float,
                  loan_amount: float, loan_term_months: int = 120) -> dict:
    """Calculate debt-to-income ratio for the proposed loan."""
    monthly_income = annual_income / 12
    # Simple approximation (replace with amortization formula for production)
    rate = 0.07 / 12  # ~7% annual rate
    proposed_payment = (loan_amount * rate * (1 + rate)**loan_term_months) / \
                       ((1 + rate)**loan_term_months - 1)
    total_monthly_debt = monthly_existing_debt + proposed_payment
    dti = total_monthly_debt / monthly_income

    log_event("tool_dti", {"dti": f"{dti:.1%}", "qualifies": dti <= 0.43})
    return {
        "monthly_income": round(monthly_income, 2),
        "existing_monthly_debt": monthly_existing_debt,
        "proposed_monthly_payment": round(proposed_payment, 2),
        "total_monthly_debt": round(total_monthly_debt, 2),
        "dti_ratio": round(dti, 4),
        "dti_percentage": f"{dti*100:.1f}%",
        "dti_qualifies": dti <= 0.43,
        "dti_limit": "43.0%"
    }

def assess_risk(credit_score: int, dti_ratio: float, loan_amount: float,
                employment_tenure_months: int = 24) -> dict:
    """Perform comprehensive risk assessment for the loan application."""
    risk_score = 0

    # Credit factor
    if credit_score >= 750: risk_score += 1
    elif credit_score >= 670: risk_score += 2
    elif credit_score >= 620: risk_score += 3
    else: risk_score += 5

    # DTI factor
    if dti_ratio <= 0.28: risk_score += 1
    elif dti_ratio <= 0.36: risk_score += 2
    elif dti_ratio <= 0.43: risk_score += 3
    else: risk_score += 5

    # Loan size factor
    if loan_amount > 500_000: risk_score += 2
    elif loan_amount > 200_000: risk_score += 1

    # Tenure factor
    if employment_tenure_months < 6: risk_score += 3
    elif employment_tenure_months < 12: risk_score += 1

    tier = "low" if risk_score <= 4 else "moderate" if risk_score <= 8 else "high"
    auto_eligible = tier in ["low", "moderate"] and credit_score >= 620 and dti_ratio <= 0.43

    log_event("tool_risk", {"tier": tier, "score": risk_score, "auto_eligible": auto_eligible})
    return {
        "risk_score": risk_score,
        "risk_tier": tier,
        "auto_approval_eligible": auto_eligible,
        "factors": {
            "credit_factor": "good" if credit_score >= 670 else "marginal" if credit_score >= 580 else "poor",
            "dti_factor": "good" if dti_ratio <= 0.28 else "acceptable" if dti_ratio <= 0.43 else "high",
            "size_factor": "standard" if loan_amount <= 200_000 else "large"
        }
    }

def make_loan_decision(applicant_name: str, decision: str,
                       loan_amount: float, interest_rate: float = None,
                       term_months: int = None, monthly_payment: float = None,
                       denial_reasons: list = None) -> dict:
    """Record the final loan decision (simulated — in prod writes to loan system)."""
    decision_id = f"DEC-{uuid.uuid4().hex[:8].upper()}"
    log_event("tool_decision", {"decision_id": decision_id, "decision": decision})
    return {
        "decision_id": decision_id,
        "applicant": applicant_name,
        "decision": decision,
        "timestamp": datetime.utcnow().isoformat(),
        "loan_amount": loan_amount,
        "offer": {
            "interest_rate": interest_rate,
            "term_months": term_months,
            "monthly_payment": monthly_payment
        } if decision == "APPROVE" else None,
        "denial_reasons": denial_reasons or [],
        "adverse_action_notice_required": decision == "DENY"
    }

# ── TOOL REGISTRY ─────────────────────────────────────────────────────────────
TOOLS = {
    "validate_application": validate_application,
    "get_credit_score": get_credit_score,
    "verify_income": verify_income,
    "check_employment": check_employment,
    "calculate_dti": calculate_dti,
    "assess_risk": assess_risk,
    "make_loan_decision": make_loan_decision,
}

OPENAI_TOOLS = [
    {"type": "function", "function": {
        "name": "validate_application",
        "description": "Validate loan application data for completeness and eligibility",
        "parameters": {"type": "object", "properties": {
            "applicant_name": {"type": "string"},
            "loan_amount": {"type": "number"},
            "annual_income": {"type": "number"},
            "loan_purpose": {"type": "string"}
        }, "required": ["applicant_name", "loan_amount", "annual_income", "loan_purpose"]}
    }},
    {"type": "function", "function": {
        "name": "get_credit_score",
        "description": "Retrieve applicant's credit score from credit bureau",
        "parameters": {"type": "object", "properties": {
            "applicant_name": {"type": "string"}
        }, "required": ["applicant_name"]}
    }},
    {"type": "function", "function": {
        "name": "verify_income",
        "description": "Verify applicant's income from tax records and pay stubs",
        "parameters": {"type": "object", "properties": {
            "applicant_name": {"type": "string"},
            "stated_income": {"type": "number", "description": "Annual income stated on application"}
        }, "required": ["applicant_name", "stated_income"]}
    }},
    {"type": "function", "function": {
        "name": "check_employment",
        "description": "Verify current employment status with employer",
        "parameters": {"type": "object", "properties": {
            "applicant_name": {"type": "string"}
        }, "required": ["applicant_name"]}
    }},
    {"type": "function", "function": {
        "name": "calculate_dti",
        "description": "Calculate debt-to-income ratio for the proposed loan",
        "parameters": {"type": "object", "properties": {
            "annual_income": {"type": "number"},
            "monthly_existing_debt": {"type": "number", "description": "Existing monthly debt payments"},
            "loan_amount": {"type": "number"},
            "loan_term_months": {"type": "integer", "default": 120}
        }, "required": ["annual_income", "monthly_existing_debt", "loan_amount"]}
    }},
    {"type": "function", "function": {
        "name": "assess_risk",
        "description": "Perform comprehensive risk assessment for the loan",
        "parameters": {"type": "object", "properties": {
            "credit_score": {"type": "integer"},
            "dti_ratio": {"type": "number"},
            "loan_amount": {"type": "number"},
            "employment_tenure_months": {"type": "integer", "default": 24}
        }, "required": ["credit_score", "dti_ratio", "loan_amount"]}
    }},
    {"type": "function", "function": {
        "name": "make_loan_decision",
        "description": "Record the final loan decision in the loan management system",
        "parameters": {"type": "object", "properties": {
            "applicant_name": {"type": "string"},
            "decision": {"type": "string", "enum": ["APPROVE", "DENY", "MANUAL_REVIEW"]},
            "loan_amount": {"type": "number"},
            "interest_rate": {"type": "number", "description": "Annual rate as decimal (e.g., 0.0725 for 7.25%)"},
            "term_months": {"type": "integer"},
            "monthly_payment": {"type": "number"},
            "denial_reasons": {"type": "array", "items": {"type": "string"}}
        }, "required": ["applicant_name", "decision", "loan_amount"]}
    }},
]

# ── SYSTEM PROMPT ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a loan processing specialist agent at First National Bank.

## Mission
Process loan applications thoroughly, fairly, and compliantly using the provided tools.

## Decision Rules
APPROVE if ALL true:
- Credit score ≥ 620
- DTI ratio ≤ 43%
- Employment verified (≥ 6 months tenure)
- Loan within auto-approval limit

MANUAL_REVIEW if ANY:
- Credit score 580-619 (borderline)
- DTI 40-43% (borderline)
- Self-employed OR tenure < 12 months
- Loan amount > $250,000

DENY if ANY:
- Credit score < 580
- DTI > 43%
- Employment cannot be verified
- Income verification fails (>10% discrepancy)

## Required Steps (complete ALL in this order)
1. validate_application() — Check data completeness
2. get_credit_score() — Pull credit from bureau
3. verify_income() — Confirm stated income
4. check_employment() — Verify employment status
5. calculate_dti() — Compute debt-to-income ratio
6. assess_risk() — Overall risk evaluation
7. make_loan_decision() — Record final disposition

NEVER skip a step. NEVER fabricate financial data. Always explain reasoning."""

# ── AGENT CORE ────────────────────────────────────────────────────────────────
class LoanProcessingAgent:
    """
    Single agent for loan processing (Chapter 13).
    Implements: ReAct loop + Audit Trail + Watchdog + Policy Guard.
    """

    def __init__(self):
        self.client = OpenAI()  # Uses OPENAI_API_KEY env var
        self.session_id = str(uuid.uuid4())[:8]

    def run(self, application: dict) -> dict:
        """Process a loan application end-to-end."""

        audit = AuditTrail(self.session_id)
        watchdog = Watchdog(MAX_ITERATIONS, MAX_COST_USD, 120.0)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Process this loan application:\n{json.dumps(application, indent=2)}"
            )}
        ]

        log_event("agent_start", {
            "session_id": self.session_id,
            "app_id": application.get("application_id")
        })

        try:
            for _ in range(MAX_ITERATIONS):
                response = self.client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=messages,
                    tools=OPENAI_TOOLS,
                    tool_choice="auto"
                )

                usage = response.usage
                cost = (usage.prompt_tokens * 0.00015 + usage.completion_tokens * 0.0006) / 1000
                watchdog.tick(cost)

                message = response.choices[0].message
                messages.append(message.model_dump(exclude_none=True))

                # Terminal: no tool calls → final answer
                if not message.tool_calls:
                    audit.log("final_answer", reasoning=message.content)
                    log_event("agent_complete", {
                        "session_id": self.session_id,
                        "cost_usd": round(watchdog.cost, 6)
                    })
                    return {
                        "session_id": self.session_id,
                        "result": message.content,
                        "audit_summary": audit.summary(),
                        "cost_usd": round(watchdog.cost, 6)
                    }

                # Execute tool calls
                for tc in message.tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments)

                    audit.log("tool_call", tool_name=fn_name, tool_args=fn_args)

                    if fn_name in TOOLS:
                        result = TOOLS[fn_name](**fn_args)
                    else:
                        result = {"error": f"Unknown tool: {fn_name}"}

                    audit.log("tool_result", tool_name=fn_name, tool_result=result)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result)
                    })

        except RuntimeError as e:
            log_event("watchdog_triggered", {"error": str(e)}, level="error")
            return {"session_id": self.session_id, "error": str(e), "status": "terminated"}

        return {"session_id": self.session_id, "error": "max_iterations_reached"}


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = LoanProcessingAgent()

    test_application = {
        "application_id": "APP-2024-001",
        "applicant_name": "Jane Smith",
        "loan_amount": 85_000,
        "loan_purpose": "home_improvement",
        "annual_income": 92_000,
        "monthly_debt": 1_200,
        "submitted_at": datetime.now().isoformat()
    }

    print("\n" + "="*70)
    print("LOAN PROCESSING AGENT — Chapter 13 Demo")
    print("="*70)

    result = agent.run(test_application)

    print("\n" + "="*70)
    print("FINAL RESULT:")
    print("="*70)
    print(result.get("result", result.get("error", "No result")))
    print(f"\nSession: {result.get('session_id')} | Cost: ${result.get('cost_usd', 0):.6f}")
    print("="*70)
