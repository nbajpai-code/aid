"""
Loan Processing - Multi-Agent System (Chapter 14)
"Agentic Architectural Patterns for Building Multi-Agent Systems"

Runs the same loan processing workflow as Chapter 13 but with:
- Orchestrator + 5 specialist agents
- Fan-Out parallel verification
- Isolated failure domains
- Per-agent audit trails

Install: pip install openai python-dotenv
Usage: python multi_agent_loan.py
"""

import asyncio
import json
import uuid
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Any
from openai import AsyncOpenAI

# ── SHARED STATE ──────────────────────────────────────────────────────────────
@dataclass
class LoanApplication:
    application_id: str
    applicant_name: str
    loan_amount: float
    loan_purpose: str
    annual_income: float
    monthly_debt: float
    submitted_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

@dataclass
class ProcessingResult:
    application_id: str
    status: str  # "approved", "denied", "manual_review", "error"
    decision: Optional[dict] = None
    loan_offer: Optional[dict] = None
    reasoning: str = ""
    agent_trace: list = field(default_factory=list)
    cost_usd: float = 0.0
    duration_ms: float = 0.0

# ── BASE AGENT ────────────────────────────────────────────────────────────────
class BaseAgent:
    """Base class for all specialist agents."""
    
    def __init__(self, name: str, model: str = "gpt-4o-mini"):
        self.name = name
        self.model = model
        self.client = AsyncOpenAI()
        self.trace: list[dict] = []
        self.cost_usd = 0.0

    def _log(self, event: str, data: dict = None):
        entry = {
            "ts": datetime.utcnow().isoformat(),
            "agent": self.name,
            "event": event,
            **(data or {})
        }
        self.trace.append(entry)
        print(f"  [{self.name.upper()}] {event}: {json.dumps(data or {})}")

    def _track_cost(self, usage):
        rates = {"gpt-4o-mini": (0.00015, 0.0006), "gpt-4o": (0.005, 0.015)}
        p, c = rates.get(self.model, (0.001, 0.002))
        self.cost_usd += (usage.prompt_tokens * p + usage.completion_tokens * c) / 1000

# ── INTAKE AGENT ──────────────────────────────────────────────────────────────
class IntakeAgent(BaseAgent):
    """Validates and normalizes incoming loan applications."""

    def __init__(self):
        super().__init__("intake_agent", "gpt-4o-mini")

    async def process(self, app: LoanApplication) -> dict:
        self._log("start", {"application_id": app.application_id})

        errors = []
        warnings = []

        if not app.applicant_name or len(app.applicant_name.strip()) < 2:
            errors.append("Invalid applicant name")
        if not (0 < app.loan_amount <= 2_000_000):
            errors.append(f"Loan amount ${app.loan_amount:,.0f} out of valid range")
        if app.annual_income <= 0:
            errors.append("Annual income must be positive")
        if app.loan_amount > app.annual_income * 6:
            warnings.append("Loan-to-income ratio is high")

        result = {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "normalized_name": app.applicant_name.strip().title()
        }

        self._log("complete", {"valid": result["valid"], "errors": len(errors)})
        return result

# ── CREDIT AGENT ──────────────────────────────────────────────────────────────
class CreditAgent(BaseAgent):
    """Specialist for credit bureau lookups and credit analysis."""

    def __init__(self):
        super().__init__("credit_agent", "gpt-4o-mini")

    async def check(self, applicant_name: str, loan_amount: float) -> dict:
        self._log("start", {"applicant": applicant_name})
        await asyncio.sleep(0.5)  # Simulate async API call

        import random
        random.seed(hash(applicant_name) % 999)
        score = random.randint(580, 820)
        tier = ("excellent" if score >= 750 else "good" if score >= 670
                else "fair" if score >= 580 else "poor")

        result = {
            "score": score,
            "tier": tier,
            "qualifies_minimum": score >= 580,
            "auto_approval_eligible": score >= 620,
            "bureau": "experian_simulated"
        }

        self._log("complete", {"score": score, "tier": tier})
        return result

# ── INCOME AGENT ──────────────────────────────────────────────────────────────
class IncomeAgent(BaseAgent):
    """Specialist for income verification from tax records."""

    def __init__(self):
        super().__init__("income_agent", "gpt-4o-mini")

    async def verify(self, application_id: str, stated_income: float) -> dict:
        self._log("start", {"application_id": application_id})
        await asyncio.sleep(0.7)  # Simulate async verification

        import random
        random.seed(hash(application_id) % 444)
        verified = stated_income * random.uniform(0.95, 1.05)
        discrepancy = abs(verified - stated_income) / stated_income

        result = {
            "verified": True,
            "stated_income": stated_income,
            "verified_income": round(verified, 2),
            "discrepancy_acceptable": discrepancy < 0.10,
            "income_type": "W2_employment"
        }

        self._log("complete", {"verified": True, "discrepancy_pct": f"{discrepancy:.1%}"})
        return result

# ── EMPLOYMENT AGENT ──────────────────────────────────────────────────────────
class EmploymentAgent(BaseAgent):
    """Specialist for employment verification."""

    def __init__(self):
        super().__init__("employment_agent", "gpt-4o-mini")

    async def verify(self, application_id: str) -> dict:
        self._log("start", {"application_id": application_id})
        await asyncio.sleep(0.4)  # Simulate async employer call

        result = {
            "employed": True,
            "employer": "Tech Corp Inc",
            "tenure_months": 36,
            "employment_type": "full_time",
            "verification_method": "employer_confirmation"
        }

        self._log("complete", {"employed": True, "tenure_months": 36})
        return result

# ── VERIFICATION ORCHESTRATOR (Fan-Out/Fan-In) ────────────────────────────────
class VerificationAgent(BaseAgent):
    """
    Coordinates parallel verification using Fan-Out/Fan-In pattern.
    Runs credit, income, and employment checks simultaneously.
    """

    def __init__(self):
        super().__init__("verification_agent", "gpt-4o-mini")
        self.credit = CreditAgent()
        self.income = IncomeAgent()
        self.employment = EmploymentAgent()

    async def verify_all_parallel(self, app: LoanApplication) -> dict:
        self._log("fan_out", {"checks": ["credit", "income", "employment"]})
        start = time.time()

        # FAN-OUT: All 3 checks run concurrently
        credit_task = asyncio.create_task(
            self.credit.check(app.applicant_name, app.loan_amount)
        )
        income_task = asyncio.create_task(
            self.income.verify(app.application_id, app.annual_income)
        )
        employment_task = asyncio.create_task(
            self.employment.verify(app.application_id)
        )

        # FAN-IN: Wait for all results (don't fail on individual errors)
        credit_r, income_r, employment_r = await asyncio.gather(
            credit_task, income_task, employment_task,
            return_exceptions=True
        )

        elapsed_ms = (time.time() - start) * 1000

        # Handle exceptions (circuit breaker fallback)
        def safe(r, fallback):
            return fallback if isinstance(r, Exception) else r

        credit_r = safe(credit_r, {"score": None, "source": "fallback"})
        income_r = safe(income_r, {"verified": False, "source": "fallback"})
        employment_r = safe(employment_r, {"employed": None, "source": "fallback"})

        # Calculate DTI in fan-in
        monthly_income = app.annual_income / 12
        proposed_payment = app.loan_amount / 120
        total_debt = app.monthly_debt + proposed_payment
        dti = total_debt / monthly_income if monthly_income > 0 else 1.0

        result = {
            "credit": credit_r,
            "income": income_r,
            "employment": employment_r,
            "dti": {
                "ratio": round(dti, 4),
                "percentage": f"{dti*100:.1f}%",
                "qualifies": dti <= 0.43,
                "proposed_payment": round(proposed_payment, 2)
            },
            "all_checks_completed": all(
                not isinstance(r, Exception)
                for r in [credit_r, income_r, employment_r]
            ),
            "elapsed_ms": round(elapsed_ms, 1)
        }

        self._log("fan_in", {
            "credit_score": credit_r.get("score"),
            "income_verified": income_r.get("verified"),
            "employed": employment_r.get("employed"),
            "dti": result["dti"]["percentage"],
            "elapsed_ms": result["elapsed_ms"]
        })

        return result

# ── DECISION AGENT ────────────────────────────────────────────────────────────
class DecisionAgent(BaseAgent):
    """
    Makes the final underwriting decision.
    Uses gpt-4o (best model) for this critical step.
    """

    def __init__(self):
        super().__init__("decision_agent", "gpt-4o")

    async def decide(self, app: LoanApplication, verification: dict) -> dict:
        self._log("start", {"application_id": app.application_id})

        credit = verification.get("credit", {})
        income = verification.get("income", {})
        employment = verification.get("employment", {})
        dti = verification.get("dti", {})

        credit_score = credit.get("score") or 0
        dti_ratio = dti.get("ratio", 1.0) or 1.0
        employed = employment.get("employed", False)
        income_ok = income.get("verified", False) and income.get("discrepancy_acceptable", False)

        # Policy-based decision
        denial_reasons = []
        if credit_score < 580:
            denial_reasons.append(f"Credit score {credit_score} below minimum (580)")
        if dti_ratio > 0.43:
            denial_reasons.append(f"DTI {dti_ratio:.1%} exceeds maximum (43%)")
        if not employed:
            denial_reasons.append("Employment not verified")
        if not income_ok:
            denial_reasons.append("Income verification failed or significant discrepancy")

        if denial_reasons:
            self._log("decision", {"status": "denied", "reasons": denial_reasons})
            return {"status": "denied", "denial_reasons": denial_reasons, "offer": None,
                    "reasoning": "Hard denial criteria met: " + "; ".join(denial_reasons)}

        # Borderline → manual review
        borderline = (580 <= credit_score < 620) or (0.40 < dti_ratio <= 0.43)
        if borderline:
            self._log("decision", {"status": "manual_review"})
            return {"status": "manual_review", "denial_reasons": [], "offer": None,
                    "reasoning": "Borderline metrics require human underwriter review"}

        # Approve
        base_rate = 0.0685
        if credit_score >= 750: base_rate -= 0.010
        elif credit_score >= 700: base_rate -= 0.005
        elif credit_score < 670: base_rate += 0.015
        if dti_ratio > 0.36: base_rate += 0.005
        if app.loan_amount > 200_000: base_rate += 0.0025

        rate = min(max(base_rate, 0.05), 0.15)
        monthly_payment = (app.loan_amount * (rate/12)) / (1 - (1 + rate/12)**-120)

        offer = {
            "interest_rate_pct": round(rate * 100, 2),
            "term_months": 120,
            "monthly_payment": round(monthly_payment, 2),
            "total_cost": round(monthly_payment * 120, 2)
        }

        self._log("decision", {"status": "approved", "rate": offer["interest_rate_pct"]})
        return {
            "status": "approved",
            "denial_reasons": [],
            "offer": offer,
            "reasoning": (f"All criteria met: credit {credit_score}, DTI {dti_ratio:.1%}, "
                         f"employment verified {employment.get('tenure_months', 0)} months")
        }

# ── LOAN ORCHESTRATOR ─────────────────────────────────────────────────────────
class LoanOrchestrator:
    """
    Master orchestrator using Hierarchical Supervisor pattern.
    Coordinates: Intake → Verification (Fan-Out) → Decision
    """

    def __init__(self):
        self.intake = IntakeAgent()
        self.verification = VerificationAgent()
        self.decision = DecisionAgent()
        self.trace: list[dict] = []

    def _log(self, event: str, data: dict = None):
        entry = {
            "ts": datetime.utcnow().isoformat(),
            "agent": "orchestrator",
            "event": event,
            **(data or {})
        }
        self.trace.append(entry)
        print(f"\n[ORCHESTRATOR] {event}: {json.dumps(data or {})}")

    async def process(self, app: LoanApplication) -> ProcessingResult:
        start = time.time()
        self._log("start", {"application_id": app.application_id, "applicant": app.applicant_name})

        try:
            # Stage 1: Intake (must complete before any other stage)
            self._log("stage", {"name": "intake"})
            intake_result = await self.intake.process(app)

            if not intake_result["valid"]:
                return ProcessingResult(
                    application_id=app.application_id,
                    status="denied",
                    reasoning=f"Application invalid: {intake_result['errors']}",
                    agent_trace=self.trace,
                    duration_ms=(time.time() - start) * 1000
                )

            # Stage 2: Parallel Verification (Fan-Out/Fan-In)
            self._log("stage", {"name": "verification", "mode": "parallel"})
            verification_result = await self.verification.verify_all_parallel(app)

            # Stage 3: Decision
            self._log("stage", {"name": "decision"})
            decision_result = await self.decision.decide(app, verification_result)

            duration_ms = (time.time() - start) * 1000
            self._log("complete", {
                "status": decision_result["status"],
                "duration_ms": round(duration_ms, 1)
            })

            return ProcessingResult(
                application_id=app.application_id,
                status=decision_result["status"],
                decision=decision_result,
                loan_offer=decision_result.get("offer"),
                reasoning=decision_result.get("reasoning", ""),
                agent_trace=self.trace + self.verification.trace + self.decision.trace,
                duration_ms=round(duration_ms, 1)
            )

        except Exception as e:
            self._log("error", {"error": str(e)})
            return ProcessingResult(
                application_id=app.application_id,
                status="error",
                reasoning=str(e),
                agent_trace=self.trace
            )

# ── MAIN ──────────────────────────────────────────────────────────────────────
async def main():
    orchestrator = LoanOrchestrator()

    application = LoanApplication(
        application_id="APP-2024-MAS-001",
        applicant_name="Maria Johnson",
        loan_amount=95_000,
        loan_purpose="home_renovation",
        annual_income=87_000,
        monthly_debt=1_350
    )

    print("\n" + "="*70)
    print("MULTI-AGENT LOAN PROCESSING SYSTEM — Chapter 14 Demo")
    print("="*70)

    result = await orchestrator.process(application)

    print("\n" + "="*70)
    print("FINAL RESULT:")
    print("="*70)
    print(f"Status:    {result.status.upper()}")
    print(f"Reasoning: {result.reasoning}")
    if result.loan_offer:
        print(f"Rate:      {result.loan_offer['interest_rate_pct']}% APR")
        print(f"Payment:   ${result.loan_offer['monthly_payment']:,.2f}/month")
    print(f"Duration:  {result.duration_ms:.0f}ms")
    print(f"Agents:    {len(set(e.get('agent') for e in result.agent_trace))} agents used")
    print("="*70)

if __name__ == "__main__":
    asyncio.run(main())
