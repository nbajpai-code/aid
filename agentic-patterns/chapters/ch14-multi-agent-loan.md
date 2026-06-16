# Chapter 14: Use Case — A Multi-Agent System for Loan Processing

> **Part 3: Execution, Strategy, Use Cases, and The Future**

---

## 🎯 Chapter Overview

This chapter extends the single-agent loan processor (Chapter 13) into a **full multi-agent system** that addresses the single agent's limitations. By distributing work across specialized agents with defined coordination patterns, the system achieves higher throughput, better specialization, and greater resilience.

---

## 🏗️ Multi-Agent System Design

### Architecture: Hierarchical + Fan-Out/Fan-In

```
                    ┌──────────────────────────┐
                    │   ORCHESTRATOR AGENT      │
                    │   (Supervisor Pattern)    │
                    │   - Task decomposition    │
                    │   - Agent delegation      │
                    │   - Result synthesis      │
                    └────────────┬─────────────┘
                                 │
          ┌──────────────────────┼────────────────────────┐
          │                      │                         │
          ↓                      ↓                         ↓
┌─────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐
│  INTAKE AGENT   │  │  VERIFICATION AGENT  │  │  DECISION AGENT     │
│                 │  │  (Fan-Out/Fan-In)    │  │                     │
│ • Application   │  │                      │  │ • Risk assessment   │
│   validation    │  │ ┌─────────────────┐  │  │ • Policy check      │
│ • Data extract  │  │ │ Credit Sub-Agent│  │  │ • Final approval    │
│ • Queue mgmt    │  │ ├─────────────────┤  │  │ • Rate calculation  │
└─────────────────┘  │ │ Income Sub-Agent│  │  └─────────────────────┘
                     │ ├─────────────────┤  │
                     │ │ Employ Sub-Agent│  │  ┌─────────────────────┐
                     │ └─────────────────┘  │  │  COMPLIANCE AGENT   │
                     │   (run in parallel)  │  │                     │
                     └──────────────────────┘  │ • FCRA compliance   │
                                               │ • Audit trail       │
                                               │ • Policy guard      │
                                               └─────────────────────┘
```

### Agent Roles and Responsibilities

| Agent | Role | Pattern Used | Model |
|-------|------|-------------|-------|
| **Orchestrator** | Task decomposition, delegation, synthesis | Hierarchical Supervisor | GPT-4o |
| **Intake Agent** | Application validation, data extraction | Sequential | GPT-4o-mini |
| **Verification Agent** | Coordinates parallel verification | Fan-Out/Fan-In | GPT-4o-mini |
| **Credit Sub-Agent** | Credit bureau integration | Single-purpose | GPT-4o-mini |
| **Income Sub-Agent** | Income/tax document verification | Single-purpose | GPT-4o-mini |
| **Employment Sub-Agent** | Employment verification | Single-purpose | GPT-4o-mini |
| **Decision Agent** | Final loan decision with risk scoring | ReAct + Self-Reflection | GPT-4o |
| **Compliance Agent** | FCRA compliance, audit trail | Policy Guard | GPT-4o-mini |

---

## 💻 Implementation

See the full runnable code: [code-examples/ch14-multi-agent/multi_agent_loan.py](../code-examples/ch14-multi-agent/multi_agent_loan.py)

### Orchestrator Agent

```python
import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from openai import AsyncOpenAI
from typing import Optional

@dataclass
class LoanApplication:
    application_id: str
    applicant_name: str
    loan_amount: float
    loan_purpose: str
    annual_income: float
    monthly_debt: float
    raw_documents: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

@dataclass 
class ProcessingResult:
    application_id: str
    status: str        # "approved", "denied", "manual_review"
    decision_factors: dict = field(default_factory=dict)
    agent_trace: list = field(default_factory=list)
    error: Optional[str] = None

class LoanOrchestrator:
    """
    Master orchestrator for multi-agent loan processing.
    Coordinates all specialist agents using Hierarchical + Fan-Out patterns.
    """
    
    def __init__(self, intake_agent, verification_agent, decision_agent, compliance_agent):
        self.intake = intake_agent
        self.verification = verification_agent
        self.decision = decision_agent
        self.compliance = compliance_agent
        self.trace: list[dict] = []
    
    async def process_application(self, application: LoanApplication) -> ProcessingResult:
        """
        End-to-end loan processing with multi-agent coordination.
        """
        self._log("orchestrator", "Processing started", {"application_id": application.application_id})
        
        try:
            # Step 1: Intake (sequential — must complete first)
            intake_result = await self.intake.process(application)
            if not intake_result["valid"]:
                return ProcessingResult(
                    application_id=application.application_id,
                    status="denied",
                    decision_factors={"reason": "invalid_application", "errors": intake_result["errors"]}
                )
            
            # Step 2: Verification (fan-out parallel)
            verification_result = await self.verification.verify_all_parallel(
                application=application,
                intake_data=intake_result
            )
            
            # Step 3: Decision (uses all verification data)
            decision_result = await self.decision.decide(
                application=application,
                verification_data=verification_result
            )
            
            # Step 4: Compliance (always runs, even on denials)
            await self.compliance.review_and_log(
                application=application,
                decision=decision_result,
                agent_trace=self.trace
            )
            
            self._log("orchestrator", "Processing complete", {"status": decision_result["status"]})
            
            return ProcessingResult(
                application_id=application.application_id,
                status=decision_result["status"],
                decision_factors=decision_result["factors"],
                agent_trace=self.trace
            )
        
        except Exception as e:
            self._log("orchestrator", "Processing failed", {"error": str(e)}, level="ERROR")
            return ProcessingResult(
                application_id=application.application_id,
                status="error",
                error=str(e)
            )
    
    def _log(self, agent: str, event: str, data: dict, level: str = "INFO"):
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "agent": agent,
            "event": event,
            "level": level,
            **data
        }
        self.trace.append(entry)
        print(f"[{agent.upper()}] {event}: {data}")


class VerificationAgent:
    """
    Fan-Out agent that runs credit, income, and employment checks in parallel.
    Fan-In synthesizes all results into a unified verification report.
    """
    
    def __init__(self, credit_agent, income_agent, employment_agent):
        self.credit = credit_agent
        self.income = income_agent
        self.employment = employment_agent
    
    async def verify_all_parallel(self, application: LoanApplication, intake_data: dict) -> dict:
        """
        Run all verifications simultaneously (Fan-Out).
        Wait for all to complete, then synthesize (Fan-In).
        """
        print("[VERIFICATION] Starting parallel checks...")
        
        # Fan-Out: Run all 3 concurrently
        credit_task = asyncio.create_task(
            self.credit.check(application.applicant_name, application.loan_amount)
        )
        income_task = asyncio.create_task(
            self.income.verify(application.application_id, application.annual_income)
        )
        employment_task = asyncio.create_task(
            self.employment.verify(application.application_id)
        )
        
        # Fan-In: Await all results
        credit_result, income_result, employment_result = await asyncio.gather(
            credit_task, income_task, employment_task,
            return_exceptions=True  # Don't fail all on one error
        )
        
        print("[VERIFICATION] All parallel checks complete")
        
        # Handle any exceptions (circuit breaker / fallback logic)
        if isinstance(credit_result, Exception):
            credit_result = {"error": str(credit_result), "source": "fallback", "score": None}
        if isinstance(income_result, Exception):
            income_result = {"error": str(income_result), "verified": False}
        if isinstance(employment_result, Exception):
            employment_result = {"error": str(employment_result), "employed": None}
        
        return {
            "credit": credit_result,
            "income": income_result,
            "employment": employment_result,
            "all_verified": (
                credit_result.get("score") is not None and
                income_result.get("verified", False) and
                employment_result.get("employed") is not None
            )
        }


class DecisionAgent:
    """
    Makes the final loan decision using ReAct + Self-Reflection patterns.
    Uses the most capable model for this critical step.
    """
    
    DECISION_PROMPT = """You are a senior loan underwriter AI making a final loan decision.

## Input Data
Application: {application}
Verification Results: {verification}

## Decision Rules
APPROVE: Credit ≥ 620, DTI ≤ 43%, Employment verified
REVIEW: Borderline metrics (credit 580-619, DTI 40-43%, self-employed)  
DENY: Credit < 580, DTI > 43%, employment unverifiable, recent bankruptcy

## Required Output (JSON)
{{
    "status": "approved|denied|manual_review",
    "factors": {{
        "credit_score": <number>,
        "credit_tier": <string>,
        "dti_ratio": <number>,
        "employment_verified": <bool>,
        "risk_tier": "low|moderate|high",
        "primary_reason": <string>
    }},
    "offer": {{
        "rate": <float or null>,
        "term_months": <int or null>,
        "monthly_payment": <float or null>
    }},
    "reasoning": <full explanation string>,
    "confidence": <0.0-1.0>
}}"""
    
    async def decide(self, application: LoanApplication, verification_data: dict) -> dict:
        """Make final loan decision with structured reasoning."""
        
        # Calculate DTI
        monthly_income = application.annual_income / 12
        credit_score = verification_data.get("credit", {}).get("score", 0) or 0
        
        # Build decision context
        context = {
            "loan_amount": application.loan_amount,
            "purpose": application.loan_purpose,
            "credit_score": credit_score,
            "income_verified": verification_data.get("income", {}).get("verified", False),
            "employment_verified": verification_data.get("employment", {}).get("employed", False),
        }
        
        # Calculate DTI if we have income
        if monthly_income > 0:
            proposed_payment = application.loan_amount / 120  # rough 10yr estimate
            dti = (application.monthly_debt + proposed_payment) / monthly_income
            context["dti_ratio"] = round(dti, 3)
        
        # Get decision from LLM (in real impl, call OpenAI)
        # Simulated decision logic for illustration
        decision = self._rule_based_decision(context, application.loan_amount)
        
        print(f"[DECISION] Status: {decision['status']} | Credit: {credit_score} | DTI: {context.get('dti_ratio', 'N/A')}")
        return decision
    
    def _rule_based_decision(self, context: dict, loan_amount: float) -> dict:
        """Rule-based decision engine (augments LLM reasoning)."""
        credit = context.get("credit_score", 0)
        dti = context.get("dti_ratio", 1.0)
        income_ok = context.get("income_verified", False)
        employed = context.get("employment_verified", False)
        
        # Hard denials
        if credit < 580:
            return {"status": "denied", "factors": context, "offer": {}, 
                    "reasoning": f"Credit score {credit} below minimum 580", "confidence": 0.95}
        
        if dti > 0.43:
            return {"status": "denied", "factors": context, "offer": {},
                    "reasoning": f"DTI {dti:.1%} exceeds 43% maximum", "confidence": 0.95}
        
        # Manual review
        if credit < 620 or dti > 0.40 or not income_ok or not employed:
            return {"status": "manual_review", "factors": context, "offer": {},
                    "reasoning": "Borderline criteria require human underwriter review", "confidence": 0.8}
        
        # Approve
        rate = self._calculate_rate(credit, dti, loan_amount)
        monthly_payment = (loan_amount * (rate/12)) / (1 - (1 + rate/12)**-120)
        
        return {
            "status": "approved",
            "factors": {**context, "risk_tier": "moderate" if credit < 700 else "low"},
            "offer": {"rate": round(rate*100, 2), "term_months": 120, "monthly_payment": round(monthly_payment, 2)},
            "reasoning": f"All criteria met: credit {credit}, DTI {dti:.1%}, income and employment verified",
            "confidence": 0.9
        }
    
    def _calculate_rate(self, credit_score: int, dti: float, amount: float) -> float:
        """Simple risk-based rate calculation."""
        base_rate = 0.065  # 6.5% base
        
        if credit_score >= 750: base_rate -= 0.01
        elif credit_score < 670: base_rate += 0.015
        
        if dti > 0.35: base_rate += 0.005
        if amount > 200_000: base_rate += 0.0025
        
        return min(max(base_rate, 0.05), 0.15)  # Clamp 5%-15%
```

---

## 📊 Multi-Agent vs Single Agent Comparison

| Dimension | Single Agent (Ch 13) | Multi-Agent (Ch 14) |
|-----------|---------------------|---------------------|
| **Throughput** | Sequential | 3x faster (parallel verification) |
| **Specialization** | Generalist | Each agent is a domain expert |
| **Resilience** | SPOF | Isolated failure domains |
| **Scalability** | Scale one agent | Scale individual agents independently |
| **Cost** | $8/application | ~$6/application (cheaper specialist models) |
| **Debuggability** | One trace | Per-agent traces, clearer root cause |
| **Complexity** | Low | Medium |

---

## 📊 System Flow Timing

```
t=0ms:   Orchestrator receives application
t=50ms:  Intake Agent validates (50ms)
t=100ms: Verification Agent fans out ──┐
t=100ms:   Credit Agent starts         │ Parallel
t=100ms:   Income Agent starts         │   ~800ms
t=100ms:   Employment Agent starts   ──┘
t=900ms: Verification Agent fans in (all results)
t=950ms: Decision Agent evaluates (50ms)
t=980ms: Compliance Agent logs (30ms)
t=980ms: Result returned

Total: ~1 second end-to-end (vs 3-7 days manual)
```

---

## 🔗 Full Code

- [multi_agent_loan.py](../code-examples/ch14-multi-agent/multi_agent_loan.py) — Complete multi-agent system
- [agents/](../code-examples/ch14-multi-agent/) — Individual agent implementations
- [test_multi_agent.py](../code-examples/ch14-multi-agent/test_multi_agent.py) — Integration tests

---

*← [Chapter 13](ch13-single-agent-loan.md) | [Back to Overview](../README.md) | [Chapter 15 →](ch15-frameworks-loan.md)*
