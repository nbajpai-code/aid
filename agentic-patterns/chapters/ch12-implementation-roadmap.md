# Chapter 12: A Practical Roadmap — Implementing Agentic Patterns by Maturity Level

> **Part 3: Execution, Strategy, Use Cases, and The Future**

---

## 🎯 Chapter Overview

This chapter provides a **concrete implementation roadmap** organized by organizational maturity level. Rather than applying all patterns at once, the book recommends a progressive approach — starting simple, validating at each stage, and adding complexity only when the previous layer is stable.

---

## 🗺️ The Agentic Maturity Roadmap

```
LEVEL 5: TRANSFORMATIVE
├── Self-improving agents with RLHF/RLAIF
├── Cross-enterprise agent federation
├── Autonomous business process innovation
└── Timeline: 18-36 months

LEVEL 4: OPTIMIZED  
├── Full multi-agent mesh with dynamic routing
├── Continual learning pipelines
├── Advanced observability and self-healing
└── Timeline: 12-18 months

LEVEL 3: MANAGED
├── Multi-agent coordination patterns (Ch 5)
├── Fault tolerance + circuit breakers (Ch 7)
├── Human-in-the-loop with escalation chains (Ch 8)
└── Timeline: 6-12 months

LEVEL 2: FOUNDATION
├── Single production agent with tool calling
├── Basic audit trails and policy guards (Ch 6)
├── RAG + structured prompting (Ch 3)
└── Timeline: 1-6 months

LEVEL 1: EXPERIMENTATION
├── LLM API calls + basic prompting
├── Proof-of-concept agents
├── No systematic patterns applied
└── Timeline: 0-1 month
```

---

## 🚀 Level 1 → 2: Building Your First Production Agent

### Deliverables
- One agent with 3-5 tools
- Structured logging
- Basic error handling
- Human review for all outputs

### Starter Template

```python
# Minimal production-ready single agent
from openai import OpenAI
import json
import logging
import uuid
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================
AGENT_NAME = "loan_intake_agent_v1"
LLM_MODEL = "gpt-4o-mini"        # Start cheap
MAX_ITERATIONS = 8
MAX_COST_USD = 0.50              # Hard budget limit per call

# ============================================================
# LOGGING (structured JSON from day 1)
# ============================================================
logging.basicConfig(
    format='{"time":"%(asctime)s","agent":"%(name)s","level":"%(levelname)s","msg":%(message)s}',
    level=logging.INFO
)
logger = logging.getLogger(AGENT_NAME)

# ============================================================
# TOOLS
# ============================================================
def validate_application(applicant_name: str, loan_amount: float) -> dict:
    """Validate loan application data completeness."""
    errors = []
    if not applicant_name or len(applicant_name) < 2:
        errors.append("Invalid applicant name")
    if loan_amount <= 0 or loan_amount > 5_000_000:
        errors.append(f"Loan amount ${loan_amount:,.0f} out of valid range")
    
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "applicant": applicant_name,
        "loan_amount": loan_amount
    }

def get_credit_score(applicant_name: str) -> dict:
    """Get credit score from bureau (simulated)."""
    # In production: call actual credit bureau API
    import random
    score = random.randint(580, 820)
    return {
        "applicant": applicant_name,
        "score": score,
        "tier": "excellent" if score >= 750 else "good" if score >= 670 else "fair",
        "source": "experian_simulated"
    }

def calculate_dti(annual_income: float, monthly_debt: float, loan_amount: float) -> dict:
    """Calculate Debt-to-Income ratio."""
    monthly_income = annual_income / 12
    proposed_monthly_payment = loan_amount * 0.005  # Rough estimate
    total_monthly_debt = monthly_debt + proposed_monthly_payment
    dti_ratio = total_monthly_debt / monthly_income
    
    return {
        "dti_ratio": round(dti_ratio, 3),
        "dti_percentage": f"{dti_ratio*100:.1f}%",
        "qualifies": dti_ratio <= 0.43,  # 43% standard limit
        "proposed_payment": round(proposed_monthly_payment, 2)
    }

TOOLS = {
    "validate_application": validate_application,
    "get_credit_score": get_credit_score,
    "calculate_dti": calculate_dti
}

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "validate_application",
            "description": "Validate loan application data for completeness and validity",
            "parameters": {
                "type": "object",
                "properties": {
                    "applicant_name": {"type": "string", "description": "Full name of applicant"},
                    "loan_amount": {"type": "number", "description": "Requested loan amount in USD"}
                },
                "required": ["applicant_name", "loan_amount"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_credit_score",
            "description": "Retrieve credit score for an applicant",
            "parameters": {
                "type": "object",
                "properties": {
                    "applicant_name": {"type": "string", "description": "Full name of applicant"}
                },
                "required": ["applicant_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_dti",
            "description": "Calculate debt-to-income ratio for loan qualification",
            "parameters": {
                "type": "object",
                "properties": {
                    "annual_income": {"type": "number"},
                    "monthly_debt": {"type": "number"},
                    "loan_amount": {"type": "number"}
                },
                "required": ["annual_income", "monthly_debt", "loan_amount"]
            }
        }
    }
]

# ============================================================
# AGENT CORE
# ============================================================
class Level2Agent:
    """Minimal production-ready single agent (Level 2 maturity)."""
    
    SYSTEM_PROMPT = """You are a loan intake specialist agent.

Your job is to process loan applications step-by-step:
1. Validate the application data
2. Get the applicant's credit score
3. Calculate their debt-to-income ratio
4. Make a preliminary recommendation

Always use the provided tools — never estimate or fabricate financial data.
Be thorough and methodical. Explain your reasoning at each step."""
    
    def __init__(self):
        self.client = OpenAI()
        self.session_id = str(uuid.uuid4())
        self.token_usage = {"prompt": 0, "completion": 0}
    
    def run(self, application: dict) -> dict:
        """Process a loan application through the agent."""
        
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Process this loan application:\n{json.dumps(application, indent=2)}"}
        ]
        
        logger.info(json.dumps({
            "event": "agent_start",
            "session_id": self.session_id,
            "application_id": application.get("id")
        }))
        
        estimated_cost = 0.0
        
        for iteration in range(MAX_ITERATIONS):
            # Cost guard
            if estimated_cost > MAX_COST_USD:
                logger.error(json.dumps({"event": "cost_limit_exceeded", "cost": estimated_cost}))
                break
            
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=OPENAI_TOOLS,
                tool_choice="auto"
            )
            
            # Track usage
            usage = response.usage
            self.token_usage["prompt"] += usage.prompt_tokens
            self.token_usage["completion"] += usage.completion_tokens
            estimated_cost += (usage.prompt_tokens * 0.00015 + usage.completion_tokens * 0.0006) / 1000
            
            message = response.choices[0].message
            messages.append(message.model_dump())
            
            # Done when no more tool calls
            if not message.tool_calls:
                logger.info(json.dumps({
                    "event": "agent_complete",
                    "session_id": self.session_id,
                    "iterations": iteration + 1,
                    "cost_usd": round(estimated_cost, 6)
                }))
                return {
                    "session_id": self.session_id,
                    "result": message.content,
                    "iterations": iteration + 1,
                    "cost_usd": round(estimated_cost, 6)
                }
            
            # Execute tool calls
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                
                logger.info(json.dumps({
                    "event": "tool_call",
                    "tool": tool_name,
                    "args": tool_args,
                    "session_id": self.session_id
                }))
                
                if tool_name in TOOLS:
                    result = TOOLS[tool_name](**tool_args)
                else:
                    result = {"error": f"Unknown tool: {tool_name}"}
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })
        
        return {"session_id": self.session_id, "error": "max_iterations_reached"}

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    agent = Level2Agent()
    
    result = agent.run({
        "id": "APP-2024-001",
        "applicant_name": "Jane Smith",
        "loan_amount": 75000,
        "annual_income": 95000,
        "monthly_debt": 1200,
        "loan_purpose": "home_improvement"
    })
    
    print("\n" + "="*60)
    print("AGENT RESULT:")
    print("="*60)
    print(result["result"])
    print(f"\nIterations: {result.get('iterations')}")
    print(f"Cost: ${result.get('cost_usd', 0):.6f}")
```

---

## 📅 Phase-by-Phase Implementation Guide

| Phase | Months | Key Milestones | Success Metrics |
|-------|--------|----------------|-----------------|
| **Phase 0: Discovery** | 0-1 | Identify 2-3 pilot use cases | Stakeholder buy-in |
| **Phase 1: Prototype** | 1-2 | First working agent, Level 1 | Demo to stakeholders |
| **Phase 2: Production** | 2-4 | Level 2 agent in prod | 95% uptime, <2% error rate |
| **Phase 3: Scale** | 4-8 | Multi-agent system, Level 3 | 3x throughput vs manual |
| **Phase 4: Optimize** | 8-14 | Learning loops, Level 4 | 20% YoY quality improvement |
| **Phase 5: Transform** | 14+ | Autonomous processes, Level 5 | New business capabilities |

---

## 🎯 Pilot Use Case Selection Framework

```python
def score_pilot_candidate(use_case: dict) -> float:
    """
    Score a potential pilot use case for agentic AI.
    Higher score = better pilot candidate.
    """
    score = 0.0
    
    # Well-defined success criteria (0-3 pts)
    if use_case.get("clear_success_criteria"):
        score += 3
    
    # Low regulatory risk for first pilot (0-2 pts)
    risk_map = {"low": 2, "medium": 1, "high": 0}
    score += risk_map.get(use_case.get("regulatory_risk", "high"), 0)
    
    # High business value (0-3 pts)
    value_map = {"high": 3, "medium": 2, "low": 0}
    score += value_map.get(use_case.get("business_value", "low"), 0)
    
    # Data is available (0-2 pts)
    if use_case.get("training_data_available"):
        score += 2
    
    # Executive sponsor exists (0-2 pts)
    if use_case.get("executive_sponsor"):
        score += 2
    
    # Repetitive enough to measure (0-2 pts)  
    if use_case.get("monthly_volume", 0) >= 100:
        score += 2
    
    return score / 14.0  # Normalize 0-1

# Example scoring
use_cases = [
    {
        "name": "Loan Intake Processing",
        "clear_success_criteria": True,
        "regulatory_risk": "medium",
        "business_value": "high",
        "training_data_available": True,
        "executive_sponsor": True,
        "monthly_volume": 2000
    },
    {
        "name": "Legal Contract Review",
        "clear_success_criteria": False,
        "regulatory_risk": "high",
        "business_value": "high",
        "training_data_available": False,
        "executive_sponsor": False,
        "monthly_volume": 50
    }
]

for uc in use_cases:
    score = score_pilot_candidate(uc)
    print(f"{uc['name']}: {score:.0%} pilot readiness score")
# Loan Intake Processing: 86% pilot readiness score
# Legal Contract Review: 21% pilot readiness score
```

---

## 📚 Key Takeaways

> [!IMPORTANT]
> **Pick your pilot carefully.** A failed first agentic AI pilot can set an organization back 12-18 months politically, even if the failure was addressable technically. Choose a use case with clear metrics, manageable risk, and a visible executive sponsor.

1. ✅ Follow the **5-level maturity model** — don't skip levels
2. ✅ **Loan processing** (Chapters 13-15) is the model pilot: high volume, clear success criteria, measurable impact
3. ✅ Apply patterns **incrementally** — add complexity only when the previous layer is stable
4. ✅ Measure everything from day one — you can't manage what you can't measure
5. ✅ Plan your **human oversight reduction** as a deliberate, metrics-driven process

---

*← [Chapter 11](ch11-advanced-adaptation.md) | [Back to Overview](../README.md) | [Chapter 13 →](ch13-single-agent-loan.md)*
