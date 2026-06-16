# Chapter 15: Agent Frameworks — CrewAI & LangGraph for Loan Processing

> **Part 3: Execution, Strategy, Use Cases, and The Future**

---

## 🎯 Chapter Overview

Chapter 14 showed how to build a multi-agent loan system from scratch. This chapter shows how to build the **same system using production frameworks** — CrewAI and LangGraph. Each framework has a distinct philosophy, and seeing the same system built both ways reveals the trade-offs clearly.

---

## 🔀 Framework Philosophy Comparison

| Dimension | CrewAI | LangGraph |
|-----------|--------|-----------|
| **Mental Model** | A *team* of specialists with roles | A *state machine* with nodes and edges |
| **Abstraction Level** | High (less code) | Low (more control) |
| **Best For** | Role-based, sequential, clear workflows | Complex, cyclical, stateful, production workflows |
| **Learning Curve** | Gentle | Steeper |
| **Debugging** | Harder at scale | Excellent (graph visualization) |
| **State Management** | Framework-managed | Explicit, custom |
| **Framework** | `crewai` | `langgraph` |

---

## 🤝 Implementation 1: CrewAI Loan Pipeline

### Installation
```bash
pip install crewai crewai-tools langchain-openai
```

### Complete CrewAI Implementation

```python
"""
Loan Processing Multi-Agent System — CrewAI Implementation
Chapter 15: Agent Frameworks Use Case
"""

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from langchain_openai import ChatOpenAI
import json
from datetime import datetime

# ============================================================
# TOOLS (shared across agents)
# ============================================================

@tool("Credit Score Lookup")
def get_credit_score(applicant_id: str) -> str:
    """Look up credit score for an applicant from the credit bureau."""
    # Simulated — replace with actual bureau API
    import random
    score = random.randint(600, 800)
    tier = "excellent" if score >= 750 else "good" if score >= 670 else "fair"
    return json.dumps({"applicant_id": applicant_id, "score": score, "tier": tier})

@tool("Income Verification")
def verify_income(applicant_id: str) -> str:
    """Verify applicant income from tax records and pay stubs."""
    return json.dumps({
        "applicant_id": applicant_id,
        "verified": True,
        "annual_income": 88000,
        "income_type": "W2_employment",
        "income_stability": "stable_2yr_plus"
    })

@tool("Employment Verification")
def check_employment(applicant_id: str) -> str:
    """Verify current employment status with employer."""
    return json.dumps({
        "applicant_id": applicant_id,
        "currently_employed": True,
        "employer": "Acme Corporation",
        "tenure_months": 42,
        "employment_type": "full_time"
    })

@tool("DTI Calculator")
def calculate_dti(annual_income: float, monthly_debt: float, loan_amount: float) -> str:
    """Calculate debt-to-income ratio for loan qualification."""
    monthly_income = annual_income / 12
    proposed_payment = loan_amount * 0.0089  # Approximate 10yr amortization
    total_monthly_debt = monthly_debt + proposed_payment
    dti = total_monthly_debt / monthly_income
    
    return json.dumps({
        "dti_ratio": round(dti, 3),
        "dti_percentage": f"{dti*100:.1f}%",
        "qualifies": dti <= 0.43,
        "proposed_monthly_payment": round(proposed_payment, 2)
    })

@tool("Risk Assessment")
def assess_risk(credit_score: int, dti_ratio: float, loan_amount: float) -> str:
    """Perform comprehensive risk assessment for loan application."""
    risk_score = 0
    
    if credit_score >= 750: risk_score += 1
    elif credit_score < 620: risk_score += 5
    else: risk_score += 3
    
    if dti_ratio <= 0.28: risk_score += 1
    elif dti_ratio > 0.43: risk_score += 5
    else: risk_score += 2
    
    if loan_amount > 300000: risk_score += 2
    
    tier = "low" if risk_score <= 3 else "moderate" if risk_score <= 6 else "high"
    
    return json.dumps({
        "risk_score": risk_score,
        "risk_tier": tier,
        "auto_approval_eligible": tier in ["low", "moderate"] and dti_ratio <= 0.43
    })

# ============================================================
# AGENTS (CrewAI role-based)
# ============================================================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

intake_specialist = Agent(
    role="Loan Intake Specialist",
    goal="Validate and organize loan application data, ensuring completeness before processing.",
    backstory="""You are a meticulous loan intake specialist with 10 years at a major bank.
    You have processed thousands of applications and know exactly what data is needed
    and where red flags appear. You catch errors before they waste underwriters' time.""",
    verbose=True,
    llm=llm,
    allow_delegation=False  # Intake doesn't delegate
)

credit_analyst = Agent(
    role="Credit Analyst",
    goal="Perform thorough credit analysis and assess creditworthiness based on credit history.",
    backstory="""You are a certified credit analyst specializing in consumer lending.
    You understand credit scoring models, derogatory marks, credit utilization, and
    how to interpret credit reports in context of loan applications.""",
    tools=[get_credit_score],
    verbose=True,
    llm=llm
)

income_verifier = Agent(
    role="Income & Employment Verifier",
    goal="Verify applicant income and employment status using official records.",
    backstory="""You are a financial verification specialist trained to authenticate
    income documents, verify employment with employers, and identify income discrepancies.
    You work closely with the credit analyst to build a complete financial picture.""",
    tools=[verify_income, check_employment, calculate_dti],
    verbose=True,
    llm=llm
)

underwriter = Agent(
    role="Senior Loan Underwriter",
    goal="Make the final loan approval decision based on all verification data, following bank policies.",
    backstory="""You are a 20-year veteran underwriter with authority to approve loans
    up to $500,000. You make fair, data-driven decisions that balance business goals
    with responsible lending. You always document your reasoning clearly.""",
    tools=[assess_risk],
    verbose=True,
    llm=llm,
    allow_delegation=True  # Can ask other agents for clarification
)

compliance_officer = Agent(
    role="Compliance Officer",
    goal="Ensure all decisions comply with FCRA, Fair Lending, and bank policies. Generate audit documentation.",
    backstory="""You are a compliance expert specializing in consumer lending regulations.
    You review every decision for regulatory compliance, ensure proper documentation,
    and generate the required disclosures and audit trail.""",
    verbose=True,
    llm=llm
)

# ============================================================
# TASKS (The workflow)
# ============================================================

def create_loan_tasks(application: dict) -> list[Task]:
    """Create task sequence for processing a specific loan application."""
    
    app_str = json.dumps(application, indent=2)
    
    task_intake = Task(
        description=f"""Review and validate this loan application for completeness:

{app_str}

Check: Are all required fields present? Are values in valid ranges? 
Are there any immediate disqualifiers (e.g., stated income seems implausible)?
Output a structured validation report.""",
        expected_output="Structured validation report with: valid (bool), errors (list), warnings (list), applicant_id",
        agent=intake_specialist
    )
    
    task_credit = Task(
        description=f"""Analyze the credit profile for applicant {application.get('applicant_name')}.

Use the credit score lookup tool for applicant ID: {application.get('application_id')}
Interpret the score in context: What are the implications for this loan?
What risk does this credit profile represent?""",
        expected_output="Credit analysis report with: score, tier, implications, risk_factors",
        agent=credit_analyst,
        context=[task_intake]
    )
    
    task_verification = Task(
        description=f"""Verify income and employment for applicant {application.get('applicant_name')}.

1. Verify income for applicant ID: {application.get('application_id')}
2. Verify employment for applicant ID: {application.get('application_id')}
3. Calculate DTI using: annual_income={application.get('annual_income')}, 
   monthly_debt={application.get('monthly_debt')}, loan_amount={application.get('loan_amount')}

Assess whether the financial position supports this loan.""",
        expected_output="Verification report with: income_verified, employment_verified, dti_ratio, financial_summary",
        agent=income_verifier,
        context=[task_intake, task_credit]
    )
    
    task_decision = Task(
        description=f"""Make the final underwriting decision for this loan application.

Use all prior analysis: intake validation, credit analysis, and income/employment verification.
Run a risk assessment with the data gathered.

Apply these policies:
- APPROVE: Credit ≥ 620, DTI ≤ 43%, employment verified
- MANUAL REVIEW: Credit 580-619, or DTI 40-43%, or self-employed <2yr
- DENY: Credit < 580, DTI > 43%, employment unverifiable

Provide complete reasoning and, if approving, include loan terms.""",
        expected_output="Decision document with: status, reasoning, loan_offer (if approved), conditions (if any)",
        agent=underwriter,
        context=[task_intake, task_credit, task_verification]
    )
    
    task_compliance = Task(
        description="""Review the underwriting decision for regulatory compliance.

Ensure:
1. Decision follows FCRA adverse action notice requirements (if denied)
2. Fair lending laws were followed (no protected class discrimination)
3. All required disclosures are noted
4. Decision is documented with complete reasoning trail

Generate the final compliance-approved decision record.""",
        expected_output="Compliance-approved decision with: adverse_action_notice (if denied), compliance_checklist, final_record",
        agent=compliance_officer,
        context=[task_intake, task_credit, task_verification, task_decision]
    )
    
    return [task_intake, task_credit, task_verification, task_decision, task_compliance]

# ============================================================
# CREW ASSEMBLY & EXECUTION
# ============================================================

def process_loan_with_crewai(application: dict) -> str:
    """
    Process a loan application using the CrewAI multi-agent crew.
    """
    
    tasks = create_loan_tasks(application)
    
    loan_crew = Crew(
        agents=[intake_specialist, credit_analyst, income_verifier, underwriter, compliance_officer],
        tasks=tasks,
        process=Process.sequential,  # Tasks execute in order, each building on prior
        verbose=True
    )
    
    print(f"\n{'='*60}")
    print(f"CrewAI Loan Processing — Application {application.get('application_id')}")
    print(f"{'='*60}\n")
    
    result = loan_crew.kickoff()
    return result

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    test_application = {
        "application_id": "APP-2024-CREW-001",
        "applicant_name": "Maria Johnson",
        "loan_amount": 95_000,
        "loan_purpose": "home_renovation",
        "annual_income": 87_000,
        "monthly_debt": 1_350,
        "submitted_at": datetime.now().isoformat()
    }
    
    result = process_loan_with_crewai(test_application)
    
    print("\n" + "="*60)
    print("CREW FINAL OUTPUT:")
    print("="*60)
    print(result)
```

---

## 🦜 Implementation 2: LangGraph Loan Workflow

### Installation
```bash
pip install langgraph langchain-openai
```

### Complete LangGraph Implementation

```python
"""
Loan Processing Multi-Agent System — LangGraph Implementation
Chapter 15: Agent Frameworks Use Case
"""

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated, Optional
import operator
import json

# ============================================================
# STATE DEFINITION (LangGraph is state-machine centric)
# ============================================================

class LoanProcessingState(TypedDict):
    """
    The complete state flowing through all nodes in the graph.
    Every agent reads from and writes to this shared state.
    """
    application_id: str
    applicant_name: str
    loan_amount: float
    loan_purpose: str
    annual_income: float
    monthly_debt: float
    
    # Results from each stage
    intake_result: Optional[dict]
    credit_result: Optional[dict]
    income_result: Optional[dict]
    employment_result: Optional[dict]
    dti_result: Optional[dict]
    risk_result: Optional[dict]
    
    # Decision
    final_decision: Optional[str]     # "approved", "denied", "manual_review"
    decision_factors: Optional[dict]
    loan_offer: Optional[dict]
    reasoning: Optional[str]
    
    # Routing control
    current_step: str
    errors: Annotated[list[str], operator.add]  # Accumulates errors
    messages: Annotated[list, operator.add]      # Full conversation history

# ============================================================
# NODE FUNCTIONS (Each is an agent or operation)
# ============================================================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def intake_node(state: LoanProcessingState) -> dict:
    """Validate and pre-process the loan application."""
    
    errors = []
    
    if not state["applicant_name"] or len(state["applicant_name"]) < 2:
        errors.append("Invalid applicant name")
    
    if state["loan_amount"] <= 0 or state["loan_amount"] > 2_000_000:
        errors.append(f"Loan amount ${state['loan_amount']:,.0f} out of valid range")
    
    if state["annual_income"] <= 0:
        errors.append("Annual income must be positive")
    
    print(f"[INTAKE] Validation: {'PASSED' if not errors else 'FAILED'}")
    
    return {
        "intake_result": {
            "valid": len(errors) == 0,
            "errors": errors,
            "normalized_name": state["applicant_name"].strip().title()
        },
        "current_step": "credit_check"
    }

def credit_check_node(state: LoanProcessingState) -> dict:
    """Check credit score from bureau."""
    
    import random
    score = random.randint(590, 800)
    
    print(f"[CREDIT] Score for {state['applicant_name']}: {score}")
    
    return {
        "credit_result": {
            "score": score,
            "tier": "excellent" if score >= 750 else "good" if score >= 670 else "fair" if score >= 580 else "poor",
            "qualifies_minimum": score >= 580
        },
        "current_step": "income_verification"
    }

def income_verification_node(state: LoanProcessingState) -> dict:
    """Verify income from tax records."""
    
    print(f"[INCOME] Verifying income for {state['applicant_name']}")
    
    return {
        "income_result": {
            "verified": True,
            "annual_income": state["annual_income"],
            "income_type": "W2_employment"
        },
        "current_step": "employment_check"
    }

def employment_check_node(state: LoanProcessingState) -> dict:
    """Verify employment status."""
    
    print(f"[EMPLOYMENT] Verifying employment for {state['applicant_name']}")
    
    return {
        "employment_result": {
            "employed": True,
            "tenure_months": 28,
            "employment_type": "full_time"
        },
        "current_step": "dti_calculation"
    }

def dti_calculation_node(state: LoanProcessingState) -> dict:
    """Calculate debt-to-income ratio."""
    
    monthly_income = state["annual_income"] / 12
    proposed_payment = state["loan_amount"] / 120  # Rough 10yr estimate
    total_debt = state["monthly_debt"] + proposed_payment
    dti = total_debt / monthly_income
    
    print(f"[DTI] Ratio: {dti:.1%} (qualifies: {dti <= 0.43})")
    
    return {
        "dti_result": {
            "dti_ratio": round(dti, 3),
            "qualifies": dti <= 0.43,
            "proposed_payment": round(proposed_payment, 2)
        },
        "current_step": "risk_assessment"
    }

def risk_assessment_node(state: LoanProcessingState) -> dict:
    """Perform comprehensive risk assessment."""
    
    credit_score = state.get("credit_result", {}).get("score", 0) or 0
    dti = state.get("dti_result", {}).get("dti_ratio", 1.0) or 1.0
    
    risk_score = 0
    if credit_score >= 750: risk_score += 1
    elif credit_score < 620: risk_score += 4
    else: risk_score += 2
    
    if dti <= 0.28: risk_score += 1
    elif dti > 0.43: risk_score += 4
    else: risk_score += 2
    
    tier = "low" if risk_score <= 2 else "moderate" if risk_score <= 5 else "high"
    
    print(f"[RISK] Tier: {tier} (score: {risk_score})")
    
    return {
        "risk_result": {
            "risk_score": risk_score,
            "risk_tier": tier,
            "auto_approval_eligible": tier in ["low", "moderate"]
        },
        "current_step": "decision"
    }

def decision_node(state: LoanProcessingState) -> dict:
    """Make final underwriting decision."""
    
    credit = state.get("credit_result", {})
    dti = state.get("dti_result", {})
    employment = state.get("employment_result", {})
    risk = state.get("risk_result", {})
    
    credit_score = credit.get("score", 0) or 0
    dti_ratio = dti.get("dti_ratio", 1.0) or 1.0
    employed = employment.get("employed", False)
    
    # Decision logic
    if credit_score < 580 or dti_ratio > 0.43 or not employed:
        reasons = []
        if credit_score < 580: reasons.append(f"credit score {credit_score} < 580")
        if dti_ratio > 0.43: reasons.append(f"DTI {dti_ratio:.1%} > 43%")
        if not employed: reasons.append("employment not verified")
        
        decision = "denied"
        reasoning = f"Denied: {', '.join(reasons)}"
        offer = {}
    
    elif credit_score < 620 or dti_ratio > 0.40:
        decision = "manual_review"
        reasoning = "Borderline metrics require human underwriter review"
        offer = {}
    
    else:
        decision = "approved"
        base_rate = 0.065
        if credit_score >= 750: base_rate -= 0.01
        elif credit_score < 700: base_rate += 0.01
        
        rate = base_rate
        monthly_payment = state["loan_amount"] * (rate/12) / (1-(1+rate/12)**-120)
        
        offer = {"rate": round(rate*100, 2), "term_months": 120, "monthly_payment": round(monthly_payment, 2)}
        reasoning = f"Approved: Credit {credit_score}, DTI {dti_ratio:.1%}, employment verified"
    
    print(f"[DECISION] {decision.upper()}: {reasoning}")
    
    return {
        "final_decision": decision,
        "reasoning": reasoning,
        "loan_offer": offer,
        "decision_factors": {
            "credit_score": credit_score,
            "dti_ratio": dti_ratio,
            "employed": employed,
            "risk_tier": risk.get("risk_tier", "unknown")
        },
        "current_step": "complete"
    }

# ============================================================
# ROUTING FUNCTIONS (Conditional edges)
# ============================================================

def route_after_intake(state: LoanProcessingState) -> str:
    """Route after intake validation."""
    intake = state.get("intake_result", {})
    if not intake.get("valid", True):
        return "denied_early"  # Skip processing, go to denial
    return "credit_check"

def route_after_credit(state: LoanProcessingState) -> str:
    """Route after credit check — early denial on very low scores."""
    credit = state.get("credit_result", {})
    if credit.get("score", 0) < 500:
        return "decision"  # Jump to decision (will deny)
    return "income_verification"

# ============================================================
# GRAPH ASSEMBLY
# ============================================================

def build_loan_processing_graph() -> StateGraph:
    """Build the LangGraph state machine for loan processing."""
    
    workflow = StateGraph(LoanProcessingState)
    
    # Add nodes
    workflow.add_node("intake", intake_node)
    workflow.add_node("credit_check", credit_check_node)
    workflow.add_node("income_verification", income_verification_node)
    workflow.add_node("employment_check", employment_check_node)
    workflow.add_node("dti_calculation", dti_calculation_node)
    workflow.add_node("risk_assessment", risk_assessment_node)
    workflow.add_node("decision", decision_node)
    
    # Set entry point
    workflow.set_entry_point("intake")
    
    # Add conditional routing
    workflow.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "credit_check": "credit_check",
            "denied_early": "decision"  # Short-circuit to decision
        }
    )
    
    workflow.add_conditional_edges(
        "credit_check",
        route_after_credit,
        {
            "income_verification": "income_verification",
            "decision": "decision"  # Early decision on very low credit
        }
    )
    
    # Sequential edges for the happy path
    workflow.add_edge("income_verification", "employment_check")
    workflow.add_edge("employment_check", "dti_calculation")
    workflow.add_edge("dti_calculation", "risk_assessment")
    workflow.add_edge("risk_assessment", "decision")
    workflow.add_edge("decision", END)
    
    return workflow.compile()

# ============================================================
# MAIN
# ============================================================

def process_loan_with_langgraph(application: dict) -> LoanProcessingState:
    """Process a loan application using LangGraph."""
    
    graph = build_loan_processing_graph()
    
    initial_state = LoanProcessingState(
        application_id=application["application_id"],
        applicant_name=application["applicant_name"],
        loan_amount=application["loan_amount"],
        loan_purpose=application.get("loan_purpose", ""),
        annual_income=application["annual_income"],
        monthly_debt=application["monthly_debt"],
        intake_result=None,
        credit_result=None,
        income_result=None,
        employment_result=None,
        dti_result=None,
        risk_result=None,
        final_decision=None,
        decision_factors=None,
        loan_offer=None,
        reasoning=None,
        current_step="intake",
        errors=[],
        messages=[]
    )
    
    print(f"\n{'='*60}")
    print(f"LangGraph Loan Processing — Application {application['application_id']}")
    print(f"{'='*60}\n")
    
    final_state = graph.invoke(initial_state)
    
    print(f"\n{'='*60}")
    print(f"DECISION: {final_state['final_decision'].upper()}")
    print(f"REASONING: {final_state['reasoning']}")
    if final_state.get("loan_offer"):
        print(f"OFFER: {final_state['loan_offer']}")
    print(f"{'='*60}")
    
    return final_state

if __name__ == "__main__":
    result = process_loan_with_langgraph({
        "application_id": "APP-2024-LG-001",
        "applicant_name": "Carlos Mendez",
        "loan_amount": 120_000,
        "loan_purpose": "debt_consolidation",
        "annual_income": 105_000,
        "monthly_debt": 2_100
    })
```

---

## ⚖️ CrewAI vs LangGraph: When to Choose Which

### Choose CrewAI when:
- ✅ Your workflow naturally maps to a team of specialists
- ✅ You want to prototype quickly with minimal boilerplate
- ✅ Your process is sequential (or simple hierarchical)
- ✅ You want the framework to handle agent communication
- ✅ Stakeholders need to understand the system intuitively

### Choose LangGraph when:
- ✅ You need precise control over state transitions
- ✅ Your workflow has complex conditional branching
- ✅ You need cyclical workflows (agent loops, retries)
- ✅ You need fine-grained observability and debugging
- ✅ You're building for production with custom failover logic
- ✅ You need to integrate with LangSmith for tracing

---

## 🔗 Full Code Files

- [crewai_loan.py](../code-examples/ch15-frameworks/crewai_loan.py) — Complete CrewAI implementation
- [langgraph_loan.py](../code-examples/ch15-frameworks/langgraph_loan.py) — Complete LangGraph implementation
- [comparison.md](../code-examples/ch15-frameworks/comparison.md) — Side-by-side framework comparison

---

*← [Chapter 14](ch14-multi-agent-loan.md) | [Back to Overview](../README.md) | [Chapter 16 →](ch16-conclusion.md)*
