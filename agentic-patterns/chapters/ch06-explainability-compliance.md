# Chapter 6: Explainability and Compliance Agentic Patterns

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

When agents make decisions that affect people — approving loans, diagnosing health issues, determining credit limits — **explainability and compliance are non-negotiable**. This chapter covers the architectural patterns that ensure agentic AI systems can justify their decisions, maintain audit trails, enforce policies, and meet regulatory requirements (GDPR, HIPAA, SOX, EU AI Act).

---

## ⚖️ The Compliance Challenge for Agentic AI

Traditional ML models output a score. Agents output **actions** — and those actions have real consequences.

| Challenge | Traditional ML | Agentic AI |
|-----------|---------------|------------|
| **Decision traceability** | Feature importance | Multi-step reasoning chain |
| **Audit trail** | Model version + input/output | Full agent conversation history + tool calls |
| **Policy enforcement** | Pre/post-processing filters | Inline policy checks at each reasoning step |
| **Human oversight** | Final output review | In-the-loop approval checkpoints |
| **Data governance** | Training data lineage | Runtime data access logging |

---

## 📋 Pattern 1: Audit Trail Pattern

### Problem
Agents execute multi-step reasoning with tool calls. Without structured logging, it's impossible to reconstruct *why* an agent made a decision.

### Solution: Structured Decision Log

```python
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Any
import json
import uuid

@dataclass
class AgentAction:
    """Records a single agent action with full context."""
    action_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    agent_name: str = ""
    session_id: str = ""
    action_type: str = ""          # "llm_call", "tool_call", "decision", "escalation"
    input_data: dict = field(default_factory=dict)
    output_data: dict = field(default_factory=dict)
    reasoning: str = ""             # LLM's stated reasoning
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    tool_result: Optional[Any] = None
    confidence: float = 0.0
    policy_checks: list[str] = field(default_factory=list)
    human_reviewed: bool = False
    reviewer_id: Optional[str] = None
    
    def to_audit_record(self) -> dict:
        """Convert to immutable audit record format."""
        return {
            **asdict(self),
            "_audit_hash": self._compute_hash(),
            "_schema_version": "1.0"
        }
    
    def _compute_hash(self) -> str:
        """Tamper-evident hash of the record."""
        import hashlib
        content = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()

class AuditTrailManager:
    """
    Manages the complete audit trail for agent sessions.
    Implements append-only logging with tamper detection.
    """
    
    def __init__(self, storage_backend):
        self.storage = storage_backend  # Could be DB, S3, or append-only log
        self._session_cache: list[AgentAction] = []
    
    def log_action(self, action: AgentAction):
        """Record an agent action to the audit trail."""
        record = action.to_audit_record()
        self._session_cache.append(action)
        self.storage.append(record)  # Append-only - never update/delete
        
        print(f"[AUDIT] {action.timestamp} | {action.agent_name} | {action.action_type}")
    
    def get_session_trace(self, session_id: str) -> list[dict]:
        """Retrieve full decision trace for a session."""
        return [a.to_audit_record() for a in self._session_cache 
                if a.session_id == session_id]
    
    def generate_explainability_report(self, session_id: str) -> str:
        """
        Generate a human-readable explanation of the agent's decision.
        """
        trace = self.get_session_trace(session_id)
        
        report_lines = [
            f"# Decision Explanation Report",
            f"Session ID: {session_id}",
            f"Generated: {datetime.utcnow().isoformat()}",
            "",
            "## Decision Timeline",
        ]
        
        for i, action in enumerate(trace):
            report_lines.append(
                f"\n### Step {i+1}: {action['action_type'].upper()}"
            )
            if action.get("reasoning"):
                report_lines.append(f"**Reasoning**: {action['reasoning']}")
            if action.get("tool_name"):
                report_lines.append(f"**Tool Used**: {action['tool_name']}")
                report_lines.append(f"**Tool Result**: {action.get('tool_result')}")
            if action.get("output_data"):
                report_lines.append(f"**Output**: {action['output_data']}")
        
        return "\n".join(report_lines)
```

---

## 🛡️ Pattern 2: Policy Guard Pattern

### Problem
Agents may attempt to take actions that violate business rules, legal constraints, or ethical guidelines.

### Solution: Inline Policy Enforcement

```python
from abc import ABC, abstractmethod
from enum import Enum

class PolicyDecision(Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_REVIEW = "require_human_review"
    MODIFY = "modify"  # Allow but with modifications

@dataclass
class PolicyResult:
    decision: PolicyDecision
    policy_name: str
    reason: str
    modified_action: Optional[dict] = None

class PolicyRule(ABC):
    """Base class for all policy rules."""
    
    @property
    @abstractmethod
    def name(self) -> str: ...
    
    @abstractmethod
    def evaluate(self, action: dict, context: dict) -> PolicyResult: ...

class LoanAmountPolicy(PolicyRule):
    """Enforce loan amount limits based on credit score."""
    
    @property
    def name(self) -> str:
        return "loan_amount_limit"
    
    def evaluate(self, action: dict, context: dict) -> PolicyResult:
        loan_amount = action.get("loan_amount", 0)
        credit_score = context.get("credit_score", 0)
        
        # Business rule: Max $100K auto-approval, >$100K requires human
        if loan_amount > 500_000:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                policy_name=self.name,
                reason=f"Loan amount ${loan_amount:,.0f} exceeds maximum allowed ($500,000)"
            )
        
        if loan_amount > 100_000 and credit_score < 750:
            return PolicyResult(
                decision=PolicyDecision.REQUIRE_REVIEW,
                policy_name=self.name,
                reason=f"Loan ${loan_amount:,.0f} with credit score {credit_score} requires underwriter review"
            )
        
        return PolicyResult(
            decision=PolicyDecision.ALLOW,
            policy_name=self.name,
            reason="Within auto-approval parameters"
        )

class DataPrivacyPolicy(PolicyRule):
    """Ensure PII is not logged or exposed inappropriately."""
    
    PII_FIELDS = {"ssn", "password", "credit_card", "bank_account", "date_of_birth"}
    
    @property
    def name(self) -> str:
        return "data_privacy"
    
    def evaluate(self, action: dict, context: dict) -> PolicyResult:
        # Check if action would expose PII
        action_str = json.dumps(action).lower()
        exposed_fields = [f for f in self.PII_FIELDS if f in action_str]
        
        if exposed_fields:
            # Modify action to redact PII instead of denying
            modified = action.copy()
            for field in exposed_fields:
                if field in modified:
                    modified[field] = "***REDACTED***"
            
            return PolicyResult(
                decision=PolicyDecision.MODIFY,
                policy_name=self.name,
                reason=f"PII fields {exposed_fields} will be redacted",
                modified_action=modified
            )
        
        return PolicyResult(
            decision=PolicyDecision.ALLOW,
            policy_name=self.name,
            reason="No PII exposure detected"
        )

class PolicyGuard:
    """
    Evaluates all registered policies before allowing agent actions.
    Implements fail-safe: any DENY blocks the action.
    """
    
    def __init__(self, audit_manager: AuditTrailManager):
        self.policies: list[PolicyRule] = []
        self.audit = audit_manager
    
    def register_policy(self, policy: PolicyRule):
        self.policies.append(policy)
    
    def evaluate(self, action: dict, context: dict, session_id: str) -> tuple[bool, dict, list[PolicyResult]]:
        """
        Evaluate action against all policies.
        Returns: (is_allowed, final_action, policy_results)
        """
        results = []
        current_action = action.copy()
        
        for policy in self.policies:
            result = policy.evaluate(current_action, context)
            results.append(result)
            
            if result.decision == PolicyDecision.DENY:
                # Log the denial
                self.audit.log_action(AgentAction(
                    action_type="policy_denial",
                    session_id=session_id,
                    reasoning=result.reason,
                    policy_checks=[p.name for p in self.policies]
                ))
                return False, current_action, results
            
            if result.decision == PolicyDecision.MODIFY and result.modified_action:
                current_action = result.modified_action
            
            if result.decision == PolicyDecision.REQUIRE_REVIEW:
                self.audit.log_action(AgentAction(
                    action_type="escalation",
                    session_id=session_id,
                    reasoning=f"Policy {result.policy_name}: {result.reason}"
                ))
                # Return special signal for human review
                return None, current_action, results  # None = escalate
        
        return True, current_action, results
```

---

## 📊 Pattern 3: Explainability-by-Design

### Structured Reasoning Chains

```python
class ExplainableAgent:
    """
    Agent that always produces structured, explainable reasoning.
    Implements Chain-of-Thought with explicit decision logging.
    """
    
    REASONING_PROMPT = """Before taking any action, you must:
1. STATE your understanding of the task
2. LIST the relevant facts and data you have
3. IDENTIFY which policy rules apply
4. EXPLAIN your reasoning step by step
5. STATE your confidence level (HIGH/MEDIUM/LOW) and why
6. DECLARE the action you will take

Format your response as:
UNDERSTANDING: ...
RELEVANT_FACTS: ...
APPLICABLE_POLICIES: ...
REASONING: ...
CONFIDENCE: [HIGH/MEDIUM/LOW] because ...
ACTION: ...
"""
    
    def __init__(self, llm_client, audit_manager: AuditTrailManager):
        self.llm = llm_client
        self.audit = audit_manager
    
    def decide(self, task: str, context: dict, session_id: str) -> dict:
        """Make a decision with full explainability."""
        
        # Force structured reasoning
        messages = [
            {"role": "system", "content": self.REASONING_PROMPT},
            {"role": "user", "content": f"Task: {task}\nContext: {json.dumps(context)}"}
        ]
        
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=messages
        )
        
        content = response.choices[0].message.content
        parsed = self._parse_reasoning(content)
        
        # Log with full reasoning
        self.audit.log_action(AgentAction(
            action_type="decision",
            session_id=session_id,
            agent_name="ExplainableAgent",
            input_data={"task": task, "context": context},
            output_data={"action": parsed.get("ACTION")},
            reasoning=parsed.get("REASONING", ""),
            confidence={"HIGH": 0.9, "MEDIUM": 0.65, "LOW": 0.3}.get(
                parsed.get("CONFIDENCE_LEVEL", "MEDIUM"), 0.65
            )
        ))
        
        return parsed
    
    def _parse_reasoning(self, content: str) -> dict:
        """Parse structured reasoning response into components."""
        sections = {}
        current_section = None
        
        for line in content.split("\n"):
            for key in ["UNDERSTANDING", "RELEVANT_FACTS", "APPLICABLE_POLICIES", 
                       "REASONING", "CONFIDENCE", "ACTION"]:
                if line.startswith(f"{key}:"):
                    current_section = key
                    sections[key] = line[len(key)+1:].strip()
                    break
            else:
                if current_section and line.strip():
                    sections[current_section] += " " + line.strip()
        
        # Extract confidence level
        conf_text = sections.get("CONFIDENCE", "")
        for level in ["HIGH", "MEDIUM", "LOW"]:
            if level in conf_text:
                sections["CONFIDENCE_LEVEL"] = level
                break
        
        return sections
```

---

## 🌍 Regulatory Compliance Matrix

| Regulation | Key Requirements | Agent Pattern |
|-----------|-----------------|---------------|
| **GDPR (EU)** | Right to explanation, data minimization, consent | Audit Trail + Data Privacy Policy |
| **EU AI Act** | High-risk AI transparency, human oversight | Policy Guard + HITL |
| **HIPAA (US)** | PHI protection, access logging | Audit Trail + Encryption |
| **SOX** | Financial decision trails, approval controls | Audit Trail + Approval Gate |
| **FCRA (US)** | Credit decision explanations | Explainability-by-Design |
| **Basel III** | Risk model transparency | Structured Reasoning Chain |

---

## 📚 Key Takeaways

> [!CAUTION]
> **Compliance cannot be bolted on after the fact.** It must be designed into the agent architecture from day one. Retrofitting audit trails and policy guards into an existing agent system is exponentially harder than building them in from the start.

1. ✅ **Audit Trail Pattern**: Every action, tool call, and decision must be logged immutably
2. ✅ **Policy Guard Pattern**: Inline policy enforcement prevents non-compliant agent actions
3. ✅ **Explainability-by-Design**: Force structured reasoning chains in system prompts
4. ✅ Map your domain's regulatory requirements to specific agent patterns
5. ✅ Build tamper-evident logs (hashed records) for high-stakes decisions

---

*← [Chapter 5](ch05-multi-agent-coordination.md) | [Back to Overview](../README.md) | [Chapter 7 →](ch07-robustness-fault-tolerance.md)*
