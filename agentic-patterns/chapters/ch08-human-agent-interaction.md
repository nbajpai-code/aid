# Chapter 8: Human-Agent Interaction Patterns

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

The most powerful agentic systems aren't fully autonomous — they're designed with **deliberate human touchpoints** at the right moments. This chapter covers the patterns for designing effective collaboration between humans and AI agents: when to interrupt, how to escalate, and how to build trust through transparency.

---

## 🤝 The Human-in-the-Loop Spectrum

```
FULLY AUTONOMOUS ←─────────────────────────────────→ FULLY MANUAL
                                                      
[Agent Decides]  [Approve  [Review   [Human    [Human
[No Human]       High-Risk] Outputs]  Guides]   Does It]
                                       
    ✅ Speed      ✅ Control  ✅ Quality  ✅ Safety  ✅ Full control
    ❌ Risk       ❌ Speed    ❌ Latency  ❌ Scale   ❌ No scale
```

The goal is to find the **right point on this spectrum** for each decision type in your system.

---

## 🚦 Pattern 1: Human-in-the-Loop (HITL)

### When to Require Human Approval

```python
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Callable
import time

class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"
    MODIFIED = "modified"

@dataclass
class ApprovalRequest:
    request_id: str
    action: dict
    agent_name: str
    reasoning: str
    risk_level: str          # "low", "medium", "high", "critical"
    timeout_seconds: float
    context: dict
    status: ApprovalStatus = ApprovalStatus.PENDING
    reviewer_id: Optional[str] = None
    reviewer_notes: Optional[str] = None
    modified_action: Optional[dict] = None

class HITLGate:
    """
    Human-in-the-Loop approval gate for high-risk agent actions.
    Blocks agent execution until human decision is received.
    """
    
    # Risk thresholds that trigger human review
    RISK_RULES = {
        "loan_amount_usd": {"threshold": 100_000, "level": "high"},
        "delete_operation": {"always": True, "level": "critical"},
        "external_api_write": {"always": True, "level": "medium"},
        "pii_access": {"always": True, "level": "medium"},
        "financial_transaction": {"threshold": 10_000, "level": "high"},
    }
    
    def __init__(self, notification_service, review_queue):
        self.notification = notification_service
        self.queue = review_queue
        self.pending_requests: dict[str, ApprovalRequest] = {}
    
    def assess_risk(self, action: dict) -> str:
        """Determine risk level of a proposed agent action."""
        risk_level = "low"
        
        for key, rule in self.RISK_RULES.items():
            if key in action:
                if rule.get("always", False):
                    risk_level = rule["level"]
                elif action[key] > rule.get("threshold", float("inf")):
                    risk_level = rule["level"]
        
        return risk_level
    
    def request_approval(
        self,
        action: dict,
        agent_name: str,
        reasoning: str,
        context: dict,
        timeout_seconds: float = 300.0  # 5 minute default
    ) -> ApprovalRequest:
        """
        Submit an action for human review.
        Blocks until approved/rejected or timeout.
        """
        import uuid
        risk = self.assess_risk(action)
        
        # Low risk — auto-approve
        if risk == "low":
            return ApprovalRequest(
                request_id=str(uuid.uuid4()),
                action=action,
                agent_name=agent_name,
                reasoning=reasoning,
                risk_level=risk,
                timeout_seconds=0,
                context=context,
                status=ApprovalStatus.APPROVED
            )
        
        # Higher risk — require human
        request = ApprovalRequest(
            request_id=str(uuid.uuid4()),
            action=action,
            agent_name=agent_name,
            reasoning=reasoning,
            risk_level=risk,
            timeout_seconds=timeout_seconds,
            context=context
        )
        
        self.pending_requests[request.request_id] = request
        
        # Notify reviewer
        self.notification.send(
            subject=f"[{risk.upper()} RISK] Agent Action Requires Approval",
            body=self._format_approval_email(request),
            approval_url=f"/review/{request.request_id}"
        )
        
        print(f"[HITL] Awaiting human approval for request {request.request_id}")
        
        # Poll for decision (in production, use webhooks or queues)
        start = time.time()
        while time.time() - start < timeout_seconds:
            current = self.pending_requests[request.request_id]
            if current.status != ApprovalStatus.PENDING:
                return current
            time.sleep(2)
        
        # Timeout — default to safe action
        request.status = ApprovalStatus.TIMED_OUT
        print(f"[HITL] Approval timed out for {request.request_id}. Taking safe default.")
        return request
    
    def record_decision(self, request_id: str, decision: ApprovalStatus, 
                        reviewer_id: str, notes: str = "", modified_action: dict = None):
        """Record a human reviewer's decision."""
        if request_id in self.pending_requests:
            req = self.pending_requests[request_id]
            req.status = decision
            req.reviewer_id = reviewer_id
            req.reviewer_notes = notes
            req.modified_action = modified_action
    
    def _format_approval_email(self, req: ApprovalRequest) -> str:
        return f"""
Agent: {req.agent_name}
Risk Level: {req.risk_level.upper()}
Proposed Action: {req.action}
Reasoning: {req.reasoning}
Context: {req.context}

Please review and approve/reject at: /review/{req.request_id}
This request will timeout in {req.timeout_seconds/60:.0f} minutes.
        """.strip()
```

---

## 📢 Pattern 2: Escalation Chain

### Concept
When an agent can't handle a situation, it **escalates through a defined chain** of increasingly senior human reviewers.

```
Agent can't decide
        ↓
  Level 1: Loan Officer (< 5 min SLA)
        ↓ (if no response)
  Level 2: Senior Underwriter (< 15 min SLA)
        ↓ (if no response)
  Level 3: VP of Lending (< 1 hour SLA)
        ↓ (if no response)
  Level 4: Auto-escalate to critical queue + alert management
```

```python
from dataclasses import dataclass
from typing import list

@dataclass
class EscalationLevel:
    level: int
    title: str
    contact_ids: list[str]   # IDs of people at this level
    sla_minutes: int          # Expected response time
    notification_method: str  # "email", "sms", "slack", "pager"

class EscalationChain:
    """
    Manages escalation through a hierarchy of human reviewers.
    Automatically escalates if SLA is not met.
    """
    
    def __init__(self, levels: list[EscalationLevel], notification_service):
        self.levels = sorted(levels, key=lambda l: l.level)
        self.notification = notification_service
        self.active_escalations: dict = {}
    
    def escalate(self, issue_id: str, issue: dict, urgency: str = "normal"):
        """Begin escalation process for an issue."""
        
        current_level_idx = 0
        
        while current_level_idx < len(self.levels):
            level = self.levels[current_level_idx]
            
            print(f"[Escalation] Notifying Level {level.level}: {level.title}")
            
            # Notify all contacts at this level
            for contact in level.contact_ids:
                self.notification.send(
                    recipient=contact,
                    method=level.notification_method,
                    subject=f"[ESCALATION L{level.level}] {issue.get('title', 'Agent Issue')}",
                    body=self._format_escalation_message(issue, level),
                    issue_id=issue_id
                )
            
            # Wait for response (SLA check)
            resolved = self._wait_for_resolution(
                issue_id=issue_id,
                timeout_minutes=level.sla_minutes
            )
            
            if resolved:
                return self._get_resolution(issue_id)
            
            # SLA missed — escalate to next level
            current_level_idx += 1
            print(f"[Escalation] SLA missed at Level {level.level}. Escalating...")
        
        # All levels exhausted — critical alert
        return self._handle_max_escalation(issue_id, issue)
    
    def _wait_for_resolution(self, issue_id: str, timeout_minutes: int) -> bool:
        """Poll for resolution. Returns True if resolved within timeout."""
        deadline = time.time() + (timeout_minutes * 60)
        while time.time() < deadline:
            if self.active_escalations.get(issue_id, {}).get("resolved", False):
                return True
            time.sleep(10)
        return False
    
    def resolve(self, issue_id: str, resolver_id: str, resolution: dict):
        """Mark an escalation as resolved."""
        self.active_escalations[issue_id] = {
            "resolved": True,
            "resolver": resolver_id,
            "resolution": resolution,
            "timestamp": datetime.now().isoformat()
        }
    
    def _format_escalation_message(self, issue: dict, level: EscalationLevel) -> str:
        return f"""
ESCALATION LEVEL {level.level} — {level.title}
Issue: {issue.get('description', 'Unknown')}
Agent: {issue.get('agent_name', 'Unknown')}
Action attempted: {issue.get('action', {})}
Reason for escalation: {issue.get('reason', 'Agent confidence too low')}

SLA: Please respond within {level.sla_minutes} minutes.
        """.strip()
    
    def _handle_max_escalation(self, issue_id: str, issue: dict):
        """Fallback when all escalation levels are exhausted."""
        print(f"[CRITICAL] All escalation levels exhausted for {issue_id}")
        # In production: page on-call team, create incident ticket
        return {"status": "critical", "action": "manual_intervention_required"}
```

---

## 💬 Pattern 3: Feedback Loop

### Concept
After agent actions are completed, humans provide feedback that **continuously improves** agent behavior.

```python
from enum import Enum

class FeedbackType(Enum):
    CORRECT = "correct"
    WRONG_DECISION = "wrong_decision"
    WRONG_TOOL = "wrong_tool"
    UNNECESSARY_ESCALATION = "unnecessary_escalation"
    MISSING_ESCALATION = "missing_escalation"
    TOO_SLOW = "too_slow"
    TOO_CAUTIOUS = "too_cautious"

@dataclass
class AgentFeedback:
    session_id: str
    action_id: str
    feedback_type: FeedbackType
    reviewer_id: str
    correct_action: Optional[dict]   # What should have happened
    notes: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class FeedbackCollector:
    """
    Collects human feedback on agent decisions for continuous improvement.
    Feeds into fine-tuning datasets and threshold adjustments.
    """
    
    def __init__(self, storage):
        self.storage = storage
        self.feedback_buffer: list[AgentFeedback] = []
    
    def record(self, feedback: AgentFeedback):
        self.feedback_buffer.append(feedback)
        self.storage.save(feedback)
        self._analyze_patterns()
    
    def _analyze_patterns(self):
        """Detect systematic issues from feedback trends."""
        if len(self.feedback_buffer) < 20:
            return
        
        # Count error types
        from collections import Counter
        error_counts = Counter(
            f.feedback_type for f in self.feedback_buffer[-100:]
            if f.feedback_type != FeedbackType.CORRECT
        )
        
        # Alert on systematic issues
        for error_type, count in error_counts.most_common(3):
            if count > 10:
                print(f"[FeedbackAlert] Systematic issue: {error_type.value} "
                      f"occurred {count} times in last 100 decisions. "
                      f"Consider retraining or adjusting thresholds.")
    
    def export_training_data(self) -> list[dict]:
        """
        Export feedback as training data for fine-tuning.
        Pairs original decisions with corrected decisions.
        """
        training_examples = []
        
        for feedback in self.feedback_buffer:
            if feedback.feedback_type != FeedbackType.CORRECT:
                if feedback.correct_action:
                    training_examples.append({
                        "session_id": feedback.session_id,
                        "original_action": "...",  # fetch from audit trail
                        "correct_action": feedback.correct_action,
                        "feedback_type": feedback.feedback_type.value,
                        "notes": feedback.notes
                    })
        
        return training_examples
```

---

## 🎯 Deciding When to Involve Humans

```python
def should_involve_human(decision_context: dict) -> tuple[bool, str]:
    """
    Rule-based framework for determining when human oversight is needed.
    Returns (require_human: bool, reason: str)
    """
    
    # Always require human for irreversible high-value actions
    if decision_context.get("irreversible") and decision_context.get("value_usd", 0) > 50_000:
        return True, "High-value irreversible action"
    
    # Require human when agent confidence is low
    if decision_context.get("agent_confidence", 1.0) < 0.7:
        return True, f"Low confidence: {decision_context['agent_confidence']:.0%}"
    
    # Require human for novel/edge cases
    if decision_context.get("is_edge_case", False):
        return True, "Novel scenario outside training distribution"
    
    # Require human when regulatory compliance requires it
    if decision_context.get("regulatory_required_review", False):
        return True, "Regulatory requirement"
    
    # Require human for first few executions of new agent versions
    if decision_context.get("agent_version_executions", 1000) < 100:
        return True, "New agent version — elevated monitoring period"
    
    return False, "Within autonomous operation parameters"
```

---

## 📚 Key Takeaways

> [!NOTE]
> **Autonomy is earned, not assumed.** New agents should start with high human oversight and gradually earn autonomy as their reliability is demonstrated. Never deploy a fully autonomous agent on day one.

1. ✅ **HITL Pattern**: Define explicit approval gates for high-risk actions based on risk thresholds
2. ✅ **Escalation Chain**: Build tiered human review with SLAs — never leave an agent stuck waiting indefinitely
3. ✅ **Feedback Loop**: Collect structured feedback to continuously improve agent decisions
4. ✅ Start agents at **higher human oversight** and reduce it as reliability metrics improve
5. ✅ Always define **timeout behavior** — what does the agent do when humans don't respond?

---

*← [Chapter 7](ch07-robustness-fault-tolerance.md) | [Back to Overview](../README.md) | [Chapter 9 →](ch09-agent-level-patterns.md)*
