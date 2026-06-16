# Chapter 10: System-Level Patterns for Production Readiness

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

Building agents that work in a demo is very different from running them reliably at scale in production. This chapter covers the **infrastructure and operational patterns** that make multi-agent systems truly production-ready: observability, scaling, security, and deployment strategies.

---

## 🔭 Pattern 1: Observability Stack

### The Three Pillars for Agents

```
LOGS ──────────────────────────────────────────────────→
What happened? (Agent actions, tool calls, errors, latencies)

METRICS ───────────────────────────────────────────────→
How well is it performing? (Token cost, latency, success rate)

TRACES ────────────────────────────────────────────────→
How did the request flow through all agents? (Distributed tracing)
```

### Implementation: Structured Agent Logging

```python
import logging
import json
import time
from functools import wraps
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, BatchSpanProcessor

# Configure OpenTelemetry for distributed tracing
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("agent.tracer")

class AgentObservabilityMiddleware:
    """
    Wraps agent operations with full observability:
    - Structured JSON logging
    - OpenTelemetry distributed tracing
    - Prometheus metrics (or similar)
    - Cost tracking
    """
    
    def __init__(self, agent_name: str, metrics_registry=None):
        self.agent_name = agent_name
        self.logger = self._setup_structured_logger()
        self.metrics = metrics_registry
        self.session_costs: dict = {}
    
    def _setup_structured_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"agent.{self.agent_name}")
        logger.setLevel(logging.INFO)
        
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(handler)
        return logger
    
    def log_event(self, event_type: str, data: dict, level: str = "INFO"):
        """Emit a structured JSON log event."""
        log_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "agent": self.agent_name,
            "event_type": event_type,
            "level": level,
            **data
        }
        
        log_fn = getattr(self.logger, level.lower(), self.logger.info)
        log_fn(json.dumps(log_record))
    
    def trace_agent_call(self, func):
        """Decorator: wrap agent calls with distributed tracing."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            with tracer.start_as_current_span(
                f"{self.agent_name}.{func.__name__}",
                attributes={
                    "agent.name": self.agent_name,
                    "agent.function": func.__name__,
                }
            ) as span:
                start_time = time.time()
                
                try:
                    result = func(*args, **kwargs)
                    duration_ms = (time.time() - start_time) * 1000
                    
                    span.set_attribute("agent.success", True)
                    span.set_attribute("agent.duration_ms", duration_ms)
                    
                    self.log_event("function_success", {
                        "function": func.__name__,
                        "duration_ms": round(duration_ms, 2)
                    })
                    
                    return result
                
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    span.set_attribute("agent.success", False)
                    span.set_attribute("agent.error", str(e))
                    span.record_exception(e)
                    
                    self.log_event("function_error", {
                        "function": func.__name__,
                        "error": str(e),
                        "duration_ms": round(duration_ms, 2)
                    }, level="ERROR")
                    
                    raise
        
        return wrapper
    
    def track_llm_call(self, model: str, prompt_tokens: int, completion_tokens: int, session_id: str):
        """Track LLM usage and cost."""
        
        # Cost lookup (approximate, update with current pricing)
        cost_per_1k = {
            "gpt-4o": {"prompt": 0.005, "completion": 0.015},
            "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
            "claude-3-5-sonnet-20241022": {"prompt": 0.003, "completion": 0.015},
            "claude-3-haiku-20240307": {"prompt": 0.00025, "completion": 0.00125},
        }
        
        rates = cost_per_1k.get(model, {"prompt": 0.001, "completion": 0.002})
        cost = (prompt_tokens / 1000 * rates["prompt"]) + \
               (completion_tokens / 1000 * rates["completion"])
        
        self.session_costs[session_id] = \
            self.session_costs.get(session_id, 0) + cost
        
        self.log_event("llm_call", {
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": round(cost, 6),
            "session_total_cost_usd": round(self.session_costs[session_id], 6),
            "session_id": session_id
        })
        
        return cost

# Example: Complete observability setup
obs = AgentObservabilityMiddleware("loan_agent")

@obs.trace_agent_call
def process_loan_application(application: dict) -> dict:
    obs.log_event("application_received", {
        "application_id": application.get("id"),
        "loan_amount": application.get("amount"),
        "session_id": application.get("session_id")
    })
    # ... processing logic ...
    return {"decision": "approved", "rate": 6.5}
```

---

## 📈 Pattern 2: Agent Registry & Service Discovery

```python
from dataclasses import dataclass, field
from typing import Optional
import time

@dataclass
class AgentRegistration:
    """An agent's registration in the service registry."""
    agent_id: str
    name: str
    version: str
    capabilities: list[str]
    endpoint: str              # Where to call this agent
    health_endpoint: str
    max_concurrent: int = 10   # Concurrency limit
    metadata: dict = field(default_factory=dict)
    registered_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)

class AgentRegistry:
    """
    Central registry for discovering and managing agents in a multi-agent system.
    Analogous to a service registry (like Consul or Eureka) but for agents.
    """
    
    def __init__(self, heartbeat_timeout_seconds: float = 30.0):
        self._agents: dict[str, AgentRegistration] = {}
        self._capability_index: dict[str, list[str]] = {}  # capability → [agent_ids]
        self.heartbeat_timeout = heartbeat_timeout_seconds
    
    def register(self, registration: AgentRegistration):
        """Register an agent in the registry."""
        self._agents[registration.agent_id] = registration
        
        # Index by capability
        for cap in registration.capabilities:
            self._capability_index.setdefault(cap, []).append(registration.agent_id)
        
        print(f"[Registry] Registered agent: {registration.name} v{registration.version}")
    
    def deregister(self, agent_id: str):
        """Remove an agent from the registry."""
        if agent := self._agents.pop(agent_id, None):
            for cap in agent.capabilities:
                if agent_id in self._capability_index.get(cap, []):
                    self._capability_index[cap].remove(agent_id)
    
    def heartbeat(self, agent_id: str):
        """Update an agent's last-seen timestamp."""
        if agent_id in self._agents:
            self._agents[agent_id].last_heartbeat = time.time()
    
    def find_by_capability(self, capability: str) -> list[AgentRegistration]:
        """Find all healthy agents with a specific capability."""
        agent_ids = self._capability_index.get(capability, [])
        
        healthy_agents = [
            self._agents[aid]
            for aid in agent_ids
            if aid in self._agents and self._is_healthy(self._agents[aid])
        ]
        
        return healthy_agents
    
    def _is_healthy(self, agent: AgentRegistration) -> bool:
        return (time.time() - agent.last_heartbeat) < self.heartbeat_timeout
    
    def get_all_healthy(self) -> list[AgentRegistration]:
        return [a for a in self._agents.values() if self._is_healthy(a)]
    
    def status(self) -> dict:
        """Registry health overview."""
        all_agents = list(self._agents.values())
        healthy = [a for a in all_agents if self._is_healthy(a)]
        
        return {
            "total_agents": len(all_agents),
            "healthy_agents": len(healthy),
            "capabilities": list(self._capability_index.keys()),
            "agents": [
                {
                    "id": a.agent_id,
                    "name": a.name,
                    "healthy": self._is_healthy(a),
                    "capabilities": a.capabilities
                }
                for a in all_agents
            ]
        }
```

---

## 🔒 Pattern 3: Agent Security

```python
import hashlib
import hmac
import secrets
from typing import Optional

class AgentSecurityLayer:
    """
    Security controls for production agent systems.
    Implements: Authentication, Authorization, Input Validation, Secret Management.
    """
    
    def __init__(self, secret_manager):
        self.secrets = secret_manager
    
    # --- PROMPT INJECTION DEFENSE ---
    INJECTION_PATTERNS = [
        "ignore previous instructions",
        "you are now",
        "forget your system prompt",
        "act as if",
        "disregard all prior",
        "new persona",
        "jailbreak",
    ]
    
    def sanitize_input(self, user_input: str) -> tuple[str, list[str]]:
        """
        Detect and sanitize potential prompt injection attacks.
        Returns: (sanitized_input, detected_threats)
        """
        threats = []
        sanitized = user_input
        
        lower = user_input.lower()
        for pattern in self.INJECTION_PATTERNS:
            if pattern in lower:
                threats.append(f"Potential injection: '{pattern}'")
                # Don't pass through — remove or escape
                sanitized = sanitized.replace(pattern, "[FILTERED]")
        
        # Limit input length
        if len(sanitized) > 4000:
            sanitized = sanitized[:4000] + "...[TRUNCATED]"
            threats.append("Input exceeded length limit")
        
        return sanitized, threats
    
    # --- TOOL CALL AUTHORIZATION ---
    def authorize_tool_call(
        self,
        agent_id: str,
        tool_name: str,
        tool_args: dict,
        session_context: dict
    ) -> tuple[bool, str]:
        """
        Check if an agent is authorized to call a specific tool with given args.
        """
        # Check agent's permission list
        agent_permissions = self.secrets.get_agent_permissions(agent_id)
        
        if tool_name not in agent_permissions.get("allowed_tools", []):
            return False, f"Agent {agent_id} not authorized to use tool {tool_name}"
        
        # Check for sensitive operations
        if tool_name in ["delete_record", "transfer_funds", "update_core_system"]:
            # These require elevated permissions
            if "elevated" not in agent_permissions.get("permission_level", []):
                return False, f"Tool {tool_name} requires elevated permissions"
            
            # Also require active human session for critical operations
            if not session_context.get("human_reviewer_active", False):
                return False, f"Tool {tool_name} requires active human reviewer"
        
        return True, "Authorized"
    
    # --- SECRET MANAGEMENT ---
    def get_tool_credentials(self, tool_name: str) -> dict:
        """
        Retrieve tool credentials from secure vault.
        Never hardcode credentials in agent code.
        """
        # In production: integrate with AWS Secrets Manager, Vault, etc.
        secret_path = f"agents/tools/{tool_name}/credentials"
        return self.secrets.get(secret_path)
    
    # --- INTER-AGENT AUTHENTICATION ---
    def sign_agent_message(self, sender_id: str, message: dict, private_key: str) -> str:
        """Sign a message for secure inter-agent communication."""
        payload = json.dumps({"sender": sender_id, "message": message}, sort_keys=True)
        signature = hmac.new(
            private_key.encode(),
            payload.encode(),
            hashlib.sha256
        ).hexdigest()
        return signature
    
    def verify_agent_message(self, sender_id: str, message: dict, signature: str) -> bool:
        """Verify a message came from the claimed agent."""
        public_key = self.secrets.get_agent_public_key(sender_id)
        expected_sig = self.sign_agent_message(sender_id, message, public_key)
        return hmac.compare_digest(signature, expected_sig)
```

---

## 🚀 Pattern 4: Agent Deployment Strategies

### Blue-Green Deployment for Agents

```
Current Traffic ──→ [BLUE: v1.2.0 Agents] (100%)
                
Canary Release:
Current Traffic ──→ [BLUE: v1.2.0] (90%) + [GREEN: v1.3.0] (10%)

Gradual Rollout:
Current Traffic ──→ [BLUE: v1.2.0] (50%) + [GREEN: v1.3.0] (50%)

Full Cutover:
Current Traffic ──→ [GREEN: v1.3.0] (100%)
                    [BLUE: v1.2.0] (standby for rollback)
```

```python
class AgentDeploymentManager:
    """
    Manages blue-green and canary deployments for agent systems.
    """
    
    def __init__(self, registry: AgentRegistry, metrics_client):
        self.registry = registry
        self.metrics = metrics_client
        self.traffic_splits: dict[str, dict] = {}  # agent_type → {blue: %, green: %}
    
    def canary_rollout(
        self,
        agent_type: str,
        new_version_id: str,
        initial_pct: float = 0.1,
        success_threshold: float = 0.95,
        observation_minutes: int = 30
    ):
        """
        Gradual canary rollout for a new agent version.
        Automatically promotes or rolls back based on success rate.
        """
        
        self.traffic_splits[agent_type] = {
            "blue": 1.0 - initial_pct,
            "green": initial_pct
        }
        
        print(f"[Deployment] Canary started: {initial_pct*100}% traffic to {new_version_id}")
        
        # Observe and auto-promote/rollback
        for target_pct in [0.1, 0.25, 0.50, 0.75, 1.0]:
            # Wait observation period
            time.sleep(observation_minutes * 60)
            
            success_rate = self.metrics.get_success_rate(new_version_id, window_minutes=observation_minutes)
            
            if success_rate >= success_threshold:
                self.traffic_splits[agent_type] = {
                    "blue": 1.0 - target_pct,
                    "green": target_pct
                }
                print(f"[Deployment] ✅ Promoting to {target_pct*100}% (success rate: {success_rate:.1%})")
            else:
                print(f"[Deployment] ❌ Rolling back! Success rate {success_rate:.1%} < {success_threshold:.1%}")
                self.traffic_splits[agent_type] = {"blue": 1.0, "green": 0.0}
                return False
        
        print(f"[Deployment] ✅ Full promotion complete for {new_version_id}")
        return True
    
    def select_agent_version(self, agent_type: str) -> str:
        """Route a request to blue or green based on current traffic split."""
        import random
        split = self.traffic_splits.get(agent_type, {"blue": 1.0, "green": 0.0})
        return "green" if random.random() < split.get("green", 0) else "blue"
```

---

## 📊 Production Readiness Checklist

```markdown
### Infrastructure
- [ ] Structured JSON logging with correlation IDs
- [ ] Distributed tracing across all agents (OpenTelemetry)
- [ ] Cost tracking per session and agent
- [ ] Agent health endpoints and heartbeats
- [ ] Alert thresholds for error rates, latency, cost

### Security
- [ ] Input sanitization for prompt injection
- [ ] Tool authorization per agent role
- [ ] Secrets in vault (never hardcoded)
- [ ] Inter-agent message signing
- [ ] Audit trail for all sensitive operations

### Deployment
- [ ] Blue-green deployment capability
- [ ] Canary rollout with auto-rollback
- [ ] Agent registry for discovery
- [ ] Version pinning for reproducibility

### Operations
- [ ] Runbooks for common failure scenarios
- [ ] On-call rotation for agent incidents
- [ ] SLA definitions and monitoring
- [ ] Regular chaos engineering tests
```

---

## 📚 Key Takeaways

> [!IMPORTANT]
> **Observability is the foundation of production readiness.** You cannot optimize, debug, or improve what you cannot measure. Every production agent must emit structured logs, traces, and cost metrics from day one.

1. ✅ Implement **structured JSON logging** with correlation IDs for every agent event
2. ✅ Use **distributed tracing** (OpenTelemetry) to trace requests across agents
3. ✅ Build an **Agent Registry** for dynamic discovery in multi-agent systems
4. ✅ Apply **input sanitization** to prevent prompt injection attacks
5. ✅ Use **canary deployments** — never flip all traffic to a new agent version at once

---

*← [Chapter 9](ch09-agent-level-patterns.md) | [Back to Overview](../README.md) | [Chapter 11 →](ch11-advanced-adaptation.md)*
