# Chapter 5: Multi-Agent Coordination Patterns

> **Part 2: Agentic AI — Architecture and Design Patterns**  
> *The most critical chapter in Part 2 — covers the fundamental topologies for organizing multiple agents.*

---

## 🎯 Chapter Overview

When a task is too complex, too large, or requires specialized expertise that no single agent can provide, you need **multiple agents working together**. This chapter covers the canonical coordination patterns — the architectural blueprints for how agents collaborate, delegate, and communicate.

---

## 🗺️ The 5 Core Coordination Patterns

| Pattern | Topology | Best For | Complexity |
|---------|----------|----------|------------|
| [Hub-Spoke (Router)](#1-hub-spoke-router-pattern) | Star | Task routing to specialists | Low |
| [Sequential Pipeline](#2-sequential-pipeline-pattern) | Linear chain | Stage-by-stage workflows | Low |
| [Hierarchical (Supervisor)](#3-hierarchical-supervisor-pattern) | Tree | Complex multi-level delegation | Medium |
| [Fan-Out / Fan-In](#4-fan-out--fan-in-pattern) | Diamond | Parallel processing & synthesis | Medium |
| [Peer-to-Peer Mesh](#5-peer-to-peer-mesh-pattern) | Network | Collaborative deliberation | High |

---

## 1. Hub-Spoke (Router) Pattern

### Concept
A central **Router Agent** receives all incoming tasks, analyzes intent, and dispatches each task to the most appropriate specialized agent.

```
                    ┌──────────────────┐
                    │   ROUTER AGENT   │
                    │  (Orchestrator)  │
                    └────────┬─────────┘
                             │
           ┌─────────────────┼─────────────────┐
           ↓                 ↓                 ↓
   ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐
   │ Credit Agent  │ │ Doc Verifier │ │ Decision Agent   │
   │               │ │    Agent     │ │                  │
   └───────────────┘ └──────────────┘ └──────────────────┘
```

### Implementation
```python
from openai import OpenAI
import json

class RouterAgent:
    """
    Hub-Spoke Router: Analyzes tasks and routes to specialist agents.
    """
    
    def __init__(self, llm_client: OpenAI):
        self.llm = llm_client
        self.agents: dict[str, callable] = {}
        self.routing_history = []
    
    def register_agent(self, name: str, description: str, handler: callable):
        """Register a specialist agent with its capability description."""
        self.agents[name] = {"description": description, "handler": handler}
    
    def _build_routing_prompt(self, task: str) -> str:
        agent_descriptions = "\n".join([
            f"- {name}: {info['description']}"
            for name, info in self.agents.items()
        ])
        
        return f"""You are a task router. Route the following task to the most appropriate agent.

Available agents:
{agent_descriptions}

Task: {task}

Respond with JSON: {{"agent": "<agent_name>", "reason": "<why>", "modified_task": "<task reworded for that agent if needed>"}}"""
    
    def route(self, task: str) -> dict:
        """Route a task to the appropriate specialist agent."""
        
        # Step 1: LLM decides which agent to use
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",  # Use cheap model for routing decisions
            messages=[{"role": "user", "content": self._build_routing_prompt(task)}],
            response_format={"type": "json_object"}
        )
        
        routing_decision = json.loads(response.choices[0].message.content)
        agent_name = routing_decision["agent"]
        
        self.routing_history.append({
            "task": task,
            "routed_to": agent_name,
            "reason": routing_decision.get("reason")
        })
        
        # Step 2: Execute with selected agent
        if agent_name not in self.agents:
            raise ValueError(f"Unknown agent: {agent_name}")
        
        agent_handler = self.agents[agent_name]["handler"]
        result = agent_handler(routing_decision.get("modified_task", task))
        
        return {"agent": agent_name, "result": result, "routing": routing_decision}


# Usage Example
router = RouterAgent(OpenAI())

router.register_agent("credit_agent", "Handles credit score lookups and analysis", 
                       lambda t: f"Credit score for '{t}': 742 (Good)")
router.register_agent("doc_agent", "Verifies and extracts data from documents",
                       lambda t: f"Document verified: '{t}' is authentic")
router.register_agent("decision_agent", "Makes final loan approval/denial decisions",
                       lambda t: f"Decision for '{t}': APPROVED (auto-approval threshold met)")

result = router.route("Check if John Smith's pay stubs from last month are valid")
print(result)
```

---

## 2. Sequential Pipeline Pattern

### Concept
Agents execute in a **fixed linear order**. Each agent's output becomes the next agent's input. Ideal for processes with natural stages.

```
[Input] → [Agent A: Research] → [Agent B: Draft] → [Agent C: Review] → [Output]
```

### Implementation
```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class PipelineState:
    """Shared state flowing through the pipeline."""
    input: Any
    outputs: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

class PipelineStage:
    def __init__(self, name: str, agent_fn: callable):
        self.name = name
        self.agent_fn = agent_fn
    
    def execute(self, state: PipelineState) -> PipelineState:
        try:
            # Pass full state, agent returns updated state
            result = self.agent_fn(state)
            state.outputs[self.name] = result
        except Exception as e:
            state.errors.append({"stage": self.name, "error": str(e)})
        return state

class SequentialPipeline:
    """Execute agents in sequence, each building on prior results."""
    
    def __init__(self, stages: list[PipelineStage]):
        self.stages = stages
    
    def run(self, initial_input: Any) -> PipelineState:
        state = PipelineState(input=initial_input)
        
        for stage in self.stages:
            if state.errors:
                print(f"Pipeline halted at {stage.name} due to prior errors")
                break
            
            print(f"[Pipeline] Executing stage: {stage.name}")
            state = stage.execute(state)
        
        return state

# Loan Processing Pipeline
pipeline = SequentialPipeline([
    PipelineStage("intake", lambda s: {"applicant": s.input, "validated": True}),
    PipelineStage("credit_check", lambda s: {"credit_score": 742, "risk": "low"}),
    PipelineStage("income_verify", lambda s: {"annual_income": 85000, "verified": True}),
    PipelineStage("decision", lambda s: {"decision": "APPROVED", "rate": 6.5}),
    PipelineStage("notification", lambda s: {"notified": True, "method": "email"}),
])

result = pipeline.run({"name": "Jane Doe", "loan_amount": 50000})
print(result.outputs)
```

---

## 3. Hierarchical (Supervisor) Pattern

### Concept
A **Supervisor Agent** manages multiple sub-agents, delegating tasks, monitoring progress, and synthesizing results. Can span multiple levels.

```
                  ┌─────────────────┐
                  │ SUPERVISOR AGENT │
                  └────────┬────────┘
                           │
           ┌───────────────┼───────────────┐
           ↓               ↓               ↓
    ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
    │ Sub-Agent A │ │ Sub-Agent B │ │ Sub-Agent C │
    └──────┬──────┘ └─────────────┘ └─────────────┘
           │
    ┌──────┴──────┐
    │ Sub-Sub A.1 │ (nested hierarchy)
    └─────────────┘
```

### Implementation
```python
from enum import Enum
from typing import Optional

class AgentStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

class SubAgent:
    def __init__(self, name: str, capability: str, handler: callable):
        self.name = name
        self.capability = capability
        self.handler = handler
        self.status = AgentStatus.IDLE
        self.result = None
    
    def run(self, task: str) -> str:
        self.status = AgentStatus.RUNNING
        try:
            self.result = self.handler(task)
            self.status = AgentStatus.DONE
        except Exception as e:
            self.result = None
            self.status = AgentStatus.FAILED
        return self.result

class SupervisorAgent:
    """
    Hierarchical supervisor that manages and orchestrates sub-agents.
    """
    
    def __init__(self, llm_client, name: str = "Supervisor"):
        self.name = name
        self.llm = llm_client
        self.sub_agents: dict[str, SubAgent] = {}
    
    def add_agent(self, agent: SubAgent):
        self.sub_agents[agent.name] = agent
    
    def delegate(self, overall_goal: str) -> dict:
        """
        1. Decompose the goal into subtasks
        2. Assign subtasks to appropriate sub-agents
        3. Monitor and collect results
        4. Synthesize final result
        """
        
        # Step 1: Decompose
        subtasks = self._decompose_goal(overall_goal)
        print(f"[{self.name}] Decomposed into {len(subtasks)} subtasks")
        
        # Step 2: Assign and Execute
        results = {}
        for subtask in subtasks:
            agent_name = self._select_agent(subtask)
            if agent_name and agent_name in self.sub_agents:
                agent = self.sub_agents[agent_name]
                print(f"[{self.name}] Delegating '{subtask[:50]}...' to {agent_name}")
                results[agent_name] = agent.run(subtask)
        
        # Step 3: Synthesize
        synthesis = self._synthesize(overall_goal, results)
        return {"goal": overall_goal, "results": results, "synthesis": synthesis}
    
    def _decompose_goal(self, goal: str) -> list[str]:
        """Use LLM to break goal into sub-tasks."""
        prompt = f"""Decompose this goal into specific sub-tasks for specialist agents.
Goal: {goal}
Available agents: {', '.join([f"{n} ({a.capability})" for n, a in self.sub_agents.items()])}
Return a JSON list of task strings."""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content).get("tasks", [])
    
    def _select_agent(self, task: str) -> Optional[str]:
        """Select the best agent for a given task."""
        capabilities = {n: a.capability for n, a in self.sub_agents.items()}
        prompt = f"""Which agent is best for: "{task}"?
Agents: {json.dumps(capabilities)}
Return JSON: {{"agent": "<name>"}}"""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content).get("agent")
    
    def _synthesize(self, goal: str, results: dict) -> str:
        """Synthesize all agent results into a final answer."""
        prompt = f"""Synthesize these agent results into a final response for the goal.
Goal: {goal}
Results: {json.dumps(results)}"""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o",  # Use best model for final synthesis
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
```

---

## 4. Fan-Out / Fan-In Pattern

### Concept
A single task is **split** (fan-out) into parallel sub-tasks executed simultaneously, then **merged** (fan-in) into a unified result.

```
                   ┌───────────────┐
                   │  Fan-Out Agent│
                   └───────┬───────┘
                           │ Splits task
          ┌────────────────┼────────────────┐
          ↓                ↓                ↓
   [Agent 1:          [Agent 2:         [Agent 3:
    Experian]          Equifax]          TransUnion]
          │                │                │
          └────────────────┼────────────────┘
                           ↓ Merges results
                   ┌───────────────┐
                   │  Fan-In Agent │
                   │  (Synthesis)  │
                   └───────────────┘
```

### Implementation (Async)
```python
import asyncio
from typing import Coroutine

class FanOutFanInCoordinator:
    """
    Executes multiple agents in parallel and merges their results.
    """
    
    def __init__(self, synthesizer_fn: callable):
        self.synthesizer = synthesizer_fn
    
    async def run(self, task: str, agent_coroutines: list[Coroutine]) -> dict:
        """
        Fan-out: Run all agents simultaneously.
        Fan-in: Wait for all, then synthesize.
        """
        print(f"[Fan-Out] Dispatching task to {len(agent_coroutines)} agents")
        
        # Execute all agents concurrently
        results = await asyncio.gather(*agent_coroutines, return_exceptions=True)
        
        # Filter out exceptions
        successful = [r for r in results if not isinstance(r, Exception)]
        failed = [str(r) for r in results if isinstance(r, Exception)]
        
        print(f"[Fan-In] {len(successful)} succeeded, {len(failed)} failed")
        
        # Synthesize results
        final = self.synthesizer(task, successful)
        return {"result": final, "partial_results": successful, "errors": failed}

# Usage: Parallel credit bureau checks
async def check_experian(applicant_id: str) -> dict:
    await asyncio.sleep(0.5)  # Simulate API call
    return {"bureau": "experian", "score": 745, "applicant_id": applicant_id}

async def check_equifax(applicant_id: str) -> dict:
    await asyncio.sleep(0.7)
    return {"bureau": "equifax", "score": 738, "applicant_id": applicant_id}

async def check_transunion(applicant_id: str) -> dict:
    await asyncio.sleep(0.4)
    return {"bureau": "transunion", "score": 751, "applicant_id": applicant_id}

def synthesize_credit_reports(task: str, results: list) -> dict:
    scores = [r["score"] for r in results]
    return {
        "average_score": sum(scores) / len(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "bureaus_checked": [r["bureau"] for r in results],
        "recommendation": "APPROVE" if min(scores) >= 700 else "REVIEW"
    }

async def main():
    coordinator = FanOutFanInCoordinator(synthesize_credit_reports)
    result = await coordinator.run(
        "Credit check for APP-1234",
        [check_experian("APP-1234"), check_equifax("APP-1234"), check_transunion("APP-1234")]
    )
    print(result)

asyncio.run(main())
```

---

## 5. Peer-to-Peer Mesh Pattern

### Concept
Agents communicate **directly with each other** without a central coordinator. Used for collaborative deliberation, debate, and consensus-building.

```
  ┌─────────┐    ←────────→    ┌─────────┐
  │ Agent A │                  │ Agent B │
  └────┬────┘                  └────┬────┘
       │           ↗ ↘             │
       │      ┌─────────┐          │
       └─────→│ Agent C │←─────────┘
              └─────────┘
         (Agents communicate freely)
```

### Implementation
```python
from queue import Queue
from threading import Thread
import time

class MessageBus:
    """Simple in-process message bus for peer agent communication."""
    
    def __init__(self):
        self._subscribers: dict[str, list[Queue]] = {}
    
    def subscribe(self, topic: str) -> Queue:
        q = Queue()
        self._subscribers.setdefault(topic, []).append(q)
        return q
    
    def publish(self, topic: str, message: dict):
        for q in self._subscribers.get(topic, []):
            q.put(message)

class PeerAgent:
    """An agent in a mesh network that can send and receive messages."""
    
    def __init__(self, name: str, bus: MessageBus, handler: callable):
        self.name = name
        self.bus = bus
        self.handler = handler
        self.inbox = bus.subscribe(f"to_{name}")
    
    def send(self, recipient: str, message: dict):
        self.bus.publish(f"to_{recipient}", {"from": self.name, **message})
    
    def broadcast(self, topic: str, message: dict):
        self.bus.publish(topic, {"from": self.name, **message})
    
    def process_messages(self):
        """Process all pending messages in inbox."""
        while not self.inbox.empty():
            msg = self.inbox.get()
            response = self.handler(msg)
            if response and "reply_to" in msg:
                self.send(msg["from"], {"content": response, "re": msg.get("content", "")})
```

---

## 🎯 Pattern Selection Guide

```python
def recommend_coordination_pattern(requirements: dict) -> str:
    """
    Choose the right multi-agent coordination pattern.
    """
    
    if requirements.get("tasks_are_independent") and requirements.get("need_specialist_routing"):
        return "Hub-Spoke (Router) Pattern"
    
    if requirements.get("natural_sequential_stages"):
        return "Sequential Pipeline Pattern"
    
    if requirements.get("tasks_can_run_in_parallel"):
        return "Fan-Out / Fan-In Pattern"
    
    if requirements.get("complex_delegation_with_oversight"):
        return "Hierarchical (Supervisor) Pattern"
    
    if requirements.get("need_consensus_or_debate"):
        return "Peer-to-Peer Mesh Pattern"
    
    return "Sequential Pipeline Pattern (default — simplest to debug)"
```

---

## 📚 Key Takeaways

> [!IMPORTANT]
> **Start with the simplest pattern that meets your needs.** Hub-Spoke and Sequential Pipeline cover 80% of enterprise use cases. Only use Mesh/Hierarchical when simpler patterns can't handle the complexity.

1. ✅ **Hub-Spoke**: Best for routing diverse tasks to domain specialists
2. ✅ **Sequential**: Best for stage-by-stage workflows (most common in enterprise)
3. ✅ **Hierarchical**: Best for complex workflows requiring delegation + oversight
4. ✅ **Fan-Out/In**: Best when sub-tasks are independent and can run in parallel
5. ✅ **Mesh**: Best for deliberation, debate, or consensus — hardest to debug

---

*← [Chapter 4](ch04-agentic-architecture.md) | [Back to Overview](../README.md) | [Chapter 6 →](ch06-explainability-compliance.md)*
