# Chapter 2: Agent-Ready LLMs — Selection, Deployment, and Adaptation

> **Part 1: Foundations and Core Agent Concepts**

---

## 🎯 Chapter Overview

Not all LLMs are created equal when it comes to powering agents. This chapter provides a systematic framework for **selecting**, **deploying**, and **adapting** LLMs for agentic workloads — covering tool calling, structured output, context length, reasoning capability, and cost efficiency.

---

## 🧠 What Makes an LLM "Agent-Ready"?

An agent-ready LLM must reliably handle:

| Capability | Why It Matters for Agents | Evaluation Signal |
|------------|--------------------------|-------------------|
| **Tool/Function Calling** | Agents must invoke external APIs and tools | Structured JSON tool call accuracy |
| **Instruction Following** | Agents must follow complex system prompts | Instruction adherence benchmarks |
| **Structured Output** | Downstream systems need parseable responses | JSON schema compliance rate |
| **Long Context** | Multi-step tasks accumulate long histories | Context window size (>32K tokens) |
| **Reasoning** | Agents must plan, decide, and self-correct | ARC, GPQA, HumanEval benchmarks |
| **Low Hallucination** | Agents take real actions — errors are costly | TruthfulQA, FactScore |
| **Latency** | Interactive agents need fast responses | Time-to-first-token, total latency |
| **Cost** | Scale multiplies token costs dramatically | Cost per million tokens |

---

## 📊 LLM Selection Framework for Agents

### Tiered Model Strategy

```
TIER 1: ORCHESTRATOR / REASONING MODELS
├── Use: Complex planning, multi-step reasoning, orchestration
├── Examples: GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro
├── Characteristics: Highest capability, highest cost
└── When: When accuracy is paramount, called infrequently

TIER 2: SPECIALIST / WORKER MODELS  
├── Use: Well-defined subtasks (summarization, classification)
├── Examples: GPT-4o-mini, Claude 3 Haiku, Gemini 1.5 Flash
├── Characteristics: High efficiency, moderate capability
└── When: High-volume repetitive subtasks

TIER 3: LOCAL / EDGE MODELS
├── Use: Privacy-sensitive tasks, offline scenarios
├── Examples: Llama 3.1 8B, Phi-4, Mistral 7B (via Ollama)
├── Characteristics: Low cost, full control, lower capability
└── When: Data sovereignty required, cost optimization
```

### Model Selection Decision Tree

```python
def select_model_for_agent_task(task_profile: dict) -> str:
    """
    Rule-based model selection for agent tasks.
    """
    
    # Privacy-sensitive → local model mandatory
    if task_profile.get("data_sensitivity") == "high":
        return "llama3.1:8b-instruct"  # via Ollama
    
    # High-volume, simple task → cheapest capable model
    if task_profile.get("calls_per_day", 0) > 10_000:
        if task_profile.get("complexity") == "low":
            return "gpt-4o-mini"
    
    # Complex reasoning / orchestration → best model
    if task_profile.get("requires_multi_step_reasoning"):
        return "claude-3-5-sonnet-20241022"
    
    # Financial or legal decisions → premium with audit
    if task_profile.get("domain") in ["finance", "legal", "healthcare"]:
        return "gpt-4o"  # with function calling + response logging
    
    # Default: balanced model
    return "gpt-4o-mini"
```

---

## 🚀 Deployment Strategies

### 1. Cloud API Deployment
```python
import anthropic
from openai import OpenAI

# Anthropic Claude with Tool Use
client = anthropic.Anthropic()

tools = [
    {
        "name": "get_credit_score",
        "description": "Retrieve credit score for a given applicant ID",
        "input_schema": {
            "type": "object",
            "properties": {
                "applicant_id": {"type": "string"},
                "bureau": {"type": "string", "enum": ["experian", "equifax", "transunion"]}
            },
            "required": ["applicant_id"]
        }
    }
]

response = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "Check credit score for applicant APP-1234"}]
)

# Handle tool use response
if response.stop_reason == "tool_use":
    tool_call = next(b for b in response.content if b.type == "tool_use")
    print(f"Tool called: {tool_call.name}")
    print(f"With inputs: {tool_call.input}")
```

### 2. Local Deployment via Ollama (Privacy-First)
```python
import requests

def call_local_agent_llm(prompt: str, tools: list = None) -> dict:
    """Call local Ollama model for agent tasks."""
    
    payload = {
        "model": "llama3.1:8b-instruct",
        "messages": [
            {
                "role": "system",
                "content": "You are a specialized agent. Use available tools to complete tasks."
            },
            {"role": "user", "content": prompt}
        ],
        "tools": tools or [],
        "stream": False
    }
    
    response = requests.post(
        "http://localhost:11434/api/chat",
        json=payload
    )
    return response.json()
```

### 3. Multi-Provider Router (Cost + Reliability)
```python
from dataclasses import dataclass
from typing import Callable
import time

@dataclass
class ModelProvider:
    name: str
    model_id: str
    cost_per_1k_tokens: float
    max_context: int
    call_fn: Callable
    healthy: bool = True

class AgentModelRouter:
    """Route agent calls to the optimal model provider."""
    
    def __init__(self):
        self.providers = []
        self.fallback_chain = []
    
    def register(self, provider: ModelProvider, priority: int = 0):
        self.providers.append((priority, provider))
        self.providers.sort(key=lambda x: x[0])
    
    def route(self, task_complexity: str, context_tokens: int, budget_per_call: float) -> ModelProvider:
        """Select best provider for given constraints."""
        
        eligible = [
            p for _, p in self.providers
            if p.healthy
            and p.max_context >= context_tokens
            and p.cost_per_1k_tokens * (context_tokens / 1000) <= budget_per_call
        ]
        
        if task_complexity == "high":
            # For complex tasks, prefer capability over cost
            return sorted(eligible, key=lambda p: -p.cost_per_1k_tokens)[0]
        else:
            # For simple tasks, minimize cost
            return sorted(eligible, key=lambda p: p.cost_per_1k_tokens)[0]
```

---

## ⚙️ Key Deployment Patterns

### Pattern 1: Hot-Standby Failover
```
Primary Model (GPT-4o)  ──→ Fails  ──→ Secondary (Claude 3.5) ──→ Fails ──→ Local Fallback
        ↓                                        ↓                                  ↓  
   Normal ops                              ~Same quality                    Always available
```

### Pattern 2: Cost-Based Cascade
```
Task Arrives → Estimate tokens & complexity
      ↓
  Low complexity? → Haiku/Mini ($0.0001/1K)
      ↓
  Medium complexity? → Sonnet/4o-mini ($0.001/1K)  
      ↓
  High complexity? → Opus/GPT-4o ($0.01/1K)
```

### Pattern 3: Context-Length Optimization
```python
def prepare_agent_context(history: list, max_tokens: int = 8192) -> list:
    """
    Intelligently trim conversation history to fit context window.
    Preserves: system prompt, recent messages, key tool results.
    """
    # Always keep system message
    system = [m for m in history if m["role"] == "system"]
    
    # Always keep last N turns  
    recent = history[-6:]  # Last 3 exchanges
    
    # Summarize middle section if needed
    middle = history[len(system):-6]
    if middle and estimate_tokens(middle) > max_tokens // 3:
        # Use a cheap model to summarize the middle
        summary = summarize_with_cheap_model(middle)
        middle = [{"role": "system", "content": f"[Prior context summary]: {summary}"}]
    
    return system + middle + recent
```

---

## 📐 Evaluation Benchmarks for Agent-Ready LLMs

| Benchmark | What It Tests | Why Relevant for Agents |
|-----------|---------------|------------------------|
| **BFCL** (Berkeley Function Calling Leaderboard) | Tool/function calling accuracy | Agents use tools constantly |
| **AgentBench** | Multi-task agent performance | Direct agent evaluation |
| **τ-bench** | Realistic tool-use tasks | Production-like evaluation |
| **MMLU** | General knowledge breadth | Agent needs wide knowledge |
| **HumanEval** | Code generation | Many agents write/execute code |
| **GPQA** | Graduate-level reasoning | Complex agentic planning |

---

## 🔑 Key Takeaways

> [!IMPORTANT]
> **Never use a one-size-fits-all LLM.** A tiered model strategy — using expensive models only for complex orchestration and cheap/local models for routine subtasks — can reduce costs by 60-80% while maintaining quality.

1. ✅ Agent-ready LLMs must support **structured output and tool calling** natively
2. ✅ Implement a **tiered model strategy** (Orchestrator → Worker → Local)
3. ✅ Build **model-agnostic abstractions** so you can swap providers without rewriting agents
4. ✅ Evaluate on **agent-specific benchmarks** (BFCL, AgentBench), not just general LLM benchmarks
5. ✅ Plan for **failover** — production agents must have fallback models

---

## 🔗 Further Reading

- [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [Ollama — Local LLM Serving](https://ollama.com)
- [vLLM — High-Throughput Serving](https://docs.vllm.ai)
- [LiteLLM — Universal LLM Router](https://github.com/BerriAI/litellm)
- [OpenRouter — Multi-Provider API](https://openrouter.ai)

---

*← [Chapter 1](ch01-genai-enterprise.md) | [Back to Overview](../README.md) | [Chapter 3 →](ch03-llm-adaptation-spectrum.md)*
