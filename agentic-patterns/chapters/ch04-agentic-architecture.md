# Chapter 4: Agentic AI Architecture — Components and Interactions

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

This chapter establishes the **canonical architecture** of an agentic AI system. It defines the core components — from the individual agent's anatomy to how agents interact with tools, memory systems, and each other. This is the foundational vocabulary for all subsequent pattern chapters.

---

## 🏗️ The Anatomy of a Single Agent

Every agent — regardless of framework — consists of these core components:

```
┌─────────────────────────────────────────────────────────┐
│                      AGENT                              │
│                                                         │
│  ┌──────────────┐    ┌──────────────────────────────┐  │
│  │   PERCEPTION │    │         REASONING            │  │
│  │              │───→│   (LLM Core / "Brain")       │  │
│  │ - Text input │    │   - Planning                 │  │
│  │ - Tool output│    │   - Decision making          │  │
│  │ - Events     │    │   - Self-reflection           │  │
│  └──────────────┘    └──────────────┬───────────────┘  │
│                                     │                   │
│  ┌──────────────────────────────────↓───────────────┐  │
│  │                    ACTION                        │  │
│  │   - Tool invocation (APIs, DBs, code exec)       │  │
│  │   - Sub-agent delegation                         │  │
│  │   - Memory writes                                │  │
│  │   - Human escalation                             │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │                    MEMORY                        │  │
│  │  - In-context (working memory, conversation)     │  │
│  │  - External short-term (Redis, session store)    │  │
│  │  - External long-term (vector DB, SQL)           │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## 🔧 Core Components Deep Dive

### 1. The Perception Layer

```python
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime

@dataclass
class AgentInput:
    """Unified input model for any agent."""
    content: str                          # Primary text content
    source: str                           # Who sent this? (user, tool, agent)
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
    attachments: list = field(default_factory=list)  # Files, images, etc.
    context_id: Optional[str] = None      # Link to ongoing context/session

@dataclass
class ToolResult:
    """Structured output from tool execution."""
    tool_name: str
    tool_call_id: str
    result: Any                           # Parsed result data
    raw_output: str                       # Raw string output
    success: bool
    error: Optional[str] = None
    execution_time_ms: float = 0.0
```

### 2. The Reasoning Engine (LLM + System Prompt)

```python
AGENT_SYSTEM_PROMPT_TEMPLATE = """
You are {agent_name}, a specialized AI agent responsible for {agent_role}.

## Your Capabilities
{capabilities_list}

## Your Constraints
- You MUST only use the tools provided to you
- You MUST NOT fabricate information — use tools to look up facts
- You MUST log your reasoning before taking actions
- If uncertain, escalate to a human rather than guessing

## Response Format
Always respond with:
1. REASONING: [Your step-by-step thinking]
2. ACTION: [The tool call or response you will take]
3. CONFIDENCE: [High/Medium/Low + brief explanation]

## Current Context
Session ID: {session_id}
Current Date: {current_date}
Active Task: {current_task}
"""

def build_agent_system_prompt(
    agent_name: str,
    agent_role: str,
    capabilities: list[str],
    session_id: str,
    current_task: str
) -> str:
    return AGENT_SYSTEM_PROMPT_TEMPLATE.format(
        agent_name=agent_name,
        agent_role=agent_role,
        capabilities_list="\n".join(f"- {c}" for c in capabilities),
        session_id=session_id,
        current_date=datetime.now().strftime("%Y-%m-%d"),
        current_task=current_task
    )
```

### 3. The Memory Architecture

```python
from enum import Enum
from abc import ABC, abstractmethod

class MemoryType(Enum):
    WORKING = "working"          # In-context, current conversation
    EPISODIC = "episodic"        # Past interactions (vector search)
    SEMANTIC = "semantic"        # Domain knowledge (RAG)
    PROCEDURAL = "procedural"    # How to do things (tool descriptions)

class AgentMemory:
    """Multi-layer memory system for production agents."""
    
    def __init__(self, session_id: str, vectorstore, cache):
        self.session_id = session_id
        self.working_memory: list[dict] = []   # Current conversation
        self.vectorstore = vectorstore          # Long-term semantic storage
        self.cache = cache                      # Short-term episodic cache
    
    def add_to_working_memory(self, role: str, content: str):
        """Add a message to current context window."""
        self.working_memory.append({"role": role, "content": content})
        
        # Auto-compress if approaching context limit
        if len(self.working_memory) > 20:
            self._compress_working_memory()
    
    def retrieve_relevant_memories(self, query: str, k: int = 3) -> list[str]:
        """Semantic search over long-term memory."""
        results = self.vectorstore.similarity_search(query, k=k)
        return [doc.page_content for doc in results]
    
    def _compress_working_memory(self):
        """Summarize older messages to maintain context window."""
        # Keep system prompt + last 10 messages
        recent = self.working_memory[-10:]
        to_compress = self.working_memory[1:-10]  # Skip system prompt
        
        if to_compress:
            # In production: call a cheap LLM to summarize
            summary = f"[Summary of {len(to_compress)} prior messages]"
            self.working_memory = [self.working_memory[0]] + \
                                  [{"role": "system", "content": summary}] + \
                                  recent
    
    def persist_to_long_term(self, content: str, metadata: dict):
        """Store important information for future sessions."""
        self.vectorstore.add_texts(
            texts=[content],
            metadatas=[{"session_id": self.session_id, **metadata}]
        )
```

### 4. The Tool Registry

```python
from typing import Callable
import functools
import inspect

class Tool:
    """Defines a callable tool with metadata for LLM function calling."""
    
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func
        self.schema = self._extract_schema(func)
    
    def _extract_schema(self, func: Callable) -> dict:
        """Auto-generate JSON schema from function signature."""
        sig = inspect.signature(func)
        hints = func.__annotations__
        
        properties = {}
        required = []
        
        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue
            
            param_type = hints.get(param_name, str)
            properties[param_name] = {
                "type": "string" if param_type == str else "number",
                "description": f"The {param_name} parameter"
            }
            
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
        
        return {
            "type": "object",
            "properties": properties,
            "required": required
        }
    
    def to_openai_format(self) -> dict:
        """Convert to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema
            }
        }
    
    def __call__(self, **kwargs):
        return self.func(**kwargs)


class ToolRegistry:
    """Central registry of all tools available to agents."""
    
    def __init__(self):
        self._tools: dict[str, Tool] = {}
    
    def register(self, tool: Tool):
        self._tools[tool.name] = tool
        return tool
    
    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ValueError(f"Tool '{name}' not found in registry")
        return self._tools[name]
    
    def list_for_llm(self) -> list[dict]:
        """Return all tools in LLM-compatible format."""
        return [t.to_openai_format() for t in self._tools.values()]
    
    def execute(self, tool_name: str, **kwargs) -> ToolResult:
        """Execute a tool and return structured result."""
        tool = self.get(tool_name)
        try:
            result = tool(**kwargs)
            return ToolResult(
                tool_name=tool_name,
                tool_call_id=f"call_{tool_name}_{id(result)}",
                result=result,
                raw_output=str(result),
                success=True
            )
        except Exception as e:
            return ToolResult(
                tool_name=tool_name,
                tool_call_id=f"call_{tool_name}_error",
                result=None,
                raw_output="",
                success=False,
                error=str(e)
            )
```

---

## 🔄 The Agent Execution Loop

```python
class AgentExecutionLoop:
    """
    The core ReAct-style execution loop:
    Observe → Think → Act → Observe → ... → Done
    """
    
    def __init__(self, llm_client, tool_registry: ToolRegistry, memory: AgentMemory):
        self.llm = llm_client
        self.tools = tool_registry
        self.memory = memory
        self.max_iterations = 10
    
    def run(self, user_request: str) -> str:
        """Execute the agent loop until done or max iterations reached."""
        
        self.memory.add_to_working_memory("user", user_request)
        
        for iteration in range(self.max_iterations):
            print(f"\n[Iteration {iteration + 1}]")
            
            # THINK: Get next action from LLM
            response = self.llm.chat.completions.create(
                model="gpt-4o",
                messages=self.memory.working_memory,
                tools=self.tools.list_for_llm(),
                tool_choice="auto"
            )
            
            message = response.choices[0].message
            self.memory.add_to_working_memory("assistant", message.content or "")
            
            # DONE: No tool calls → return final response
            if not message.tool_calls:
                return message.content
            
            # ACT: Execute all requested tool calls
            for tool_call in message.tool_calls:
                import json
                args = json.loads(tool_call.function.arguments)
                result = self.tools.execute(tool_call.function.name, **args)
                
                print(f"  Tool: {tool_call.function.name}({args}) → {result.result}")
                
                # OBSERVE: Add tool result to memory
                self.memory.add_to_working_memory("tool", json.dumps({
                    "tool_call_id": tool_call.id,
                    "tool_name": tool_call.function.name,
                    "result": result.result,
                    "success": result.success
                }))
        
        return "Max iterations reached. Task may be incomplete."
```

---

## 🌐 Multi-Agent Interaction Model

```
┌─────────────────────────────────────────────────┐
│              AGENT INTERACTION PATTERNS          │
│                                                  │
│  Direct Call:         Message Bus:               │
│  A ──────→ B          A ──→ [Bus] ←── B          │
│                             ↑                    │
│                             └── C (subscriber)   │
│                                                  │
│  Shared Memory:       Event-Driven:              │
│  A ──→ [Store] ←── B  A emits event              │
│                       B, C react to event         │
└─────────────────────────────────────────────────┘
```

---

## 📚 Key Takeaways

> [!NOTE]
> Every production agent is built from the same 4 components: Perception, Reasoning, Action, and Memory. Understanding this anatomy is the prerequisite for applying any architectural pattern correctly.

1. ✅ Agents = Perception + Reasoning (LLM) + Action (tools) + Memory
2. ✅ The Tool Registry is the critical interface between agents and the world
3. ✅ Memory has layers: working (in-context), episodic (session), semantic (long-term)
4. ✅ The ReAct loop (Observe → Think → Act) is the universal agent execution model
5. ✅ Multi-agent systems are composed agents interacting via calls, buses, or shared state

---

*← [Chapter 3](ch03-llm-adaptation-spectrum.md) | [Back to Overview](../README.md) | [Chapter 5 →](ch05-multi-agent-coordination.md)*
