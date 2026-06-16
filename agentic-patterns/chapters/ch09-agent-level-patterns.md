# Chapter 9: Agent-Level Patterns

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

While Part 2's earlier chapters focused on *multi-agent* coordination, this chapter zooms into patterns that operate **within a single agent**: how it reasons, plans, remembers, reflects, and improves. These are the building blocks that every well-designed agent implements internally.

---

## 🧠 The Core Agent-Level Patterns

| Pattern | Purpose | Complexity |
|---------|---------|------------|
| [ReAct](#1-react-pattern) | Interleaved reasoning and acting | Low |
| [Chain-of-Thought (CoT)](#2-chain-of-thought-cot) | Structured multi-step reasoning | Low |
| [Plan-and-Execute](#3-plan-and-execute) | Separate planning from execution | Medium |
| [Self-Reflection](#4-self-reflection-pattern) | Agent critiques its own outputs | Medium |
| [Memory Management](#5-memory-management-patterns) | Effective use of context and storage | Medium |
| [Tool Use Optimization](#6-tool-use-optimization) | Efficient, validated tool calling | Medium |

---

## 1. ReAct Pattern

### Concept
**Re**asoning + **Act**ing interleaved in a loop. The agent thinks about what to do, does it, observes the result, thinks again, and repeats until done.

```
Thought: I need to check the applicant's credit score
Action: get_credit_score(applicant_id="APP-1234")
Observation: {"score": 742, "tier": "good"}

Thought: Score is 742 — above our 720 threshold. Now check income.
Action: verify_income(applicant_id="APP-1234")
Observation: {"verified": true, "annual_income": 85000}

Thought: Income verified at $85K. DTI for $400K loan = 34%. Within 43% limit.
Action: make_decision(loan_amount=400000, rate=6.5, decision="APPROVE")
Observation: {"decision_id": "DEC-9876", "status": "approved"}

Thought: Loan approved. I should notify the applicant.
Final Answer: Loan APP-1234 for $400,000 has been APPROVED at 6.5% APR.
```

### Implementation

```python
from openai import OpenAI
import json
from typing import Any

class ReActAgent:
    """
    Implements the ReAct (Reasoning + Acting) pattern.
    The agent alternates between Thought and Action until it reaches a final answer.
    """
    
    SYSTEM_PROMPT = """You are a loan processing agent. Use the ReAct pattern:

Thought: [Your reasoning about what to do next]
Action: tool_name(param1=value1, param2=value2)
Observation: [Result of the action - this will be filled in by the system]
... (repeat as needed)
Final Answer: [Your conclusion]

Available tools:
{tool_descriptions}

IMPORTANT:
- Always think before acting
- Use observations to inform next thoughts
- End with "Final Answer:" when complete
"""
    
    def __init__(self, llm_client: OpenAI, tools: dict[str, callable]):
        self.llm = llm_client
        self.tools = tools
        self.tool_descriptions = self._format_tool_descriptions()
    
    def _format_tool_descriptions(self) -> str:
        return "\n".join([
            f"- {name}(applicant_id: str): {fn.__doc__ or 'No description'}"
            for name, fn in self.tools.items()
        ])
    
    def run(self, task: str, max_steps: int = 10) -> str:
        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT.format(
                    tool_descriptions=self.tool_descriptions
                )
            },
            {"role": "user", "content": task}
        ]
        
        for step in range(max_steps):
            response = self.llm.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                stop=["Observation:"]  # Stop before generating fake observations
            )
            
            content = response.choices[0].message.content
            messages.append({"role": "assistant", "content": content})
            
            print(f"\n--- Step {step+1} ---")
            print(content)
            
            # Check for final answer
            if "Final Answer:" in content:
                return content.split("Final Answer:")[-1].strip()
            
            # Parse and execute action
            if "Action:" in content:
                action_line = [l for l in content.split("\n") if l.startswith("Action:")][0]
                action_text = action_line.replace("Action:", "").strip()
                
                tool_result = self._execute_action(action_text)
                observation = f"Observation: {tool_result}"
                print(observation)
                
                messages.append({"role": "user", "content": observation})
        
        return "Max steps reached without final answer."
    
    def _execute_action(self, action_text: str) -> Any:
        """Parse and execute a tool call from action text."""
        # Simple parser — in production use regex or structured output
        try:
            tool_name = action_text.split("(")[0].strip()
            args_str = action_text.split("(")[1].rstrip(")")
            
            # Parse key=value args
            args = {}
            for arg in args_str.split(","):
                if "=" in arg:
                    k, v = arg.strip().split("=")
                    args[k.strip()] = v.strip().strip('"\'')
            
            if tool_name in self.tools:
                return self.tools[tool_name](**args)
            else:
                return f"Error: Unknown tool '{tool_name}'"
        except Exception as e:
            return f"Error executing action: {e}"
```

---

## 2. Chain-of-Thought (CoT)

### Concept
Force the agent to reason step-by-step before reaching a conclusion. Dramatically improves accuracy on complex reasoning tasks.

```python
class ChainOfThoughtPrompt:
    """
    Zero-shot and few-shot CoT prompt builders for agents.
    """
    
    @staticmethod
    def zero_shot(task: str) -> str:
        """Zero-shot CoT: Add 'Let's think step by step'"""
        return f"{task}\n\nLet's think through this step by step:"
    
    @staticmethod
    def few_shot_template(examples: list[dict], task: str) -> str:
        """Few-shot CoT with worked examples."""
        prompt = "Here are examples of careful step-by-step reasoning:\n\n"
        
        for ex in examples:
            prompt += f"Question: {ex['question']}\n"
            prompt += f"Reasoning:\n{ex['reasoning']}\n"
            prompt += f"Answer: {ex['answer']}\n\n"
        
        prompt += f"Question: {task}\nReasoning:\n"
        return prompt
    
    @staticmethod  
    def structured_cot(task: str, context: dict) -> str:
        """Structured CoT with explicit sections for complex decisions."""
        return f"""Task: {task}

Context: {json.dumps(context, indent=2)}

Please reason through this decision using the following structure:

1. GOAL CLARIFICATION
   - What exactly am I being asked to decide?
   - What constraints apply?

2. INFORMATION GATHERING
   - What information do I have?
   - What's missing? What tools should I call?

3. ANALYSIS
   - What do the facts indicate?
   - What are the risks and benefits?

4. DECISION
   - What is the most appropriate action?
   - Why is this the best choice given the constraints?

5. CONFIDENCE CHECK
   - How confident am I? (0-100%)
   - What would change my decision?

Begin reasoning:"""

# Example: Using CoT for loan decision
cot_prompt = ChainOfThoughtPrompt.structured_cot(
    task="Should we approve the loan for applicant APP-5678?",
    context={
        "loan_amount": 75_000,
        "credit_score": 680,
        "annual_income": 65_000,
        "existing_debt": 18_000,
        "employment_status": "employed_2_years",
        "loan_purpose": "home_improvement"
    }
)
```

---

## 3. Plan-and-Execute

### Concept
Separate **planning** (creating a task list) from **execution** (carrying out each task). The planner uses a powerful model; the executor can use smaller, cheaper models.

```python
class PlanAndExecuteAgent:
    """
    Two-phase agent:
    Phase 1: Planner creates a detailed task list
    Phase 2: Executor carries out each task
    """
    
    def __init__(self, planner_llm, executor_llm, tools: dict):
        self.planner = planner_llm   # Large capable model (GPT-4o)
        self.executor = executor_llm  # Smaller efficient model (GPT-4o-mini)
        self.tools = tools
    
    def plan(self, goal: str) -> list[dict]:
        """Create an ordered list of tasks to achieve the goal."""
        prompt = f"""Create a detailed execution plan for: {goal}

Return a JSON list of tasks, where each task has:
- "task_id": sequential integer
- "description": what needs to be done
- "tool_required": which tool to use (or null for LLM reasoning)
- "depends_on": list of task_ids that must complete first
- "expected_output": what result is expected

Be specific and concrete."""
        
        response = self.planner.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        plan_data = json.loads(response.choices[0].message.content)
        tasks = plan_data.get("tasks", [])
        print(f"[Planner] Created {len(tasks)}-step plan for: {goal}")
        return tasks
    
    def execute(self, tasks: list[dict]) -> dict:
        """Execute each task in dependency order."""
        results = {}
        
        for task in tasks:
            # Check dependencies are complete
            for dep_id in task.get("depends_on", []):
                if dep_id not in results:
                    raise RuntimeError(f"Dependency {dep_id} not yet completed for task {task['task_id']}")
            
            print(f"[Executor] Running task {task['task_id']}: {task['description']}")
            
            if task.get("tool_required") and task["tool_required"] in self.tools:
                # Execute tool
                tool = self.tools[task["tool_required"]]
                results[task["task_id"]] = tool(task, {k: results[k] for k in task.get("depends_on", [])})
            else:
                # LLM reasoning step
                context = {k: results[k] for k in task.get("depends_on", [])}
                prompt = f"""Task: {task['description']}
Prior results: {json.dumps(context)}
Expected output: {task.get('expected_output', 'A clear decision or analysis')}
Complete this task:"""
                
                response = self.executor.chat.completions.create(
                    model="gpt-4o-mini",  # Cheaper model for execution
                    messages=[{"role": "user", "content": prompt}]
                )
                results[task["task_id"]] = response.choices[0].message.content
        
        return results
    
    def run(self, goal: str) -> dict:
        """Full plan-and-execute cycle."""
        tasks = self.plan(goal)
        results = self.execute(tasks)
        return {"goal": goal, "tasks": tasks, "results": results}
```

---

## 4. Self-Reflection Pattern

### Concept
After generating a response or decision, the agent **critiques its own work** and revises if needed. Implements a mini Planner-Executor-Verifier loop internally.

```python
class SelfReflectingAgent:
    """
    Agent that generates, critiques, and refines its own outputs.
    Particularly valuable for high-stakes decisions.
    """
    
    CRITIC_PROMPT = """You are a critical reviewer. Evaluate this agent's reasoning and output:

Original Task: {task}
Agent's Reasoning: {reasoning}
Agent's Output: {output}

Evaluate on these criteria:
1. ACCURACY: Is the reasoning factually correct?
2. COMPLETENESS: Did the agent consider all relevant factors?
3. LOGIC: Is the reasoning logically sound?
4. RISK: What could go wrong with this decision?
5. COMPLIANCE: Does this follow all applicable rules?

Provide:
- ISSUES: List any problems found (or "None" if perfect)
- SEVERITY: [Critical/High/Medium/Low/None]
- RECOMMENDATION: [Accept/Revise/Reject]
- SUGGESTED_FIX: How should the output be corrected? (if applicable)"""
    
    def __init__(self, llm_client, max_reflection_rounds: int = 2):
        self.llm = llm_client
        self.max_rounds = max_reflection_rounds
    
    def generate_with_reflection(self, task: str, context: dict) -> dict:
        """
        Generate output, reflect on it, revise if needed.
        Returns final output with reflection history.
        """
        
        history = []
        current_output = self._generate(task, context)
        history.append({"round": 0, "output": current_output, "type": "initial"})
        
        for round_num in range(1, self.max_rounds + 1):
            # Critic evaluates current output
            critique = self._critique(task, current_output)
            history.append({"round": round_num, "critique": critique, "type": "critique"})
            
            print(f"[Reflection Round {round_num}] Severity: {critique.get('SEVERITY', 'None')}")
            
            # Accept if critique says it's good enough
            if critique.get("RECOMMENDATION") == "Accept":
                print(f"[Reflection] Output accepted after {round_num} critique(s)")
                break
            
            if critique.get("RECOMMENDATION") == "Reject":
                print(f"[Reflection] Critical issue found — escalating to human")
                return {"output": None, "status": "escalated", "history": history}
            
            # Revise based on critique
            current_output = self._revise(task, context, current_output, critique)
            history.append({"round": round_num, "output": current_output, "type": "revised"})
        
        return {"output": current_output, "status": "accepted", "history": history}
    
    def _generate(self, task: str, context: dict) -> str:
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": f"Task: {task}\nContext: {json.dumps(context)}"}]
        )
        return response.choices[0].message.content
    
    def _critique(self, task: str, output: str) -> dict:
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": self.CRITIC_PROMPT.format(
                    task=task, reasoning="N/A", output=output
                )
            }],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    
    def _revise(self, task: str, context: dict, original: str, critique: dict) -> str:
        prompt = f"""Revise the following output based on the critique:

Task: {task}
Original Output: {original}
Critique: {json.dumps(critique)}

Provide an improved version that addresses the identified issues:"""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
```

---

## 5. Memory Management Patterns

```python
class AgentMemoryManager:
    """
    Manages multi-tier memory for an agent.
    Implements intelligent context window management.
    """
    
    def __init__(self, max_context_tokens: int = 8192, vectorstore=None, cache=None):
        self.max_tokens = max_context_tokens
        self.vectorstore = vectorstore  # Long-term semantic memory
        self.cache = cache              # Short-term episodic memory
        self.working_memory: list[dict] = []
        self.token_count = 0
    
    def add(self, role: str, content: str, important: bool = False):
        """Add to working memory with automatic management."""
        estimated_tokens = len(content.split()) * 1.3  # Rough estimate
        self.token_count += estimated_tokens
        
        message = {"role": role, "content": content, "important": important}
        self.working_memory.append(message)
        
        # If approaching limit, compress
        if self.token_count > self.max_tokens * 0.8:
            self._compress()
        
        # If marked important, also persist to long-term
        if important and self.vectorstore:
            self.vectorstore.add_texts(
                [content],
                metadatas=[{"role": role, "timestamp": datetime.now().isoformat()}]
            )
    
    def retrieve_relevant(self, query: str, k: int = 3) -> list[str]:
        """Semantic search over long-term memory."""
        if not self.vectorstore:
            return []
        docs = self.vectorstore.similarity_search(query, k=k)
        return [d.page_content for d in docs]
    
    def get_context(self) -> list[dict]:
        """Get current working memory for LLM call."""
        return [{"role": m["role"], "content": m["content"]} 
                for m in self.working_memory]
    
    def _compress(self):
        """Compress older messages to free context space."""
        # Keep: first 2 (system), last 4 messages
        preserved = self.working_memory[:2] + self.working_memory[-4:]
        to_compress = self.working_memory[2:-4]
        
        if to_compress:
            # Create summary (in production, call cheap LLM)
            summary_content = f"[{len(to_compress)} prior messages summarized]"
            summary = {"role": "system", "content": summary_content, "important": False}
            self.working_memory = self.working_memory[:2] + [summary] + self.working_memory[-4:]
            self.token_count = sum(len(m["content"].split()) * 1.3 for m in self.working_memory)
```

---

## 6. Tool Use Optimization

```python
class OptimizedToolCaller:
    """
    Validates, caches, and optimizes agent tool calls.
    """
    
    def __init__(self, tool_registry, cache_ttl_seconds: int = 300):
        self.tools = tool_registry
        self.cache: dict = {}
        self.cache_ttl = cache_ttl_seconds
        self.call_stats: dict = {}
    
    def call(self, tool_name: str, **kwargs) -> Any:
        """Execute a tool with caching, validation, and stats tracking."""
        
        # Validate tool exists
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        # Generate cache key
        cache_key = f"{tool_name}:{hash(frozenset(kwargs.items()))}"
        
        # Return cached result if fresh
        cached = self.cache.get(cache_key)
        if cached and (time.time() - cached["timestamp"]) < self.cache_ttl:
            print(f"[ToolCache] HIT for {tool_name}({kwargs})")
            return cached["result"]
        
        # Execute tool and cache result
        start = time.time()
        result = self.tools[tool_name](**kwargs)
        duration = time.time() - start
        
        # Cache result
        self.cache[cache_key] = {"result": result, "timestamp": time.time()}
        
        # Track stats
        stats = self.call_stats.setdefault(tool_name, {"calls": 0, "total_ms": 0})
        stats["calls"] += 1
        stats["total_ms"] += duration * 1000
        
        print(f"[Tool] {tool_name}({kwargs}) → {duration*1000:.0f}ms")
        return result
    
    def get_stats(self) -> dict:
        """Return tool usage statistics."""
        return {
            name: {
                "calls": s["calls"],
                "avg_ms": s["total_ms"] / max(s["calls"], 1)
            }
            for name, s in self.call_stats.items()
        }
```

---

## 📚 Key Takeaways

> [!TIP]
> **Combine patterns for maximum effectiveness.** A production agent typically uses: ReAct loop + CoT prompting + Self-Reflection for high-stakes decisions + Memory management for long-running tasks. These patterns are complementary, not mutually exclusive.

1. ✅ **ReAct** = the universal agent loop: Think → Act → Observe → Repeat
2. ✅ **CoT** = dramatically improves reasoning accuracy at zero extra cost
3. ✅ **Plan-and-Execute** = separate planning (expensive model) from execution (cheap model)
4. ✅ **Self-Reflection** = critical for high-stakes decisions — agents should critique themselves
5. ✅ **Memory Management** = essential for long-running tasks that exceed context windows
6. ✅ **Tool Caching** = significant cost savings when agents call the same tools repeatedly

---

*← [Chapter 8](ch08-human-agent-interaction.md) | [Back to Overview](../README.md) | [Chapter 10 →](ch10-system-level-patterns.md)*
