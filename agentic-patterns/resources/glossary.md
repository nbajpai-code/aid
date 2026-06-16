# 📖 Glossary of Agentic AI Terms

> Complete reference for all key terms used throughout the book.

---

## A

**Agent**  
An autonomous software entity that perceives its environment, reasons about goals, takes actions using tools, and can adapt its behavior based on observations.

**Agent Loop**  
The iterative cycle an agent executes: Observe → Think → Act → Observe. Terminates when the agent reaches a final answer or a stopping condition.

**AgentBench**  
A benchmark for evaluating LLMs as autonomous agents across diverse real-world tasks.

**Agentic AI**  
AI systems that can autonomously plan, use tools, and execute multi-step workflows to complete complex tasks — going beyond single-turn question-answering.

**Audit Trail**  
An immutable, chronological record of all agent actions, decisions, tool calls, and reasoning steps. Required for compliance in regulated industries.

---

## B

**BFCL (Berkeley Function Calling Leaderboard)**  
A benchmark measuring how accurately LLMs call tools/functions with correct schemas and arguments.

**Bulkhead Pattern**  
A resilience pattern that isolates different components into separate resource pools, preventing failures in one domain from cascading to others.

---

## C

**Chain-of-Thought (CoT)**  
A prompting technique that instructs LLMs to reason step-by-step before providing a final answer, significantly improving accuracy on complex tasks.

**Circuit Breaker**  
A resilience pattern that monitors failures in a system component and "opens" to stop sending requests when failures exceed a threshold, allowing recovery.

**Compliance**  
Adherence to regulatory, legal, and organizational rules. In agentic AI, this includes FCRA, GDPR, HIPAA, SOX, EU AI Act requirements.

**Context Window**  
The maximum number of tokens an LLM can process in a single call. Determines how much conversation history and retrieved context can be included.

**CrewAI**  
An open-source multi-agent framework using a team/role abstraction, where agents are modeled as crew members with specific roles and backstories.

---

## D

**DTI (Debt-to-Income)**  
A financial ratio used in loan processing: total monthly debt obligations divided by gross monthly income. Standard limit is 43%.

**Delegation**  
The act of a supervisor or orchestrator agent assigning a subtask to a specialist sub-agent.

---

## E

**Embedding**  
A numerical vector representation of text that captures semantic meaning. Used in RAG systems for similarity search.

**Escalation Chain**  
A hierarchical sequence of human reviewers that an agent escalates to when it cannot make a decision with sufficient confidence.

**Explainability**  
The ability to understand and articulate why an AI system made a specific decision. Critical for regulated industries.

---

## F

**FCRA (Fair Credit Reporting Act)**  
US law governing the use of consumer credit information. Requires adverse action notices when credit information contributes to a denial.

**Fan-Out / Fan-In**  
A coordination pattern where a task is split into parallel sub-tasks (fan-out) executed simultaneously, then results are merged (fan-in).

**Fallback Agent**  
A backup agent or degraded response path that activates when the primary agent or tool fails.

**Few-Shot Prompting**  
Including a small number of example input-output pairs in the prompt to guide the LLM's response format and style.

**Fine-Tuning**  
The process of updating a pre-trained LLM's weights on a specific dataset to improve performance on a particular task or domain.

---

## G

**GDPR (General Data Protection Regulation)**  
EU privacy law requiring, among other things, the right to explanation for automated decisions affecting individuals.

---

## H

**Hallucination**  
When an LLM generates confident-sounding but factually incorrect information. A critical failure mode for agents that take real-world actions.

**HITL (Human-in-the-Loop)**  
A design pattern where human review or approval is required at specific points in an agent's workflow before it can proceed.

**Hub-Spoke Pattern**  
A coordination pattern with a central router/orchestrator that receives all requests and dispatches them to appropriate specialist agents.

---

## L

**LangGraph**  
An open-source framework for building stateful, multi-actor applications with LLMs using a graph-based state machine architecture.

**LLM (Large Language Model)**  
A foundation model trained on massive text corpora capable of language understanding, generation, and reasoning.

**LoRA (Low-Rank Adaptation)**  
A parameter-efficient fine-tuning method that trains only a small number of adapter parameters while keeping the base model frozen.

---

## M

**MAS (Multi-Agent System)**  
A system comprising multiple autonomous agents that interact, coordinate, and collaborate to achieve goals.

**MCP (Model Context Protocol)**  
A standardized protocol by Anthropic for securely connecting AI models to external tools, data sources, and services.

**Memory**  
An agent's ability to retain and retrieve information. Types include: working memory (in-context), episodic (session), and semantic (long-term vector store).

**Mesh Pattern**  
A multi-agent coordination pattern where agents communicate directly with each other without a central coordinator.

---

## O

**Observability**  
The ability to understand a system's internal state from its external outputs. For agents: structured logging, distributed tracing, and metrics.

**OpenTelemetry**  
An open-source observability framework providing standardized APIs, SDKs, and tools for collecting telemetry data (logs, metrics, traces).

**Orchestrator**  
An agent responsible for coordinating other agents — decomposing tasks, delegating subtasks, and synthesizing results.

---

## P

**PEFT (Parameter-Efficient Fine-Tuning)**  
A family of techniques for fine-tuning LLMs by updating only a small fraction of parameters (e.g., LoRA, prefix tuning, P-tuning).

**Plan-and-Execute**  
An agent pattern that separates planning (creating a task list) from execution (carrying out each task), often using different LLMs for each phase.

**Policy Guard**  
A component that evaluates proposed agent actions against defined business rules and policies before allowing execution.

**Prompt Injection**  
An attack where malicious content in user input or tool outputs attempts to override or manipulate the agent's instructions.

---

## R

**RAG (Retrieval-Augmented Generation)**  
A technique that retrieves relevant documents from a knowledge base and includes them in the LLM's context to ground its responses in factual information.

**Rate Limiting**  
API-imposed throttling of request frequency. Agents must implement retry with backoff to handle rate limit errors gracefully.

**ReAct (Reasoning + Acting)**  
An agent prompting framework that interleaves reasoning traces (Thought) and actions (Action/Observation) in an iterative loop.

**RLHF (Reinforcement Learning from Human Feedback)**  
A training technique where human preferences are used to fine-tune a reward model that guides LLM behavior.

**Retry with Exponential Backoff**  
A resilience pattern that retries failed operations with increasing delays between attempts to avoid overwhelming recovering services.

---

## S

**Self-Reflection**  
An agent pattern where the agent critiques its own outputs and revises them based on the critique before finalizing.

**Sequential Pipeline**  
A coordination pattern where agents execute in a fixed linear order, each receiving the previous agent's output as input.

**Supervisor Pattern**  
A hierarchical coordination pattern where a supervisor agent manages and delegates to multiple sub-agents.

**System Prompt**  
The initial instruction given to an LLM defining its role, capabilities, constraints, and behavioral guidelines. The "personality" of an agent.

---

## T

**Token**  
The basic unit of text processed by LLMs. Roughly 4 characters or 0.75 words. Context windows and costs are measured in tokens.

**Tool**  
A function or API that an agent can call to take actions in the world (e.g., web search, database query, calculator, API call).

**Tool Registry**  
A central catalog of all tools available to agents, including their schemas, descriptions, and authorization requirements.

---

## V

**Vector Database**  
A database optimized for storing and searching high-dimensional embedding vectors. Used in RAG systems for semantic similarity search.

---

## W

**Watchdog**  
A safety mechanism that monitors an agent's execution and terminates it if it exceeds limits on iterations, cost, or time.

**Working Memory**  
The agent's in-context memory: the current conversation history and tool results within the active LLM context window.

---

## Z

**Zero-Shot**  
Prompting an LLM to complete a task without providing any examples, relying solely on its pre-trained knowledge.

---

*← [Back to Overview](../README.md)*
