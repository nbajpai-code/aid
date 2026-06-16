# Chapter 11: Advanced Adaptation — Building Agents That Learn

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

The most sophisticated agents don't just execute static workflows — they **improve over time** based on experience, feedback, and new data. This chapter covers the patterns and techniques for building agents that learn: from online learning and RLHF to continual learning and self-improvement loops.

---

## 🔄 Learning Paradigms for Agents

| Paradigm | How It Learns | Speed | Stability |
|----------|--------------|-------|-----------|
| **Prompt Optimization** | Better prompts via feedback | Fast | High |
| **Few-Shot Accumulation** | Growing example library | Medium | High |
| **RAG Knowledge Update** | New docs added to vector store | Fast | High |
| **LoRA Adapter Updates** | Periodic lightweight fine-tuning | Slow | Medium |
| **RLHF / RLAIF** | Reward model from human feedback | Very Slow | Low |
| **Online Learning** | Update on each interaction | Real-time | Low |

---

## 📝 Pattern 1: Prompt Optimization Loop

### Concept
Systematically improve agent prompts using performance feedback — the cheapest and fastest form of agent learning.

```python
from dataclasses import dataclass, field
import json
from openai import OpenAI

@dataclass
class PromptCandidate:
    prompt_id: str
    content: str
    version: int
    performance_metrics: dict = field(default_factory=dict)
    test_results: list[dict] = field(default_factory=list)

class PromptOptimizer:
    """
    Automated prompt optimization using DSPy-inspired approach.
    Tests prompt variants, measures performance, selects best.
    """
    
    def __init__(self, llm_client: OpenAI, evaluation_fn: callable):
        self.llm = llm_client
        self.evaluate = evaluation_fn
        self.candidates: list[PromptCandidate] = []
        self.champion: PromptCandidate = None
    
    def generate_variants(self, base_prompt: str, n_variants: int = 5) -> list[str]:
        """Use LLM to generate improved prompt variants."""
        
        meta_prompt = f"""You are a prompt engineering expert. 
        
Analyze this prompt and generate {n_variants} improved variants.
Each variant should:
- Be clearer and more specific
- Reduce ambiguity
- Add useful structure or formatting
- Preserve the core intent

Original prompt:
---
{base_prompt}
---

Return a JSON object with key "variants" containing a list of {n_variants} prompt strings."""
        
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": meta_prompt}],
            response_format={"type": "json_object"}
        )
        
        data = json.loads(response.choices[0].message.content)
        return data.get("variants", [])
    
    def evaluate_prompt(self, prompt: str, test_cases: list[dict]) -> dict:
        """Evaluate a prompt against a test suite."""
        scores = []
        
        for test in test_cases:
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": test["input"]}
            ]
            
            response = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
            
            output = response.choices[0].message.content
            score = self.evaluate(output, test["expected_output"])
            scores.append(score)
        
        return {
            "mean_score": sum(scores) / len(scores),
            "min_score": min(scores),
            "pass_rate": sum(1 for s in scores if s >= 0.8) / len(scores)
        }
    
    def optimize(self, base_prompt: str, test_cases: list[dict], iterations: int = 3) -> str:
        """
        Iterative prompt optimization.
        Returns the best performing prompt after N iterations.
        """
        
        current_best = base_prompt
        current_best_score = self.evaluate_prompt(base_prompt, test_cases)["mean_score"]
        
        print(f"[PromptOpt] Baseline score: {current_best_score:.3f}")
        
        for iteration in range(iterations):
            # Generate variants of current best
            variants = self.generate_variants(current_best)
            
            for i, variant in enumerate(variants):
                metrics = self.evaluate_prompt(variant, test_cases)
                score = metrics["mean_score"]
                
                print(f"[PromptOpt] Iteration {iteration+1}, Variant {i+1}: {score:.3f}")
                
                if score > current_best_score:
                    current_best_score = score
                    current_best = variant
                    print(f"[PromptOpt] ✅ New champion! Score: {score:.3f}")
        
        print(f"[PromptOpt] Final score: {current_best_score:.3f}")
        return current_best
```

---

## 🎯 Pattern 2: Few-Shot Example Management

```python
class FewShotExampleLibrary:
    """
    Dynamically manages a growing library of high-quality examples.
    Selects the most relevant examples for each agent call.
    """
    
    def __init__(self, vectorstore, max_examples_in_prompt: int = 5):
        self.vectorstore = vectorstore
        self.max_examples = max_examples_in_prompt
    
    def add_example(self, input_text: str, output_text: str, metadata: dict = None):
        """Add a new high-quality example to the library."""
        example = {
            "input": input_text,
            "output": output_text,
            "metadata": metadata or {}
        }
        
        self.vectorstore.add_texts(
            texts=[f"INPUT: {input_text}\nOUTPUT: {output_text}"],
            metadatas=[example]
        )
        
        print(f"[FewShot] Added example. Library size: {self.vectorstore.count()}")
    
    def retrieve_for_query(self, query: str) -> list[dict]:
        """Retrieve the most relevant examples for a given input query."""
        results = self.vectorstore.similarity_search(
            query, k=self.max_examples
        )
        
        return [doc.metadata for doc in results]
    
    def build_few_shot_prompt(self, query: str, base_system_prompt: str) -> list[dict]:
        """Build a message list with dynamically selected few-shot examples."""
        examples = self.retrieve_for_query(query)
        
        messages = [{"role": "system", "content": base_system_prompt}]
        
        for ex in examples:
            messages.append({"role": "user", "content": ex["input"]})
            messages.append({"role": "assistant", "content": ex["output"]})
        
        messages.append({"role": "user", "content": query})
        return messages
    
    def promote_from_feedback(self, session_id: str, audit_manager) -> int:
        """
        Auto-promote good agent outputs to the example library.
        Uses human approval feedback as quality signal.
        """
        approved_actions = [
            a for a in audit_manager.get_session_trace(session_id)
            if a.get("human_reviewed") and a.get("status") == "approved"
        ]
        
        added = 0
        for action in approved_actions:
            if action.get("input_data") and action.get("output_data"):
                self.add_example(
                    input_text=str(action["input_data"]),
                    output_text=str(action["output_data"]),
                    metadata={"source": "human_approved", "session": session_id}
                )
                added += 1
        
        return added
```

---

## 🔄 Pattern 3: Continuous Fine-Tuning Pipeline

```python
class ContinualLearningPipeline:
    """
    Manages the continuous fine-tuning cycle for production agents.
    Implements: Data collection → Filtering → Training → Evaluation → Deployment
    """
    
    def __init__(
        self,
        data_collector,
        trainer,
        evaluator,
        deployment_manager,
        min_examples_for_update: int = 500
    ):
        self.collector = data_collector
        self.trainer = trainer
        self.evaluator = evaluator
        self.deployer = deployment_manager
        self.min_examples = min_examples_for_update
    
    def collect_training_data(self, since_timestamp: str) -> list[dict]:
        """
        Collect and filter new training examples since last update.
        Only use examples with positive human feedback.
        """
        raw_data = self.collector.get_interactions(since=since_timestamp)
        
        # Quality filtering pipeline
        filtered = []
        for example in raw_data:
            # Only use human-approved examples
            if not example.get("human_approved", False):
                continue
            
            # Skip examples with confidence < 0.8
            if example.get("agent_confidence", 0) < 0.8:
                continue
            
            # Skip edge cases that might not generalize
            if example.get("is_edge_case", False):
                continue
            
            filtered.append(self._format_training_example(example))
        
        print(f"[ContinualLearning] Collected {len(filtered)}/{len(raw_data)} quality examples")
        return filtered
    
    def _format_training_example(self, example: dict) -> dict:
        """Format collected data into fine-tuning format."""
        return {
            "messages": [
                {"role": "system", "content": example.get("system_prompt", "")},
                {"role": "user", "content": example.get("user_input", "")},
                {"role": "assistant", "content": example.get("agent_output", "")}
            ]
        }
    
    def should_trigger_update(self, new_examples: int, degradation_detected: bool) -> bool:
        """Decide whether to trigger a model update."""
        return new_examples >= self.min_examples or degradation_detected
    
    def run_update_cycle(self, since_timestamp: str) -> dict:
        """Full continual learning update cycle."""
        
        # 1. Collect
        examples = self.collect_training_data(since_timestamp)
        
        if not self.should_trigger_update(len(examples), degradation_detected=False):
            return {"status": "skipped", "reason": "insufficient_data", "examples": len(examples)}
        
        # 2. Train
        print(f"[ContinualLearning] Training on {len(examples)} examples...")
        model_checkpoint = self.trainer.fine_tune(
            base_model="current_production_model",
            training_data=examples,
            config={
                "epochs": 2,
                "lora_r": 8,  # Smaller LoRA rank for targeted updates
                "learning_rate": 1e-4
            }
        )
        
        # 3. Evaluate
        eval_results = self.evaluator.evaluate(
            model=model_checkpoint,
            test_suite="regression_tests"
        )
        
        if eval_results["pass_rate"] < 0.95:
            return {
                "status": "rejected",
                "reason": "evaluation_failed",
                "eval_results": eval_results
            }
        
        # 4. Deploy (canary)
        deployed = self.deployer.canary_rollout(
            agent_type="loan_agent",
            new_version_id=model_checkpoint,
            initial_pct=0.05  # 5% canary
        )
        
        return {
            "status": "deployed" if deployed else "rollback",
            "model": model_checkpoint,
            "training_examples": len(examples),
            "eval_results": eval_results
        }
```

---

## 🧪 Pattern 4: A/B Testing for Agents

```python
import random
from collections import defaultdict

class AgentABTest:
    """
    Manages A/B tests between agent variants.
    Used to scientifically validate improvements before full rollout.
    """
    
    def __init__(self, experiment_id: str, metrics_client):
        self.experiment_id = experiment_id
        self.metrics = metrics_client
        self.variants: dict[str, dict] = {}
        self.assignments: dict[str, str] = {}  # session_id → variant
        self.results = defaultdict(list)
    
    def add_variant(self, name: str, agent_config: dict, traffic_pct: float):
        """Register an agent variant for testing."""
        self.variants[name] = {
            "config": agent_config,
            "traffic_pct": traffic_pct
        }
    
    def assign_variant(self, session_id: str) -> str:
        """Deterministically assign a session to a variant."""
        # Use hash for consistent assignment (same session always gets same variant)
        hash_val = int(hashlib.md5(session_id.encode()).hexdigest(), 16) % 100 / 100.0
        
        cumulative = 0
        for name, variant in self.variants.items():
            cumulative += variant["traffic_pct"]
            if hash_val < cumulative:
                self.assignments[session_id] = name
                return name
        
        # Fallback to first variant
        first = list(self.variants.keys())[0]
        self.assignments[session_id] = first
        return first
    
    def record_outcome(self, session_id: str, metric: str, value: float):
        """Record an outcome metric for a session."""
        variant = self.assignments.get(session_id, "unknown")
        self.results[variant].append({"metric": metric, "value": value})
    
    def analyze(self) -> dict:
        """Compute statistical comparison between variants."""
        analysis = {}
        
        for variant, outcomes in self.results.items():
            metrics_by_name = defaultdict(list)
            for o in outcomes:
                metrics_by_name[o["metric"]].append(o["value"])
            
            analysis[variant] = {
                metric: {
                    "mean": sum(vals) / len(vals),
                    "n": len(vals)
                }
                for metric, vals in metrics_by_name.items()
            }
        
        return {
            "experiment_id": self.experiment_id,
            "variants": analysis,
            "recommendation": self._recommend_winner(analysis)
        }
    
    def _recommend_winner(self, analysis: dict) -> str:
        """Simple winner recommendation based on key metric."""
        # In production: use proper statistical significance testing
        key_metric = "success_rate"
        scores = {
            v: data.get(key_metric, {}).get("mean", 0)
            for v, data in analysis.items()
        }
        return max(scores, key=scores.get) if scores else "insufficient_data"
```

---

## 📚 Key Takeaways

> [!TIP]
> **Start learning from the cheapest mechanism first.** Prompt optimization costs almost nothing and can yield 20-40% performance improvements. Only invest in fine-tuning after exhausting prompt engineering and RAG improvements.

**Learning Mechanism Cost Pyramid:**
```
                    ▲ RLHF / Full Fine-Tuning
                   ▲▲▲ LoRA Adapter Updates  
                  ▲▲▲▲▲ RAG Knowledge Updates
                 ▲▲▲▲▲▲▲ Few-Shot Accumulation
                ▲▲▲▲▲▲▲▲▲ Prompt Optimization (cheapest)
```

1. ✅ **Prompt optimization** = highest ROI, always start here
2. ✅ **Few-shot libraries** = grow organically from human-approved agent outputs
3. ✅ **Continual fine-tuning** = scheduled cycles, not ad-hoc; requires rigorous evaluation
4. ✅ **A/B testing** = the only scientific way to validate agent improvements
5. ✅ Implement **learning flywheel**: good actions → training data → better agent → more good actions

---

*← [Chapter 10](ch10-system-level-patterns.md) | [Back to Overview](../README.md) | [Chapter 12 →](ch12-implementation-roadmap.md)*
