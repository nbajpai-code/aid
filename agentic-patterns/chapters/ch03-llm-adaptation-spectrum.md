# Chapter 3: The Spectrum of LLM Adaptation for Agents — RAG to Fine-tuning

> **Part 1: Foundations and Core Agent Concepts**

---

## 🎯 Chapter Overview

Adapting LLMs for agent use cases spans a broad spectrum — from zero-shot prompting on one end to full fine-tuning on the other. This chapter maps the **complete adaptation landscape**, provides decision frameworks for choosing the right approach, and explains how these techniques combine into production agent architectures.

---

## 📊 The Adaptation Spectrum

```
LOW EFFORT / LOW CUSTOMIZATION ←──────────────────────→ HIGH EFFORT / HIGH CUSTOMIZATION

┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
│  Zero-Shot   │  Few-Shot    │     RAG      │    PEFT/     │  Full Fine-  │
│  Prompting   │  Prompting   │              │    LoRA      │   Tuning     │
├──────────────┼──────────────┼──────────────┼──────────────┼──────────────┤
│ No examples  │ 2-20 example │ Dynamic      │ ~1-10% param │ All params   │
│ provided     │ shots in     │ retrieval of │ updated      │ updated      │
│              │ prompt       │ relevant     │              │              │
│              │              │ context      │              │              │
├──────────────┼──────────────┼──────────────┼──────────────┼──────────────┤
│ ✅ Instant   │ ✅ Quick     │ ✅ Dynamic   │ ✅ Low cost  │ ✅ Maximum   │
│ ❌ Generic   │ ❌ Context   │ ✅ Fresh     │ ✅ Efficient │   control    │
│   responses  │   limited    │   knowledge  │ ❌ Requires  │ ❌ Expensive │
│              │              │ ❌ Retrieval │   labeled    │ ❌ Risk of   │
│              │              │   quality    │   data       │   forgetting │
└──────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
```

---

## 🔍 Retrieval-Augmented Generation (RAG)

### Why RAG for Agents?

Agents need **dynamic, up-to-date, private knowledge** that can't be baked into model weights. RAG provides this via retrieval at inference time.

### RAG Architecture for Agents

```
User Query / Agent Request
        ↓
   Query Rewriting ── (Optional: HyDE, Step-back prompting)
        ↓
   Vector Search ───→ Top-K Relevant Chunks
        ↓
   Context Assembly
        ↓
   LLM Generation ←── [System Prompt + Query + Retrieved Context]
        ↓
   Response with Grounded Citations
```

### RAG Implementation Patterns

#### Basic RAG
```python
from langchain_community.vectorstores import Qdrant
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# 1. Index documents
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Qdrant.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="agent_knowledge_base"
)

# 2. Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",  # Maximum Marginal Relevance for diversity
    search_kwargs={"k": 5, "fetch_k": 20}
)

# 3. Build RAG chain for agent use
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)
```

#### Advanced RAG: Agentic RAG
```python
class AgenticRAGTool:
    """
    RAG as a tool that an agent can call with refined queries.
    Implements query decomposition and result fusion.
    """
    
    def __init__(self, vectorstore, llm):
        self.vectorstore = vectorstore
        self.llm = llm
    
    def decompose_query(self, complex_query: str) -> list[str]:
        """Break complex queries into atomic retrievable questions."""
        prompt = f"""Break this complex question into 2-4 simpler sub-questions 
        that can each be answered by a single document lookup:
        
        Question: {complex_query}
        
        Return as JSON list of strings."""
        
        response = self.llm.invoke(prompt)
        return eval(response.content)  # Parse JSON sub-questions
    
    def retrieve_and_fuse(self, query: str) -> str:
        """Retrieve across multiple sub-queries and fuse results."""
        sub_queries = self.decompose_query(query)
        
        all_docs = []
        for sub_q in sub_queries:
            docs = self.vectorstore.similarity_search(sub_q, k=3)
            all_docs.extend(docs)
        
        # Deduplicate and rank by relevance
        unique_docs = {d.page_content: d for d in all_docs}.values()
        
        # Synthesize answer
        context = "\n\n".join([d.page_content for d in unique_docs])
        return self.llm.invoke(f"Answer based on context:\n{context}\n\nQuestion: {query}")
```

### RAG Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Faithfulness** | Answer supported by retrieved context | > 0.85 |
| **Answer Relevancy** | Answer addresses the question | > 0.80 |
| **Context Recall** | Retrieved docs cover the answer | > 0.75 |
| **Context Precision** | Proportion of retrieved docs that are useful | > 0.70 |

```python
# Using RAGAS for evaluation
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

results = evaluate(
    dataset=test_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision]
)
print(results)
```

---

## 🎛️ Parameter-Efficient Fine-Tuning (PEFT / LoRA)

### When to Fine-Tune Instead of RAG?

| Scenario | RAG | Fine-Tuning |
|----------|-----|-------------|
| Dynamic knowledge needed | ✅ | ❌ |
| Consistent output format | ❌ | ✅ |
| Domain-specific vocabulary | ❌ | ✅ |
| Privacy (no external API) | ❌ | ✅ |
| Budget constraints | ✅ (cheaper) | ❌ (training cost) |
| Fast iteration | ✅ | ❌ |
| Behavioral consistency | ❌ | ✅ |

### LoRA Fine-Tuning for Agent Behavior

```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer

# Configure LoRA
lora_config = LoraConfig(
    r=16,                    # Rank: lower = fewer params, higher = more capacity
    lora_alpha=32,           # Scaling factor
    target_modules=[         # Which layers to adapt
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

# Load base model and apply LoRA
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = get_peft_model(model, lora_config)

# Only ~1-2% of parameters are trainable
model.print_trainable_parameters()
# Output: trainable params: 83,886,080 || all params: 8,030,261,248 || trainable%: 1.04%
```

### Training Data Format for Agent Fine-Tuning

```json
// Tool call training example
{
    "messages": [
        {
            "role": "system",
            "content": "You are a loan processing agent with access to credit bureau APIs."
        },
        {
            "role": "user",
            "content": "Process loan application for John Smith, requesting $50,000 for home improvement."
        },
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "get_credit_score",
                        "arguments": "{\"applicant_name\": \"John Smith\", \"bureau\": \"experian\"}"
                    }
                }
            ]
        }
    ]
}
```

---

## 🔄 Combining Approaches: The Agent Adaptation Stack

Production agents rarely use just one technique. The optimal stack:

```
┌─────────────────────────────────────────────────┐
│                 AGENT REQUEST                    │
│                      ↓                          │
│  ┌────────────────────────────────────────────┐ │
│  │  LAYER 3: AGENTIC ORCHESTRATION            │ │
│  │  (LangGraph / CrewAI / Custom)             │ │
│  └────────────────────────────────────────────┘ │
│                      ↓                          │
│  ┌────────────────────────────────────────────┐ │
│  │  LAYER 2: RAG (Dynamic Knowledge)          │ │
│  │  (Qdrant + text-embedding-3-small)         │ │
│  └────────────────────────────────────────────┘ │
│                      ↓                          │
│  ┌────────────────────────────────────────────┐ │
│  │  LAYER 1: FINE-TUNED MODEL (Behavior)      │ │
│  │  (Llama-3.1-8B + LoRA adapters)           │ │
│  └────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────┘
```

**Use LoRA to**: shape the model's output format, tone, and domain-specific reasoning  
**Use RAG to**: provide current facts, private knowledge, and real-time data  
**Use orchestration to**: coordinate multi-step workflows and tool use

---

## 🎯 Decision Framework

```python
def choose_adaptation_strategy(requirements: dict) -> str:
    """
    Select the optimal LLM adaptation strategy.
    """
    
    needs_dynamic_knowledge = requirements.get("real_time_data", False)
    needs_behavioral_change = requirements.get("custom_tone_or_format", False)
    has_training_data = requirements.get("labeled_examples", 0) > 500
    privacy_required = requirements.get("data_stays_on_premise", False)
    budget_low = requirements.get("budget", "medium") == "low"
    
    # Decision logic
    if needs_dynamic_knowledge and not needs_behavioral_change:
        return "RAG only"
    
    if needs_behavioral_change and not needs_dynamic_knowledge:
        if has_training_data:
            return "Fine-tuning (LoRA)"
        else:
            return "Few-shot prompting"
    
    if needs_dynamic_knowledge and needs_behavioral_change:
        if has_training_data and not budget_low:
            return "Fine-tuning + RAG (Full Stack)"
        else:
            return "RAG + structured prompting"
    
    return "Zero-shot or few-shot prompting"
```

---

## 📚 Key Takeaways

> [!TIP]
> **Start with RAG, iterate toward fine-tuning.** RAG is faster to deploy, easier to update, and often sufficient. Only pursue fine-tuning when RAG alone can't satisfy your requirements for behavioral consistency or domain-specific reasoning.

1. ✅ The adaptation spectrum runs from **zero-shot → few-shot → RAG → PEFT → full fine-tuning**
2. ✅ **RAG** = best for dynamic knowledge; **fine-tuning** = best for behavioral consistency
3. ✅ **PEFT/LoRA** makes fine-tuning accessible at low cost (~1% of params updated)
4. ✅ Production agents often **combine all three**: fine-tuned base + RAG + agentic orchestration
5. ✅ Always **evaluate RAG quality** with RAGAS or similar before relying on it in production agents

---

## 🔗 Further Reading

- [RAGAS: RAG Assessment Framework](https://github.com/explodinggradients/ragas)
- [Unsloth: Fast LoRA Fine-Tuning](https://github.com/unslothai/unsloth)
- [Axolotl: Flexible Fine-Tuning](https://github.com/axolotl-ai-cloud/axolotl)
- [LlamaIndex: Advanced RAG Patterns](https://docs.llamaindex.ai/en/stable/optimizing/advanced_retrieval/)
- [HuggingFace PEFT Library](https://github.com/huggingface/peft)

---

*← [Chapter 2](ch02-agent-ready-llms.md) | [Back to Overview](../README.md) | [Chapter 4 →](ch04-agentic-architecture.md)*
