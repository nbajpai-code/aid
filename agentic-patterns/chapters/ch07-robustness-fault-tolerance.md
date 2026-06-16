# Chapter 7: Robustness and Fault Tolerance Patterns

> **Part 2: Agentic AI — Architecture and Design Patterns**

---

## 🎯 Chapter Overview

Production agents operate in imperfect environments: APIs fail, LLMs hallucinate, networks timeout, and tool calls return unexpected results. This chapter covers the **defensive engineering patterns** that make multi-agent systems robust, resilient, and recoverable under failure conditions.

---

## 💥 Failure Modes in Agentic Systems

| Failure Type | Example | Frequency | Impact |
|-------------|---------|-----------|--------|
| **LLM Hallucination** | Agent invents a tool call argument | Medium | High |
| **Tool Timeout** | External API doesn't respond | High | Medium |
| **Rate Limiting** | LLM API throttles requests | Medium | Medium |
| **Context Overflow** | History exceeds context window | Low | High |
| **Infinite Loop** | Agent keeps calling the same tool | Low | Critical |
| **Cascade Failure** | Sub-agent failure propagates up | Low | Critical |
| **Invalid Output** | LLM returns malformed JSON | High | Medium |
| **Cost Explosion** | Runaway agent burns token budget | Low | Critical |

---

## 🔌 Pattern 1: Circuit Breaker

### Concept
Borrowed from distributed systems: when a service fails repeatedly, **stop calling it** for a period to allow recovery, then try again carefully.

```
CLOSED (Normal) → Failure threshold exceeded → OPEN (Stop calling)
                                                       ↓
                                               After timeout
                                                       ↓
                                          HALF-OPEN (Test call)
                                              ↓         ↓
                                          Success    Failure
                                              ↓         ↓
                                          CLOSED     OPEN
```

### Implementation

```python
from enum import Enum
from datetime import datetime, timedelta
import time
import functools

class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, stop calls
    HALF_OPEN = "half_open"  # Testing recovery

class CircuitBreaker:
    """
    Protects agent tool calls from cascading failures.
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        success_threshold: int = 2,
        timeout_seconds: float = 60.0
    ):
        self.failure_threshold = failure_threshold
        self.success_threshold = success_threshold
        self.timeout = timeout_seconds
        
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: datetime = None
    
    def call(self, func: callable, *args, **kwargs):
        """
        Attempt to call func through the circuit breaker.
        Raises CircuitOpenError if circuit is OPEN.
        """
        
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                print(f"[CircuitBreaker] → HALF_OPEN: Testing recovery")
            else:
                raise CircuitOpenError(
                    f"Circuit is OPEN. Service unavailable. "
                    f"Retry after {self.timeout}s"
                )
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        
        except Exception as e:
            self._on_failure()
            raise
    
    def _on_success(self):
        self.failure_count = 0
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.success_threshold:
                self.state = CircuitState.CLOSED
                self.success_count = 0
                print(f"[CircuitBreaker] → CLOSED: Service recovered")
    
    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = datetime.now()
        self.success_count = 0
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            print(f"[CircuitBreaker] → OPEN: {self.failure_count} failures, stopping calls")
    
    def _should_attempt_reset(self) -> bool:
        if not self.last_failure_time:
            return True
        return (datetime.now() - self.last_failure_time).seconds >= self.timeout

class CircuitOpenError(Exception):
    """Raised when a circuit breaker is OPEN."""
    pass

# Usage: Protect credit bureau API calls
credit_bureau_breaker = CircuitBreaker(failure_threshold=3, timeout_seconds=30)

def get_credit_score_safe(applicant_id: str) -> dict:
    """Credit bureau call wrapped in circuit breaker."""
    def _actual_call():
        # Simulated external API
        import random
        if random.random() < 0.3:  # 30% failure rate for demo
            raise ConnectionError("Credit bureau API timeout")
        return {"score": 742, "applicant_id": applicant_id}
    
    try:
        return credit_bureau_breaker.call(_actual_call)
    except CircuitOpenError as e:
        # Circuit is open - use cached data or fallback
        print(f"[Fallback] Using cached credit data: {e}")
        return {"score": None, "source": "fallback", "reason": "bureau_unavailable"}
    except ConnectionError as e:
        print(f"[Error] Credit bureau call failed: {e}")
        return {"score": None, "source": "error", "reason": str(e)}
```

---

## 🔄 Pattern 2: Retry with Exponential Backoff

```python
import time
import random
from typing import TypeVar, Callable

T = TypeVar("T")

def retry_with_backoff(
    func: Callable[..., T],
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retryable_exceptions: tuple = (Exception,)
) -> T:
    """
    Retry a function with exponential backoff + optional jitter.
    Standard pattern for resilient agent tool calls.
    """
    
    for attempt in range(max_retries + 1):
        try:
            return func()
        
        except retryable_exceptions as e:
            if attempt == max_retries:
                raise  # Give up after max retries
            
            # Calculate delay: 2^attempt * base_delay
            delay = min(base_delay * (2 ** attempt), max_delay)
            
            # Add jitter to prevent thundering herd
            if jitter:
                delay += random.uniform(0, delay * 0.1)
            
            print(f"[Retry] Attempt {attempt+1}/{max_retries} failed: {e}")
            print(f"[Retry] Waiting {delay:.2f}s before retry...")
            time.sleep(delay)
    
    raise RuntimeError("Should not reach here")

# Decorator version
def resilient(max_retries=3, base_delay=1.0, exceptions=(Exception,)):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return retry_with_backoff(
                lambda: func(*args, **kwargs),
                max_retries=max_retries,
                base_delay=base_delay,
                retryable_exceptions=exceptions
            )
        return wrapper
    return decorator

@resilient(max_retries=3, base_delay=2.0, exceptions=(ConnectionError, TimeoutError))
def call_external_api(endpoint: str, payload: dict) -> dict:
    """API call that automatically retries on transient errors."""
    import requests
    response = requests.post(endpoint, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()
```

---

## 🛡️ Pattern 3: Fallback Agent

### Concept
When a primary agent or tool fails, a **fallback agent** provides a degraded-but-functional response.

```python
from typing import Optional

class FallbackChain:
    """
    Tries agents in priority order, falling back on failure.
    Implements graceful degradation.
    """
    
    def __init__(self):
        self.chain: list[tuple[str, callable, callable]] = []
        # (name, primary_fn, health_check_fn)
    
    def add(self, name: str, fn: callable, health_check: callable = None):
        self.chain.append((name, fn, health_check or (lambda: True)))
        return self
    
    def execute(self, *args, **kwargs):
        """Try each option in order, return first success."""
        
        last_error = None
        for name, fn, health_check in self.chain:
            if not health_check():
                print(f"[Fallback] Skipping {name}: health check failed")
                continue
            
            try:
                print(f"[Fallback] Trying: {name}")
                result = fn(*args, **kwargs)
                print(f"[Fallback] Success: {name}")
                return result, name
            except Exception as e:
                print(f"[Fallback] Failed: {name} — {e}")
                last_error = e
                continue
        
        raise RuntimeError(f"All fallbacks exhausted. Last error: {last_error}")

# Example: Credit scoring with fallback chain
credit_scorer = FallbackChain()
credit_scorer.add("experian_api", lambda id: call_experian(id))
credit_scorer.add("equifax_api", lambda id: call_equifax(id))
credit_scorer.add("transunion_api", lambda id: call_transunion(id))
credit_scorer.add("internal_model", lambda id: estimate_score_from_history(id))
credit_scorer.add("conservative_default", lambda id: {"score": 650, "source": "default", "warning": "all_bureaus_unavailable"})

score, source = credit_scorer.execute("APP-1234")
print(f"Credit score from {source}: {score}")
```

---

## 🔒 Pattern 4: Bulkhead Isolation

### Concept
Isolate different agent functions into separate resource pools (thread pools, process pools, rate limit buckets) so that one failure domain can't exhaust resources for another.

```python
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

R = TypeVar("R")

class AgentBulkhead:
    """
    Isolates agent operations into separate resource pools.
    Prevents one slow/failing operation from starving others.
    """
    
    def __init__(self, name: str, max_workers: int, max_queue_size: int = 100):
        self.name = name
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=f"bulkhead-{name}"
        )
        self._max_queue = max_queue_size
        self._queued = 0
    
    def submit(self, fn: Callable[..., R], *args, **kwargs):
        """Submit work to this isolated pool."""
        if self._queued >= self._max_queue:
            raise RuntimeError(
                f"Bulkhead '{self.name}' queue full ({self._max_queue}). "
                "Shedding load to protect other operations."
            )
        
        self._queued += 1
        future = self._executor.submit(fn, *args, **kwargs)
        future.add_done_callback(lambda f: setattr(self, '_queued', self._queued - 1))
        return future

# Separate resource pools for different agent functions
credit_pool = AgentBulkhead("credit_checks", max_workers=5, max_queue_size=50)
doc_pool = AgentBulkhead("doc_processing", max_workers=3, max_queue_size=20)
llm_pool = AgentBulkhead("llm_reasoning", max_workers=10, max_queue_size=100)

# Even if doc_processing hangs, credit_checks keep running
credit_future = credit_pool.submit(get_credit_score_safe, "APP-1234")
doc_future = doc_pool.submit(process_document, "income_statement.pdf")
```

---

## ⏱️ Pattern 5: Agent Watchdog (Infinite Loop Prevention)

```python
import threading
import signal
from contextlib import contextmanager

class AgentWatchdog:
    """
    Monitors agent execution and terminates runaway loops.
    Essential for production agentic systems.
    """
    
    def __init__(self, max_iterations: int = 10, max_cost_usd: float = 5.0, max_time_seconds: float = 120.0):
        self.max_iterations = max_iterations
        self.max_cost = max_cost_usd
        self.max_time = max_time_seconds
        self.iteration_count = 0
        self.total_cost = 0.0
        self.start_time = None
    
    def tick(self, cost_this_step: float = 0.0):
        """Call after each agent iteration. Raises if limits exceeded."""
        self.iteration_count += 1
        self.total_cost += cost_this_step
        elapsed = (datetime.now() - self.start_time).seconds if self.start_time else 0
        
        if self.iteration_count > self.max_iterations:
            raise RuntimeError(
                f"Agent watchdog: Exceeded max iterations ({self.max_iterations}). "
                "Possible infinite loop detected."
            )
        
        if self.total_cost > self.max_cost:
            raise RuntimeError(
                f"Agent watchdog: Cost limit exceeded (${self.total_cost:.4f} > ${self.max_cost}). "
                "Terminating to prevent runaway spending."
            )
        
        if elapsed > self.max_time:
            raise RuntimeError(
                f"Agent watchdog: Time limit exceeded ({elapsed}s > {self.max_time}s)."
            )
    
    def start(self):
        self.start_time = datetime.now()
        self.iteration_count = 0
        self.total_cost = 0.0

# Usage in agent loop
watchdog = AgentWatchdog(max_iterations=15, max_cost_usd=2.0, max_time_seconds=60)
watchdog.start()

try:
    while True:  # Agent loop
        response = call_llm(messages)
        watchdog.tick(cost_this_step=estimate_token_cost(response))
        
        if is_done(response):
            break
        
        execute_tool_calls(response)
        
except RuntimeError as e:
    print(f"[Watchdog] Agent terminated: {e}")
    # Log the termination, escalate to human
```

---

## 📊 Resilience Pattern Summary

| Pattern | Protects Against | Recovery Strategy |
|---------|-----------------|-------------------|
| Circuit Breaker | Repeated failures, cascades | Auto-reset after timeout |
| Retry + Backoff | Transient failures, rate limits | Exponential delay, max retries |
| Fallback Agent | Primary agent/tool failure | Degraded but functional response |
| Bulkhead | Resource exhaustion, cross-domain failures | Load shedding |
| Watchdog | Infinite loops, cost overruns | Hard termination + escalation |

---

## 📚 Key Takeaways

> [!WARNING]
> **Never deploy an agent to production without a watchdog.** Runaway agents with access to external tools can cause real-world harm — from excessive API charges to accidental data deletion.

1. ✅ **Circuit Breakers** prevent cascading failures from one broken dependency
2. ✅ **Retry + Backoff** handles transient failures without overwhelming services
3. ✅ **Fallback Chains** ensure agents remain functional even when primary tools fail
4. ✅ **Bulkheads** isolate failure domains to prevent resource starvation
5. ✅ **Watchdogs** are mandatory in production — always set iteration, cost, and time limits

---

*← [Chapter 6](ch06-explainability-compliance.md) | [Back to Overview](../README.md) | [Chapter 8 →](ch08-human-agent-interaction.md)*
