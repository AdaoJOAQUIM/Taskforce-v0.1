"""
Taskforce Prometheus Metrics
=============================
Structured metrics for CPU-optimized AI stack monitoring.
"""

from prometheus_client import Counter, Gauge, Histogram, Summary

# ── Agent metrics ──────────────────────────────────────────────────────────────
AGENT_TASKS_TOTAL = Counter(
    "taskforce_agent_tasks_total",
    "Total tasks processed by agent",
    ["agent_name", "status"],
)

AGENT_TASK_DURATION = Histogram(
    "taskforce_agent_task_duration_seconds",
    "Task execution duration",
    ["agent_name"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

AGENT_CONFIDENCE = Summary(
    "taskforce_agent_confidence",
    "Agent output confidence scores",
    ["agent_name"],
)

# ── Model metrics ──────────────────────────────────────────────────────────────
MODEL_INFERENCE_DURATION = Histogram(
    "taskforce_model_inference_seconds",
    "Model inference duration",
    ["model_name", "backend"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0],
)

MODEL_TOKENS_GENERATED = Counter(
    "taskforce_model_tokens_generated_total",
    "Total tokens generated",
    ["model_name"],
)

MODELS_LOADED = Gauge(
    "taskforce_models_loaded",
    "Number of models currently loaded in memory",
)

# ── Memory metrics ─────────────────────────────────────────────────────────────
MEMORY_ITEMS = Gauge(
    "taskforce_memory_items",
    "Items in memory store",
    ["agent_id", "tier"],
)

MEMORY_SEARCH_DURATION = Histogram(
    "taskforce_memory_search_seconds",
    "Memory search duration",
    ["store_type"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5],
)

# ── System metrics ─────────────────────────────────────────────────────────────
CPU_USAGE_PERCENT = Gauge(
    "taskforce_cpu_usage_percent",
    "CPU usage percentage",
)

RAM_USAGE_BYTES = Gauge(
    "taskforce_ram_usage_bytes",
    "RAM usage in bytes",
)

# ── Consensus metrics ──────────────────────────────────────────────────────────
CONSENSUS_CONFIDENCE = Histogram(
    "taskforce_consensus_confidence",
    "Consensus voting confidence",
    buckets=[0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0],
)

ELDER_PINIUS_DECISIONS = Counter(
    "taskforce_elder_decisions_total",
    "ElderPinius validation decisions",
    ["decision"],
)


def update_system_metrics() -> None:
    """Update CPU and RAM metrics."""
    try:
        import psutil
        CPU_USAGE_PERCENT.set(psutil.cpu_percent(interval=None))
        RAM_USAGE_BYTES.set(psutil.virtual_memory().used)
    except Exception:
        pass
