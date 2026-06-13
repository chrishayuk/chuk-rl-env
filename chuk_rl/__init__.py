"""chuk-rl — the minimal, instrumented RL loop (spec §3.5, D10).

Own the learning loop (advantages + update), not the serving path. Instrumentation is
a separate post-hoc tap over pinned rollouts. Scoped to consumer-hardware research, not
a prime-rl reimplementation.
"""

from .curriculum import train_with_curriculum
from .instrument_mlx import (
    capture_decision_residuals,
    chat_prompt,
    load_gemma,
    residual_capture,
)
from .grpo import collect_rollout, group_relative_advantages, place_from_prompt
from .instrument import instrument_rollout, select_for_instrumentation
from .llm_policy import (
    EpisodeMetrics,
    LLMPolicy,
    aggregate,
    chuk_llm_policy,
    llm_rollout,
    mlx_gemma_policy,
    parse_action,
)
from .policy import Decision, Rollout, StubPolicy

__all__ = [
    "StubPolicy",
    "Rollout",
    "Decision",
    "collect_rollout",
    "group_relative_advantages",
    "place_from_prompt",
    "select_for_instrumentation",
    "instrument_rollout",
    "train_with_curriculum",
    "LLMPolicy",
    "EpisodeMetrics",
    "llm_rollout",
    "aggregate",
    "parse_action",
    "chuk_llm_policy",
    "mlx_gemma_policy",
    "load_gemma",
    "residual_capture",
    "capture_decision_residuals",
    "chat_prompt",
]
