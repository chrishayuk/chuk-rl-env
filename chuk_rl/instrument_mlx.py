"""The instrumented forward (half B): capture Gemma-3-4b-it's residual stream during a rollout.

Lifts `larql-knowledge/scripts/probe_mlx.py::get_residuals_simple` into a reusable callable.
MLX has no torch-style forward hooks, so this replicates the Gemma3 forward manually — embed
+ Gemma's √hidden scale, then loop the decoder layers capturing the last-token residual at
each one. The same loaded model serves the policy (half A) and this capture (half B).

This is the analysis tap of D10: run it on a *pinned* rollout's decision prompt (off the
gradient path) to read how the residual stream represents the tool decision. Lazy `mlx`
imports keep chuk_rl usable without MLX.
"""

from __future__ import annotations

import math
import os
from typing import Any


def load_gemma(model_id: str | None = None) -> tuple[Any, Any]:
    """Load the policy/instrument model. Defaults to gemma-3-4b-it; override via the FLEET_MODEL_ID
    env var (so every probe ports to a larger model unchanged) or the explicit arg."""
    import mlx_lm

    model_id = model_id or os.environ.get("FLEET_MODEL_ID", "google/gemma-3-4b-it")
    return mlx_lm.load(model_id)


def _gemma_inner(model: Any) -> Any:
    """Locate the object exposing `embed_tokens` + `layers` across mlx_lm Gemma3 structures."""
    for access in (
        lambda m: m["language_model"]["model"],
        lambda m: m.language_model.model,
        lambda m: m.model,
    ):
        try:
            inner = access(model)
        except Exception:
            continue
        if hasattr(inner, "embed_tokens") and hasattr(inner, "layers"):
            return inner
    raise RuntimeError("could not locate embed_tokens/layers on the MLX model")


def residual_capture(model: Any, tokenizer: Any, prompt: str) -> dict[int, "Any"]:
    """Forward `prompt` through the MLX model, returning {layer: last-token residual (np.f32)}."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    inner = _gemma_inner(model)
    ids = mx.array([tokenizer.encode(prompt)])

    h = inner.embed_tokens(ids)
    h = h * math.sqrt(h.shape[-1])  # Gemma embedding scale
    mask = nn.MultiHeadAttention.create_additive_causal_mask(h.shape[1]).astype(h.dtype)

    residuals: dict[int, Any] = {}
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask=mask)
        mx.eval(h)
        residuals[i] = np.array(h[0, -1, :].astype(mx.float32))
    return residuals


def chat_prompt(tokenizer: Any, text: str) -> str:
    """The same chat-templated string the policy generates from (so the capture matches)."""
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
    except Exception:
        return text


async def capture_decision_residuals(model: Any, tokenizer: Any, env, *, seed: int, difficulty=None) -> dict[int, "Any"]:
    """The instrumented tap on a (pinned) rollout's DECISION point: reconstruct the exact
    first-turn prompt the policy saw (reset is deterministic; the greedy forward is too) and
    capture the residual stream. Off the gradient path (D10) — call it on recorded rollouts.
    """
    from .llm_policy import build_prompt

    reset_kwargs = {"seed": seed}
    if difficulty is not None:
        reset_kwargs["difficulty"] = difficulty
    obs, _ = await env.reset(**reset_kwargs)
    tools_help_fn = getattr(env, "tools_help", None)
    tools_help = tools_help_fn() if callable(tools_help_fn) else ""
    prompt = chat_prompt(tokenizer, build_prompt(obs["prompt"], [], tools_help))
    return residual_capture(model, tokenizer, prompt)
