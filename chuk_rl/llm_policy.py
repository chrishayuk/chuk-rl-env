"""A real text policy in the loop (milestone half A — see docs/DESIGN.md "Next").

Replaces `StubPolicy` (a Bernoulli with no residual stream) with an `LLMPolicy`: format the
observation as a prompt, generate text, parse it into a `ToolCall`/`Answer`, run a small
multi-turn agentic loop. This tests the thing the stub fundamentally cannot — *does a real
model emit parseable tool calls and actually use the tool in these envs?*

The actual finding A produces is about **parseability and tool-use rate**, not task
competence (a real LLM is likely either near-perfect → collapsed gradient, or format-brittle
→ reward dominated by parse failures). So those are first-class metrics here, measured
alongside reward, not buried under it.

This is an *evaluation* harness, not a training step: an API policy has no weights to GRPO-
update, and instrumenting activations needs a local model + the LARQL forward (milestone
half B, blocked — not in this workspace). `llm_rollout` still records the executed action
sequence so B can later replay it (against pinned tools) through an instrumented forward.

Reproducibility note (by design): an LLM policy is stochastic, so A does NOT give pinned-
reproducible *rollouts* — and it doesn't need to. The pin guarantees *tool responses*, and the
instrumented tap replays *recorded action sequences* against those pinned tools. A's
stochasticity touches nothing the pin protects; the model-forward determinism concern lives
entirely in B. Do not "fix" this.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from chuk_fleet_envs.base import Answer, ToolCall

from .policy import Rollout

_TOOL_RE = re.compile(r"(?i)^\s*tool\b\s*(.*)$")
_ANSWER_RE = re.compile(r"(?i)^\s*answer\b\s*(.*)$")

ACTION_INSTRUCTIONS = (
    "You can call tools, then give a final answer.\n"
    "- To call a tool, output exactly one line: TOOL <tool_name> <json-arguments>\n"
    "- To give your final answer, output exactly one line: ANSWER <answer>\n"
    "Output only the single action line, nothing else."
)


def parse_action(text: str) -> tuple[ToolCall | Answer | None, bool, str]:
    """Parse model text into an action. Returns (action, ok, reason)."""
    for line in text.strip().splitlines():
        if (m := _TOOL_RE.match(line)) is not None:
            rest = m.group(1).strip()
            parts = rest.split(maxsplit=1)
            if not parts:
                return None, False, "TOOL with no tool name"
            name, args_str = parts[0], (parts[1] if len(parts) > 1 else "{}")
            try:
                args = json.loads(args_str)
            except (ValueError, json.JSONDecodeError):
                return None, False, f"TOOL args not valid JSON: {args_str!r}"
            if not isinstance(args, dict):
                return None, False, "TOOL args not a JSON object"
            return ToolCall(name, args), True, ""
        if (m := _ANSWER_RE.match(line)) is not None:
            return Answer(m.group(1).strip()), True, ""
    return None, False, "no TOOL/ANSWER line"


def build_prompt(task_prompt: str, transcript: list[tuple[str, str]], tools_help: str = "") -> str:
    lines = [task_prompt, ""]
    if tools_help:
        lines += [tools_help, ""]
    lines.append(ACTION_INSTRUCTIONS)
    if transcript:
        lines.append("\nSo far:")
        lines += [f"{kind}: {content}" for kind, content in transcript]
    lines.append("\nYour next action:")
    return "\n".join(lines)


@dataclass
class LLMPolicy:
    """Thin holder for a text-generation callable: `generate(prompt) -> text`."""

    generate: Callable[[str], Awaitable[str]]


@dataclass
class EpisodeMetrics:
    parse_attempts: int = 0
    parse_ok: int = 0
    used_tool: bool = False
    answered: bool = False
    reward: float = 0.0
    turns: int = 0


async def llm_rollout(
    policy: LLMPolicy, env, *, seed: int, difficulty=None, max_turns: int = 4
) -> tuple[Rollout, EpisodeMetrics]:
    reset_kwargs = {"seed": seed}
    if difficulty is not None:
        reset_kwargs["difficulty"] = difficulty
    obs, _ = await env.reset(**reset_kwargs)
    task = obs["prompt"]
    tools_help_fn = getattr(env, "tools_help", None)
    tools_help = tools_help_fn() if callable(tools_help_fn) else ""
    transcript: list[tuple[str, str]] = []
    actions: list = []
    m = EpisodeMetrics()

    for turn in range(max_turns):
        m.turns = turn + 1
        text = await policy.generate(build_prompt(task, transcript, tools_help))
        action, ok, reason = parse_action(text)
        m.parse_attempts += 1
        if not ok:
            transcript.append(("NOTE", f"unparseable ({reason}); use TOOL <name> <json> or ANSWER <text>"))
            continue
        m.parse_ok += 1
        if isinstance(action, ToolCall):
            m.used_tool = True
            obs, _, _, _, _ = await env.step(action)
            actions.append(action)
            transcript.append(("TOOL", f"{action.tool} {json.dumps(action.args)}"))
            transcript.append(("RESULT", str(obs.get("last_tool"))))
        else:
            obs, reward, _, _, _ = await env.step(action)
            actions.append(action)
            m.answered, m.reward = True, reward
            break

    rollout = Rollout(seed=seed, action=int(m.used_tool), action_seq=actions,
                      reward=m.reward, difficulty=difficulty)
    return rollout, m


def aggregate(metrics: list[EpisodeMetrics]) -> dict[str, float]:
    """The headline numbers — parseability/tool-use/answer rate ALONGSIDE reward."""
    n = max(1, len(metrics))
    attempts = sum(x.parse_attempts for x in metrics)
    return {
        "episodes": len(metrics),
        "parseability_rate": (sum(x.parse_ok for x in metrics) / attempts) if attempts else 0.0,
        "tool_use_rate": sum(x.used_tool for x in metrics) / n,
        "answer_rate": sum(x.answered for x in metrics) / n,
        "mean_reward": sum(x.reward for x in metrics) / n,
        "avg_turns": sum(x.turns for x in metrics) / n,
    }


def chuk_llm_policy(**ask_kwargs) -> LLMPolicy:
    """A real policy on chuk-llm. `ask_kwargs` (e.g. provider=, model=) pass straight to
    chuk_llm.ask — not hard-coded, so this survives chuk-llm's exact signature (D9). Lazy
    import keeps chuk_rl usable without chuk-llm installed."""

    async def generate(prompt: str) -> str:
        from chuk_llm import ask

        return await ask(prompt, **ask_kwargs)

    return LLMPolicy(generate)


def mlx_gemma_policy(*, model_id: str = "google/gemma-3-4b-it", max_tokens: int = 64) -> LLMPolicy:
    """A real LOCAL policy: Gemma-3-4b-it via MLX on Apple Silicon — no API, no cost.

    This is the model the LARQL instrumented forward also runs (probe_mlx.py loads the same
    `mlx_lm.load("google/gemma-3-4b-it")`), so generation (half A) and the residual-stream
    instrument (half B) share ONE local model. Loaded once; `generate` applies the chat
    template and runs `mlx_lm.generate` off the event loop. Lazy import keeps chuk_rl usable
    without MLX. (verified: load ~2.5s, generate ~0.7s on this machine.)
    """
    import asyncio

    import mlx_lm

    model, tokenizer = mlx_lm.load(model_id)

    def _gen_sync(prompt: str) -> str:
        try:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True
            )
        except Exception:
            templated = prompt
        return mlx_lm.generate(model, tokenizer, prompt=templated, max_tokens=max_tokens, verbose=False)

    async def generate(prompt: str) -> str:
        return await asyncio.to_thread(_gen_sync, prompt)

    return LLMPolicy(generate)
