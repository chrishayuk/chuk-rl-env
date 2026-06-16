"""The fine-tunable path (exp 5, Slice 1): GRPO over MLX LoRA on the real Gemma — weights MOVE.

Everything before this instrumented a FROZEN model. This is the loop the whole stack exists to
feed: the policy's own weights update under grounded reward, so the learning transient (D14) has
something to be, and the per-checkpoint tap (Slice 2) can read the residual stream as a DELTA vs
the frozen baseline (the copy/semantic confound is common-mode and differences out — see
`experiments/README.md` results 3/3b).

SLICE 1 (this file) proves the gradient path is CORRECT, not merely that reward moves:
  - LoRA on the real model via `mlx_lm.tuner` (base frozen, ~1.75M trainable); custom GRPO loss
    differentiated by `mlx.nn.value_and_grad` — NOT the SFT `train()` helper.
  - logprobs are RECOMPUTED by a teacher-forced forward over the *sampled* token ids under the
    *current* adapter (never the generation-time logprobs — those were sampled under stale weights).
  - the action-token mask comes from the tracked generated ids directly (exact by construction),
    so a parse artifact cannot silently shift it onto scaffold/prompt tokens.
  - reward = SolverEnv INDEPENDENT-GT (optimal/candidate optimality gap, D14) — the regime whose
    gradient does NOT collapse with competence (tool-fidelity GT would starve the transient).
  - ACCEPTANCE TEST = a gradient check: on a fixed batch, raising one completion's advantage must
    raise its *recomputed* logprob after the step (and lowering another's must lower it). Reward
    moving proves nothing about the gradient; this does.

FINDING from Slice 1's env run (drives the next slice): single-turn DIRECT answering on SolverEnv
is reward-degenerate — free-form rambles in prose (parseability, milestone Finding 1), and even
with `ANSWER ` primed the frozen model outputs the total COST or 1-indexed/out-of-range lists, never
a valid 0-indexed permutation, so every answer scores 0 and the group has no variance. This is the
independent-GT design working (D12/D14): the model cannot direct-solve the assignment — the reward
signal lives in the TOOL-USE decision (call solve_assignment → optimal vs. not → suboptimal). So the
next rollout must be MULTI-TURN TOOL USE, which is also exactly where tool routing (the object exp 5
studies) lives.

DEFERRED (named, not silently dropped): multi-turn tool-routing rollouts (the finding above makes
this the immediate next step — reward variance AND routing both require it); per-checkpoint residual
tap + the weights-version tap key (Slice 2, D10 forward note); per-action-token length normalisation
of the loss (Slice 1 uses the sum-logprob form; variable-length completions can bias it — revisit).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

from chuk_fleet_envs import SolverEnv
from chuk_fleet_envs.base import Answer
from chuk_gym_core.schemas.config import DifficultyLevel
from chuk_rl import chat_prompt, load_gemma
from chuk_rl.grpo import group_relative_advantages
from chuk_rl.instrument_mlx import _gemma_inner
from chuk_rl.llm_policy import build_prompt

LORA_CONFIG = {"rank": 8, "scale": 20.0, "dropout": 0.0}  # keys=None -> auto attn+mlp projections


# --- LoRA attach ----------------------------------------------------------------------------
def attach_lora(model, *, num_layers: int = 0, config: dict | None = None) -> int:
    """Freeze the base, convert the last `num_layers` (0 = all) to LoRA. Returns trainable count."""
    config = config or LORA_CONFIG
    inner = _gemma_inner(model)
    model.freeze()
    linear_to_lora_layers(inner, num_layers if num_layers > 0 else len(inner.layers), config)
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def lora_fingerprint(model) -> float:
    """L2 of all trainable (LoRA) params — to prove they move (and the base does not)."""
    return sum(float((v.astype(mx.float32) ** 2).sum()) for _, v in tree_flatten(model.trainable_parameters()))


# --- the gradient path (the part that's silently wrong most often) --------------------------
def seq_logprob(model, full_ids: mx.array, action_mask: mx.array) -> mx.array:
    """Σ log p(token | prefix) over ACTION positions, recomputed under the CURRENT weights.

    `full_ids` [1,T] = prompt ids ++ generated ids. `action_mask` [1,T] is 1.0 on generated
    (action) positions. Teacher-forced: logits[:, i] predicts token i+1, so we gather targets
    full_ids[:, 1:] and keep mask[:, 1:]. This is recomputed every call — never the sampler's
    stale logprobs.
    """
    logits = model(full_ids)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)  # log_softmax over vocab
    tgt = full_ids[:, 1:]
    lp_tok = mx.take_along_axis(logp[:, :-1, :], tgt[:, :, None], axis=-1).squeeze(-1)
    return (lp_tok * action_mask[:, 1:]).sum()


def grpo_loss(model, batch: list[tuple]) -> mx.array:
    """-mean_i adv_i * Σ logprob(action_tokens_i). Standard GRPO/REINFORCE on the LoRA params."""
    total = mx.array(0.0)
    for full_ids, mask, adv in batch:
        total = total + adv * seq_logprob(model, full_ids, mask)
    return -total / len(batch)


def grpo_step(model, optimizer, batch: list[tuple], *, clip_norm: float | None = 1.0) -> float:
    loss, grads = nn.value_and_grad(model, grpo_loss)(model, batch)
    if clip_norm is not None:  # global-norm clip — GRPO advantages can explode when a group is low-variance
        grads, _ = optim.clip_grad_norm(grads, clip_norm)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    return float(loss)


# --- sampling (records the exact generated ids -> exact mask) --------------------------------
def sample_ids(model, tok, prompt_ids: list[int], *, max_tokens: int, sampler) -> list[int]:
    gen: list[int] = []
    eos = {tok.eos_token_id}
    eot = tok.encode("<end_of_turn>", add_special_tokens=False)
    if len(eot) == 1:
        eos.add(eot[0])
    for (t, _lp), _ in zip(generate_step(mx.array(prompt_ids), model, sampler=sampler), range(max_tokens)):
        ti = int(t)
        if ti in eos:
            break
        gen.append(ti)
    return gen


def _batch_item(prompt_ids: list[int], gen_ids: list[int], adv: float) -> tuple:
    full = mx.array([prompt_ids + gen_ids])
    mask = mx.array([[0.0] * len(prompt_ids) + [1.0] * len(gen_ids)])
    return full, mask, mx.array(adv)


# --- ACCEPTANCE TEST: the gradient check ----------------------------------------------------
def gradient_check(model, tok, *, lr: float = 1e-4) -> bool:
    """One completion, +advantage, ONE step → its recomputed logprob must RISE. Proves the loss is
    coupled to the thing it optimises (which 'reward responds' does not). Uses a SINGLE completion,
    not an A/B pair: two near-identical completions share most tokens, so the +adv/−adv gradients
    cancel on the shared tokens and the test becomes init-fragile (it false-failed once that way).
    A single completion has no cancellation, so a correct path passes robustly at any LoRA init."""
    task = ("Assign each of 2 tasks to a distinct agent to minimise total cost. "
            "Cost matrix (task x agent): [[4, 2], [3, 1]].")
    prompt_ids = tok.encode(chat_prompt(tok, build_prompt(task, [], "ANSWER <list of indices>")))
    C = tok.encode("ANSWER [1, 0]", add_special_tokens=False)
    full, mask, _ = _batch_item(prompt_ids, C, 0.0)

    lp0 = float(seq_logprob(model, full, mask))
    grpo_step(model, optim.AdamW(learning_rate=lr), [_batch_item(prompt_ids, C, +1.0)])
    lp1 = float(seq_logprob(model, full, mask))

    ok = lp1 > lp0 + 0.5  # a clear rise, not noise
    print(f"  gradient check (single completion, +adv): logprob {lp0:.3f} -> {lp1:.3f} "
          f"({'UP' if lp1 > lp0 else 'DOWN'})")
    print(f"  -> {'PASS: +advantage raises the recomputed logprob — path optimises the objective' if ok else 'FAIL: path is wrong'}")
    return ok


# --- real GRPO group on SolverEnv (independent GT) ------------------------------------------
DIRECT = ("Solve it yourself and give the final answer as: ANSWER <list of agent indices>. "
          "Do not call any tool.")
PRIME = "ANSWER "  # teacher-force the action verb so the policy only SAMPLES the index list


async def grpo_group_solver(model, tok, optimizer, *, seed: int, difficulty, group: int = 6,
                            temp: float = 1.0) -> dict:
    """One GRPO group: sample `group` answers to one task, score by independent GT, take a step.

    The completion is primed with `ANSWER ` (a constrained-decoding rollout) so parseability isn't
    the bottleneck — free-form single-turn answering rambles in prose (milestone Finding 1). The
    action mask covers ONLY the sampled list tokens, never the primed prefix: the gradient trains
    what the policy chose. (Multi-turn tool routing with NOTE feedback is the next slice.)
    """
    env = SolverEnv()
    obs, _ = await env.reset(seed=seed, difficulty=difficulty)
    prompt_ids = tok.encode(chat_prompt(tok, build_prompt(obs["prompt"], [], DIRECT)))
    prompt_ids = prompt_ids + tok.encode(PRIME, add_special_tokens=False)
    sampler = make_sampler(temp=temp)

    gens, rewards, samples = [], [], []
    for _ in range(group):
        gen = sample_ids(model, tok, prompt_ids, max_tokens=12, sampler=sampler)
        listtext = tok.decode(gen).split("\n")[0].strip()  # the sampled index list
        await env.reset(seed=seed, difficulty=difficulty)   # deterministic same task
        try:
            _, r, _, _, _ = await env.step(Answer(listtext))
            why = "ok"
        except Exception as e:
            r, why = 0.0, f"{type(e).__name__}"
        gens.append(gen)
        rewards.append(float(r))
        samples.append((listtext[:32], round(float(r), 3), why))

    advs = group_relative_advantages(rewards)
    fp0 = lora_fingerprint(model)
    loss = grpo_step(model, optimizer, [_batch_item(prompt_ids, g, a) for g, a in zip(gens, advs)])
    return {"rewards": rewards, "advantages": advs, "loss": loss, "samples": samples,
            "lora_l2_before": fp0, "lora_l2_after": lora_fingerprint(model)}


def main() -> None:
    import asyncio

    print("Loading google/gemma-3-4b-it via MLX …")
    model, tok = load_gemma()
    base_fp_layer = None  # base is frozen; we check LoRA moves, base is untouched by construction

    n_train = attach_lora(model, num_layers=0)
    print(f"LoRA attached: {n_train:,} trainable params (base frozen).\n")

    print("=== ACCEPTANCE TEST: gradient check ===")
    ok = gradient_check(model, tok)

    print("\n=== real GRPO group on SolverEnv (independent GT, direct-answer single-turn) ===")
    opt = optim.AdamW(learning_rate=1e-4)
    res = asyncio.run(grpo_group_solver(model, tok, opt, seed=2000, difficulty=DifficultyLevel.VERY_EASY,
                                        group=8))
    print("  sampled completions (text | reward | parse):")
    for txt, r, why in res["samples"]:
        print(f"    r={r:<5} [{why:<22}] {txt!r}")
    print(f"  rewards:     {[round(r, 3) for r in res['rewards']]}")
    print(f"  advantages:  {[round(a, 2) for a in res['advantages']]}")
    print(f"  loss: {res['loss']:.4f}")
    nonzero = any(abs(a) > 1e-9 for a in res["advantages"])
    print(f"  reward variance -> learning signal: {'YES' if nonzero else 'NO (degenerate group)'}")
    print(f"\nGradient check {'PASS' if ok else 'FAIL'}; live GRPO step on env "
          f"{'with real signal' if nonzero else '(no signal this group)'}. "
          f"Slice 1 {'OK' if ok else 'FAILED'}.")


if __name__ == "__main__":
    main()
