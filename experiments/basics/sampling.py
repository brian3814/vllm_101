"""Sampling on raw logits: greedy, temperature, top-k, top-p, repetition penalty.

    uv run --no-sync python experiments/basics/sampling.py
loads Qwen3-0.6B and shows how each setting reshapes the next-token distribution for a
real prompt. The order matches vLLM / HF: penalties -> temperature -> top-k -> top-p ->
softmax -> draw.

Conventions: `logits` is a 1-D float tensor of shape (vocab_size,). Filters return a
new tensor where removed tokens are set to -inf (so softmax gives them probability 0);
they never modify their input.
"""

from __future__ import annotations

from typing import Any

import torch

NEG_INF = float("-inf")


def greedy(logits: torch.Tensor) -> int:
    """Return the id of the highest-scoring token (what temperature=0 means in the API)."""
    return int(torch.argmax(logits))


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by 1 / temperature (temperature > 0).

    softmax(z / T): dividing by T < 1 stretches the gaps between logits, so the top token
    takes almost all the probability (T -> 0 becomes greedy). T > 1 shrinks the gaps and
    the distribution flattens toward uniform (T -> inf: every token equally likely).
    The ranking of tokens never changes, only how peaked the distribution is.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy() for temperature 0")
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest logits, set the rest to -inf. k <= 0 means "disabled".

    A fixed-size cutoff: it ignores how confident the model is. With k=50 a confident
    model still gets 49 bad candidates, and an uncertain one gets cut off too early.
    """
    if k <= 0 or k >= logits.numel():
        return logits.clone()
    kth_largest = torch.topk(logits, k).values[-1]
    # Ties with the k-th value are kept too, so slightly more than k tokens can survive.
    return logits.masked_fill(logits < kth_largest, NEG_INF)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep the smallest set of most likely tokens whose total
    probability is >= p; set the rest to -inf. Always keep at least the top token.
    p >= 1.0 means "disabled".

    Unlike top-k, the cutoff adapts: when the model is sure ("Paris": 0.63) a handful of
    tokens reach p; when it is unsure, many more do.
    """
    if p >= 1.0:
        return logits.clone()
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Remove a token if the tokens BEFORE it already reach p. Using (cumulative - own prob)
    # keeps the token that crosses the threshold, and never removes the top token
    # (its "before" sum is 0).
    remove_sorted = (cumulative - sorted_probs) >= p
    # Map the decision from sorted order back to token ids.
    remove = torch.zeros_like(remove_sorted).scatter(0, sorted_ids, remove_sorted)
    return logits.masked_fill(remove, NEG_INF)


def apply_repetition_penalty(
    logits: torch.Tensor, previous_tokens: list[int], penalty: float
) -> torch.Tensor:
    """Make already-generated tokens less likely (the Hugging Face / CTRL rule).

    For each distinct token id in previous_tokens: if its logit is > 0 divide it by
    `penalty`, otherwise multiply it by `penalty`. Always dividing would be wrong for
    negative logits: -2 / 1.5 = -1.33 is *larger*, which would make the token MORE likely.
    Each token is penalized once, however many times it appeared (vLLM's separate
    frequency_penalty is the one that scales with the count).
    """
    out = logits.clone()
    if penalty == 1.0 or not previous_tokens:
        return out
    ids = torch.tensor(sorted(set(previous_tokens)), dtype=torch.long)
    seen = out[ids]
    out[ids] = torch.where(seen > 0, seen / penalty, seen * penalty)
    return out


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    """Pick the next token the way vLLM / HF do: temperature -> top-k -> top-p -> draw.

    Temperature goes first because it changes the probabilities that top-p looks at:
    a low temperature makes the nucleus smaller.
    """
    if temperature == 0:
        return greedy(logits)
    filtered = top_p_filter(top_k_filter(apply_temperature(logits, temperature), top_k), top_p)
    probs = torch.softmax(filtered, dim=-1)  # -inf -> probability exactly 0
    return int(torch.multinomial(probs, num_samples=1, generator=generator))


# --- demo -------------------------------------------------------------------------------------

DEMO_SETTINGS: list[tuple[str, dict[str, Any]]] = [
    ("raw (T=1.0)", dict(temperature=1.0)),
    ("T=0.3", dict(temperature=0.3)),
    ("T=1.5", dict(temperature=1.5)),
    ("top_k=5", dict(temperature=1.0, top_k=5)),
    ("top_p=0.9", dict(temperature=1.0, top_p=0.9)),
]


def filtered_probs(logits: torch.Tensor, temperature: float, top_k: int = 0, top_p: float = 1.0):
    scaled = apply_temperature(logits, temperature)
    return torch.softmax(top_p_filter(top_k_filter(scaled, top_k), top_p), dim=-1)


def demo(model_id: str = "Qwen/Qwen3-0.6B", prompt: str = "The capital of France is") -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        logits = model(input_ids).logits[0, -1].float().cpu()

    print(f"prompt: {prompt!r}\ngreedy next token: {tokenizer.decode(greedy(logits))!r}\n")
    for name, settings in DEMO_SETTINGS:
        probs = filtered_probs(logits, **settings)
        kept = int((probs > 0).sum())
        top = torch.topk(probs, 5)
        shown = ", ".join(
            f"{tokenizer.decode(int(i))!r}:{float(pr):.2f}"
            for pr, i in zip(top.values, top.indices, strict=True)
        )
        print(f"{name:<12} tokens kept {kept:>6}  top-5: {shown}")


if __name__ == "__main__":
    demo()
