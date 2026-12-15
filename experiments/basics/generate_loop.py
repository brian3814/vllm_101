"""Hand-written generate loop with and without a KV cache (M1).

Run:
    uv run --no-sync python experiments/basics/generate_loop.py   # 500 prompt + 1000 new
    uv run --no-sync python experiments/basics/generate_loop.py --prompt-tokens 3000

The script compares both loops' tokens with `model.generate(do_sample=False)`, prints
latency stats, and saves a per-token latency plot to experiments/outputs/.

About "matches": the comparison covers model.generate's output, which stops at the
end-of-sequence token (our loops keep going past it unless --stop-at-eos). The KV-cache
loop should match it exactly. The no-cache loop
may drift apart after some tokens on long prompts even when it is correct: recomputing
the whole sequence runs different matrix shapes, so bf16 rounding differs slightly and
an argmax between two near-tied tokens can flip. Matching the first dozens of tokens is
what to check. (This is also why "deterministic" LLM serving is harder than it sounds.)

What the plot shows:
  - No cache: every step re-runs the model over the whole sequence, so step cost grows
    with sequence length, and total work is O(n^2) in the number of tokens.
  - KV cache: step 0 (prefill) processes the whole prompt, like a no-cache step. Every
    later step (decode) feeds a single token, and attention reads the cached K/V of the
    past instead of recomputing it, so steps stay flat and cheap.
  - A long prompt makes every no-cache step expensive, but only the cached loop's first
    step. At small sizes (0.6B model, short prompt) both look the same: per-step time is
    dominated by Python and kernel-launch overhead, not by math. That overhead is what
    vLLM removes with CUDA graphs.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# The no-cache loop runs a slightly longer sequence every step, so every activation has a
# new shape. PyTorch's caching allocator then keeps reserving fresh blocks that are each a
# little too small to reuse: reserved memory grew to 18 GiB in 300 steps (with only
# 1.3 GiB actually in use) and the run hit CUDA OOM. Expandable segments let the allocator
# grow and reuse one region instead. Must be set before torch initializes CUDA.
# (vLLM sidesteps this class of problem: KV cache in preallocated fixed-size blocks,
# and fixed batch shapes captured in CUDA graphs.)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FILLER = (
    "vLLM is a fast and easy-to-use library for LLM inference and serving. "
    "It uses PagedAttention to manage the key and value cache efficiently. "
)


@contextmanager
def step_timer(latencies: list[float]) -> Iterator[None]:
    """Append the wall time (ms) of the block to `latencies`.

    GPU work is asynchronous: without synchronize() you would time the kernel *launch*,
    not the computation. So: sync, start clock, run, sync, stop clock.
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    latencies.append((time.perf_counter() - start) * 1000)


# --- the two loops (greedy decoding) ------------------------------------------------------


@torch.no_grad()
def generate_no_cache(
    model, input_ids: torch.Tensor, max_new_tokens: int, eos_ids: set[int]
) -> tuple[list[int], list[float]]:
    """Every step feeds the WHOLE sequence so far through the model.

    input_ids: shape (1, prompt_len), on the model's device.
    Returns (new token ids, per-step latency in ms). Stops after an eos token.
    """
    ids = input_ids
    tokens: list[int] = []
    latencies: list[float] = []
    for _ in range(max_new_tokens):
        with step_timer(latencies):
            # The transformer layers run over ALL seq_len positions every step: the K/V
            # of the earlier tokens are recomputed from scratch each time. That's the waste
            # a KV cache removes. logits_to_keep=1 only skips the final vocab projection
            # for earlier positions (model.generate does the same); logits: (1, 1, vocab).
            logits = model(ids, use_cache=False, logits_to_keep=1).logits
            next_id = logits[:, -1].argmax(dim=-1, keepdim=True)  # (1, 1)
            ids = torch.cat([ids, next_id], dim=1)
        tokens.append(int(next_id))
        if tokens[-1] in eos_ids:
            break
    return tokens, latencies


@torch.no_grad()
def generate_with_cache(
    model, input_ids: torch.Tensor, max_new_tokens: int, eos_ids: set[int]
) -> tuple[list[int], list[float]]:
    """Step 0 (prefill) runs the full prompt once and keeps the K/V of every layer;
    every later step (decode) feeds only the ONE newest token plus that cache.

    Note: transformers 5.x calls the cache `cache`; older versions and most tutorials
    call it `past_key_values`.
    """
    tokens: list[int] = []
    latencies: list[float] = []
    cache = None  # filled by the prefill step
    step_input = input_ids  # prefill: the whole prompt; decode: just the newest token
    for _ in range(max_new_tokens):
        with step_timer(latencies):
            # Prefill: (1, prompt_len) in -> K/V for all prompt tokens stored in `cache`.
            # Decode: (1, 1) in -> attention of the new token's query against all cached
            # keys/values; its own K/V get appended to the cache.
            out = model(step_input, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
            step_input = out.logits[:, -1].argmax(dim=-1, keepdim=True)  # (1, 1)
        tokens.append(int(step_input))
        if tokens[-1] in eos_ids:
            break
    print(describe_cache(cache, input_ids.shape[1] + len(tokens) - 1))
    return tokens, latencies


def describe_cache(cache, seq_len: int) -> str:
    """Measure the real KV cache and compare it with llm-mem's formula."""
    tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    total = sum(t.numel() * t.element_size() for t in tensors)
    k = tensors[0]  # (batch, kv_heads, seq_len, head_dim)
    return (
        f"KV cache: {len(cache.layers)} layers x K,V of shape {tuple(k.shape)} {k.dtype} = "
        f"{total / 2**20:.1f} MiB for {seq_len} tokens = {total / seq_len / 1024:.1f} KiB/token"
    )


# --- harness ---------------------------------------------------------------------------------


def build_prompt(tokenizer, prompt_tokens: int) -> str:
    """A chat-formatted prompt padded with filler text to roughly `prompt_tokens` tokens."""
    question = "Summarize the text above in one paragraph."
    filler = ""
    while len(tokenizer(filler).input_ids) < prompt_tokens:
        filler += FILLER
    messages = [{"role": "user", "content": f"{filler}\n\n{question}".strip()}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def summarize(name: str, latencies: list[float]) -> str:
    decode = latencies[1:] or [float("nan")]
    return (
        f"{name:<10} steps {len(latencies):>4}  first {latencies[0]:7.1f} ms  "
        f"decode median {statistics.median(decode):6.1f} ms  total {sum(latencies) / 1000:6.2f} s"
    )


def rolling_median(values: list[float], window: int) -> list[float]:
    half = window // 2
    return [statistics.median(values[max(0, i - half) : i + half + 1]) for i in range(len(values))]


def plot(results: dict[str, list[float]], prompt_len: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for (name, latencies), color in zip(results.items(), ["tab:blue", "tab:orange"], strict=False):
        steps = range(len(latencies))
        # Raw steps are noisy (WSL / Windows scheduling spikes); a rolling median shows the trend.
        ax.plot(steps, latencies, color=color, linewidth=0.5, alpha=0.3)
        ax.plot(steps, rolling_median(latencies, 25), color=color, linewidth=2, label=name)
    ax.set_xlabel("generated token index")
    ax.set_ylabel("step latency (ms)")
    ax.set_title(f"{MODEL_ID}: per-token latency, prompt {prompt_len} tokens")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate loop, with/without KV cache")
    parser.add_argument("--prompt-tokens", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    parser.add_argument(
        "--stop-at-eos",
        action="store_true",
        help="stop at end-of-sequence (default: keep going, like `vllm bench --ignore-eos`, "
        "so every run generates the same number of tokens and the growth is visible)",
    )
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
    model.eval()

    prompt = build_prompt(tokenizer, args.prompt_tokens)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if args.stop_at_eos else set()
    prompt_len = input_ids.shape[1]
    print(f"prompt: {prompt_len} tokens, up to {args.max_new_tokens} new tokens\n")

    # Reference output from Hugging Face (also warms up CUDA kernels before timing).
    reference = model.generate(
        input_ids, max_new_tokens=args.max_new_tokens, do_sample=False, top_p=None, top_k=None
    )[0, prompt_len:].tolist()

    results: dict[str, list[float]] = {}
    tokens: list[int] = []
    for name, fn in [("no cache", generate_no_cache), ("KV cache", generate_with_cache)]:
        tokens, latencies = fn(model, input_ids, args.max_new_tokens, eos_ids)
        same = next(
            (i for i, (a, b) in enumerate(zip(tokens, reference, strict=False)) if a != b),
            min(len(tokens), len(reference)),
        )
        match = "all" if tokens == reference else f"first {same}/{len(reference)}"
        print(summarize(name, latencies) + f"  ({match} tokens match model.generate)")
        results[name] = latencies

    print("\noutput:", tokenizer.decode(tokens, skip_special_tokens=True)[:300])
    path = OUTPUT_DIR / f"m1_kv_cache_latency_p{prompt_len}.png"
    plot(results, prompt_len, path)
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
