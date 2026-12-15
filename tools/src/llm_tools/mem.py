"""llm-mem: estimate GPU memory for serving a decoder-only LLM.

Reads a model's config.json (local path or Hugging Face repo id) and prints:
  - parameter count and weight memory
  - KV cache bytes per token / per sequence
  - how many tokens / concurrent sequences fit in the KV cache budget

    uv run llm-mem Qwen/Qwen3-8B-AWQ --gpu-mem 12 --util 0.9 --context 4096
    uv run llm-mem Qwen/Qwen3-8B --dtype int4 --gpu-mem 16   # formula only: params x 0.5

The model is a Llama/Qwen-style dense decoder (GQA attention + SwiGLU MLP). MoE models
and quantization overheads (scales, unquantized embeddings) are not modeled.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3
KIB = 1024

# Bytes per value for each dtype. int4 is 0.5: two weights per byte (ignoring the
# small overhead of quantization scales / zero points).
DTYPE_BYTES: dict[str, float] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ModelConfig:
    """The subset of a Hugging Face config.json that memory estimates need."""

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    attention_bias: bool = False

    @classmethod
    def from_dict(cls, cfg: dict) -> ModelConfig:
        # Multimodal configs nest the language model under "text_config".
        cfg = cfg.get("text_config", cfg)
        heads = cfg["num_attention_heads"]
        return cls(
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_hidden_layers"],
            num_attention_heads=heads,
            # Older (MHA) models omit num_key_value_heads: every head has its own K/V.
            num_kv_heads=cfg.get("num_key_value_heads") or heads,
            # Many models omit head_dim: it is then hidden_size / num_attention_heads.
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // heads,
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            tie_word_embeddings=cfg.get("tie_word_embeddings", False),
            attention_bias=cfg.get("attention_bias", False),
        )


# --- the formulas -------------------------------------------------------------------------


def estimate_params(cfg: ModelConfig) -> int:
    """Count the parameters of a Llama/Qwen-style dense decoder from its config.

    Check: Qwen3-8B gives 8,190,735,360, exactly its safetensors total_size / 2 (bf16).
    """
    h, d = cfg.hidden_size, cfg.head_dim
    q_dim = cfg.num_attention_heads * d  # all query heads side by side
    kv_dim = cfg.num_kv_heads * d  # GQA: fewer K/V heads than Q heads

    # Attention: four projections. K and V are narrower than Q under GQA: Qwen3-8B has
    # 32 query heads but only 8 KV heads, so k_proj and v_proj are 1/4 the size of q_proj.
    attention = h * q_dim + 2 * h * kv_dim + q_dim * h  # q_proj, k_proj + v_proj, o_proj
    if cfg.attention_bias:
        attention += q_dim + 2 * kv_dim

    # SwiGLU MLP: out = down(silu(gate(x)) * up(x)): three matrices, two of them h x i.
    mlp = 3 * h * cfg.intermediate_size

    # RMSNorm weights are vectors: one before attention, one before the MLP. Qwen3 also
    # normalizes q and k per head (q_norm, k_norm, length head_dim each). Tiny, but free
    # to include.
    norms = 2 * h + 2 * d

    per_layer = attention + mlp + norms

    # Embedding: one hidden-size vector per vocab entry. lm_head maps hidden -> vocab with
    # the same shape; when tied, it reuses the embedding matrix. With a 152k vocab that
    # matters: for Qwen3-0.6B the embedding alone is 155.6M of its 596M parameters.
    embedding = cfg.vocab_size * h
    lm_head = 0 if cfg.tie_word_embeddings else cfg.vocab_size * h
    final_norm = h

    return cfg.num_layers * per_layer + embedding + lm_head + final_norm


def weight_bytes(num_params: int, dtype: str) -> float:
    """Memory needed to hold the weights in `dtype` (a key of DTYPE_BYTES).

    Real INT4 checkpoints are bigger than params x 0.5. Qwen3-8B-AWQ is ~5.7 GB, not
    4.1 GB: AWQ quantizes only the linear layers inside the transformer blocks and keeps
    the embedding and lm_head in fp16 (2 x 151936 x 4096 x 2 bytes = 2.5 GB, more than
    a third of the file), plus a scale and zero point per group of 128 weights.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r}, expected one of {sorted(DTYPE_BYTES)}")
    return num_params * DTYPE_BYTES[dtype]


def kv_bytes_per_token(cfg: ModelConfig, kv_dtype: str) -> float:
    """KV cache bytes one token occupies, across all layers.

    Every layer keeps, for every past token, one K vector and one V vector per KV head:
        2 (K and V) x layers x kv_heads x head_dim x bytes
    Qwen3-8B, bf16: 2 x 36 x 8 x 128 x 2 = 147,456 bytes = 144 KiB.

    It is num_kv_heads, not num_attention_heads, because under GQA several query heads
    share one K/V head; only the shared K/V heads are stored. Qwen3-8B (32 Q heads, 8 KV
    heads) needs 4x less KV cache than the same model with plain multi-head attention:
    that is why GQA became standard, since KV cache is what limits concurrency.
    """
    return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * DTYPE_BYTES[kv_dtype]


def max_kv_tokens(
    gpu_bytes: float,
    gpu_mem_util: float,
    weights: float,
    overhead: float,
    kv_per_token: float,
) -> int:
    """How many tokens fit in the KV cache (summed over all running sequences).

    vLLM claims gpu_bytes x gpu_mem_util, loads the weights, measures peak activation
    memory with a dummy forward pass (plus CUDA graphs and the CUDA context: `overhead`
    here), and turns everything left into fixed-size KV cache blocks.
    """
    kv_budget = gpu_bytes * gpu_mem_util - weights - overhead
    if kv_budget <= 0:
        return 0  # the model doesn't fit at all
    return int(kv_budget // kv_per_token)


# --- config loading and CLI ---------------------------------------------------------------


def _hf_token() -> str | None:
    if token := os.environ.get("HF_TOKEN"):
        return token
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    return token_file.read_text().strip() if token_file.is_file() else None


class ModelAccessError(Exception):
    pass


def _hub_open(model: str, filename: str, method: str = "GET"):
    url = f"https://huggingface.co/{model}/resolve/main/{filename}"
    request = urllib.request.Request(url, method=method)
    if token := _hf_token():
        request.add_header("Authorization", f"Bearer {token}")
    try:
        return urllib.request.urlopen(request, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ModelAccessError(
                f"{model} is gated: accept its license at https://huggingface.co/{model} "
                "(logged in with `hf auth login`), or use an ungated mirror such as unsloth/..."
            ) from exc
        if exc.code == 404:
            raise FileNotFoundError(f"{model}: {filename} not found on the Hub") from exc
        raise


def load_config(model: str) -> dict:
    """`model` is a path to config.json, a directory containing it, or an HF repo id."""
    path = Path(model)
    if path.is_dir():
        path = path / "config.json"
    if path.is_file():
        return json.loads(path.read_text())
    with _hub_open(model, "config.json") as response:
        return json.loads(response.read())


def quant_method(raw_cfg: dict) -> str | None:
    """'awq', 'gptq', 'fp8', ... for pre-quantized checkpoints, else None."""
    for cfg in (raw_cfg, raw_cfg.get("text_config", {})):
        if qc := cfg.get("quantization_config"):
            return qc.get("quant_method", "unknown")
    return None


def config_dtype(raw_cfg: dict) -> str:
    """Map config.json's torch_dtype (or newer `dtype`) to a DTYPE_BYTES key."""
    cfg = raw_cfg.get("text_config", raw_cfg)
    name = cfg.get("torch_dtype") or cfg.get("dtype") or raw_cfg.get("torch_dtype") or "bfloat16"
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(name, "bf16")


def checkpoint_bytes(model: str) -> int | None:
    """Total size of the model's safetensors weights, or None if it can't be found.

    Used for quantized checkpoints, where params x bytes-per-param is misleading: AWQ /
    GPTQ / FP8 keep embeddings, lm_head and norms in 16-bit and add scales, so the real
    size is what the GPU has to hold. (Not used for tied-embedding bf16 models: some, like
    Qwen3-0.6B, store an extra lm_head copy in the file that is never loaded twice.)
    """
    path = Path(model)
    if path.is_file():
        path = path.parent
    if path.is_dir():
        files = list(path.glob("*.safetensors"))
        return sum(f.stat().st_size for f in files) if files else None
    try:
        with _hub_open(model, "model.safetensors.index.json") as response:
            return int(json.loads(response.read())["metadata"]["total_size"])
    except FileNotFoundError:
        pass
    try:  # single-file checkpoint: the Hub reports the LFS file size on a HEAD request
        with _hub_open(model, "model.safetensors", method="HEAD") as response:
            size = response.headers.get("X-Linked-Size") or response.headers.get("Content-Length")
            return int(size) if size else None
    except FileNotFoundError:
        return None


@dataclass
class Estimate:
    params: int
    weights: float
    kv_per_token: float
    kv_per_seq: float
    kv_budget: float
    max_tokens: int
    max_seqs: int


def estimate(
    cfg: ModelConfig,
    dtype: str,
    kv_dtype: str,
    gpu_mem_gib: float,
    gpu_mem_util: float,
    overhead_gib: float,
    context: int,
    weights_override: float | None = None,
) -> Estimate:
    params = estimate_params(cfg)
    weights = weights_override if weights_override is not None else weight_bytes(params, dtype)
    kv_tok = kv_bytes_per_token(cfg, kv_dtype)
    overhead = overhead_gib * GIB
    tokens = max_kv_tokens(gpu_mem_gib * GIB, gpu_mem_util, weights, overhead, kv_tok)
    return Estimate(
        params=params,
        weights=weights,
        kv_per_token=kv_tok,
        kv_per_seq=kv_tok * context,
        kv_budget=max(0.0, gpu_mem_gib * GIB * gpu_mem_util - weights - overhead),
        max_tokens=tokens,
        max_seqs=tokens // context,
    )


def format_estimate(model: str, e: Estimate, args: argparse.Namespace, weights_label: str) -> str:
    lines = [
        f"model            {model}",
        f"parameters       {e.params / 1e9:.2f} B",
        f"weights          {e.weights / GIB:.2f} GiB ({weights_label})",
        f"KV per token     {e.kv_per_token / KIB:.1f} KiB ({args.kv_dtype})",
        f"KV per sequence  {e.kv_per_seq / GIB:.2f} GiB at {args.context} tokens",
        "",
        f"GPU budget       {args.gpu_mem} GiB x {args.util} = {args.gpu_mem * args.util:.2f} GiB"
        f" (overhead {args.overhead} GiB)",
        f"KV cache budget  {e.kv_budget / GIB:.2f} GiB",
        f"max KV tokens    {e.max_tokens:,}",
        f"max concurrency  {e.max_seqs} sequences x {args.context} tokens",
    ]
    if e.max_tokens == 0:
        lines.append("\n!! weights + overhead exceed the GPU budget: the model does not fit")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate GPU memory for serving an LLM.")
    parser.add_argument("model", help="HF repo id, or a path to config.json / its directory")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", *DTYPE_BYTES],
        help="weight dtype. auto: real checkpoint size for quantized models (AWQ/GPTQ/FP8), "
        "else the config's torch_dtype. An explicit dtype always uses params x bytes.",
    )
    parser.add_argument("--kv-dtype", default="bf16", choices=DTYPE_BYTES)
    parser.add_argument("--gpu-mem", type=float, default=12.0, help="GPU memory in GiB")
    parser.add_argument("--util", type=float, default=0.9, help="--gpu-memory-utilization")
    parser.add_argument(
        "--overhead", type=float, default=1.0, help="activations + CUDA graphs + context, GiB"
    )
    parser.add_argument("--context", type=int, default=4096, help="tokens per sequence")
    args = parser.parse_args(argv)

    try:
        raw = load_config(args.model)
        cfg = ModelConfig.from_dict(raw)
        dtype, override, label = args.dtype, None, args.dtype
        if dtype == "auto":
            method = quant_method(raw)
            size = checkpoint_bytes(args.model) if method else None
            if size is not None:
                dtype, override, label = "bf16", float(size), f"{method} checkpoint size"
            else:
                dtype = config_dtype(raw)
                label = f"{dtype}, params x bytes"
    except (ModelAccessError, FileNotFoundError) as exc:
        print(f"llm-mem: {exc}", file=sys.stderr)
        return 1

    result = estimate(
        cfg, dtype, args.kv_dtype, args.gpu_mem, args.util, args.overhead, args.context, override
    )
    print(format_estimate(args.model, result, args, label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
