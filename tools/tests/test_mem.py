"""Tests for llm-mem. Expected values come from the models' real checkpoints."""

import pytest
from llm_tools import mem
from llm_tools.mem import GIB, ModelConfig

# Trimmed config.json contents from Hugging Face.
QWEN3_0_6B = {
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "vocab_size": 151936,
    "tie_word_embeddings": True,
}
QWEN3_1_7B = {**QWEN3_0_6B, "hidden_size": 2048, "intermediate_size": 6144}
QWEN3_8B = {
    "hidden_size": 4096,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 12288,
    "vocab_size": 151936,
    "tie_word_embeddings": False,
}
# Plain multi-head attention, no head_dim / num_key_value_heads keys (like Llama-2-7B).
LLAMA2_7B = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "intermediate_size": 11008,
    "vocab_size": 32000,
}


# --- ModelConfig -----------------------------------------------------------------------


def test_config_defaults_for_mha_models():
    cfg = ModelConfig.from_dict(LLAMA2_7B)
    assert cfg.num_kv_heads == 32  # no GQA: one KV head per attention head
    assert cfg.head_dim == 128  # 4096 / 32
    assert cfg.tie_word_embeddings is False


def test_config_reads_nested_text_config():
    cfg = ModelConfig.from_dict({"text_config": QWEN3_8B, "vision_config": {}})
    assert cfg.num_layers == 36


# --- estimate_params ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        # Qwen3-8B: safetensors total_size 16,381,470,720 bytes / 2 bytes (bf16)
        (QWEN3_8B, 8_190_735_360),
        # Qwen3-0.6B / 1.7B tie the embeddings. Careful: their safetensors files still
        # store a copy of lm_head (751.6M / 2.03B), but the model has only these
        # unique parameters, and that's what occupies GPU memory once loaded.
        (QWEN3_0_6B, 596_049_920),
        (QWEN3_1_7B, 1_720_574_976),
        # Llama-2-7B: the well-known 6,738,415,616
        (LLAMA2_7B, 6_738_415_616),
    ],
    ids=["qwen3-8b", "qwen3-0.6b", "qwen3-1.7b", "llama2-7b"],
)
def test_estimate_params(config, expected):
    got = mem.estimate_params(ModelConfig.from_dict(config))
    assert got == pytest.approx(expected, rel=0.01)


def test_tied_embeddings_save_one_vocab_matrix():
    untied = ModelConfig.from_dict({**QWEN3_0_6B, "tie_word_embeddings": False})
    tied = ModelConfig.from_dict(QWEN3_0_6B)
    saved = mem.estimate_params(untied) - mem.estimate_params(tied)
    assert saved == 151936 * 1024


# --- weight_bytes ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [("fp32", 4e9), ("bf16", 2e9), ("fp16", 2e9), ("fp8", 1e9), ("int8", 1e9), ("int4", 0.5e9)],
)
def test_weight_bytes(dtype, expected):
    assert mem.weight_bytes(1_000_000_000, dtype) == pytest.approx(expected)


def test_weight_bytes_unknown_dtype():
    with pytest.raises(ValueError):
        mem.weight_bytes(1_000, "int3")


# --- kv_bytes_per_token ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "kv_dtype", "expected"),
    [
        (QWEN3_8B, "bf16", 147_456),  # 144 KiB, the number from PLAN.md
        (QWEN3_8B, "fp8", 73_728),  # --kv-cache-dtype fp8 halves it
        (QWEN3_0_6B, "bf16", 114_688),  # 112 KiB, matches vLLM's 36,864 tokens in 3.94 GiB
        (LLAMA2_7B, "bf16", 524_288),  # 512 KiB: no GQA, so 4x Qwen3-8B per layer
    ],
    ids=["qwen3-8b-bf16", "qwen3-8b-fp8", "qwen3-0.6b-bf16", "llama2-7b-bf16"],
)
def test_kv_bytes_per_token(config, kv_dtype, expected):
    assert mem.kv_bytes_per_token(ModelConfig.from_dict(config), kv_dtype) == expected


# --- max_kv_tokens -----------------------------------------------------------------------


def test_max_kv_tokens_simple():
    # 10 GiB x 0.9 = 9 GiB; minus 5 GiB weights, 1 GiB overhead -> 3 GiB of KV cache
    got = mem.max_kv_tokens(10 * GIB, 0.9, 5 * GIB, 1 * GIB, 147_456)
    assert got == (3 * GIB) // 147_456


def test_max_kv_tokens_returns_int():
    got = mem.max_kv_tokens(12 * GIB, 0.9, 5.7e9, 1 * GIB, 147_456)
    assert isinstance(got, int)


def test_max_kv_tokens_model_does_not_fit():
    # 16 GB of bf16 weights on a 12 GiB GPU
    assert mem.max_kv_tokens(12 * GIB, 0.9, 16.4e9, 1 * GIB, 147_456) == 0


# --- end to end --------------------------------------------------------------------------


def test_estimate_qwen3_8b_awq_on_rtx5070():
    """~5.7 GB of AWQ weights on 12 GiB x 0.9 leaves ~4.5 GiB, i.e. ~32k tokens of KV cache.

    (PLAN.md 3.1 says ~25k because it assumes the Windows desktop already holds ~1.5 GB of
    VRAM. The M1 DoD is to check which one vLLM's startup log agrees with.)
    """
    cfg = ModelConfig.from_dict(QWEN3_8B)
    kv_tok = mem.kv_bytes_per_token(cfg, "bf16")
    tokens = mem.max_kv_tokens(12 * GIB, 0.9, 5.7e9, 1 * GIB, kv_tok)
    assert 30_000 < tokens < 35_000


def test_cli_with_local_config(tmp_path, capsys):
    import json

    (tmp_path / "config.json").write_text(json.dumps(QWEN3_8B))
    code = mem.main([str(tmp_path), "--dtype", "int4", "--gpu-mem", "16"])
    out = capsys.readouterr().out
    assert code == 0
    assert "144.0 KiB" in out
    assert "max concurrency" in out


def test_quant_method():
    assert mem.quant_method(QWEN3_8B) is None
    assert mem.quant_method({**QWEN3_8B, "quantization_config": {"quant_method": "awq"}}) == "awq"
    nested = {"text_config": {**QWEN3_8B, "quantization_config": {"quant_method": "fp8"}}}
    assert mem.quant_method(nested) == "fp8"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"torch_dtype": "bfloat16"}, "bf16"),
        ({"torch_dtype": "float16"}, "fp16"),
        ({"dtype": "float32"}, "fp32"),
        ({}, "bf16"),
    ],
)
def test_config_dtype(raw, expected):
    assert mem.config_dtype(raw) == expected


def test_auto_dtype_uses_checkpoint_size_for_quantized_models(tmp_path, capsys):
    import json

    config = {**QWEN3_8B, "quantization_config": {"quant_method": "awq"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model-00001.safetensors").write_bytes(b"\0" * 3 * 1024**2)
    (tmp_path / "model-00002.safetensors").write_bytes(b"\0" * 1 * 1024**2)
    assert mem.checkpoint_bytes(str(tmp_path)) == 4 * 1024**2

    assert mem.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "0.00 GiB (awq checkpoint size)" in out


def test_auto_dtype_uses_formula_for_unquantized_models(tmp_path, capsys):
    import json

    (tmp_path / "config.json").write_text(json.dumps({**QWEN3_8B, "torch_dtype": "bfloat16"}))
    assert mem.main([str(tmp_path)]) == 0
    assert "15.26 GiB (bf16, params x bytes)" in capsys.readouterr().out
