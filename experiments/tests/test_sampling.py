"""Tests for experiments/basics/sampling.py. Needs torch, so CI (no torch) skips this file."""

import math

import pytest

torch = pytest.importorskip("torch")

from basics import sampling  # noqa: E402

NEG_INF = float("-inf")


def logits_from_probs(probs):
    return torch.log(torch.tensor(probs, dtype=torch.float32))


def test_greedy():
    assert sampling.greedy(torch.tensor([0.1, 2.0, -1.0, 1.9])) == 1


# --- temperature -------------------------------------------------------------------------


def test_temperature_scales_logits():
    logits = torch.tensor([1.0, 2.0, -3.0])
    assert torch.allclose(sampling.apply_temperature(logits, 0.5), torch.tensor([2.0, 4.0, -6.0]))


def test_low_temperature_sharpens_high_flattens():
    logits = torch.tensor([2.0, 1.0, 0.0])
    p_max = {
        t: float(torch.softmax(sampling.apply_temperature(logits, t), -1).max())
        for t in (0.3, 1.0, 3.0)
    }
    assert p_max[0.3] > p_max[1.0] > p_max[3.0]


# --- top-k -------------------------------------------------------------------------------


def test_top_k_keeps_k_largest():
    out = sampling.top_k_filter(torch.tensor([1.0, 3.0, 2.0, 0.0]), 2)
    assert out.tolist() == [NEG_INF, 3.0, 2.0, NEG_INF]


@pytest.mark.parametrize("k", [0, 4, 100])
def test_top_k_disabled_or_larger_than_vocab(k):
    logits = torch.tensor([1.0, 3.0, 2.0, 0.0])
    assert torch.equal(sampling.top_k_filter(logits, k), logits)


def test_top_k_does_not_modify_input():
    logits = torch.tensor([1.0, 3.0, 2.0, 0.0])
    sampling.top_k_filter(logits, 1)
    assert logits.tolist() == [1.0, 3.0, 2.0, 0.0]


# --- top-p -------------------------------------------------------------------------------

# Deliberately unsorted: token 1 is the most likely, then 3, 0, 2.
PROBS = [0.15, 0.5, 0.05, 0.3]


@pytest.mark.parametrize(
    ("p", "kept"),
    [
        (0.01, {1}),  # always keep at least the top token
        (0.45, {1}),  # 0.5 alone already reaches 0.45
        (0.75, {1, 3}),  # 0.5 + 0.3 = 0.8 >= 0.75
        (0.9, {1, 3, 0}),  # 0.5 + 0.3 + 0.15 = 0.95 >= 0.9
        (0.99, {0, 1, 2, 3}),
    ],
)
def test_top_p_keeps_smallest_nucleus(p, kept):
    out = sampling.top_p_filter(logits_from_probs(PROBS), p)
    got = {i for i, v in enumerate(out.tolist()) if v != NEG_INF}
    assert got == kept


def test_top_p_disabled():
    logits = logits_from_probs(PROBS)
    assert torch.equal(sampling.top_p_filter(logits, 1.0), logits)


def test_top_p_keeps_original_values():
    logits = logits_from_probs(PROBS)
    out = sampling.top_p_filter(logits, 0.75)
    assert out[1] == logits[1] and out[3] == logits[3]


# --- repetition penalty ------------------------------------------------------------------


def test_repetition_penalty():
    logits = torch.tensor([2.0, -1.0, 0.5])
    out = sampling.apply_repetition_penalty(logits, [0, 1, 1], 2.0)
    assert out.tolist() == [1.0, -2.0, 0.5]
    assert logits.tolist() == [2.0, -1.0, 0.5]  # input untouched


def test_repetition_penalty_one_is_noop():
    logits = torch.tensor([2.0, -1.0, 0.5])
    assert torch.equal(sampling.apply_repetition_penalty(logits, [0, 1], 1.0), logits)


# --- sample ------------------------------------------------------------------------------


def test_sample_temperature_zero_is_greedy():
    assert sampling.sample(logits_from_probs(PROBS), temperature=0) == 1


def test_sample_top_k_one_is_greedy():
    gen = torch.Generator().manual_seed(0)
    draws = {sampling.sample(logits_from_probs(PROBS), top_k=1, generator=gen) for _ in range(50)}
    assert draws == {1}


def test_sample_never_picks_filtered_tokens():
    gen = torch.Generator().manual_seed(0)
    draws = {
        sampling.sample(logits_from_probs(PROBS), top_p=0.75, generator=gen) for _ in range(300)
    }
    assert draws == {1, 3}


def test_sample_matches_distribution():
    gen = torch.Generator().manual_seed(0)
    n = 4000
    draws = [sampling.sample(logits_from_probs(PROBS), generator=gen) for _ in range(n)]
    for token, p in enumerate(PROBS):
        freq = draws.count(token) / n
        assert math.isclose(freq, p, abs_tol=0.03), (token, freq, p)


def test_sample_is_reproducible_with_seed():
    def run():
        gen = torch.Generator().manual_seed(42)
        return [sampling.sample(logits_from_probs(PROBS), generator=gen) for _ in range(20)]

    assert run() == run()
