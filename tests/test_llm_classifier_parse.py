"""P0.2 regression tests for the ICL reply parser (`research_loop/llm_classifier.py`).

WHY THIS FILE EXISTS. The original regex was `r'Q?(\\d+)\\s*[:=]\\s*([01](?:\\.\\d+)?|0?\\.\\d+)'`.
The `Q?` made the prefix OPTIONAL, so it matched any `<digits><:|=><number>` ANYWHERE in the
reply -- including the feature values in a row the model echoed back. It did not merely fail to
parse; it silently assigned FEATURE VALUES as probabilities to the WRONG question indices, and
the real answer was discarded:

    "Q0: f1=-0.53, f2=0.91, f3=0.20 -> 0.8"   ->   {2: 0.91, 3: 0.2}     # answer 0.8 LOST

Reasoning models (gpt-oss-120b) restate rows routinely, so this was live, not hypothetical.
Unmatched indices fell back to p=0.5, which scores as class 0 -- and milk's published
`cold_acc 0.7578 / cold_auc 0.5291` is the exact arithmetic signature of mass fallback on a
20%-positive target. The headline Claim-A number may have been measuring this regex.

These tests pin the corrected behaviour: the `Q` prefix is REQUIRED and line-anchored, and the
`n` argument (previously accepted and ignored) now drops out-of-range indices.
"""
import numpy as np
import pytest

from research_loop.llm_classifier import _parse_probs


# ============================================================== the headline bug
def test_echoed_feature_values_are_not_parsed_as_probabilities():
    """The exact failure that may have produced the published milk number.

    The old regex returned {2: 0.91, 3: 0.2} here -- two feature values assigned to questions
    that were never answered, and the real answer (0.8) thrown away. The arrow marks the answer,
    so the correct parse recovers it and nothing else.
    """
    txt = "Q0: f1=-0.53, f2=0.91, f3=0.20 -> 0.8"
    assert _parse_probs(txt, 1) == {0: 0.8}, "feature values must not become probabilities"


def test_restated_row_without_an_answer_is_left_unparsed():
    """No arrow and no leading value => we must NOT guess. Falling back to 0.5 is visible in
    parse_rate; silently promoting a feature value to a probability is not."""
    assert _parse_probs("Q0: f1=0.50, f2=0.91", 1) == {}


def test_arrow_form_across_a_batch():
    txt = ("Q0: f1=0.10, f2=-1.20 -> 0.9\n"
           "Q1: f1=-0.30, f2=0.40 => 0.15\n"
           "Q2: 0.5")
    assert _parse_probs(txt, 3) == {0: 0.9, 1: 0.15, 2: 0.5}


def test_prose_restatement_does_not_leak_numbers():
    """A reasoning model narrating before answering must not corrupt the parse."""
    txt = ("Looking at row 3: f2=0.91 and f4=0.30, which suggests class 1.\n"
           "The threshold 1=0.5 is used.\n"
           "Q0: 0.9")
    assert _parse_probs(txt, 1) == {0: 0.9}


# ============================================================== the n argument
def test_out_of_range_indices_are_dropped():
    """`n` was accepted and never used; Q99 for a 16-row batch is not a valid answer."""
    assert _parse_probs("Q99: 0.7", 16) == {}
    assert _parse_probs("Q16: 0.7", 16) == {}          # 0-indexed => 16 is out of range
    assert _parse_probs("Q15: 0.7", 16) == {15: 0.7}   # ...but 15 is in range


def test_negative_and_malformed_indices_are_ignored():
    assert _parse_probs("Q-1: 0.7", 4) == {}
    assert _parse_probs("QX: 0.7", 4) == {}


# ============================================================== well-formed replies still work
def test_wellformed_reply_parses():
    txt = "Q0: 0.8\nQ1: 0.2\nQ2: 1.0\nQ3: 0"
    assert _parse_probs(txt, 4) == {0: 0.8, 1: 0.2, 2: 1.0, 3: 0.0}


def test_equals_separator_and_leading_whitespace():
    assert _parse_probs("  Q0 = 0.65\n\tQ1=0.35", 2) == {0: 0.65, 1: 0.35}


def test_bare_decimal_form():
    assert _parse_probs("Q0: .75", 1) == {0: 0.75}


def test_empty_and_none_safe():
    assert _parse_probs("", 4) == {}
    assert _parse_probs("I cannot classify these samples.", 4) == {}


def test_probabilities_outside_unit_interval_are_rejected():
    """`p` is defined as P(class=1) in [0,1]; 2.5 is not an answer."""
    assert _parse_probs("Q0: 2.5", 1) == {}
    assert _parse_probs("Q0: -0.5", 1) == {}


def test_later_answer_wins_for_a_duplicated_index():
    """Reasoning models may draft then revise; the final answer should win."""
    assert _parse_probs("Q0: 0.3\nQ0: 0.9", 1) == {0: 0.9}


# ============================================================== accounting
def test_parse_rate_is_computable_from_the_returned_dict():
    """The caller must be able to tell a real result from mass 0.5-fallback."""
    n = 16
    probs = _parse_probs("Q0: 0.8\nQ1: 0.2", n)
    assert len(probs) / n == pytest.approx(2 / 16)


def test_all_fallback_is_distinguishable_from_a_confident_all_negative_reply():
    """Both score class 0, but one is a measurement and the other is a parser failure."""
    n = 8
    silent = _parse_probs("", n)                                    # parser saw nothing
    answered = _parse_probs("\n".join(f"Q{i}: 0.1" for i in range(n)), n)
    assert len(silent) == 0 and len(answered) == n


# ============================================================== A6 reasoning-model budget guard
def test_reasoning_models_are_detected_beyond_just_oss():
    """Every caller sized `max_tokens` by `"oss" in model.lower()`. A non-`oss` reasoning model
    then gets a small budget, returns empty content, and EVERY row falls back to 0.5 -- which is
    indistinguishable from "the model is bad at this task". The ladder in A6 walks straight into
    this, so the predicate must cover the models it will actually use."""
    from research_loop.llm_classifier import is_reasoning_model
    for m in ("gpt-oss-120b", "gpt-oss-20b", "nemotron-3-super-120b-a12b", "deepseek-r1", "QwQ-32B"):
        assert is_reasoning_model(m), m
    for m in ("llama-3.3-70b-instruct", "gemma-3-27b-it", "mistral-small-3.1"):
        assert not is_reasoning_model(m), m


# ============================================================== A2 paired comparison
@pytest.fixture
def fake_llm(monkeypatch):
    """Stub the transport so the paired path is testable with zero API calls."""
    class FakeLLM:
        n_calls = 0
        model = "fake"

        def __init__(self, **kw):
            pass

        def complete(self, prompt):
            FakeLLM.n_calls += 1
            return "\n".join("Q%d: 0.6" % i for i in range(prompt.count("\nQ")))

    import tomato_fl.black_box_llm as BB
    monkeypatch.setattr(BB, "BlackBoxLLM", FakeLLM)
    return FakeLLM


def _toy(seed=0, n=120, d=12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.4 * rng.normal(size=n) > 0).astype(int)
    g = np.array(["c%d" % (i % 4) for i in range(n)])
    return X, y, g, ["f%d" % i for i in range(d)]


def test_paired_head_is_scored_on_the_identical_rows(fake_llm):
    """The whole point of A2: LLM at 16 rows x 1 seed vs classical at full folds x 5 seeds was
    never a fair table. The paired head must see exactly the rows the LLM saw."""
    from research_loop.llm_classifier import llm_icl_cold
    X, y, g, names = _toy()
    r = llm_icl_cold("tomato", X, y, g, names, model="fake", n_per_fold=8)
    assert r["paired_head"] == "logistic_l2"
    assert r["paired_head_acc"] is not None
    # `b + c <= n_classified` is a TAUTOLOGY (disjoint subsets of one n-length vector) and was
    # the original assertion here -- it could not fail. Test the property that actually matters:
    # the discordance counts must be CONSISTENT with the two reported accuracies. On identical
    # rows, (#LLM correct) - (#head correct) == b - c exactly. Scrambled pairing breaks this.
    n = r["n_classified"]
    b, c = r["mcnemar_b_llm_only_right"], r["mcnemar_c_head_only_right"]
    llm_right = round(r["cold_acc"] * n)
    head_right = round(r["paired_head_acc"] * n)
    assert llm_right - head_right == b - c, (
        f"b-c={b-c} contradicts the accuracies ({llm_right} vs {head_right}) -- "
        "the two arms were not scored on the same rows")


def test_paired_head_can_be_disabled(fake_llm):
    from research_loop.llm_classifier import llm_icl_cold
    X, y, g, names = _toy()
    r = llm_icl_cold("tomato", X, y, g, names, model="fake", n_per_fold=8, paired_head=None)
    assert "paired_head_acc" not in r


def test_parse_rate_is_reported_and_perfect_for_a_wellformed_stub(fake_llm):
    from research_loop.llm_classifier import llm_icl_cold
    X, y, g, names = _toy()
    r = llm_icl_cold("tomato", X, y, g, names, model="fake", n_per_fold=8)
    assert r["parse_rate"] == 1.0 and r["n_fallback"] == 0 and r["n_api_errors"] == 0


def test_seed_changes_the_sampled_rows(fake_llm):
    """A1: the seed was never forwarded from exp_006, so every published LLM number was seed 0."""
    from research_loop.llm_classifier import llm_icl_cold
    X, y, g, names = _toy()
    a = llm_icl_cold("tomato", X, y, g, names, model="fake", n_per_fold=8, seed=0)
    b = llm_icl_cold("tomato", X, y, g, names, model="fake", n_per_fold=8, seed=3)
    assert a["seed"] == 0 and b["seed"] == 3
    assert a["folds"] != b["folds"] or a["cold_acc"] != b["cold_acc"]


def test_api_failure_is_recorded_separately_from_a_parse_failure(monkeypatch):
    """An all-0.5 fold caused by a dead endpoint is not evidence about the model."""
    from research_loop.llm_classifier import llm_icl_cold

    class Dead:
        n_calls = 0
        model = "dead"

        def __init__(self, **kw):
            pass

        def complete(self, prompt):
            raise RuntimeError("endpoint down")

    import tomato_fl.black_box_llm as BB
    monkeypatch.setattr(BB, "BlackBoxLLM", Dead)
    X, y, g, names = _toy()
    r = llm_icl_cold("tomato", X, y, g, names, model="dead", n_per_fold=8)
    assert r["n_api_errors"] == 4 and r["parse_rate"] == 0.0
    assert all(f["api_error"] for f in r["folds"])
