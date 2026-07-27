"""An empty LLM completion is a FAILURE, not a successful empty answer (R98).

Reasoning models emit reasoning tokens before `content`. When the budget runs out mid-reasoning
the API returns HTTP 200, `finish_reason: "length"`, and an EMPTY content -- a successful-looking
response carrying nothing. Returning that as a normal empty string is how the published Claim-A
numbers came to measure a truncation: the parser saw nothing, every row fell back to p=0.5, and on
milk's 20%-positive target that manufactures acc ~= 0.80 / AUC ~= 0.50 (the published 0.7578 /
0.5291).

These tests pin that such a response is retried and ultimately RAISES, so a caller records it as
an api_error rather than silently scoring an empty reply.
"""
import pytest

from tomato_fl.black_box_llm import BlackBoxLLM


class _Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.headers = payload, status, {}

    def json(self):
        return self._p

    def raise_for_status(self):
        pass

    @property
    def text(self):
        return str(self._p)


def _client(monkeypatch, payloads):
    seq = list(payloads)
    calls = {"n": 0}

    def fake_post(url, headers=None, json=None, timeout=None):
        calls["n"] += 1
        return _Resp(seq[min(calls["n"] - 1, len(seq) - 1)])

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(BlackBoxLLM, "_resolve", lambda *a, **k: "k", raising=False)
    c = BlackBoxLLM(mock=False, model="gpt-oss-120b", api_key="k", max_retries=3, max_backoff=0.01)
    return c, calls


def _msg(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def test_empty_completion_is_retried_then_raises(monkeypatch):
    c, calls = _client(monkeypatch, [_msg("", "length")])
    with pytest.raises(RuntimeError, match="failed after"):
        c.complete("hi")
    assert calls["n"] == 3, "an empty completion must be retried, not accepted"


def test_empty_completion_recovers_if_a_retry_succeeds(monkeypatch):
    c, _ = _client(monkeypatch, [_msg("", "length"), _msg("Q0: 0.8")])
    assert c.complete("hi") == "Q0: 0.8"


def test_whitespace_only_counts_as_empty(monkeypatch):
    c, calls = _client(monkeypatch, [_msg("   \n\t ", "length")])
    with pytest.raises(RuntimeError):
        c.complete("hi")
    assert calls["n"] == 3


def test_none_content_counts_as_empty(monkeypatch):
    c, _ = _client(monkeypatch, [_msg(None, "length"), _msg("ok")])
    assert c.complete("hi") == "ok"


def test_normal_content_is_returned_on_the_first_call(monkeypatch):
    c, calls = _client(monkeypatch, [_msg("Q0: 0.5\nQ1: 0.6")])
    assert c.complete("hi") == "Q0: 0.5\nQ1: 0.6"
    assert calls["n"] == 1
