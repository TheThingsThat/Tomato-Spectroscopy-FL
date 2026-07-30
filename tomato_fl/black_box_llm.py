"""Black-box LLM client (the inference API `f`) -- ported from the prior project.

Query-only: callers see only the parsed label / accuracy, never logits or
gradients. Transport is the UF NaviGator OpenAI-compatible chat API via raw
`requests` (no openai SDK), with key resolution, retry/backoff, and an n_calls
query-budget counter. Set FEDDTPT_MOCK=1 (or mock=True) for a deterministic
offline stub so the whole pipeline runs with ZERO live queries.

Reused essentially verbatim from C:/Users/ziyou.tian/Desktop/LLM-Federated-Learning
(feddtpt/black_box_llm.py); only the SST-2-specific helpers were dropped.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

DEFAULT_NAVIGATOR_BASE_URL = "https://api.ai.it.ufl.edu/v1"
DEFAULT_NAVIGATOR_MODEL = "llama-3.3-70b-instruct"


def resolve_api_key(explicit: Optional[str] = None,
                    env_var: str = "NAVIGATOR_API_KEY",
                    files=("~/.navigator_key",)) -> Optional[str]:
    """Find the API key: explicit arg -> env var -> local file. Never hardcoded."""
    if explicit:
        return explicit.strip()
    env = os.environ.get(env_var)
    if env:
        return env.strip()
    for path in files:
        p = os.path.expanduser(path)
        if os.path.exists(p):
            with open(p) as f:
                key = f.read().strip()
            if key:
                return key
    return None


class BlackBoxLLM:
    """Query-only text-in/text-out interface to the downstream classifier model."""

    def __init__(
        self,
        model: Optional[str] = None,
        provider: str = "navigator",
        temperature: float = 0.0,
        mock: Optional[bool] = None,
        base_url: str = DEFAULT_NAVIGATOR_BASE_URL,
        api_key: Optional[str] = None,
        max_tokens: int = 16,
        timeout: int = 60,
        max_retries: int = 6,
        max_backoff: float = 30.0,
    ):
        self.provider = provider
        self.temperature = temperature
        self.mock = (os.environ.get("FEDDTPT_MOCK") == "1") if mock is None else mock
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_backoff = max_backoff
        self.n_calls = 0  # query-budget counter

        if provider == "ollama":
            self.model = model or "phi4"
            self.api_key = None
        elif provider in ("navigator", "openai"):
            self.model = model or DEFAULT_NAVIGATOR_MODEL
            self.api_key = None if self.mock else resolve_api_key(api_key)
            if not self.mock and not self.api_key:
                raise RuntimeError(
                    "No NaviGator API key found. Write it to ~/.navigator_key "
                    "(chmod 600) or `export NAVIGATOR_API_KEY=...`.")
        else:
            raise ValueError(f"unknown provider: {provider!r}")

    def complete(self, prompt: str) -> str:
        """Send a fully-built prompt to the backend, return raw answer text."""
        self.n_calls += 1
        if self.mock:
            return self._mock_complete(prompt)
        return self._ollama_chat(prompt) if self.provider == "ollama" else self._openai_chat(prompt)

    def _mock_complete(self, prompt: str) -> str:
        # A DETERMINISTIC stub. It does NOT read the features -- an earlier comment claimed
        # it was "weakly correlated with the rendered features", but it never was, and it
        # used hash(prompt) which is per-process salted (so "deterministic" was also false).
        # Its only job is to let the pipeline run offline with ZERO live queries; the label
        # it returns is meaningless and any accuracy from mock mode must not be reported.
        h = int(hashlib.sha1(prompt.encode("utf-8")).hexdigest(), 16)
        return "diseased" if (h & 1) else "healthy"

    def _ollama_chat(self, prompt: str) -> str:
        from ollama import chat
        resp = chat(model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": self.temperature})
        return resp.message.content.strip()

    def _openai_chat(self, prompt: str) -> str:
        """OpenAI-compatible chat completion (NaviGator) with retry/backoff."""
        import random
        import sys
        import time

        import requests

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        RETRYABLE = {400, 408, 409, 429, 500, 502, 503, 504}
        FATAL_AUTH = {401, 403}

        last_detail = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in FATAL_AUTH:
                    raise RuntimeError(
                        f"NaviGator auth failed ({resp.status_code}). Check ~/.navigator_key. "
                        f"Response: {resp.text[:200]}")
                if resp.status_code in RETRYABLE:
                    retry_after = resp.headers.get("Retry-After")
                    wait = (float(retry_after) if retry_after
                            else min(2.0 ** attempt + random.random(), self.max_backoff))
                    last_detail = f"HTTP {resp.status_code}: {resp.text[:160]}"
                    if attempt == 0 or attempt == self.max_retries - 1:
                        print(f"  [api] {resp.status_code} from proxy, retrying "
                              f"(attempt {attempt+1}/{self.max_retries})", file=sys.stderr, flush=True)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                # Reasoning models (e.g. gpt-oss) emit reasoning tokens BEFORE `content`. If the
                # budget runs out mid-reasoning the API returns HTTP 200 with `finish_reason:
                # "length"` and an EMPTY content -- a successful-looking response carrying nothing.
                #
                # This used to be returned as a normal empty string, and that is how the published
                # Claim-A numbers came to measure a truncation rather than a classification: the
                # caller's parser saw nothing, every row fell back to p=0.5, and on an imbalanced
                # target that manufactures a plausible accuracy at chance AUC (R98).
                #
                # An empty completion is a FAILURE, so it is now retried like any transient error
                # and, if it never resolves, RAISES -- callers record it as an api_error instead of
                # silently scoring an empty reply.
                choice = resp.json()["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                if not content:
                    finish = choice.get("finish_reason")
                    last_detail = (f"empty content with finish_reason={finish!r} "
                                   f"(reasoning likely consumed max_tokens={self.max_tokens})")
                    if attempt == 0 or attempt == self.max_retries - 1:
                        print(f"  [api] empty completion (finish_reason={finish}), retrying "
                              f"(attempt {attempt+1}/{self.max_retries})", file=sys.stderr, flush=True)
                    time.sleep(min(2.0 ** attempt + random.random(), self.max_backoff))
                    continue
                return content
            except requests.exceptions.RequestException as e:
                last_detail = str(e)
                time.sleep(min(2.0 ** attempt + random.random(), self.max_backoff))
        raise RuntimeError(f"NaviGator request failed after {self.max_retries} retries: {last_detail}")
