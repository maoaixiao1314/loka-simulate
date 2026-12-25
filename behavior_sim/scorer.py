"""Clients for the behaviour model. A scorer returns one probability per option."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Protocol

import httpx

from .prompts import LETTERS


class ScorerError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


class Scorer(Protocol):
    is_fake: bool

    def version(self) -> str: ...
    def score(self, items: list[dict], on_progress: Callable[[int], None]) -> list[list[float]]: ...


def check(probs, n: int) -> list[float]:
    ok = isinstance(probs, list) and len(probs) == n and all(
        isinstance(p, (int, float)) and math.isfinite(p) and p >= 0 for p in probs)
    total = sum(probs) if ok else 0
    if not ok or not 0.98 <= total <= 1.02:
        raise ScorerError("the model returned an invalid probability list")
    return [p / total for p in probs]


class FakeScorer:
    """Made-up but repeatable numbers, for wiring and tests only. Never chosen automatically."""
    is_fake = True

    def version(self) -> str:
        return "fake"

    def score(self, items, on_progress):
        out = []
        for it in items:
            weights = []
            for line in it["user"].splitlines()[-it["n"]:]:
                text = line[3:]  # by option text, so order does not matter
                h = hashlib.sha256((it["user"].splitlines()[0] + text).encode()).digest()[0]
                lean = hashlib.sha256(text.encode()).digest()[0]  # shared by everyone, so shares differ
                weights.append((1 + h / 128) * (1 + lean / 64))
            out.append([w / sum(weights) for w in weights])
        on_progress(len(items))
        return out


class HttpScorer:
    """One or more gpu/score_server.py processes; batches are shared between them."""
    is_fake = False

    def __init__(self, urls: list[str], token: str, batch: int = 192, timeout: float = 120):
        if not urls:
            raise ScorerError("no model address configured")
        self.urls, self.batch = urls, batch
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {token}"}, trust_env=False)

    def _json(self, method: str, url: str, **kw) -> dict:
        try:
            r = self.http.request(method, url, **kw)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            # Never include the request: it can hold a real person's Twin notes.
            raise ScorerError(f"behaviour model unavailable ({type(e).__name__})") from None

    def version(self) -> str:
        found = {str(self._json("GET", u + "/health").get("model") or "") for u in self.urls}
        if len(found) != 1 or not next(iter(found)):
            raise ScorerError("model servers disagree about the model version")
        return found.pop()

    def score(self, items, on_progress):
        # Similar lengths together, so little time goes into padding.
        order = sorted(range(len(items)), key=lambda i: len(items[i]["user"]))
        chunks = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
        out: list = [None] * len(items)
        todo, lock, failed = iter(chunks), threading.Lock(), threading.Event()

        def work(url: str) -> None:
            while not failed.is_set():
                with lock:
                    chunk = next(todo, None)
                if chunk is None:
                    return
                try:
                    got = self._json("POST", url + "/score", json={"items": [items[i] for i in chunk]}).get("probs")
                    if not isinstance(got, list) or len(got) != len(chunk):
                        raise ScorerError("the model returned the wrong number of answers")
                    for i, p in zip(chunk, got):
                        out[i] = check(p, items[i]["n"])
                    on_progress(len(chunk))
                except BaseException:
                    failed.set()
                    raise

        with ThreadPoolExecutor(len(self.urls)) as pool:
            for f in [pool.submit(work, u) for u in self.urls]:
                f.result()
        return out


class OpenAIScorer:
    """An OpenAI-compatible chat endpoint. Asks for one token and reads the probability of each letter."""
    is_fake = False
    WAITS = (1, 3, 8)  # seconds before trying a busy or unreachable endpoint again

    def __init__(self, url: str, token: str, model: str, revision: str = "", parallel: int = 16, timeout: float = 60):
        if not url or not model:
            raise ScorerError("the model address and name are required")
        self.url, self.model, self.revision, self.parallel = url, model, revision, parallel
        self.http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {token}"}, trust_env=False,
                                 limits=httpx.Limits(max_connections=parallel, max_keepalive_connections=parallel))

    def version(self) -> str:
        return self.model + (f"@{self.revision}" if self.revision else "")

    def _ask(self, it: dict, stop: threading.Event) -> list[float]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}],
            "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
            "temperature": 1, "top_p": 1,  # anything else can distort the probabilities
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for wait in (*self.WAITS, None):
            if stop.is_set():
                raise ScorerError("stopped")
            # Never include the request or the reply in an error: they can hold a real person's Twin notes.
            try:
                r = self.http.post(self.url + "/chat/completions", json=body)
            except httpx.HTTPError as e:
                problem = type(e).__name__
            else:
                if r.status_code == 200:
                    return self._letters(r, it["n"])
                problem = f"HTTP {r.status_code}"
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    break
            if wait is not None:
                stop.wait(wait)
        raise ScorerError(f"behaviour model unavailable ({problem})")

    @staticmethod
    def _letters(r: httpx.Response, n: int) -> list[float]:
        try:
            top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            seen = [(str(t["token"]).strip(), math.exp(float(t["logprob"]))) for t in top]
        except (ValueError, KeyError, IndexError, TypeError, OverflowError):
            raise ScorerError("the model endpoint does not return token probabilities (logprobs)") from None
        # A letter outside the 20 likeliest tokens has practically no probability.
        probs = [sum(p for t, p in seen if t == letter) for letter in LETTERS[:n]]
        total = sum(probs)
        if not total >= 0.5:
            raise ScorerError("the model did not answer with an option letter; is thinking switched off?")
        return check([p / total for p in probs], n)

    def score(self, items, on_progress):
        stop = threading.Event()

        def work(it: dict) -> list[float]:
            try:
                probs = self._ask(it, stop)
                on_progress(1)
                return probs
            except BaseException:
                stop.set()
                raise

        with ThreadPoolExecutor(self.parallel) as pool:
            jobs = [pool.submit(work, it) for it in items]
            errors = [e for e in (j.exception() for j in jobs) if e]
        if errors:
            # The first real cause, not the workers that merely stopped after it.
            raise next((e for e in errors if str(e) != "stopped"), errors[0])
        return [j.result() for j in jobs]


class Cache:
    """Answers for population types only. Twin prompts are private and never reach this."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("create table if not exists answers (k text primary key, v text not null)")

    @staticmethod
    def key(version: str, item: dict) -> str:
        return hashlib.sha256(json.dumps([version, item], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def get(self, keys: list[str]) -> dict[str, list[float]]:
        out = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                out.update((k, json.loads(v)) for k, v in
                           self.db.execute(f"select k, v from answers where k in ({marks})", part))
        return out

    def put(self, rows: dict[str, list[float]]) -> None:
        with self.lock, self.db:
            self.db.executemany("insert or replace into answers values (?, ?)",
                                [(k, json.dumps(v)) for k, v in rows.items()])


def score_cached(scorer: Scorer, cache: Cache | None, version: str, items: list[dict],
                 on_progress: Callable[[int], None], step: int = 1536) -> list[list[float]]:
    """Saves every `step` answers, so a stopped run does not start over."""
    if cache is None:
        return scorer.score(items, on_progress)
    keys = [Cache.key(version, it) for it in items]
    known = cache.get(list(dict.fromkeys(keys)))
    on_progress(sum(k in known for k in keys))
    missing = list({k: it for k, it in zip(keys, items) if k not in known}.items())
    repeats = sum(k not in known for k in keys) - len(missing)
    for i in range(0, len(missing), step):
        part = missing[i:i + step]
        fresh = dict(zip([k for k, _ in part], scorer.score([it for _, it in part], on_progress)))
        cache.put(fresh)
        known.update(fresh)
    on_progress(repeats)
    return [known[k] for k in keys]
