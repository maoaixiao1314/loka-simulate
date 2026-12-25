"""One simulation from request to result."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import engine, population, prompts
from .scorer import Cache, Scorer, score_cached

SCOPE_CAP = {"personal": 100_000_000, "world": 1_000_000_000, "polymarket": 100_000_000}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Population(Strict):
    description: str = Field("", max_length=300)
    country: Literal["US", "WORLD"] = "US"
    filters: dict[str, list[str]] = Field(default_factory=dict, max_length=8)


class Twin(Strict):
    role: str = Field("", max_length=120)
    about: str = Field("", max_length=500)
    memories: list[str] = Field(default_factory=list, max_length=8)
    boundaries: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def known(self):
        if not (self.role or self.about or self.memories):
            raise ValueError("the twin has nothing to go on")
        return self


class SimulationRequest(Strict):
    question: str = Field(min_length=3, max_length=600)
    situation: str = Field("", max_length=800)
    scope: Literal["personal", "world", "polymarket"]
    options: list[str] = Field(min_length=2, max_length=6)
    population: Population = Field(default_factory=Population)
    size: int = Field(ge=1_000, le=1_000_000_000)
    rounds: int = Field(6, ge=1, le=12)
    profile_types: int = Field(300, ge=100, le=1_000)
    twin: Twin | None = None
    allow_proxy: bool = False

    @field_validator("options")
    @classmethod
    def distinct(cls, v):
        v = [prompts.one_line(o) for o in v]
        if any(not o or len(o) > 160 for o in v) or len({o.casefold() for o in v}) != len(v):
            raise ValueError("options must be different, non-empty and at most 160 characters")
        return v

    @model_validator(mode="after")
    def honest_scale(self):
        if self.size > SCOPE_CAP[self.scope]:
            raise ValueError(f"{self.scope} allows at most {SCOPE_CAP[self.scope]:,} people")
        if self.twin and self.scope != "personal":
            raise ValueError("a twin can only join a personal question")
        if self.population.country == "US" and self.size > population.US_ADULTS:
            raise ValueError(f"the US has about {population.US_ADULTS:,} adults")
        if self.population.country == "WORLD" and not self.allow_proxy:
            raise ValueError("no worldwide respondent data yet; set allow_proxy to use US respondents as a stand-in")
        return self


def _mean(rows: list[list[float]]) -> list[float]:
    return [sum(c) / len(rows) for c in zip(*rows)]


def _shares(counts: list[int]) -> list[float]:
    total = sum(counts)
    return [round(c / total, 6) for c in counts]


def run(req: SimulationRequest, scorer: Scorer, cache: Cache | None,
        report: Callable[[str, float], None] = lambda stage, fraction: None) -> dict:
    began = time.monotonic()
    version = scorer.version()
    public = req.model_dump(exclude={"twin", "size", "rounds"})
    seed = int(hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()[:8], 16)
    people = population.sample_types(req.profile_types, req.population.filters, seed)
    n = len(req.options)
    about = " ".join(x for x in (
        req.situation, f"This person belongs to this group: {req.population.description}." if req.population.description else "") if x)
    # Every order of the options is asked, because the model favours some positions.
    items = [prompts.build(population.profile_of(p), about, req.question, req.options, r)
             for p in people for r in range(n)]
    done, counting = 0, threading.Lock()

    def progress(k: int) -> None:
        nonlocal done
        with counting:
            done += k
            report("asking_model", min(1.0, done / len(items)))

    report("asking_model", 0.0)
    answers = score_cached(scorer, cache, version, items, progress)
    it = iter(answers)
    table = [_mean([prompts.unrotate(next(it), r) for r in range(n)]) for _ in people]

    twin_probs = None
    if req.twin:
        report("asking_twin", 0.0)
        asked = [prompts.build(req.twin.model_dump(exclude_defaults=True), req.situation, req.question, req.options, r)
                 for r in range(n)]
        got = scorer.score(asked, lambda k: None)  # straight to the model: never cached
        twin_probs = [round(p, 6) for p in _mean([prompts.unrotate(p, r) for r, p in enumerate(got)])]

    report("simulating", 0.0)
    asked_at = time.monotonic()
    sim = engine.simulate(table, req.size, req.rounds, seed, on_progress=lambda f: report("simulating", f))
    groups = []
    for field in population.GROUP_FIELDS:
        for value in population.dimensions()[field]:
            ids = [i for i, p in enumerate(people) if p.get(field) == value]
            if len(ids) >= 20:  # fewer types would be an anecdote, not a group
                counts = [sum(sim["by_type"][i][k] for i in ids) for k in range(n)]
                if sum(counts):
                    groups.append({"field": field, "value": value, "types": len(ids), "shares": _shares(counts)})
    warnings = []
    if scorer.is_fake:
        warnings.append("fake_model")
    if req.population.country == "WORLD":
        warnings.append("us_respondents_stand_in_for_world")
    if max(_mean(table)) >= 0.95:
        warnings.append("model_gives_almost_everyone_the_same_answer")
    warnings.append("not_calibrated_against_real_behaviour")
    return {
        "options": req.options,
        "shares": _shares(sim["counts"][-1]),
        "by_round": [_shares(c) for c in sim["counts"]],
        "by_group": groups,
        "changed_mind": round(sim["changed"] / req.size, 6),
        "size": req.size,
        "rounds": req.rounds,
        "profile_types": len(people),
        "circle_size": engine.CIRCLE,
        "influence": None if req.rounds == 1 else {
            "strength": engine.STRENGTH,
            "weakest": [round(s, 6) for s in engine.expected(table, req.rounds, engine.WEAKEST)],
            "strongest": [round(s, 6) for s in engine.expected(table, req.rounds, engine.STRONGEST)],
        },
        "population_source": population.SOURCE,
        "twin_probs": twin_probs,
        "model_version": version,
        "is_fake": scorer.is_fake,
        "warnings": warnings,
        "seconds": {"model": round(asked_at - began, 2), "simulation": round(time.monotonic() - asked_at, 2)},
    }
