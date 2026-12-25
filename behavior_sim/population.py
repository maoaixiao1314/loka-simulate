"""Real survey respondents used as population types (US General Social Survey)."""
from __future__ import annotations

import json
import os
import random
from functools import lru_cache
from pathlib import Path

DATA = Path(os.environ.get("BEHAVIOR_POPULATION")
            or Path(__file__).resolve().parents[1] / "data/us_gss/sample.json")
SOURCE = "US General Social Survey 2018-2024 (NORC)"
US_ADULTS = 258_753_076  # 2023 ACS PUMS, persons 18+
WORLD_CAP = 1_000_000_000
MIN_TYPES = 30

# What the model is shown. The *_group fields only repeat these more coarsely.
PROFILE_FIELDS = (
    "age", "sex", "region", "education", "income", "employment", "ethnicity", "marital_status",
    "party_id", "political_view", "religion", "happiness", "financial_satisfaction", "social_trust",
    "confidence_government", "confidence_business", "confidence_press", "redistribution_view",
)
GROUP_FIELDS = ("age_group", "sex", "income_group", "education_group", "region")


class PopulationError(ValueError):
    pass


@lru_cache(maxsize=1)
def _pool() -> dict:
    d = json.loads(DATA.read_text(encoding="utf-8"))
    if len(d["packed"]) != d["n"] * len(d["dims"]):
        raise RuntimeError("population data is damaged")
    return d


def dimensions() -> dict[str, list[str]]:
    d = _pool()
    return dict(zip(d["dims"], d["codes"]))


def sample_types(count: int, filters: dict[str, list[str]], seed: int) -> list[dict]:
    """Draw respondents matching `filters`. The pool is already survey-weighted,
    so an even draw keeps the real mix. The same person may appear twice."""
    d = _pool()
    dims, codes, packed, width = d["dims"], d["codes"], d["packed"], len(d["dims"])
    wanted = []
    for field, values in filters.items():
        if field not in dims:
            raise PopulationError(f"unknown population field: {field}")
        j = dims.index(field)
        unknown = [v for v in values if v not in codes[j]]
        if unknown or not values:
            raise PopulationError(f"unknown value for {field}: {unknown}")
        wanted.append((j, {str(codes[j].index(v)) for v in values}))
    rng = random.Random(seed)
    order = list(range(d["n"]))
    rng.shuffle(order)
    out, distinct = [], set()
    for i in order:
        row = packed[i * width:(i + 1) * width]
        if all(row[j] in ok for j, ok in wanted):
            distinct.add(row)
            out.append({f: codes[j][int(c)] for j, (f, c) in enumerate(zip(dims, row)) if c != "-"})
            if len(out) == count:
                break
    if len(distinct) < MIN_TYPES:
        raise PopulationError(f"only {len(distinct)} matching respondents; at least {MIN_TYPES} are needed")
    return out


def profile_of(respondent: dict) -> dict:
    return {f.replace("_", " "): respondent[f] for f in PROFILE_FIELDS if f in respondent}
