"""Large-population simulation from a small table of model answers.

Everyone belongs to one population type and one circle of about 1,000 people.
In round one each person chooses alone. From round two on they see how their
circle chose and reconsider:

    chance of option k  is proportional to  own chance of k * exp(strength * share of the circle on k)

Asking the model itself how people react to a majority made it follow the crowd
almost blindly (76% became 99% in three rounds), so the strength comes from
field experiments instead. With s the share people were told, going from one
message to another moves the log-odds by strength * change in (s - (1 - s)):

- Seven hotel towel studies (Scheibehenne, Jamil & Wagenmakers 2016): pooled log
  odds ratio 0.25 for "most guests reuse", about 75% against an unknown 50%:
  0.25 / 0.50 = 0.5. Later work finds the pooled evidence weaker.
- Student donations (Frey & Meier 2004), told 64% against 46%: 77.0% against
  74.7% gave, 0.125 / 0.36 = 0.35; the same students over time (Table 1),
  0.426 / 0.36 = 1.2.

None of these is about the question being simulated, so results come with the
range from the weakest to the strongest. Below about 2 a crowd cannot snowball.

Each person keeps one fixed random threshold, so they change their mind only
when their own probabilities move, never by re-rolling dice. Circles do not
affect each other, so the work runs in pieces and memory does not grow with size.
"""
from __future__ import annotations

from typing import Callable

import torch

CIRCLE = 1000
STRENGTH, WEAKEST, STRONGEST = 0.5, 0.35, 1.2


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def expected(table: list, rounds: int, strength: float) -> list[float]:
    """Final shares in an endless population, without drawing anyone."""
    own = torch.tensor(table, dtype=torch.float64)
    shares = own.mean(0)
    for _ in range(rounds - 1):
        p = own * torch.exp(strength * shares)
        shares = (p / p.sum(1, keepdim=True)).mean(0)
    return shares.tolist()


@torch.inference_mode()
def simulate(table: list, size: int, rounds: int, seed: int, dev: str | None = None,
             on_progress: Callable[[float], None] = lambda f: None, piece: int | None = None,
             strength: float = STRENGTH) -> dict:
    """table[type][option]: how likely each type is to choose each option on its own."""
    dev = dev or device()
    own = torch.tensor(table, dtype=torch.float32, device=dev)
    types, n = own.shape
    if size < 1 or rounds < 1:
        raise ValueError("size and rounds must be positive")
    piece = piece or (20_000_000 if dev == "cuda" else 1_000_000)
    piece = max(CIRCLE, piece // CIRCLE * CIRCLE)  # never split a circle
    totals = torch.zeros(rounds, n, dtype=torch.int64, device=dev)
    by_type = torch.zeros(types * n, dtype=torch.int64, device=dev)
    changed = 0
    for index, start in enumerate(range(0, size, piece)):
        m = min(piece, size - start)
        gen = torch.Generator(dev).manual_seed(seed * 1_000_003 + index)
        kind = torch.randint(types, (m,), device=dev, generator=gen)
        threshold = torch.rand(m, device=dev, generator=gen)
        circle = torch.arange(m, device=dev) // CIRCLE
        circles = (m + CIRCLE - 1) // CIRCLE
        cell = circle * types + kind  # people of one type in one circle share their probabilities
        seen, choice, first = None, None, None
        for r in range(rounds):
            if seen is None:
                limits, where = own.cumsum(1), kind
            else:
                p = own[None] * torch.exp(strength * seen)[:, None]
                limits, where = (p / p.sum(2, keepdim=True)).cumsum(2).view(-1, n), cell
            choice = torch.zeros(m, dtype=torch.int64, device=dev)
            for k in range(n - 1):
                choice += threshold >= limits[:, k][where]
            if first is None:
                first = choice
            counts = torch.bincount(circle * n + choice, minlength=circles * n).view(circles, n)
            totals[r] += counts.sum(0)
            seen = counts.float() / counts.sum(1, keepdim=True)
        by_type += torch.bincount(kind * n + choice, minlength=types * n)
        changed += int((choice != first).sum())
        on_progress(min(1.0, (start + m) / size))
    return {"counts": totals.tolist(), "by_type": by_type.view(types, n).tolist(), "changed": changed}
