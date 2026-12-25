"""Checks the configured model with real questions: python -m behavior_sim.check"""
from __future__ import annotations

import sys
import time

from . import population, prompts
from .app import scorer_from_env
from .scorer import ScorerError

OPTIONS = ["提前还高息债", "买标普 500", "Gap 半年"]
PEOPLE = 40


def main() -> int:
    try:
        scorer = scorer_from_env()
        if scorer.is_fake:
            print("现在配置的是假数据（BEHAVIOR_MODEL=fake），没有检查真模型。")
            return 1
        people = population.sample_types(PEOPLE, {"employment": ["Employed"]}, 1)
        items = [prompts.build(population.profile_of(p), "这个人手里有 $15,000 闲钱，同时还有高息债。",
                               "这个人会怎么用这笔钱？", OPTIONS, r) for p in people for r in range(3)]
        print(f"模型：{scorer.version()}")
        first = scorer.score(items[:1], lambda k: None)[0]
        print("能返回概率：", "，".join(f"{p:.1%}" for p in first))
        began = time.monotonic()
        answers = scorer.score(items, lambda k: None)
        speed = len(items) / (time.monotonic() - began)
    except (ScorerError, RuntimeError, ValueError) as e:
        print(f"没有通过：{e}")
        return 1
    rows = [prompts.unrotate(p, i % 3) for i, p in enumerate(answers)]
    for k, option in enumerate(OPTIONS):
        print(f"  {option}：{sum(r[k] for r in rows) / len(rows):.1%}")
    print(f"速度：每秒 {speed:.0f} 次。3 个选项的题（900 次）约需 {900 / speed:.0f} 秒。")
    if 900 / speed > 200:
        print("太慢：LokaWorld 最多等 4 分钟。请提高通道的并发，或调大 BEHAVIOR_MODEL_PARALLEL。")
        return 1
    print("检查通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
