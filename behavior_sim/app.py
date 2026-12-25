"""HTTP interface that LokaWorld's backend calls."""
from __future__ import annotations

import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import population
from .jobs import Busy, Jobs
from .population import PopulationError
from .scorer import Cache, FakeScorer, HttpScorer, OpenAIScorer, Scorer
from .service import SimulationRequest


def scorer_from_env(env=os.environ) -> Scorer:
    mode = env.get("BEHAVIOR_MODEL", "").strip()
    if mode == "fake":
        return FakeScorer()
    if mode in ("http", "openai"):
        token = env.get("BEHAVIOR_MODEL_TOKEN", "").strip()
        if not token:
            raise RuntimeError("BEHAVIOR_MODEL_TOKEN is required")
        urls = [u.strip().rstrip("/") for u in env.get("BEHAVIOR_MODEL_URLS", "").split(",") if u.strip()]
        if mode == "http":
            return HttpScorer(urls, token)
        if len(urls) != 1:
            raise RuntimeError("BEHAVIOR_MODEL_URLS must hold exactly one address for 'openai'")
        return OpenAIScorer(urls[0], token, env.get("BEHAVIOR_MODEL_NAME", "").strip(),
                            env.get("BEHAVIOR_MODEL_REVISION", "").strip(),
                            max(1, min(64, int(env.get("BEHAVIOR_MODEL_PARALLEL") or 16))))
    raise RuntimeError("set BEHAVIOR_MODEL to 'openai', 'http' or 'fake'")


def create_app(scorer: Scorer | None = None, key: str | None = None, cache: Cache | None = None) -> FastAPI:
    if scorer is None:
        scorer = scorer_from_env()
        if not scorer.is_fake:
            cache = Cache(os.environ.get("BEHAVIOR_CACHE", "answers.sqlite3"))
    key = key or os.environ.get("BEHAVIOR_API_KEY", "")
    if len(key) < 16:
        raise RuntimeError("BEHAVIOR_API_KEY must have at least 16 characters")
    jobs = Jobs(scorer, cache)

    def allowed(authorization: str = Header("")) -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {key}".encode()):
            raise HTTPException(401, "not allowed")

    app = FastAPI(title="Loka behaviour simulation", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid(_, e: RequestValidationError):
        # The default answer repeats the input, which may contain Twin notes.
        return JSONResponse({"detail": [{"field": ".".join(map(str, x["loc"][1:])), "message": x["msg"]}
                                        for x in e.errors()]}, 422)

    @app.get("/health")
    def health():
        return {"ok": True, "fake": scorer.is_fake}

    @app.get("/v1/population", dependencies=[Depends(allowed)])
    def fields():
        return {"source": population.SOURCE, "fields": population.dimensions()}

    @app.post("/v1/simulations", status_code=202, dependencies=[Depends(allowed)])
    def start(req: SimulationRequest):
        try:
            population.sample_types(population.MIN_TYPES * 4, req.population.filters, 0)
            return {"job_id": jobs.submit(req)}
        except PopulationError as e:
            raise HTTPException(422, str(e)) from None
        except Busy:
            raise HTTPException(429, "too many simulations waiting") from None

    @app.get("/v1/simulations/{job_id}", dependencies=[Depends(allowed)])
    def look(job_id: str):
        view = jobs.view(job_id)
        if not view:
            raise HTTPException(404, "unknown simulation")
        return view

    @app.delete("/v1/simulations/{job_id}", dependencies=[Depends(allowed)])
    def stop(job_id: str):
        if not jobs.cancel(job_id):
            raise HTTPException(404, "unknown simulation")
        return {"ok": True}

    return app
