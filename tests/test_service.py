import collections
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from behavior_sim import engine, population, prompts, service
from behavior_sim.app import create_app, scorer_from_env
from behavior_sim import check as check_command
from behavior_sim.scorer import Cache, Cancelled, FakeScorer, HttpScorer, OpenAIScorer, ScorerError, check

KEY = "test-key-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}
OPTIONS = ["Pay off the debt", "Buy an index fund", "Take six months off"]
TWIN = {"role": "Designer", "about": "Careful with money", "memories": ["SECRET-MEMORY saved for years"]}


def body(**kw):
    return {"question": "What does this person do with $15,000?", "scope": "personal", "options": OPTIONS,
            "size": 10_000, "rounds": 4, "profile_types": 100, **kw}


def req(**kw):
    return service.SimulationRequest(**body(**kw))


class Scripted(FakeScorer):
    """Answers with fixed numbers by option text and remembers what it was asked."""
    is_fake = False

    def __init__(self, weights):
        self.weights, self.asked = weights, []

    def version(self):
        return "scripted-1"

    def score(self, items, on_progress):
        self.asked += items
        on_progress(len(items))
        out = []
        for it in items:
            w = [self.weights[line[3:]] for line in it["user"].splitlines()[-it["n"]:]]
            out.append([x / sum(w) for x in w])
        return out


# ── population ──

def test_population_matches_the_survey_and_filters():
    people = population.sample_types(1000, {}, 1)
    women = sum(p.get("sex") == "Female" for p in people) / 1000
    assert 0.46 < women < 0.56  # 0.511 in the source
    workers = population.sample_types(200, {"employment": ["Employed"], "age": ["25-34", "35-44"]}, 1)
    assert {p["employment"] for p in workers} == {"Employed"}
    assert {p["age"] for p in workers} == {"25-34", "35-44"}
    assert population.sample_types(50, {}, 3) == population.sample_types(50, {}, 3)


@pytest.mark.parametrize("filters", [{"shoe_size": ["9"]}, {"sex": ["Robot"]}, {"sex": []},
                                     {"age": ["18-24"], "marital_status": ["Widowed"], "religion": ["Orthodox"]}])
def test_population_refuses_unknown_or_too_narrow(filters):
    with pytest.raises(population.PopulationError):
        population.sample_types(100, filters, 1)


# ── prompts ──

def test_rotation_round_trip():
    for r in range(3):
        shown = OPTIONS[r:] + OPTIONS[:r]
        true = dict(zip(OPTIONS, [.5, .3, .2]))
        assert prompts.unrotate([true[o] for o in shown], r) == [.5, .3, .2]


def test_line_breaks_cannot_add_fake_options():
    it = prompts.build({}, "a\nZ. injected", "q\nA. injected", ["x", "y"], 0)
    assert len(it["user"].splitlines()) == 5


# ── engine ──

def test_engine_matches_the_table_without_influence():
    out = engine.simulate([[.5, .3, .2]], 200_000, 3, 1, "cpu", strength=0)
    assert [sum(c) for c in out["counts"]] == [200_000] * 3
    assert out["counts"][0] == pytest.approx([100_000, 60_000, 40_000], rel=.02)
    # Same probabilities every round: nobody has a reason to change.
    assert out["counts"][0] == out["counts"][-1] and out["changed"] == 0


@pytest.mark.parametrize("table", [[[.76, .12, .12]], [[.9, .1], [.3, .7]], [[.35, .25, .25, .15]]])
@pytest.mark.parametrize("strength", [engine.WEAKEST, engine.STRENGTH, engine.STRONGEST])
def test_people_follow_each_other_without_snowballing(table, strength):
    out = engine.simulate(table, 1_000_000, 12, 1, "cpu", strength=strength)
    by_round = [[c / 1_000_000 for c in r] for r in out["counts"]]
    first, last = by_round[0][0], by_round[-1][0]
    assert first < last < first + .15 and out["changed"] > 0
    assert last == pytest.approx(by_round[-2][0], abs=.003)  # settled
    assert by_round[-1] == pytest.approx(engine.expected(table, 12, strength), abs=.005)
    assert sum(map(sum, out["by_type"])) == 1_000_000


def test_strengths_reproduce_the_experiments():
    def told(own, share, strength):
        a, b = own * math.exp(strength * share), (1 - own) * math.exp(strength * (1 - share))
        return a / (a + b)

    def odds(p):
        return math.log(p / (1 - p))

    # Frey & Meier 2004: 74.7% gave when told 46%, 77.0% when told 64%.
    own = next(x / 1000 for x in range(1, 1000) if told(x / 1000, .46, engine.WEAKEST) >= .747)
    assert told(own, .64, engine.WEAKEST) == pytest.approx(.770, abs=.002)
    assert odds(told(own, .64, engine.STRONGEST)) - odds(told(own, .46, engine.STRONGEST)) == pytest.approx(.426, abs=.01)
    # Seven towel studies: log odds ratio 0.25 for "75% do this".
    assert odds(told(.4, .75, engine.STRENGTH)) - odds(.4) == pytest.approx(.25)


def test_engine_handles_uneven_sizes_and_is_repeatable():
    t = [[.2, .5, .3], [.7, .1, .2]]
    a = engine.simulate(t, 25_437, 2, 9, "cpu", piece=10_000)
    assert sum(a["counts"][-1]) == 25_437 == sum(map(sum, a["by_type"]))
    assert a == engine.simulate(t, 25_437, 2, 9, "cpu", piece=10_000)


# ── one whole run ──

def test_run_reports_shares_groups_and_twin():
    s = Scripted(dict(zip(OPTIONS, [5, 3, 2])))
    out = service.run(req(twin=TWIN), s, None)
    assert out["by_round"][0] == pytest.approx([.5, .3, .2], abs=.02)
    low, high = out["influence"]["weakest"][0], out["influence"]["strongest"][0]
    assert .5 < low < high < .65 and low - .01 < out["shares"][0] < high + .01
    assert len(out["by_round"]) == 4 and out["twin_probs"] == pytest.approx([.5, .3, .2])
    assert all(abs(sum(g["shares"]) - 1) < 1e-4 for g in out["by_group"]) and out["by_group"]
    assert len(s.asked) == 100 * 3 + 3
    assert out["is_fake"] is False and "not_calibrated_against_real_behaviour" in out["warnings"]


def test_one_round_has_no_influence():
    s = Scripted(dict(zip(OPTIONS, [5, 3, 2])))
    out = service.run(req(rounds=1), s, None)
    assert len(s.asked) == 100 * 3 and out["influence"] is None
    assert out["shares"] == pytest.approx([.5, .3, .2], abs=.02) and out["changed_mind"] == 0


def test_run_warns_when_everyone_gets_the_same_answer():
    out = service.run(req(), Scripted(dict(zip(OPTIONS, [98, 1, 1]))), None)
    assert "model_gives_almost_everyone_the_same_answer" in out["warnings"]


def test_cache_saves_calls_and_never_holds_the_twin(tmp_path):
    path = tmp_path / "a.sqlite3"
    cache, s = Cache(str(path)), Scripted(dict(zip(OPTIONS, [5, 3, 2])))
    seen = []
    first = service.run(req(twin=TWIN), s, cache, lambda st, f: seen.append((st, f)))
    calls = len(s.asked)
    again = service.run(req(size=20_000, twin=TWIN), s, cache)
    assert len(s.asked) == calls + 3  # only the twin is asked again
    assert again["twin_probs"] == first["twin_probs"]
    assert max(f for st, f in seen if st == "asking_model") == 1.0
    cache.db.close()
    assert b"SECRET-MEMORY" not in path.read_bytes()
    assert not any("SECRET-MEMORY" in json.dumps(i) for i in s.asked[:calls - 3])


@pytest.mark.parametrize("bad", [
    {"options": ["one"]}, {"options": ["Same", "same "]}, {"options": ["a", "  "]},
    {"size": 200_000_000}, {"size": 10}, {"scope": "org"}, {"rounds": 13},
    {"scope": "world", "twin": TWIN}, {"twin": {"boundaries": ["x"]}}, {"twin": {**TWIN, "display_name": "Ann"}},
    {"scope": "world", "size": 1_000_000_000},  # more than the US has
    {"scope": "world", "population": {"country": "WORLD"}},  # stand-in not agreed to
])
def test_bad_requests(bad):
    with pytest.raises(ValidationError):
        req(**bad)


def test_world_stand_in_is_flagged():
    r = req(scope="world", population={"country": "WORLD"}, allow_proxy=True, size=1_000_000_000)
    r.size = 50_000
    assert "us_respondents_stand_in_for_world" in service.run(r, FakeScorer(), None)["warnings"]


# ── model client ──

@pytest.mark.parametrize("p", [[.5, .6], [.5], [float("nan"), 1], [-.1, 1.1], None, ["a", "b"]])
def test_invalid_probabilities_are_refused(p):
    with pytest.raises(ScorerError):
        check(p, 2)


@pytest.fixture
def model_servers():
    hits, fail, servers = collections.Counter(), set(), []

    class H(BaseHTTPRequestHandler):
        def send(self, code, data):
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.send(200, {"model": "m1"})

        def do_POST(self):
            port = self.server.server_port
            items = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["items"]
            hits[port] += 1
            time.sleep(.01)
            self.send(500 if port in fail else 200, {"probs": FakeScorer().score(items, lambda k: None)})

        def log_message(self, *a):
            pass

    for _ in range(2):
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
    yield [f"http://127.0.0.1:{s.server_port}" for s in servers], hits, fail, [s.server_port for s in servers]
    for s in servers:
        s.shutdown()


def test_two_model_servers_share_work_and_keep_order(model_servers):
    urls, hits, _, _ = model_servers
    items = [prompts.build({"n": "x" * (i % 7), "i": i}, "", "q", OPTIONS, 0) for i in range(100)]
    got = HttpScorer(urls, "t", batch=5).score(items, lambda k: None)
    for a, b in zip(got, FakeScorer().score(items, lambda k: None)):
        assert a == pytest.approx(b)
    assert len(hits) == 2 and sum(hits.values()) == 20


def test_model_failure_is_an_error_without_prompt_text(model_servers):
    urls, _, fail, ports = model_servers
    fail.add(ports[0])
    with pytest.raises(ScorerError) as e:
        HttpScorer(urls, "t", batch=1).score([prompts.build({}, "PRIVATE", "q", OPTIONS, 0)] * 40, lambda k: None)
    assert "PRIVATE" not in str(e.value)


# ── OpenAI-compatible endpoint ──

@pytest.fixture
def channel(monkeypatch):
    """`reply` turns a request body into (status, body); by default a well-behaved endpoint."""
    state = type("S", (), {})()
    state.bodies, state.lock = [], threading.Lock()

    def tokens(pairs):
        return 200, {"choices": [{"logprobs": {"content": [{"top_logprobs": [
            {"token": t, "logprob": math.log(p)} for t, p in pairs]}]}}]}

    def good(b):
        n = sum(line[1:3] == ". " for line in b["messages"][1]["content"].splitlines())
        p = FakeScorer().score([{"user": b["messages"][1]["content"], "n": n}], lambda k: None)[0]
        return tokens([(c, x * .9) for c, x in zip("ABCDEF", p)] + [("Hmm", .1)])

    state.reply, state.tokens = good, tokens

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep connections open, as real endpoints do

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ok = self.path == "/v1/chat/completions" and self.headers["Authorization"] == "Bearer secret-token"
            with state.lock:
                state.bodies.append(b)
                code, out = state.reply(b) if ok else (401, {})
            raw = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    monkeypatch.setattr(ThreadingHTTPServer, "request_queue_size", 64)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(OpenAIScorer, "WAITS", (.01, .01))
    state.url = f"http://127.0.0.1:{srv.server_port}/v1"
    state.scorer = OpenAIScorer(state.url, "secret-token", "m", "2", parallel=8)
    yield state
    srv.shutdown()


ONE = [prompts.build({}, "PRIVATE", "q", OPTIONS, 0)]


def test_channel_keeps_order_and_normalises(channel):
    items = [prompts.build({"i": i}, "", "q", OPTIONS, i % 3) for i in range(60)]
    steps = []
    for a, b in zip(channel.scorer.score(items, steps.append), FakeScorer().score(items, lambda k: None)):
        assert a == pytest.approx(b)
    assert sum(steps) == 60 and channel.scorer.version() == "m@2"
    b = channel.bodies[0]
    assert b["max_tokens"] == 1 and b["logprobs"] is True and b["top_logprobs"] == 20
    assert b["chat_template_kwargs"] == {"enable_thinking": False}


def test_channel_adds_token_variants_and_allows_a_missing_letter(channel):
    channel.reply = lambda b: channel.tokens([("A", .5), (" A", .2), ("B", .2), ("a", .1)])
    assert channel.scorer.score(ONE, lambda k: None)[0] == pytest.approx([.7 / .9, .2 / .9, 0])


@pytest.mark.parametrize("reply,message", [
    (lambda b: (200, {"choices": [{"message": {"content": "A"}, "logprobs": None}]}), "logprobs"),
    (lambda b: (200, {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "<think>", "logprob": 0}]}]}}]}), "thinking"),
    (lambda b: (401, {"error": "PRIVATE secret-token"}), "HTTP 401"),
    (lambda b: (503, {}), "HTTP 503"),
])
def test_channel_problems_are_clear_and_private(channel, reply, message):
    channel.reply = reply
    with pytest.raises(ScorerError) as e:
        channel.scorer.score(ONE * 20, lambda k: None)
    assert message in str(e.value) and "PRIVATE" not in str(e.value) and "secret" not in str(e.value)


def test_channel_retries_when_busy(channel):
    good, left = channel.reply, [429, 502]
    channel.reply = lambda b: (left.pop(), {}) if left else good(b)
    assert sum(channel.scorer.score(ONE, lambda k: None)[0]) == pytest.approx(1)
    assert len(channel.bodies) == 3


def test_channel_does_not_retry_a_wrong_key(channel):
    with pytest.raises(ScorerError, match="401"):
        OpenAIScorer(channel.url, "wrong", "m").score(ONE, lambda k: None)
    assert len(channel.bodies) == 1


def test_channel_run_can_be_cancelled(channel):
    def report(stage, fraction):
        if fraction > 0:
            raise Cancelled

    with pytest.raises(Cancelled):
        service.run(req(rounds=1), channel.scorer, None, report)
    assert len(channel.bodies) < 100


def test_whole_run_and_check_command_through_the_channel(channel, monkeypatch, capsys):
    out = service.run(req(rounds=1), channel.scorer, None)
    assert out["model_version"] == "m@2" and out["is_fake"] is False and len(channel.bodies) == 300
    for k, v in {"BEHAVIOR_MODEL": "openai", "BEHAVIOR_MODEL_URLS": channel.url + "/", "BEHAVIOR_MODEL_NAME": "m",
                 "BEHAVIOR_MODEL_TOKEN": "secret-token", "BEHAVIOR_MODEL_REVISION": ""}.items():
        monkeypatch.setenv(k, v)
    assert check_command.main() == 0
    monkeypatch.setenv("BEHAVIOR_MODEL_TOKEN", "wrong-token")
    assert check_command.main() == 1
    text = capsys.readouterr().out
    assert "HTTP 401" in text and "token" not in text


# ── HTTP ──

def wait(client, job_id):
    for _ in range(300):
        j = client.get(f"/v1/simulations/{job_id}", headers=AUTH).json()
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(.02)
    raise AssertionError("simulation did not finish")


def test_http_full_flow():
    c = TestClient(create_app(FakeScorer(), KEY))
    assert c.post("/v1/simulations", json=body()).status_code == 401
    assert c.get("/v1/population", headers=AUTH).json()["fields"]["sex"]
    r = c.post("/v1/simulations", json=body(twin=TWIN), headers=AUTH)
    assert r.status_code == 202
    j = wait(c, r.json()["job_id"])
    assert j["status"] == "done" and j["result"]["is_fake"] and "fake_model" in j["result"]["warnings"]
    assert "SECRET-MEMORY" not in json.dumps(j)
    assert c.get("/v1/simulations/nope", headers=AUTH).status_code == 404


def test_http_errors_do_not_echo_private_input():
    c = TestClient(create_app(FakeScorer(), KEY))
    r = c.post("/v1/simulations", json=body(rounds=99, twin={**TWIN, "extra": "SECRET-X"}), headers=AUTH)
    assert r.status_code == 422 and "SECRET" not in r.text and "rounds" in r.text
    r = c.post("/v1/simulations", json=body(population={"filters": {"sex": ["Robot"]}}), headers=AUTH)
    assert r.status_code == 422


def test_http_failed_model_then_cancel_and_full_queue():
    class Stuck(FakeScorer):
        gate = threading.Event()

        def score(self, items, on_progress):
            self.gate.wait(5)
            on_progress(1)
            raise ScorerError("behaviour model unavailable (test)")

    s = Stuck()
    c = TestClient(create_app(s, KEY))
    ids = [c.post("/v1/simulations", json=body(), headers=AUTH).json()["job_id"]]
    while c.get(f"/v1/simulations/{ids[0]}", headers=AUTH).json()["status"] != "running":
        time.sleep(.01)
    ids += [c.post("/v1/simulations", json=body(), headers=AUTH).json()["job_id"] for _ in range(8)]
    assert c.post("/v1/simulations", json=body(), headers=AUTH).status_code == 429
    for i in ids[1:]:
        assert c.delete(f"/v1/simulations/{i}", headers=AUTH).status_code == 200
    assert c.get(f"/v1/simulations/{ids[1]}", headers=AUTH).json()["status"] == "cancelled"
    s.gate.set()
    j = wait(c, ids[0])
    assert j["status"] == "failed" and "unavailable" in j["error"] and j["result"] is None


def test_running_job_can_be_cancelled():
    started = threading.Event()

    class Slow(FakeScorer):
        def score(self, items, on_progress):
            started.set()
            for _ in range(500):
                time.sleep(.01)
                on_progress(1)

    c = TestClient(create_app(Slow(), KEY))
    i = c.post("/v1/simulations", json=body(), headers=AUTH).json()["job_id"]
    assert started.wait(3)
    c.delete(f"/v1/simulations/{i}", headers=AUTH)
    assert wait(c, i)["status"] == "cancelled"


def test_never_falls_back_to_the_fake_model():
    with pytest.raises(RuntimeError):
        scorer_from_env({})
    with pytest.raises(RuntimeError):
        scorer_from_env({"BEHAVIOR_MODEL": "http"})
    with pytest.raises((RuntimeError, ScorerError)):
        scorer_from_env({"BEHAVIOR_MODEL": "openai", "BEHAVIOR_MODEL_TOKEN": "t", "BEHAVIOR_MODEL_URLS": "http://x/v1"})
    with pytest.raises(RuntimeError):
        create_app(FakeScorer(), "short")
