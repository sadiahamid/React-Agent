import json

import pytest

from agent import (ParseError, ReActAgent, ScriptedLLM, ToolError,
                   build_default_registry, parse_output)
from agent import tools as tools_mod
from agent.tools import safe_eval


def calc(expr):
    return f'Thought: use calculator\nAction: calculator\nAction Input: {{"expression": "{expr}"}}'


def final(ans):
    return f"Thought: I have it.\nFinal Answer: {ans}"


def make(responses, **kw):
    kw.setdefault("log_path", None)
    llm = ScriptedLLM(responses)
    return ReActAgent(llm, build_default_registry(), **kw), llm


def kinds(result):
    return [s.kind for s in result.steps]


# ------------------------------------------------------------- success paths
def test_math_success():
    agent, _ = make([calc("(12+8)*3"), final("60")])
    r = agent.run("What is (12+8)*3?")
    assert r.status == "success" and r.answer == "60"
    assert [s.content for s in r.steps if s.kind == "observation"] == ["60"]
    assert r.reflections == 0


def test_weather_success(monkeypatch):
    def fake(url, params=None, timeout=8.0):
        if "geocoding" in url:
            return {"results": [{"name": "Lahore", "country": "Pakistan", "latitude": 31.5, "longitude": 74.3}]}
        return {"current": {"temperature_2m": 21.5, "relative_humidity_2m": 40, "wind_speed_10m": 6.0, "time": "t"}}
    monkeypatch.setattr(tools_mod, "http_get_json", fake)
    agent, _ = make(['Thought: x\nAction: weather\nAction Input: {"city": "Lahore"}', final("21.5C")])
    r = agent.run("Weather in Lahore?")
    obs = [s for s in r.steps if s.kind == "observation"][0]
    assert "Lahore, Pakistan: 21.5°C" in obs.content and r.status == "success"


def test_currency_success(monkeypatch):
    monkeypatch.setattr(tools_mod, "http_get_json",
                        lambda url, params=None, timeout=8.0: {"rates": {"PKR": 280.0}, "date": "2026-01-01"})
    agent, _ = make(['Thought: x\nAction: currency\nAction Input: {"amount": 25, "from": "usd", "to": "pkr"}',
                     final("7000 PKR")])
    r = agent.run("25 USD in PKR?")
    assert "25 USD = 7000.00 PKR" in [s for s in r.steps if s.kind == "observation"][0].content


def test_multi_tool_chain(monkeypatch):
    monkeypatch.setattr(tools_mod, "http_get_json",
                        lambda url, params=None, timeout=8.0: {"rates": {"PKR": 100.0}, "date": "d"})
    agent, _ = make(['Thought: a\nAction: currency\nAction Input: {"amount": 1, "from": "USD", "to": "PKR"}',
                     calc("100*3"), final("300")])
    r = agent.run("q")
    assert r.status == "success" and r.iterations == 3


# ------------------------------------------------------------- failure paths
def test_division_by_zero_recovers():
    agent, _ = make([calc("10/0"), "Division by zero is undefined; I'll compute 10/2.", calc("10/2"), final("5")])
    r = agent.run("q")
    assert r.status == "success" and r.answer == "5" and r.reflections == 1
    assert kinds(r).count("reflection") == 1
    assert "Division by zero" in [s for s in r.steps if s.kind == "observation"][0].content


def test_api_error_triggers_reflection(monkeypatch):
    def boom(url, params=None, timeout=8.0):
        raise ToolError("API error: HTTP 500 from api.open-meteo.com.")
    monkeypatch.setattr(tools_mod, "http_get_json", boom)
    agent, _ = make(['Thought: x\nAction: weather\nAction Input: {"city": "Paris"}',
                     "The weather API is down; I cannot retry usefully, so I will tell the user.",
                     final("Weather service is unavailable right now.")])
    r = agent.run("Weather in Paris?")
    assert r.status == "success" and "reflection" in kinds(r)
    assert any(s.is_error for s in r.steps if s.kind == "observation")


def test_city_not_found(monkeypatch):
    monkeypatch.setattr(tools_mod, "http_get_json", lambda *a, **k: {})
    with pytest.raises(ToolError, match="not found"):
        build_default_registry().run("weather", {"city": "Nowhereville"})


def test_unknown_tool_then_recovery():
    agent, _ = make(['Thought: x\nAction: teleport\nAction Input: {}', "Use calculator.", calc("1+1"), final("2")])
    r = agent.run("q")
    assert r.status == "success"
    assert "Unknown tool 'teleport'" in [s for s in r.steps if s.kind == "observation"][0].content


def test_bad_arguments_rejected():
    reg = build_default_registry()
    with pytest.raises(ToolError, match="Missing required"):
        reg.run("calculator", {})
    with pytest.raises(ToolError, match="Unexpected argument"):
        reg.run("calculator", {"expression": "1", "x": 2})
    with pytest.raises(ToolError, match="3-letter"):
        reg.run("currency", {"from": "DOLLARS", "to": "PKR"})
    with pytest.raises(ToolError, match="number"):
        reg.run("currency", {"amount": "abc", "from": "USD", "to": "PKR"})


def test_malformed_output_recovers():
    agent, _ = make(["I think the answer is 4", "Reply in the required format.", final("4")])
    r = agent.run("q")
    assert r.status == "success" and kinds(r)[0] == "error" and "reflection" in kinds(r)


def test_invalid_json_action_input_recovers():
    agent, _ = make(["Thought: x\nAction: calculator\nAction Input: 2+2", "Use JSON.", calc("2+2"), final("4")])
    r = agent.run("q")
    assert r.status == "success"
    assert r.steps[0].kind == "error" and "JSON object" in r.steps[0].content
    assert r.reflections == 1


def test_repeated_failed_action_is_blocked():
    agent, _ = make([calc("1/0"), "r1", calc("1/0"), "r2", final("undefined")])
    r = agent.run("q")
    observations = [s.content for s in r.steps if s.kind == "observation"]
    assert "already tried this exact action" in observations[1]
    assert r.status == "success"


def test_reflection_budget_exhausted():
    agent, _ = make([calc("1/0"), "r1", calc("1/0")], max_reflections=1)
    r = agent.run("q")
    assert r.status == "failed" and "reflections" in r.answer
    assert r.reflections == 1


def test_max_steps_reached():
    agent, _ = make([calc("1+1"), calc("2+2"), calc("3+3"), calc("4+4")], max_steps=3)
    r = agent.run("q")
    assert r.status == "max_steps" and r.iterations == 3
    assert "maximum of 3 steps" in r.answer


def test_llm_failure_is_reported():
    agent, _ = make([])
    r = agent.run("q")
    assert r.status == "error" and "LLM" in r.answer


def test_verify_final_rejects_wrong_answer():
    agent, _ = make([calc("2+2"), final("5"), "WRONG: the calculator returned 4, not 5.",
                     "I must report the calculator result 4.", final("4"), "OK"], verify_final=True)
    r = agent.run("q")
    assert r.status == "success" and r.answer == "4" and r.reflections == 1


def test_placeholder_and_skipped_tool_final_rejected(monkeypatch):
    def fake_weather(url, params=None, timeout=8.0):
        if "geocoding" in url:
            return {"results": [{"name": "Gujranwala", "country": "Pakistan", "latitude": 32.18, "longitude": 74.19}]}
        return {"current": {"temperature_2m": 18.0, "relative_humidity_2m": 55, "wind_speed_10m": 5.0, "time": "now"}}

    monkeypatch.setattr(tools_mod, "http_get_json", fake_weather)
    agent, _ = make([
        "Thought: I have obtained the weather data for Gujranwala.\nFinal Answer: The current weather in Gujranwala is: [Observation needed].",
        "I gave a placeholder without calling the weather tool. I will call weather now.",
        'Thought: Calling weather tool.\nAction: weather\nAction Input: {"city": "Gujranwala"}',
        "Thought: Got the real weather.\nFinal Answer: Gujranwala is 18°C.",
    ])
    r = agent.run("what is the weather in gujranwala?")
    assert r.status == "success" and r.answer == "Gujranwala is 18°C."
    assert r.reflections == 1
    assert any(s.kind == "error" and "placeholder" in s.content.lower() for s in r.steps)
    assert any(s.kind == "observation" and "18.0°C" in s.content for s in r.steps)

    # Skipped tool even without placeholder text
    agent2, _ = make([
        "Thought: Guessing.\nFinal Answer: It is sunny and 25°C.",
        "I must call the weather tool first.",
        'Thought: Calling weather tool.\nAction: weather\nAction Input: {"city": "Gujranwala"}',
        "Thought: Got the real weather.\nFinal Answer: Gujranwala is 18°C.",
    ])
    r2 = agent2.run("what is the weather in gujranwala?")
    assert r2.status == "success" and r2.reflections == 1
    assert any(s.kind == "error" and "without calling any tool" in s.content.lower() for s in r2.steps)


def test_hallucinated_observation_is_discarded():
    out = parse_output('Thought: x\nAction: calculator\nAction Input: {"expression": "1+1"}\nObservation: 99')
    assert out.action == "calculator" and out.action_input == {"expression": "1+1"}


# ----------------------------------------------------------------- parser
def test_parser_final():
    out = parse_output("Thought: done\nFinal Answer: 42")
    assert out.final_answer == "42" and out.thought == "done"


def test_parser_code_fenced_json():
    out = parse_output('Thought: t\nAction: calculator\nAction Input: ```json\n{"expression": "2*3"}\n```')
    assert out.action_input == {"expression": "2*3"}


def test_parser_inline_action_without_newline():
    raw = (
        "Thought: I need the conversion result to answer the user's question."
        'Action: currency\nAction Input: {"amount": 25, "from": "USD", "to": "PKR"}'
    )
    out = parse_output(raw)
    assert out.thought == "I need the conversion result to answer the user's question."
    assert out.action == "currency"
    assert out.action_input == {"amount": 25, "from": "USD", "to": "PKR"}


def test_parser_ignores_prose_next_action():
    out = parse_output("Thought: Remember the Next Action: check later.\nFinal Answer: ok")
    assert out.final_answer == "ok" and out.action is None


@pytest.mark.parametrize("bad", ["", "just chatting", "Action: calculator", "Final Answer:",
                                 "Action: calculator\nAction Input: [1,2]"])
def test_parser_rejects(bad):
    with pytest.raises(ParseError):
        parse_output(bad)


# ------------------------------------------------------------------- math
@pytest.mark.parametrize("expr,expected", [("2+3*4", 14), ("2**10", 1024), ("sqrt(16)", 4.0),
                                           ("-(3-5)", 2), ("10 % 3", 1)])
def test_safe_eval_ok(expr, expected):
    assert safe_eval(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "1/0", "sqrt(-1)",
                                  "2**99999", "1 +", "x + 1", "", "9"*300])
def test_safe_eval_rejects(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


# ----------------------------------------------------------------- logging
def test_run_is_logged(tmp_path):
    path = tmp_path / "runs.jsonl"
    agent, _ = make([calc("1+1"), final("2")], log_path=str(path))
    agent.run("q")
    record = json.loads(path.read_text().splitlines()[0])
    assert record["status"] == "success" and len(record["steps"]) >= 3


# ----------------------------------------------------------------- web app
def test_web_app_demo_and_validation(monkeypatch, tmp_path):
    from app import create_app
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    log_file = tmp_path / "runs.jsonl"
    client = create_app(log_path=str(log_file)).test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/status").get_json()["api_configured"] is False
    tools_data = client.get("/api/tools").get_json()
    assert {t["name"] for t in tools_data} == {"calculator", "weather", "currency"}
    assert client.post("/api/run", json={"question": ""}).status_code == 400
    assert client.post("/api/run", json={"question": "x", "max_reflections": "bad"}).status_code == 400
    r = client.post("/api/run", json={"question": "x", "backend": "demo", "scenario": "div_zero"})
    data = r.get_json()
    assert r.status_code == 200 and data["status"] == "success" and data["reflections"] == 1
    assert len(client.get("/api/runs").get_json()) == 1
    assert client.delete("/api/runs").get_json()["cleared"] is True
    assert client.get("/api/runs").get_json() == []
    assert client.post("/api/run", json={"question": "x", "backend": "demo", "scenario": "nope"}).status_code == 400
    # no key / no Ollama -> clean error status, not a crash
    r = client.post("/api/run", json={"question": "x", "backend": "api"})
    assert r.get_json()["status"] == "error" and "LLM_API_KEY" in r.get_json()["answer"]
    r = client.post("/api/run", json={"question": "x", "backend": "ollama"})
    assert r.get_json()["status"] == "error"


def test_all_demo_scenarios_run_cleanly(monkeypatch):
    from agent.demo import SCENARIOS
    from app import create_app

    def fake_http(url, params=None, timeout=8.0):
        raise ToolError("API error: HTTP 404 from api.frankfurter.dev.")

    monkeypatch.setattr(tools_mod, "http_get_json", fake_http)
    client = create_app(log_path=None).test_client()
    for sid, spec in SCENARIOS.items():
        r = client.post("/api/run", json={
            "question": spec["question"],
            "backend": "demo",
            "scenario": sid,
            "max_steps": spec.get("max_steps", 8),
        })
        data = r.get_json()
        assert r.status_code == 200, f"scenario {sid} failed HTTP"
        expected = "max_steps" if sid == "max_steps" else "success"
        assert data["status"] == expected, f"scenario {sid} returned {data}"


def test_openai_compat_backend(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from agent import OpenAICompatLLM, LLMError
    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_urlopen(req, timeout=0):
        seen["url"], seen["auth"] = req.full_url, req.get_header("Authorization")
        return Resp(json.dumps({"choices": [{"message": {"content": "Final Answer: hi"}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    llm = OpenAICompatLLM(model="m", base_url="https://x.test/v1", api_key="k")
    assert llm.generate("s", "p", stop=["Observation:"]) == "Final Answer: hi"
    assert seen["url"] == "https://x.test/v1/chat/completions" and seen["auth"] == "Bearer k"
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        OpenAICompatLLM(api_key="").generate("s", "p")

    # Recover Groq/gpt-oss native tool call with <|channel|> suffix
    err_body = json.dumps({
        "error": {
            "code": "tool_use_failed",
            "failed_generation": json.dumps({
                "name": "calculator<|channel|>commentary",
                "arguments": {"expression": "2+2"},
            }),
        }
    })
    recovered = OpenAICompatLLM._recover_tool_call(err_body)
    assert recovered is not None
    parsed = parse_output(recovered)
    assert parsed.action == "calculator" and parsed.action_input == {"expression": "2+2"}

    # Recover output_parse_failed raw text so parser/reflection handles it
    raw_fail = json.dumps({
        "error": {
            "code": "output_parse_failed",
            "failed_generation": "Thought: oops, forgot action",
        }
    })
    assert OpenAICompatLLM._recover_tool_call(raw_fail) == "Thought: oops, forgot action"

    # Rate-limit retry helper parses Groq message and retries once
    assert OpenAICompatLLM._parse_retry_after("Please try again in 6s.", None) == 6.0
    assert OpenAICompatLLM._parse_retry_after("Please try again in 500ms.", None) == 0.5
    calls = {"n": 0}
    monkeypatch.setattr("agent.llm.time.sleep", lambda s: None)

    def flaky_429(req, timeout=0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {},
                io.BytesIO(b'{"error":{"message":"Please try again in 1s."}}'),
            )
        return Resp(json.dumps({"choices": [{"message": {"content": "Final Answer: ok"}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", flaky_429)
    assert OpenAICompatLLM(model="m", base_url="https://x.test/v1", api_key="k").generate("s", "p") == "Final Answer: ok"
    assert calls["n"] == 2


def test_currency_fallback_supports_pkr(monkeypatch):
    seen_urls = []

    def fake_http(url, params=None, timeout=8.0):
        seen_urls.append(url)
        if "open.er-api.com" in url:
            return {"result": "success", "rates": {"PKR": 279.5}, "time_last_update_utc": "Wed, 23 Dec 2026"}
        raise ToolError("should not hit fallback when primary succeeds")

    monkeypatch.setattr(tools_mod, "http_get_json", fake_http)
    out = build_default_registry().run("currency", {"amount": 25, "from": "USD", "to": "PKR"})
    assert "25 USD = 6987.50 PKR" in out and "open.er-api.com" in seen_urls[0]

    def primary_down(url, params=None, timeout=8.0):
        if "open.er-api.com" in url:
            raise ToolError("API error: HTTP 503 from open.er-api.com.")
        return {"rates": {"EUR": 0.92}, "date": "2026-12-23"}

    monkeypatch.setattr(tools_mod, "http_get_json", primary_down)
    out2 = build_default_registry().run("currency", {"amount": 10, "from": "USD", "to": "EUR"})
    assert "10 USD = 9.20 EUR" in out2


def test_http_and_tool_edge_cases(monkeypatch):
    import socket
    import urllib.error
    import urllib.request

    def raise_http(*a, **kw):
        raise urllib.error.HTTPError("https://api.test", 500, "err", {}, None)

    def raise_timeout(*a, **kw):
        raise socket.timeout("timed out")

    def raise_url(*a, **kw):
        raise urllib.error.URLError("offline")

    for fn, msg in [(raise_http, "HTTP 500"), (raise_timeout, "timeout"), (raise_url, "Network error")]:
        monkeypatch.setattr(urllib.request, "urlopen", fn)
        with pytest.raises(ToolError, match=msg):
            tools_mod.http_get_json("https://api.test/x")

    reg = build_default_registry()
    with pytest.raises(ToolError, match="number"):
        reg.run("currency", {"amount": True, "from": "USD", "to": "PKR"})
    with pytest.raises(ToolError, match="negative"):
        reg.run("currency", {"amount": -5, "from": "USD", "to": "PKR"})
    assert "10 USD = 10 USD" in reg.run("currency", {"amount": 10, "from": "usd", "to": "USD"})
    with pytest.raises(ToolError, match="finite"):
        reg.run("calculator", {"expression": "1e308 * 10"})
    with pytest.raises(ToolError, match="non-empty"):
        reg.run("weather", {"city": "  "})
