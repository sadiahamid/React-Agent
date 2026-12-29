"""Flask web app that runs the agent and shows its reasoning trace."""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from agent import ReActAgent, ScriptedLLM, build_default_registry, make_llm
from agent.demo import SCENARIOS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_LOG_PATH = str(Path(__file__).resolve().parent / "logs" / "agent_runs.jsonl")


def load_env() -> None:
    """Load KEY=VALUE lines from a .env file next to app.py (no extra libraries)."""
    path = Path(__file__).parent / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()


def _read_runs(log_path: str | None, limit: int = 30) -> list[dict]:
    if not log_path:
        return []
    path = Path(log_path)
    if not path.exists():
        return []
    runs: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    runs.reverse()
    return runs[:limit]


def _check_ollama(host: str, timeout: float = 0.35) -> bool:
    try:
        req = urllib.request.Request(f"{host.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def create_app(log_path: str | None = DEFAULT_LOG_PATH) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        return jsonify({
            "api_configured": bool(os.getenv("LLM_API_KEY", "").strip()),
            "default_model": os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
            "default_base_url": os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            "ollama_host": ollama_host,
            "ollama_model": os.getenv("OLLAMA_MODEL", "llama3"),
            "ollama_running": _check_ollama(ollama_host),
        })

    @app.get("/api/tools")
    def tools():
        return jsonify(build_default_registry().schemas())

    @app.get("/api/scenarios")
    def scenarios():
        return jsonify([
            {
                "id": k,
                "label": v["label"],
                "category": v.get("category", "success"),
                "question": v["question"],
                **({"max_steps": v["max_steps"]} if "max_steps" in v else {}),
            }
            for k, v in SCENARIOS.items()
        ])

    @app.get("/api/runs")
    def list_runs():
        try:
            limit = max(1, min(int(request.args.get("limit", 30)), 100))
        except (TypeError, ValueError):
            limit = 30
        return jsonify(_read_runs(log_path, limit=limit))

    @app.delete("/api/runs")
    def clear_runs():
        if log_path:
            path = Path(log_path)
            if path.exists():
                path.unlink()
        return jsonify({"cleared": True})

    @app.post("/api/run")
    def run():
        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Question is required."}), 400
        if len(question) > 1000:
            return jsonify({"error": "Question too long (max 1000 characters)."}), 400
        try:
            max_steps = max(1, min(int(body.get("max_steps", 8)), 20))
        except (TypeError, ValueError):
            return jsonify({"error": "max_steps must be an integer."}), 400
        try:
            max_reflections = max(0, min(int(body.get("max_reflections", 3)), 10))
        except (TypeError, ValueError):
            return jsonify({"error": "max_reflections must be an integer."}), 400

        backend = body.get("backend")
        if not backend:
            backend = "demo" if body.get("scenario") else "api"
        if backend == "demo":
            scenario = SCENARIOS.get(body.get("scenario", ""))
            if not scenario:
                return jsonify({"error": "Select a demo scenario chip above, or type a custom question to run with the hosted API."}), 400
            llm = ScriptedLLM(scenario["script"])
        else:
            llm = make_llm("ollama" if backend == "ollama" else "api", body.get("model") or None)

        agent = ReActAgent(
            llm,
            build_default_registry(),
            max_steps=max_steps,
            max_reflections=max_reflections,
            verify_final=bool(body.get("verify")),
            log_path=log_path,
        )
        return jsonify(agent.run(question).to_dict())

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
