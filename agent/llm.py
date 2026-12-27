"""LLM backends: Ollama (real), ScriptedLLM (tests/demo). No third-party SDKs."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    """The LLM backend failed or is unreachable."""


class BaseLLM:
    def generate(self, system: str, prompt: str, stop: list[str] | None = None) -> str:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    def __init__(self, model: str | None = None, host: str | None = None,
                 temperature: float = 0.2, timeout: float = 120.0) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, system: str, prompt: str, stop: list[str] | None = None) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": self.temperature, **({"stop": stop} if stop else {})},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
            return body["message"]["content"]
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Ollama returned HTTP {exc.code} (is model '{self.model}' pulled?)")
        except urllib.error.URLError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.host}: {exc.reason}. "
                "Make sure Ollama is installed and running (run 'ollama serve'), "
                "or switch Backend to 'Hosted API' or 'Demo'."
            )
        except (KeyError, json.JSONDecodeError, TimeoutError) as exc:
            raise LLMError(f"Bad response from Ollama: {exc!r}")


class OpenAICompatLLM(BaseLLM):
    """Any OpenAI-compatible chat API (Groq, Gemini, OpenRouter, OpenAI...). Stdlib only.

    Configure with env vars so keys never live in code:
      LLM_API_KEY   your key (required)
      LLM_BASE_URL  default https://api.groq.com/openai/v1
      LLM_MODEL     default llama-3.3-70b-versatile
    """

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.2,
                 timeout: float = 60.0, max_retries: int = 1) -> None:
        self.model = model or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "") if api_key is None else api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _parse_retry_after(raw: str, headers) -> float | None:
        header_val = headers.get("Retry-After") if headers else None
        if header_val:
            try:
                return float(header_val)
            except ValueError:
                pass
        match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", raw, re.I)
        if match:
            val = float(match.group(1))
            return val / 1000.0 if match.group(2).lower() == "ms" else val
        return None

    @staticmethod
    def _recover_tool_call(raw: str) -> str | None:
        """Some models (e.g. gpt-oss on Groq) emit a native tool call or malformed
        generation that the API rejects with HTTP 400. Convert it back into ReAct
        text so our own parser/reflection loop handles it."""
        try:
            err = json.loads(raw).get("error", {})
            code = err.get("code")
            failed = err.get("failed_generation")
            if code == "output_parse_failed" and isinstance(failed, str) and failed.strip():
                return failed
            if code != "tool_use_failed" or not failed:
                return None
            call = json.loads(failed)
            name = re.sub(r"<\|.*$", "", str(call["name"])).split(".")[-1].strip()
            if not name:
                return None
            args = call.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                return None
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        return f"Thought: I will use the {name} tool.\nAction: {name}\nAction Input: {json.dumps(args)}"

    def generate(self, system: str, prompt: str, stop: list[str] | None = None) -> str:
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not set. Export your API key first (see README).")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            **({"stop": stop} if stop else {}),
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                     "User-Agent": "react-agent/1.0"},
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode())
                return body["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as exc:
                try:
                    raw = exc.read().decode("utf-8", "replace")
                except Exception:
                    raw = ""
                recovered = self._recover_tool_call(raw)
                if recovered:
                    return recovered
                if exc.code == 429 and attempt < self.max_retries:
                    wait = self._parse_retry_after(raw, exc.headers)
                    if wait is not None and 0 < wait <= 12.0:
                        time.sleep(wait + 0.5)
                        continue
                hint = {401: " (check LLM_API_KEY)", 404: " (check LLM_MODEL / LLM_BASE_URL)",
                        429: " (rate limit hit, wait a few seconds and try again)"}.get(exc.code, "")
                raise LLMError(f"LLM API returned HTTP {exc.code}{hint} | {self.base_url} | model={self.model} | {raw[:300]}")
            except urllib.error.URLError as exc:
                raise LLMError(f"Cannot reach LLM API at {self.base_url}: {exc.reason}")
            except (KeyError, IndexError, json.JSONDecodeError, TimeoutError) as exc:
                raise LLMError(f"Bad response from LLM API: {exc!r}")


def make_llm(backend: str = "api", model: str | None = None) -> BaseLLM:
    """backend: 'api' (OpenAI-compatible, default) or 'ollama'."""
    if backend == "ollama":
        return OllamaLLM(model=model)
    return OpenAICompatLLM(model=model)


class ScriptedLLM(BaseLLM):
    """Returns pre-written responses in order. Makes the agent fully testable."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, system: str, prompt: str, stop: list[str] | None = None) -> str:
        self.prompts.append(prompt)
        if not self._responses:
            raise LLMError("ScriptedLLM has no more responses.")
        return self._responses.pop(0)